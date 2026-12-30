"""Fully self-consistent GW (scGW) for crystals with k-point sampling, on sparse IR grids, and
its static GWGammaInf vertex.

    from pyscf.pbc import gto, scf
    from src.SingleReference.Periodic.pbc_scgw import scgw_k

    cell = gto.M(a=..., atom=..., basis='gth-dzvp', pseudo='gth-pade')
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2])).density_fit().run()
    res = scgw_k(mf, head=True)
    res.energy, res.band_edges(), res.band_gap()

G^k is the full matrix Green's function in the Bloch atomic orbitals at every k-point, and every
cycle rebuilds from it Pi, W~ and Sigma (`pbc_scgw_sigma`), then

    F^k       = h^k + J^k[D] - K^k[D] / 2,  D^k = -G^k(beta^-)
    G^k(iw_n) = [(iw_n + mu) S^k - F^k - Sigma^k(iw_n)]^-1

with mu re-solved so that (2/Nk) sum_k Tr[D^k S^k] is the electron count of the cell. The energy
per cell is Galitskii-Migdal,

    E = E_nuc + (1/Nk) sum_k { Tr[(h^k + F^k) D^k]
                               + (2/beta) sum_n Tr[G^k(iw_n) Sigma^k(iw_n)] / 2 }.

J and K are built from the same density-fitting factors, the integrals of the mean field's own
GDF `get_jk`, with its `exxdiv`: 'ewald' adds the Madelung term chi S D S to K, None leaves the
G = 0 component out.

The vertex. With vertex=True the correction Delta = Sigma^GWGammaInf[G] - Sigma^GW[G]
(`pbc_scgw_vertex`) is built on the converged G, held constant while the GW cycle converges
again, and rebuilt until neither it nor the energy changes.

Every numerical choice is read from the pbc_scgw section of the run's `Numerics`. Over MPI
(inside `distributed(comm)`) the transfers are dealt over the ranks, and the Dyson equation over
k-points and frequencies.
"""
import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import QP_WINDOW_Z_MIN, SCGW_WMAX_FACTOR
from src.Base.numerics.numerics import PeriodicScGWNumerics, numerics_or_default
from src.Base.pyscf.kpoint_mean_field import kept_orbitals
from src.Base.utils.grids.analytic_continuation import pade_fit_elementwise
from src.Base.utils.grids.ir_pair import IRPair
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, is_root, lockstep,
                                              partition, reduce_sum)
from src.SingleReference.GW.scgw_real_axis import trace_Greal_from_pade
from src.SingleReference.GW.scgw_vertex_bse import VertexGMRESNotConverged
from src.SingleReference.GW.spectral_peaks import analyze_peaks
from src.SingleReference.Periodic.pbc_head_limit import PeriodicHeadMissing, in_range
from src.SingleReference.Periodic.pbc_scgw_sigma import (KPointDFScreening,
                                                         canonical_orthogonalization,
                                                         coulomb_exchange_k, density_matrix_k,
                                                         exchange_madelung, fock_matrix_k,
                                                         gw_self_energy_k, on_rank_zero,
                                                         orthonormal_frames,
                                                         reference_greens_function_k)
from src.SingleReference.Periodic.pbc_scgw_vertex import gw_gamma_inf_self_energy_k
from src.SingleReference.Periodic.pbc_symmetry import kmesh_symmetry
from src.Solvers.diis import DIIS, update_or_restart

# the scan for a peak ends this far beyond the outermost eigenvalue of F (Ha), and a peak is
# placed at its scan broadening over this factor
PEAK_SCAN_MARGIN = 0.2
PEAK_REFINEMENT = 100.0
# a checkpoint, or a screening handed in, belongs to the cell and basis at hand when the overlaps agree to this
CHECKPOINT_OVERLAP_TOL = 1e-6
# ... to its electron number when the count of its density agrees to this ...
CHECKPOINT_COUNT_TOL = 1e-4
# ... and to its Hamiltonian when the Fock matrix of its density agrees to this (Ha): two builds
# of one density fit agree to the precision of the lattice sums, 1e-8 by default
CHECKPOINT_FOCK_TOL = 1e-6
# the flag of a vertex solve whose GMRES stopped above its tolerance (`GW.scgw_vertex_bse`)
GMRES_FLAG = 'scgw_vertex_gmres_unconverged'


class PeriodicScGWNotConverged(RuntimeWarning):
    """The k-point scGW cycle, or its nested vertex cycle, stopped before it settled."""


class PeriodicHeadOutOfRange(RuntimeWarning):
    """The q -> 0 head of a k-point scGW comes from an extrapolated eps^-1 that no insulator has."""


class PeriodicBandEdgeDoubtful(RuntimeWarning):
    """The continuation behind a band edge of k-point scGW has a negative peak before it, or the edge little weight."""


class KPointDyson:
    """
    G^k(iw_n) = [(iw_n + mu) S^k - F^k - Sigma^k(iw_n)]^-1 at every k-point,
    mu fixed by the electron count of the cell, returned on the tau points.
    The inverse is taken in the canonical orthonormal orbitals X^k of S^k
    (`canonical_orthogonalization`), G^k = X^k [...]^-1 X^k^dagger, so overlap
    directions below settings.lindep_tol carry no Green's function.
    Tr[S^k G^k(tau)] is real, so the count needs only the eigenvalues of
    X^dagger (F + Sigma_n) X, at any mu. mu is held
    while the count at it is right to settings.count_tol: inside a gap a moving
    mu only regauges G(tau) by e^{mu tau}, and DIIS cannot mix two gauges.
    `to_frame` gives F and Sigma in those orbitals (zero-padded to one size,
    `orthonormal_frames`), the space DIIS must extrapolate in: an AO-metric
    residual weighs the near-null directions that X^dagger (.) X amplifies by
    1/s_min not at all.
    """

    def __init__(self, grid, S, nelec, settings):
        self.count_tol = settings.count_tol
        self.grid = grid
        self.S = S
        self.nelec = float(nelec)
        self.frames = orthonormal_frames(S, settings.lindep_tol)
        self.m = [int(np.any(x != 0, axis=0).sum()) for x in self.frames]
        self.X = [x[:, :m] for x, m in zip(self.frames, self.m)]

        def square_roots():
            out = []
            for s in S:
                e, v = np.linalg.eigh(s)
                out.append((v * np.sqrt(np.clip(e, 0.0, None))) @ v.conj().T)
            return out

        self.half = on_rank_zero(square_roots, S.shape)
        self.iw = grid.iw['fermion']
        self.wr, self.wi = grid.to_tau_weights('fermion')
        self._dr = -grid.beta_row @ self.wr
        self._di = -grid.beta_row @ self.wi

    def lowdin(self, dm):
        """S^1/2 D^k S^1/2: a density in orthonormal orbitals, where an AO
        near-null direction cannot inflate it."""
        return np.stack([h @ d @ h for h, d in zip(self.half, dm)])

    def count(self, lam, mu):
        """(2/Nk) sum_k Tr[D^k S^k] at chemical potential mu; lam is padded
        past each k-point's kept dimension, masked by self.kept."""
        tr = (self.kept / (1j * self.iw[None, :, None] + mu - lam)).sum(axis=-1)
        return (2.0 / len(lam)) * float((self._dr @ tr.real.T
                                         + self._di @ tr.imag.T).sum())

    def to_frame(self, A):
        """X^k^dagger A^k X^k for A (nk, nao, nao) or (nk, ntau, nao, nao)."""
        return np.stack([np.einsum('mp,...mn,nq->...pq', x.conj(), a, x, optimize=True)
                         for x, a in zip(self.frames, A)])

    def solve(self, F, Sigma_tau, mu_guess):
        """(G_tau, mu): F (nk, nao, nao), Sigma_tau (nk, ntau, nao, nao)."""
        return self.solve_frame(self.to_frame(F), self.to_frame(Sigma_tau), mu_guess)

    def solve_frame(self, F, Sigma_tau, mu_guess):
        """(G_tau, mu) in AOs from F and Sigma_tau already in the frames
        (`to_frame`): (nk, m, m) and (nk, ntau, m, m)."""
        comm = current_comm()
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        nk, m = F.shape[0], F.shape[1]
        nao = self.S.shape[1]
        nw = len(self.iw)
        own = partition(nk * nw, rank, size)
        to_iw = self.grid.to_iw['fermion']
        lam = np.zeros((nk, nw, m), dtype=complex)
        self.kept = np.zeros((nk, 1, m))
        for k, mk in enumerate(self.m):
            self.kept[k, 0, :mk] = 1.0
        sigma = {}
        for j in own:
            k, n = divmod(j, nw)
            mk = self.m[k]
            sigma[j] = np.tensordot(to_iw[n], Sigma_tau[k], axes=1)[:mk, :mk]
            lam[k, n, :mk] = np.linalg.eigvals(F[k][:mk, :mk] + sigma[j])
        reduce_sum(lam, comm)

        def resid(mu):
            return self.count(lam, mu) - self.nelec

        mu = mu_guess
        if abs(resid(mu_guess)) >= self.count_tol:
            lo, hi, step = mu_guess - 0.05, mu_guess + 0.05, 0.05
            while resid(lo) > 0:
                step *= 2
                lo -= step
            step = 0.05
            while resid(hi) < 0:
                step *= 2
                hi += step
            mu = brentq(resid, lo, hi, xtol=1e-12, rtol=1e-14, maxiter=500)
        mu = lockstep(mu, comm)

        G_tau = np.zeros((nk, self.grid.ntau, nao, nao), dtype=complex)
        for j in own:
            k, n = divmod(j, nw)
            X, mk = self.X[k], self.m[k]
            g = X @ np.linalg.inv((1j * self.iw[n] + mu) * np.eye(mk)
                                  - F[k][:mk, :mk] - sigma[j]) @ X.conj().T
            sym, anti = 0.5 * (g + g.T), -0.5j * (g - g.T)
            G_tau[k] += (np.multiply.outer(self.wr[:, n], sym.real + 1j * anti.real)
                         + np.multiply.outer(self.wi[:, n], sym.imag + 1j * anti.imag))
        return reduce_sum(G_tau, comm), mu


@dataclass
class KPointScGWResult:
    """
    A periodic scGW state. Energies in Hartree per cell; matrices in the Bloch AO basis at
    every k-point (closed shell: per-spin density).
    """
    energy: float
    e_corr: float
    e_hf_like: float
    mu: float
    dm: np.ndarray                  # (nk, nao, nao) per-spin density = -G^k(beta^-)
    fock: np.ndarray                # (nk, nao, nao)
    G_tau: np.ndarray               # (nk, ntau, nao, nao)
    sigma_tau: np.ndarray           # (nk, ntau, nao, nao) correlation part
    grid: IRPair
    ovlp: np.ndarray                # (nk, nao, nao)
    kpts: np.ndarray
    settings: PeriodicScGWNumerics
    converged: bool
    history: list = field(default_factory=list)     # one dict per GW cycle
    correction: np.ndarray = None   # the vertex correction in sigma_tau, None for GW
    builds: list = field(default_factory=list)      # one dict per vertex build
    scgw: object = None             # the scGW state a vertex run started from
    numerical_flags: list = field(default_factory=list)

    @property
    def nelec(self):
        return (2.0 / len(self.kpts)) * float(sum(
            np.trace(d @ s).real for d, s in zip(self.dm, self.ovlp)))

    def sigma_iw(self, k):
        return self.grid.to_matsubara(self.sigma_tau[k], 'fermion')

    def continued(self, k):
        """(e, Z, A): the `peak_window` eigenvectors of F^k on either side of mu, of energies e,
        and the Pade fit of Sigma^k in them (`pade_fit_elementwise`). Sigma(z) is not symmetric
        in a complex orbital basis (Sigma(z)^dagger = Sigma(z*)): every element has its own fit."""
        s = self.settings
        X = canonical_orthogonalization(self.ovlp[k], s.lindep_tol)
        e, U = np.linalg.eigh(X.conj().T @ self.fock[k] @ X)
        nocc = int(np.searchsorted(e, self.mu))
        keep = np.arange(max(0, nocc - s.peak_window), min(len(e), nocc + s.peak_window))
        C = X @ U[:, keep]
        sigma = np.einsum('mp,nmk,kq->npq', C.conj(), self.sigma_iw(k), C, optimize=True)
        z = 1j * self.grid.iw['fermion'] + self.mu
        return (e[keep],) + pade_fit_elementwise(z[:s.npade], sigma[:s.npade])

    def band_peaks(self, k, side='occupied', continued=None):
        """(energies, weights) of the spectral peaks of G^k below ('occupied') or above
        ('virtual') mu, nearest to mu first; Ha. A(omega) is scanned at the broadening
        `peak_eta` (`analyze_peaks`) and each maximum placed at a hundredth of it."""
        return self._peaks_and_dips(k, side, continued)[:2]

    def _peaks_and_dips(self, k, side, continued=None):
        """`band_peaks`, and the energies of the negative peaks it leaves out."""
        s = self.settings
        e, Z, A = self.continued(k) if continued is None else continued
        if side == 'occupied':
            omega = np.arange(self.mu, e.min() - PEAK_SCAN_MARGIN, -s.peak_step)[::-1]
        elif side == 'virtual':
            omega = np.arange(self.mu, e.max() + PEAK_SCAN_MARGIN, s.peak_step)
        else:
            raise ValueError(f"side={side!r}: 'occupied' or 'virtual'")
        if len(omega) < 3:              # every level lies far on the other side
            return np.empty(0), np.empty(0), np.empty(0)

        def spectral(w, eta):
            return -trace_Greal_from_pade(np.atleast_1d(w), Z, A, np.diag(e), eta).imag / np.pi

        found, weights, dip = analyze_peaks(omega, spectral(omega, s.peak_eta), s.peak_eta,
                                            s.peak_step, min_qp_weight=s.peak_min_weight,
                                            verbose=False)
        dips, found, weights = found[dip], found[~dip], weights[~dip]
        placed = np.array([minimize_scalar(
            lambda w: -spectral(w, s.peak_eta / PEAK_REFINEMENT)[0], method='bounded',
            bounds=(w0 - s.peak_step, w0 + s.peak_step), options={'xatol': 1e-9}).x
            for w0 in found])
        order = np.argsort(np.abs(placed - self.mu))
        return placed[order], weights[order], dips

    def band_edges(self, map_fn=map):
        """(vb, cb), (nk,) each: the highest occupied and lowest unoccupied quasiparticle peak
        at every k-point, Ha, both from one continuation of G^k; nan where a k-point has no peak
        on that side of mu, as in a metal. map_fn spreads the k-points
        (`functools.partial(mpi_map, comm=comm)` over the ranks).

        Flagged (`PeriodicBandEdgeDoubtful`), the edges returned as they are: a negative peak nearer
        to mu than the edge, which may be the edge itself (`analyze_peaks`), and in an insulator
        an edge with less than half the weight of a level."""
        def edges(k):
            fit = self.continued(k)
            sides = [self._peaks_and_dips(k, side, fit) for side in ('occupied', 'virtual')]
            dips = [np.any(np.abs(dip - self.mu) < (abs(p[0] - self.mu) if len(p) else np.inf))
                    for p, _, dip in sides]
            return ([p[0] if len(p) else np.nan for p, *_ in sides]
                    + [w[0] if len(w) else np.nan for _, w, _ in sides] + dips)

        vb, cb, *weights, vdip, cdip = np.array(list(map_fn(edges, range(len(self.kpts)))), dtype=float).T
        metal = np.any(2 * self.filled_bands() != round(self.nelec))
        for side, dip, weight in (('occupied', vdip, weights[0]), ('unoccupied', cdip, weights[1])):
            low = np.zeros(len(weight), dtype=bool) if metal else weight < QP_WINDOW_Z_MIN
            for k in np.flatnonzero((dip > 0) | low):
                flag('pbc_scgw_edge_doubtful',
                     f'k-point scGW: the {side} band edge at k-point {k} is doubtful: '
                     + ('the continued spectral function has a negative peak between it and mu' if dip[k]
                        else f'its peak has a weight of {weight[k]:.2f}') + '.', PeriodicBandEdgeDoubtful)
        return vb, cb

    def filled_bands(self):
        """(nk,) number of eigenvalues of F^k + Sigma^k below mu, in orthonormal orbitals, with
        the Hermitian part of Sigma^k at the lowest Matsubara frequency for Sigma^k(mu). In an
        insulator it is half the electron number at every k-point."""
        n = np.argmin(np.abs(self.grid.iw['fermion']))
        out = []
        for k in range(len(self.kpts)):
            sigma = self.sigma_iw(k)[n]
            X = canonical_orthogonalization(self.ovlp[k], self.settings.lindep_tol)
            H = X.conj().T @ (self.fock[k] + 0.5 * (sigma + sigma.conj().T)) @ X
            out.append(int((np.linalg.eigvalsh(H) < self.mu).sum()))
        return np.array(out)

    def band_gap(self, edges=None):
        """(gap, direct_gap) on the k-mesh, Ha, from `edges` = band_edges() when at hand;
        (nan, nan) for a metal, where a k-point has no edge on one side of mu or the bands below
        mu do not hold the electrons (`filled_bands`): peaks on either side of mu are then
        neighbours at the Fermi level and bound no gap."""
        vb, cb = self.band_edges() if edges is None else edges
        if (np.isnan(vb).any() or np.isnan(cb).any()
                or np.any(2 * self.filled_bands() != round(self.nelec))):
            return np.nan, np.nan
        return float(cb.min() - vb.max()), float((cb - vb).min())


def hartree_fock_k(mf, screening):
    """
    mf.kernel() with every J/K it asks for built over the ranks from the
    factors in memory (`coulomb_exchange_k`) instead of pyscf's serial k-point
    builder. Rank 0 runs pyscf's SCF; the other ranks receive each density it
    sends and add their transfers' share until it is done. The converged
    orbitals and energy are on every rank; `mf` is returned, and what is asked
    of it afterwards goes to pyscf's builder again. An SCF that stops with an
    error on rank 0 stops every rank. A range-separated functional is refused:
    the factors are those of the full Coulomb kernel.
    """
    if getattr(mf, 'xc', None) and mf._numint.rsh_and_hybrid_coeff(mf.xc)[0] != 0:
        raise NotImplementedError(f'hartree_fock_k: xc={mf.xc!r} is range-separated, and the '
                                  'factors in memory hold the full Coulomb kernel only')
    comm = current_comm()
    nk, nao = screening.nkpts, mf.cell.nao_nr()
    S = on_rank_zero(mf.get_ovlp, (nk, nao, nao))
    chi = lockstep(np.array([exchange_madelung(mf)]), comm)[0]

    def get_jk(cell=None, dm=None, hermi=1, kpts=None, kpts_band=None, with_j=True,
               with_k=True, omega=None, **kwargs):
        if omega:
            raise NotImplementedError('hartree_fock_k: J/K of the full Coulomb kernel only')
        if kpts_band is not None:
            raise NotImplementedError('hartree_fock_k: J/K on the SCF k-points only')
        D = np.ascontiguousarray(dm, dtype=complex).reshape(nk, nao, nao)
        if comm is not None and comm.Get_size() > 1:
            lockstep(np.ones(1), comm)                      # one more density follows
            lockstep(D, comm)
        return coulomb_exchange_k(screening, S, D, chi)

    def run():
        held = vars(mf).get('get_jk')
        mf.get_jk = get_jk
        try:
            mf.kernel()
        finally:
            if held is None:
                del mf.get_jk
            else:
                mf.get_jk = held

    if comm is None or comm.Get_size() == 1:
        run()
        return mf
    error = None
    if comm.Get_rank() == 0:
        try:
            run()
        except BaseException as stopped:
            error = stopped
        lockstep(np.zeros(1), comm)                         # no more densities
    else:
        while lockstep(np.empty(1), comm)[0]:
            coulomb_exchange_k(screening, S, lockstep(np.empty((nk, nao, nao), dtype=complex),
                                                      comm), chi)
    stopped = broadcast(None if error is None else repr(error), comm)
    if error is not None:
        raise error
    if stopped is not None:
        raise RuntimeError(f'hartree_fock_k: the SCF on rank 0 stopped with {stopped}')
    fields = ('mo_energy', 'mo_coeff', 'mo_occ', 'e_tot', 'converged')
    state = broadcast(tuple(getattr(mf, f) for f in fields)
                      if comm.Get_rank() == 0 else None, comm)
    for f, value in zip(fields, state):
        setattr(mf, f, value)
    return mf


def reference_chemical_potential(eps, nelec, beta):
    """mu of the mean-field orbital energies eps (nk, nmo) at inverse
    temperature beta: midgap when the electrons fill whole bands below a gap
    wider than 40/beta, else the root of (2/Nk) sum f(eps - mu) = nelec."""
    e = np.sort(np.asarray(eps).ravel())
    nk = len(eps)
    nfill = nelec * nk / 2.0
    if abs(nfill - round(nfill)) < 1e-12 and 0 < round(nfill) < len(e):
        lo, hi = e[int(round(nfill)) - 1], e[int(round(nfill))]
        if hi - lo > 40.0 / beta:
            return 0.5 * (lo + hi)

    def resid(mu):
        return (2.0 / nk) * expit(-beta * (e - mu)).sum() - nelec

    return brentq(resid, e.min() - 1.0, e.max() + 1.0, xtol=1e-14)


def galitskii_migdal_k(grid, cell, hcore, F, dm, G_tau, sigma_tau):
    """(E_nuc + (1/Nk) sum_k Tr[(h + F) D], (1/Nk) sum_k (1/beta) sum_n Tr[Sigma_c G]) per cell.

    The Matsubara sum is the convolution of the two functions on the tau axis
    (`IRPair.product_sum`)."""
    nk = len(dm)
    e_hf = cell.energy_nuc() + float(sum(
        np.einsum('ij,ji->', h + f, d).real for h, f, d in zip(hcore, F, dm))) / nk
    e_c = sum(grid.product_sum(np.einsum('kij,mji->km', s, g, optimize=True))
              for s, g in zip(sigma_tau, G_tau))
    return e_hf, e_c / nk


def correction_change_k(grid, new, old, dmu):
    """max |new - old| (Ha) on the fermion points of two corrections given in tau, the second
    built at a chemical potential lower by dmu, at the same physical energies
    (`GW.scgw_correction.correction_change`)."""
    side = np.where(grid.tau < 0.5 * grid.beta, grid.tau, grid.tau - grid.beta)
    moved = np.exp(dmu * side)[None, :, None, None] * old
    return max(float(np.abs(grid.to_matsubara(d, 'fermion')).max()) for d in new - moved)


def _pack(F, sigma_tau):
    return np.concatenate([F.ravel(), sigma_tau.ravel()]).view(np.float64)


def _unpack(x, F_shape, sigma_shape):
    z = x.view(np.complex128)
    nF = int(np.prod(F_shape))
    return z[:nF].reshape(F_shape), z[nF:].reshape(sigma_shape)


@dataclass
class _Cycle:
    """The GW cycle of one crystal: everything that stays fixed while G converges."""
    cell: object
    grid: IRPair
    screening: KPointDFScreening
    dyson: KPointDyson
    hcore: np.ndarray
    ovlp: np.ndarray
    chi: float
    head: bool
    settings: PeriodicScGWNumerics
    verbose: bool

    def converge(self, G_tau, mu, correction=None):
        """The state (a dict) the cycle reaches from (G_tau, mu), a held vertex correction added
        to every Sigma[G]. Its energies, D, F and Sigma all belong to the G it returns; with
        max_cycle = 1 that is one-shot GW on the G handed in."""
        s = self.settings

        def fresh_diis():
            return DIIS(s.diis_size, 'legacy', start_iter=s.diis_start)

        diis, history = fresh_diis(), []
        e_prev = dm_prev = x_prev = None
        m = self.dyson.frames[0].shape[1]
        for cycle in range(s.max_cycle):
            t0 = time.time()
            dm = density_matrix_k(self.grid, G_tau)
            sigma = gw_self_energy_k(self.grid, self.screening, G_tau, head=self.head)
            if correction is not None:
                sigma = sigma + correction
            F = fock_matrix_k(self.screening, self.hcore, self.ovlp, dm, self.chi)
            e_hf, e_c = galitskii_migdal_k(self.grid, self.cell, self.hcore, F, dm, G_tau, sigma)
            energy = e_hf + e_c
            dE = np.inf if e_prev is None else abs(energy - e_prev)
            ddm = (np.inf if dm_prev is None
                   else float(np.abs(self.dyson.lowdin(dm - dm_prev)).max()))
            history.append({'energy': energy, 'e_corr': e_c, 'dE': dE, 'ddm': ddm, 'mu': mu,
                            'seconds': time.time() - t0})
            if self.head:       # eps^-1_00(q -> 0, iW = 0) of this G
                history[-1]['head_static'] = float(1.0 + self.screening.last_head[0].real)
            if self.verbose and is_root():
                print(f'  k-scGW cycle {cycle + 1:2d}  E = {energy:.10f}  E_c = {e_c:.8f}  '
                      f'|dE| = {dE:.2e}  |dD| = {ddm:.2e}  mu = {mu:.6f}  '
                      f'({history[-1]["seconds"]:.1f} s)', flush=True)
            converged = dE < s.energy_tol and ddm < s.density_tol
            if converged or cycle == s.max_cycle - 1:
                break       # no Dyson step past the last Sigma: one iterate is returned
            e_prev, dm_prev = energy, dm
            # DIIS on the map (F, Sigma_c) -> G -> (F, Sigma_c), in the orthonormal frames
            x = _pack(self.dyson.to_frame(F), self.dyson.to_frame(sigma))
            if x_prev is not None:
                x, diis = update_or_restart(diis, x, x - x_prev, fresh_diis, 'k-point scGW')
                x = lockstep(x)
            x_prev = x
            G_tau, mu = self.dyson.solve_frame(
                *_unpack(x, (len(F), m, m), (len(F), self.grid.ntau, m, m)), mu)
        if not converged:
            flag('pbc_scgw_unconverged',
                 f'k-point scGW did not converge in {s.max_cycle} cycles: |dE| = {dE:.2e}, '
                 f'|dD| = {ddm:.2e}; the last iterate is used.', PeriodicScGWNotConverged)
        if self.head:           # of the last G alone: the cycle may start outside and end inside
            try:
                in_range(history[-1]['head_static'])
            except RuntimeError as error:
                flag('pbc_scgw_head_out_of_range',
                     f'k-point scGW: {error}. The head takes more than the whole Madelung constant of the exchange back, or '
                     'has the wrong sign, and the band energies hold that error. Use a finer k-mesh.', PeriodicHeadOutOfRange)
        return dict(energy=energy, e_corr=e_c, e_hf_like=e_hf, mu=mu, dm=dm, fock=F, G_tau=G_tau,
                    sigma_tau=sigma, converged=converged, history=history)


def ir_pair(beta, omega_max, ir_eps):
    """The IR grids of one beta and omega_max as an `IRPair`.

    Its Matsubara points reach the 1/(iw) tail. mu in a gap is a neutral direction of the cycle:
    nothing pulls it back, so an error of the electron count that the iw -> tau fit makes at
    every step adds up, and mu walks out of the gap."""
    return IRPair.with_tail_sampling(beta, omega_max, ir_eps)


# what a checkpoint keeps of a state, beside its history
_STATE = ('energy', 'e_corr', 'e_hf_like', 'mu', 'dm', 'fock', 'G_tau', 'sigma_tau')


# the settings that bound the error of a scGW start: the smaller, the more accurate
_START_TOLERANCES = ('energy_tol', 'density_tol', 'count_tol', 'ir_eps')


def _start_tolerances(cycle):
    """{name in the checkpoint: value} of `_START_TOLERANCES`, ir_eps that of the grid in use.
    A stored start stands where none of its values is larger than this run's."""
    values = {name: getattr(cycle.settings, name) for name in _START_TOLERANCES}
    values['ir_eps'] = cycle.grid.basis['fermion'].eps
    return {f'start_{name}': float(value) for name, value in values.items()}


def _as_accurate(held, cycle):
    """Whether every tolerance of the checkpoint is there and no larger than this run's."""
    return all(name in held and float(held[name]) <= value for name, value in _start_tolerances(cycle).items())


def _correction_settings(settings):
    """{name in the checkpoint: value} of what a vertex correction depends on beside its G: the route,
    and the relative residual asked of its GMRES (the dense route has none)."""
    return {'build_solver': settings.vertex_solver,
            'build_gmres_tol': float(settings.vertex_gmres_tol) if settings.vertex_solver == 'tau' else 0.0}


def _correction_stands(held, cycle):
    """Whether the vertex correction of a checkpoint is one this run could have built: by its route, on a
    start and an IR bandwidth and to a GMRES residual at least as good. One that does not say is not, nor is
    one whose GMRES stopped short of its own tolerance, for a run that asks for another."""
    here = _correction_settings(cycle.settings)
    if any(name not in held for name in here) or str(held['build_solver']) != here['build_solver']:
        return False
    tol, asked = float(held['build_gmres_tol']), here['build_gmres_tol']
    return (_as_accurate(held, cycle) and float(held['omega_max']) >= cycle.grid.omega_max
            and (tol == asked if len(held.get('build_unconverged', ())) else tol <= asked))


def _start_settings(settings, head):
    """The numbers that define the scGW start and have to be equal in a resumed run. Beside them
    count `_START_TOLERANCES`, and omega_max, which a resumed run takes over. max_cycle and the
    DIIS settings only lead to the fixed point; the others enter after the start."""
    out = {'beta': float(settings.beta), 'lindep_tol': float(settings.lindep_tol),
           'head': bool(head)}
    return dict(out, head_shells=int(settings.head_shells)) if head else out


def _save_checkpoint(path, cycle, kpts, start, G_tau, mu, correction, builds, unconverged=()):
    """The nested vertex cycle after a build, or at the scGW start (correction None),
    written by rank 0 and moved into place in one step. unconverged: the messages of the GMRES
    solves of the last build that stopped above their tolerance."""
    if not is_root():
        return
    data = dict({f'start_{key}': start[key] for key in _STATE + ('converged',)}, G_tau=G_tau,
                mu=mu, ovlp=cycle.ovlp, kpts=kpts, tau=cycle.grid.tau,
                omega_max=cycle.grid.omega_max, **_start_tolerances(cycle),
                **_start_settings(cycle.settings, cycle.head))
    if correction is not None:
        data.update(_correction_settings(cycle.settings), correction=correction,
                    build_unconverged=np.array(unconverged, dtype=str))
        data.update({f'build_{key}': [b[key] for b in builds] for key in ('energy', 'change')})
    tmp = path + '.tmp.npz'
    np.savez(tmp, **data)
    os.replace(tmp, path)


def _read_checkpoint(path, S, kpts, settings, head):
    """The arrays of `_save_checkpoint` on every rank, None without a file; refused for another
    cell, basis or mesh, or with other `_start_settings`."""
    held = None
    if path is not None and is_root() and os.path.exists(path):
        with np.load(path) as f:
            held = {key: f[key] for key in f.files}
    held = broadcast(held, current_comm())
    if held is None:
        return None
    if (held['ovlp'].shape != S.shape or not np.allclose(held['kpts'], kpts)
            or np.abs(held['ovlp'] - S).max() > CHECKPOINT_OVERLAP_TOL):
        raise ValueError(f'{path}: the checkpoint is of another cell, basis or k-mesh')
    for name, value in _start_settings(settings, head).items():
        if held[name].item() != value:
            raise ValueError(f'{path}: {name}={value!r}, but the checkpoint was written with '
                             f'{held[name].item()!r}')
    return held


def _check_hamiltonian(path, held, cycle):
    """Refuse a checkpoint written with another Hamiltonian on the same basis and mesh: another
    electron number, core Hamiltonian, exxdiv, auxiliary basis, or J and K. Compared are the
    electron count of the density D^k its scGW start converged to, and F^k[D] D^k in orthonormal
    orbitals, with F^k built again from what this run holds. Between two orbitals that D leaves
    empty a small overlap eigenvalue would amplify the rounding of J and K."""
    S, dm = cycle.ovlp, held['start_dm']
    count = (2.0 / len(S)) * float(sum(np.trace(d @ s).real for d, s in zip(dm, S)))
    if abs(count - cycle.cell.nelectron) > CHECKPOINT_COUNT_TOL:
        raise ValueError(f'{path}: the checkpoint holds {count:.4f} electrons per cell, this run '
                         f'{cycle.cell.nelectron}')
    here = fock_matrix_k(cycle.screening, cycle.hcore, S, dm, cycle.chi)
    off = max(float(np.abs(x.conj().T @ (f - g) @ d @ s @ x).max()) for x, f, g, d, s
              in zip(cycle.dyson.frames, here, held['start_fock'], dm, S))
    if not off < CHECKPOINT_FOCK_TOL:
        raise ValueError(f'{path}: the checkpoint is of another Hamiltonian (core Hamiltonian, '
                         f'exxdiv, auxiliary basis, or J and K): the Fock matrices of its density '
                         f'differ by {off:.1e} Ha')


def _on_grid(grid, tau, f):
    """(nk, ntau, n, n) values at a checkpoint's tau points -> at this grid's."""
    return np.stack([grid.from_tau(tau, a) for a in f])


def scgw_k(mf, vertex=False, head=False, symmetry=False, numerics=None, grid=None,
           screening=None, checkpoint=None, verbose=False):
    """
    Fully self-consistent GW from a closed-shell density-fitted KRHF/KRKS `mf`, insulator or
    metal: G is dressed at temperature 1/beta and mu set by the count every cycle, so nothing
    separates occupied from empty states; a Fermi-smeared reference is used through its orbitals
    and energies only. Returns a `KPointScGWResult`. The fixed point does not depend on the
    start; the first cycle is G0W0 on the reference's own G, with the HF part already updated.

    vertex: add the static GWGammaInf vertex, nested (module docstring), by the route
        vertex_solver: dense in the Nk n^2 pairs of a momentum sector, or by rows.
    head: add the q -> 0 head of W~ to the GW self-energy (`pbc_scgw_sigma`) and that of the
        static W0 to the vertex. Needs a three-dimensional mesh with a nonzero transfer and
        exxdiv='ewald', whose exchange head it screens. A run with 'ewald' and no head warns: the
        gap is too large by about chi (1 - eps^-1_00(q -> 0)); the total energy hardly changes.
    symmetry: read and sum only the irreducible transfers of the k-mesh's point group and time
        reversal (`pbc_symmetry`), and solve the vertex in the irreducible momentum sectors only.
        Ignored when `screening` is given: its own group is used.
    numerics: a `Numerics`; its pbc_scgw section is read.
    grid, screening: an `IRPair` of this run's beta and a `KPointDFScreening` to reuse, the latter
        of this run's crystal and k-mesh, lindep_tol and, for the head, head_shells, and for the
        vertex with all_transfers=True and this run's vertex_solver, vertex_gmres_tol and
        vertex_memory_gb. J, K and W are those of its factors.
    checkpoint: with vertex=True, an .npz file written when the scGW cycle has ended and after
        every vertex build. If it exists the run resumes from it, on its omega_max unless a grid
        is given, and goes on
        with a scGW cycle that had not converged, or that had a larger energy_tol, density_tol,
        count_tol or ir_eps than this run, or that does not say. A vertex correction of such a file
        is built again at least once, as is one of another vertex_solver, a larger vertex_gmres_tol
        or a smaller omega_max, and one that does not say, all as long as the file holds fewer than
        max_builds builds: with as many the correction is used as it is, and the flag
        'pbc_scgw_vertex_unconverged' says so; one whose GMRES had stopped short is
        flagged again where it is kept. A file of another cell, basis,
        mesh, temperature, lindep_tol, head (with it head_shells) or Hamiltonian is refused. The
        mean field may differ: only its Hamiltonian enters.
    """
    settings = numerics_or_default(numerics).pbc_scgw
    if checkpoint is not None and not vertex:
        raise ValueError('checkpoint: only a run with vertex=True writes one')
    if head and mf.exxdiv != 'ewald':
        raise ValueError(f"scgw_k: the q -> 0 head of the screened interaction screens the exchange head of "
                         f"exxdiv='ewald', and the mean field has exxdiv={mf.exxdiv!r}")
    if grid is not None and grid.beta != settings.beta:
        raise ValueError(f'scgw_k: the run has beta={settings.beta!r}, the grid handed in {grid.beta!r}')
    cell, kpts = mf.cell, np.asarray(mf.kpts)
    # where a k-point keeps fewer orbitals the arrays are filled up with zero orbitals, at a level
    # inside the IR window
    eps, C, _ = kept_orbitals(mf)
    n, top = max(len(e) for e in eps), max(e.max() for e in eps)
    eps, C = lockstep((np.array([np.pad(e, (0, n - len(e)), constant_values=top) for e in eps]),
                       np.array([np.pad(c, ((0, 0), (0, n - c.shape[1]))) for c in C])))
    # h and S are built on rank 0 and broadcast: pyscf's pseudopotential integrals are not
    # bit-reproducible, and every rank evaluates the energy that decides convergence
    shape = (len(kpts), cell.nao_nr(), cell.nao_nr())
    S, hcore = on_rank_zero(mf.get_ovlp, shape), on_rank_zero(mf.get_hcore, shape)
    flags = []
    with collecting(flags):
        if screening is not None:
            flags.extend(screening.numerical_flags + (screening.head_flags if head else []))
        else:
            screening = KPointDFScreening(mf, head=head, all_transfers=vertex, numerics=numerics,
                                          symmetry=kmesh_symmetry(cell, kpts, symmetry))
    read = (('lindep_tol',) + (('head_shells',) if head else ())
            + (('vertex_solver', 'vertex_gmres_tol', 'vertex_memory_gb') if vertex else ()))
    for name in read:
        if getattr(screening.settings, name) != getattr(settings, name):
            raise ValueError(f'scgw_k: the run has {name}={getattr(settings, name)!r}, the '
                             f'screening handed in {getattr(screening.settings, name)!r}; build '
                             'it with the numerics of the run')
    if (screening.ovlp.shape != S.shape or not np.allclose(screening.kpts, kpts)
            or np.abs(screening.ovlp - S).max() > CHECKPOINT_OVERLAP_TOL):
        raise ValueError('scgw_k: the screening handed in is of another cell, basis or k-mesh')
    if vertex and len(screening.owned) < screening.nkpts:
        raise ValueError('scgw_k: the vertex needs every transfer; build '
                         'KPointDFScreening(..., all_transfers=True)')
    if head and not screening.head:
        raise ValueError('scgw_k: head=True needs a KPointDFScreening(mf, head=True)')
    if head and screening.nkpts < 2:
        raise ValueError('scgw_k: the head needs a nonzero transfer (Nk >= 2)')

    mu = reference_chemical_potential(eps, cell.nelectron, settings.beta)
    held = _read_checkpoint(checkpoint, S, kpts, settings, head)
    if grid is None:
        omega_max = settings.omega_max
        if held is not None:
            omega_max = float(held['omega_max'])
        elif omega_max is None:
            omega_max = SCGW_WMAX_FACTOR * float(np.abs(eps - mu).max())
        grid = ir_pair(settings.beta, omega_max, settings.ir_eps)
    cycle = _Cycle(cell, grid, screening, KPointDyson(grid, S, cell.nelectron, settings), hcore,
                   S, float(lockstep(np.array([exchange_madelung(mf)]))[0]), head, settings,
                   verbose)
    if held is not None:
        _check_hamiltonian(checkpoint, held, cycle)

    def result(state, **extra):
        return KPointScGWResult(grid=grid, ovlp=S, kpts=kpts, settings=settings,
                                **dict(state, **extra))

    with collecting(flags):
        if mf.exxdiv == 'ewald' and not head:
            flag('pbc_scgw_no_head',
                 "k-point scGW without the q -> 0 head of W on an exchange with exxdiv='ewald': the band gap is too large by "
                 'about the Madelung constant times 1 - eps^-1_00(q -> 0), which vanishes only as Nk^(-1/3). Use head=True (a '
                 'three-dimensional mesh of more than one k-point) for physical band energies.', PeriodicHeadMissing)
        if held is None:
            state = cycle.converge(reference_greens_function_k(grid, eps, C, mu), mu)
        else:
            state = {key: held[f'start_{key}'] for key in _STATE}
            for key in ('energy', 'e_corr', 'e_hf_like', 'mu'):
                state[key] = float(state[key])
            for key in ('G_tau', 'sigma_tau'):
                state[key] = _on_grid(grid, held['tau'], state[key])
            # converged as this run asks for it; a file that does not say counts as not converged
            state.update(converged=bool(held.get('start_converged', False)) and _as_accurate(held, cycle),
                         history=[])
            if not state['converged']:
                state = cycle.converge(state['G_tau'], state['mu'])
        extra = {}
        if vertex:
            state, extra = _nested_vertex(cycle, state, held, checkpoint, kpts, result)
    return result(state, numerical_flags=gathered(flags), **extra)


def _nested_vertex(cycle, start, held, checkpoint, kpts, result):
    """(state, further fields of the result): vertex builds on the converged G, each followed by
    the GW cycle with the correction held, until a build changes neither the energy (energy_tol)
    nor the correction (correction_tol)."""
    grid, s = cycle.grid, cycle.settings
    state, correction, builds = start, None, []
    G_tau, mu = start['G_tau'], start['mu']
    built_at = mu
    unconverged = []        # the messages of the GMRES solves behind `correction` that stopped short
    resumed = held is not None and 'correction' in held
    stands = not resumed or _correction_stands(held, cycle)
    if resumed:
        G_tau, correction = (_on_grid(grid, held['tau'], held[key])
                             for key in ('G_tau', 'correction'))
        mu = built_at = float(held['mu'])
        builds = [{'energy': float(e), 'change': float(c)}
                  for e, c in zip(held['build_energy'], held['build_change'])]
        unconverged = [str(text) for text in held.get('build_unconverged', ())]
        if not stands:
            builds[-1]['change'] = np.inf       # a first guess, to be built again
            if cycle.verbose and is_root() and len(builds) < s.max_builds:
                print(f'  {checkpoint}: its vertex correction is of another route, less accurate, or does not say; '
                      'it is built again', flush=True)
    elif checkpoint is not None:
        _save_checkpoint(checkpoint, cycle, kpts, start, G_tau, mu, None, [])

    from_file, settled = resumed, False     # from_file: `correction` is still that of the checkpoint
    while not settled and (resumed or len(builds) < s.max_builds):
        if not resumed:
            raised = []
            with collecting(raised):
                new = (gw_gamma_inf_self_energy_k(grid, cycle.screening, G_tau, cycle.ovlp,
                                                  head=cycle.head)
                       - gw_self_energy_k(grid, cycle.screening, G_tau))
            unconverged = [f['message'] for f in gathered(raised) if f['flag'] == GMRES_FLAG]
            from_file = False
            change = (np.inf if correction is None
                      else correction_change_k(grid, new, correction, mu - built_at))
            correction, built_at = new, mu
            builds.append({'energy': np.nan, 'change': change})
            if checkpoint is not None:
                _save_checkpoint(checkpoint, cycle, kpts, start, G_tau, mu, correction, builds, unconverged)
        resumed = False
        state = cycle.converge(G_tau, mu, correction)
        G_tau, mu = state['G_tau'], state['mu']
        builds[-1]['energy'] = state['energy']
        dE = abs(state['energy'] - builds[-2]['energy']) if len(builds) > 1 else np.inf
        if cycle.verbose and is_root():
            print(f"  vertex build {len(builds)}: E = {state['energy']:.10f}  |dE| = {dE:.2e}  "
                  f"max |d correction| = {builds[-1]['change']:.2e}", flush=True)
        settled = dE < s.energy_tol and builds[-1]['change'] < s.correction_tol
    if not settled:
        change = builds[-1]['change']
        if from_file and not stands:
            why = (f': {checkpoint} holds {len(builds)} vertex builds, no fewer than max_builds={s.max_builds}, and its correction is of '
                   'another vertex_solver, less accurate than this run asks, or does not say. It was NOT built again and is used as it is. '
                   'Raise max_builds to have it built.')
        elif np.isfinite(change):
            why = f' in {s.max_builds} vertex builds (last change of the correction {change:.2e} Ha); the last iterate is used.'
        else:
            why = f' in {s.max_builds} vertex builds (there is no earlier correction to compare the last one with); the last iterate is used.'
        flag('pbc_scgw_vertex_unconverged', f'k-point scGW with the vertex did not settle{why}',
             PeriodicScGWNotConverged)
    if from_file:       # this run did no solve that could have said it
        for text in unconverged:
            flag(GMRES_FLAG, text, VertexGMRESNotConverged)
    return (dict(state, converged=settled and state['converged']),
            dict(correction=correction, builds=builds, scgw=result(start)))
