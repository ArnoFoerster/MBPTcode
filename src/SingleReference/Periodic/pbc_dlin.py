"""One-shot GWGammaInf at k-points on the Fock operator of its own linearized density matrix.

    calc = KPointDlinGWGammaInf(mf, head=True, symmetry=True)     # a converged KRHF or KRKS with GDF
    F = calc.static_fock()
    levels, energies, weights, converged = calc.qp_energies(0, F[0], 2, 2)      # at Gamma, Ha

The mean-field determinant is made semicanonical (renormalized singles, Li and Yang, J. Phys. Chem. Lett. 13, 9372
(2022)): F^k[gamma] is diagonal in its occupied and in its virtual block, and the occupied-virtual block f_ov is left.
On these orbitals the BSE excitons of every transfer give the self-energy

    Sigma_pq^k(z) = (1/nk^2) sum_{q,S,m} [al_p ca_q^* + ca_p al_q^*] / (z - w),   w = e_m(k-q) -+ Omega_S(q)

(- for m occupied), al = chi_a - chi_b / 2, and the density matrix to first order in Sigma_c + f_ov is

    D^k = D0^k + dD^k,   dD^k = residues of Sigma_pq^k(z) / ((z - e_p)(z - e_q)) and of f_ov below mu.

The quasiparticle energies are the roots of F^k[D] + Sigma_c^k(z). At nk = 1 this is the molecular scheme.

The BSE at transfer q takes its antiresonant pairs from the orbitals at -k and reads them as the complex conjugates of
those at k. An eigensolver does not promise that, so `semicanonical_kpts` builds the orbitals that way.

Orbitals, amplitudes, excitons and integrals of two runs must not be joined: every diagonalization chooses the phases, and
the mixing of degenerate levels, anew. To put two runs on the same orbitals, hand the `start` of the first to the second.

`updated_start` turns the corrected Fock operator F^k[D0 + dD] into the next start, for the screening, the vertex, the
Green's function and the density matrix alike. A fixed point of this update no longer depends on the mean field.

head=True adds the q -> 0 head of the screened interaction (`pbc_head`). Without it the exchange carries the exxdiv
correction and the correlation does not, an error of the gap that vanishes only as nk^(-1/3).

The BSE takes the levels of F with exxdiv='ewald', whose occupied members lie lower by the Madelung constant chi. The
attraction that belongs with them is W with its head, -chi eps^-1_00(q -> 0, 0) on the diagonal of A. Without the head it is
missing, and every excitation energy is too high by at least chi eps^-1_00 (exactly that without de-excitations).
"""
import time
from dataclasses import dataclass

import numpy as np
from pyscf.pbc import scf as pbcscf
from pyscf.pbc.lib.kpts_helper import conj_mapping

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (PBC_DLIN_SAME_LEVEL_TOL, PBC_DLIN_START_BROADENING, PBC_DLIN_START_POLES,
                                         QP_WINDOW_Z_MIN)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.linear_algebra.orthogonalization import real_span
from src.Base.utils.parallel.mpi_grid import broadcast, current_comm, reduce_sum
from src.SingleReference.Periodic.pbc_amplitudes import (
    get_chi_a, get_chi_b_vertex, project_XpY)
from src.SingleReference.Periodic.pbc_casida import build_bse_matrices
from src.SingleReference.Periodic.pbc_exchange_grid import GridExchange
from src.SingleReference.Periodic.pbc_head import DielectricHead, with_static_head
from src.SingleReference.Periodic.pbc_head_limit import PeriodicHeadMissing
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_occupations import kept_orbitals, occupied_counts, transition_layout
from src.SingleReference.Periodic.pbc_riccati import (SpaceTimeSubspace, local_excitons, static_screening,
                                                         uniform_points)
from src.SingleReference.Periodic.pbc_self_energy import q_grid
from src.SingleReference.Periodic.pbc_symmetry import KMeshSymmetry, OrbitalStars
from src.Solvers.qp_equation import PoleSum, find_qp_root, quasiparticle_weight


class PeriodicQPNotConverged(RuntimeWarning):
    """A quasiparticle root of the k-point one-shot route did not converge."""


class PeriodicQPLowWeight(RuntimeWarning):
    """No root with a weight in (0.5, 1] was found for a level of the k-point one-shot route."""


class PeriodicQPSharedRoot(RuntimeWarning):
    """Two levels of the k-point one-shot route ended on the same quasiparticle root."""


@dataclass
class SemicanonicalStart:
    """Semicanonical orbitals per k in the form `PBCDFIntegrals.from_scf` reads; f_ov[k] is <i|F|a>, F with the exchange
    divergence treatment exxdiv, which the energies belong to."""
    with_df: object
    kpts: np.ndarray
    mo_coeff: np.ndarray
    mo_energy: np.ndarray
    mo_occ: np.ndarray
    f_ov: list
    exxdiv: str


class FockBuilder:
    """F^k[D] = h + J[D] - K[D]/2 in the AO basis with the mean field's h and GDF, one exxdiv for every density."""

    def __init__(self, mf, exxdiv='ewald'):
        self.rhf = pbcscf.KRHF(mf.cell, mf.kpts, exxdiv=exxdiv)
        self.rhf.with_df = mf.with_df
        self.exxdiv = exxdiv
        self.hcore = np.asarray(mf.get_hcore())

    def __call__(self, C, D):
        """F^k of the MO densities D[k] (occupation 1 per spatial orbital) over the orbitals C[k]."""
        dm = np.array([2.0 * c @ d @ c.conj().T for c, d in zip(C, D)], dtype=np.complex128)
        vj, vk = self.rhf.get_jk(self.rhf.cell, dm, hermi=1)
        return self.hcore + np.asarray(vj) - 0.5 * np.asarray(vk)


def determinant_density(nocc, nmo):
    """D0[k] = 1 on the occupied diagonal."""
    return [np.diag((np.arange(nmo) < n).astype(float)) for n in nocc]


def semicanonical_kpts(mf, fock):
    """The mean field's determinant with F^k[gamma] diagonal in the occupied and in the virtual block, C(-k) = C(k)^*.
    The orbitals are those the mean field kept (`kept_orbitals`), as many at every k-point."""
    _, C0, mo_occ = kept_orbitals(mf)
    counts = sorted({c.shape[1] for c in C0})
    if len(counts) > 1:
        raise ValueError(f'the mean field keeps between {counts[0]} and {counts[-1]} orbitals at a k-point (near-linearly '
                         'dependent basis); one-shot GWGammaInf at k-points needs the same number at each')
    C0, mo_occ = np.array(C0), np.array(mo_occ)
    nk, nmo = C0.shape[0], C0.shape[2]
    nocc = occupied_counts(mo_occ)
    F = fock(C0, determinant_density(nocc, nmo))
    S = np.asarray(mf.get_ovlp())
    minus = conj_mapping(mf.cell, mf.kpts)
    C = np.zeros(C0.shape, dtype=np.complex128)
    e = np.zeros((nk, nmo))
    f_ov = [None] * nk
    for k in range(nk):
        if minus[k] < k:
            C[k], e[k], f_ov[k] = C[minus[k]].conj(), e[minus[k]], f_ov[minus[k]].conj()
            continue
        n = nocc[k]
        blocks = [C0[k][:, :n], C0[k][:, n:]]
        Fk = F[k]
        if minus[k] == k:
            blocks, Fk = [real_span(b, S[k]) for b in blocks], Fk.real
        parts = [np.linalg.eigh(b.conj().T @ Fk @ b) for b in blocks]
        co, cv = (b @ U for b, (_, U) in zip(blocks, parts))
        C[k], e[k] = np.hstack([co, cv]), np.concatenate([parts[0][0], parts[1][0]])
        f_ov[k] = co.conj().T @ Fk @ cv
    return SemicanonicalStart(mf.with_df, np.asarray(mf.kpts), C, e, mo_occ, f_ov, fock.exxdiv)


def canonical_kpts(start, F, fock, nocc, minus):
    """The start whose orbitals and energies are the eigenvectors and eigenvalues of F[k], given over start's orbitals
    (which obey C(-k) = C(k)^*); f_ov is the occupied-virtual block of the Fock operator of the new determinant."""
    C, e = np.zeros_like(start.mo_coeff), np.zeros_like(start.mo_energy)
    for k in range(len(C)):
        if minus[k] < k:
            C[k], e[k] = C[minus[k]].conj(), e[minus[k]]
            continue
        # the orbitals are real where k is its own inverse
        e[k], U = np.linalg.eigh(F[k].real if minus[k] == k else F[k])
        C[k] = start.mo_coeff[k] @ U
    F_det = fock(C, determinant_density(nocc, C.shape[2]))
    f_ov = [c[:, :n].conj().T @ f @ c[:, n:] for c, f, n in zip(C, F_det, nocc)]
    return SemicanonicalStart(start.with_df, start.kpts, C, e, start.mo_occ, f_ov, fock.exxdiv)


def transfer_poles(dfints, exciton, W_all, kp, q, chi_b=None):
    """(w, s, ca, al) of the part of Sigma at kp from the excitons (Omega, X, Y) of transfer q, over the poles
    K = (S, m): position w, s = +1 for m occupied and -1 for m virtual, and the amplitudes (K, p), scaled so that
    Sigma_pq = sum_K (al_p ca_q^* + ca_p al_q^*) / (z - w). chi_b: the vertex amplitude, if it is already there."""
    Omega, X, Y = exciton
    km = dfints.kpoint_minus_q(q, kp)
    rho = project_XpY(dfints, dfints.kconserv_pair[q], X, Y)
    ca = get_chi_a(dfints, q, rho, kp).transpose(0, 2, 1)
    al = ca - 0.5 * (sum(get_chi_b_vertex(dfints, q, W_all, X, Y, kp)) if chi_b is None else chi_b)
    s = np.where(np.arange(dfints.nmo) < dfints.nocc[km], 1.0, -1.0)
    w = dfints.mo_energy[km][None, :] - s[None, :] * Omega.real[:, None]
    scale = np.sqrt(q_grid(dfints)[1][q] / dfints.nkpts)
    return (w.ravel(), np.tile(s, len(Omega)),
            scale * ca.reshape(-1, dfints.nmo), scale * al.reshape(-1, dfints.nmo))


def pole_matrix(al, ca, left, right):
    """sum_K left_Kp right_Kq (al_p ca_q^* + ca_p al_q^*)."""
    return (al * left).T @ (ca * right).conj() + (ca * left).T @ (al * right).conj()


def linearized_density(e, n, poles):
    """First-order density matrix (MO basis) of the self-energy `poles` of `transfer_poles` at a k-point with energies e
    and n occupied levels. Linear in the poles; the trace of the full sum vanishes over the k-mesh."""
    w, s, ca, al = poles
    nmo = len(e)
    eo, ev = e[None, :n], e[None, n:]
    dD = np.zeros((nmo, nmo), dtype=np.complex128)
    below, above = s > 0, s < 0
    wb, wa = w[below, None], w[above, None]
    cb, ab, cv, av = ca[below], al[below], ca[above], al[above]
    g = 1.0 / (wa - eo)
    dD[:n, :n] = -pole_matrix(av[:, :n], cv[:, :n], g, g)
    g = 1.0 / (wb - ev)
    dD[n:, n:] = pole_matrix(ab[:, n:], cb[:, n:], g, g)
    # occupied-virtual: the poles below mu enter at e_a, those above at e_i
    g = 1.0 / (ev - wb)
    num = ab[:, :n].T @ (cb[:, n:] * g).conj() + cb[:, :n].T @ (ab[:, n:] * g).conj()
    g = 1.0 / (eo - wa)
    num += (av[:, :n] * g).T @ cv[:, n:].conj() + (cv[:, :n] * g).T @ av[:, n:].conj()
    dD[:n, n:] = num / (e[:n, None] - e[None, n:])
    dD[n:, :n] = dD[:n, n:].conj().T
    return dD


def singles_density(e, f_ov):
    """First-order density matrix of the static occupied-virtual block: D_ia = f_ia / (e_i - e_a)."""
    n = f_ov.shape[0]
    dD = np.zeros((len(e), len(e)), dtype=np.complex128)
    dD[:n, n:] = f_ov / (e[:n, None] - e[None, n:])
    dD[n:, :n] = dD[:n, n:].conj().T
    return dD


def _newton_root(e, w, ca, al, x, v, settings):
    """(energy, weight, converged, eigenvector) of the root of e + Sigma(x) that Newton reaches from x, following the
    vector v."""
    slope = 0.0
    for _ in range(settings.root_steps):
        g = 1.0 / (x - w[:, None])
        val, vec = np.linalg.eigh(np.diag(e) + pole_matrix(al, ca, g, 1.0))
        pick = np.argmax(np.abs(vec.conj().T @ v))
        v = vec[:, pick]
        slope = -(v.conj() @ pole_matrix(al, ca, g, g) @ v).real
        step = (val[pick] - x) / (1.0 - slope)
        x += step
        if abs(step) < settings.root_tol:
            return x, 1.0 / (1.0 - slope), True, v
    return x, 1.0 / (1.0 - slope), False, v


def _strongest_poles(residue, w, level):
    """(residues, poles, level) of a diagonal quasiparticle equation on its PBC_DLIN_START_POLES strongest poles. The others
    shift the level by their sum at the level, each smoothed over PBC_DLIN_START_BROADENING so that a weak pole on top of the
    level does not count. With no more poles than that, the equation as it is."""
    if len(w) <= PBC_DLIN_START_POLES:
        return residue, w, level
    order = np.argsort(-np.abs(residue), kind='stable')
    kept, rest = np.sort(order[:PBC_DLIN_START_POLES]), order[PBC_DLIN_START_POLES:]
    d = level - w[rest]
    return residue[kept], w[kept], level + np.sum(residue[rest] * d / (d ** 2 + PBC_DLIN_START_BROADENING ** 2))


def qp_root(e, w, ca, al, j, settings):
    """(energy, weight, converged) of the quasiparticle root of e + Sigma(x) of level j, e and Sigma in the basis of the
    levels e; one level is the diagonal quasiparticle equation.

    Newton from e_j ends on the quasiparticle unless a pole of Sigma lies close by; then it can end on a satellite, which
    solves the equation too. After a root whose weight is not in (0.5, 1], or none, Newton starts once more, from the
    root of largest weight of level j's diagonal equation on its strongest poles (`_strongest_poles`, `find_qp_root`).
    Energy and weight always come from Newton on all poles. The second root replaces the first if that one did not converge or
    has no valid weight, or if it has more weight on level j. A first root of weight above 1, as poles of negative residue
    make it, is no satellite: only a root with more than half its weight on level j replaces it. Otherwise the first root
    stays, and `qp_energies` warns of its weight.

    This is a better start and not a complete search: for coupled levels, and for one level with more than
    PBC_DLIN_START_POLES poles, a root of larger weight can remain unseen."""
    unit = np.eye(len(e), dtype=np.complex128)[j]
    first = _newton_root(e, w, ca, al, e[j], unit, settings)
    if first[2] and quasiparticle_weight(first[1]):
        return first[:3]
    residue = 2.0 * (al[:, j] * ca[:, j].conj()).real
    strong, at, level = _strongest_poles(residue, w, e[j])
    start = find_qp_root(PoleSum(strong, at, level, tol=settings.root_tol), level,
                         label=f'the start for the level at {e[j]:.6f} Ha').w
    if not np.isfinite(start):
        return first[:3]
    second = _newton_root(e, w, ca, al, start, unit, settings)
    here, there = (r[1] * abs(r[3][j]) ** 2 for r in (first, second))
    if first[2] and first[1] > 1.0:
        here = QP_WINDOW_Z_MIN
    elif not (first[2] and quasiparticle_weight(first[1], 0.0)):
        here = 0.0
    better = second[2] and quasiparticle_weight(second[1], 0.0) and there > here
    return (second if better else first)[:3]


def shared_roots(e, w, ca, al, x, z, ok):
    """Which of the converged roots x (weights z) of e + Sigma(x) belong to more levels than there are eigenvectors at that
    energy. Degenerate levels have one each and do not count."""
    out = np.zeros(len(x), dtype=bool)
    for i in np.flatnonzero(ok):
        levels = np.sum(ok & (np.abs(x - x[i]) <= PBC_DLIN_SAME_LEVEL_TOL))
        if levels > 1:
            val = np.linalg.eigvalsh(np.diag(e) + pole_matrix(al, ca, 1.0 / (x[i] - w[:, None]), 1.0))
            # an eigenvalue moves 1 / Z times as fast against x as the root does
            out[i] = levels > np.sum(np.abs(val - x[i]) <= PBC_DLIN_SAME_LEVEL_TOL * max(1.0, 1.0 / abs(z[i])))
    return out


class KPointDlinGWGammaInf:
    """One-shot GWGammaInf at k-points from a converged KRHF or KRKS with GDF, with the static part F[D0 + dD].

    exxdiv: the exchange divergence treatment of every Fock build (start, density correction and quasiparticles).
    head: add the q -> 0 head of the screened interaction (needs exxdiv='ewald' and more than one k-point). Without it a run
    with exxdiv='ewald' warns: its excitation energies and gaps are good for comparing two routes only.
    start: a `SemicanonicalStart` to use in place of the mean field's own determinant (`updated_start`); one of another
    exxdiv is refused, because its energies are not the levels of this run's Fock operator.
    symmetry: use the point group of the k-mesh (`pbc_symmetry`), otherwise time reversal alone. The excitons are solved
    at the irreducible transfers (`excitons` is None at the others), and the self-energy poles at one pair (k, q) per
    orbit. The mean field must have the symmetry of the crystal.
    keep_poles: hold the poles of every pair between the density matrix and the quasiparticle energies, which saves
    making them twice; by default with symmetry or pbc_dlin.per_orbital, where they are few.
    numerics: a `Numerics`. pbc_dlin.per_orbital solves the BSE in a space-time subspace (`pbc_riccati`), None in the whole
    pair space; pbc_dlin.points_per_orbital applies the screened exchange of the BSE and of the vertex on interpolation
    points with FFTs over the k-mesh (`pbc_exchange_grid`), for large cells.

    Under `mpi_grid.distributed(comm)` the transfers of the BSE and then the pairs (k, q) are spread over the ranks. Every
    rank holds the integrals, takes rank 0's orbitals, and must make the same calls.
    """

    def __init__(self, mf, exxdiv='ewald', head=False, start=None, symmetry=False, keep_poles=None,
                 numerics=None):
        if head and exxdiv != 'ewald':
            raise ValueError("the q -> 0 head of W screens the exchange head of exxdiv='ewald'")
        if start is not None and start.exxdiv != exxdiv:
            raise ValueError(f'the start was made with exxdiv={start.exxdiv!r}, the run has exxdiv={exxdiv!r}')
        if exxdiv == 'ewald' and not head:
            flag('pbc_dlin_no_head',
                 "k-point one-shot GWGammaInf without the q -> 0 head of W on levels with exxdiv='ewald': every excitation "
                 'energy is too high by about the Madelung constant times eps^-1_00(q -> 0), and the gaps are off in the same '
                 'order. Use head=True (a three-dimensional mesh of more than one k-point) for physical numbers.',
                 PeriodicHeadMissing)
        numerics = numerics_or_default(numerics)
        self.settings = settings = numerics.pbc_dlin
        if settings.points_per_orbital is not None and keep_poles is False:
            raise ValueError('pbc_dlin.points_per_orbital needs kept poles')
        self.comm = current_comm()
        self.rank, self.size = (0, 1) if self.comm is None else (self.comm.Get_rank(), self.comm.Get_size())
        self.fock = FockBuilder(mf, exxdiv)
        self.minus = conj_mapping(mf.cell, mf.kpts)
        self.start = self._shared_start(semicanonical_kpts(mf, self.fock) if start is None else start)
        group = KMeshSymmetry(mf.cell, mf.kpts) if symmetry else KMeshSymmetry.time_reversal_only(mf.cell, mf.kpts)
        self.stars = OrbitalStars(group, self.start.mo_coeff, self.start.mo_energy, occupied_counts(self.start.mo_occ),
                                  np.asarray(mf.get_ovlp()), settings.symmetry_break_max)
        self.irreducible, self.transfers = group.irreducible, group.transfer_irreducible
        self.walls, clock = {}, time.perf_counter()

        def lap(name):
            nonlocal clock
            now = time.perf_counter()
            self.walls[name], clock = now - clock, now

        self.dfints = PBCDFIntegrals.from_scf(mf.cell, self.start)
        lap('integrals')
        self.W_all = static_screening(self.dfints)
        self.head = DielectricHead(self.dfints, self.start.mo_coeff, numerics.pbc_scgw.head_shells,
                                   group.transfer_rep) if head else None
        if head:
            self.dfints, self.W_all, self.eps_inverse = with_static_head(self.dfints, self.W_all, self.head)
        lap('screening')
        self.exchange = None
        if settings.points_per_orbital is not None:
            self.exchange = GridExchange(self.dfints, self.W_all, self.start.mo_coeff, uniform_points(mf.cell, settings.exchange_spacing),
                                         settings)
            lap('exchange_fit')
        self.excitons = self._solve_excitons()
        lap('excitons')
        pairs = self.stars.pairs()
        if self.exchange is None:
            self._mine = pairs[self.rank::self.size]
        else:                                    # one convolution serves every k-point of a transfer
            order = {q: i for i, q in enumerate(self.transfers)}
            self._mine = [pair for pair in pairs if order[pair[1]] % self.size == self.rank]
        if keep_poles is None:
            keep_poles = symmetry or settings.per_orbital is not None
        self._kept = {} if keep_poles else None
        self.dD = self._density_correction()
        lap('density')

    def _shared_start(self, start):
        """Rank 0's start on every rank."""
        if self.size > 1:
            start.mo_coeff, start.mo_energy, start.f_ov = broadcast((start.mo_coeff, start.mo_energy, start.f_ov), self.comm)
        return start

    def _solve_excitons(self):
        """(Omega, X, Y) at the irreducible transfers, on every rank."""
        sub = None if self.settings.per_orbital is None else SpaceTimeSubspace(
            self.dfints, self.start.mo_coeff, self.settings, exchange=self.exchange)
        out = [None] * self.dfints.nkpts
        for i, q in enumerate(self.transfers):
            if i % self.size == self.rank:
                # the levels of F with its exxdiv, which the head in dfints and W belongs with
                out[q] = (local_excitons(*build_bse_matrices(self.dfints, q, self.W_all, mo_energy=self.dfints.mo_energy))
                          if sub is None else sub.solve(q, self.W_all))
        for i, q in enumerate(self.transfers):
            out[q] = broadcast(out[q], self.comm, root=i % self.size)
        return out

    def _pair_poles(self, k0, q0):
        """`transfer_poles` of the pair (k0, q0)."""
        if self._kept is not None and (k0, q0) in self._kept:
            return self._kept[k0, q0]
        if self.exchange is not None:
            _, X, Y = self.excitons[q0]
            kpts = [k for k, q in self._mine if q == q0]
            offsets = transition_layout(self.dfints, self.dfints.kconserv_pair[q0])[1]
            for k, chi_b in self.exchange.vertex(q0, X, Y, offsets, kpts).items():
                self._kept[k, q0] = transfer_poles(self.dfints, self.excitons[q0], self.W_all, k, q0, chi_b)
            return self._kept[k0, q0]
        poles = transfer_poles(self.dfints, self.excitons[q0], self.W_all, k0, q0)
        if self._kept is not None:
            self._kept[k0, q0] = poles
        return poles

    def _targets(self, kpts):
        """{(k0, q0): [(s, k), ...]}: the pairs of this rank, and which k of kpts each one feeds under which operation."""
        out = {pair: [] for pair in self._mine}
        for k in kpts:
            for q in range(self.dfints.nkpts):
                s, *pair = self.stars.source(k, q)
                if tuple(pair) in out:
                    out[tuple(pair)].append((s, k))
        return out

    def _density_correction(self):
        """dD of Sigma_c and of f_ov at every k-point."""
        d, nmo = self.dfints, self.dfints.nmo
        share = np.zeros((d.nkpts, nmo, nmo), dtype=np.complex128)
        for (k0, q0), targets in self._targets(self.irreducible).items():
            part = linearized_density(d.mo_energy[k0], d.nocc[k0], self._pair_poles(k0, q0))
            for s, k in targets:
                share[k] += self.stars.matrix(s, k0, part)
        reduce_sum(share, self.comm)
        return self.stars.unfold({k: share[k] + singles_density(self.start.mo_energy[k], self.start.f_ov[k])
                                  for k in self.irreducible})

    def static_fock(self, corrected=True):
        """F^k in the semicanonical MO basis, of D0 + dD, or of the determinant alone."""
        D = determinant_density(self.dfints.nocc, self.dfints.nmo)
        if corrected:
            D = [d + dd for d, dd in zip(D, self.dD)]
        C = self.start.mo_coeff
        return broadcast([c.conj().T @ F @ c for c, F in zip(C, self.fock(C, D))], self.comm)

    def updated_start(self):
        """The start made of the eigenvectors and eigenvalues of F[D0 + dD]."""
        return canonical_kpts(self.start, self.static_fock(), self.fock, self.dfints.nocc, self.minus)

    def poles(self, kp, T):
        """(w, ca, al) of Sigma_c at kp without the head, over the levels sum_p |p> T_pj^*."""
        rows = [(np.zeros(0), np.zeros((0, T.shape[1]), complex), np.zeros((0, T.shape[1]), complex))]
        for (k0, q0), targets in self._targets([kp]).items():
            if targets:
                w, _, ca, al = self._pair_poles(k0, q0)
                rows += [(w, self.stars.amplitudes(s, k0, ca, T), self.stars.amplitudes(s, k0, al, T)) for s, _ in targets]
        rows = [tuple(np.concatenate(part) for part in zip(*rows))]
        if self.size > 1:
            rows = self.comm.allgather(rows[0])
        return tuple(np.concatenate(part) for part in zip(*rows))

    def qp_energies(self, kp, F_mo, n_occ, n_virt, coupled=True, n_solve=None):
        """Quasiparticle energies at kp of the n_occ highest occupied and n_virt lowest virtual eigenvectors of F_mo:
        (levels, energies, weights, converged), each by `qp_root`. coupled: Sigma keeps its elements between these
        levels. n_solve: solve only the levels nearest the gap, this many on either side (default all of them)."""
        n = self.dfints.nocc[kp]
        level, U = broadcast(np.linalg.eigh(F_mo), self.comm)
        keep = np.arange(max(0, n - n_occ), min(len(level), n + n_virt))
        T = U[:, keep].conj()
        poles = [self.poles(kp, T)]
        if self.head is not None:
            poles.append(self.head.self_energy_poles(self.excitons, kp, T))
        w, ca, al = (np.concatenate(part) for part in zip(*poles))
        e = level[keep]
        solve = np.arange(len(keep))
        if n_solve is not None:
            solve = solve[(keep >= n - n_solve) & (keep < n + n_solve)]
        if coupled:
            roots = [qp_root(e, w, ca, al, j, self.settings) for j in solve]
        else:
            roots = [qp_root(e[[j]], w, ca[:, [j]], al[:, [j]], 0, self.settings) for j in solve]
        x, z, ok = (np.array(part) for part in zip(*roots))
        if not ok.all():
            flag('pbc_dlin_qp_unconverged',
                 f'k-point one-shot GWGammaInf: {np.sum(~ok)} quasiparticle roots at k-point {kp} did not converge in '
                 f'{self.settings.root_steps} Newton steps; the last iterates are returned.', PeriodicQPNotConverged)
        low = ok & ~np.array([quasiparticle_weight(value) for value in z])
        if low.any():
            flag('pbc_dlin_qp_low_weight',
                 f'k-point one-shot GWGammaInf: no root with a weight in ({QP_WINDOW_Z_MIN}, 1] was found for {np.sum(low)} '
                 f'levels at k-point {kp}; the roots found are returned (the first has weight {z[low][0]:.4g} at '
                 f'{x[low][0]:.6f} Ha). Up to {QP_WINDOW_Z_MIN} the level has no quasiparticle; above 1 the self-energy has '
                 'poles of negative residue near by, and the root is still that of the level.', PeriodicQPLowWeight)
        shared = shared_roots(e, w, ca, al, x, z, ok) if coupled else np.zeros(len(x), dtype=bool)
        if shared.any():
            flag('pbc_dlin_qp_shared_root',
                 f'k-point one-shot GWGammaInf: {np.sum(shared)} levels at k-point {kp} ended on roots they share (the first '
                 f'at {x[shared][0]:.6f} Ha), so at least one of them is not at its own root.', PeriodicQPSharedRoot)
        return e[solve], x, z, ok
