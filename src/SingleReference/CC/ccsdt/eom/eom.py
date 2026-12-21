"""EOM-CCSDT (EE/IP/EA) via generated sigma vectors, diagonalized
with pyscf's non-Hermitian Davidson (pyscf.lib.davidson_nosym1) -- the same
architecture pyscf's own eom_rccsd/eom_gccsd modules use (matvec + diagonal
preconditioner + davidson_nosym1), just built from CCSDT-level generated
equations instead of hand-derived CCSD ones. The generator,
src/CodeGeneration/generate_eom_ccsdt.py, documents the r/l amplitude storage
conventions and the bra/ket projector operator strings.

Hbar = e^{-T} H e^{T} still carries the Hamiltonian's absolute energy scale
(e.g. sigma1's leading `f(j,j)*r1(i)` term) regardless of whether the rank-0
component is in the manifold, so raw Davidson eigenvalues sit near E_cc, not
near zero -- `EOMCC.kernel` subtracts E_cc to return the physical excitation
energy / IP / EA.

r2/r3 (and l2/l3) are stored as redundant antisymmetric arrays (e.g. IP's
r2(a,i,j) = -r2(a,j,i)), the same convention T2/T3/L2/L3 already use
elsewhere in this package. Unlike the fixed-point T/Lambda iterations (whose
update formula is manifestly antisymmetric given an antisymmetric input),
Davidson's raw unit-vector guesses and its diagonal preconditioner have no
reason to respect that constraint on their own -- so every matvec here
explicitly projects both its input and output onto the antisymmetric
subspace (`_antisymmetrize`). Skipping this silently corrupts the lowest
eigenvalues: an early version of this module found a spuriously low,
highly-degenerate IP eigenvalue (0.081 Ha, 6-fold "degenerate") instead of
the correct 0.268 Ha, traced by dense-diagonalizing the raw (unprojected)
sigma matrix and comparing block-by-block against the determinant_space
oracle -- the antisymmetry-violating subspace was leaking into the low end
of the spectrum.

`tests/determinant_space.py` (exact, exponential-scaling determinant enumeration)
is a tests-only oracle to validate this generated/iterative
solver on small systems -- it is not part of the public API.
"""
from itertools import permutations

import numpy as np
import scipy.linalg
from pyscf import lib, scf

from src.Base.numerical_flags import flag
from src.SingleReference.CC.ccsdt.ground import amplitudes
from src.SingleReference.CC.ccsdt.lambdas import solver as _lambda_solver
from src.SingleReference.CC.ccsdt.integrals import build_spinorbital_integrals_from_mf, energy_denominators
from src.SingleReference.CC.ccsdt.generated.spin_orbital import ip_sigma, ea_sigma, ee_sigma
from src.SingleReference.CC.ccsdt.generated.spin_orbital import ee_density
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import (RestrictedEOMSector, RestrictedHamiltonian,
                                   spin_blocks_from_spinorbital)
from src.Base.numerics.constants import (EOM_IMAG_TOL, EOM_PAIR_CLUSTER_TOL, EOM_PAIR_MATCH_TOL, EOM_PAIR_RANK_TOL,
                                         EOM_ZERO_NORM, PRECONDITIONER_SHIFT)
from src.Base.numerics.numerics import NumericsMismatch, differing_fields, numerics_or_default

_SIGMA_MODULE = {'ip': ip_sigma, 'ea': ea_sigma, 'ee': ee_sigma}
_RANKS = (1, 2, 3)


def _antisym_pair(x, axes):
    a, b = axes
    return 0.5 * (x - x.swapaxes(a, b))


def _antisym_triple(x, axes):
    def sign(p):
        p, s = list(p), 1
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                if p[i] > p[j]:
                    s = -s
        return s
    out = np.zeros_like(x)
    base = list(range(x.ndim))
    for perm in permutations(range(3)):
        ax_map = base.copy()
        for k in range(3):
            ax_map[axes[k]] = axes[perm[k]]
        out = out + sign(perm) * x.transpose(ax_map)
    return out / 6.0


# which axis pairs/triples of each r{2,3}/l{2,3} block must be antisymmetric,
#
_ANTISYM_SPEC = {
    ('ip', 'r2'): [('pair', (1, 2))],
    ('ip', 'r3'): [('pair', (0, 1)), ('triple', (2, 3, 4))],
    ('ip', 'l2'): [('pair', (0, 1))],
    ('ip', 'l3'): [('triple', (0, 1, 2)), ('pair', (3, 4))],
    ('ea', 'r2'): [('pair', (0, 1))],
    ('ea', 'r3'): [('triple', (0, 1, 2)), ('pair', (3, 4))],
    ('ea', 'l2'): [('pair', (1, 2))],
    ('ea', 'l3'): [('pair', (0, 1)), ('triple', (2, 3, 4))],
    ('ee', 'r2'): [('pair', (0, 1)), ('pair', (2, 3))],
    ('ee', 'r3'): [('triple', (0, 1, 2)), ('triple', (3, 4, 5))],
    ('ee', 'l2'): [('pair', (0, 1)), ('pair', (2, 3))],
    ('ee', 'l3'): [('triple', (0, 1, 2)), ('triple', (3, 4, 5))],
}


def _antisymmetrize(sector, key, x):
    for kind, axes in _ANTISYM_SPEC.get((sector, key), ()):
        x = _antisym_pair(x, axes) if kind == 'pair' else _antisym_triple(x, axes)
    return x


def _canonical_mask(sector, key, shape):
    """True on the entries of an r/l block whose antisymmetric index groups
    are strictly increasing: one representative per independent amplitude."""
    idx = np.indices(shape)
    mask = np.ones(shape, dtype=bool)
    for _, axes in _ANTISYM_SPEC.get((sector, key), ()):
        for a, b in zip(axes[:-1], axes[1:]):
            mask &= idx[a] < idx[b]
    return mask


def _pair_left_right(omega_r, r_vectors, omega_l, l_vectors, dual):
    """Left vectors paired with the right ones, <L'_m|R_n> = delta_mn, or
    None for a right vector that cannot be paired.

    The right and left eigenproblems are solved separately, so within a
    degenerate eigenvalue each side returns its own basis, and the right
    solve may hold only part of a degenerate cluster. For each cluster of
    right eigenvalues (within EOM_PAIR_CLUSTER_TOL), every left vector whose eigenvalue
    lies within EOM_PAIR_MATCH_TOL is taken; with S = <L|R> (m x k), the combinations
    L' = L pinv(S)^T satisfy <L'|R> = 1 whenever the left vectors span the
    cluster's left eigenspace (S of rank k). `dual` maps a left vector to the
    right-vector layout with the metric of <L|R>."""
    omega_r = np.asarray(omega_r)
    omega_l = np.asarray(omega_l)
    order = np.argsort(omega_r)
    clusters, start = [], 0
    for i in range(1, len(order) + 1):
        if i == len(order) or omega_r[order[i]] - omega_r[order[start]] > EOM_PAIR_CLUSTER_TOL:
            clusters.append(order[start:i])
            start = i

    l_new = [None] * len(omega_r)
    for idx in clusters:
        centre = omega_r[idx].mean()
        cand = np.flatnonzero(np.abs(omega_l - centre) < EOM_PAIR_MATCH_TOL)
        if len(cand) < len(idx):
            continue
        R = np.stack([r_vectors[i] for i in idx], axis=1)            # (dim, k)
        L = np.stack([l_vectors[j] for j in cand], axis=1)           # (dim, m)
        S = np.stack([dual(l_vectors[j]) for j in cand], axis=1).T @ R
        sigma = np.linalg.svd(S, compute_uv=False)
        if sigma[-1] < EOM_PAIR_RANK_TOL * max(sigma[0], 1.0):
            continue
        Lp = L @ np.linalg.pinv(S).T
        for k, i in enumerate(idx):
            l_new[i] = Lp[:, k]
    return l_new


def _shapes(sector, no, nv):
    if sector == 'ip':
        return {'r1': (no,), 'r2': (nv, no, no), 'r3': (nv, nv, no, no, no),
                'l1': (no,), 'l2': (no, no, nv), 'l3': (no, no, no, nv, nv)}
    if sector == 'ea':
        return {'r1': (nv,), 'r2': (nv, nv, no), 'r3': (nv, nv, nv, no, no),
                'l1': (nv,), 'l2': (no, nv, nv), 'l3': (no, no, nv, nv, nv)}
    if sector == 'ee':
        return {'r1': (nv, no), 'r2': (nv, nv, no, no), 'r3': (nv, nv, nv, no, no, no),
                'l1': (no, nv), 'l2': (no, no, nv, nv), 'l3': (no, no, no, nv, nv, nv)}
    raise ValueError(f"unknown sector '{sector}'")


def _diagonal(sector, side, no, nv, eps):
    """Approximate (orbital-energy-sum) diagonal of the manifold-projected
    Hbar, for the Davidson preconditioner -- standard "bare" EOM-CC diagonal,
    exact enough to precondition, not meant to be the true Hbar diagonal."""
    eo, ev = eps[:no], eps[no:]
    n = np.newaxis
    if sector == 'ip':
        d1 = -eo
        d2 = ev[:, n, n] - eo[n, :, n] - eo[n, n, :]
        d3 = (ev[:, n, n, n, n] + ev[n, :, n, n, n]
              - eo[n, n, :, n, n] - eo[n, n, n, :, n] - eo[n, n, n, n, :])
        if side == 'l':
            d2 = d2.transpose(1, 2, 0)          # (occ,occ,vir)
            d3 = d3.transpose(2, 3, 4, 0, 1)     # (occ,occ,occ,vir,vir)
    elif sector == 'ea':
        d1 = ev
        d2 = ev[:, n, n] + ev[n, :, n] - eo[n, n, :]
        d3 = (ev[:, n, n, n, n] + ev[n, :, n, n, n] + ev[n, n, :, n, n]
              - eo[n, n, n, :, n] - eo[n, n, n, n, :])
        if side == 'l':
            d2 = d2.transpose(2, 0, 1)           # (occ,vir,vir)
            d3 = d3.transpose(3, 4, 0, 1, 2)     # (occ,occ,vir,vir,vir)
    elif sector == 'ee':
        d1 = ev[:, n] - eo[n, :]
        d2 = ev[:, n, n, n] + ev[n, :, n, n] - eo[n, n, :, n] - eo[n, n, n, :]
        d3 = (ev[:, n, n, n, n, n] + ev[n, :, n, n, n, n] + ev[n, n, :, n, n, n]
              - eo[n, n, n, :, n, n] - eo[n, n, n, n, :, n] - eo[n, n, n, n, n, :])
        if side == 'l':
            d1 = d1.transpose(1, 0)              # (occ,vir)
            d2 = d2.transpose(2, 3, 0, 1)         # (occ,occ,vir,vir)
            d3 = d3.transpose(3, 4, 5, 0, 1, 2)   # (occ,occ,occ,vir,vir,vir)
    else:
        raise ValueError(sector)
    return {1: d1, 2: d2, 3: d3}


class EOMCC:
    """Ground-state CCSDT amplitudes + per-sector Davidson EOM-CCSDT.

    mf : converged closed-shell spin-restricted pyscf mean-field.
    level : 'ccsdt' only (singles+doubles+triples manifold). EOM-CCSD is
        not in this class: use pyscf (pyscf.cc.eom_rccsd / eom_gccsd) or, for
        closed-shell excitation energies on density-fitted integrals,
        SingleReference.CC.drivers.ee.
    t_amps : optional (t1, t2, t3) to skip the amplitude solve.
    ground_state : optional restricted ground state (eom.ip_ea_restricted.RestrictedGroundState).
    numerics : the run's Numerics (None: the defaults). Its ccsdt section sets the ground solve
        (iteration('ground'): tolerance, cycles, DIIS space -- DIIS holds 2*ref_diis_space flat
        copies of (t1, t2, t3), so lower ref_diis_space, or zero it, when the solve is
        memory-bound; see amplitudes.kernel), the Lambda solve (iteration('lambda')) and the EOM
        Davidson (eom_* and sector_* fields).
    """

    # sectors whose right roots the restricted (spin-block) realization solves, which a closed-shell
    # reference allows (eom/ip_ea_restricted.py); private: the oracle tests empty it to reach the
    # spin-orbital realization of the same matrix
    _restricted_sectors = ('ip', 'ea')

    def __init__(self, mf, level='ccsdt', t_amps=None, verbose=False, ground_state=None, numerics=None):
        if level != 'ccsdt':
            raise ValueError(f"EOMCC supports level='ccsdt' only, not {level!r}; "
                             f"EOM-CCSD is pyscf's (pyscf.cc.eom_rccsd / eom_gccsd) or, density-fitted "
                             f"and closed-shell, SingleReference.CC.drivers.ee")
        if isinstance(mf, scf.uhf.UHF):
            raise ValueError("EOMCC needs a closed-shell RHF mean field: its transition "
                             "densities and polarizability assume interleaved spin orbitals")
        if ground_state is not None and t_amps is not None:
            raise ValueError("EOMCC takes t_amps or ground_state, not both")
        self.level = level
        self.numerics = numerics_or_default(numerics)
        self.ranks = _RANKS
        self.ground_state = ground_state
        self.lambda_converged = None
        self._lambda = None
        self._ground = None
        if ground_state is not None:
            # the restricted ground state feeds the restricted sectors; no spin-orbital integrals
            self.nocc, self.nvir = 2 * ground_state.ham.no, 2 * ground_state.ham.nv
            self.norb = self.nocc + self.nvir
            return
        self.ints = build_spinorbital_integrals_from_mf(mf)
        ints = self.ints
        self.nocc, self.nvir = ints['nocc'], ints['nvir']
        self.norb = self.nocc + self.nvir
        # the amplitude solve runs on first use of t1/t2/t3/e_cc/e_tot/t_converged (_spinorbital_ground)
        self._t_amps = t_amps

    def _spinorbital_ground(self):
        """The spin-orbital ground state {t1, t2, t3, t_converged, e_cc, e_tot}, solved once."""
        if self.ground_state is not None:
            raise ValueError("this EOMCC runs on a restricted ground state (ground_state=): it has no "
                             "spin-orbital amplitudes; 'ee' and left roots need EOMCC without it")
        if self._ground is not None:
            return self._ground
        ints = self.ints
        o, v = slice(None, self.nocc), slice(self.nocc, None)
        # convergence flag (numerical events are warned about and flagged); True when the
        # amplitudes were handed in
        t_converged = True
        if self._t_amps is not None:
            t1, t2, t3 = self._t_amps
        else:
            t_out = {}
            e_ai, e_abij, e_abcijk = energy_denominators(ints['fock'], self.nocc, self.nvir)
            t1 = np.zeros((self.nvir, self.nocc))
            t2 = np.zeros((self.nvir, self.nvir, self.nocc, self.nocc))
            t3 = np.zeros((self.nvir,) * 3 + (self.nocc,) * 3)
            t1, t2, t3 = amplitudes.kernel(
                t1, t2, t3, ints['fock'], ints['g'], o, v,
                e_ai, e_abij, e_abcijk, ints['hf_energy'],
                self.numerics.ccsdt.iteration('ground'), out=t_out)
            t_converged = t_out['converged']
        e_cc = amplitudes.cc_energy(t1, t2, ints['fock'], ints['g'], o, v)
        self._ground = dict(t1=t1, t2=t2, t3=t3, t_converged=t_converged, e_cc=e_cc,
                            e_tot=e_cc + ints['nuclear_repulsion'])
        return self._ground

    def __getattr__(self, name):
        # only reached when normal lookup fails: the spin-orbital integrals of a restricted ground state
        if name == 'ints' and self.__dict__.get('ground_state') is not None:
            raise ValueError("this EOMCC runs on a restricted ground state (ground_state=): it has no "
                             "spin-orbital integrals; 'ee' and left roots need EOMCC without it")
        raise AttributeError(name)

    @property
    def t1(self):
        return self._spinorbital_ground()['t1']

    @property
    def t2(self):
        return self._spinorbital_ground()['t2']

    @property
    def t3(self):
        return self._spinorbital_ground()['t3']

    @property
    def t_converged(self):
        if self.ground_state is not None:
            return self.ground_state.converged
        return self._spinorbital_ground()['t_converged']

    @property
    def e_cc(self):
        """CC electronic energy <0|e^{-T} H e^{T}|0> (Ha, without the nuclear repulsion)."""
        if self.ground_state is not None:
            return self.ground_state.e_cc
        return self._spinorbital_ground()['e_cc']

    @property
    def e_tot(self):
        if self.ground_state is not None:
            return self.ground_state.e_tot
        return self._spinorbital_ground()['e_tot']

    def lambda_amplitudes(self, verbose=False):
        """Ground-state Lambda multipliers (lam1, lam2, lam3), solved once (by the 'lambda'
        iteration of the object's Numerics.ccsdt) and cached -- needed for transition_densities()'s rho_n (which
        sandwiches the ground-state bra <(1+Lambda)|, not an EOM eigenvector).

        `lambda_converged` records whether the Lambda-CCSDT solve converged
        (it warns when it did not)."""
        if self._lambda is None:
            ints = self.ints
            o, v = slice(None, self.nocc), slice(self.nocc, None)
            e_ai, e_abij, e_abcijk = energy_denominators(ints['fock'], self.nocc, self.nvir)
            l_out = {}
            self._lambda = _lambda_solver.solve_lambda_ccsdt(
                self.t1, self.t2, self.t3, ints['fock'], ints['g'], o, v,
                e_ai, e_abij, e_abcijk, self.numerics.ccsdt.iteration('lambda'), verbose=verbose,
                out=l_out)
            self.lambda_converged = l_out['converged']
        return self._lambda

    def _pack(self, d, side, no, nv):
        return np.concatenate([d[f'{side}{r}'].ravel() for r in self.ranks])

    def _unpack(self, vec, side, no, nv):
        shapes = _shapes(self._sector, no, nv)
        out, pos = {}, 0
        for r in self.ranks:
            key = f'{side}{r}'
            shp = shapes[key]
            size = int(np.prod(shp))
            out[key] = _antisymmetrize(self._sector, key, vec[pos:pos + size].reshape(shp).copy())
            pos += size
        for r in (1, 2, 3):
            key = f'{side}{r}'
            if key not in out:
                out[key] = np.zeros(shapes[key])
        return out

    def gen_matvec(self, sector, left=False):
        """Return (matvec, diag) for one sector/side, matching pyscf's own
        eom.gen_matvec(imds, left=left) convention (see eom_rccsd.kernel)."""
        self._sector = sector
        no, nv = self.nocc, self.nvir
        o, v = slice(None, no), slice(no, None)
        f, g, t1, t2, t3 = self.ints['fock'], self.ints['g'], self.t1, self.t2, self.t3
        mod = _SIGMA_MODULE[sector]
        side = 'l' if left else 'r'
        suffix = '_left' if left else ''
        sigma_fns = [getattr(mod, f'{sector}_sigma{r}{suffix}') for r in self.ranks]

        def matvec(vec):
            amps = self._unpack(vec, side, no, nv)
            args = (amps[f'{side}1'], amps[f'{side}2'], amps[f'{side}3'], t1, t2, t3, f, g, o, v)
            out = {}
            for r, fn in zip(self.ranks, sigma_fns):
                key = f'{side}{r}'
                out[key] = _antisymmetrize(sector, key, fn(*args))
            return self._pack(out, side, no, nv)

        eps = np.diagonal(f)
        dblocks = _diagonal(sector, side, no, nv, eps)
        diag = np.concatenate([dblocks[r].ravel() for r in self.ranks])
        return matvec, diag

    def manifold_basis(self, sector, left=False):
        """(size, dim) orthonormal basis of the sector's antisymmetric
        amplitude space in the packed layout of gen_matvec: one column per
        independent amplitude. dim is the number of EOM states."""
        self._sector = sector
        no, nv = self.nocc, self.nvir
        side = 'l' if left else 'r'
        shapes = _shapes(sector, no, nv)
        positions, offset = [], 0
        for r in self.ranks:
            key = f'{side}{r}'
            mask = _canonical_mask(sector, key, shapes[key])
            positions.append(offset + np.flatnonzero(mask.ravel()))
            offset += mask.size
        positions = np.concatenate(positions)
        basis = np.zeros((offset, len(positions)))
        for col, pos in enumerate(positions):
            v = np.zeros(offset)
            v[pos] = 1.0
            v = self._pack(self._unpack(v, side, no, nv), side, no, nv)
            basis[:, col] = v / np.linalg.norm(v)
        return basis

    def manifold_dim(self, sector):
        """The number of independent amplitudes of the sector: its EOM states."""
        shapes = _shapes(sector, self.nocc, self.nvir)
        return sum(int(_canonical_mask(sector, f'r{r}', shapes[f'r{r}']).sum())
                   for r in self.ranks)

    def left_dual(self, vec):
        """An EE left vector in the right-vector layout, weighted so that
        dual(l) @ r = <L|R> = l1.r1 + l2.r2/4 + l3.r3/36 (antisymmetric
        amplitudes stored redundantly)."""
        self._sector = 'ee'
        no, nv = self.nocc, self.nvir
        amps = self._unpack(vec, 'l', no, nv)
        out = {'r1': amps['l1'].transpose(1, 0),
               'r2': amps['l2'].transpose(2, 3, 0, 1) / 4.0,
               'r3': amps['l3'].transpose(3, 4, 5, 0, 1, 2) / 36.0}
        return self._pack(out, 'r', no, nv)

    def _dense_eig(self, sector, left):
        """Every eigenpair of the sector's Hbar, projected on its
        antisymmetric amplitude space and diagonalized densely: (es, vectors,
        conv) as the Davidson returns them."""
        matvec, _ = self.gen_matvec(sector, left=left)
        basis = self.manifold_basis(sector, left=left)
        hbar = basis.T @ np.stack([matvec(b) for b in basis.T], axis=1)
        es, x = scipy.linalg.eig(hbar)
        # a degenerate eigenvalue may come out as a complex-conjugate pair
        # (x, x*): its real subspace is spanned by Re x and Im x, while the
        # real parts of the two would be one vector twice
        vs = [basis @ (x[:, n].real if es[n].imag >= 0 else x[:, n].imag)
              for n in range(len(es))]
        return np.ones(len(es), dtype=bool), es, vs

    def kernel(self, sector='ee', nroots=4, left=False, guess=None, verbose=0, targets=None, numerics=None):
        """Diagonalize sector's manifold-projected Hbar for the lowest
        `nroots` real eigenvalues via non-Hermitian Davidson. When nroots
        covers every state of the sector (manifold_dim), the projected Hbar is
        built and diagonalized densely instead: all states, every degenerate
        cluster complete.

        Hbar = e^{-T} H e^{T} still carries the Hamiltonian's absolute
        energy scale (e.g. sigma1's leading `f(j,j)*r1(i)` term) regardless
        of whether the rank-0/reference component is in the manifold, so raw
        eigenvalues sit near E_cc (~ -few to tens of Hartree), not near zero.
        Subtracting E_cc gives the physical quantity: excitation energy
        ('ee'), IP ('ip', E(N-1)-E(N) > 0 for a bound system), EA ('ea').

        Right roots of 'ip' and 'ea' come from the restricted realization
        (eom/ip_ea_restricted.py, same matrix on one M_s spin block): each spin
        state once, where the spin-orbital problem repeats a doublet twice and a
        quartet four times, and `amplitudes(n)` gives spin blocks. Left roots
        and 'ee' use the spin-orbital realization.

        The Davidson converges the eigenvalues to Numerics.ccsdt.eom_tol (Ha) within eom_max_cycle
        iterations on eom_max_space vectors, of the object's Numerics (the one it was constructed
        with). `numerics` is that same object or None: a different one is refused
        (`NumericsMismatch`, a ValueError naming the fields), since the restricted sectors are
        built once on the construction Numerics and would silently keep its settings."""
        if numerics is not None and numerics.identity() != self.numerics.identity():
            raise NumericsMismatch(
                f'EOMCC.kernel(numerics=...) differs from the Numerics this EOMCC was constructed '
                f'with ({", ".join(differing_fields(numerics, self.numerics))}); construct '
                f'EOMCC(..., numerics=...) with it instead: a sector is built once, on the '
                f'construction Numerics')
        c = self.numerics.ccsdt
        tol, max_cycle, max_space = c.eom_tol, c.eom_max_cycle, c.eom_max_space
        davidson = dict(tol=tol, max_cycle=max_cycle, max_space=max_space, verbose=verbose)
        restricted = sector in self._restricted_sectors and not left
        if targets is not None:
            if sector not in ('ip', 'ea') or left:
                raise ValueError(f"targets= follows orbitals of right 'ip'/'ea' roots, not "
                                 f"{'left ' if left else ''}{sector!r} roots")
            if not restricted:
                raise ValueError("targets= needs the restricted realization of the sector")
            return self._restricted_targets(sector, targets, davidson)
        if restricted:
            return self._restricted_roots(sector, nroots, guess, davidson, c.eom_extra_roots)
        if self.ground_state is not None:
            raise ValueError(f"this EOMCC runs on a restricted ground state (ground_state=): "
                             f"{'left ' if left else ''}{sector!r} roots need EOMCC without it")
        no, nv = self.nocc, self.nvir
        matvec, diag = self.gen_matvec(sector, left=left)
        size = diag.size
        nroots = min(nroots, size)
        dense = nroots >= self.manifold_dim(sector)

        if guess is None and not dense:
            # raw unit vectors at arbitrary flat positions are generally NOT
            # antisymmetric (e.g. a unit vector at r2(a,i,j) with i>j isn't
            # the antisymmetric combination r2(a,i,j)=-r2(a,j,i)) -- project
            # each guess through the same _unpack/_pack round trip matvec
            # uses, so Davidson's trial space starts (and, since matvec is
            # itself antisymmetry-preserving, stays) inside the physical
            # subspace. Guard against an accidental zero vector (e.g. a
            # unit vector at r2(a,i,i), whose antisymmetric projection
            # vanishes identically) by scanning to the next-lowest diagonal
            # index instead.
            side = 'l' if left else 'r'
            order = np.argsort(diag)
            guess, oi = [], 0
            while len(guess) < nroots and oi < len(order):
                v = np.zeros(size)
                v[order[oi]] = 1.0
                oi += 1
                amps = self._unpack(v, side, no, nv)
                v = self._pack(amps, side, no, nv)
                if np.linalg.norm(v) > EOM_ZERO_NORM:
                    guess.append(v / np.linalg.norm(v))

        def precond(r, e0, x0):
            return r / (e0 - diag + PRECONDITIONER_SHIFT)

        def aop(xs):
            return [matvec(x) for x in xs]

        if dense:
            conv, es, vs = self._dense_eig(sector, left)
        else:
            conv, es, vs = lib.davidson_nosym1(aop, guess, precond, nroots=nroots,
                                               tol=tol, max_cycle=max_cycle,
                                               max_space=max_space, verbose=verbose)
        es = np.atleast_1d(np.asarray(es))
        if nroots == 1 and not isinstance(vs, list):
            vs = [vs]
            conv = np.atleast_1d(conv)

        max_imag = float(np.max(np.abs(es.imag))) if np.iscomplexobj(es) else 0.0
        if max_imag > EOM_IMAG_TOL:
            # a numerical event: warned about, not refused; the
            # result says so (`EOMResult.complex_eigenvalues`)
            flag('eom_complex_eigenvalues',
                 f'EOM-{sector} eigenvalues have |Im| up to {max_imag:.2e}; '
                 f'their real parts are returned', ComplexEOMEigenvalues)

        order = np.argsort(es.real)
        omega = es.real[order] - self.e_cc
        vectors = [np.asarray(vs[i]).real for i in order]
        conv = np.asarray(conv)[order]
        if not np.all(conv):
            # davidson_nosym1's tol is an eigenvalue change, not a residual norm
            flag('eom_roots_not_converged',
                 f'EOM-{sector} Davidson left {int(np.sum(~conv.astype(bool)))} of '
                 f'{len(conv)} roots unconverged (tol {tol:.1e}, max_cycle '
                 f'{max_cycle}); EOMResult.conv says which', UnconvergedEOMRoots)
        return EOMResult(self, sector, left, omega, vectors, conv,
                         max_imag=max_imag)


    def _restricted_sector(self, sector):
        """The restricted realization of `sector` on this ground state (built once): on the
        restricted ground state when one was handed in, else on the spin blocks of the
        spin-orbital amplitudes."""
        cache = self.__dict__.setdefault('_restricted', {})
        if sector not in cache:
            gs = self.ground_state
            if gs is not None:
                cache[sector] = RestrictedEOMSector(sector, gs.ham, gs.amplitudes, gs.e_cc, self.numerics)
            else:
                cache[sector] = RestrictedEOMSector(
                    sector, RestrictedHamiltonian.from_spinorbital(self.ints),
                    spin_blocks_from_spinorbital(self.t1, self.t2, self.t3), self.e_cc, self.numerics)
        return cache[sector]

    def _restricted_targets(self, sector, targets, davidson):
        """kernel(targets=...): per target orbital the principal root (largest weight on that
        orbital's 1h/1p determinant), in the order given. IP targets are occupied spatial orbitals
        (0 .. nocc/2 - 1), EA targets virtual spatial orbitals counted from the first virtual."""
        solver = self._restricted_sector(sector)
        n_space = solver.ham.no if sector == 'ip' else solver.ham.nv
        targets = [int(t) for t in np.atleast_1d(targets)]
        bad = [t for t in targets if not 0 <= t < n_space]
        if bad:
            kind = 'occupied' if sector == 'ip' else 'virtual'
            raise ValueError(f"targets {bad} are not {kind} spatial orbitals of the {sector!r} "
                             f"sector (0 .. {n_space - 1})")
        roots = [solver.principal(t, davidson=davidson) for t in targets]
        conv = np.array([r[0] for r in roots])
        omega = np.array([r[1] for r in roots])
        if not np.all(conv):
            flag('eom_roots_not_converged',
                 f'EOM-{sector} eigenvector following left {int(np.sum(~conv))} of {len(conv)} '
                 f'target roots unconverged (tol {davidson["tol"]:.1e}, max_cycle '
                 f'{davidson["max_cycle"]}); EOMResult.conv says which', UnconvergedEOMRoots)
        result = RestrictedEOMResult(self, sector, False, omega, [r[2] for r in roots], conv,
                                     solver=solver)
        result.targets = targets
        result.weight_lead = np.array([r[3] for r in roots])
        result.weight_target = np.array([r[4] for r in roots])
        return result

    def _restricted_roots(self, sector, count, guess, davidson, extra):
        """kernel's right roots of 'ip'/'ea' on the M_s = -1/2 (IP) / +1/2 (EA) spin block: the
        `count` lowest, each spin state once (a doublet once, not twice). Dense when `count` covers
        the block; `extra` roots more are solved (Numerics.ccsdt.eom_extra_roots)."""
        solver = self._restricted_sector(sector)
        count = min(count, solver.dim)
        max_imag = 0.0
        if count >= solver.dim:
            omega, vectors, max_imag = solver.dense_roots()
            conv = np.ones(solver.dim, dtype=bool)
        else:
            # more roots than asked for: a shake-up root far below its diagonal is otherwise skipped
            guesses = (list(guess) if guess is not None else
                       solver.lowest_guesses(min(solver.dim, count + extra)))
            conv, omega, vectors = solver.lowest_roots(guesses, davidson)
        omega, vectors, conv = omega[:count], vectors[:count], conv[:count]
        if max_imag > EOM_IMAG_TOL:
            flag('eom_complex_eigenvalues',
                 f'EOM-{sector} eigenvalues have |Im| up to {max_imag:.2e}; '
                 f'their real parts are returned', ComplexEOMEigenvalues)
        if not np.all(conv):
            flag('eom_roots_not_converged',
                 f'EOM-{sector} Davidson left {int(np.sum(~conv.astype(bool)))} of '
                 f'{len(conv)} roots unconverged (tol {davidson["tol"]:.1e}, max_cycle '
                 f'{davidson["max_cycle"]}); EOMResult.conv says which', UnconvergedEOMRoots)
        return RestrictedEOMResult(self, sector, False, np.asarray(omega), vectors, conv,
                                   max_imag=max_imag, solver=solver)


class ComplexEOMEigenvalues(RuntimeWarning):
    """A non-Hermitian EOM solve that returned eigenvalues with an
    imaginary part above EOM_IMAG_TOL: the real parts are kept and the result
    is flagged (`EOMResult.complex_eigenvalues`)."""


class UnconvergedEOMRoots(RuntimeWarning):
    """The EOM Davidson stopped with some roots unconverged: they are
    returned and flagged (`EOMResult.conv` per root, `EOMResult.converged`)."""


class UnpairedEOMStates(RuntimeWarning):
    """EOM-EE states whose left eigenvector was not found, so they cannot be
    paired with their right one: their transition densities are zero and
    they are listed in `EOMResult.unpaired_states`."""


class EOMResult:
    """The roots of one EOM solve. `max_imag` is the largest |Im| of the
    eigenvalues the solver returned and `complex_eigenvalues` whether it
    exceeds EOM_IMAG_TOL: the omega kept are the real parts. `conv` is the
    Davidson's per-root convergence flag and `converged` whether all roots
    converged. `unpaired_states` (set by transition_densities) lists the
    states no left vector could be paired with."""

    def __init__(self, eomcc, sector, left, omega, vectors, conv,
                 max_imag=0.0):
        self.eomcc = eomcc
        self.sector = sector
        self.left = left
        self.omega = omega
        self.vectors = vectors
        self.conv = conv
        self.converged = bool(np.all(conv))
        self.max_imag = float(max_imag)
        self.complex_eigenvalues = self.max_imag > EOM_IMAG_TOL
        self.unpaired_states = None

    def amplitudes(self, n):
        """Unpack the n-th eigenvector into its r{1,2,3} (or l{1,2,3})
        amplitude blocks,."""
        side = 'l' if self.left else 'r'
        no, nv = self.eomcc.nocc, self.eomcc.nvir
        self.eomcc._sector = self.sector
        return self.eomcc._unpack(self.vectors[n], side, no, nv)

    def transition_densities(self, left_result=None):
        """EOM-EE transition densities for every state in this (right)
        result: rho[n](pq) = <(1+Lambda_gs)|e^-T p^dag q e^T|R_n> and
        rho_star[n](pq) = <L_n|e^-T p^dag q e^T|1>, validated to machine
        precision against the determinant_space oracle (full CCSDT, see
        tests/test_eom_ccsdt.py).

        Needs the LEFT eigenvectors of the same states; without
        `left_result` it solves for them, with a few more roots than this
        result holds (a degenerate cluster needs room past its size), and
        once more with twice as many if a state is left unpaired. Left
        vectors are paired with the right ones per eigenvalue cluster, so that
        <L_m|R_n> = delta_mn (`_pair_left_right`): within a degenerate
        cluster the two solves return unrelated bases. A state that cannot be
        paired (its left eigenspace not found) warns (`UnpairedEOMStates`),
        is listed in `unpaired_states` and gets zero transition densities.

        Returns (rho, rho_star), each shape (nstates, norb, norb).
        """
        if self.sector != 'ee':
            raise ValueError("transition_densities is only defined for the 'ee' sector")
        if self.left:
            raise ValueError("call transition_densities on the RIGHT EOMResult "
                             "(kernel('ee', left=False)), not the left one")

        eomcc = self.eomcc
        no, nv = eomcc.nocc, eomcc.nvir
        norb = eomcc.norb
        o, v = slice(None, no), slice(no, None)
        t1, t2, t3 = eomcc.t1, eomcc.t2, eomcc.t3
        lam1, lam2, lam3 = eomcc.lambda_amplitudes()
        kd = np.eye(norb)

        nstates = len(self.omega)
        if left_result is not None:
            l_vecs = _pair_left_right(self.omega, self.vectors, left_result.omega,
                                      left_result.vectors, eomcc.left_dual)
        else:
            for nleft in (nstates + 4, 2 * nstates + 8):
                left_result = eomcc.kernel('ee', nroots=nleft, left=True)
                l_vecs = _pair_left_right(self.omega, self.vectors, left_result.omega,
                                          left_result.vectors, eomcc.left_dual)
                if all(lv is not None for lv in l_vecs):
                    break
        self.unpaired_states = [n for n in range(nstates) if l_vecs[n] is None]
        if self.unpaired_states:
            flag('eom_states_unpaired',
                 f'EOM-EE: no left eigenvector pairs with the right one of '
                 f'{len(self.unpaired_states)} of {nstates} states (omega '
                 f'{np.round(self.omega[self.unpaired_states], 6).tolist()}); '
                 f'their transition densities are zero, '
                 f'EOMResult.unpaired_states lists them', UnpairedEOMStates)
        r_vecs = self.vectors
        # the ground-state CCSDT density <(1+Lambda)|e^-T p^dag q e^T|0>
        gamma = _lambda_solver.ccsdt_one_rdm(t1, t2, t3, lam1, lam2, lam3, o, v)

        rho = np.zeros((nstates, norb, norb))
        rho_star = np.zeros((nstates, norb, norb))
        for n in range(nstates):
            if l_vecs[n] is None:
                continue
            self.eomcc._sector = 'ee'
            r_amps = eomcc._unpack(r_vecs[n], 'r', no, nv)
            l_amps = eomcc._unpack(l_vecs[n], 'l', no, nv)
            r1n, r2n, r3n = r_amps['r1'], r_amps['r2'], r_amps['r3']
            l1n, l2n, l3n = l_amps['l1'], l_amps['l2'], l_amps['l3']

            rho[n, o, o] = ee_density.rho_oo(lam1, lam2, lam3, r1n, r2n, r3n, t1, t2, t3, kd, o, v)
            rho[n, v, v] = ee_density.rho_vv(lam1, lam2, lam3, r1n, r2n, r3n, t1, t2, t3, kd, o, v)
            rho[n, o, v] = ee_density.rho_ov(lam1, lam2, lam3, r1n, r2n, r3n, t1, t2, t3, kd, o, v)
            rho[n, v, o] = ee_density.rho_vo(lam1, lam2, lam3, r1n, r2n, r3n, t1, t2, t3, kd, o, v)
            # R_n's reference component, r0 = -<Lambda|R_n> (R_n is orthogonal
            # to the ground-state bra <(1+Lambda)|), nonzero for totally
            # symmetric states only: rho_n gains r0 times the ground-state density
            r0 = -(np.einsum('ia,ai->', lam1, r1n)
                   + np.einsum('ijab,abij->', lam2, r2n) / 4.0
                   + np.einsum('ijkabc,abcijk->', lam3, r3n) / 36.0)
            rho[n] += r0 * gamma

            rho_star[n, o, o] = ee_density.rho_star_oo(l1n, l2n, l3n, t1, t2, t3, kd, o, v)
            rho_star[n, v, v] = ee_density.rho_star_vv(l1n, l2n, l3n, t1, t2, t3, kd, o, v)
            rho_star[n, o, v] = ee_density.rho_star_ov(l1n, l2n, l3n, t1, t2, t3, kd, o, v)
            rho_star[n, v, o] = ee_density.rho_star_vo(l1n, l2n, l3n, t1, t2, t3, kd, o, v)

        return rho, rho_star

    def polarizability(self, dip_so, omega_grid=None):
        """Dynamic dipole polarizability tensor from the Lehmann sum:
        alpha_xy(w) = sum_n [ mu_x(0n) mu_y(n0)/(Omega_n - w)
                              + mu_y(0n) mu_x(n0)/(Omega_n + w) ].
        dip_so: (3, norb, norb) dipole integrals in the spin-orbital MO basis.
        Returns alpha, shape (len(omega_grid), 3, 3) (omega_grid defaults to
        [0.0], i.e. the static polarizability)."""
        rho, rho_star = self.transition_densities()
        mu_0n = np.einsum('xpq,npq->nx', dip_so, rho)
        mu_n0 = np.einsum('xpq,npq->nx', dip_so, rho_star)
        if omega_grid is None:
            omega_grid = np.array([0.0])
        omega_grid = np.asarray(omega_grid)
        alpha = np.zeros((len(omega_grid), 3, 3))
        for k, wv in enumerate(omega_grid):
            d1 = 1.0 / (self.omega - wv)
            d2 = 1.0 / (self.omega + wv)
            alpha[k] = (np.einsum('nx,ny,n->xy', mu_0n, mu_n0, d1)
                        + np.einsum('ny,nx,n->xy', mu_0n, mu_n0, d2))
        return alpha


class RestrictedEOMResult(EOMResult):
    """EOMResult of the restricted realization: `vectors` are packed spin-block vectors of
    `solver` (eom.ip_ea_restricted.RestrictedEOMSector), and `amplitudes(n)` unpacks them into
    its blocks (r1_a, r2_aaa, ...)."""

    def __init__(self, eomcc, sector, left, omega, vectors, conv, max_imag=0.0, solver=None):
        super().__init__(eomcc, sector, left, omega, vectors, conv, max_imag=max_imag)
        self.solver = solver

    def amplitudes(self, n):
        return self.solver.unpack(self.vectors[n])
