"""The Bethe-Salpeter matrices A and B of a crystal or slab at total momentum zero, acting on vectors of pairs; no matrix over the
pairs is made.

The matrices are those of `pbc_casida.build_bse_matrices`, for the pairs K = (i k, a k) with f_i > f_a and s_K = sqrt((f_i - f_a)/2):

    A = (E_a - E_i) + (2/N) s (a i|v|j b) s - (1/N) s (a b|W|j i) s ,     B = (2/N) s (a i|v|j b) s - (1/N) s (a j~|W|b~ i) s ,

N the number of k-points; a triplet has no term with v. Both interactions stand on interpolation points r_mu, W as one matrix for each
transfer, w^Q (`pbc_exchange_grid`). For vectors X and Y

    T^k = sum_ia phi_a(r_mu) s X^k_ia phi_i^*(r_nu)  +  the same of Y, reversed ,
    R^k = -(1/N) sum_k' w^{k'-k} T^k'  +  (2/N) delta_{mu nu} sum_lambda v_{mu lambda} sum_k' T^k'_{lambda lambda} ,
    (A X + B Y)^k_ia = (E_a - E_i) X^k_ia + s sum_{mu nu} phi_a^*(r_mu) R^k_{mu nu} phi_i(r_nu) ,

so A and B together take one convolution over the k-mesh, and the density of the exchange is the diagonal of T. For M points the
memory is N M^2 and the time of a vector N M^2 (N_occ + log N), whatever the number of virtual levels.

WHICH ORBITALS. W belongs to the mean field: its orbitals, its levels, its occupations (`static_interaction`). The pairs, their
energies and their occupations are one set of their own: the mean field's orbitals with quasiparticle levels, or the eigenvectors of
the quasiparticle Hamiltonian H_QP(k) with its eigenvalues (`quasiparticle_states`). E_a - E_i is then the whole one-body part. In
the mean field's orbitals H_QP would add its elements between bands beside the levels; in its own there are none, and no shift
is to be added either.

TIME REVERSAL. The lower half of the full problem [[A, B], [B, A]] belongs to the pairs filled the other way round, at -k with the
complex conjugates of the orbitals at k. It holds the same A only if those are states of the same energies, H(-k) = H(k)^*, and if
w^{-Q} = (w^Q)^*. `refuse_broken_time_reversal` tests it. Quasiparticle levels continued from imaginary frequencies keep it to their
continuation error alone: `quasiparticle_states` takes the mean of H(k) and H(-k)^*, and the operator that of levels handed in,
if they miss it by no more than PBC_QP_CONTINUATION_SPREAD. Beyond, the full problem and the real vectors of localized pairs
(`KPointPairs`) are refused. A alone needs no time reversal and takes such levels as given.

THE TRANSFER ZERO. The part of W at Q = 0 that acts as a constant between orthonormal orbitals, the q -> 0 head, is a number h
beside w: it lowers A by h s_K^2 on the diagonal and has no element in B, which would need a pair to be filled the other way round.
`PointInteraction.with_zero_transfer` replaces w^0 and h together; without h the head is missing, and is flagged as such. In a metal slab
the whole of w^0 is the average of W around Q = 0 (`pbc_slab_metal`), a matrix between the points that B has as well, and h is 0."""
import copy
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
from pyscf.pbc import tools
from pyscf.pbc.lib.kpts_helper import conj_mapping

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import HARTREE_TO_EV, KPOINT_TIME_REVERSAL_TOL, PBC_QP_CONTINUATION_SPREAD
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.kpoint_mean_field import only_levels, without_placeholders
from src.SingleReference.LinearResponse.casida import CasidaInstability
from src.SingleReference.Periodic.pbc_head import (is_slab, polarizability_head, refuse_head,
                                                   refuse_slab_head)
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import isdf_prepare, isdf_vq
from src.SingleReference.Periodic.pbc_isdf_gw import (fermi_surface_polarizability_q,
                                                      screened_interaction_tilde_q)
from src.SingleReference.Periodic.pbc_isdf_rpa import polarizability_q_frequency
from src.SingleReference.Periodic.pbc_occupations import (check_occupation_monotonic, fermi_level, fermi_width,
                                                          has_fermi_surface, is_integer_occupation, levels_of,
                                                          occupied_counts, pair_blocks, transition_layout)
from src.SingleReference.Periodic.pbc_qp_hamiltonian import HamiltonianUncertain, equal_levels
from src.SingleReference.Periodic.pbc_slab_metal import metal_slab, takes_the_average
from src.SingleReference.Periodic.pbc_symmetry import minus_transfer
from src.Solvers.davidson import solve_symmetric


class PairAction:
    """A and B on vectors (npair, nvec) over the pairs (k, i, a) of `transition_layout` at zero transfer, complex.

    points: the `PointExchange` with the orbitals of the pairs and w of every transfer. exchange: v (M, M), None for a triplet.
    head: h of the module docstring (Ha), 0 without one."""

    def __init__(self, points, exchange, mo_energy, mo_occ, head=0.0):
        self.points, self.exchange, self.head = points, exchange, head
        self.zero = int(np.flatnonzero((points.kconserv_pair == np.arange(points.nkpts)).all(axis=1))[0])
        levels = SimpleNamespace(nkpts=points.nkpts, mo_energy=mo_energy, mo_occ=mo_occ)
        pairs, self.offsets, self.npair = transition_layout(levels, points.kconserv_pair[self.zero])
        self.blocks = pair_blocks(pairs)
        self.gap = np.concatenate([gap for _, _, _, gap in pairs])
        weight = np.concatenate([w for _, _, w, _ in pairs])
        self.diagonal = self.gap - head * weight / 2.0           # with the head, without the other two-electron terms

    def _two_electron(self, T):
        """s phi_a^* R phi_i of the amplitudes T (nk, nvec, M, M)."""
        nk = self.points.nkpts
        R = self.points.convolve(T)
        R *= -1.0 / nk
        if self.exchange is not None:
            density = np.einsum('kvmm->vm', T)
            at = np.arange(self.points.npoints)
            R[:, :, at, at] += (2.0 / nk) * density @ self.exchange.T
        return self.points.elements(self.zero, R, self.offsets, self.blocks)

    def tamm_dancoff(self, X):
        """A X."""
        return self._act(X, None)[0]

    def full(self, X, Y):
        """(A X + B Y, B X + A Y)."""
        return self._act(X, Y)

    def _act(self, X, Y, sign=None):
        """(A X,) without Y; (A X + B Y, B X + A Y) with it; ((A + sign B) X,) with a sign."""
        out = [self.diagonal[:, None] * Z for Z in ((X,) if Y is None else (X, Y))]
        for part in self.points.batches(X.shape[1]):
            T = [self.points.amplitude(self.zero, Z[:, part], self.offsets, self.blocks) for Z in ((X,) if Y is None else (X, Y))]
            if sign is not None:
                T[0] = T[0] + sign * self.points.reversed(self.zero, T[0])
            elif Y is not None:
                back = [self.points.reversed(self.zero, t) for t in T]
                T = [T[0] + back[1], T[1] + back[0]]
            for n, t in enumerate(T):
                out[n][:, part] += self._two_electron(t)
        return out

    def refuse_unstable(self):
        """`CasidaInstability` where A + B or A - B is not positive definite, which the occupations do not guarantee: the pencil then
        may have imaginary roots, and a root of either sign may be taken for an excitation. The lowest eigenvalue of each is found
        by the package's Davidson on the real and imaginary parts; a Ritz value is an upper bound, so a negative one decides. The
        start is random vectors alone: pairs of one symmetry never reach another, and a pair that is nearly an eigenvector would end
        the search before the others are looked at. Those of small diagonal weigh most in them, as in a low eigenvector. Four roots
        and twelve vectors found a negative mode of another symmetry in 40 of 40 made-up cases, one root and four vectors in 35."""
        n, diagonal = self.npair, np.tile(self.diagonal, 2)
        start = np.random.default_rng(0).normal(size=(2 * n, min(2 * n, 12)))
        start /= np.maximum(np.abs(diagonal), np.abs(diagonal).mean())[:, None]

        for sign in (1.0, -1.0):
            def matmat(V, sign=sign):
                y = self._act(V[:n] + 1j * V[n:], None, sign)[0]
                return np.concatenate([y.real, y.imag])

            action = SimpleNamespace(matmat=matmat, matvec=lambda v, act=matmat: act(v[:, None])[:, 0])
            lowest, _, converged = solve_symmetric(action, diagonal, nroots=4, x0=start, tol_residual=1e-5,
                                                   label='stability of the periodic BSE')
            name = 'A + B' if sign > 0 else 'A - B'
            if lowest[0] <= 0.0:
                raise CasidaInstability(f'periodic Bethe-Salpeter equation: {name} is not positive definite (eigenvalue '
                                        f'{lowest[0]:.3e} Ha or lower); the reference is unstable with this W, and the full problem '
                                        'has no ordered set of excitation energies. The Tamm-Dancoff approximation needs A alone.')
            if not converged.all():
                raise CasidaInstability(f'periodic Bethe-Salpeter equation: the lowest eigenvalues of {name} did not converge (last '
                                        f'{lowest[0]:.3e} Ha), so nothing says that the full problem has real excitation energies.')


# --- W on the points, from the mean field alone ---

@dataclass(frozen=True)
class PointInteraction:
    """The interactions of a BSE on interpolation points, of the mean field `mf`.

    phi[k]: (M, nmo) its orbitals on the points. w[Q]: (M, M) the static screened interaction of every transfer kpts[Q] - kpts[0].
    exchange: (M, M) the bare one at total momentum zero. head: h (Ha), None where it is missing. coulG_fn: the Coulomb kernel, None
    for that of pyscf."""
    mf: object
    phi: tuple
    w: tuple
    exchange: np.ndarray
    kconserv_pair: np.ndarray
    head: float = None
    coulG_fn: object = None

    def with_zero_transfer(self, w, head):
        """The same with another screened interaction at zero transfer: w (M, M) and the constant h together. The flag for a missing
        head is then not raised."""
        own = list(self.w)
        own[0] = np.asarray(w)
        return replace(self, w=tuple(own), head=float(head))

    def orbitals_on_points(self, mo_coeff):
        """phi of other orbitals (nk, nao, n) in the span of the mean field's; refused where they are not. A column of zeros is a
        place without an orbital."""
        out = []
        for phi, own, new, s in zip(self.phi, self.mf.mo_coeff, mo_coeff, self.mf.get_ovlp()):
            if np.array_equal(own, new):
                out.append(phi)
                continue
            u = own.conj().T @ s @ new
            off = np.abs(u.conj().T @ u - np.diag(np.any(new, axis=0))).max()
            if off > 1e-6:
                raise ValueError(f'the orbitals of the pairs are not orthonormal combinations of the mean field\'s (deviation {off:.1e})')
            out.append(phi @ u)
        return out


def static_interaction(mf, coulG_fn=None, head=False, numerics=None, **points):
    """The `PointInteraction` of a restricted k-point mean field in the random-phase approximation, on its own orbitals, levels and
    occupations. No density-fitted integrals are made.

    points: npoints or alpha, mesh, ke_cutoff of `pbc_isdf.isdf_prepare`. coulG_fn: `pbc_slab_limit.make_coulG_slab(cell, kmesh)` for a
    slab. head: add the q -> 0 head of an insulator (`pbc_head`), or for a metal slab take the average of W around q = 0
    (`pbc_slab_metal.metal_slab`, which refuses what the self-energy refuses), as in `KPointBSE.from_integrals`. Partly filled levels
    have to be a Fermi function of the energies: the static response of the Fermi surface needs their temperature."""
    mf = without_placeholders(mf)
    cell, kpts = mf.cell, np.asarray(mf.kpts)
    e, f = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    check_occupation_monotonic(e, f)
    width = fermi_width(e, f, mf)
    if np.isnan(width) and has_fermi_surface(f):
        raise ValueError('the partly filled levels are no Fermi function of the energies, so the static response of the Fermi '
                         'surface is not known. Use Fermi smearing')
    kconserv = get_momentum_transfer_map(cell, kpts)
    term = slab = None
    if head and takes_the_average(cell, f):
        slab = metal_slab(mf, coulG_fn)
    elif head:
        (refuse_slab_head(cell, kpts, mf, coulG_fn) if is_slab(cell)
         else refuse_head(mf, 'ewald', own_kernel=coulG_fn is not None))
        term = polarizability_head(cell, kpts, mf.mo_coeff, f, kconserv, numerics_or_default(numerics).pbc_scgw.head_shells)
    ctx = isdf_prepare(cell, mf.mo_coeff, kpts, coulG_fn=coulG_fn, **points)
    phi, w, shares, fitted = ctx['X'], [], 0.0, {}
    for q in range(len(kpts)):
        Vq = isdf_vq(ctx, q, coulG_fn=coulG_fn)
        wave = None if term is None else term.plane_wave(q)
        Pi = polarizability_q_frequency(phi, e, f, kconserv, q, [0.0], plane_wave=wave)
        if width > 0.0:
            Pi[0] += fermi_surface_polarizability_q(phi, e, f, kconserv, q, 1.0 / width)
        body = Pi if wave is None else Pi[:, :-1, :-1]
        screened = screened_interaction_tilde_q(Vq, body)
        if wave is not None:
            shares = shares + term.share(q, Pi, Vq, screened)
            fitted[q] = Pi, Vq
        W = Vq + screened[0]
        w.append(0.5 * (W + W.conj().T))
        if q == 0:
            exchange = Vq
            if slab is not None:
                w[0] = slab.static_on_points(ctx, Vq, Pi[0])
    at_zero = getattr(coulG_fn, 'exchange', None)
    if at_zero is not None:
        exchange = isdf_vq(ctx, 0, coulG_fn=at_zero)
    if term is not None:
        # refuses a mesh too coarse for the fit, whose head is no correction
        term.inverse_at_zero(lambda q: fitted[q][0], {q: V for q, (_, V) in fitted.items()})
        bare = 0.0 if is_slab(cell) else tools.madelung(cell, kpts)
        head = bare + float(np.real(term.total(shares)[0]))
    elif slab is not None:
        head = 0.0                                               # all of it is in w^0
    else:
        head = None
    return PointInteraction(mf, tuple(phi), tuple(w), exchange, kconserv, head, coulG_fn)


def against_time_reversal(mf, orbitals, matrix):
    """M(k) - M(-k)^* of Hermitian matrices (nk, n, n) between the `orbitals` at each k-point, zero where there is no orbital."""
    out, matrix = [], np.array(matrix)
    there, overlap = ~np.isnan(mf.mo_energy), mf.get_ovlp()  # of all k-points in one call
    for at, own in zip(there, matrix):
        own[~at] = own[:, ~at] = 0.0
    for k, m in enumerate(conj_mapping(mf.cell, mf.kpts)):
        turn = orbitals[k].conj().T @ overlap[k] @ orbitals[m].conj()
        out.append(matrix[k] - turn @ matrix[m].conj() @ turn.conj().T)
    return np.array(out)


def refuse_broken_time_reversal(mf, energies, w=None):
    """ValueError where the full problem of the pairs of `mf` with the levels `energies` has no time reversal to rest on (module
    docstring). w: the interaction of every transfer on the points."""
    mf = without_placeholders(mf)

    def missed(values):
        return float(np.abs(against_time_reversal(mf, mf.mo_coeff, [np.diag(x).astype(complex) for x in values])).max())

    own = max(missed(np.asarray(mf.mo_energy)), missed(np.asarray(mf.mo_occ)))
    if own > KPOINT_TIME_REVERSAL_TOL:
        raise ValueError(f'the full Bethe-Salpeter problem needs states at -k that are the complex conjugates of those at k; the levels '
                         f'or occupations of this mean field miss it by {own:.1e}. The Tamm-Dancoff approximation does not need it.')
    given = missed(levels_of(mf, energies)[0])
    if given > PBC_QP_CONTINUATION_SPREAD:
        raise ValueError(f'the energies at k and -k differ by up to {given * HARTREE_TO_EV:.3f} eV, more than the '
                         f'{PBC_QP_CONTINUATION_SPREAD * HARTREE_TO_EV:.2f} eV that the full Bethe-Salpeter problem takes for the error of '
                         'their continuation. The Tamm-Dancoff approximation does not need time reversal.')
    if w is not None:
        off = max(np.abs(w[q] - w[m].conj()).max() for q, m in enumerate(minus_transfer(mf.cell, mf.kpts)))
        if off > KPOINT_TIME_REVERSAL_TOL * max(np.abs(x).max() for x in w):
            raise ValueError('the screened interaction at -Q is not the complex conjugate of that at Q, which the full '
                             'Bethe-Salpeter problem needs. Fewer interpolation points make this difference smaller: a smaller alpha, '
                             'or npoints, of static_interaction. The Tamm-Dancoff approximation does not need it.')


def quasiparticle_states(mf, h):
    """A copy of the mean field `mf` with the eigenvectors of the quasiparticle Hamiltonian `h` (`pbc_qp_hamiltonian`) as its orbitals,
    the eigenvalues as its levels, and their occupations: with a gap the lowest levels of every k-point, as many as before; else the
    Fermi function with the width and the number of electrons of `mf`.

    It gives the pairs of a BSE (`KPointPairs.from_mf`, `KPointBSE.from_points`), not its W, which stays that of `mf`. The orbitals at -k
    are the complex conjugates of those at k. H(k) and H(-k)^* differ by the error of the continuation; their mean is taken, and refused
    is a difference of more than PBC_QP_CONTINUATION_SPREAD beyond three times the `continuation` of the two levels, the larger of those at k
    and -k and in a set of equal levels, among which that error is shared. Where it is infinite, a level without an estimate
    of its error, a difference of more than PBC_QP_CONTINUATION_SPREAD is flagged 'pbc_qp_hamiltonian'."""
    mf = without_placeholders(mf)
    e, f = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    minus, there = conj_mapping(mf.cell, mf.kpts), ~np.isnan(e)
    if np.any(there != there[minus]):
        raise ValueError(f'the mean field keeps another number of orbitals at k than at -k ({there.sum(axis=1).tolist()} at its k-points), so '
                         'the orbitals at one are not the complex conjugates of those at the other')
    missed = against_time_reversal(mf, h.mo_coeff, h.matrix)
    spread = np.where(there, h.continuation, 0.0)
    for k, at in equal_levels(e):
        spread[k, at] = spread[k, at].max()
    spread = np.maximum(spread, spread[minus])
    beyond = np.abs(missed) - 3.0 * np.maximum(spread[:, :, None], spread[:, None, :])
    if beyond.max() > PBC_QP_CONTINUATION_SPREAD:
        raise ValueError(f'H(-k) is not the complex conjugate of H(k): they differ by up to {np.abs(missed).max() * HARTREE_TO_EV:.3f} eV, '
                         'more than the continuation of their levels explains')
    open_ = np.isinf(spread) & (np.abs(missed).max(axis=2) > PBC_QP_CONTINUATION_SPREAD)
    if open_.any():
        named = '; '.join(f'level {n} at k-point {k}, {np.abs(missed[k, n]).max() * HARTREE_TO_EV:.2f} eV' for k, n in np.argwhere(open_))
        flag('pbc_qp_hamiltonian', 'H(-k) is not the complex conjugate of H(k) in the elements of levels whose continuation has no estimate of '
             f'its error, so that nothing tells whether the difference is that error: {named}. The mean of the two is taken.',
             HamiltonianUncertain)
    levels, u = np.full(e.shape, np.nan), np.zeros(h.matrix.shape, complex)
    for k, at in enumerate(there):
        block = np.ix_(at, at)
        levels[k, at], u[k][block] = np.linalg.eigh((h.matrix[k] - 0.5 * missed[k])[block])
    levels = levels + h.mu
    orbitals = np.asarray(h.mo_coeff) @ u
    for k, m in enumerate(minus):
        if m > k:
            levels[m], orbitals[m] = levels[k], orbitals[k].conj()
    if is_integer_occupation(f):
        filled = np.arange(f.shape[1]) < occupied_counts(f)[:, None]
        if levels[filled].max() >= only_levels(levels[~filled]).min():
            raise ValueError('the quasiparticle levels have no gap while the mean field has one: the occupations of the pairs would '
                             'not be those of the screening. Use a mean field with smearing')
        occupations = np.where(filled, 2.0, 0.0)
    else:
        width = fermi_width(e, f, mf)
        if not width > 0.0:
            raise ValueError('the occupations of the mean field are no Fermi function, so there is no temperature for those of the '
                             'quasiparticles')
        mu = fermi_level(levels, width, f.sum() / len(f))
        occupations = np.where(there, 2.0 / (1.0 + np.exp(np.clip((levels - mu) / width, -700.0, 700.0))), 0.0)
    out = copy.copy(mf)
    out.mo_coeff, out.mo_energy, out.mo_occ = orbitals, levels, occupations
    return out
