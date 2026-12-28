"""The response of a determinant to static and slowly varying one-electron
perturbations, on the occupied-virtual pairs of any Casida problem that
conserves the spin: the singlet one of a closed shell, (nocc, nvir) pairs, or
both spins' of an unrestricted reference, one vector of the alpha then the beta
pairs (`BSE.unrestricted_response`).

A real perturbation (an electric field, a displaced nucleus) turns the
orbitals through A + B, an imaginary one (a magnetic field, a moving nucleus)
through A - B. At a frequency w the two are coupled,

    (A - B) Q - w P = h_imag
    (A + B) P - w Q = h_real ,

with Q the imaginary and P the real part of the occupied-virtual rotation. In
the Casida vectors, (X + Y)^T (X - Y) = 1,

    Q = sum_n (X - Y)_n [O_n (X - Y)_n.h_imag + w (X + Y)_n.h_real] / (O_n^2 - w^2),

so the solve is the sum over every excited state, without one of them being
computed. It exists below the lowest excitation energy.

A state whose energy a response misses can be given another one, from
experiment say (`FittedStates`): what the state adds between frequency zero and
w then reads the fitted energy, with its amplitudes, and so its moments and its
coupling to the nuclei, as computed. The static response is untouched.

A and B are the BSE's (`bse_pair_operator`), time-dependent Hartree-Fock's, or
the mean field's own (`MeanFieldPairs`). A quasiparticle Hamiltonian whose
kernel is not its own derivative couples to the field through one term more
(`unscreened_remainder`, `gauge_corrected`).
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import CASIDA_NORM_TOL
from src.Base.numerics.numerics import required_numerics
from src.Base.pyscf import cphf
from src.SingleReference.LinearResponse.block_actions import block_action
from src.SingleReference.LinearResponse.linear_response import (
    LinearResponseSolver)

#: eps_bcd, the sign of (b, c, d) as a permutation of (x, y, z)
LEVI_CIVITA = np.array([[[(b - c) * (c - d) * (d - b) / 2.0 for d in range(3)]
                         for c in range(3)] for b in range(3)])


class PairOperator:
    """(A + B) and (A - B) of a block action `apply_AB(z) -> (A z, B z)` on
    (n, *gaps.shape) amplitudes; gaps its pair diagonal."""

    def __init__(self, apply_AB, gaps):
        self.apply_AB, self.gaps = apply_AB, np.asarray(gaps, float)

    def sum_and_difference(self, z_sum, z_difference):
        """((A + B) z_sum, (A - B) z_difference), one application."""
        n = len(z_sum)
        az, bz = self.apply_AB(np.concatenate([z_sum, z_difference]))
        return az[:n] + bz[:n], az[n:] - bz[n:]


class MeanFieldPairs(PairOperator):
    """The pair operator of a restricted mean field's own response: pyscf's
    `gen_response` on symmetric densities for A + B and on antisymmetric ones,
    which feel the exact-exchange fraction alone, for A - B."""

    def __init__(self, mf):
        nocc = mf.mol.nelectron // 2
        eps = np.asarray(mf.mo_energy, float)
        self.gaps = eps[None, nocc:] - eps[:nocc, None]
        self.occ, self.vir = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
        self.real = mf.gen_response(hermi=1)
        self.imaginary = mf.gen_response(hermi=2)

    def _response(self, z, kernel, sign):
        half = np.einsum('ma,nia,ri->nmr', self.vir, z, self.occ,
                         optimize=True)
        d = 2.0 * (half + sign * half.transpose(0, 2, 1))
        v = np.asarray(kernel(d)).reshape(d.shape)
        return self.gaps * z + np.einsum('ma,nmr,ri->nia', self.vir, v,
                                         self.occ, optimize=True)

    def sum_and_difference(self, z_sum, z_difference):
        return (self._response(z_sum, self.real, 1.0),
                self._response(z_difference, self.imaginary, -1.0))


def bse_pair_operator(eps, nocc, W_aux, coeff_df=None, factors=None):
    """The singlet BSE's pair operator from its quasiparticle energies and
    static screened interaction, on the three-index factor `coeff_df` or on
    the separable `factors`; W_aux None is the bare exchange
    (time-dependent Hartree-Fock)."""
    if (coeff_df is None) == (factors is None):
        raise ValueError('bse_pair_operator: one of coeff_df and factors')
    lr = LinearResponseSolver(np.asarray(eps, float), coeff_df=coeff_df,
                              spin_mode='restricted')
    mode = 'TDHF' if W_aux is None else 'BSE'
    return PairOperator(*block_action(lr, nocc, mode, W_aux, factors))


def solve_pairs(operator, h_imag, h_real, omega, numerics, flags=None):
    """(Q, P) of the module docstring's equations, shaped like the
    right-hand sides (n, *operator.gaps.shape); omega in Hartree, one for all."""
    required_numerics(numerics, 'solve_pairs')
    h_imag, h_real = np.asarray(h_imag, float), np.asarray(h_real, float)
    omega = float(omega)
    if omega < 0.0 or omega >= operator.gaps.min():
        raise ValueError(f'solve_pairs: a frequency of {omega:.6f} Ha outside '
                         f'[0, {operator.gaps.min():.6f}), the range below the '
                         'lowest orbital gap')
    diag = np.stack([operator.gaps, operator.gaps])

    def coupling(z):
        s, d = operator.sum_and_difference(z[:, 1], z[:, 0])
        return np.stack([d - omega * z[:, 1], s - omega * z[:, 0]],
                        axis=1) - diag * z

    x = cphf.solve_many(coupling, diag, np.stack([h_imag, h_real], axis=1),
                        numerics, flags=flags)
    return x[:, 0], x[:, 1]


def state_sum(omega_n, X, Y, h_imag, h_real, omega):
    """(Q, P) of `solve_pairs` summed over the given roots, Casida vectors
    (npair, nroots) with <X|X> - <Y|Y> = 1; every root's own part along
    the leading axis: (nroots, n, *pairs) each."""
    om = np.asarray(omega_n, float)
    shape = np.shape(h_imag)
    minus, plus = (np.asarray(X) - np.asarray(Y)).T, (np.asarray(X)
                                                      + np.asarray(Y)).T
    a = minus @ np.reshape(h_imag, (shape[0], -1)).T        # (nroots, n)
    b = plus @ np.reshape(h_real, (shape[0], -1)).T
    den = (om ** 2 - omega ** 2)[:, None]
    q = (om[:, None] * a + omega * b) / den
    p = (om[:, None] * b + omega * a) / den
    full = (len(om),) + shape
    return (np.einsum('kn,kv->knv', q, minus).reshape(full),
            np.einsum('kn,kv->knv', p, plus).reshape(full))


class FittedStateResonance(RuntimeWarning):
    """A frequency at which a fitted state's enhancement is larger than its
    static share."""


class FittedStates:
    """Excited states of a pair operator that take given energies in the
    response at a frequency.

    omega, X, Y: (nroots,) and (npair, nroots), roots of the operator itself as
    `solve_bse` returns them, <X|X> - <Y|Y> = 1; all members of a degenerate
    level, or its symmetry is broken. fitted: their new energies O' (Hartree).
    With a = (X - Y).h_imag and b = (X + Y).h_real a state gives

        Q = (X - Y) [a / O + a w^2 / (O' (O'^2 - w^2)) + b w / (O'^2 - w^2)] ,

    the static share at its computed energy O. A part of h_imag that is a
    momentum follows the energy, a -> a + (O'/O - 1) (X - Y).follow in the
    enhancement: a state's momentum is its energy times its dipole, so one of
    the two moves. The other states are solved for together, on right-hand
    sides without these, so w may lie above a state given here, where the
    adiabatic picture itself is strained."""

    def __init__(self, omega, X, Y, fitted):
        self.omega = np.atleast_1d(np.asarray(omega, float))
        self.fitted = np.atleast_1d(np.asarray(fitted, float))
        self.X, self.Y = (np.asarray(v, float).reshape(-1, len(self.omega))
                          for v in (X, Y))
        if self.fitted.shape != self.omega.shape or np.any(
                np.concatenate([self.omega, self.fitted]) <= 0.0):
            raise ValueError('FittedStates: one positive fitted energy per '
                             'state')

    def check(self, operator):
        """Refuse vectors that are no normalized roots of `operator`: those of
        the Tamm-Dancoff problem, another spin or another kernel."""
        plus, minus = self.X + self.Y, self.X - self.Y
        if len(plus) != operator.gaps.size:
            raise ValueError(f'FittedStates: vectors of {len(plus)} pairs on '
                             f'an operator of {operator.gaps.size}')
        norm = np.abs(minus.T @ plus - np.eye(len(self.omega))).max()
        shape = (-1,) + operator.gaps.shape
        s, d = operator.sum_and_difference(plus.T.reshape(shape),
                                           minus.T.reshape(shape))
        miss = max(
            np.abs(got.reshape(len(self.omega), -1).T - self.omega * ref).max()
            for got, ref in ((s, minus), (d, plus)))
        if max(norm, miss) > CASIDA_NORM_TOL:
            raise ValueError(
                'FittedStates: the vectors are not normalized roots of this '
                f'operator (overlap off by {norm:.1e}, residual {miss:.1e} Ha)')

    def solve(self, operator, h_imag, h_real, omega, numerics, follow=None,
              flags=None):
        """Q of every state, shaped like the right-hand sides; follow: the
        momentum in h_imag, None for none."""
        plus, minus = self.X + self.Y, self.X - self.Y

        def rest(h, left, right):
            flat = np.reshape(h, (len(h), -1))
            return (flat - (flat @ left) @ right.T).reshape(np.shape(h))
        Q = solve_pairs(operator, rest(h_imag, minus, plus),
                        rest(h_real, plus, minus), omega, numerics,
                        flags=flags)[0]
        # again on the solution: at a computed energy the operator is
        # singular, and the vectors' own error would be divided by O - omega
        return rest(Q, plus, minus) + self.rotation(h_imag, h_real, omega,
                                                    follow, flags)

    def rotation(self, h_imag, h_real, omega, follow=None, flags=None):
        """Q of these states alone, shaped like the right-hand sides."""
        if np.any(self.fitted == omega):
            raise ValueError('FittedStates: a frequency on a fitted energy')
        near = omega ** 2 > np.abs(self.fitted ** 2 - omega ** 2)
        if near.any():
            flag('fitted_state_resonance',
                 f'frequency {omega:.6f} Ha beside or above the fitted '
                 f'energies {self.fitted[near]} Ha: the enhancement, an '
                 'expansion about the adiabatic state, exceeds the static '
                 'share', FittedStateResonance, into=flags)

        def shares(energies, h, w):
            return state_sum(energies, self.X, self.Y, h, h_real, w)[0]
        Q = (shares(self.omega, h_imag, 0.0)
             + shares(self.fitted, h_imag, omega)
             - shares(self.fitted, h_imag, 0.0)).sum(axis=0)
        if follow is not None:
            zero = np.zeros_like(h_real)
            moved = (state_sum(self.fitted, self.X, self.Y, follow, zero,
                               omega)[0]
                     - state_sum(self.fitted, self.X, self.Y, follow, zero,
                                 0.0)[0])
            Q += np.tensordot(self.fitted / self.omega - 1.0, moved, axes=1)
        return Q


# ---------------------------------------------------------------------------
# the one-electron operators
# ---------------------------------------------------------------------------

def field_operators(mol, C, origin=(0.0, 0.0, 0.0)):
    """(r, grad, l), (3, nmo, nmo) each, over the orbitals C: position,
    <p|grad|q> and <p|(r - origin) x grad|q>, the last two real and
    antisymmetric. The magnetic moment of an electron is i l / 2."""
    with mol.with_common_orig(tuple(origin)):
        r = mol.intor_symmetric('int1e_r', comp=3)
        angular = mol.intor('int1e_cg_irxp', comp=3)
    grad = mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    return tuple(np.einsum('mp,xmn,nq->xpq', C, a, C, optimize=True)
                 for a in (r, grad, angular))


def pairs_of(operator_mo, nocc):
    """(3, nocc, nvir) <a|o|i> of operators over the orbitals."""
    return np.asarray(operator_mo)[:, nocc:, :nocc].transpose(0, 2, 1)


def unscreened_remainder(mf, eps, W_aux, coeff_occ):
    """(nmo, nmo) DS = diag(eps) - h - J - S_SEX: what a diagonal
    quasiparticle Hamiltonian holds beyond the static screened exchange whose
    derivative at fixed W is the BSE kernel.

    coeff_occ: (naux, nmo, nocc), the kernel's own three-index factor with
    its second orbital occupied; W_aux None is the bare exchange. On an
    unrestricted mean field eps and coeff_occ hold both spins, and so does
    the result."""
    J = mf.get_j(mf.mol, mf.make_rdm1())
    if np.ndim(mf.mo_coeff) == 3:
        return [_remainder(mf.get_hcore() + J[0] + J[1], *of_spin, W_aux)
                for of_spin in zip(mf.mo_coeff, eps, coeff_occ)]
    return _remainder(mf.get_hcore() + J, mf.mo_coeff, eps, coeff_occ, W_aux)


def _remainder(hartree, C, eps, coeff_occ, W_aux):
    static = C.T @ hartree @ C
    screened = (coeff_occ if W_aux is None else
                np.einsum('PQ,Qpk->Ppk', W_aux, coeff_occ, optimize=True))
    static -= np.einsum('Ppk,Pqk->pq', coeff_occ, screened, optimize=True)
    rest = np.diag(np.asarray(eps, float)) - static
    return 0.5 * (rest + rest.T)


def gauge_corrected(r, grad, angular, remainder):
    """(grad, l) with the coupling of the nonlocal operator `remainder` to a
    uniform vector potential and to a uniform magnetic field, its phase taken
    along the straight line between its two points:

        grad_b - [DS, r_b] ,    l_b - eps_bcd r_c DS r_d .

    With them the response of a static quasiparticle Hamiltonian obeys
    (A - B) r = -grad between occupied and virtual orbitals, as a local
    potential's does, in a complete basis. r and angular are about one
    origin."""
    commutator = np.einsum('pq,bqs->bps', remainder, r) - np.einsum(
        'bpq,qs->bps', r, remainder)
    twisted = np.einsum('bcd,cpq,qs,dst->bpt', LEVI_CIVITA, r, remainder, r,
                        optimize=True)
    return grad - commutator, angular - twisted
