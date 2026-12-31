"""The amplitude half of the nuclear derivative of a quantity that reads the
amplitudes of a Casida root: the response of the root's amplitudes, folded
through the excited-state chain. A bilinear element between two Tamm-Dancoff
roots takes it (`properties.spin_vibronic`), and a state-specific solvent term,
which is quadratic in the root's own density (`one_shot_solvation`), on the
Tamm-Dancoff form and on the full BSE.

THE RESPONSE. A root X_n of the real symmetric A (one spin, one geometry) is
normalized, so its derivative has no component along itself and

    dX_n/dR = -(A - Omega_n)^+ (1 - X_n X_n^T) (dA/dR) X_n,

the pseudo-inverse taken on the complement of X_n. An element V = X_n . b
(b = dV/dX_n, the element's own right-hand side, held fixed) then moves by

    (dX_n/dR) . b = z^T (dA/dR) X_n,   z = -(A - Omega_n)^+ (1 - X_n X_n^T) b,

which is the interstate numerator d<z|H|n>/dR of the derivative coupling
(`ReverseFold.interstate_gradient_of`) with the bra z in place of a root:
one reverse fold, through the quasiparticles, the screening, the reaction
field and the orbitals, as that numerator.

TWO PARTS OF z. The roots the solve holds (every column of the spin's
`CasidaSolution`: the lowest ones) are inverted spectrally,

    z_held = - sum_{j != n} X_j (X_j . b) / (Omega_j - Omega_n),

which is the sum over those roots as path states of the second-order
spin-vibronic model (`properties.spin_vibronic`, Eq. (1)), amplitude part.
The rest of the space is solved by preconditioned conjugate gradients on
Q (A - Omega_n) Q, Q = 1 - X X^T over the held roots: positive definite
there, since every root at or below Omega_n is held, with the operator the
Davidson ran (`StateFollower.pair_action`). A dense solve holds every root
and has no remainder. Both parts are folded apart, so a record can show
each.

A held root closer to X_n than COUPLING_GAP_MIN has no response: refused,
or NaN and flagged (`coupling_gap.gap_rule`), as the derivative couplings
are. A remainder that does not reach ELEMENT_RESPONSE_TOL is kept and
flagged 'element_response_not_converged'.

THE FULL BSE. With u = (X, Y), L = [[A, B], [B, A]] and D = diag(1, -1) a root
is L u = Omega D u, u^T D u = 1, and every root has a mirror (Y, X) at -Omega.
For a right-hand side b = (dV/dX, dV/dY) the same argument gives

    (du/dR) . b = z^T (dL/dR) u,   (L - Omega_n D) z = -(b - (u . b) D u),

with u^T D z = 0: a bra (z_x, z_y). The held roots enter with their mirrors,

    z_held = - sum_{j != n} u_j (u_j . b) / (Omega_j - Omega_n)
             - sum_j  mirror_j (mirror_j . b) / (Omega_j + Omega_n),

and L - Omega_n D is positive definite on the D-complement of both, where the
same conjugate gradients run between the two projectors of that complement
(1 - sum u_j u_j^T D + sum mirror_j mirror_j^T D on z, its transpose on the
residual). With Y = 0 and B = 0 this is the Tamm-Dancoff response.

THE BRA AS A ROOT. `extra_bra` hands the fold a view of the solution with z
as one more column (its Omega NaN, which no seed reads), so every
realization of the interstate seed -- explicit, grid, grid rows -- reads
it as it reads a root, untouched.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (ELEMENT_RESPONSE_MAX_ITER,
                                         ELEMENT_RESPONSE_PRECONDITIONER_FLOOR,
                                         ELEMENT_RESPONSE_TOL)
from src.Base.utils.parallel.mpi_grid import lockstep
from src.gradients.coupling_gap import gap_rule
from src.gradients.gwbse.state_following import CasidaSolution


@dataclass(frozen=True)
class ElementRequest:
    """One amplitude response an evaluation folds (`StateManifold.evaluate`,
    `elements=`): `label` names it in `StateEvaluation.element_response`;
    `key` is the state whose amplitudes respond; `rhs` (n_ov,) is the
    element's derivative with respect to those amplitudes, held fixed;
    `below_gap` the rule for a held root closer than COUPLING_GAP_MIN
    ('refuse' or 'undefined', `coupling_gap.gap_rule`)."""

    label: object
    key: tuple
    rhs: np.ndarray
    below_gap: str = 'undefined'


def extra_bra(solution, z, z_y=None):
    """(view, index): `solution` with the columns of z (n_ov,) or (n_ov, k)
    appended as roots at `index`, index + 1, ... (Omega NaN), the same block
    cache; the solution itself is not touched. z_y: their Y, zero where None
    (Tamm-Dancoff)."""
    z = np.asarray(z, float).reshape(solution.x.shape[0], -1)
    z_y = np.zeros_like(z) if z_y is None else np.asarray(z_y, float).reshape(z.shape)
    k = z.shape[1]
    index = solution.x.shape[1]
    view = CasidaSolution(np.r_[solution.omega, np.full(k, np.nan)],
                          np.c_[solution.x, z],
                          np.c_[solution.y, z_y],
                          solution.cache)
    return view, index


def fold_bra(reverse, shared, solution, root, z):
    """(natm, 3) z^T (dA/dR) X_root off one held forward (the tape kept):
    the interstate numerator with the bra z (`extra_bra`)."""
    if not np.any(z):
        return np.zeros((shared.mol.natm, 3))
    view, index = extra_bra(solution, z)
    grad, _ = reverse.interstate_gradient_of(shared, view, index, root,
                                             release_tape=False)
    return np.asarray(grad, float)


def held_response(solution, root, rhs):
    """(z_held (n_ov, k), gaps (nheld,)): the spectral part over the roots
    `solution` holds (module docstring), for the right-hand sides rhs
    (n_ov, k), or (2 n_ov, k) with the full BSE's (dV/dX, dV/dY) stacked, z
    then stacked the same way; the gaps Omega_j - Omega_root, the root's own
    entry zero and left out of the sum."""
    x, om = solution.x, np.asarray(solution.omega, float)
    gaps = om - om[root]
    others = np.array([j for j in range(x.shape[1]) if j != root], int)
    if rhs.shape[0] == x.shape[0]:
        coef = x[:, others].T @ rhs
        return -x[:, others] @ (coef / gaps[others, None]), gaps
    u, mirror = np.r_[x, solution.y], np.r_[solution.y, x]
    z = -u[:, others] @ ((u[:, others].T @ rhs) / gaps[others, None])
    z -= mirror @ ((mirror.T @ rhs) / (om + om[root])[:, None])
    return z, gaps


def conjugate_gradients(apply, diag, held, omega, rhs):
    """(z (n_ov, k), info): Q (A - omega) Q z = -Q rhs on the complement of
    the held roots (Q = 1 - held held^T), one preconditioned conjugate
    gradient per column, all columns through one `apply` per step, to
    ELEMENT_RESPONSE_TOL within ELEMENT_RESPONSE_MAX_ITER steps.

    info: 'iterations', 'residual' (k,) relative to |Q rhs|, 'converged'
    (k,) bool, 'curvature' the least p^T Q (A - omega) Q p / p^T p met (a
    non-positive one stops that column: a root at or below omega that the
    held set lacks)."""
    def project(v):
        return v - held @ (held.T @ v)
    return _projected_gradients(lambda p: apply(p) - omega * p,
                                _preconditioner(np.asarray(diag, float) - omega),
                                project, project, rhs)


def full_conjugate_gradients(apply, diag, x, y, omega, rhs):
    """(z (2 n_ov, k), info): `conjugate_gradients` for the full BSE (module
    docstring), z and rhs = (dV/dX, dV/dY) stacked. apply(v_x, v_y) ->
    (A v_x + B v_y, B v_x + A v_y); diag: A's diagonal; x, y: the held
    roots', normalized to |X|^2 - |Y|^2 = 1."""
    n = x.shape[0]
    # the held roots and their mirrors, and D times each with its norm's sign
    held = np.block([[x, y], [y, x]])
    dual = np.block([[x, -y], [-y, x]])

    def shifted(p):
        on_x, on_y = apply(p[:n], p[n:])
        return np.r_[on_x - omega * p[:n], on_y + omega * p[n:]]
    d = np.asarray(diag, float)
    return _projected_gradients(shifted,
                                _preconditioner(np.r_[d - omega, d + omega]),
                                lambda v: v - held @ (dual.T @ v),
                                lambda r: r - dual @ (held.T @ r), rhs)


def _preconditioner(diag):
    """1 / |diag|, floored at ELEMENT_RESPONSE_PRECONDITIONER_FLOOR."""
    return 1.0 / np.maximum(np.abs(diag), ELEMENT_RESPONSE_PRECONDITIONER_FLOOR)


def _projected_gradients(shifted, prec, onto, onto_dual, rhs):
    """The preconditioned conjugate gradients of `conjugate_gradients`, on the
    symmetric operator `shifted` between two projectors: `onto` that of the
    solutions, `onto_dual`, its transpose, that of the residuals. `shifted` may
    be collective: every rank takes rank 0's directions and its choice of the
    columns still active, so all of them stop at the same step."""
    b = -onto_dual(np.asarray(rhs, float))
    norm_b = np.linalg.norm(b, axis=0)
    k = b.shape[1]
    z = np.zeros_like(b)
    r = b.copy()
    s = onto(prec[:, None] * r)
    p = s.copy()
    rs = np.einsum('ik,ik->k', r, s)
    active = norm_b > 0.0
    residual = np.zeros(k)
    curvature = np.inf
    it = 0
    for it in range(1, ELEMENT_RESPONSE_MAX_ITER + 1):
        p, active = lockstep((p, active), check=True)
        if not active.any():
            it -= 1
            break
        ap = onto_dual(shifted(p))
        pap = np.einsum('ik,ik->k', p, ap)
        pp = np.einsum('ik,ik->k', p, p)
        with np.errstate(divide='ignore', invalid='ignore'):
            curv = np.where(active & (pp > 0), pap / np.where(pp > 0, pp, 1.0), np.inf)
        curvature = min(curvature, float(curv.min()))
        active &= pap > 0.0
        alpha = np.where(active, rs / np.where(active, pap, 1.0), 0.0)
        z += alpha * p
        r -= alpha * ap
        residual = np.where(norm_b > 0, np.linalg.norm(r, axis=0)
                            / np.where(norm_b > 0, norm_b, 1.0), 0.0)
        active &= residual > ELEMENT_RESPONSE_TOL
        s = onto(prec[:, None] * r)
        rs_new = np.einsum('ik,ik->k', r, s)
        beta = np.where(active, rs_new / np.where(rs != 0, rs, 1.0), 0.0)
        p = np.where(active, s + beta * p, p)
        rs = rs_new
    return z, {'iterations': it, 'residual': residual,
               'converged': residual <= ELEMENT_RESPONSE_TOL, 'curvature': curvature}


def element_response(solution, root, rhs, action=None, key=None, mol=None,
                     below_gap='undefined'):
    """(z_held, z_rest, info) of the right-hand sides rhs (n_ov, k) at
    `root` of `solution` (module docstring), or (2 n_ov, k) on the full BSE,
    (dV/dX, dV/dY) stacked and both parts of z too. action: () -> (apply,
    diag), the spin's pair action (`StateFollower.pair_action`, on the full
    BSE `full_pair_action`), called only where the solution holds fewer roots
    than the pair space. key, mol: the state and molecule a flag names.
    below_gap: `gap_rule`'s, or None for a caller with a rule of its own on
    the roots close by.

    info: 'undefined' (a held root within COUPLING_GAP_MIN under
    below_gap='undefined': both parts NaN), 'nearest_gap' the smallest
    |Omega_j - Omega_root| held, 'held' the number of roots held, and the
    conjugate gradients' 'iterations', 'residual', 'converged',
    'curvature' (None where none ran)."""
    n_ov = solution.x.shape[0]
    rhs = np.asarray(rhs, float)
    full = rhs.shape[0] == 2 * n_ov
    rhs = rhs.reshape(2 * n_ov if full else n_ov, -1)
    z_held, gaps = held_response(solution, root, rhs)
    nheld = solution.x.shape[1]
    others = [j for j in range(nheld) if j != root]
    nearest = min((abs(float(gaps[j])), j) for j in others) if others else (np.inf, None)
    info = {'held': nheld, 'undefined': False,
            'nearest_gap': None if np.isinf(nearest[0]) else nearest[0],
            'iterations': None, 'residual': None, 'converged': None,
            'curvature': None}
    if (below_gap is not None and nearest[1] is not None
            and gap_rule(below_gap, nearest[0], key, ('held root', nearest[1]),
                         mol) is not None):
        nan = np.full_like(rhs, np.nan)
        return nan, nan.copy(), dict(info, undefined=True)
    if nheld >= n_ov:
        return z_held, np.zeros_like(rhs), info
    apply, diag = action()
    omega = float(solution.omega[root])
    z_rest, cg = (
        full_conjugate_gradients(apply, diag, solution.x, solution.y, omega, rhs)
        if full else conjugate_gradients(apply, diag, solution.x, omega, rhs))
    info.update(cg, residual=cg['residual'].tolist(),
                converged=cg['converged'].tolist())
    if not cg['converged'].all():
        flag('element_response_not_converged',
             f'the amplitude response of {key!r} beyond its {nheld} held '
             f'roots stopped at relative residual '
             f'{float(cg["residual"].max()):.2e} after {cg["iterations"]} '
             f'conjugate-gradient steps (least curvature '
             f'{cg["curvature"]:.2e} Ha), above ELEMENT_RESPONSE_TOL = '
             f'{ELEMENT_RESPONSE_TOL:.0e}: kept as reached', RuntimeWarning,
             stacklevel=2)
    return z_held, z_rest, info
