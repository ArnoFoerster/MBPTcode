"""The response of the two ADC(2) roots of a bilinear element: the part of its
nuclear derivative that comes from the motion of the ISR eigenvectors, over
the whole space of the secular matrix, with no sum over states.

THE RESPONSE. A root X = sqrt(t1) (y, Y), Y = (omega - D)^-1 C^T y, is a unit
eigenvector of the symmetric secular matrix M = [[A, C], [C^T, D]], so an
element V = X . b (b its derivative with respect to X, the other root and the
operator held fixed) moves through X by

    (dX/dR) . b = z . (dM/dR) X,    (M - omega) z = -(b - V X),   z . X = 0.

The doubles block of M is diagonal and is eliminated as in the root's own
problem: z = (z1, (omega - D)^-1 C^T z1 + u) with u the free doubles
(omega - D)^-1 (b - V X)_doubles, and

    (A_eff(omega) - omega) z1 = -[(b - V X)_singles + C u]

in the singles alone. This singular system is consistent (its right-hand side
has no component along y) and is solved on the complement of y; the component
of z1 along y then follows from z . X = 0. A_eff(omega) - omega is indefinite
for a root above the lowest, so the solve is a Galerkin one (`solve_response`):
every side's residual enlarges one subspace, started from the
right-hand sides and the other roots the spectrum holds, in which the small
system is solved directly.

THE FOLD. z . dM X is the numerator of a derivative coupling between the
doubles-slaved vector z1 and the root (ee_pair_density.pair_pieces) plus
u . dC^T y + u . dD Y (ee_vector_adjoint.vector_adjoint), all in one
correlation force per operator component, both roots of the element together:
one Z-vector. The orbitals move in the symmetric gauge of
gradients.adc.ee_coupling, the gauge of the remainder D
(properties.adc2_spin_vibronic), so the two add up to the derivative of the
element. The two-path sum of that module is the part of this response along
the next root of each spin.

A root of the same spin closer than COUPLING_GAP_MIN leaves the response
undefined: refused, or NaN and flagged (coupling_gap.gap_rule). The roots the
spectrum holds are checked before the solve; a root it does not hold (above
the highest held one, T3 under n_states=2) is seen by the solve itself, as a
Ritz value of A_eff(omega) - omega on the complement of y near zero
(`solve_response`, 'near_gap'). The solve runs on rank 0 alone, every product
taken by all ranks (ee_ri_fold.drive), so its stop test, its columns and that
check are one decision of every rank. A solve that
stops above ELEMENT_RESPONSE_TOL is kept and flagged
'element_response_not_converged'. In a continuum the field is held fixed, as
for the couplings.
"""
import numpy as np
from pyscf import df as pyscf_df

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (ELEMENT_RESPONSE_MAX_ITER,
                                         ELEMENT_RESPONSE_PRECONDITIONER_FLOOR,
                                         ELEMENT_RESPONSE_TOL)
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.ADC.eeADC import ee_ri_fold
from src.SingleReference.ADC.eeADC.ee_pair_density import pair_pieces
from src.SingleReference.ADC.eeADC.ee_vector_adjoint import vector_adjoint
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.adc.ee_coupling import lr_extra
from src.gradients.adc.ee_spectrum import require_solving_comm
from src.gradients.coupling_gap import gap_rule
from src.gradients.df_factors import DFFactors

#: Directions a residual adds to the subspace are dropped below this norm
#: after orthonormalization (relative to the unit vector it started from).
_DEPENDENT = 1e-10


def _orthonormal(V, new, y):
    """The columns of `new` orthonormalized against y and the columns of V,
    the dependent ones dropped."""
    out = np.zeros((new.shape[0], 0))
    for v in new.T:
        norm = np.linalg.norm(v)
        if norm == 0.0:
            continue
        v = v / norm
        for _ in range(2):
            v = v - y * (y @ v)
            v = v - V @ (V.T @ v)
            v = v - out @ (out.T @ v)
        norm = np.linalg.norm(v)
        if norm > _DEPENDENT:
            out = np.column_stack([out, v / norm])
    return out


def solve_response(op, y, omega, rhs, start=None):
    """(z (n, k), info): (A_eff(omega) - omega) z = -rhs on the complement of
    the unit root y, z orthogonal to y; rhs (n, k). start (n, m): vectors
    that open the subspace beside the preconditioned right-hand sides (the
    other roots' singles). info: 'iterations', 'residual' (k,) relative to
    |rhs|, 'converged' (k,), 'near_gap': an estimate, from above, of the gap
    to the root nearest omega other than y's own, from the Ritz value of the
    final subspace nearest zero (inf where the subspace is empty). Rank 0
    iterates, every rank takes the products (ee_ri_fold.drive): the same
    result on every rank."""
    delta = np.asarray(op.delta, float)    # the stand-in of drive has no delta
    z, scalars, res = ee_ri_fold.drive(
        op, lambda o: _galerkin(o, delta, y, omega, rhs, start))
    return z, {'iterations': int(scalars[0]), 'residual': res,
               'converged': res <= ELEMENT_RESPONSE_TOL, 'near_gap': float(scalars[1])}


def _galerkin(op, delta, y, omega, rhs, start):
    """[z, [iterations, near_gap], residual] of solve_response (arrays only:
    drive pickles rank 0's return)."""
    b = -(rhs - np.outer(y, y @ rhs))
    norm_b = np.linalg.norm(b, axis=0)
    scale = np.where(norm_b > 0.0, norm_b, 1.0)
    prec = 1.0 / np.maximum(np.abs(delta - omega), ELEMENT_RESPONSE_PRECONDITIONER_FLOOR)
    V, AV = np.zeros((y.size, 0)), np.zeros((y.size, 0))
    new = prec[:, None] * b
    if start is not None and np.size(start):
        new = np.column_stack([start, new])
    z, res, it = np.zeros_like(b), np.ones(b.shape[1]), 0
    for it in range(1, ELEMENT_RESPONSE_MAX_ITER + 1):
        new = _orthonormal(V, new, y)
        if not new.shape[1]:
            break
        new = np.ascontiguousarray(new)
        image = op.apply(new, np.full(new.shape[1], omega))[0] - omega * new
        image -= np.outer(y, y @ image)
        V, AV = np.column_stack([V, new]), np.column_stack([AV, image])
        small = V.T @ AV
        c = np.linalg.solve(0.5 * (small + small.T), V.T @ b)
        z = V @ c
        r = b - AV @ c
        res = np.linalg.norm(r, axis=0) / scale
        open_ = res > ELEMENT_RESPONSE_TOL
        if not open_.any():
            break
        new = prec[:, None] * r[:, open_]
    return [z, np.array([it, _near_gap(op, V, AV, omega)]), res]


def _near_gap(op, V, AV, omega):
    """From above, the gap to the root of A_eff - omega nearest omega on the
    subspace V (orthonormal, orthogonal to y; AV its images): every Ritz pair
    (lam, v) bounds an eigenvalue of the symmetric operator within
    |lam| + |A v - lam v| of zero (Krylov-Weinstein), the tightest of them
    taken (a spurious Ritz value near zero carries a large residual and does
    not hide a converged one), and the eigenvalue of a root omega_k near
    omega is (omega_k - omega) / t1 to first order (d A_eff / d omega =
    -Y Y^T), t1 <= 1 that of the pair taken. inf on an empty V."""
    if not V.shape[1]:
        return np.inf
    small = V.T @ AV
    lam, s = np.linalg.eigh(0.5 * (small + small.T))
    bound = np.abs(lam) + np.linalg.norm(AV @ s - (V @ s) * lam, axis=0)
    j = int(np.argmin(bound))
    v = V @ s[:, j]
    t1 = 1.0 / (1.0 + op.doubles_dot(v, omega, v, omega))
    return t1 * float(bound[j])


def _nearest(spectrum, key):
    """((spin, k), gap) of the root of key's spin closest to it, or None."""
    spin, n = key
    om = np.asarray(spectrum.omega[spin], float)
    others = [k for k in range(om.size) if k != n]
    if not others:
        return None
    k = min(others, key=lambda j: abs(om[j] - om[n]))
    return (spin, k), float(om[k] - om[n])


def _root_pieces(spectrum, key, sides, numerics, flags):
    """([PairPieces and free-doubles pieces] per weight, info) of one root's
    response: the solve and the two halves of z . dM X at the root's t1."""
    op, y, omega, t1 = spectrum.root(key)
    y = np.asarray(y, float).ravel()
    y = y / np.linalg.norm(y)
    others = [spectrum.root((key[0], k))[1] for k in range(spectrum.omega[key[0]].size)
              if k != key[1]]
    start = np.column_stack(others) if others else None
    z, info = solve_response(op, y, omega, np.column_stack([s.rhs for s in sides]), start)
    if not info['converged'].all():
        message = (f'the ADC(2) eigenvector response of {key!r} stopped at relative '
                   f'residual {float(info["residual"].max()):.2e} after '
                   f'{info["iterations"]} steps, above ELEMENT_RESPONSE_TOL = '
                   f'{ELEMENT_RESPONSE_TOL:.0e}: kept as reached')
        flag('element_response_not_converged', message, RuntimeWarning, into=flags,
             stacklevel=2)
    out = []
    for e, side in enumerate(sides):
        # z . X = 0 fixes the component of z1 along y
        overlap = op.doubles_dot(y, omega, z[:, e], omega) + side.overlap
        z1 = z[:, e] - t1 * overlap * y
        pp = pair_pieces(op, (z1, omega), (y, omega), 'tiled',
                         numerics=numerics).scaled(np.sqrt(t1))
        out.append((pp, side, np.sqrt(t1), y))
    return out, {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}


def element_response(spectrum, left, right, weights, *, below_gap='refuse'):
    """((natm, 3, k), info): the nuclear derivative of the k elements

        V_e = sum_pq G^e_pq gamma^alpha_pq(left, right)

    through the eigenvectors of both roots (module docstring); weights a list
    of k square G in the active orbitals, gamma^alpha the alpha block of the
    ISR transition density. info: 'flags' (the solves' and the Z-vectors'),
    'response' {key: the solve's iterations, residual, converged}, 'value'
    (k,) V itself, 'undefined' (a root of the same spin within
    COUPLING_GAP_MIN under below_gap='undefined': NaN). A collective on the
    communicator the spectrum was solved on."""
    require_solving_comm(spectrum, 'an ADC(2) element response')
    if spectrum.method != 'adc2':
        raise ValueError(f'the element response of a {spectrum.method!r} spectrum: only '
                         'plain ADC(2) has it')
    mol, mf, nf = spectrum.mol, spectrum.mf, spectrum.frozen
    for key in (left, right):
        near = _nearest(spectrum, key)
        if near is not None and gap_rule(below_gap, near[1], key, near[0], mol) is not None:
            return (np.full((mol.natm, 3, len(weights)), np.nan),
                    {'flags': [], 'response': {}, 'value': None, 'undefined': True})
    roots = {k: spectrum.root(k) for k in (left, right)}
    adj = vector_adjoint(roots, (left, right), weights, numerics=spectrum.numerics)
    flags, solves, pieces = [], {}, {}
    for key in (left, right):
        pieces[key], solves[key] = _root_pieces(
            spectrum, key, [adj[key, e] for e in range(len(weights))],
            spectrum.numerics, flags)
        # a root the spectrum does not hold, seen by the solve (module docstring)
        if gap_rule(below_gap, solves[key]['near_gap'], key,
                    (key[0], 'a root not held, near'), mol) is not None:
            return (np.full((mol.natm, 3, len(weights)), np.nan),
                    {'flags': flags, 'response': solves, 'value': None, 'undefined': True})
    op = roots[left][0]
    C = np.asarray(mf.mo_coeff)
    nmo, nocc = C.shape[1], mol.nelectron // 2
    factors = DFFactors.of_fold(op)
    Bc = factors.core_factors(mol, mf, nf, spectrum.auxbasis) if nf else None
    auxmol = pyscf_df.addons.make_auxmol(mol, spectrum.auxbasis)
    out = np.zeros((mol.natm, 3, len(weights)))
    for e in range(len(weights)):
        g_oo = g_vv = GL = Goo = 0.0
        ys, Xs, extra = [], [], None
        for key in (left, right):
            pp, side, c, y = pieces[key][e]
            g_oo = g_oo + pp.g_oo + c * side.g_oo
            g_vv = g_vv + pp.g_vv + c * side.g_vv
            GL = GL + pp.GL + c * side.GL
            Goo = Goo + pp.Goo + c * side.Goo
            ys += [pp.y, y.reshape(op.no, op.nv)]
            Xs += [pp.Xvv, c * side.Xvv]
            lr = lr_extra(pp, spectrum, C, nocc, nmo)
            if lr is not None:
                extra = lr if extra is None else extra + lr
        d = tcf.FactoredDerivatives(g_oo, g_vv, GL, Goo, np.concatenate(Xs),
                                    np.concatenate(ys))
        out[..., e] = tcf.correlation_force(mol, mf, factors, auxmol, d, nf, Bc, extra,
                                            numerics=spectrum.numerics, flags=flags)[0]
    return lockstep(out), {'flags': flags, 'response': solves, 'undefined': False,
                           'value': np.array([adj[left, e].value
                                              for e in range(len(weights))])}
