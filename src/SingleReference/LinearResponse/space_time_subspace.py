"""The Casida problem of a closed-shell reference in a grid subspace of the
particle-hole space: the space-time BSE.

The Riccati form of the response, B + A T + T A + T B T = 0, with
amplitudes of tensor-hypercontracted form T = u Z u^T (Pimpel, Morales,
Grueneis and Pierce, arXiv:2611.26871), projected on the span of the
space-time vectors u_P(ia) = X_Pi X_Pa (`Base.factorization.subspace_points`)
is the Casida problem of u^T A u and u^T B u in the metric
S = (Xo Xo^T) o (Xv Xv^T); in the orthonormal basis V of the span
(V^T S V = 1) it is the Casida problem of A' = V^T u^T A u V and
B' = V^T u^T B u V, solved by `CasidaSolver`, and its amplitudes are
X_ia = sum_P u_P(ia) (V x)_P. Where the vectors span the particle-hole space
it is the full problem; at M vectors the build costs N^4 and the solve
dim^3 (dim <= M the orthonormal basis' size). The solution is handed on as
the vectors' coefficients xi = V x, eta = V y with the vectors and their
Hartree rows (`SubspaceSpectrum`), never as (ov, dim) amplitudes: the
self-energy closes on them in row form (`GW.space_time_vertex`). `expand`
forms X itself, ov M dim, for a check against the dense problem.

Singlet blocks, B^K_pq the three-index factors of the reference
((pq|rs) = sum_K B^K_pq B^K_rs) and W the static RPA screening in their
auxiliary basis (`LinearResponseSolver.static_screening_aux`):

    A = Delta + 2 (ia|jb) - (ij|W|ab),   B = 2 (ia|jb) - (ib|W|ja)

with BSE screening, A = Delta + 2 (ia|jb), B = 2 (ia|jb) with RPA screening.
Every projected block is grid algebra:

    Delta     ((Xo (-e_o)) Xo^T) o (Xv Xv^T) + (Xo Xo^T) o ((Xv e_v) Xv^T)
    Hartree   R^T R,   R_KP = sum_ia B^K_ia u_P(ia)
    exchange  KA = H U^T,  H_P,jb = sum_K (Xo D^K_oo)_Pj (Xv D^K_vv)_Pb
              KB = L U^T,  L_P,jb = sum_K (Xv D^K_vo)_Pj (Xo D^K_ov)_Pb

with D = W^1/2 B the dressed factors and U_Q,jb = Xo_Qj Xv_Qb, built a block
of grid rows at a time (numerics.layout.tile_gb, ISDF_TILE_GB where None,
`space_time.tile_rows`): no (ov, ov) array and no (M, ov) array beyond one
block. The dressed factors are formed a block of orbitals at a time and held
at numerics.isdf.subspace.precision, as are H and L; the metric, the Hartree
rows, the closing products and the solve run in double. The self-energy
closes on the dressed factors (`GW.space_time_vertex`), so in 'single' its
amplitudes carry single-precision roundoff too (1e-7 relative). Serial: a Casida
problem the eigensolver would distribute over several ranks is refused.
"""
from typing import NamedTuple

import numpy as np

from src.Base.factorization.subspace_points import SubspaceVectors, subspace_vectors
from src.Base.utils.linear_algebra.matrix_functions import sqrtm_sym
from src.Base.utils.parallel.mpi_grid import grid_comm
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.space_time import layout_tile_gb, tile_rows

#: numerics.isdf.subspace.precision -> the dtype of the dressed factors and
#: the exchange rows
PRECISION_DTYPES = {'double': np.float64, 'single': np.float32}


def _pair_rows(xo, xv):
    """U_P,ia = xo_Pi xv_Pa, (M, nocc * nvir), in double."""
    return (xo[:, :, None] * xv[:, None, :]).reshape(xo.shape[0], -1)


def _blocks(nrows, row_bytes, numerics):
    """[(p0, p1)]: blocks of rows of row_bytes each in the layout's tile budget
    (`space_time.tile_rows`, `layout_tile_gb`)."""
    rows = tile_rows(nrows, layout_tile_gb(numerics), row_bytes)
    return [(p0, min(p0 + rows, nrows)) for p0 in range(0, nrows, rows)]


def dressed_factors(coeff_df, w_aux, nocc, dtype, numerics):
    """(doo, dov, dvv): D = W^1/2 B in the layouts [i, K, j], [i, K, a],
    [a, K, b], in `dtype`, dressed a block of orbitals at a time in double."""
    naux, n, _ = coeff_df.shape
    o = nocc
    wh = sqrtm_sym(w_aux)
    doo = np.empty((o, naux, o), dtype)
    dov = np.empty((o, naux, n - o), dtype)
    dvv = np.empty((n - o, naux, n - o), dtype)
    for p0, p1 in _blocks(n, 8 * 2 * naux * n, numerics):
        d = np.tensordot(wh, coeff_df[:, p0:p1, :], axes=1).transpose(1, 0, 2)
        q1 = min(p1, o)
        if p0 < q1:
            doo[p0:q1] = d[:q1 - p0, :, :o]
            dov[p0:q1] = d[:q1 - p0, :, o:]
        r0 = max(p0, o)
        if r0 < p1:
            dvv[r0 - o:p1 - o] = d[r0 - p0:, :, o:]
        del d
    return doo, dov, dvv


def hartree_rows(coeff_df, nocc, xo, xv, numerics):
    """R_KP = sum_ia B^K_ia u_P(ia), (naux, M)."""
    naux = coeff_df.shape[0]
    bov = np.ascontiguousarray(coeff_df[:, :nocc, nocc:]).reshape(naux, -1)
    R = np.empty((naux, xo.shape[0]))
    for p0, p1 in _blocks(xo.shape[0], 8 * bov.shape[1], numerics):
        R[:, p0:p1] = bov @ _pair_rows(xo[p0:p1], xv[p0:p1]).T
    return R


def exchange_blocks(coeff_df, w_aux, nocc, xo, xv, numerics):
    """(KA, KB), (M, M): u^T (ij|W|ab) u and u^T (ib|W|ja) u from the dressed
    factors D = W^1/2 B (module docstring)."""
    dtype = PRECISION_DTYPES[numerics.isdf.subspace.precision]
    naux, n, _ = coeff_df.shape
    o, v = nocc, n - nocc
    M = xo.shape[0]
    doo, dov, dvv = dressed_factors(coeff_df, w_aux, nocc, dtype, numerics)
    doo, dvv = doo.reshape(o, -1), dvv.reshape(v, -1)
    dov_rows, dov_cols = dov.reshape(o, -1), dov.reshape(o * naux, v)
    KA = np.empty((M, M))
    KB = np.empty((M, M))
    item = np.dtype(dtype).itemsize
    blocks = _blocks(M, item * 2 * naux * n + 8 * 3 * o * v, numerics)
    for p0, p1 in blocks:
        m = p1 - p0
        bo, bv = xo[p0:p1].astype(dtype), xv[p0:p1].astype(dtype)
        ao = np.ascontiguousarray((bo @ doo).reshape(m, naux, o).transpose(0, 2, 1))
        cv = (bv @ dvv).reshape(m, naux, v)
        H = np.matmul(ao, cv).reshape(m, o * v).astype(np.float64)
        del ao, cv
        ev = (bo @ dov_rows).reshape(m, naux, v)
        fo = np.ascontiguousarray((dov_cols @ bv.T).reshape(o, naux, m).transpose(2, 0, 1))
        L = np.matmul(fo, ev).reshape(m, o * v).astype(np.float64)
        del ev, fo
        for c0, c1 in blocks:
            U = _pair_rows(xo[c0:c1], xv[c0:c1])
            KA[p0:p1, c0:c1] = H @ U.T
            KB[p0:p1, c0:c1] = L @ U.T
    return KA, KB


class SubspaceSpectrum(NamedTuple):
    """The singlet Casida solution in the grid subspace.

    omega: (nroots,) excitation energies, one root per dimension of the
    subspace; xi, eta: (M, nroots) the vectors' coefficients of X and Y,
    X_ia = sum_P u_P(ia) xi_P (X^T X - Y^T Y = 1); vectors: the kept
    `SubspaceVectors`; hartree: (naux, M) the Hartree rows R_KP = sum_ia
    B^K_ia u_P(ia); record: the vector counts and the precision."""
    omega: np.ndarray
    xi: np.ndarray
    eta: np.ndarray
    vectors: SubspaceVectors
    hartree: np.ndarray
    record: dict


def subspace_casida_matrices(eps, nocc, coeff_df, xo, xv, w_aux, numerics):
    """(A, B), (M, M): the singlet Casida blocks projected on the space-time
    vectors (xo, xv), u^T A u and u^T B u; with the screened exchange of
    `w_aux` (BSE), without it where `w_aux` is None (RPA)."""
    A, B, _ = _casida_matrices(eps, nocc, coeff_df, xo, xv, w_aux, numerics)
    return A, B


def _casida_matrices(eps, nocc, coeff_df, xo, xv, w_aux, numerics):
    """(A, B, R): `subspace_casida_matrices` and the Hartree rows R."""
    e = np.asarray(eps, float)
    eo, ev = e[:nocc], e[nocc:]
    so, sv = xo @ xo.T, xv @ xv.T
    A = ((xo * (-eo)) @ xo.T) * sv + so * ((xv * ev) @ xv.T)
    del so, sv
    R = hartree_rows(coeff_df, nocc, xo, xv, numerics)
    coulomb = 2.0 * (R.T @ R)
    A += coulomb
    B = coulomb
    if w_aux is not None:
        KA, KB = exchange_blocks(coeff_df, w_aux, nocc, xo, xv, numerics)
        A -= KA
        B -= KB
        del KA, KB
    return 0.5 * (A + A.T), 0.5 * (B + B.T), R


def solve_subspace(A, B, basis, numerics):
    """(omega, xi, eta): the Casida problem of V^T A V, V^T B V (V = basis),
    every root, and the vectors' coefficients of its amplitudes, xi = V x,
    eta = V y, X_ia = sum_P u_P(ia) xi_P. Refused where the eigensolver
    would distribute the problem over several ranks (at or above
    numerics.layout.eigh_distribute_min): the coefficients would stay on one
    rank, and this route is serial."""
    if basis.shape[1] >= numerics.layout.eigh_distribute_min and grid_comm()[2] > 1:
        raise NotImplementedError(
            f'the grid-subspace Casida problem of dimension {basis.shape[1]} would be '
            f'distributed over the ranks (numerics.layout.eigh_distribute_min '
            f'{numerics.layout.eigh_distribute_min}); the route is serial: run it on '
            f'one rank or raise eigh_distribute_min')
    a = basis.T @ A @ basis
    b = basis.T @ B @ basis
    omega, x, y = CasidaSolver(0.5 * (a + a.T), 0.5 * (b + b.T)).solve(numerics=numerics)
    return omega, basis @ x, basis @ y


def expand(xo, xv, coef):
    """X_ia,n = sum_P xo_Pi xv_Pa coef_Pn, (nocc * nvir, ncol), the pair index
    occupied-major as the Casida blocks order it: ov M ncol to form."""
    o, v = xo.shape[1], xv.shape[1]
    out = np.empty((o, v, coef.shape[1]))
    for i in range(o):
        out[i] = (xv * xo[:, i:i + 1]).T @ coef
    return out.reshape(o * v, -1)


def subspace_solution(mol, mo_coeff, eps, nocc, coeff_df, w_aux, numerics,
                      points_file=None):
    """`SubspaceSpectrum` of a closed-shell reference in the grid subspace
    numerics.isdf names (its grid and its `subspace` settings), with BSE
    screening by `w_aux` or RPA screening where it is None. points_file: the
    kept vectors read from or written to this path
    (`subspace_points.subspace_vectors`)."""
    vectors = subspace_vectors(mol, mo_coeff, eps, nocc, numerics.isdf,
                               points_file=points_file)
    A, B, R = _casida_matrices(eps, nocc, coeff_df, vectors.xo, vectors.xv, w_aux,
                               numerics)
    omega, xi, eta = solve_subspace(A, B, vectors.basis, numerics)
    del A, B
    record = dict(vectors.record, precision=numerics.isdf.subspace.precision)
    return SubspaceSpectrum(omega, xi, eta, vectors, R, record)
