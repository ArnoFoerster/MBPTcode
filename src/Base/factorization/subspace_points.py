"""Space-time vectors spanning a subspace of the particle-hole space, drawn
from an interpolation grid.

A grid point r and an imaginary time tau give the product vector

    u_P(ia) = X_Pi X_Pa,    X_Pi = phi_i(r) e^{e_i tau},  X_Pa = phi_a(r) e^{-e_a tau},

of the occupied and virtual orbitals there (the space-time vectors of
tensor-hypercontracted doubles: Pimpel, Morales, Grueneis and Pierce,
arXiv:2611.26871). Their span is the subspace a particle-hole problem is
projected on (`LinearResponse.space_time_subspace`); its metric is the
Hadamard product S = (Xo Xo^T) o (Xv Xv^T), never the (M, ov) products
themselves.

`subspace_vectors` draws them from the tabulated grid an `IsdfNumerics`
section names (`separable_ri.resolve_grid`, the points of
`molecular_points_covariant`), by its `subspace` settings:

  points    ratio n / len(taus) of the grid points, the pivots of a
            column-pivoted QR of a random sketch of the pair vectors weighted
            on the minimax time grid of 1/Delta^2 (`sketch_pivots`); every
            point where the ratio asks for as many as the grid has, or is
            None;
  times     every tau attached to every point;
  pruning   the dependent vectors dropped by a pivoted Cholesky
            factorization of S, and the orthonormal basis V = Q s^-1/2 of the
            kept metric's eigenvectors above its eigenvalue cut
            (`independent_vectors`): x -> V x maps an orthonormal coordinate
            onto the vectors' coefficients.
"""
from typing import NamedTuple

import numpy as np
from scipy.linalg import qr
from scipy.linalg.lapack import dpstrf

from src.Base.factorization.separable_ri import (ao_values, molecular_points_covariant,
                                                 resolve_grid)
from src.Base.numerics.constants import (ST_SUBSPACE_SKETCH_NODES,
                                         ST_SUBSPACE_SKETCH_OVERSAMPLE,
                                         ST_SUBSPACE_SKETCH_SEED)
from src.Base.utils.grids.grids import minimax_time_grid
from src.Base.utils.linear_algebra.diagonalization import lapack_safe_eigh


class SubspaceVectors(NamedTuple):
    """The kept space-time vectors and their orthonormal basis.

    xo, xv: (M, nocc) and (M, nvir), the orbitals on the kept vectors;
    basis: (M, dim), V with V^T S V = 1; record: the counts at each step
    ('grid_points', 'points', 'vectors', 'kept', 'dim')."""
    xo: np.ndarray
    xv: np.ndarray
    basis: np.ndarray
    record: dict


def grid_points(mol, isdf):
    """(M, 3) coordinates of the interpolation grid `isdf` names for `mol`."""
    radii, origins, _, _ = resolve_grid(mol, isdf, where='the grid subspace')
    return np.asarray(molecular_points_covariant(mol, radii, origin_by_element=origins))


def sketch_pivots(xo, xv, eo, ev, count):
    """The `count` grid points (rows of xo, xv) that pivot a column-pivoted QR
    of a Khatri-Rao sketch of the pair vectors, in ascending order. The sketch
    takes, at each node tau_k of the minimax time grid that represents
    1/Delta^2 = sum_k w_k tau_k e^{-Delta tau_k} over the particle-hole
    energies, the pair vectors damped by e^{-Delta_ia tau_k}, weighted by
    (w_k tau_k)^1/2 and drawn on random orbital vectors; its Gram is about
    sum_ia u_P(ia) u_Q(ia) sum_k w_k tau_k e^{-2 Delta_ia tau_k}, roughly
    1/(4 Delta_ia^2) per pair. At least `count` columns, about
    ST_SUBSPACE_SKETCH_OVERSAMPLE count."""
    rng = np.random.default_rng(ST_SUBSPACE_SKETCH_SEED)
    tau, w = minimax_time_grid(ST_SUBSPACE_SKETCH_NODES, ev[0] - eo[-1], ev[-1] - eo[0])
    per = max(1, int(np.ceil(ST_SUBSPACE_SKETCH_OVERSAMPLE * count / len(tau))))
    cols = []
    for tk, wk in zip(tau, w * tau):
        go = rng.standard_normal((xo.shape[1], per))
        gv = rng.standard_normal((xv.shape[1], per))
        cols.append(np.sqrt(wk / per) * ((xo * np.exp(eo * tk)) @ go)
                    * ((xv * np.exp(-ev * tk)) @ gv))
    sketch = np.concatenate(cols, axis=1)
    _, piv = qr(sketch.T, mode='r', pivoting=True, overwrite_a=True)
    return np.sort(piv[:count])


def space_time_orbitals(xo, xv, eo, ev, taus):
    """Every time of `taus` attached to every row: (xo e^{eo tau}, xv e^{-ev tau}),
    stacked tau by tau."""
    return (np.concatenate([xo * np.exp(eo * t) for t in taus]),
            np.concatenate([xv * np.exp(-ev * t) for t in taus]))


def independent_vectors(xo, xv, settings):
    """(keep, V): the rows a pivoted Cholesky factorization of the metric
    S = (xo xo^T) o (xv xv^T) keeps before its residual diagonal falls to
    settings.prune_tol of the largest, ascending, and the orthonormal basis
    V = Q s^-1/2 of S[keep, keep] on its eigenvectors above settings.metric_tol
    of the largest eigenvalue."""
    S = (xo @ xo.T) * (xv @ xv.T)
    _, piv, rank, _ = dpstrf(S.copy(), lower=1,
                             tol=settings.prune_tol * float(np.diag(S).max()))
    keep = np.sort(piv[:rank] - 1)
    s, Q = lapack_safe_eigh(S[np.ix_(keep, keep)])
    good = s > settings.metric_tol * s.max()
    return keep, Q[:, good] / np.sqrt(s[good])


def subspace_vectors(mol, mo_coeff, mo_energy, nocc, isdf):
    """`SubspaceVectors` of a closed-shell reference (orbitals `mo_coeff`,
    energies `mo_energy`, `nocc` occupied) on the grid `isdf` names, by its
    `subspace` settings (module docstring)."""
    settings = isdf.subspace
    e = np.asarray(mo_energy, float)
    eo, ev = e[:nocc], e[nocc:]
    coords = grid_points(mol, isdf)
    x = ao_values(mol, coords) @ mo_coeff
    xo, xv = x[:, :nocc], x[:, nocc:]
    taus = np.asarray(settings.taus) / (ev[0] - eo[-1])
    count = (len(coords) if settings.ratio is None
             else max(1, int(round(settings.ratio * len(e) / len(taus)))))
    if count < len(coords):
        sel = sketch_pivots(xo, xv, eo, ev, count)
        xo, xv = xo[sel], xv[sel]
    xo, xv = space_time_orbitals(xo, xv, eo, ev, taus)
    keep, basis = independent_vectors(xo, xv, settings)
    record = {'grid_points': len(coords), 'points': min(count, len(coords)),
              'vectors': xo.shape[0], 'kept': len(keep), 'dim': basis.shape[1]}
    return SubspaceVectors(np.ascontiguousarray(xo[keep]), np.ascontiguousarray(xv[keep]),
                           np.ascontiguousarray(basis), record)
