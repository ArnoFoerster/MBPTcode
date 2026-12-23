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

A points file keeps the kept vectors of one run for the next (`points_file`):
the vectors are in the orbital gauge of the run that wrote them, so the file
holds its orbitals too, and a reading run rotates them into its own gauge by
U = C_old^T S C (`orbital_spaces.gauge_rotation`; the metric and V do not
change). A file of another basis, geometry, orbital count or grid setting is
refused.
"""
import os
from dataclasses import replace
from typing import NamedTuple

import numpy as np
from scipy.linalg import qr
from scipy.linalg.lapack import dpstrf

from src.Base.factorization.separable_ri import (ao_values, molecular_points_covariant,
                                                 points_on_frames,
                                                 resolve_grid)
from src.Base.orbital_spaces import gauge_rotation
from src.Base.utils.parallel.mpi_grid import broadcast, current_comm, is_root
from src.Base.numerics.constants import (SUBSPACE_FILE_GEOMETRY_TOL_BOHR,
                                         ST_SUBSPACE_SKETCH_GRAM_TOL,
                                         ST_SUBSPACE_SKETCH_NODES,
                                         ST_SUBSPACE_SKETCH_OVERSAMPLE,
                                         ST_SUBSPACE_SKETCH_RANK_TOL,
                                         ST_SUBSPACE_SKETCH_SEED,
                                         ST_SUBSPACE_SKETCH_TIE_SPREAD)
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


def grid_points(mol, isdf, frames=None):
    """(M, 3) coordinates of the interpolation grid `isdf` names for `mol`:
    each atom's shells on its covariant frame (`molecular_points_covariant`),
    or on `frames` (natm, 3, 3), rows the axes, where given (the frozen
    frames of a force's reference, `isdf_jk.FrozenFrames.at`)."""
    radii, origins, _, _ = resolve_grid(mol, isdf, where='the grid subspace')
    if frames is not None:
        return np.asarray(points_on_frames(mol, radii, origins, frames))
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
    ST_SUBSPACE_SKETCH_OVERSAMPLE count. Fewer than `count` where the sketch
    has fewer independent columns: the pivots stop where the QR's diagonal
    falls below ST_SUBSPACE_SKETCH_RANK_TOL of its first entry (beyond, every
    point lies in the span of those before it, and which one the QR names is
    decided by rounding).

    The random orbital vectors are drawn on the grid and carried into each
    orbital space (`orbital_draw`), so the points depend on the occupied and
    virtual spaces and their energies only: an orbital's sign, or a rotation
    among orbitals of one energy, picks the same points. (Vectors drawn on
    the orbital index would follow the phases the mean field happened to
    return, which differ between machines and thread counts.)

    Each grid point's row is weighted by 1 + ST_SUBSPACE_SKETCH_TIE_SPREAD u,
    u uniform on [0, 1) from the same generator: points a symmetry maps onto
    each other have rows of equal norm, and the QR would name one of them by
    rounding, so by the BLAS and its threads; the weights decide."""
    rng = np.random.default_rng(ST_SUBSPACE_SKETCH_SEED)
    tie = 1.0 + ST_SUBSPACE_SKETCH_TIE_SPREAD * rng.random(xo.shape[0])
    tau, w = minimax_time_grid(ST_SUBSPACE_SKETCH_NODES, ev[0] - eo[-1], ev[-1] - eo[0])
    per = max(1, int(np.ceil(ST_SUBSPACE_SKETCH_OVERSAMPLE * count / len(tau))))
    carry_o, carry_v = orbital_draw(xo), orbital_draw(xv)
    cols = []
    for tk, wk in zip(tau, w * tau):
        go = carry_o @ rng.standard_normal((xo.shape[0], per))
        gv = carry_v @ rng.standard_normal((xv.shape[0], per))
        cols.append(np.sqrt(wk / per) * ((xo * np.exp(eo * tk)) @ go)
                    * ((xv * np.exp(-ev * tk)) @ gv))
    sketch = tie[:, None] * np.concatenate(cols, axis=1)
    R, piv = qr(sketch.T, mode='r', pivoting=True, overwrite_a=True)
    d = np.abs(np.diag(R))
    rank = int(np.count_nonzero(d > ST_SUBSPACE_SKETCH_RANK_TOL * d[0]))
    return np.sort(piv[:min(count, rank)])


def orbital_draw(x):
    """(n, M): the map G^-1/2 x^T, G = x^T x, that carries a standard normal
    vector r on the M grid points to g = G^-1/2 x^T r, standard normal on the
    n orbitals (covariance G^-1/2 G G^-1/2 = 1). Under x -> x U (U orthogonal)
    g -> U^T g, so x g is the same vector on the grid. Eigenvalues of G below
    ST_SUBSPACE_SKETCH_GRAM_TOL of the largest (orbitals the grid does not
    resolve) are left out of the inverse."""
    s, Q = lapack_safe_eigh(x.T @ x)
    good = s > ST_SUBSPACE_SKETCH_GRAM_TOL * s.max()
    return (Q[:, good] / np.sqrt(s[good])) @ (Q[:, good].T @ x.T)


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


def subspace_vectors(mol, mo_coeff, mo_energy, nocc, isdf, points_file=None):
    """`SubspaceVectors` of a closed-shell reference (orbitals `mo_coeff`,
    energies `mo_energy`, `nocc` occupied) on the grid `isdf` names, by its
    `subspace` settings (module docstring). points_file: a path (.npz) read
    where it exists (`read_points`) and written otherwise (`write_points`);
    over several ranks rank 0 decides which and alone writes."""
    comm = current_comm()
    exists = broadcast(points_file is not None and os.path.exists(points_file), comm)
    if exists:
        return read_points(points_file, mol, mo_coeff, mo_energy, nocc, isdf)
    vectors = draw_vectors(mol, mo_coeff, mo_energy, nocc, isdf)
    if points_file is not None and is_root():
        write_points(points_file, vectors, mol, mo_coeff, isdf)
    return vectors


def draw_vectors(mol, mo_coeff, mo_energy, nocc, isdf):
    """`SubspaceVectors` drawn afresh from the grid (`subspace_vectors`)."""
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
    points = xo.shape[0]
    xo, xv = space_time_orbitals(xo, xv, eo, ev, taus)
    keep, basis = independent_vectors(xo, xv, settings)
    record = {'grid_points': len(coords), 'points': points,
              'vectors': xo.shape[0], 'kept': len(keep), 'dim': basis.shape[1]}
    return SubspaceVectors(np.ascontiguousarray(xo[keep]), np.ascontiguousarray(xv[keep]),
                           np.ascontiguousarray(basis), record)


#: the record's counts, in the order a points file keeps them
_RECORD_KEYS = ('grid_points', 'points', 'vectors', 'kept', 'dim')


def file_geometry(mol):
    """What a points file must share with the reading run: the basis (as
    pyscf states it), the atomic numbers and coordinates (Bohr)."""
    return str(mol.basis), np.asarray(mol.atom_charges()), np.asarray(mol.atom_coords())


def vector_settings(isdf):
    """The grid and subspace settings the vectors depend on, as text: the
    precision of the build and the node count of the density are not."""
    fields = type(isdf.subspace).__dataclass_fields__
    neutral = replace(isdf.subspace, precision=fields['precision'].default,
                      laplace_nodes=fields['laplace_nodes'].default)
    return repr(replace(isdf, subspace=neutral))


def write_points(path, vectors, mol, mo_coeff, isdf):
    """Write `vectors` (kept rows, basis, record) with the orbitals they are in,
    the geometry and the grid settings to `path` (.npz)."""
    basis, charges, coords = file_geometry(mol)
    tmp = path + '.tmp.npz'
    np.savez(tmp, xo=vectors.xo, xv=vectors.xv, basis_vectors=vectors.basis,
             record=np.array([vectors.record[k] for k in _RECORD_KEYS]),
             mo_coeff=np.asarray(mo_coeff), basis=basis, charges=charges,
             coords=coords, isdf=vector_settings(isdf))
    os.replace(tmp, path)


def read_points(path, mol, mo_coeff, mo_energy, nocc, isdf):
    """`SubspaceVectors` of a points file, rotated into the gauge of
    `mo_coeff` (U = C_old^T S C by block). Refused for another basis,
    geometry (any coordinate off by more than SUBSPACE_FILE_GEOMETRY_TOL_BOHR),
    orbital count or grid setting, orbitals that do not span the same spaces,
    or a U that mixes orbitals of different energy (`gauge_rotation`)."""
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    basis, charges, coords = file_geometry(mol)
    where = f'the points file {path}'
    if str(data['basis']) != basis or not np.array_equal(data['charges'], charges):
        raise ValueError(f'{where} was written for basis {str(data["basis"])!r} and atoms '
                         f'{data["charges"].tolist()}; this run has {basis!r} and '
                         f'{charges.tolist()}')
    if data['coords'].shape != coords.shape or np.abs(data['coords'] - coords).max() > SUBSPACE_FILE_GEOMETRY_TOL_BOHR:
        raise ValueError(f'{where} was written at another geometry')
    if str(data['isdf']) != vector_settings(isdf):
        raise ValueError(f'{where} was written with other grid settings '
                         f'({str(data["isdf"])}); this run has {vector_settings(isdf)}')
    o, v = data['xo'].shape[1], data['xv'].shape[1]
    if (o, v) != (nocc, mo_coeff.shape[1] - nocc):
        raise ValueError(f'{where} holds vectors of {o} occupied and {v} virtual '
                         f'orbitals; this run has {nocc} and {mo_coeff.shape[1] - nocc}')
    u_oo, u_vv = gauge_rotation(data['mo_coeff'], mo_coeff,
                                mol.intor_symmetric('int1e_ovlp'), nocc, where,
                                energies=mo_energy)
    record = dict(zip(_RECORD_KEYS, (int(x) for x in data['record'])), read=True)
    return SubspaceVectors(np.ascontiguousarray(data['xo'] @ u_oo),
                           np.ascontiguousarray(data['xv'] @ u_vv),
                           np.ascontiguousarray(data['basis_vectors']), record)
