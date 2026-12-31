"""The ISDF fit trained on every AO product in the Coulomb metric, and the
interpolation points it selects for itself.

This is least-squares tensor hypercontraction (LS-THC; Parrish, Hohenstein,
Martinez and Sherrill, J. Chem. Phys. 137, 224106 (2012)) in the Coulomb
metric, with a per-point row scaling, on points chosen by Matthews' pivoted
Cholesky selection over a larger parent grid (J. Chem. Theory Comput. 16,
1382 (2020)), used here as the ISDF fit of the GW-BSE factors.

THE FIT. With X[g, m] = chi_m(r_g) on the points, the factors interpolate
every AO product, chi_m chi_n ~ sum_g X_gm X_gn zeta_g, and M[P, g] holds the
auxiliary coefficients of zeta_g, so that D = M^T V^1/2 is the factor every
consumer reads (Z = D D^T). M minimizes the Coulomb-metric residual summed
over all AO products,

    sum_mn || V^-1/2 [ (P|mn) - sum_g (V M)[P, g] X_gm X_gn ] ||^2,

with the rows of the test set balanced to unit length and the Tikhonov floor
of the Duchemin-Blase estimator (`separable_ri.fit_M`) on their Gram matrix:

    A  = X X^T,  s_g = A_gg,  d = 1/s
    G  = (A o A) o (d d^T) + reg I        the balanced Gram matrix
    E  = sum_mn (P|mn) X_gm X_gn          (naux, nk)
    M  = V^-1 E diag(d) G^-1 diag(d)

It is `separable_ri.fit_M` with every AO product chi_m chi_n as the test set
and no auxiliary functions, in product form: the test set over nao^2 columns
is never formed, the Gram matrix is a Hadamard square of an (nk, nk) product
and the projection E one pass over the three-centre integrals, blocked over
the shells of the first AO.

Why this test set. The Duchemin-Blase set (every AO times the low-l AOs, plus
the auxiliary functions, residual on the RI coefficients) misses the
densities of the near-null AO combinations an augmented basis carries, and a
BSE on such factors binds a spurious root: CBP, LRC-wPBEh/aug-cc-pVDZ in the
full basis, S1 2.6 eV below DF-RI on the tabulated G3 grid (27528 points),
the same on points pivoted for the AO products. This fit on those pivoted
points puts the lowest three singlets and triplets within 0.45 meV of DF-RI
at 9000 points and within 0.17 meV at 11000 (PXZ-TRZ: 0.57 meV at 10000,
0.11 at 15000, where G3 is 3.6 meV off at 26640).

THE POINTS (Matthews' selection). The AO-product test set is what a named
grid means where no test set is named, its points always pivoted:
`pivot_points` of the numerics, else `pivot_count`. `pivoted_points` takes
the tabulated atomic grid of the level with every sub-shell's radii
resampled ISDF_PIVOT_PARENT_FACTOR times as densely (the parent), places it
on the covariant atomic frames, and keeps the first `count` pivots of the
exact pivoted Cholesky factorization of the parent's balanced Gram matrix G
above, its columns formed on demand (`column_pivots`): the points whose AO
products are least represented by the points already taken. Each kept point
stays attached to its atom, in its atom's frame, so a selection frozen at a
reference geometry is carried with the molecule exactly as a tabulated grid
is (`FrozenFactorization`, `body_frame.BodyFrame`). Re-pivoting at every
geometry is not smooth: a pivot changes discretely under a small step.

RANKS. The pivot works on the parent in fixed tiles of FIT_CHOLESKY_BLOCK
points, owned block-cyclically (`point_tiles`): each rank keeps its tiles'
collocation and factor columns, count x n_parent / ranks float64 (about 16 GB
over the ranks at 20000 of 100000 parent points), never the parent's
n_parent^2 Gram matrix, and the gathered rows of the candidates of one
block (`column_pivots`); a tile's arithmetic does not depend on who owns it,
so the pivots are the same at every rank count. The projection E and its
adjoint divide the shell runs of the three-centre integrals over the ranks
(`own_runs`), integrals and contraction alike, 2 nao^2 naux nk over the
ranks; E's partials are added in rank order, the same bits on every rank and
at another rank count the same to rounding. Every rank forms the (nk, nk)
Gram matrix of the selected points and its Cholesky factor.

THE ROW FIT. `ao_product_fit_rows` solves the same estimator with the points
in the fixed tiles of `separable_ri.fit_rows` (FIT_CHOLESKY_BLOCK points,
tile t rank t % size's), so that no rank holds an (nk, nk) array, or any
nk-indexed array, whole:

  Gram     G_ik = (X_i X_k^T)^2 o d_i d_k^T + reg I, i >= k, i owned, the
           column tiles' collocation streamed (every rank evaluates each
           once), d_k = 1/s_k from the tile's own rows;
  pass     every node evaluates every shell run, largest first, in rounds
           of one run per rank of the node: the run's owner evaluates its
           (m n|P) for n up to the run's end and broadcasts it inside the
           node, and every rank adds the run's pairs, each pair of two runs
           once for both orders, into its own tiles of E^T, one matrix
           product a tile, in the fixed run order; then E^T_i V^-1 per tile.
           The integral blocks, about nao^2 naux / 2 doubles in all, never
           cross a node;
  Cholesky `separable_ri.cholesky_tiles` and `backward_tiles`, the row
           fit's right-looking sweep, M^T_i = d_i (G^-1 d F^T)_i.

LIVE PAIRS. The points come atom by atom, so a tile covers a few atoms and most
products of two functions of a large molecule vanish on it: each function on its
own, or the two together, one small there and the other small as well.
`product_gram_tiles` notes how large every shell gets on the tile
(`shell_heights`), and the pass multiplies the tile with the pairs of a run
whose product counts there (`live_pairs`) alone, in blocks of neighbouring
shells with the same partners. What it leaves out is below the rounding of the
sums (AO_LIVE_FLOOR), so the list may change with the geometry: a pair that
enters or leaves it moves the result by rounding. A run with nearly every pair
live on a tile is multiplied whole, so a molecule smaller than its functions'
reach takes the calls of the pass over every pair.

Every call has a shape fixed by the tile, its live pairs and the run, and
no partial is summed across ranks, so the rows are the same bits at every rank count, one
rank included: another realization of the replicated fit's estimator, within
its rounding (the balanced Gram matrix's conditioning), not its bits.
"""
import threading
import time
from collections import OrderedDict
from typing import NamedTuple

import numpy as np
import scipy.linalg
from pyscf import df as pyscf_df

from src.Base.numerical_flags import flag
from src.Base.basis.ri_fallback import element_basis_name
from src.Base.geometry.body_frame import is_linear
from src.Base.geometry.geometry import grid_key
from src.Base.numerics.constants import (AO_LIVE_FLOOR, AO_LIVE_GROUPS,
                                         AO_LIVE_NEAR, AO_LIVE_SHARE,
                                         AO_PRODUCT_BLOCK_SHARE, BYTES_PER_GB,
                                         FIT_CHOLESKY_BLOCK,
                                         ISDF_GRID_PIVOTS_PER_ATOM,
                                         ISDF_CORE_SHELLS, ISDF_HEAVY_PIVOT_WEIGHT,
                                         ISDF_CORE_Z,
                                         ISDF_SCF_PIVOTS_PER_ATOM_PAST_NEON,
                                         ISDF_PIVOT_CANDIDATES,
                                         ISDF_PIVOT_FRACTION,
                                         ISDF_PIVOT_GROWTH,
                                         ISDF_PIVOT_MAX_GB,
                                         ISDF_PIVOT_PARENT_FACTOR,
                                         ISDF_PIVOT_POINTS_PER_ATOM,
                                         ISDF_REFUSED_ORBITALS_NAMED)
from src.Base.factorization.separable_ri import (Held, RowFit,
                                                 UnrepresentedOrbitals,
                                                 ao_values,
                                                 atomic_points, auxmol_key,
                                                 backward_tiles,
                                                 cholesky_tiles, content_key,
                                                 core_filled,
                                                 fit_settings, point_tiles,
                                                 row_layout,
                                                 tile_collocation,
                                                 tile_edge, total_bytes)
from src.Base.factorization.shell_runs import shell_ranges
from src.Base.utils.parallel.memory import fits
from src.Base.utils.threaded_copies import take_threaded
from src.Base.utils.parallel.mpi_grid import (allgather_blocks,
                                              allgather_ranges,
                                              contiguous_block,
                                              current_comm, exchange_blocks,
                                              lockstep, node_comm,
                                              ordered_chain_sum)


#: Pivots and fits already made, by content: the ISDF-K mean field and the
#: post-SCF factors of one geometry ask for the same ones where they stand on
#: the same parent, count and settings, and pay for them once; factors on a
#: threshold read their points off a mean field's count run made before them
#: (`held_prefix`).
#: A count run is kept as (pivots, residual at each), a threshold run as its
#: pivots. Keyed on the rank's place in its communicator; whether a lookup
#: hits is agreed over the ranks (`_made`), since one rank's entry can be
#: dropped while another's is kept (simulated ranks share this table).
_MADE = OrderedDict()
_MADE_LOCK = threading.Lock()
#: Entries kept: a pivot and a fit for each of two geometries.
_MADE_SIZE = 4


def _made(key, build, comm=None):
    """`build()`'s value under `key`, made once while it stays among the
    last `_MADE_SIZE` asked for. Under ranks (`comm`) it is read only where
    every rank holds its own entry, else every rank builds again, so none
    skips a collective of `build` the others enter."""
    with _MADE_LOCK:
        value = _MADE.get(key)
        if value is not None:
            _MADE.move_to_end(key)
    hit = value is not None
    if comm is not None and comm.Get_size() > 1:
        hit = all(comm.allgather(hit))
    if hit:
        return value
    value = build()
    with _MADE_LOCK:
        _MADE[key] = value
        while len(_MADE) > _MADE_SIZE:
            _MADE.popitem(last=False)
    return value


def release_geometries(keep):
    """Drop the pivots and fits `_made` holds of every geometry but those of
    the molecules `keep`, matched by content. A finite difference that never
    asks a displaced geometry twice calls it between its points (through
    `FactorChain.release_displaced`), so a point is built beside the
    reference's alone; a geometry asked again is fitted again. Every rank
    drops the same keys, so the agreement `_made` takes stays in step."""
    kept = {content_key(m) for m in keep}
    with _MADE_LOCK:
        for key in [k for k in _MADE if k[2] not in kept]:
            del _MADE[key]


def _array_key(a):
    return (np.shape(a), np.ascontiguousarray(a, dtype=float).tobytes())


def _rank_key(comm):
    """The rank's place in its distribution, and the communicator itself
    while it lives (simulated ranks share one process)."""
    if comm is None:
        return None
    return (comm.Get_rank(), comm.Get_size(), id(comm))


class ISDFPivotShort(RuntimeWarning):
    """The parent grid's Gram matrix has a numerical rank below the asked
    point count: the pivot keeps the points up to that rank, which already
    span every AO product the parent can."""


class ISDFPivotsGrown(RuntimeWarning):
    """The factors on the default pivot count missed an orbital density: the
    points were pivoted again with ISDF_PIVOT_GROWTH times as many, at most
    the parent (`grown_pivot_count`)."""


class ISDFOrbitalsUnrepresented(RuntimeWarning):
    """After factors were served, the separable-RI factors miss an orbital
    density beyond the bar on a pivot count that can grow no further (the
    whole parent, its numerical rank, or an explicit count): the run goes on
    with them."""


# ---------------------------------------------------------------- the parent

def densified_radii(shell_radii, factor=ISDF_PIVOT_PARENT_FACTOR):
    """{sub-shell: radii} with each sub-shell's sorted radii (`shell_radii`,
    {sub-shell: radii} of one element's tabulated grid) resampled at
    `factor` times as many, by linear interpolation of log r over the index
    (the smallest and largest radius kept). A sub-shell with one radius is
    spread over a factor e^(+-1/2) about it."""
    out = {}
    for shell, rs in shell_radii.items():
        r = np.sort(np.atleast_1d(np.asarray(rs, float)))
        if r.size == 0:
            continue
        lr = np.log(r) if r.size > 1 else np.log(r[0]) + np.array([-0.5, 0.5])
        t = np.linspace(0.0, lr.size - 1.0, int(factor) * r.size)
        out[shell] = np.exp(np.interp(t, np.arange(lr.size), lr))
    return out


def heavy_core(mol, key, shell_radii):
    """`shell_radii` (one grid key's tabulated row) with the core of an
    element past neon filled in on ISDF_CORE_SHELLS (`core_filled`; the
    radii search never reached its core, constants.py), before the parent
    densifies it; the row itself for elements up to neon."""
    z = next(int(mol.atom_charge(ia)) for ia in range(mol.natm)
             if grid_key(mol, ia) == key)
    if z <= ISDF_CORE_Z:
        return shell_radii
    return {k: (core_filled(z, v) if k in ISDF_CORE_SHELLS else v)
            for k, v in shell_radii.items()}


def parent_layout(mol, element_radii, origins=None,
                  factor=ISDF_PIVOT_PARENT_FACTOR):
    """(pts_local, owner): the parent's atom-local clouds, per atom, and the
    atom of every point, in the order the atoms come (the order a selection
    is read in). element_radii: {element: {sub-shell: radii}} of the
    tabulated grid; origins: {element: whether its grid samples the
    nucleus}."""
    dense = {el: densified_radii(heavy_core(mol, el, r), factor)
             for el, r in element_radii.items()}
    pts_local, owner = [], []
    for ia in range(mol.natm):
        el = grid_key(mol, ia)
        p = atomic_points(dense[el], centre=(0.0, 0.0, 0.0),
                          origin=bool((origins or {}).get(el, False)))
        pts_local.append(p)
        owner.append(np.full(len(p), ia, dtype=int))
    return pts_local, np.concatenate(owner)


def placed(mol, pts_local, frames):
    """r_g = p_g F_i + R_i: the clouds on the frames (natm, 3, 3), stacked
    in atom order, as `FrozenFactorization.coords` places them."""
    return np.vstack([pts_local[ia] @ frames[ia] + mol.atom_coord(ia)
                      for ia in range(mol.natm)])


# ------------------------------------------------------------- the tiles

def tile_owner(t, comm):
    """The rank that owns tile `t`."""
    return 0 if comm is None else t % comm.Get_size()


def own_tiles(n, comm):
    """[(t, t0, t1)]: this rank's tiles of `n` points."""
    rank = 0 if comm is None else comm.Get_rank()
    return [(t, t0, t1) for t, (t0, t1) in enumerate(point_tiles(n))
            if tile_owner(t, comm) == rank]


# ------------------------------------------------------------- the equations

def inverse_norms(s):
    """d = 1/s for the row norms s of the AO-product test set, a vanishing
    norm taken as 1."""
    s[s == 0.0] = 1.0
    return 1.0 / s


def balanced_gram(X, numerics=None):
    """(G, d): G = (A o A) o (d d^T) + reg I with A = X X^T and d = 1/s
    (`inverse_norms`), s_g = A_gg the norm of point g's row of the
    AO-product test set, reg the fit's regularization (`fit_settings`). G is
    the Gram matrix of the balanced test rows, formed in place."""
    regularization, = fit_settings(numerics, 'regularization')
    G = X @ X.T
    d = inverse_norms(np.diag(G).copy())
    G *= G
    G *= d[:, None]
    G *= d[None, :]
    G[np.diag_indices_from(G)] += regularization
    return G, d


def fit_shell_runs(mol, auxmol, numerics=None, comp=1):
    """[(sh0, sh1, a0, a1)]: runs of consecutive shells of `mol`
    (`shell_ranges`) whose (comp, a1 - a0, nao, naux) block of three-centre
    integrals takes at most the share AO_PRODUCT_BLOCK_SHARE of the fit's
    working set (`fit_settings` 'block_memory_gb'; one shell where a single
    one takes more)."""
    block_memory_gb, = fit_settings(numerics, 'block_memory_gb')
    per_ao = comp * mol.nao_nr() * auxmol.nao_nr() * 8
    max_aos = fits(AO_PRODUCT_BLOCK_SHARE * block_memory_gb, per_ao)
    return shell_ranges(mol.ao_loc_nr(), max_aos)


def three_centre_block(mol, auxmol, run, intor='int3c2e', comp=1, aux_shells=None,
                       nu_shells=None):
    """(mu nu|P) for the AOs mu of one shell run (sh0, sh1, a0, a1)
    (`fit_shell_runs`), the AOs nu of the shells nu_shells = (n0, n1) (None:
    all) and the auxiliary functions of the auxiliary shells aux_shells =
    (k0, k1) (None: all), shape (a1 - a0, nnu, naux), or
    (comp, a1 - a0, nnu, naux) for a derivative integral: the one fetch of a
    three-centre block. Its memory is pyscf's, P slowest and mu fastest, so
    transpose(..., 3, 2, 1) of it is C-contiguous."""
    sh0, sh1, a0, a1 = run
    n0, n1 = (0, mol.nbas) if nu_shells is None else nu_shells
    k0, k1 = (0, auxmol.nbas) if aux_shells is None else aux_shells
    block = pyscf_df.incore.aux_e2(
        mol, auxmol, intor=intor, aosym='s1', comp=comp,
        shls_slice=(sh0, sh1, n0, n1, k0, k1))
    ao_loc = mol.ao_loc_nr()
    shape = (a1 - a0, int(ao_loc[n1] - ao_loc[n0]), block.shape[-1])
    return block.reshape(shape if comp == 1 else (comp,) + shape)


def half_transform_operand(block):
    """The block (m n|P) as the (nb naux, nao) matrix `half_transformed`
    multiplies, formed once per block."""
    nb, nao, naux = block.shape
    return np.ascontiguousarray(block.transpose(0, 2, 1)).reshape(nb * naux, nao)


def half_transformed(operand, X, t0, t1, nb):
    """T[m, P, g] = sum_n (m n|P) X[g, n] for one block's operand
    (`half_transform_operand`) and the points t0:t1, (nb, naux, t1 - t0)."""
    return (operand @ X[t0:t1].T).reshape(nb, -1, t1 - t0)


def own_runs(runs, comm):
    """This rank's consecutive share of the shell runs (`contiguous_block`)."""
    if comm is None:
        return runs
    lo, hi = contiguous_block(len(runs), comm.Get_rank(), comm.Get_size())
    return runs[lo:hi]


def ao_product_projection(mol, auxmol, X, numerics=None, comm=None):
    """E[P, g] = sum_mn (P|mn) X_gm X_gn, (naux, nk), the Coulomb projection
    of every AO product onto the points, one pass over the three-centre
    integrals blocked over the shells of the first AO.

    Under ranks each rank evaluates and contracts its own consecutive share
    of the shell runs (`own_runs`), over every point tile, and the ranks'
    partials are added in rank order (`ordered_chain_sum`): the same bits on
    every rank. At another rank count the partials group the runs otherwise,
    so E moves by rounding.
    """
    comm = current_comm() if comm is None else comm
    nk, naux = X.shape[0], auxmol.nao_nr()
    Et = np.zeros((nk, naux))
    for run in own_runs(fit_shell_runs(mol, auxmol, numerics), comm):
        a0, a1 = run[2], run[3]
        operand = half_transform_operand(three_centre_block(mol, auxmol, run))
        for t0, t1 in point_tiles(nk):
            T = half_transformed(operand, X, t0, t1, a1 - a0)
            Et[t0:t1] += np.einsum('mPg,gm->gP', T, X[t0:t1, a0:a1])
            del T
        del operand
    if comm is not None and comm.Get_size() > 1:
        size = comm.Get_size()
        Et = ordered_chain_sum({comm.Get_rank(): Et}, list(range(size)), comm,
                               np.zeros((nk, naux)))
    return np.ascontiguousarray(Et.T)


def ao_product_fit(mol, auxmol, coords, numerics=None, comm=None):
    """(X_ao, M, V) of the AO-product Coulomb-metric fit on `coords`: the
    collocation, the auxiliary coefficients M (naux, nk) of the
    interpolation functions (D = M^T V^1/2) and the metric V = (P|Q).

    The projection E is divided over the ranks by shell runs
    (`ao_product_projection`); the (nk, nk) Gram matrix and its solve are
    formed by every rank, the same bits. A fit already made on the same
    molecule, auxiliary basis, points and settings is returned again, the
    same arrays (the ISDF-K mean field's and the post-SCF factors' at one
    geometry): callers do not write into them. The fit's choices are `numerics`'
    (`fit_settings`: regularization and the working set of the blocked
    three-centre pass); l_max_second and pair_tol belong to the
    Duchemin-Blase test set and are not read.
    """
    regularization, block_gb = fit_settings(numerics, 'regularization',
                                            'block_memory_gb')
    comm = current_comm() if comm is None else comm

    def build():
        X = ao_values(mol, coords)
        G, d = balanced_gram(X, numerics)
        E = ao_product_projection(mol, auxmol, X, numerics, comm)
        V = auxmol.intor('int2c2e', aosym='s1')
        F = np.linalg.solve(V, E)
        del E
        cho = scipy.linalg.cho_factor(G, lower=True, overwrite_a=True)
        M = scipy.linalg.cho_solve(cho, (F * d[None, :]).T).T * d[None, :]
        return X, M, V
    return _made(('fit', _rank_key(comm), content_key(mol), auxmol_key(auxmol),
                  _array_key(coords), regularization, block_gb), build, comm)


# ---------------------------------------------------------- the row fit

def inverse_row_norms(X):
    """d = 1/s with s_g = |X_g|^2, the norm of point g's row of the
    AO-product test set (`inverse_norms`), from these rows alone."""
    return inverse_norms(np.einsum('gm,gm->g', X, X))


def product_gram_tiles(mol, coords, tiles, owners, rank, numerics, ext,
                       hold, comm=None):
    """(S, d, X, X_ext, live) of the row fit: the balanced, regularized Gram
    tiles S_ik = (X_i X_k^T)^2 o d_i d_k^T (i >= k) of the row tiles `rank` owns,
    the fit's regularization (`fit_settings`) on the diagonal, as
    `separable_ri.cholesky_tiles` reads them (row tile i holds columns
    [0, end of tile i)); d over every point; the
    collocation of this rank's tiles; the rows [ext) of X; and every tile's
    `LiveShells`, rank 0's on every rank of `comm`. The column tiles are
    streamed, each evaluated once by every rank, the tile's one call
    (`tile_collocation`)."""
    regularization, = fit_settings(numerics, 'regularization')
    nao, nk = mol.nao_nr(), len(coords)
    mine = owners[rank]
    e0, e1 = ext
    X_own = {t: tile_collocation(mol, coords[slice(*tiles[t])]) for t in mine}
    hold('X_rows', total_bytes(X_own.values()))
    X_ext = np.empty((e1 - e0, nao))
    hold('X_ext', X_ext.nbytes)
    d = np.empty(nk)
    S = {i: np.empty((tiles[i][1] - tiles[i][0], tiles[i][1])) for i in mine}
    heights = np.empty((len(tiles), AO_LIVE_GROUPS, mol.nbas), dtype=np.int8)
    for k, (k0, k1) in enumerate(tiles):
        if k in X_own:
            X_k = X_own[k]
        else:
            X_k = tile_collocation(mol, coords[k0:k1])
            hold('stream_tile', X_k.nbytes)
        d[k0:k1] = inverse_row_norms(X_k)
        heights[k] = shell_heights(mol, coords[k0:k1], X_k)
        if k0 < e1 and k1 > e0:
            X_ext[k0 - e0:k1 - e0] = X_k
        for i in mine:
            if i >= k:
                A = X_own[i] @ X_k.T
                A *= A
                S[i][:, k0:k1] = A
        del X_k
    for i in mine:
        i0, i1 = tiles[i]
        S[i] *= d[i0:i1, None]
        S[i] *= d[None, :i1]
        S[i][:, i0:i1][np.diag_indices(i1 - i0)] += regularization
    hold('S_rows', total_bytes(S.values()))
    loc = mol.ao_loc_nr()
    live = [LiveShells(h, loc) for h in lockstep(heights, comm, check=True)]
    return S, d, X_own, X_ext, live


#: The height of a shell that is zero on a group of points, or in a group
#: without points: no partner makes a pair with it live.
_NO_HEIGHT = -128
#: 2 to this power is at most AO_LIVE_FLOOR: a pair of shells whose heights add
#: up to more is live.
_LIVE_EXPONENT = int(np.floor(np.log2(AO_LIVE_FLOOR)))


def point_groups(mol, coords):
    """The group, below AO_LIVE_GROUPS, of every point of a tile: the octant
    it lies in about its nearest atom, eight groups an atom, the atoms of the
    tile in ascending order and past the fourth over the first four again."""
    away = coords[:, None] - mol.atom_coords()[None]
    atom = np.einsum('gax,gax->ga', away, away).argmin(axis=1)
    side = away[np.arange(len(coords)), atom] > 0.0
    place = np.unique(atom, return_inverse=True)[1].ravel()
    return 8 * (place % (AO_LIVE_GROUPS // 8)) + side @ np.array([1, 2, 4])


def shell_heights(mol, coords, X):
    """(AO_LIVE_GROUPS, nbas) int8: for every group of the tile's points
    `coords` (`point_groups`) and every shell M the least power of two above
    |X_gM| / |X_g| at the group's points, |X_gM| the length of the shell's
    values at g and |X_g| that of the whole row, `X` the collocation.

    Two heights of one group add up to a bound on the product of the two shells
    there. A shell whose atom has a point of the group within AO_LIVE_NEAR
    bohr takes height 0 at least. Farther out a shell is small only by its
    reach (its angular parts do not vanish together), so its gradient is small
    with it, and an adjoint may leave the same pairs out."""
    loc, atoms = mol.ao_loc_nr(), [mol.bas_atom(ib) for ib in range(mol.nbas)]
    square = np.add.reduceat(X * X, loc[:-1], axis=1)
    norm = np.sqrt(np.einsum('gm,gm->g', X, X))
    norm[norm == 0.0] = 1.0
    size = np.sqrt(square) / norm[:, None]
    exponent = np.where(size > 0.0, np.frexp(size)[1], _NO_HEIGHT)
    away = np.linalg.norm(coords[:, None] - mol.atom_coords()[None], axis=2)
    near = away[:, atoms] < AO_LIVE_NEAR
    exponent[near] = np.maximum(exponent[near], 0)
    out = np.full((AO_LIVE_GROUPS, mol.nbas), _NO_HEIGHT, dtype=np.int8)
    group = point_groups(mol, coords)
    for c in np.unique(group):
        out[c] = np.maximum(exponent[group == c].max(axis=0), _NO_HEIGHT)
    return out


class PairBlock(NamedTuple):
    """Every pair of the functions `m` of one shell run with the functions `n`,
    both ascending; `at` the place of `m` in the run's `LivePairs.m`."""
    at: slice
    m: np.ndarray
    n: np.ndarray

    def rows(self, a0, width, m_fastest=False):
        """The pairs' positions among (m, n) with m from a0 on and `width`
        partners, n fastest; m_fastest: among (n, m) with `width` functions
        in the run, m fastest."""
        if m_fastest:
            return (self.n[:, None] * width + (self.m - a0)).ravel()
        return ((self.m - a0)[:, None] * width + self.n).ravel()


class LivePairs(NamedTuple):
    """The pairs of one shell run a tile multiplies (`live_pairs`): the run's
    functions `m` with a live partner, the blocks the pairs are made in, and
    whether that is one block of every pair."""
    m: np.ndarray
    blocks: tuple
    whole: bool


def every_pair(a0, a1, end):
    """`LivePairs` of the AOs a0:a1 with every partner below `end`."""
    m = np.arange(a0, a1)
    return LivePairs(m, (PairBlock(slice(0, len(m)), m, np.arange(end)),), True)


class LiveShells:
    """The shells that count on one tile of points and the pairs they make:
    `heights` the tile's `shell_heights`, `loc` the first AO of every shell and
    the number of AOs. A pair of shells is live where their heights in one
    group add up to more than the floor's exponent. Every rank that reads the
    same heights finds the same pairs."""

    def __init__(self, heights, loc):
        self.loc = np.asarray(loc)
        # no height is above 1, that of a shell that is the whole row
        self.shells = np.flatnonzero(heights.max(axis=0) >= _LIVE_EXPONENT)
        filled = (heights > _NO_HEIGHT).any(axis=1)
        self.height = heights[filled][:, self.shells].astype(np.int16)
        self.width = np.diff(self.loc)[self.shells]
        self.first = np.concatenate([[0], np.cumsum(self.width)])
        self.ao = np.flatnonzero(np.isin(
            np.repeat(np.arange(len(self.loc) - 1), np.diff(self.loc)),
            self.shells))

    def below(self, ao):
        """How many of `shells` lie before the AO(s) `ao`, a shell's first."""
        return np.searchsorted(self.shells, np.searchsorted(self.loc, ao))

    def partners(self, k0, k1, k2):
        """(k1 - k0, k2) booleans: the live pairs of shells[k0:k1] with
        shells[:k2]."""
        out = np.empty((k1 - k0, k2), dtype=bool)
        for i in range(k0, k1, 16):
            rows = self.height[:, i:min(i + 16, k1), None]
            out[i - k0:i - k0 + rows.shape[1]] = (
                rows + self.height[:, None, :k2] > _LIVE_EXPONENT).any(axis=0)
        return out

    def functions(self, chosen):
        """The AOs of the shells `chosen`, booleans over the first of
        `shells`."""
        k = len(chosen)
        return self.ao[:self.first[k]][np.repeat(chosen, self.width[:k])]

    def pair_counts(self, a0, a1, lower):
        """The live pairs of every run of AOs a0[i]:a1[i] with the AOs up to
        its end (lower), or with every AO."""
        n = len(self.shells)
        cost = np.zeros((n + 1, n + 1), dtype=np.int64)
        cost[1:, 1:] = self.partners(0, n, n) * np.outer(self.width, self.width)
        np.cumsum(cost, axis=0, out=cost)
        np.cumsum(cost, axis=1, out=cost)
        k0, k1 = self.below(a0), self.below(a1)
        end = k1 if lower else n
        return cost[k1, end] - cost[k0, end]


def live_pairs(live, a0, a1, end=None):
    """`LivePairs` of the run of AOs a0:a1, whole shells, with partners below
    `end` (None: the run's end a1) on a tile with the `LiveShells` `live`; every
    pair where `live` is None or more than AO_LIVE_SHARE of them are live.
    Neighbouring shells of the run share a block, every one with the partners
    of all, as long as that share of the block is live. A function of the tile
    and the run alone, so every rank finds the same."""
    end = a1 if end is None else end
    if live is None:
        return every_pair(a0, a1, end)
    k0, k1, k2 = live.below(a0), live.below(a1), live.below(end)
    partners = live.partners(k0, k1, k2)
    wide, width = live.width[k0:k1], live.width[:k2]
    pairs = wide * (partners @ width)
    if pairs.sum() > AO_LIVE_SHARE * (a1 - a0) * end:
        return every_pair(a0, a1, end)
    kept, groups = np.zeros(k1 - k0, dtype=bool), []
    for i in np.flatnonzero(pairs):
        kept[i] = True
        if groups:
            shells, joined, count = groups[-1]
            both, taken = joined | partners[i], count + pairs[i]
            size = (wide[shells].sum() + wide[i]) * (both @ width)
            if taken >= AO_LIVE_SHARE * size:
                groups[-1] = shells + [i], both, taken
                continue
        groups.append(([i], partners[i], pairs[i]))
    blocks, at = [], 0
    for shells, joined, _ in groups:
        mine = np.zeros(k1, dtype=bool)
        mine[[k0 + i for i in shells]] = True
        m = live.functions(mine)
        blocks.append(PairBlock(slice(at, at + len(m)), m,
                                live.functions(joined)))
        at += len(m)
    return LivePairs(live.functions(np.concatenate(
        [np.zeros(k0, dtype=bool), kept])), tuple(blocks), False)


def live_on(part, live, a0, a1, end=None):
    """The tiles of `part`, [(tile, collocation)], on which the run a0:a1 has a
    live pair with a partner below `end` (None: the run's end), as
    [(tile, collocation, `LivePairs`)]; every tile where `live` is None."""
    out = [(t, X_t, live_pairs(None if live is None else live[t], a0, a1, end))
           for t, X_t in part]
    return [piece for piece in out if len(piece[2].m)]


def lower_block(mol, auxmol, run):
    """(mu nu|P) for the AOs mu of one shell run (`fit_shell_runs`) and every nu
    up to the run's end, (a1 - a0) a1 rows of naux: the pairs the
    symmetric projection reads (`projection_rows`)."""
    sh0, sh1, a0, a1 = run
    block = pyscf_df.incore.aux_e2(
        mol, auxmol, intor='int3c2e', aosym='s1', comp=1,
        shls_slice=(sh0, sh1, 0, sh1, 0, auxmol.nbas))
    return block.reshape((a1 - a0) * a1, auxmol.nao_nr())


def pair_order(runs, live=None, lower=True):
    """The shell runs' indices, most pairs first: the order a pass takes them
    in. The partners n of a run go up to its end (`lower_block`), or over
    every function where not `lower`; with every tile's `LiveShells` the
    pairs are those live on each tile, summed over the tiles."""
    a0 = np.array([run[2] for run in runs])
    a1 = np.array([run[3] for run in runs])
    if live is None:
        cost = (a1 - a0) * (a1 if lower else 1)
    else:
        cost = np.zeros(len(runs), dtype=np.int64)
        for tile in live:
            cost += tile.pair_counts(a0, a1, lower)
    return sorted(range(len(runs)), key=lambda ib: (-cost[ib], ib))


def pair_products(X, a0, pairs, m_fastest=False):
    """K[g, (m, n)] = w_n X_gm X_gn over the `PairBlock` `pairs` of the run
    that starts at a0, w_n = 2 below a0 and 1 inside the run: with
    `lower_block`, sum over the runs of K B = sum_mn (P|mn) X_gm X_gn, each
    pair m != n of two runs taken once for both orders (exactly: the weight
    is a power of two). m_fastest: the pairs as K[g, (n, m)], the order of
    an integral block's own memory (`three_centre_block`)."""
    M, W = np.take(X, pairs.m, axis=1), np.take(X, pairs.n, axis=1)
    W[:, :np.searchsorted(pairs.n, a0)] *= 2.0
    if m_fastest:
        return (W[:, :, None] * M[:, None, :]).reshape(len(X), -1)
    return (M[:, :, None] * W[:, None, :]).reshape(len(X), -1)


def run_product(X_t, pairs, a0, a1, own, hold=None):
    """One run's rows of E^T on one tile, (points, naux): K B over the
    `LivePairs` `pairs`, B the rows of the run's block `own` (`lower_block`),
    the pairs' blocks one after the other."""
    out = None
    for block in pairs.blocks:
        K = pair_products(X_t, a0, block)
        B = own if pairs.whole else take_threaded(own, block.rows(a0, a1),
                                                  axis=0)
        if hold is not None:
            hold('pair_products', K.nbytes + (0 if pairs.whole else B.nbytes))
        if out is None:
            out = K @ B
        else:
            out += K @ B
        del K, B
    return out


def projection_rows(mol, auxmol, X_own, numerics=None, comm=None, hold=None,
                    node=None, live=None):
    """{t: E^T_t}, E[P, g] = sum_mn (P|mn) X_gm X_gn on this rank's tiles
    (X_own, {tile: collocation}), one pass over the shell runs
    (`fit_shell_runs`), largest first.

    Every node makes the whole pass itself: the runs go in rounds of one per
    rank of the node, each rank evaluates its run's integrals, and no
    integral block crosses a node. Each tile adds the runs in the one fixed
    order whoever evaluated them, the same calls on the same shapes: the same
    bits at every rank and node count. node: the ranks that share the block
    (`node_comm` of `comm` when None; a test hands smaller groups). live:
    every tile's `LiveShells`, or None to multiply every pair on every
    tile.

    The pass reads the pairs once, by the symmetry (P|mn) = (P|nm): a run of
    AOs m takes nu up to its end (`lower_block`) and adds E^T += K B, one
    matrix product over the pairs (`pair_products`), half the integrals and
    half the products of a pass over every pair. The block stays with the
    rank that evaluated it: the node's tiles' collocations are shared once,
    the run's owner makes K B for every tile of the node, tile by tile, and
    each tile's owner receives its products of the round and adds them in run
    order (`_owner_products`), a tile's rows where the block is the run's
    pairs times naux.
    """
    comm = current_comm() if comm is None else comm
    split = node is None
    if split:
        node = node_comm(comm)
    rank, nranks = (0, 1) if node is None else (node.Get_rank(),
                                                node.Get_size())
    naux = auxmol.nao_nr()
    runs = fit_shell_runs(mol, auxmol, numerics)
    order = pair_order(runs, live)
    Et = {t: np.zeros((len(x), naux)) for t, x in X_own.items()}
    if hold is not None:
        hold('E_rows', total_bytes(Et.values()))
    try:
        # the node's tiles on every rank of it, in tile order per rank, for
        # the runs' owners to make every tile's products
        node_tiles = (None if nranks == 1 else
                      [sorted(part.items()) for part in node.allgather(X_own)])
        if hold is not None and node_tiles is not None:
            hold('node_tiles', sum(X_t.nbytes for part in node_tiles
                                   for _, X_t in part))
        for c0 in range(0, len(order), nranks):
            batch = order[c0:c0 + nranks]
            own = (np.ascontiguousarray(lower_block(mol, auxmol,
                                                    runs[batch[rank]]))
                   if rank < len(batch) else None)
            if hold is not None and own is not None:
                hold('run_block', own.nbytes)
            if node_tiles is not None:
                _owner_products(own, runs, batch, node_tiles, X_own, Et,
                                naux, node, hold, live)
                continue
            _, _, a0, a1 = runs[batch[0]]
            for t, X_t, pairs in live_on(X_own.items(), live, a0, a1):
                Et[t] += run_product(X_t, pairs, a0, a1, own, hold)
    finally:
        if split and node is not None and node is not comm:
            node.Free()
    return Et


def _owner_products(own, runs, batch, node_tiles, X_own, Et, naux, node,
                    hold, live):
    """One round of `projection_rows`' lower pass on a node: this rank's run
    block `own` (None past the round's runs) times K of every tile of the
    node the run is live on (`run_product`, one product a tile, the call a
    tile's owner would make), each owner's products sent to it in one
    exchange, and every tile of this rank adding the round's products in run
    order. Sender and receiver leave out the same tiles (`live_on`)."""
    rank, nranks = node.Get_rank(), node.Get_size()
    empty = np.empty((0, naux))
    send = [empty] * nranks
    if own is not None:
        a0, a1 = runs[batch[rank]][2], runs[batch[rank]][3]
        made = 0
        for peer, part in enumerate(node_tiles):
            part = live_on(part, live, a0, a1)
            if not part:
                continue
            buf = np.empty((sum(len(X_t) for _, X_t, _ in part), naux))
            r = 0
            for _, X_t, pairs in part:
                buf[r:r + len(X_t)] = run_product(X_t, pairs, a0, a1, own,
                                                  hold)
                r += len(X_t)
            send[peer] = buf
            made += buf.nbytes
        if hold is not None:
            hold('run_products', made)
    mine = [live_on(sorted(X_own.items()), live, *runs[ib][2:]) for ib in batch]
    recv = [(sum(len(X_t) for _, X_t, _ in mine[pos])
             if pos < len(batch) else 0, naux) for pos in range(nranks)]
    got = exchange_blocks(send, recv, node)
    send = None
    if hold is not None:
        hold('run_received', sum(g.nbytes for g in got))
    for pos, part in enumerate(mine):
        r = 0
        for t, X_t, _ in part:
            Et[t] += got[pos][r:r + len(X_t)]
            r += len(X_t)


def ao_product_fit_rows(mol, auxmol, coords, numerics=None, comm=None,
                        block=None, tiles=None, timings=None):
    """The AO-product fit's M^T as this rank's block-cyclic tiles of `block`
    points (FIT_CHOLESKY_BLOCK when None), a `separable_ri.RowFit`: the
    row fit of the module docstring, the same bits at every rank count.

    tiles: a `separable_ri.FitTiles` of this fit another stage holds (the
    distributed ISDF-K SCF's), read in place of fitting where it is this
    fit -- the AO-product test set, molecule, auxiliary basis, points, tile
    edge, settings and ranks -- and ignored otherwise.
    timings: filled with 'fit_gram', 'fit_integrals', 'fit_cholesky'
    (factorization and both substitutions); read from `tiles`,
    'fit_collocation' and 'fit_reused_tiles'.
    """
    settings = fit_settings(numerics, 'l_max_second', 'pair_tol',
                            'regularization', 'block_memory_gb')
    regularization = settings[2]
    comm = current_comm() if comm is None else comm
    rank, nranks = (0, 1) if comm is None else (comm.Get_rank(),
                                                comm.Get_size())
    if nranks > 1:
        coords = lockstep(coords, comm)
    block = tile_edge(block)
    if tiles is not None:
        _t = time.time()
        handed = tiles.row_fit(mol, auxmol, coords, block, comm, settings,
                               test_set='ao_products')
        if handed is not None:
            if timings is not None:
                timings['fit_collocation'] = time.time() - _t
                timings['fit_reused_tiles'] = len(handed.mt)
            return handed
    nk = len(coords)
    grid, owners, (e0, e1) = row_layout(nk, block, comm)
    mine = owners[rank]
    hold = Held(('metric_lu', 'X_rows', 'X_ext', 'stream_tile', 'S_rows',
                 'E_rows', 'node_tiles', 'run_block', 'pair_products',
                 'run_products', 'run_received', 'panel', 'MT_rows'))

    _t = time.time()
    lu = scipy.linalg.lu_factor(auxmol.intor('int2c2e', aosym='s1'))
    if nranks > 1:
        # one metric, rank 0's, for every tile's solve
        lu = lockstep(lu, comm, check=True)
    hold('metric_lu', lu[0].nbytes)
    S, d, X_own, X_ext, live = product_gram_tiles(
        mol, coords, grid, owners, rank, numerics, (e0, e1), hold, comm)
    if timings is not None:
        timings['fit_gram'] = time.time() - _t
    _t = time.time()
    R = projection_rows(mol, auxmol, X_own, numerics, comm, hold, live=live)
    del X_own
    for i in mine:
        # F^T = E^T V^-1 (V symmetric), balanced
        R[i] = np.ascontiguousarray(scipy.linalg.lu_solve(lu, R[i].T).T)
        R[i] *= d[slice(*grid[i]), None]
    del lu
    if timings is not None:
        timings['fit_integrals'] = time.time() - _t
    _t = time.time()
    diagonal, panels = cholesky_tiles(S, grid, owners, rank, comm, [R],
                                      regularization, hold)
    backward_tiles(diagonal, panels, R, grid, owners, rank, comm, keep=False)
    for i in mine:
        R[i] *= d[slice(*grid[i]), None]
    if timings is not None:
        timings['fit_cholesky'] = time.time() - _t
    hold('MT_rows', total_bytes(R.values()))
    return RowFit(nk, block, comm, R, X_ext, (e0, e1), dict(hold))


# ---------------------------------------------------------------- the pivot

def pivot_gb(n_parent, count, comm=None):
    """GB one rank holds for the pivot: its tiles' collocation is counted by
    the caller's basis, its factor columns (count, rows) here, at the most
    tiles any rank owns, and the factor columns of a block's candidates
    (count, ISDF_PIVOT_CANDIDATES)."""
    ntiles = len(point_tiles(n_parent))
    size = 1 if comm is None else comm.Get_size()
    rows = -(-ntiles // size) * FIT_CHOLESKY_BLOCK
    rows = min(rows, n_parent) + min(ISDF_PIVOT_CANDIDATES, n_parent)
    return 8.0 * count * rows / BYTES_PER_GB


def column_pivots(mol, coords, count, numerics=None, comm=None,
                  candidates=None, timings=None, stop_fraction=None, minimum=0,
                  orbits=None, scores=None):
    """The first `count` pivots of the pivoted Cholesky factorization of the
    balanced AO-product Gram matrix G over `coords` (the largest remaining
    diagonal first, ties to the lowest index), stopping early where the
    largest remaining diagonal falls to n eps max(diag G) (LAPACK dpstrf's
    rule; warned, `ISDFPivotShort`).

    stop_fraction: the relative threshold that stops the pivot (`pivot_threshold`):
    it ends, silently, at the first pivot whose residual diagonal is at most
    stop_fraction x the largest diagonal of G, once `minimum` pivots are taken;
    `count` is then the ceiling (the parent's size), the factor columns grow
    in steps up to the pivot's own count and a step that would hold more than
    ISDF_PIVOT_MAX_GB on one rank is refused. The pivots of a threshold run
    are the first ones of the count run, in the same order and bits.

    G is never formed: column p, G[:, p] = (X x_p)^2 d d_p + reg e_p, is
    made from the pivot's collocation row, and only the factor's columns are
    kept, (count, rows) per rank. The pivots are taken in blocks, so that the
    factor is read once a block by a matrix product rather than once a pivot:

      candidates  the `candidates` points of largest residual diagonal
                  (ISDF_PIVOT_CANDIDATES when None), C, and the largest
                  residual outside them, tau, over every rank;
      block       the residual Gram matrix on C, G_CC - L_C^T L_C, pivoted
                  greedily for as long as its largest residual beats tau
                  (larger, or equal at a lower index): no point outside C can
                  then be the largest, as a residual only falls, so these are
                  the pivots the one-at-a-time selection takes;
      update      the block's factor columns on every point, (G[:, P] -
                  L^T L_P) R^-1 with R the block's triangular factor on its
                  pivots, and the residual diagonal.

    Every rank holds its own point tiles (their collocation, residual
    diagonal and factor columns) and the candidates' rows, gathered; the
    calls have shapes fixed by the tiles and the candidate count, so the
    pivots are the same at every rank count. The Tikhonov floor is the
    fit's regularization (`fit_settings`). timings: filled with the seconds
    of each part ('pivot_candidates', 'pivot_gather', 'pivot_block_gram',
    'pivot_block', 'pivot_update') and the block count ('pivot_blocks').

    orbits: (n, m) parent indices, each point's images under a symmetry the
    parent carries (-1 where it has none; `c4_orbits`), or None. A point the
    selection takes then brings its whole orbit: its images are taken next,
    whatever their residuals (above n eps max(diag G)), and the candidates
    of a block are closed under the orbits, so the kept points are closed
    too. A count is then a floor: the last orbit is finished, up to m points
    past it. None is the plain pivot, bit for bit.

    scores: a list, or None; given, each pivot's residual diagonal when it
    was taken is appended in pivot order, the number the threshold is
    compared with (`held_prefix` reads the threshold's points off it).
    """
    regularization, = fit_settings(numerics, 'regularization')
    comm = current_comm() if comm is None else comm
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    ncand = ISDF_PIVOT_CANDIDATES if candidates is None else int(candidates)
    if ncand < 1:
        raise ValueError(f'candidates={ncand}: a block needs at least one')
    clock = dict.fromkeys(('pivot_candidates', 'pivot_gather',
                           'pivot_block_gram', 'pivot_block',
                           'pivot_update'), 0.0)
    n = len(coords)
    mine = own_tiles(n, comm)
    # the rows of factor columns held: all of them, or (a stop_fraction) as many
    # as a block can need, grown as the pivot goes on
    extra = 0 if orbits is None else int(np.shape(orbits)[1])
    cap0 = (min(n, count + extra) if stop_fraction is None
            else min(count, max(int(minimum), 4 * ncand)))
    X, d, r, L = {}, {}, {}, {}
    for t, t0, t1 in mine:
        X[t] = np.ascontiguousarray(ao_values(mol, coords[t0:t1]))
        d[t] = inverse_row_norms(X[t])
        # (a a) d d is 1 up to rounding; its exact value, so the first pivot,
        # a tie of every point, goes to the lowest index whatever the
        # rounding
        r[t] = np.full(t1 - t0, 1.0 + regularization)
        L[t] = np.zeros((cap0, t1 - t0))
    held = cap0
    nao = mol.nao_nr()
    index = (np.concatenate([np.arange(t0, t1) for _, t0, t1 in mine])
             if mine else np.empty(0, dtype=int))
    local = max((float(v.max()) for v in r.values()), default=-np.inf)
    largest = local if comm is None else max(comm.allgather(local))
    tol = n * np.finfo(float).eps * largest
    stop_at = None if stop_fraction is None else float(stop_fraction) * largest
    order, short, blocks = [], False, 0
    while len(order) < count and not short:
        j0 = len(order)
        _t = time.time()
        # this rank's best ncand + 1 (value, point), as floats (a point
        # index is exact in a double), padded; every rank's gathered
        want = ncand + 1
        cands = np.full((size * want, 2), [-np.inf, -1.0])
        resid = (np.concatenate([r[t] for t, _, _ in mine]) if mine
                 else np.empty(0))
        if resid.size:
            top = np.lexsort((index, -resid))[:want]
            cands[rank * want:rank * want + len(top), 0] = resid[top]
            cands[rank * want:rank * want + len(top), 1] = index[top]
        if comm is not None:
            allgather_blocks(cands, comm)
        cands = cands[cands[:, 1] >= 0]
        cands = cands[np.lexsort((cands[:, 1], -cands[:, 0]))]
        # tau: the best point outside the candidates (none: below all)
        tau = (cands[ncand, 0], cands[ncand, 1]) if len(cands) > ncand \
            else (-np.inf, np.inf)
        cands = cands[:ncand]
        cands = cands[cands[:, 0] > -np.inf]
        if orbits is not None and len(cands):
            cands = _orbit_closed(cands, orbits, r, mine, comm)
        pts = cands[:, 1].astype(int)
        owner = np.array([tile_owner(p // FIT_CHOLESKY_BLOCK, comm)
                          for p in pts], dtype=int)
        # the candidates' rows grouped by owner, by point within an owner
        place = np.lexsort((pts, owner))
        pts, owner, value = pts[place], owner[place], cands[place, 0]
        clock['pivot_candidates'] += time.time() - _t
        _t = time.time()
        nc = len(pts)
        if stop_fraction is not None and j0 + min(nc, count - j0) > held:
            # every rank grows alike: the sizes come from the gathered
            # candidates and the count
            held = min(count, max(j0 + min(nc, count - j0), 2 * held))
            gb = pivot_gb(n, held, comm)
            if gb > ISDF_PIVOT_MAX_GB:
                raise MemoryError(
                    f'the pivot holds {held} factor columns over the parent '
                    f'rows one rank owns ({n} parent points), {gb:.3g} GB, '
                    f'above ISDF_PIVOT_MAX_GB = {ISDF_PIVOT_MAX_GB:g} GB; '
                    'run it over more ranks or give a larger threshold')
            for t, t0, t1 in mine:
                L[t] = np.vstack([L[t], np.zeros((held - len(L[t]), t1 - t0))])
        rows = np.empty((nc, nao + 1 + j0))
        for i in np.flatnonzero(owner == rank):
            tp = pts[i] // FIT_CHOLESKY_BLOCK
            kp = pts[i] - tp * FIT_CHOLESKY_BLOCK
            rows[i, :nao] = X[tp][kp]
            rows[i, nao] = d[tp][kp]
            rows[i, nao + 1:] = L[tp][:j0, kp]
        if comm is not None and size > 1:
            bounds = np.searchsorted(owner, np.arange(size + 1))
            allgather_ranges(rows, [[(int(bounds[q]), int(bounds[q + 1]))]
                                    if bounds[q + 1] > bounds[q] else []
                                    for q in range(size)], comm)
        x_c, d_c, l_c = rows[:, :nao], rows[:, nao], rows[:, nao + 1:]
        clock['pivot_gather'] += time.time() - _t
        _t = time.time()
        # the residual Gram matrix on the candidates, its diagonal the
        # residuals the selection reads
        R = x_c @ x_c.T
        R *= R
        R *= d_c[:, None]
        R *= d_c[None, :]
        if j0:
            R -= l_c @ l_c.T
        R[np.diag_indices(nc)] = value
        clock['pivot_block_gram'] += time.time() - _t
        _t = time.time()
        if orbits is None:
            res = value.copy()
            room = min(nc, count - j0)
            Lb = np.zeros((room, nc))
            chosen, roots, tops = [], [], []
            for s in range(room):
                top = float(res.max())
                k = int(pts[res == top].min())
                k = int(np.flatnonzero(pts == k)[0])
                if s and not (top > tau[0] or (top == tau[0] and pts[k] < tau[1])):
                    break
                if (stop_at is not None and top <= stop_at and top > tol
                        and j0 + s >= minimum):
                    # the threshold decides the count: not a short pivot
                    short = True
                    break
                if top <= tol:
                    flag('isdf_pivot_rank_short',
                         f'the parent grid spans the AO products to numerical '
                         f'rank {j0 + s}, below the {count} points asked for: '
                         f'{j0 + s} points are kept', ISDFPivotShort)
                    short = True
                    break
                col = R[:, k] - Lb[:s].T @ Lb[:s, k] if s else R[:, k].copy()
                roots.append(np.sqrt(top))
                tops.append(top)
                Lb[s] = col / roots[-1]
                res -= Lb[s] * Lb[s]
                res[k] = -np.inf
                chosen.append(k)
        else:
            # the orbit pivot: a point the plain rule takes brings its
            # images next (`forced`), whatever tau and the threshold say
            res = value.copy()
            room = min(nc, held - j0)
            Lb = np.zeros((room, nc))
            chosen, roots, tops, forced = [], [], [], []
            where = {int(p): i for i, p in enumerate(pts)}
            while len(chosen) < room:
                s = len(chosen)
                if forced:
                    k = forced.pop(0)
                    top = float(res[k])
                    if top <= tol:
                        continue
                else:
                    if j0 + s >= count:
                        break
                    top = float(res.max())
                    k = int(pts[res == top].min())
                    k = where[k]
                    if s and not (top > tau[0]
                                  or (top == tau[0] and pts[k] < tau[1])):
                        break
                    if (stop_at is not None and top <= stop_at and top > tol
                            and j0 + s >= minimum):
                        short = True
                        break
                    if top <= tol:
                        flag('isdf_pivot_rank_short',
                             f'the parent grid spans the AO products to '
                             f'numerical rank {j0 + s}, below the {count} '
                             f'points asked for: {j0 + s} points are kept',
                             ISDFPivotShort)
                        short = True
                        break
                    forced = [where[int(q)] for q in orbits[pts[k]]
                              if q >= 0 and int(q) in where
                              and res[where[int(q)]] > -np.inf]
                col = R[:, k] - Lb[:s].T @ Lb[:s, k] if s else R[:, k].copy()
                roots.append(np.sqrt(top))
                tops.append(top)
                Lb[s] = col / roots[-1]
                res -= Lb[s] * Lb[s]
                res[k] = -np.inf
                chosen.append(k)
        chosen = np.array(chosen, dtype=int)
        b = len(chosen)
        clock['pivot_block'] += time.time() - _t
        if not b:
            break
        _t = time.time()
        # Y U = G[:, P] - L^T L_P, U upper triangular: the block's factor
        # entries on its own pivots, the residual roots on the diagonal
        U = np.triu(Lb[:b][:, chosen], 1)
        U[np.diag_indices(b)] = roots
        x_p = np.ascontiguousarray(x_c[chosen])
        d_p = d_c[chosen]
        l_p = np.ascontiguousarray(l_c[chosen]) if j0 else None
        p_pts = pts[chosen]
        for t, t0, t1 in mine:
            g = X[t] @ x_p.T
            g *= g
            g *= d[t][:, None]
            g *= d_p[None, :]
            inside = np.flatnonzero((p_pts >= t0) & (p_pts < t1))
            g[p_pts[inside] - t0, inside] += regularization
            if j0:
                g -= L[t][:j0].T @ l_p.T
            L[t][j0:j0 + b] = scipy.linalg.solve_triangular(
                U, g.T, trans='T', lower=False, check_finite=False)
            for s in range(b):
                r[t] -= L[t][j0 + s] * L[t][j0 + s]
            r[t][p_pts[inside] - t0] = -np.inf
        order.extend(int(p) for p in p_pts)
        if scores is not None:
            scores.extend(tops)
        blocks += 1
        clock['pivot_update'] += time.time() - _t
    if timings is not None:
        timings.update(clock)
        timings['pivot_blocks'] = blocks
    return np.array(order, dtype=int)


def _orbit_closed(cands, orbits, r, mine, comm):
    """The candidate rows (residual, point) of a block with every image of a
    candidate added (`column_pivots`' orbits) at its residual, gathered over
    the ranks; images already taken (residual -inf) are left out."""
    have = set(int(p) for p in cands[:, 1])
    extra = sorted({int(q) for p in cands[:, 1] for q in orbits[int(p)]
                    if q >= 0 and int(q) not in have})
    if not extra:
        return cands
    vals = np.full(len(extra), -np.inf)
    for i, q in enumerate(extra):
        t = q // FIT_CHOLESKY_BLOCK
        if t in r:
            vals[i] = r[t][q - t * FIT_CHOLESKY_BLOCK]
    if comm is not None and comm.Get_size() > 1:
        vals = np.max(np.array(comm.allgather(vals)), axis=0)
    add = np.column_stack([vals, np.array(extra, float)])[vals > -np.inf]
    return np.vstack([cands, add])


def c4_orbits(pts_local, scale=1.0):
    """(n_parent, 3) parent indices: each point's images under the rotations
    by 90, 180 and 270 degrees about its cloud's first local axis (-1 where
    the cloud has no point there within 1e-9 `scale`), the clouds of
    `parent_layout` in order. A linear reference's clouds sit on its axis
    (`separable_ri.atomic_frames`), and a Lebedev cloud carries these
    rotations, so every point has its three images."""
    from scipy.spatial import cKDTree
    out, start = [], 0
    for cloud in pts_local:
        cloud = np.asarray(cloud, float)
        img = np.full((len(cloud), 3), -1, dtype=int)
        if len(cloud):
            tree = cKDTree(cloud)
            tol = 1e-9 * max(scale, float(np.abs(cloud).max()))
            for j, t in enumerate((0.5 * np.pi, np.pi, 1.5 * np.pi)):
                c, s = np.cos(t), np.sin(t)
                rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
                d, i = tree.query(cloud @ rot.T)
                ok = d <= tol
                img[ok, j] = i[ok] + start
        out.append(img)
        start += len(cloud)
    return np.vstack(out) if out else np.zeros((0, 3), dtype=int)


def pivot_atoms(mol):
    """The atoms a per-atom pivot count is multiplied by: each atom past
    neon (Z > ISDF_CORE_Z, whose parent carries core shells) counts
    ISDF_HEAVY_PIVOT_WEIGHT atoms, every other atom one (constants.py has
    the measurement); mol.natm for a molecule of elements up to neon."""
    heavy = sum(1 for ia in range(mol.natm) if mol.atom_charge(ia) > ISDF_CORE_Z)
    return int(mol.natm) + (ISDF_HEAVY_PIVOT_WEIGHT - 1) * heavy


def scf_pivots_per_atom(mol):
    """The per-atom count of an ISDF-K mean field's default pivot count:
    ISDF_SCF_PIVOTS_PER_ATOM_PAST_NEON when the molecule holds an atom past
    neon, ISDF_PIVOT_POINTS_PER_ATOM otherwise (constants.py has the
    measurements)."""
    if any(mol.atom_charge(ia) > ISDF_CORE_Z for ia in range(mol.natm)):
        return ISDF_SCF_PIVOTS_PER_ATOM_PAST_NEON
    return ISDF_PIVOT_POINTS_PER_ATOM


def pivot_count(natm, n_parent, per_atom=None):
    """The point count pivoted where none is asked for:
    max(ISDF_PIVOT_FRACTION x n_parent, per_atom x natm), at most the parent
    (constants.py has the measurements). per_atom: the input's
    `pivot_points_per_atom`; None is ISDF_PIVOT_POINTS_PER_ATOM."""
    per_atom = ISDF_PIVOT_POINTS_PER_ATOM if per_atom is None else int(per_atom)
    want = max(int(np.ceil(ISDF_PIVOT_FRACTION * n_parent)),
               per_atom * int(natm))
    return min(int(n_parent), want)


def level_pivot_floor(mol, level, basis=None, per_atom=None):
    """The default pivot count's floor that a named accuracy level carries:
    the sum over the atoms of ISDF_GRID_PIVOTS_PER_ATOM of `level` at each
    atom's basis (`basis`, `mol`'s where None; a per-element or per-atom map
    gives each atom its own), an atom whose basis carries none counting the
    default count's per-atom count (`per_atom`, None
    ISDF_PIVOT_POINTS_PER_ATOM), so it never takes the total
    below what those atoms get by default; None where no atom's basis
    carries one. The floor only raises the default count
    (`pivoted_points`' floor, `FrozenFactorization.pivots_grown`). Only a
    level named ('G1', 'G2', 'G3') carries one. Explicit shell counts mean
    what they say with the default count (`pivot_count`), also where they
    equal a level's: an input never changes meaning because a level was
    later defined at its counts."""
    if not isinstance(level, str) or ',' in level:
        return None
    default = ISDF_PIVOT_POINTS_PER_ATOM if per_atom is None else int(per_atom)
    basis, name = basis or mol.basis, level.strip().upper()
    carried = [ISDF_GRID_PIVOTS_PER_ATOM.get(
        element_basis_name(basis, grid_key(mol, ia)), {}).get(name)
        for ia in range(mol.natm)]
    if all(n is None for n in carried):
        return None
    weight = [ISDF_HEAVY_PIVOT_WEIGHT if mol.atom_charge(ia) > ISDF_CORE_Z else 1
              for ia in range(mol.natm)]
    return sum(w * (default if n is None else int(n))
               for w, n in zip(weight, carried))


def grown_pivot_count(count, n_parent):
    """The point count a default count `count` grows to where its factors
    miss an orbital density: ISDF_PIVOT_GROWTH times as many, at most the
    parent's `n_parent`."""
    return min(int(n_parent), ISDF_PIVOT_GROWTH * int(count))


def pivots_grown(count, grown, n_parent, exc):
    """Warn, as the named flag 'isdf_pivots_grown', that the factors on
    `count` pivoted points missed the orbital densities `exc`
    (`UnrepresentedOrbitals`) names and that the points are pivoted again,
    `grown` of the parent's `n_parent`."""
    worst = int(exc.orbitals[0])
    flag('isdf_pivots_grown',
         f'the separable-RI factors on {count} pivoted points miss '
         f'{len(exc.orbitals)} orbital densities (worst orbital {worst}: '
         f'relative Coulomb residual {exc.residuals[worst]:.3g}); the points '
         f'are pivoted again, {grown} of the {n_parent} parent points',
         ISDFPivotsGrown, stacklevel=3)


def orbitals_unrepresented(exc, count, n_parent):
    """Warn, as the named flag 'isdf_orbitals_unrepresented', that the factors
    on `count` pivoted points (of the parent's `n_parent`, None where it is
    not known) miss the orbital densities `exc` (`UnrepresentedOrbitals`)
    names, on a count that can grow no further, and that the run goes on with
    these factors. The orbitals and their relative residuals are in the
    text; a kernel built on them can bind spurious pairs below the gap."""
    named = ', '.join(f'{int(p)} ({exc.residuals[int(p)]:.3g})'
                      for p in exc.orbitals[:ISDF_REFUSED_ORBITALS_NAMED])
    more = ('' if len(exc.orbitals) <= ISDF_REFUSED_ORBITALS_NAMED else
            f' and {len(exc.orbitals) - ISDF_REFUSED_ORBITALS_NAMED} more')
    parent = '' if n_parent is None else f' of the {n_parent}-point parent'
    flag('isdf_orbitals_unrepresented',
         f'the separable-RI factors on {count} pivoted points{parent}, a '
         f'count that cannot grow, miss {len(exc.orbitals)} orbital '
         f'densities (relative Coulomb residual above the bar; orbital '
         f'(residual): {named}{more}); the run goes on with these factors, '
         f'whose kernel can bind spurious pairs below the gap',
         ISDFOrbitalsUnrepresented, stacklevel=3)


def refused_on_parent(exc, count, n_parent):
    """`exc` (`UnrepresentedOrbitals`) on a default count grown to the whole
    parent, or to the parent's numerical rank, saying so."""
    return UnrepresentedOrbitals(
        f'{exc} The default pivot count was grown to {count} points of the '
        f'{n_parent}-point parent grid, as far as the parent spans the AO '
        f'products, and still misses them.', exc.orbitals, exc.residuals)


def on_grown_pivots(attempt, count, n_parent, explicit, spent=None):
    """(attempt(count), count): `attempt` on `count` pivoted points, where it
    refuses (`UnrepresentedOrbitals`) on a count no caller asked for
    (`explicit` False) again on `grown_pivot_count`'s, until it passes or the
    count is the parent's `n_parent`; an explicit count, and the parent, are
    refused as `attempt` refuses them. spent: () -> True where the last
    attempt's pivot stopped below its count at the parent's numerical rank
    (`ISDFPivotShort`), which more points cannot raise: refused then too."""
    count = int(count)
    while True:
        try:
            return attempt(count), count
        except UnrepresentedOrbitals as exc:
            if explicit:
                raise
            if count >= n_parent or (spent is not None and spent()):
                raise refused_on_parent(exc, count, n_parent) from exc
            grown = grown_pivot_count(count, n_parent)
            pivots_grown(count, grown, n_parent, exc)
            count = grown


def pivot_key(mol, coords, count, numerics, comm, stop_fraction=None, minimum=0,
              orbits=False):
    """The key a pivot is kept under (`_made`): this rank's place, the
    molecule, the placed parent, the count and the fit's regularization
    (`fit_settings` of `numerics`); a threshold run also its threshold and
    the pivots it takes at least; an orbit pivot (`pivot_orbits`) its group."""
    regularization, = fit_settings(numerics, 'regularization')
    key = ('pivot', _rank_key(comm), content_key(mol), _array_key(coords),
           int(count), float(regularization))
    key = key if stop_fraction is None else key + (float(stop_fraction), int(minimum))
    return key + (PIVOT_ORBIT_GROUP,) if orbits else key


def held_prefix(key, stop_fraction, minimum, comm=None):
    """The pivots of the threshold run `key` (`pivot_key`) read off a count
    run on the same parent and regularization that `_made` still holds, or
    None where there is none or it ended above the threshold. A threshold
    run's pivots are the first ones of the count run (`column_pivots`): those
    before the first, past `minimum`, whose residual is at most
    `stop_fraction` of the largest diagonal, the first pivot's residual. One
    pivot then serves a mean field on a count and the factors on a threshold
    where the mean field is built first; in the other order each runs its
    own. A run in orbits (`pivot_orbits`, its key names the group) is never
    read: an image is taken whatever its residual, so the first residual
    below the threshold need not be where the threshold run ends. Under ranks
    (`comm`) it is read only where every rank holds it, as in `_made`."""
    with _MADE_LOCK:
        runs = [value for k, value in _MADE.items()
                if k[:4] == key[:4] and k[5:] == key[5:6]]
    found = None
    if runs:
        order, residual = max(runs, key=lambda run: len(run[0]))
        below = np.flatnonzero(
            residual[minimum:] <= float(stop_fraction) * residual[0])
        if below.size:
            found = order[:minimum + int(below[0])]
    if comm is not None and comm.Get_size() > 1:
        counts = comm.allgather(-1 if found is None else len(found))
        if min(counts) < 0 or len(set(counts)) > 1:
            return None
    return found


#: The group a linear molecule's pivots are closed under (`pivot_orbits`).
PIVOT_ORBIT_GROUP = 'C4'


def pivot_orbits(mol, pts_local):
    """The orbits a pivot of `mol`'s parent clouds `pts_local` closes its
    points under (`column_pivots`): the C4 rotations about the axis of a
    linear molecule (`body_frame.is_linear`, the clouds on its principal-axis
    frame, `separable_ri.atomic_frames`), None for any other."""
    if mol.natm < 2 or not is_linear(mol.atom_coords()):
        return None
    return c4_orbits(pts_local)


def pivoted_points(mol, element_radii, origins, frames, count, numerics=None,
                   comm=None, floor=None, per_atom=None, stop_fraction=None):
    """(pts_local, owner, parent_size): the `count` points pivoted from the
    parent grid (`parent_layout` on `element_radii` and `origins`, placed on
    `frames`) for the AO-product test set (`column_pivots`), each kept with
    its atom, in the parent's order; the clouds as
    `FrozenFactorization.coords` reads them. count None is `pivot_count`'s,
    or `floor` where that is larger (a default count grown before,
    `grown_pivot_count`), at most the parent; `floor` is refused beside an
    explicit count. per_atom: the per-atom count of that default
    (`pivot_count`). stop_fraction: the relative threshold that chooses the count
    instead (`column_pivots`): the pivot stops where it is reached, at least
    at `floor` points (a count grown before) and at most the parent; refused
    beside an explicit count and beside per_atom.

    A count above the parent's size, and a pivot whose factor columns would
    exceed ISDF_PIVOT_MAX_GB on one rank, are refused before anything is
    formed. Under ranks (`comm`, default `current_comm()`) every rank places
    the parent on the `frames` it is handed (a caller locksteps them).
    """
    comm = current_comm() if comm is None else comm
    pts_local, owner = parent_layout(mol, element_radii, origins)
    n_parent = len(owner)
    orbits = pivot_orbits(mol, pts_local)
    if floor is not None and count is not None:
        raise ValueError(f'floor={floor} grows the default count; an explicit '
                         f'pivot_points={count} is never grown')
    if stop_fraction is not None and (count is not None or per_atom is not None):
        raise ValueError(
            f'pivot_threshold={stop_fraction} beside pivot_points={count} / '
            f'pivot_points_per_atom={per_atom}: the count is chosen by the '
            'threshold or given, not both')
    if stop_fraction is not None:
        minimum = min(n_parent, 0 if floor is None else int(floor))
        gb = pivot_gb(n_parent, max(minimum, 1), comm)
        if gb > ISDF_PIVOT_MAX_GB:
            raise MemoryError(
                f'the pivot holds {minimum} factor columns over the parent '
                f'rows one rank owns ({n_parent} parent points), {gb:.3g} GB, '
                f'above ISDF_PIVOT_MAX_GB = {ISDF_PIVOT_MAX_GB:g} GB; run it '
                'over more ranks or give a larger threshold')
        coords = placed(mol, pts_local, frames)
        key = pivot_key(mol, coords, n_parent, numerics, comm, stop_fraction,
                        minimum, orbits is not None)

        def threshold_run():
            held = held_prefix(key, stop_fraction, minimum, comm)
            if held is not None:
                return held
            return column_pivots(mol, coords, int(n_parent), numerics, comm,
                                 stop_fraction=stop_fraction, minimum=minimum,
                                 orbits=orbits)
        keep = np.sort(_made(key, threshold_run, comm))
        return _kept_points(mol, pts_local, owner, keep, n_parent)
    if count is None:
        count = min(n_parent, max(pivot_count(pivot_atoms(mol), n_parent, per_atom),
                                  0 if floor is None else int(floor)))
    if count > n_parent:
        raise ValueError(
            f'pivot_points={count} exceeds the {n_parent} points of the '
            'parent grid; ask for fewer points or a larger level')
    gb = pivot_gb(n_parent, count, comm)
    if gb > ISDF_PIVOT_MAX_GB:
        raise MemoryError(
            f'the pivot holds {count} factor columns over the parent rows '
            f'one rank owns ({n_parent} parent points), {gb:.3g} GB, above '
            f'ISDF_PIVOT_MAX_GB = {ISDF_PIVOT_MAX_GB:g} GB; run it over more '
            'ranks or ask for fewer points')
    coords = placed(mol, pts_local, frames)

    def count_run():
        residual = []
        order = column_pivots(mol, coords, int(count), numerics, comm,
                              orbits=orbits, scores=residual)
        return order, np.array(residual)
    order, _ = _made(pivot_key(mol, coords, count, numerics, comm,
                               orbits=orbits is not None), count_run, comm)
    return _kept_points(mol, pts_local, owner, np.sort(order), n_parent)


def _kept_points(mol, pts_local, owner, keep, n_parent):
    """(pts_local, owner, parent_size) of the parent points `keep` (sorted
    indices), each with its atom."""
    starts = np.concatenate([[0], np.cumsum([len(p) for p in pts_local])])
    local = []
    for ia in range(mol.natm):
        mine = keep[(keep >= starts[ia]) & (keep < starts[ia + 1])] - starts[ia]
        local.append(pts_local[ia][mine])
    return local, owner[keep], n_parent
