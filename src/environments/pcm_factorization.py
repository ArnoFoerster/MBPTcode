"""One factorization of the PCM matrix per geometry, not two solves per cycle.

pyscf's polarizable continuum solves K q = R v and K^T x = v afresh on every
SCF iteration, each a dense O(n^3) in the number of surface points. K is built
from the cavity and the dielectric constant alone, so it does not change while
the density iterates: the factorization belongs outside the loop and only the
triangular solves belong inside.

WHAT THIS IS AND IS NOT WORTH. The triangular solves are 80 times cheaper than
the dense ones at anthracene's size and more above it, but measured against a
whole iteration they are a small part of it: on anthracene at Lebedev order 29,
a cycle spends 28 s in the exchange-correlation potential, 21 s building the
surface potential of the density and putting the charges back on the basis,
and 1.4 s in these two solves. So this is a few percent, taken because it is
free and exact, and not a cure.

The cost that dominates the continuum is the SURFACE POTENTIAL, which is
n_ao^2 x n_surf, and it shares its cubic growth with everything else. Both it
and these solves fall with the number of surface points, which is the knob that
actually moves: on formaldehyde the solvation energy changes by 0.4 meV between
Lebedev order 11 and order 29 while the potential costs four times more at 29.

THE SURFACE POTENTIAL ON TILES, SPLIT OVER RANKS. pyscf evaluates it, and the
reaction-field matrix `_get_vmat`, as (nao, nao, k) blocks of three-centre
integrals with k sized by `max_memory` alone, so a large memory share puts the
whole (nao, nao, n_surf) array in one block: 16 GB for a 62-atom emitter in
aug-cc-pVDZ, on every rank, in every SCF cycle. `tile_cavity` gives the PCM
object versions of both on `cavity_blocks` tiles instead. Where the SCF runs
over ranks, `distributed_fock` attaches its communicator (`attach_cavity_comm`)
for as long as it locks the continuum; each rank then evaluates only its share of
the tiles (`owned_blocks`, as the force does), so it holds one tile at a time
and the integrals cost about 1 / n of a cycle. The tiles depend on the cavity
and the basis alone (PCM_CAVITY_BLOCK_GB, libcint's index bound; a cavity past
one tile is cut into at least PCM_CAVITY_MIN_TILES), and the reaction-field
matrix is added tile by tile in tile order onto a running sum (over ranks on
element slices, a window of tiles at a time, `ordered_sliced_fold`), so the
result is the same bits at every rank count and no rank holds more than a
window's (nao, nao) terms. Every rank enters both calls
at the same point of the loop there, which is what the reduction needs; the
solvation loop's medium (`reaction_field.ContinuumField`) attaches the
region's communicator around its own calls for the same reason. Elsewhere the
tiles run replicated.

A rank keeps the tiles it evaluates, up to PCM_CAVITY_CACHE_GB, for as long as
the cavity and the basis are the ones they were evaluated at: every SCF cycle
and every response solve asks for the same integrals, the potential and the
reaction-field matrix once each per call. A kept tile is the array libcint
wrote, so the bits do not depend on what is kept. The solvation loop's medium,
which is asked twice a cycle, drops them after each of its calls
(`release_tiles`).
"""
import numpy as np
import scipy.linalg

from src.Base.environment_seam import cavity_comm
from src.Base.numerics.constants import (BYTES_PER_GB, PCM_CAVITY_BLOCK_GB, PCM_CAVITY_CACHE_GB,
                                         PCM_CAVITY_MIN_TILES)
from src.Base.utils.parallel.memory import fits
from src.Base.utils.parallel.mpi_grid import lockstep, ordered_sliced_fold, reduce_sum
from src.environments.pcm_derivatives import (cavity_blocks, cavity_cintopt, cavity_integrals,
                                              owned_blocks)

#: Attribute the factorization is cached under, on the PCM object itself.
_CACHE = '_cached_pcm_lu'
#: Attribute the kept cavity tiles live under (`_kept_tiles`).
_TILES = '_kept_cavity_tiles'


def _factorization(obj, K):
    """(lu, luT) for this K, rebuilt whenever `build` replaces the matrix."""
    cached = getattr(obj, _CACHE, None)
    if cached is not None and cached[0] is K:
        return cached[1], cached[2]
    lu, lu_t = scipy.linalg.lu_factor(K), scipy.linalg.lu_factor(K.T)
    setattr(obj, _CACHE, (K, lu, lu_t))
    return lu, lu_t


def _get_vind(self, dms):
    """pyscf's own reaction-field step with the two dense solves factorized.

    The body follows `pyscf.solvent.pcm.PCM._get_vind` exactly; only the two
    `numpy.linalg.solve` calls become triangular solves against a cached LU.
    A gate asserts this against the unpatched routine, so a change upstream
    shows up as a disagreement rather than as silence.
    """
    if not self._intermediates:
        self.build()

    nao = dms.shape[-1]
    dms = dms.reshape(-1, nao, nao)
    if dms.shape[0] == 2:
        dms = (dms[0] + dms[1]).reshape(-1, nao, nao)

    K = self._intermediates['K']
    R = self._intermediates['R']
    lu, lu_t = _factorization(self, K)
    v_grids_e = self._get_v(dms)
    v_grids = self.v_grids_n - v_grids_e

    b = np.dot(R, v_grids.T)
    q = scipy.linalg.lu_solve(lu, b).T

    vK_1 = scipy.linalg.lu_solve(lu_t, v_grids.T)
    qt = np.dot(R.T, vK_1).T
    q_sym = (q + qt) / 2.0

    vmat = self._get_vmat(q_sym)
    epcm = 0.5 * np.dot(q_sym[0], v_grids[0])

    self._intermediates['q'] = q[0]
    self._intermediates['q_sym'] = q_sym[0]
    self._intermediates['v_grids'] = v_grids[0]
    self._intermediates['dm'] = dms
    return epcm, vmat[0]


def cavity_tiles(nao, ngrids):
    """[(p0, p1)] tiles of the surface points: `cavity_blocks` (one
    integral component, PCM_CAVITY_BLOCK_GB, libcint's index bound); a cavity
    that needs more than one is cut finer, to at least PCM_CAVITY_MIN_TILES,
    so that many ranks can share it. One tile is pyscf's own block and its
    bits. A function of the cavity and the basis only."""
    tiles = cavity_blocks(nao, ngrids, comp=1, budget_gb=PCM_CAVITY_BLOCK_GB)
    if len(tiles) == 1:
        return tiles
    width = min(tiles[0][1] - tiles[0][0], -(-ngrids // PCM_CAVITY_MIN_TILES))
    width = max(width, 1)
    return [(p0, min(p0 + width, ngrids)) for p0 in range(0, ngrids, width)]


def _cavity_share(self, nao):
    """(tiles, comm): the [(index, (p0, p1))] tiles of `cavity_tiles` this
    rank evaluates (`owned_blocks`), and the communicator their partials are
    summed over (None: all of them, here)."""
    ngrids = self.surface['grid_coords'].shape[0]
    tiles = list(enumerate(cavity_tiles(nao, ngrids)))
    comm = cavity_comm(self)
    if comm is None or comm.Get_size() == 1:
        return tiles, None
    return [tiles[k] for k in owned_blocks(len(tiles), comm)], comm


def _geometry(self):
    """What a tile's integrals depend on: the AO basis and its centres, the
    surface points and their exponents."""
    mol, surface = self.mol, self.surface
    return (mol._atm, mol._bas, mol._env, surface['grid_coords'], surface['charge_exp'])


def _kept_tiles(self):
    """{index: integrals} this rank keeps for the current cavity and basis;
    emptied when either changed since the tiles were evaluated."""
    now = _geometry(self)
    kept = vars(self).get(_TILES)
    if kept is None or len(kept['at']) != len(now) or not all(
            np.array_equal(a, b) for a, b in zip(kept['at'], now)):
        kept = {'at': tuple(np.array(a, copy=True) for a in now), 'tiles': {}, 'bytes': 0}
        setattr(self, _TILES, kept)
    return kept


def release_tiles(pcm):
    """Drop the tiles `pcm` keeps (`_kept_tiles`). The next call evaluates
    them again, to the same bits."""
    vars(pcm).pop(_TILES, None)


def _cavity_integrals(self, tiles):
    """(index, (p0, p1), (nao, nao, p1 - p0) potential integrals) for each
    tile: pyscf's `_get_v` block, one tile at a time, kept for the next call
    while the rank's kept tiles stay within PCM_CAVITY_CACHE_GB."""
    kept = _kept_tiles(self)
    int3c2e = self.mol._add_suffix('int3c2e')
    cintopt = None
    for index, (p0, p1) in tiles:
        v_nj = kept['tiles'].get(index)
        if v_nj is None:
            if cintopt is None:
                cintopt = cavity_cintopt(self.mol, int3c2e)
            v_nj = cavity_integrals(self.mol, self.surface, p0, p1, int3c2e, cintopt)
            if kept['bytes'] + v_nj.nbytes <= PCM_CAVITY_CACHE_GB * BYTES_PER_GB:
                v_nj.setflags(write=False)
                kept['tiles'][index] = v_nj
                kept['bytes'] += v_nj.nbytes
        yield index, (p0, p1), v_nj
        v_nj = None


def _get_v(self, dms):
    """pyscf's `PCM._get_v` (the electronic potential on the surface points,
    (nset, n_surf)) on this rank's tiles; the other ranks' points are zero
    here until the sum, so it is exact. Over ranks the density is rank 0's:
    the tiles are pieces of one potential."""
    nao = dms.shape[-1]
    ngrids = self.surface['grid_coords'].shape[0]
    v_grids_e = np.zeros((dms.shape[0], ngrids))
    tiles, comm = _cavity_share(self, nao)
    if comm is not None:
        # a copy: a caller's array may be read-only
        dms = lockstep(np.array(dms), comm, check=True)
    for _, (p0, p1), v_nj in _cavity_integrals(self, tiles):
        for i in range(dms.shape[0]):
            v_grids_e[i, p0:p1] = np.einsum('ijL,ij->L', v_nj, dms[i])
    return reduce_sum(v_grids_e, comm)


def _get_vmat(self, q):
    """pyscf's `PCM._get_vmat` (the charges' potential on the basis,
    (nset, nao, nao)): each tile's term, added onto zero in tile order over
    all ranks' tiles, which with one tile is pyscf's bits.

    The terms are folded into the sum as they are made, a window of tiles at
    a time (`ordered_sliced_fold`; serially a running sum), never held
    together: a term is (nset, nao, nao) whatever the tile's width, and a
    large basis cuts the cavity into thousands of tiles (`cavity_tiles`).
    Over ranks the charges are rank 0's."""
    nao = self.mol.nao
    ngrids = self.surface['grid_coords'].shape[0]
    q = q.reshape(-1, ngrids)
    tiles, comm = _cavity_share(self, nao)
    if comm is not None:
        q = lockstep(np.array(q), comm, check=True)
    shape = (q.shape[0], nao, nao)

    def term(p0, p1, v_nj):
        return np.stack([-np.einsum('ijL,L->ij', v_nj, q[i, p0:p1])
                         for i in range(q.shape[0])])
    made = _cavity_integrals(self, tiles)
    if comm is None:
        total = np.zeros(shape)
        for _, (p0, p1), v_nj in made:
            total += term(p0, p1, v_nj)
        return total
    size = comm.Get_size()
    ntiles = len(cavity_tiles(nao, ngrids))
    owners = [k % size for k in range(ntiles)]                  # `owned_blocks`
    # a window of `per` tiles a rank: what a rank holds at once is that many
    # terms, its slices of the window's and its share of the running sum
    per = fits(PCM_CAVITY_BLOCK_GB, 3.0 * 8 * np.prod(shape, dtype=float))
    step = per * size

    def windows():
        for k0 in range(0, ntiles, step):
            k1 = min(k0 + step, ntiles)
            terms = {}
            for _ in range(sum(1 for k in range(k0, k1)
                               if owners[k] == comm.Get_rank())):
                index, (p0, p1), v_nj = next(made)
                terms[index - k0] = term(p0, p1, v_nj)
            yield terms, owners[k0:k1]
    return ordered_sliced_fold(windows(), comm, np.zeros(shape))


def tile_cavity(with_solvent):
    """Give one PCM object the tiled surface potential and reaction-field
    matrix (`_get_v`, `_get_vmat`), and return it. Idempotent."""
    if with_solvent is None or getattr(with_solvent, '_tiled_cavity', False):
        return with_solvent
    with_solvent._get_v = _get_v.__get__(with_solvent)
    with_solvent._get_vmat = _get_vmat.__get__(with_solvent)
    with_solvent._tiled_cavity = True
    return with_solvent


def factorize_once(with_solvent):
    """Give one PCM object the cached factorization and the tiled cavity
    integrals (`tile_cavity`), and return it.

    Idempotent, and safe on an object that is rebuilt: the cache is keyed on
    the identity of K, so a `build()` that replaces the matrix invalidates it.
    """
    if with_solvent is None or getattr(with_solvent, '_cached_factorization', False):
        return with_solvent
    with_solvent._get_vind = _get_vind.__get__(with_solvent)
    with_solvent._cached_factorization = True
    return tile_cavity(with_solvent)
