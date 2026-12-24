"""The xc grid skeleton's tiles over the threads of a process
(`skeleton_tiles._XCGridPass`): the bits of one tile after another.

A tile's pyscf calls run on the calling thread and its NumPy work on any
thread, one tile on one thread, so the number of tiles taken at a time cannot
move a bit. On water/cc-pVDZ, the superposition of atomic densities and a
random symmetric g, no SCF:

  (a) the potential's skeleton and the energy's, with an LDA, a GGA, a global
      hybrid and a meta-GGA, are the same bits at 1, 2, 5 and 16 threads, and
      with more threads than tiles; the threads are shown to be used;
  (b) an exception in a tile reaches the caller from either threaded step, the
      first tile's if two raise, and the next call gives the same bits again;
  (c) the run is no longer than what is left of max_memory allows, one tile
      where nothing is left, and every length gives the same bits;
  (d) over 2 and 3 simulated ranks the tiles are claimed in runs, on the
      rank's own thread only, each tile once, and every rank holds the
      one-rank sum to a few ulp, also where the ranks have room for different
      numbers of tiles: they agree on the smallest.

The thread count is planted in the module (`openmp_threads`): pyscf's own
OpenMP count stays what it is, since its matrix products are cut by it.
"""
import pathlib
import sys
import threading

import numpy as np
import pytest
from pyscf import dft, gto

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from src.Base.utils.parallel.mpi_grid import current_comm  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.gradients import skeleton_tiles  # noqa: E402
from tests.pins import assert_same  # noqa: E402

WATER = 'O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692'
#: Points per tile that leave the grid in fewer tiles than MANY threads.
WIDE_TILE = 12000
MANY = 16


@pytest.fixture(scope='module')
def system():
    """(mol, grids, dm, g_ao)."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc='pbe')
    mf.grids.build()
    a = np.random.default_rng(11).standard_normal((mol.nao, mol.nao))
    return mol, mf.grids, np.asarray(mf.get_init_guess()), a + a.T


def pieces(system, xc, tile=None):
    """The potential's and the energy's skeleton, (2, natm, 3)."""
    mol, grids, dm, g_ao = system
    ni = dft.numint.NumInt()
    return np.array([
        skeleton_tiles.xc_grid_skeleton(mol, grids, ni, xc, g_ao, dm,
                                        tile=tile),
        skeleton_tiles.xc_energy_grid_skeleton(mol, grids, ni, xc, dm,
                                               tile=tile)])


def set_threads(monkeypatch, n):
    monkeypatch.setattr(skeleton_tiles, 'openmp_threads', lambda: n)


# ------------------------------------------------------- (a) the same bits
@pytest.mark.parametrize('xc', ('lda,vwn', 'pbe', 'pbe0', 'tpss'))
def test_every_thread_count_gives_the_same_bits(system, xc, monkeypatch):
    set_threads(monkeypatch, 1)
    one = pieces(system, xc)
    assert np.abs(one).max() > 1e-3
    seen, own = set(), skeleton_tiles.becke_weight_response

    def watched(*args):
        seen.add(threading.current_thread())
        return own(*args)

    monkeypatch.setattr(skeleton_tiles, 'becke_weight_response', watched)
    for n in (2, 5, MANY):
        seen.clear()
        set_threads(monkeypatch, n)
        assert np.array_equal(pieces(system, xc), one), n
        assert any(t is not threading.current_thread() for t in seen), n


def test_more_threads_than_tiles(system, monkeypatch):
    ntiles = len(skeleton_tiles.xc_grid_tiles(len(system[1].weights),
                                              WIDE_TILE))
    assert 1 < ntiles < MANY
    set_threads(monkeypatch, 1)
    one = pieces(system, 'pbe0', WIDE_TILE)
    set_threads(monkeypatch, MANY)
    assert np.array_equal(pieces(system, 'pbe0', WIDE_TILE), one)


# ------------------------------------------------------- (b) an exception
@pytest.mark.parametrize('step', ('densities', 'addend'))
@pytest.mark.parametrize('threads', (1, 4))
def test_an_exception_in_a_tile_reaches_the_caller(system, step, threads,
                                                   monkeypatch):
    set_threads(monkeypatch, threads)
    want = pieces(system, 'pbe')
    own, made = skeleton_tiles._XCTile, []

    class Failing(own):
        def __init__(self, *args):
            super().__init__(*args)
            self.number = len(made)
            made.append(self.number)

    def fails(self):
        if self.number in (2, 3):
            raise ArithmeticError(f'tile {self.number}')
        return getattr(own, step)(self)

    setattr(Failing, step, fails)
    with monkeypatch.context() as planted:
        planted.setattr(skeleton_tiles, '_XCTile', Failing)
        with pytest.raises(ArithmeticError, match='tile 2'):
            pieces(system, 'pbe')
    assert np.array_equal(pieces(system, 'pbe'), want)


# ------------------------------------------------------- (c) the memory
def test_the_run_fits_the_memory(system, monkeypatch):
    mol, grids, _, _ = system
    tiles = skeleton_tiles.xc_grid_tiles(len(grids.weights))
    set_threads(monkeypatch, 8)
    monkeypatch.setattr(skeleton_tiles, 'left_mb', lambda budget: budget)
    tile_mb = skeleton_tiles.xc_tile_bytes(mol, 'GGA', tiles[0][1]) / 1e6

    def width(max_memory):
        return skeleton_tiles.xc_run_width(mol, 'GGA', tiles, max_memory)

    assert [width(m * tile_mb) for m in (-1.0, 0.5, 3.5, 100.0)] == [1, 1, 3, 8]


def test_the_run_length_moves_no_bit(system, monkeypatch):
    set_threads(monkeypatch, 1)
    one = pieces(system, 'pbe0')
    set_threads(monkeypatch, 4)
    for width in (1, 3, 7):
        monkeypatch.setattr(skeleton_tiles, 'xc_run_width',
                            lambda *args, w=width, **kwargs: w)
        assert np.array_equal(pieces(system, 'pbe0'), one), width


# ------------------------------------------------------- (d) the ranks
@pytest.mark.parametrize('size', (2, 3))
@pytest.mark.parametrize('room', ('equal', 'uneven'))
def test_the_ranks_claim_runs_on_their_own_thread(system, size, room,
                                                  monkeypatch):
    mol, grids, dm, g_ao = system
    tiles = skeleton_tiles.xc_grid_tiles(len(grids.weights))
    ntiles, run = len(tiles), 4
    set_threads(monkeypatch, 4)
    one = pieces(system, 'pbe0')[0]
    if room == 'uneven':
        # rank 0 has room for four tiles, rank 1 for two, rank 2 for three:
        # runs of different lengths would skip tiles or take them twice
        tile_mb = skeleton_tiles.xc_tile_bytes(mol, 'GGA', tiles[0][1]) / 1e6
        run = 2
        monkeypatch.setattr(
            skeleton_tiles, 'left_mb', lambda budget:
            (4.5, 2.5, 3.5)[current_comm().Get_rank()] * tile_mb)
    own_claimed, own_tile = skeleton_tiles.claimed, skeleton_tiles._XCTile
    windows, made, lock = [], [], threading.Lock()

    def watched(order, comm):
        order, rank = list(order), threading.current_thread()
        with lock:
            windows.append(order)
        for item in own_claimed(order, comm):
            assert threading.current_thread() is rank
            yield item

    class Counted(own_tile):
        def __init__(self, *args):
            # the steps that call pyscf stay on the rank's own thread
            assert current_comm() is not None
            super().__init__(*args)
            with lock:
                made.append(self)

    monkeypatch.setattr(skeleton_tiles, 'claimed', watched)
    monkeypatch.setattr(skeleton_tiles, '_XCTile', Counted)

    def rank(comm):
        passed = skeleton_tiles.xc_grid_pass(
            mol, grids, dft.numint.NumInt(), 'pbe0', g_ao, dm)
        return skeleton_tiles.tile_sums([passed], mol.natm)[0]

    out = run_simulated(rank, size)
    assert len(made) == ntiles
    assert windows == [[(0, t) for t in range(0, ntiles, run)]] * size
    for r, got in enumerate(out):
        assert_same(got, one, quantity='gradient', label=(size, r))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
