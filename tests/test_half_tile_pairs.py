"""Half of the grid's tile pairs, in the polarizability on grid tiles.

WHAT BREAKS IF THIS FAILS. Pi(i.tau) = G^o * G^v is symmetric over the grid,
so the tile sweeps form one of the blocks (p, q) and (q, p) and take the other
as its transpose. A pair left out, formed twice or a diagonal block counted
twice moves every screened interaction built on the grid tiles.

Random factors, no molecule:
  * each pair of tiles is held by exactly one of the two, and the tiles hold
    equally many to one block;
  * proj(tau) against the explicit sum over all pairs of points, in an odd
    and an even number of tiles, the last one short, at 1, 2 and 3 simulated
    ranks, both ways of adding the tiles up, to the rounding of the two sums.
"""
import numpy as np
import pytest

from src.Base.utils.parallel.mpi_grid import contiguous_block
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.LinearResponse import space_time

SIZES = (1, 2, 3)
ULP = np.finfo(float).eps
#: 150 points: 5 tiles of 32 and 4 of 40, the last one short in both
M, NMO, NOCC, NAUX, BLOCKS = 150, 12, 4, 18, (32, 40)
TAU = np.array([0.1, 0.7, 1.9])


def random_case(seed=11):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((M, NMO)) * 0.3
    D = rng.standard_normal((M, NAUX)) * 0.3
    eps = np.sort(rng.uniform(-1.0, 1.0, NMO))
    eps[:NOCC] -= 1.0
    return X, D, eps, 0.5 * (eps[NOCC - 1] + eps[NOCC])


def greens(X, eps, mu, tau):
    """(G^o, G^v) over the whole grid."""
    w = np.exp((eps[:NOCC] - mu) * tau)
    u = np.exp(-(eps[NOCC:] - mu) * tau)
    return ((X[:, :NOCC] * w) @ X[:, :NOCC].T,
            (X[:, NOCC:] * u) @ X[:, NOCC:].T)


def full_proj(X, D, eps, mu, tau):
    """-2 D^T Pi D over every pair of points."""
    Go, Gv = greens(X, eps, mu, tau)
    return -2.0 * D.T @ (Go * Gv) @ D


@pytest.mark.parametrize('ntiles', range(1, 10))
def test_each_pair_of_tiles_is_held_once(ntiles):
    held = np.array([[space_time.holds_pair(p, q, ntiles)
                      for q in range(ntiles)] for p in range(ntiles)])
    assert held.diagonal().all()
    off = held ^ np.eye(ntiles, dtype=bool)
    assert np.array_equal(off ^ off.T, ~np.eye(ntiles, dtype=bool))
    each = held.sum(axis=1)
    assert each.max() - each.min() <= (ntiles % 2 == 0)


def test_the_transpose_is_added_block_by_block(monkeypatch):
    monkeypatch.setattr(space_time, 'ISDF_SQUARE_TILE_ROWS', 5)
    a = np.random.default_rng(5).standard_normal((12, 12))
    want = a + a.T
    assert np.array_equal(space_time.add_transpose(a), want)


@pytest.mark.parametrize('ordered', [False, True])
@pytest.mark.parametrize('block', BLOCKS)
def test_half_of_the_pairs_give_the_whole_sum(block, ordered):
    X, D, eps, mu = random_case()
    want = [full_proj(X, D, eps, mu, tau) for tau in TAU]
    # the same sum on absolute values, the energies' weights unchanged
    bound = [(M + 2 * NAUX + NMO + 8) * ULP
             * np.abs(full_proj(np.abs(X), np.abs(D), eps, mu, tau))
             for tau in TAU]

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        tiled = space_time.grid_factor_tiles(X, D, eps, NOCC, mu, c,
                                             block=block)
        return [rows.copy() for _, rows in space_time.polarizability_tile_rows(
            tiled, TAU, c, ordered=ordered)]

    one = None
    for size in SIZES:
        out = run_simulated(rank, size)
        blocks = [contiguous_block(NAUX, r, size) for r in range(size)]
        got = []
        for k in range(len(TAU)):
            assert [len(rows[k]) for rows in out] == [b - a for a, b in blocks]
            whole = np.concatenate([rows[k] for rows in out])
            assert (np.abs(whole - want[k]) <= bound[k]).all(), (size, k)
            # exact here, where every rank's own sum is symmetrized and the
            # simulated ranks are added in rank order; to rounding under MPI
            assert np.array_equal(whole, whole.T), (size, k)
            got.append(whole)
        one = got if one is None else one
        if ordered:
            assert all(np.array_equal(a, b) for a, b in zip(got, one)), size
