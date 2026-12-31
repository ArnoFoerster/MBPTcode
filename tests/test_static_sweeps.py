"""The static polarizability chi0(0), summed over the time points on the grid
and projected on the auxiliary basis once, and its reverse sweep.

WHAT BREAKS IF THIS FAILS. chi0(0) = -2 D^T (sum_k c_k G^o_k * G^v_k) D is
the screening of the BSE kernel and of the reaction field. The sweep forms
half of the tile pairs, deals runs of grid rows over the ranks and adds them
in one order; a run left out, a weight applied twice or an order that
follows the ranks moves every excitation energy or its bits.

Random factors, no molecule, weights of both signs, 1, 2, 3 and 9 simulated
ranks (more than the tiles):
  * chi0(0) against the explicit sum over all pairs of points, to the rounding
    of the two sums, and the one-rank bits at every rank count, also with a
    budget that holds one item a rank and with items shorter than a tile;
  * the reverse sweep on whole and on sliced factors against the general
    sweep that projects at every time point, to the rounding of the two, and
    against directional derivatives of chi0(0) (the dot-product test);
  * three Coulomb factors of two widths in one sweep, forward and reverse,
    against one sweep each, and the sweeps one at a time that a budget too
    small for the shared tiles falls back to; the forward over several tiles
    and items with the one-rank bits at every rank count;
  * the arrays of a pass within the budget, and the fewest windows of items
    that allows.
"""
import types

import numpy as np
import pytest

from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.LinearResponse import space_time
from src.Base.factorization.sliced_factors import SlicedFactors, tile_ledger
from src.gradients.rpa import space_time_adjoint

#: 9 ranks leave some without a tile or an item.
SIZES = (1, 2, 3, 9)
ULP = np.finfo(float).eps
#: 150 points: 5 tiles of 32 and 4 of 40, the last one short in both
M, NMO, NOCC, NAUX, NTAU, BLOCKS = 150, 12, 4, 18, 4, (32, 40)


def random_case(seed=11):
    """(X, D, eps, mu, one-frequency grid)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((M, NMO)) * 0.3
    D = rng.standard_normal((M, NAUX)) * 0.3
    eps = np.sort(rng.uniform(-1.0, 1.0, NMO))
    eps[:NOCC] -= 1.0
    grid = types.SimpleNamespace(
        tau_points=np.linspace(0.1, 2.0, NTAU), ntau=NTAU, nfreq=1,
        cosft_wt=np.array([[0.7, -0.3, 1.1, 0.4]]))
    return X, D, eps, 0.5 * (eps[NOCC - 1] + eps[NOCC]), grid


def dense_chi0(X, D, eps, mu, tau_points, weights):
    """-2 D^T (sum_k c_k G^o_k * G^v_k) D over every pair of points."""
    out = np.zeros((D.shape[1],) * 2)
    for c, tau in zip(weights, tau_points):
        w = np.exp((eps[:NOCC] - mu) * tau)
        u = np.exp(-(eps[NOCC:] - mu) * tau)
        Pi = (((X[:, :NOCC] * w) @ X[:, :NOCC].T)
              * ((X[:, NOCC:] * u) @ X[:, NOCC:].T))
        out += -2.0 * c * (D.T @ Pi @ D)
    return out


@pytest.mark.parametrize('pass_gb', [4.0, 0.0])
@pytest.mark.parametrize('rows', [256, 13])
@pytest.mark.parametrize('block', BLOCKS)
def test_static_chi0_is_the_whole_sum(block, rows, pass_gb, monkeypatch):
    monkeypatch.setattr(space_time, 'STATIC_CHI0_ROWS', rows)
    X, D, eps, mu, grid = random_case()
    want = dense_chi0(X, D, eps, mu, grid.tau_points, grid.cosft_wt[0])
    # the same sum on absolute values, the energies' weights unchanged
    bound = (M + 2 * NAUX + NMO + NTAU + 8) * ULP * np.abs(dense_chi0(
        np.abs(X), np.abs(D), eps, mu, grid.tau_points,
        np.abs(grid.cosft_wt[0])))

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        tiled = space_time.grid_factor_tiles(X, D, eps, NOCC, mu, c,
                                             block=block)
        tiled.tiles.pass_gb = pass_gb
        return space_time.static_chi0(tiled, grid, c)[0]

    one = run_simulated(rank, 1)[0]
    assert (np.abs(one - want) <= bound).all()
    assert np.array_equal(one, one.T)
    for size in SIZES[1:]:
        for got in run_simulated(rank, size):
            assert np.array_equal(got, one), size


def test_the_windows_are_the_longest_that_fit():
    """Seven items on tiles of three, three and one, two ranks, a tile of 10
    bytes and an item of 1: a rank's share of n items on t tiles takes
    10 (1 + t) + n."""
    runs = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0)]

    def windows(budget):
        return space_time.item_windows(runs, 2, 10, 1, budget)

    # shares (0-3), (4-6): two tiles each, four items at most
    assert windows(34) == [(0, 7)]
    # three items a rank, a whole tile each; then the last item
    assert windows(33) == windows(23) == [(0, 6), (6, 7)]
    # two items on one tile are 22 bytes, but the second rank's are on two
    assert windows(22) == [(0, 2), (2, 4), (4, 6), (6, 7)]
    assert windows(0) == [(0, 2), (2, 4), (4, 6), (6, 7)]


def test_a_pass_keeps_to_the_budget(monkeypatch):
    """What a rank holds in a pass, read off the arrays (`tile_ledger`): the
    streamed tile, the tiles of its items and the items' own arrays, with room
    left for the arrays of the block in work."""
    monkeypatch.setattr(space_time, 'STATIC_CHI0_ROWS', 13)
    X, D, eps, mu, grid = random_case()
    # room for the streamed tile, two tiles of items and three items
    in_work = 8 * 13 * (3 * BLOCKS[0] + NAUX)
    budget = 8 * (3 * BLOCKS[0] * (NMO + NAUX)
                  + 3 * 13 * (NMO + 2 * NAUX)) + in_work

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        tiled = space_time.grid_factor_tiles(X, D, eps, NOCC, mu, c,
                                             block=BLOCKS[0])
        tiled.tiles.pass_gb = budget / 1e9
        with tile_ledger() as led:
            space_time.static_chi0(tiled, grid, c)
        return led['pass']

    for size in SIZES[:3]:
        for held in run_simulated(rank, size):
            assert 0 < held <= budget - in_work, size


def cut(X, D, comm):
    """The factors as this rank's rows, the factors themselves on one rank."""
    if comm.Get_size() == 1:
        return X, D
    f = SlicedFactors.from_whole((X, D, X, np.zeros((M, 3))), comm)
    return f, f


def general_sweep(chi0_bar, X, D, eps, mu, grid, block):
    """(eps_bar, X_bar, D_bar) of the sweep of several frequencies, handed
    the one frequency's slices c_k chi0_bar."""
    e, x, d = space_time_adjoint._sweep_backward_rows(
        ((k, grid.cosft_wt[0, k] * chi0_bar) for k in range(NTAU)),
        X, D, eps, NOCC, grid, mu, block, None)
    return e, x.gather(), d.gather()


@pytest.mark.parametrize('sliced', [False, True], ids=['whole', 'sliced'])
@pytest.mark.parametrize('block', BLOCKS)
def test_static_reverse_is_the_general_sweep(block, sliced):
    X, D, eps, mu, grid = random_case()
    chi0_bar = np.random.default_rng(3).standard_normal((NAUX, NAUX))
    want = general_sweep(chi0_bar, X, D, eps, mu, grid, block)
    flat = types.SimpleNamespace(**{**vars(grid),
                                    'cosft_wt': np.abs(grid.cosft_wt)})
    bound = [(M + 2 * NAUX + NMO + NTAU + 8) * ULP * np.abs(a)
             for a in general_sweep(np.abs(chi0_bar), np.abs(X), np.abs(D),
                                    eps, mu, flat, block)]
    # eps_bar's two signs do not cancel within an orbital: |.| bounds it

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        Xs, Ds = cut(X, D, comm) if sliced else (X, D)
        e, x, d = space_time_adjoint.chi0_backward_rows(
            chi0_bar[None], Xs, Ds, eps, NOCC, grid, mu=mu, block=block, comm=c)
        return e, x.gather(), d.gather()

    for size in SIZES:
        for got in run_simulated(rank, size):
            for name, g, a, b in zip(('eps', 'X', 'D'), got, want, bound):
                assert (np.abs(g - a) <= b).all(), (name, size)


def test_static_reverse_is_the_transpose_of_the_forward():
    """<chi0_bar, d chi0> = <eps_bar, d eps> + <X_bar, dX> + <D_bar, dD>, d chi0
    the forward's own directional derivative. chi0 is a polynomial in X and
    D, of degree 4 and 2: along either it is differentiated exactly by a
    five-point difference; along eps the step's error is of fourth order."""
    X, D, eps, mu, grid = random_case()
    rng = np.random.default_rng(8)
    chi0_bar = rng.standard_normal((NAUX, NAUX))
    moves = {'eps': rng.standard_normal(NMO), 'X': rng.standard_normal((M, NMO)),
             'D': rng.standard_normal((M, NAUX))}
    e, x, d = space_time_adjoint.chi0_backward_rows(
        chi0_bar[None], X, D, eps, NOCC, grid, mu=mu, block=BLOCKS[0])
    bars = {'eps': e, 'X': x.gather(), 'D': d.gather()}

    def value(name, h):
        now = {'eps': eps, 'X': X, 'D': D}
        now[name] = now[name] + h * moves[name]
        tiled = space_time.grid_factor_tiles(now['X'], now['D'], now['eps'],
                                             NOCC, mu, None, block=BLOCKS[0])
        return np.sum(chi0_bar * space_time.static_chi0(tiled, grid)[0])

    for name, step in (('eps', 1e-3), ('X', 1e-2), ('D', 1e-2)):
        got = (8 * (value(name, step) - value(name, -step))
               - value(name, 2 * step) + value(name, -2 * step)) / (12 * step)
        want = np.sum(bars[name] * moves[name])
        scale = np.sum(np.abs(bars[name] * moves[name]))
        assert abs(got - want) <= 1e-9 * scale, (name, got, want)


def three_factors():
    """The case's X with three Coulomb factors, one narrower, and a seed for
    each."""
    X, D, eps, mu, grid = random_case()
    rng = np.random.default_rng(21)
    Ds = [D, D @ (np.eye(NAUX) + 0.1 * rng.standard_normal((NAUX, NAUX))),
          0.3 * rng.standard_normal((M, NAUX - 5))]
    seeds = [rng.standard_normal((d.shape[1],) * 2) for d in Ds]
    return X, Ds, eps, mu, grid, seeds


def cut_each(X, Ds, comm):
    """Every factor as this rank's rows, beside the first one's X."""
    cuts = [SlicedFactors.from_whole((X, D, X, np.zeros((M, 3))), comm)
            for D in Ds]
    return cuts[0], cuts


def test_the_budget_decides_whether_factors_share_a_sweep():
    X, Ds = np.empty((M, NMO)), [np.empty((M, 18)), np.empty((M, 13))]
    extra = M * 13 * 8 / 1e9
    budget = space_time.layout_numerics
    assert space_time.factors_share_a_sweep(X, Ds, None, budget(1.01 * extra))
    assert not space_time.factors_share_a_sweep(X, Ds, None,
                                                budget(0.99 * extra))
    # one factor adds nothing to its own sweep
    assert space_time.factors_share_a_sweep(X, Ds[:1], None, budget(1e-9))


@pytest.mark.parametrize('block', BLOCKS)
def test_several_factors_over_tiles_and_items(block, monkeypatch):
    """Three factors in one forward sweep over tile pairs and items shorter
    than a tile: each one's chi0(0) is its own sum over all pairs of points,
    and the one-rank bits at every rank count."""
    monkeypatch.setattr(space_time, 'STATIC_CHI0_ROWS', 13)
    X, Ds, eps, mu, grid, _ = three_factors()
    want = [dense_chi0(X, D, eps, mu, grid.tau_points, grid.cosft_wt[0])
            for D in Ds]
    bound = [(M + 2 * NAUX + NMO + NTAU + 8) * ULP * np.abs(dense_chi0(
        np.abs(X), np.abs(D), eps, mu, grid.tau_points,
        np.abs(grid.cosft_wt[0]))) for D in Ds]

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        return space_time.static_chi0(space_time.grid_factor_tiles(
            X, Ds, eps, NOCC, mu, c, block=block), grid, c)

    one = run_simulated(rank, 1)[0]
    for g, a, b in zip(one, want, bound):
        assert g.shape == a.shape and (np.abs(g - a) <= b).all()
    for size in SIZES[1:]:
        for got in run_simulated(rank, size):
            assert all(np.array_equal(g, a) for g, a in zip(got, one)), size


@pytest.mark.parametrize('sliced', [False, True], ids=['whole', 'sliced'])
@pytest.mark.parametrize('share', [True, False])
def test_several_factors_screen_as_one_at_a_time(share, sliced, monkeypatch):
    X, Ds, eps, mu, grid, _ = three_factors()
    # positive weights: 1 - chi0 >= 1, so its inverse is well conditioned
    grid.cosft_wt = np.abs(grid.cosft_wt)
    want = [np.linalg.inv(np.eye(D.shape[1]) - dense_chi0(
        X, D, eps, mu, grid.tau_points, grid.cosft_wt[0])) for D in Ds]
    built, real = [], space_time.grid_factor_tiles

    def count(X, D, *args, **kwargs):
        built.append(len(D) if isinstance(D, list) else 1)
        return real(X, D, *args, **kwargs)

    monkeypatch.setattr(space_time, 'grid_factor_tiles', count)
    if not share:
        monkeypatch.setattr(space_time, 'factors_share_a_sweep',
                            lambda *args: False)

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        Xs, each = cut_each(X, Ds, c) if sliced and c is not None else (X, Ds)
        return space_time.static_screening_matrices(Xs, each, eps, NOCC, grid,
                                                    mu, c)

    for size in SIZES:
        built.clear()
        for got in run_simulated(rank, size):
            assert len(got) == len(want)
            for g, a in zip(got, want):
                assert g.shape == a.shape
                assert np.abs(g - a).max() <= 1e-10 * np.abs(a).max(), size
        assert built == ([3] if share else [1] * 3) * size


@pytest.mark.parametrize('sliced', [False, True], ids=['whole', 'sliced'])
@pytest.mark.parametrize('share', [True, False])
def test_several_factors_reverse_as_one_at_a_time(share, sliced, monkeypatch):
    X, Ds, eps, mu, grid, seeds = three_factors()
    block = BLOCKS[0]
    flat = types.SimpleNamespace(**{**vars(grid),
                                    'cosft_wt': np.abs(grid.cosft_wt)})

    def added(X, Ds, seeds, grid):
        each = [general_sweep(b, X, D, eps, mu, grid, block)
                for b, D in zip(seeds, Ds)]
        return (sum(e for e, _, _ in each), sum(x for _, x, _ in each),
                *[d for _, _, d in each])

    want = added(X, Ds, seeds, grid)
    bound = [(M + 2 * NAUX + NMO + NTAU + 8) * ULP * np.abs(a) for a in added(
        np.abs(X), [np.abs(D) for D in Ds], [np.abs(b) for b in seeds], flat)]
    if not share:
        monkeypatch.setattr(space_time_adjoint, 'factors_share_a_sweep',
                            lambda *args: False)

    def rank(comm):
        c = comm if comm.Get_size() > 1 else None
        Xs, each = cut_each(X, Ds, c) if sliced and c is not None else (X, Ds)
        e, x, ds = space_time_adjoint.static_chi0_backward(
            seeds, Xs, each, eps, NOCC, grid, mu=mu, block=block, comm=c)
        return (e, x.gather(), *[d.gather() for d in ds])

    for size in SIZES:
        for got in run_simulated(rank, size):
            for i, (g, a, b) in enumerate(zip(got, want, bound)):
                assert (np.abs(g - a) <= b).all(), (i, size)
    e, x, ds = space_time_adjoint.static_chi0_backward(
        seeds, X, Ds, eps, NOCC, grid, mu=mu)
    for i, (g, a, b) in enumerate(zip((e, x, *ds), want, bound)):
        assert (np.abs(g - a) <= b).all(), (i, 'whole arrays')
