"""The quasiparticle set's solve on sliced factors reads them by grid rows.

On `SlicedFactors` no pass of `qp_set_gradient` gathers X_mo or D whole:
proj(tau) is the fixed grid tiles' sweep, the slices B_p and the explicit
residues' C_ov read the grid one tile of rows at a time from the rows'
owners, and the reverse pass (slice and residue adjoints, the M^2 sweep)
reads the adjoint's own tiles, streaming the others.

Gated:
  * `SlicedFactors.rows_of` hands every rank the whole array's rows
    verbatim, ranges across owners and ranks with no rows included;
  * the slices and C_ov (all pairs, and a rank's pair columns) are the
    whole factors' bit for bit at 2, 3 and 5 ranks, D another gauge on the
    same rows included;
  * the slice adjoint on tiles is the gathered route's bit for bit; the
    explicit residue adjoint on tiles and the tile-streamed M^2 reverse
    sweep lie within a few ulp of the whole-factor kernels;
  * the chain gate (water, 2 ranks): a forward and reverse solve on the
    sliced factors gathers no factor (it gathered X_mo and D before), and
    agrees with the solve on the gathered factors to the re-association of
    proj(tau).

Run: pytest tests/test_qp_set_by_rows.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization.sliced_factors import GridTileRows, SlicedFactors  # noqa: E402
from src.Base.utils.parallel.mpi_grid import contiguous_block  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.LinearResponse.space_time import (  # noqa: E402
    ProjRows, layout_numerics, three_index_ov, three_index_slice,
    three_index_slices)
from src.gradients.rpa.space_time_adjoint import (  # noqa: E402
    factor_tiles, polarizability_backward_rows, three_index_ov_backward,
    three_index_ov_backward_tiles, three_index_slice_backward_rows)
from src.gradients.gwbse.qp_space_time import qp_set_gradient  # noqa: E402
from tests.test_adjoint_grid_tiles import (BLOCK, M, NAUX, NOCC,  # noqa: E402
                                           close, ladder_chain, random_case,
                                           same, water)

SIZES = (2, 3, 5)
#: Small tiles so the slices and C_ov take several tiles across owners.
TILE_GB = 2e-5
#: The solve on sliced factors against the gathered factors, relative to each
#: array's largest entry: three times the largest change measured against the
#: whole-factor sweep (1.8e-11 on X_bar; sliced water cc-pVDZ HF, row fit in
#: tiles of 64, SOP; 2, 3 and 4 ranks alike), which is proj(tau)'s tile sums
#: re-associated.
QP_BY_ROWS_BAR = 5e-11


def sliced(comm, X, D, D2=None):
    """(X, D) as sliced factors on comm: D's own, or D2 as another gauge on
    the same rows."""
    f = SlicedFactors.from_whole((X, D, X, np.zeros((M, 3))), comm)
    if D2 is None:
        return f, f
    r0, r1 = f.rows
    return f, SlicedFactors(f.X_mo, D2[r0:r1].copy(), f.X_ao, f.coords, comm)


@pytest.mark.parametrize('size', SIZES)
def test_rows_of_moves_the_whole_arrays_rows(size):
    X, D, *_ = random_case()
    spans = ((0, M), (5, 6), (37, 211), (M - 3, M))

    def rank(comm):
        f, _ = sliced(comm, X, D)
        return [f.rows_of(name, r0, r1) for name in ('X_mo', 'D')
                for r0, r1 in spans]

    want = [a[r0:r1] for a in (X, D) for r0, r1 in spans]
    for got in run_simulated(rank, size):
        assert same(got, want)


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('gauge', [False, True], ids=['own', 'gauge'])
def test_slices_and_c_ov_are_the_whole_factors_bits(size, gauge):
    X, D, eps, *_ = random_case()
    D2 = (0.7 * np.random.default_rng(4).standard_normal(D.shape)
          if gauge else None)
    Dw = D if D2 is None else D2
    n_ov = NOCC * (X.shape[1] - NOCC)
    states = [0, 3, NOCC, X.shape[1] - 1]

    def rank(comm):
        Xs, Ds = sliced(comm, X, D, D2)
        cols = contiguous_block(n_ov, comm.Get_rank(), comm.Get_size())
        return (three_index_slices(Xs, Ds, states, layout_numerics(TILE_GB)),
                [three_index_ov(Xs, Ds, eps, NOCC, tile_gb=TILE_GB),
                 three_index_ov(Xs, Ds, eps, NOCC, tile_gb=TILE_GB,
                                columns=cols)], cols)

    slices = [three_index_slice(X, Dw, p, tile_gb=TILE_GB) for p in states]
    c_ov = three_index_ov(X, Dw, eps, NOCC, tile_gb=TILE_GB)
    for got_slices, (got_c, got_cols), cols in run_simulated(rank, size):
        assert same(got_slices, slices)
        assert same([got_c], [c_ov])
        assert same([got_cols],
                    [three_index_ov(X, Dw, eps, NOCC, tile_gb=TILE_GB,
                                    columns=cols)])


@pytest.mark.parametrize('size', SIZES)
def test_the_reverse_pass_on_tiles_is_the_gathered_routes(size):
    X, D, eps, grid, _, proj_bar = random_case()
    rng = np.random.default_rng(5)
    Bp_bar = rng.standard_normal((NAUX, X.shape[1]))
    n_ov = NOCC * (X.shape[1] - NOCC)
    Cov_bar = rng.standard_normal((NAUX, n_ov))
    p = 2

    def proj_rows(comm):
        r0, r1 = contiguous_block(NAUX, comm.Get_rank(), comm.Get_size())
        return ProjRows(np.ascontiguousarray(proj_bar[:, r0:r1]), NAUX, comm)

    def rank(comm):
        Xs, Ds = sliced(comm, X, D)
        tiles = factor_tiles(Xs, Ds, eps, NOCC, BLOCK, comm)

        def zeros():
            return (GridTileRows.zeros(M, X.shape[1], BLOCK, comm),
                    GridTileRows.zeros(M, NAUX, BLOCK, comm))
        gathered = three_index_slice_backward_rows(Xs, Ds, p, Bp_bar, zeros())
        on_tiles = three_index_slice_backward_rows(Xs, Ds, p, Bp_bar, zeros(),
                                                   tiles=tiles)
        cols = contiguous_block(n_ov, comm.Get_rank(), comm.Get_size())
        res = three_index_ov_backward_tiles(
            tiles, eps, NOCC,
            np.ascontiguousarray(Cov_bar[:, cols[0]:cols[1]]), zeros(),
            layout_numerics(TILE_GB), columns=cols, comm=comm)
        e, xb, db = polarizability_backward_rows(proj_rows(comm), Xs, Ds, eps,
                                                 NOCC, grid, block=BLOCK,
                                                 comm=comm)
        return ([a.gather() for a in gathered + on_tiles + res],
                [e, xb.gather(), db.gather()], dict(Xs.gathers))

    def whole_sweep(comm):
        # the M^2 sweep on whole factors, its tiles gathered on the ranks
        e, xb, db = polarizability_backward_rows(proj_rows(comm), X, D, eps,
                                                 NOCC, grid, block=BLOCK,
                                                 comm=comm)
        return [e, xb.gather(), db.gather()]
    whole = run_simulated(whole_sweep, size)
    ref_ov = three_index_ov_backward(X, D, eps, NOCC, Cov_bar,
                                     tile_gb=TILE_GB)
    for r, (adj, sweep, gathers) in enumerate(run_simulated(rank, size)):
        assert same(adj[2:4], adj[0:2]), f'slice adjoint, rank {r}'
        assert close(adj[4:6], ref_ov), f'residue adjoint, rank {r}'
        assert close(sweep, whole[r]), f'sweep, rank {r}'
        # only the slice adjoint's gathered route gathers; the tiles and the
        # sweep add none
        assert gathers == {'X_mo': 1, 'D': 1}, gathers


def test_the_solve_on_sliced_factors_gathers_no_factor():
    """Water, 2 ranks: a forward and reverse solve of the set on the sliced
    factors gathers nothing, and matches the solve on the gathered factors
    to the re-association of proj(tau)."""

    def rank(comm):
        mol = water()
        chain = ladder_chain(mol)
        mf = chain.mf0
        sh = chain.follower.forward(mol, mf)[0]
        x_mo, d, eps, mu = sh.x_mo, sh.d, sh.eps, sh.mu
        states = chain.resolved.qp_set
        xc = chain.xc_correction(mf, states, None)
        weights = np.linspace(0.3, 1.0, len(states))
        kw = chain.quasiparticles.qp_kw()
        conv = chain.conventions
        block = chain.reverse.adjoint_rows(x_mo)
        before = dict(x_mo.gathers)
        got = qp_set_gradient(x_mo, d, eps, chain.nocc, conv.gw_grid,
                              conv.nu, conv.wt, states, weights, mu=mu,
                              xc_correction=xc, rows_block=block, **kw)
        after = dict(x_mo.gathers)
        whole = (x_mo.gather('X_mo'), d.gather('D'))
        ref = qp_set_gradient(*whole, eps, chain.nocc, conv.gw_grid, conv.nu,
                              conv.wt, states, weights, mu=mu,
                              xc_correction=xc, rows_block=block, **kw)

        def arrays(out):
            return [np.array(out[0]), np.array(out[1]),
                    out[2].gather(), out[3].gather()]
        return before, after, arrays(got), arrays(ref)

    for before, after, got, ref in run_simulated(rank, 2):
        assert before == after, (before, after)
        for g, r in zip(got, ref):
            scale = max(float(np.abs(r).max()), 1e-300)
            assert float(np.abs(g - r).max()) <= QP_BY_ROWS_BAR * scale
