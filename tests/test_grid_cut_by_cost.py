"""The ranks of a distributed exchange-correlation quadrature integrate grid
points of nearly equal estimated cost, and their sum is the whole grid's.

After screening, a point deep in the molecule keeps many more functions than
one at its edge, so ranks with equally many points finish at different times.
`distributed_df._point_range` cuts the grid by the products the screening
keeps instead, where pyscf runs its screened kernels.

Gated:
  * `_equal_cost_edges`: contiguous runs that cover every block once, none
    above its share by more than one block, with more ranks than blocks and
    with totals near the int64 range;
  * `_screening_costs` against a plain loop over shell pairs with pyscf's
    rule for the screening indices (its mask of overlapping pairs is left out
    of the estimate), and equal positive costs where no function reaches;
  * `_point_range` on 2, 3 and 8 simulated ranks: every rank takes its range
    of one cut, also when a rank's own screening differs; the dearest rank
    is cheaper than with equally many points; dense products keep equal
    lengths;
  * `nr_rks` and `nr_rks_fxc` on 2 and 3 ranks, and on 3 ranks with a grid of
    two blocks, against pyscf on the whole grid.

pyscf takes its screened kernels above `numint.SWITCH_SIZE` functions; the
tests lower it, so a small molecule runs them.
"""
import copy
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import gen_grid, numint
from pyscf.dft.gen_grid import ALIGNMENT_UNIT, BLKSIZE, NBINS

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization.distributed_df import (
    DistributedNumInt, _equal_cost_edges, _point_range, _screening_costs)
from src.Base.numerics.constants import (XC_COST_AO_VALUES,
                                         XC_COST_KEPT_AO,
                                         XC_COST_ORBITAL_PRODUCT,
                                         XC_COST_PAIR_PRODUCTS,
                                         XC_PAIR_CUTOFF_FACTOR)
from src.Base.utils.parallel.mpi_grid import contiguous_block
from src.Base.utils.parallel.simulated_comm import run_simulated

#: Ethylene and a tail of helium atoms: many functions at one end of the grid
#: and few at the other.
LOPSIDED = ('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; '
            'H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321; '
            + '; '.join(f'He {x} 0 0' for x in range(5, 37, 4)))
XC = 'pbe'
#: Largest element-wise distance of the ranks' sum from the whole grid's, over
#: the largest element (at least one): the same products, added in another order.
ROUNDOFF = 1e-11


@pytest.fixture(scope='module')
def lopsided():
    """The molecule, its grid pruned by the density as an SCF leaves it, and
    the converged orbitals."""
    mol = gto.M(atom=LOPSIDED, basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc=XC).density_fit()
    mf.grids.level = 1
    mf.kernel()
    return mol, mf.grids, mf.mo_coeff, mf.mo_occ


@pytest.fixture
def screened(monkeypatch):
    """pyscf's screened kernels at any number of functions."""
    monkeypatch.setattr(numint, 'SWITCH_SIZE', 0)


def ranges_on(size, mol, grids, make_mask=gen_grid.make_mask):
    return run_simulated(lambda comm: _point_range(
        mol, grids.coords, grids.cutoff, comm, make_mask), size)


def assert_tiles(ranges, npoints):
    assert ranges[0][0] == 0 and ranges[-1][1] == npoints
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert all(start <= stop for start, stop in ranges)


@pytest.mark.parametrize('size', (1, 2, 3, 7, 64))
@pytest.mark.parametrize('nblocks', (1, 5, 400))
def test_runs_cover_the_blocks_at_equal_cost(size, nblocks):
    costs = np.random.default_rng(nblocks).integers(1, 10**6, nblocks)
    edges = _equal_cost_edges(costs, size)
    assert len(edges) == size + 1
    assert_tiles(list(zip(edges, edges[1:])), nblocks)
    share = costs.sum() / size + costs.max() + 1
    assert all(costs[a:b].sum() <= share for a, b in zip(edges, edges[1:]))


def test_equal_costs_give_equal_runs():
    assert _equal_cost_edges(np.full(12, 7), 4) == [0, 3, 6, 9, 12]


def test_no_blocks_leave_every_run_empty():
    assert _equal_cost_edges(np.zeros(0, dtype=np.int64), 3) == [0, 0, 0, 0]


def test_a_large_total_does_not_overflow():
    """The total times the rank count is far above 2^63."""
    costs = np.full(4096, 2**50, dtype=np.int64)
    assert _equal_cost_edges(costs, 1024) == list(range(0, 4097, 4))


@pytest.mark.parametrize('overlapping', (True, False))
def test_costs_count_the_products_the_screening_keeps(lopsided, monkeypatch,
                                                      overlapping):
    """With all shells overlapping the SCF's density comes from the occupied
    orbitals, charged the same at every point; with none it is a fourth
    screened product."""
    mol, grids, _, _ = lopsided
    monkeypatch.setattr(mol, 'get_overlap_cond', lambda: np.full(
        (mol.nbas, mol.nbas), 0.0 if overlapping else 1e3), raising=False)
    coords = grids.coords[:6 * BLKSIZE + ALIGNMENT_UNIT]
    costs, kept = _screening_costs(mol, coords, grids.cutoff,
                                   gen_grid.make_mask)
    screen = gen_grid.make_mask(mol, coords).astype(int)
    width = np.diff(mol.ao_loc_nr())
    nbins = NBINS * 2 - int(
        NBINS * np.log(grids.cutoff * XC_PAIR_CUTOFF_FACTOR)
        / np.log(grids.cutoff))
    nocc = mol.nelectron // 2
    products, flat = XC_COST_PAIR_PRODUCTS + 1, 2 * XC_COST_AO_VALUES * mol.nao
    if overlapping:
        products = XC_COST_PAIR_PRODUCTS
        flat += int(XC_COST_ORBITAL_PRODUCT * 4 * nocc * mol.nao)
    expected = []
    for b, row in enumerate(screen):
        live = [(int(s), int(w)) for s, w in zip(row, width) if s]
        pairs = sum(wi * wj for si, wi in live for sj, wj in live
                    if si + sj >= nbins)
        points = min(BLKSIZE, len(coords) - b * BLKSIZE)
        expected.append(points * (products * pairs + flat
                                  + XC_COST_KEPT_AO
                                  * sum(w for _, w in live)))
    assert costs.dtype == np.int64 and costs.tolist() == expected
    assert kept == np.count_nonzero(screen)


def test_points_no_function_reaches_are_divided(lopsided, screened):
    """Such a point is still charged its AO values and orbital density, so no
    rank takes them all."""
    mol, grids, _, _ = lopsided
    far = SimpleNamespace(coords=np.full((8 * BLKSIZE, 3), 1e4),
                          cutoff=grids.cutoff)
    costs, kept = _screening_costs(mol, far.coords, far.cutoff,
                                   gen_grid.make_mask)
    assert kept == 0 and costs[0] > 0 and np.all(costs == costs[0])
    assert ranges_on(2, mol, far) == [(0, 4 * BLKSIZE),
                                      (4 * BLKSIZE, 8 * BLKSIZE)]


@pytest.mark.parametrize('size', (2, 3, 8))
def test_the_ranks_take_one_cut_of_equal_cost(lopsided, screened, size):
    mol, grids, _, _ = lopsided
    npoints = len(grids.coords)
    costs, _ = _screening_costs(mol, grids.coords, grids.cutoff,
                                gen_grid.make_mask)
    edges = _equal_cost_edges(costs, size)
    ranges = ranges_on(size, mol, grids)
    assert ranges == [(min(a * BLKSIZE, npoints), min(b * BLKSIZE, npoints))
                      for a, b in zip(edges, edges[1:])]
    assert_tiles(ranges, npoints)
    assert all((b - a) % ALIGNMENT_UNIT == 0 for a, b in ranges)

    def dearest(cut):
        return max(costs[a:b].sum() for a, b in cut)

    even = [contiguous_block(len(costs), r, size) for r in range(size)]
    assert dearest(zip(edges, edges[1:])) < dearest(even)


def test_a_rank_that_screens_differently_takes_the_same_cut(lopsided,
                                                            screened):
    """Rank 1 keeps every shell of its share; the ranges still tile."""
    mol, grids, _, _ = lopsided

    def one_rank(comm):
        def make_mask(mol, coords):
            mask = gen_grid.make_mask(mol, coords)
            return np.full_like(mask, NBINS) if comm.Get_rank() == 1 else mask
        return _point_range(mol, grids.coords, grids.cutoff, comm, make_mask)

    ranges = run_simulated(one_rank, 3)
    assert_tiles(ranges, len(grids.coords))
    assert ranges != ranges_on(3, mol, grids)


def test_dense_products_keep_equal_lengths(lopsided):
    """Few functions, nearly all of them kept: pyscf multiplies whole
    matrices, so every point costs the same."""
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)
    rng = np.random.default_rng(1)
    near = SimpleNamespace(coords=rng.uniform(-1, 1, (25 * ALIGNMENT_UNIT, 3)),
                           cutoff=lopsided[1].cutoff)
    assert ranges_on(3, mol, near) == [
        tuple(ALIGNMENT_UNIT * x for x in contiguous_block(25, r, 3))
        for r in range(3)]


@pytest.mark.parametrize('size, nblocks', ((2, None), (3, None), (3, 2)))
def test_the_ranks_quadratures_add_to_the_whole_grids(lopsided, screened,
                                                      size, nblocks):
    """The electron count, the energy, V_xc and the f_xc response; with two
    blocks on three ranks one rank integrates no point."""
    mol, whole, mo_coeff, mo_occ = lopsided
    grids = copy.copy(whole)
    if nblocks is not None:
        nearest = np.argsort(np.linalg.norm(whole.coords, axis=1))
        nearest = nearest[:nblocks * BLKSIZE]
        grids.coords = whole.coords[nearest]
        grids.weights = whole.weights[nearest]
    grids.non0tab = grids.screen_index = gen_grid.make_mask(mol, grids.coords)
    dm = (mo_coeff * mo_occ) @ mo_coeff.T
    dm1 = np.random.default_rng(3).standard_normal(dm.shape)
    dm1 = dm1 + dm1.T

    def quadratures(ni):
        nelec, exc, vxc = ni.nr_rks(mol, grids, XC, dm.copy())
        kernel = ni.cache_xc_kernel(mol, grids, XC, mo_coeff.copy(),
                                    mo_occ.copy(), 0)
        response = ni.nr_rks_fxc(mol, grids, XC, None, dm1.copy(), 0, 1,
                                 *kernel)
        return nelec, exc, vxc, response

    def one_rank(comm):
        ni = DistributedNumInt(dft.RKS(mol)._numint, mol, comm)
        return quadratures(ni), ni.point_slice

    ref = quadratures(numint.NumInt())
    out = run_simulated(one_rank, size)
    ranges = [points for _, points in out]
    assert_tiles(ranges, grids.weights.size)
    assert any(a == b for a, b in ranges) == (nblocks is not None)
    for got, _ in out:
        for mine, first, serial in zip(got, out[0][0], ref):
            assert np.array_equal(mine, first)
            scale = max(1.0, np.abs(serial).max())
            assert np.abs(np.asarray(mine) - serial).max() < ROUNDOFF * scale


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
