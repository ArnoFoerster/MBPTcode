"""The AO-product fit and its adjoint multiply a tile of points with the pairs
of functions that are live there alone (`ao_product_fit.live_functions`).

WHAT BREAKS IF THIS FAILS. Either a pair that counts is left out, and the fit
or its force is wrong on every molecule larger than its functions' reach, or
the ranks disagree about which pairs a tile takes.

On three C1 waters in a row, cc-pVDZ, 150 points each, tiles of 40 points
(most lie on one molecule, two on two), against the same passes over every
pair. At 40 bohr a tile sees its own molecules alone; at 20 bohr the diffuse
shells of a neighbour are live beside its dead ones, and what is left out is
not all zero:
  * the live functions are whole shells, a point on a nucleus keeps every shell
    of that atom, and a function left out has a gradient below 1e-15 of the
    row norm on its tile; one water alone has every function live;
  * E^T of the fit (`projection_rows`) agrees to 1e-13 of its scale from fewer
    pair products, less than a quarter of them at 40 bohr;
  * E^T and the collocation adjoints of `projection_with_collocation` agree to
    1e-13, the adjoint zero where a function is not live;
  * the integrals' branch of the force agrees to 1e-12 with one window of
    tiles and with several;
  * each of the three gives the one-rank bits on several simulated ranks, on
    one node and on two, for runs of one shell and runs across two molecules;
  * the whole row fit and its adjoint agree to the rounding of the balanced
    Gram matrix's solve;
  * the threaded gather and scatter are numpy's at every thread count.

Run: python -m pytest tests/test_ao_product_fit_live.py
"""
import os
import sys

import numpy as np
import pytest
from pyscf import df as pyscf_df
from pyscf import gto

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization import ao_product_fit as apf
from src.Base.factorization.separable_ri import tile_collocation
from src.Base.numerics.constants import (AO_LIVE_FLOOR,
                                         AO_PRODUCT_BLOCK_SHARE, BYTES_PER_GB)
from src.Base.numerics.numerics import Numerics
from src.Base.utils import threaded_copies
from src.Base.utils.parallel.simulated_comm import (run_simulated,
                                                    simulated_world)
from src.gradients import ao_product_fit_adjoint as adjoint
from src.gradients.isdf_fit_adjoint import AdjointSeeds
from tests.test_ao_product_fit_rows import (ADJOINT_ROUNDING, TILE,  # noqa: F401
                                            fit_rounding, mine, tiles_of,
                                            water)

#: Runs of one shell, and runs wide enough to hold shells of two molecules.
NARROW, WIDE = (Numerics().derive('shell runs', layout={'fit_gb': gb})
                for gb in (2e-4, 2e-2))
BOTH = pytest.mark.parametrize('numerics', [NARROW, WIDE],
                               ids=['one shell', 'two molecules'])


@pytest.fixture(scope='module', params=[40.0, 20.0],
                ids=['40 bohr', '20 bohr'])
def waters(request, water):  # noqa: F811
    """(mol, auxmol, coords, tiles, X by tile, live by tile)."""
    one, _, points, _ = water
    shifts = [np.array([0.0, 0.0, request.param * k]) for k in range(3)]
    mol = gto.M(atom=[(one.atom_symbol(ia), one.atom_coord(ia) + s)
                      for s in shifts for ia in range(one.natm)],
                unit='Bohr', basis='cc-pvdz', verbose=0)
    auxmol = pyscf_df.addons.make_auxmol(mol, auxbasis='cc-pvdz-ri')
    coords = np.vstack([points + s for s in shifts])
    tiles = tiles_of(len(coords))
    X = {t: tile_collocation(mol, coords[slice(*span)])
         for t, span in enumerate(tiles)}
    live = [apf.live_functions(mol, coords[slice(*span)], X[t])
            for t, span in enumerate(tiles)]
    return mol, auxmol, coords, tiles, X, live


def separate(mol):
    """Whether the waters are too far apart to be live on each other's
    points."""
    return mol.atom_coord(3)[2] - mol.atom_coord(0)[2] > 30.0


def close(got, want, bar):
    assert np.abs(got - want).max() < bar * np.abs(want).max()


def same(parts, serial):
    """The ranks' {tile: arrays} together are the one-rank ones, bit for bit."""
    held = {}
    for part in parts:
        assert not set(part) & set(held)
        held.update(part)
    assert sorted(held) == sorted(serial)
    for t, arrays in serial.items():
        assert all(np.array_equal(a, b) for a, b in zip(held[t], arrays)), t


def two_nodes(fn):
    """`fn(comm, node)` on two nodes of two simulated ranks."""
    nodes = [simulated_world(2), simulated_world(2)]
    return run_simulated(lambda comm: fn(comm, nodes[comm.Get_rank() // 2]
                                         [comm.Get_rank() % 2]), 4)


def test_the_live_functions(waters, water):  # noqa: F811
    mol, _, coords, tiles, X, live = waters
    nao, loc = mol.nao_nr(), mol.ao_loc_nr()
    if separate(mol):
        assert {len(part) for part in live} == {nao // 3, 2 * nao // 3}
    else:
        assert nao // 3 < max(len(part) for part in live) < nao
    for t, span in enumerate(tiles):
        kept = np.zeros(nao, dtype=bool)
        kept[live[t]] = True
        assert all(len(set(kept[p0:p1])) == 1 for p0, p1 in zip(loc, loc[1:]))
        norm = np.linalg.norm(X[t], axis=1)
        slope = np.abs(mol.eval_gto('GTOval_ip_sph', coords[slice(*span)]))
        assert (np.abs(X[t]) / norm[:, None])[:, ~kept].max() <= AO_LIVE_FLOOR
        assert (slope / norm[:, None])[:, :, ~kept].max() < 1e-15
    # p and d shells vanish at their own nucleus, and count there
    nucleus = mol.atom_coords()[:1]
    at_nucleus = apf.live_functions(mol, nucleus,
                                    tile_collocation(mol, nucleus))
    _, _, p0, p1 = mol.aoslice_by_atom()[0]
    assert set(range(p0, p1)) <= set(at_nucleus)
    one, _, points, _ = water
    for span in tiles_of(len(points)):
        part = points[slice(*span)]
        assert len(apf.live_functions(one, part, tile_collocation(one, part))
                   ) == one.nao_nr()


@BOTH
def test_the_projection_over_live_pairs(waters, monkeypatch, numerics):
    mol, auxmol, _, tiles, X, live = waters
    made = []
    products = apf.pair_products

    def counted(*args, **kwargs):
        K = products(*args, **kwargs)
        made.append(K.size)
        return K
    monkeypatch.setattr(apf, 'pair_products', counted)

    def projection(comm=None, node=None, live=live):
        _, own = mine(comm, len(tiles))
        Et = apf.projection_rows(mol, auxmol, {t: X[t] for t in own}, numerics,
                                 comm, node=node, live=live)
        return {t: [Et[t]] for t in own}
    every = projection(live=None)
    whole = sum(made)
    made.clear()
    got = projection()
    assert sum(made) < (0.25 if separate(mol) else 1.0) * whole
    close(np.vstack([got[t][0] for t in sorted(got)]),
          np.vstack([every[t][0] for t in sorted(every)]), 1e-13)
    for size in (3, 5):
        same(run_simulated(projection, size), got)
    same(two_nodes(projection), got)


@BOTH
def test_the_collocation_adjoint_over_live_pairs(waters, numerics):
    mol, auxmol, _, tiles, X, live = waters
    bars = [{t: np.random.default_rng([k, t]).standard_normal(
        (t1 - t0, auxmol.nao_nr())) for t, (t0, t1) in enumerate(tiles)}
        for k in range(2)]

    def one_pass(comm=None, node=None, live=live):
        _, own = mine(comm, len(tiles))
        Et, x_bars = adjoint.projection_with_collocation(
            mol, auxmol, {t: X[t] for t in own},
            [{t: b[t] for t in own} for b in bars], numerics, comm, node=node,
            live=live)
        return {t: [Et[t]] + [b[t] for b in x_bars] for t in own}
    every, got = one_pass(live=None), one_pass()
    for k in range(3):
        want = {t: every[t][k].copy() for t in every}
        if k:
            for t, part in enumerate(live):
                dead = np.setdiff1d(np.arange(mol.nao_nr()), part)
                assert len(dead) and not got[t][k][:, dead].any()
                want[t][:, dead] = 0.0
        close(np.vstack([got[t][k] for t in sorted(got)]),
              np.vstack([want[t] for t in sorted(want)]), 1e-13)
    for size in (3, 5):
        same(run_simulated(one_pass, size), got)
    same(two_nodes(one_pass), got)


@pytest.mark.parametrize('held, windows', [(12, 1), (3, 4)])
@BOTH
def test_the_integrals_force_over_live_pairs(waters, numerics, held, windows):
    mol, auxmol, coords, tiles, X, live = waters
    naux = auxmol.nao_nr()
    tile_bytes = TILE * naux * 8 * 2
    budget = (held + 0.5) * tile_bytes / AO_PRODUCT_BLOCK_SHARE
    assert len(tiles) == 12
    assert len(adjoint.tile_windows(len(tiles), tile_bytes, budget
                                    * AO_PRODUCT_BLOCK_SHARE / BYTES_PER_GB)
               ) == windows
    rng = np.random.default_rng(5)
    bars = [rng.standard_normal((len(coords), naux)) for _ in range(2)]

    def force(comm=None, live=live):
        rank, own = mine(comm, len(tiles))
        size = 1 if comm is None else comm.Get_size()
        return adjoint._projection_rows_adjoint(
            mol, auxmol, coords,
            [{t: b[slice(*tiles[t])].copy() for t in own} for b in bars],
            {t: X[t] for t in own}, tiles,
            [list(range(r, len(tiles), size)) for r in range(size)], rank,
            comm, numerics, budget, lambda *_: None, live)
    every, got = force(live=None), force()
    for a, b in zip(got, every):
        close(a, b, 1e-12)
    for other in run_simulated(force, 3):
        assert all(np.array_equal(a, b) for a, b in zip(other, got))


def test_the_row_fit_and_its_adjoint(waters, monkeypatch):
    mol, auxmol, coords, tiles, _, _ = waters
    rng = np.random.default_rng(9)
    nk, nao, naux = len(coords), mol.nao_nr(), auxmol.nao_nr()
    seeds = AdjointSeeds(d_bar=rng.standard_normal((nk, naux)),
                         x_bar=rng.standard_normal((nk, 6)),
                         mo_coeff=rng.standard_normal((nao, 6)))

    def both(comm=None):
        fit = apf.ao_product_fit_rows(mol, auxmol, coords, numerics=WIDE,
                                      block=TILE).mt
        out = adjoint.ao_product_fit_rows_adjoints(
            mol, auxmol, coords, [seeds], numerics=WIDE, block=TILE)[0]
        return ({t: [fit[t]] for t in fit},
                [out.fit_centre, out.fit_points, out.coll_centre,
                 out.coll_points])
    fit, force = both()
    parts = run_simulated(both, 3)
    same([part for part, _ in parts], fit)
    for _, other in parts:
        assert all(np.array_equal(a, b) for a, b in zip(other, force))
    monkeypatch.setattr(apf, 'live_functions',
                        lambda mol, coords, X: np.arange(mol.nao_nr()))
    every, want = both()
    close(np.vstack([fit[t][0] for t in sorted(fit)]),
          np.vstack([every[t][0] for t in sorted(every)]), fit_rounding())
    for a, b in zip(force, want):
        close(a, b, ADJOINT_ROUNDING)


def test_the_threaded_gather_and_scatter(monkeypatch):
    rng = np.random.default_rng(4)
    a = rng.standard_normal((31, 23))
    for index in (np.array([0, 1, 2, 7, 8, 20]), np.arange(3, 11),
                  np.array([22]), np.empty(0, dtype=int)):
        block = rng.standard_normal((len(index), 23))
        want = a.copy()
        want[index] += block
        for threads in (1, 2, 3, 40):
            monkeypatch.setattr(threaded_copies, 'openmp_threads',
                                lambda: threads)
            for axis in (0, 1):
                got = threaded_copies.take_threaded(a, index, axis)
                assert got.flags.c_contiguous
                assert np.array_equal(got, np.take(a, index, axis=axis))
            got = a.copy()
            threaded_copies.add_rows_threaded(got, index, block)
            assert np.array_equal(got, want)
