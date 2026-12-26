"""The AO-product fit and its adjoint multiply a tile of points with the pairs
of functions whose product counts there alone (`ao_product_fit.live_pairs`).

WHAT BREAKS IF THIS FAILS. Either a pair that counts is left out, and the fit
or its force is wrong on every molecule larger than its functions' reach, or
the ranks disagree about which pairs a tile takes.

On three C1 waters in a row, cc-pVDZ, 150 points each, tiles of 40 points
(most lie on one molecule, two on two), against the same passes over every
pair. At 40 bohr a tile sees its own molecules alone; at 20 bohr the diffuse
shells of a neighbour are live beside its dead ones, and what is left out is
not all zero:
  * a shell's height is the power of two just above its share of the row, a
    point on a nucleus keeps every shell of that atom, and one water alone is
    multiplied whole;
  * a run makes each of its live pairs once, in blocks with at most a tenth of
    others; a pair that is not live stays below AO_LIVE_FLOOR of |X_g|^2 at
    every point of the tile, below 1e-17 with the gradient of one function,
    and some are left out whose functions are both live; the order of the runs
    counts the live pairs;
  * the lists of a geometry 0.2 bohr away, which hold other pairs, give the
    same E^T, X_bar and integrals' force to the bars below: a pair that enters
    or leaves a list on a walk moves rounding alone;
  * E^T of the fit (`projection_rows`) agrees to 1e-13 of its scale from fewer
    pair products, less than a quarter of them at 40 bohr;
  * E^T and the collocation adjoints of `projection_with_collocation` agree to
    1e-13, the adjoint against the functions' gradients, which it is read with,
    and zero for a function without a live pair;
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
from src.Base.numerics.constants import (AO_LIVE_FLOOR, AO_LIVE_GROUPS,
                                         AO_LIVE_SHARE,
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
    return mol, auxmol, coords, tiles, X, lists(mol, coords, tiles, X)


def lists(mol, coords, tiles, X):
    """Every tile's `LiveShells`."""
    return [apf.LiveShells(apf.shell_heights(mol, coords[slice(*span)], X[t]),
                           mol.ao_loc_nr()) for t, span in enumerate(tiles)]


def lists_nearby(mol, coords, tiles):
    """The lists of the same waters 0.2 bohr farther apart."""
    third = np.repeat(np.arange(3), mol.natm // 3)
    shift = 0.2 * np.array([[0.0, 0.0, 1.0]])
    moved = mol.set_geom_(mol.atom_coords() + shift * third[:, None],
                          unit='Bohr', inplace=False)
    away = coords + shift * np.repeat(np.arange(3), len(coords) // 3)[:, None]
    X = {t: tile_collocation(moved, away[slice(*span)])
         for t, span in enumerate(tiles)}
    return lists(moved, away, tiles, X)


def shell_pairs(mol, tile):
    """The live pairs of every shell with every AO, booleans (nbas, nao)."""
    n = len(tile.shells)
    out = np.zeros((mol.nbas, mol.nbas), dtype=bool)
    out[np.ix_(tile.shells, tile.shells)] = tile.partners(0, n, n)
    return np.repeat(out, np.diff(mol.ao_loc_nr()), axis=1)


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


def test_the_heights(waters, water):  # noqa: F811
    mol, _, coords, tiles, X, _ = waters
    loc = mol.ao_loc_nr()
    for t, span in enumerate(tiles):
        points = coords[slice(*span)]
        heights = apf.shell_heights(mol, points, X[t])
        group = apf.point_groups(mol, points)
        assert heights.shape == (AO_LIVE_GROUPS, mol.nbas)
        assert group.min() >= 0 and group.max() < AO_LIVE_GROUPS
        share = np.sqrt(np.add.reduceat(X[t] ** 2, loc[:-1], axis=1)
                        ) / np.linalg.norm(X[t], axis=1)[:, None]
        for c in range(AO_LIVE_GROUPS):
            if not (group == c).any():
                assert (heights[c] == -128).all()
                continue
            top = share[group == c].max(axis=0)
            assert (top <= 2.0 ** heights[c].astype(float)).all()
            seen = (heights[c] > -128) & (heights[c] != 0)
            assert (top >= 0.5 * 2.0 ** heights[c].astype(float))[seen].all()
    # p and d shells vanish at their own nucleus, and count there
    nucleus = mol.atom_coords()[:1]
    at_nucleus = apf.shell_heights(mol, nucleus,
                                   tile_collocation(mol, nucleus)).max(axis=0)
    own = [ib for ib in range(mol.nbas) if mol.bas_atom(ib) == 0]
    assert (at_nucleus[own] >= 0).all()
    one, _, points, _ = water
    for span in tiles_of(len(points)):
        part = points[slice(*span)]
        tile = apf.LiveShells(apf.shell_heights(
            one, part, tile_collocation(one, part)), one.ao_loc_nr())
        assert apf.live_pairs(tile, 0, one.nao_nr()).whole


def test_the_live_pairs(waters):
    mol, _, coords, tiles, X, live = waters
    nao, loc = mol.nao_nr(), mol.ao_loc_nr()
    apart, order = 0, []
    for t, span in enumerate(tiles):
        kept = shell_pairs(mol, live[t])
        kept = np.repeat(kept, np.diff(loc), axis=0)
        assert np.array_equal(kept, kept.T)
        # what is left out, at every point: the product, and with a gradient
        share = np.abs(X[t]) / np.linalg.norm(X[t], axis=1)[:, None]
        slope = np.linalg.norm(mol.eval_gto('GTOval_ip_sph',
                                            coords[slice(*span)]), axis=0
                               ) / np.linalg.norm(X[t], axis=1)[:, None]
        for x, y, bar in ((share, share, AO_LIVE_FLOOR), (slope, share, 1e-17)):
            top = np.max(x[:, :, None] * y[:, None, :], axis=0)
            assert top[~kept].max(initial=0.0) <= bar
        alone = kept.any(axis=1)
        apart += (alone[:, None] & alone[None] & ~kept).sum()
        # a run of many shells makes the pairs of its shells, each once, and few
        # others to fill its blocks
        for a0, a1 in ((0, nao), (loc[3], loc[-4])):
            for end in (a1, nao):
                pairs = apf.live_pairs(live[t], a0, a1, end)
                made = np.zeros((nao, nao), dtype=int)
                for block in pairs.blocks:
                    assert np.array_equal(pairs.m[block.at], block.m)
                    made[np.ix_(block.m, block.n)] += 1
                want = np.zeros((nao, nao), dtype=bool)
                want[a0:a1, :end] = kept[a0:a1, :end]
                assert made.max(initial=0) <= 1 and not (want & (made == 0)).any()
                assert want.sum() >= AO_LIVE_SHARE * made.sum()
        order.append(kept)
    assert apart > 0
    # the pairs a run is ordered by
    a0, a1 = loc[:-1], loc[1:]
    for lower in (True, False):
        counted = sum(tile.pair_counts(a0, a1, lower) for tile in live)
        want = [sum(kept[p0:p1, :p1 if lower else nao].sum() for kept in order)
                for p0, p1 in zip(a0, a1)]
        assert np.array_equal(counted, want)


@BOTH
def test_the_projection_over_live_pairs(waters, monkeypatch, numerics):
    mol, auxmol, coords, tiles, X, live = waters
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
    nearby = lists_nearby(mol, coords, tiles)
    if not separate(mol):
        assert any((shell_pairs(mol, a) != shell_pairs(mol, b)).any()
                   for a, b in zip(live, nearby))
    for out in (got, projection(live=nearby)):
        close(np.vstack([out[t][0] for t in sorted(out)]),
              np.vstack([every[t][0] for t in sorted(every)]), 1e-13)
    for size in (3, 5):
        same(run_simulated(projection, size), got)
    same(two_nodes(projection), got)


@BOTH
def test_the_collocation_adjoint_over_live_pairs(waters, numerics):
    mol, auxmol, coords, tiles, X, live = waters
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
    # X_bar is read against the functions' gradients, E^T as it is
    slope = {t: np.linalg.norm(mol.eval_gto(
        'GTOval_ip_sph', coords[slice(*span)]), axis=0)
        for t, span in enumerate(tiles)}
    for out in (got, one_pass(live=lists_nearby(mol, coords, tiles))):
        for k in range(3):
            close(*(np.vstack([one[t][k] * (slope[t] if k else 1.0)
                               for t in sorted(one)]) for one in (out, every)),
                  1e-13)
    for t, tile in enumerate(live):
        dead = np.repeat(~shell_pairs(mol, tile).any(axis=1),
                         np.diff(mol.ao_loc_nr()))
        assert dead.any() and not any(b[:, dead].any() for b in got[t][1:])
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
    for out in (got, force(live=lists_nearby(mol, coords, tiles))):
        for a, b in zip(out, every):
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
    monkeypatch.setattr(apf, 'shell_heights', lambda mol, coords, X: np.zeros(
        (AO_LIVE_GROUPS, mol.nbas), dtype=np.int8))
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
