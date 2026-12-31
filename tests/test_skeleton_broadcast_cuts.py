"""Two whole arrays the GW-BSE force no longer broadcasts: the fitted exchange
skeleton's Vinv T Vinv and the AO-product fit adjoint's run blocks, at the
one-rank bits.

WHAT BREAKS IF THIS FAILS. Past a few nodes both broadcasts were mostly
waiting: the skeleton's (naux, naux) sum went whole to every rank after a
chain through every rank, though a tile reads its own rows of it; the
adjoint pass broadcast every shell run's block inside its node, though a
tile reads only the rows contracted from it.

  * `FittedFockSkeleton.prepare` on 3 and 12 simulated ranks (more ranks than
    occupied blocks, one rank without a tile) broadcasts nothing and holds
    the one-rank rows of Vinv T Vinv, At and the addends bit for bit;
  * `projection_with_collocation` on one node of five ranks (one without a
    tile) broadcasts no run block and gives the one-rank rows and collocation
    adjoints of two targets bit for bit, and they are the explicit sums over
    every AO pair to rounding (1e-13 of their scale);
  * the same pass over two nodes of two ranks with every tile on the first
    names the same held arrays on every rank: a node without fit tiles
    still agrees with the others when a force's diagnostics are compared.

Run: python -m pytest tests/test_skeleton_broadcast_cuts.py
"""
import os
import sys

import numpy as np
from pyscf import df, gto, scf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import src.Base.utils.parallel.mpi_grid as mpi_grid  # noqa: E402
import src.gradients.skeleton_tiles as skeleton_tiles  # noqa: E402
from src.Base.factorization import ao_product_fit as apf  # noqa: E402
from src.Base.factorization.separable_ri import tile_collocation  # noqa: E402
from src.Base.utils.parallel.mpi_grid import partition  # noqa: E402
from src.gradients import ao_product_fit_adjoint as adjoint  # noqa: E402
from src.Base.utils.parallel.simulated_comm import (run_simulated,  # noqa: E402
                                                   simulated_world)
from tests.test_ao_product_fit_rows import (MANY_RUNS, mine, tiles_of,  # noqa: E402,F401
                                            water)

#: Auxiliary functions per skeleton tile: several tiles on water.
TILE = 12


def refuse_broadcasts(monkeypatch, *modules):
    def refused(*args, **kwargs):
        raise AssertionError('a whole array was broadcast')
    for module in modules:
        monkeypatch.setattr(module, 'broadcast_rows', refused)


def water_skeleton():
    mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467',
                basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.kernel()
    auxmol = df.addons.make_auxmol(mol, 'cc-pvdz-jkfit')
    C, occ = mf.mo_coeff, mf.mo_occ
    r = np.random.default_rng(7).standard_normal(C.shape)
    g = C @ (0.5 * (r + r.T)) @ C.T
    Cd = C[:, occ > 0] * np.sqrt(occ[occ > 0])
    return mol, auxmol, g, mf.make_rdm1(), Cd


def test_exchange_skeleton_rows_stay_with_their_tiles(monkeypatch):
    mol, auxmol, g, D, Cd = water_skeleton()
    # one occupied orbital a block: five blocks, so ranks own one, two or none
    monkeypatch.setattr(skeleton_tiles, 'SKELETON_EXCHANGE_OCC_BLOCK', 1)

    def run(comm):
        sk = skeleton_tiles.FittedFockSkeleton(mol, auxmol, g, D, occ=Cd,
                                               exchange=0.75, tile=TILE)
        rank, size = (0, 1) if comm is None else (comm.Get_rank(),
                                                  comm.Get_size())
        own = [int(t) for t in partition(len(sk.tiles), rank, size)]
        sk.prepare(own, comm)
        return {t: (sk.VTV[t], sk.At[t], sk.addend(t)) for t in own}

    serial = run(None)
    assert len(serial) > 5
    assert len(skeleton_tiles.occupied_column_blocks(Cd.shape[1])) == 5
    refuse_broadcasts(monkeypatch, mpi_grid, skeleton_tiles)
    for size in (3, 12):
        held = {}
        for part in run_simulated(run, size):
            assert not set(part) & set(held)
            held.update(part)
        assert sorted(held) == sorted(serial)
        for t, arrays in serial.items():
            for got, ref in zip(held[t], arrays):
                assert np.array_equal(got, ref), (size, t)


def e_bar_rows(tiles, naux):
    """Two targets' E_bar^T, {tile: rows} each."""
    return [{t: np.random.default_rng([k, t]).standard_normal((t1 - t0, naux))
             for t, (t0, t1) in enumerate(tiles)} for k in range(2)]


def adjoint_pass(water, tiles, bars, comm, node=None, hold=None):
    """{tile: (E^T, each target's X_bar)} of this rank's tiles."""
    mol, auxmol, coords, _ = water
    _, own = mine(comm, len(tiles))
    X_own = {t: tile_collocation(mol, coords[slice(*tiles[t])]) for t in own}
    Et, x_bars = adjoint.projection_with_collocation(
        mol, auxmol, X_own, [{t: b[t] for t in own} for b in bars],
        MANY_RUNS, comm, hold, node=node)
    return {t: [Et[t]] + [b[t] for b in x_bars] for t in own}


def test_adjoint_run_blocks_stay_with_their_owners(water, monkeypatch):
    mol, auxmol, coords, _ = water
    tiles = tiles_of(len(coords))
    bars = e_bar_rows(tiles, auxmol.nao_nr())
    assert len(tiles) < 5
    assert len(apf.fit_shell_runs(mol, auxmol, MANY_RUNS)) > 5
    serial = adjoint_pass(water, tiles, bars, None)

    e3c = df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1')
    X = tile_collocation(mol, coords)
    want = [np.einsum('mnP,gm,gn->gP', e3c, X, X)] + [
        2.0 * np.einsum('mnP,gn,gP->gm', e3c, X,
                        np.vstack([b[t] for t in range(len(tiles))]),
                        optimize=True) for b in bars]
    for k, ref in enumerate(want):
        got = np.vstack([serial[t][k] for t in range(len(tiles))])
        assert np.abs(got - ref).max() < 1e-13 * np.abs(ref).max(), k

    refuse_broadcasts(monkeypatch, mpi_grid, adjoint)
    held = {}
    for part in run_simulated(
            lambda comm: adjoint_pass(water, tiles, bars, comm), 5):
        assert not set(part) & set(held)
        held.update(part)
    assert sorted(held) == sorted(serial)
    for t, arrays in serial.items():
        for got, ref in zip(held[t], arrays):
            assert np.array_equal(got, ref), t


def test_adjoint_pass_holds_the_same_names_on_a_node_without_tiles(water):
    """Two nodes of two ranks, every tile on the first: the second node's
    ranks make every run for no tile, and each rank's ledger names the same
    arrays, so a force's diagnostics agree across ranks (a whole node without
    fit tiles is what 56 tiles on 64 ranks give)."""
    half = len(water[2]) // 2
    tiles = [(0, half), (half, len(water[2]))]
    bars = e_bar_rows(tiles, water[1].nao_nr())

    def one(comm, node=None):
        held = apf.Held()
        return (adjoint_pass(water, tiles, bars, comm, node, held),
                sorted(held))

    serial, names = one(None)
    nodes = [simulated_world(2), simulated_world(2)]
    parts = run_simulated(
        lambda comm: one(comm, nodes[comm.Get_rank() // 2]
                         [comm.Get_rank() % 2]), 4)
    assert [len(part) for part, _ in parts] == [1, 1, 0, 0]
    assert all(held == names for _, held in parts)
    for part, _ in parts:
        for t, arrays in part.items():
            for got, ref in zip(arrays, serial[t]):
                assert np.array_equal(got, ref)
