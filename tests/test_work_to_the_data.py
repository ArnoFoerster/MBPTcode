"""Where the ranks' large blocks travel in the GW-BSE force: what each pass
moves and when, at the one-rank bits.

WHAT BREAKS IF THIS FAILS. Past a few nodes the broadcast of whole blocks was
the one cost that grew with the node count.

The team members of a contour frequency fetched the quasiparticle slices one at a
time, so each member waited through the other's solves.
A batch's slices went to every rank, although each is solved by one member
of each team, and on fewer ranks than twice the frequencies a rank held one
frequency and so needed every slice.
Every slice went whole to every rank in the direct terms, although only the
residues' columns are read there.
In the AO-product fit every shell-run block was broadcast inside its node, a
block hundreds of times the products each tile reads from it.

  * `streamed_pair_contraction` in teams of two fetches a right chunk's
    slices to its colour before any member solves, then passes the left
    state by column blocks; its diagonal contractions are the direct solves'
    bit for bit and the tile's within a summation order of them;
  * `OwnedSlices.fetch_batch` in teams of three over six ranks hands a
    batch's m-th slice to the ranks of colour m alone, the owner's bits, an
    owner of another colour through its team's rank of that colour;
  * the forward pass's frequency teams hold several frequencies a team
    where the ranks are fewer than team x frequencies, each frequency on one
    owner (`team_frequencies`, `forward_team`);
  * `residue_columns` gives every rank the owner's bits in the columns asked
    for and moves those columns alone;
  * `projection_rows` on one node of five ranks (one without a tile)
    broadcasts no run block and gives the one-rank rows bit for bit.

Run: python -m pytest tests/test_work_to_the_data.py
"""
import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import src.SingleReference.GW.contour_deformation as contour_deformation  # noqa: E402
from src.Base.factorization import ao_product_fit as apf  # noqa: E402
from src.Base.factorization.separable_ri import tile_collocation  # noqa: E402
from src.Base.utils.parallel import mpi_grid  # noqa: E402
from src.Base.utils.parallel.mpi_grid import OwnedSlices  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.LinearResponse.space_time import (  # noqa: E402
    frequency_team, team_frequencies)
from src.gradients.gwbse import qp_space_time  # noqa: E402
from tests.test_ao_product_fit_rows import (MANY_RUNS, mine, tiles_of,  # noqa: E402,F401
                                            water)

NAUX, NORB = 7, 5


def slices():
    return [np.random.default_rng(11 + i).standard_normal((NAUX, NORB))
            for i in range(3)]


def owned(comm, cls=OwnedSlices):
    out = cls(3, (NAUX, NORB), comm)
    for i in out.mine():
        out.put(i, slices()[i])
    return out


def test_residue_columns_move_those_columns_alone(monkeypatch):
    moved, lock = [], threading.Lock()
    bcast = qp_space_time.broadcast_rows

    def counted(a, root, comm):
        with lock:
            moved.append(a.size)
        return bcast(a, root, comm)
    monkeypatch.setattr(qp_space_time, 'broadcast_rows', counted)
    cols = [1, 3]

    def run(comm):
        Bps = owned(comm)
        return comm.Get_rank(), [qp_space_time.residue_columns(Bps, i, cols)
                                 for i in range(3)]
    for rank, got in run_simulated(run, 3):
        for i, (B, want) in enumerate(zip(got, slices())):
            assert np.array_equal(B[:, cols], want[:, cols]), (rank, i)
            if rank != i:
                rest = [q for q in range(NORB) if q not in cols]
                assert not B[:, rest].any(), (rank, i)
    # each of the three slices, its two columns, to the three ranks' calls
    assert sorted(moved) == [NAUX * len(cols)] * 9, moved


def chi0s():
    """Two frequencies' chi0, negative definite, so 1 - chi0 is positive."""
    rng = np.random.default_rng(3)
    out = []
    for _ in range(2):
        A = rng.standard_normal((NAUX, NAUX))
        out.append(-0.1 * A @ A.T)
    return out


def test_team_members_fetch_their_batch_before_solving(monkeypatch):
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1)]
    events, lock = {}, threading.Lock()

    def log(what):
        with lock:
            events.setdefault(threading.current_thread().name, []).append(what)

    class Logged(OwnedSlices):
        def fetch(self, i):
            log(('fetch', int(i)))
            return super().fetch(i)

        def fetch_columns(self, i, q0, q1):
            log(('fetch', int(i)))
            return super().fetch_columns(i, q0, q1)

        def fetch_batch(self, items, team, columns=None):
            for i in items:
                if i is not None:
                    log(('fetch', int(i)))
            return super().fetch_batch(items, team, columns=columns)
    solver = contour_deformation.screening_solver

    def logged_solver(m):
        solve = solver(m)

        def run(b, **kw):
            j = next(j for j, B in enumerate(slices()) if np.array_equal(B, b))
            log(('solve', j))
            return solve(b, **kw)
        return run
    monkeypatch.setattr(contour_deformation, 'screening_solver', logged_solver)
    chi0 = chi0s()

    def run(comm):
        rank = comm.Get_rank()
        # team 2 over four ranks: frequency k on rank 2 k, helped by 2 k + 1
        ks = [rank // 2] if rank % 2 == 0 else []
        blk = (np.array([chi0[rank // 2]]) if ks
               else np.empty((0, NAUX, NAUX)))
        out = [np.zeros((2, NORB)) for _ in pairs]
        return contour_deformation.streamed_pair_contraction(
            [(ks, blk)], 1, True, owned(comm, Logged), pairs, out, team=2)
    parts = run_simulated(run, 4)
    total = [sum(part[n] for part in parts) for n in range(len(pairs))]
    B, eye = slices(), np.eye(NAUX)
    for n, (i, j) in enumerate(pairs):
        for k in range(2):
            solve = solver(eye - chi0[k])
            want = np.einsum('Pq,Pq->q', B[i], solve(B[j]) - B[j])
            if i == j:
                assert np.array_equal(total[n][k], want), (i, j, k)
            else:
                assert np.allclose(total[n][k], want, rtol=1e-13,
                                   atol=1e-13 * np.abs(want).max()), (i, j, k)
    solvers = 0
    for name, seq in events.items():
        fetched = [j for what, j in seq if what == 'fetch']
        # the right chunk's members 0, 1 and 2 (slot by slot), then the
        # left state 0 of the tile (0, 1), one column block
        assert fetched == [0, 1, 2, 0], (name, seq)
        solves = [n for n, (what, _) in enumerate(seq) if what == 'solve']
        if solves:
            solvers += 1
            assert solves[0] == 3, (name, seq)
    # the chunk is one colour's: one rank of each team of two
    assert solvers == 2, events


def test_run_blocks_stay_with_their_owners(water, monkeypatch):
    mol, auxmol, coords, _ = water
    tiles = tiles_of(len(coords))

    def projection(comm):
        _, own = mine(comm, len(tiles))
        X_own = {t: tile_collocation(mol, coords[slice(*tiles[t])])
                 for t in own}
        return apf.projection_rows(mol, auxmol, X_own, MANY_RUNS, comm)
    serial = projection(None)
    assert len(tiles) < 5

    def refused(*args, **kwargs):
        raise AssertionError('a run block was broadcast')
    monkeypatch.setattr(mpi_grid, 'broadcast_rows', refused)
    monkeypatch.setattr(apf, 'broadcast_rows', refused, raising=False)
    held = {}
    for part in run_simulated(projection, 5):
        assert not set(part) & set(held)
        held.update(part)
    assert sorted(held) == sorted(serial)
    assert all(np.array_equal(held[t], serial[t]) for t in serial)


def test_a_batch_reaches_its_members_alone(monkeypatch):
    n, team, size = 7, 3, 6
    want = [np.random.default_rng(40 + i).standard_normal((NAUX, NORB))
            for i in range(n)]
    received, lock = {}, threading.Lock()
    bcast = mpi_grid.broadcast_rows

    def counted(a, root, comm):
        out = bcast(a, root, comm)
        with lock:
            received.setdefault(threading.current_thread().name, []).append(
                out.copy())
        return out
    monkeypatch.setattr(mpi_grid, 'broadcast_rows', counted)

    def run(comm):
        Bps = OwnedSlices(n, (NAUX, NORB), comm)
        for i in Bps.mine():
            Bps.put(i, want[i].copy())
        got = [Bps.fetch_batch(list(range(b, min(b + team, n))), team)
               for b in range(0, n, team)]
        return comm.Get_rank(), threading.current_thread().name, got
    for rank, name, got in run_simulated(run, size):
        mine = []
        for b, batch in zip(range(0, n, team), got):
            for m, a in enumerate(batch):
                if m == rank % team:
                    assert np.array_equal(a, want[b + m]), (rank, b + m)
                    mine.append(b + m)
                else:
                    assert a is None, (rank, b + m)
        # the broadcasts this rank took part in carried its colour's items only
        seen = received[name]
        assert len(seen) == len(mine), (rank, mine, len(seen))
        assert all(np.array_equal(a, want[i]) for a, i in zip(seen, mine))


def test_forward_teams_hold_several_frequencies():
    for n, size, team, want in ((6, 8, 4, {0: [0, 2, 4], 4: [1, 3, 5]}),
                                (4, 12, 4, {0: [0, 3], 4: [1], 8: [2]}),
                                (4, 10, 4, {0: [0, 2], 4: [1, 3]}),
                                (4, 8, 2, {0: [0], 2: [1], 4: [2], 6: [3]})):
        got = {r: team_frequencies(n, r, size, team) for r in range(size)}
        assert {r: ks for r, ks in got.items() if ks} == want, (n, size, team)
    # a 71-atom emitter on aug-cc-pVDZ (naux 4810), 32 SOP frequencies, 32 and
    # 64 ranks, ten frequencies a held group
    cap = qp_space_time.frequency_blocks(32, 4810, qp_space_time.ISDF_TILE_GB,
                                         live=2)[0]
    cap = cap[1] - cap[0]
    assert cap >= 4
    assert qp_space_time.forward_team(32, 32, cap) == 4
    assert qp_space_time.forward_team(32, 64, cap) == 4
    for size in (2, 30, 66, 128):
        assert (qp_space_time.forward_team(32, size, cap)
                == frequency_team(32, size)), size
    # a rank may not hold more frequencies than one group of the contraction
    assert qp_space_time.forward_team(32, 32, 3) == 1
