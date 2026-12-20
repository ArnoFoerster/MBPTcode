"""The contour-deformation pair contraction by column blocks and GEMM tiles
(`streamed_pair_contraction`, `pair_tile_plan`, `tile_products`).

wc_ij[k, q] = B_i[:, q]^T [W(i nu_k) - I] B_j[:, q] for the pairs asked. Each
right member is solved once a frequency at full width, the diagonal pairs are
column dots on that solve, and the off-diagonal pairs are one GEMM a column
over tiles cut by the states' positions (PAIR_TILE_STATES x
PAIR_TILE_MEMBERS), the columns in fixed blocks (PAIR_COLUMN_BLOCK).

WHAT BREAKS IF THIS FAILS. The switched pairs of the quasiparticle Hamiltonian
cost pairs x nfreq x naux x norb. As one-thread column dots they took most of
the force on an emitter in two host molecules. A pair taken on the forward's
frequency pass must be the same bits as the same pair taken later on its own
(`pair_contractions`), and the ranks' rows must sum to the serial ones.

Gated, synthetic screening (60 aux, 300 orbitals, three frequencies, 40
states, so the columns span three blocks and the states two tile rows):
  * dense, banded and sparse pair lists, both kernels: every entry within
    `REF_RTOL` of the per-pair column dot on a full-width solve;
  * every diagonal pair is bitwise the column dot on a full-width solve of
    its slice alone, whatever else the call holds;
  * a pair is the same bits whichever other pairs share the call;
  * the one-thread kernel is the same bits on 1, 2 and 3 workers;
  * on a GEMM whose result depends on the call's shape (`ShapeSensitiveNumpy`),
    over 1, 2, 3 and 4 simulated ranks in teams of 1 and 2: the ranks' sums
    are the serial result bitwise. With tiles cut by the team (planted), the
    same gate fails.
  * `OwnedSlices.fetch_batch` with column blocks and empty slots hands each
    colour the owner's columns of its item and None where it has none.

Run: python -m pytest tests/test_pair_tiles.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import src.SingleReference.GW.contour_deformation as cd  # noqa: E402
from src.Base.numerics.constants import (PAIR_COLUMN_BLOCK,  # noqa: E402
                                         PAIR_TILE_MEMBERS, PAIR_TILE_STATES)
from src.Base.utils.parallel import threads  # noqa: E402
from src.Base.utils.parallel.mpi_grid import OwnedSlices  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.LinearResponse.space_time import (  # noqa: E402
    team_frequencies)

NAUX, NORB, NSTATE, NFREQ = 60, 300, 40, 3
#: The tiles against the per-pair column dot on a full-width solve: two
#: summation orders and two solve shapes; measured 2e-14 on this data.
REF_RTOL = 1e-12
#: The relative change per element of the call's (rows x cols) of the
#: shape-sensitive GEMM, far above a last bit.
SHAPE_SKEW = 2.0 ** -30


def screening():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, NAUX, NAUX)) / NAUX
    proj = -np.einsum('tPR,tQR->tPQ', a, a)
    cosft = rng.random((NFREQ, 2))
    slices = [rng.standard_normal((NAUX, NORB)) for _ in range(NSTATE)]
    chi0 = np.stack([np.tensordot(cosft[k], proj, axes=1)
                     for k in range(NFREQ)])
    return proj, cosft, slices, chi0


def pair_lists():
    n = NSTATE
    diag = [(i, i) for i in range(n)]
    dense = diag + [(i, j) for i in range(n) for j in range(n) if i != j]
    band = diag + [(i, j) for i in range(n) for j in range(i + 1, n)
                   if j - i < 9]
    sparse = [(3, 3), (5, 37), (37, 5), (0, 39), (20, 21), (17, 17)]
    return {'dense': dense, 'band': band, 'sparse': sparse}


def reference(slices, chi0, pairs):
    eye = np.eye(NAUX)
    out = [np.zeros((NFREQ, NORB)) for _ in pairs]
    for k in range(NFREQ):
        solve = cd.screening_solver(eye - chi0[k])
        Z = {j: solve(slices[j]) - slices[j] for _, j in pairs}
        for n, (i, j) in enumerate(pairs):
            out[n][k] = np.einsum('Pq,Pq->q', slices[i], Z[j])
    return out


def serial(slices, chi0, pairs, kernel=cd.PAIR_TILE_KERNEL):
    owned = OwnedSlices(len(slices), slices[0].shape)
    for i, B in enumerate(slices):
        owned.put(i, B)
    return cd.streamed_pair_contraction(
        [(list(range(NFREQ)), chi0)], NFREQ, False, owned, pairs,
        [np.zeros((NFREQ, NORB)) for _ in pairs], kernel=kernel)


def test_layout_spans_several_blocks_and_tiles():
    assert NORB > 2 * PAIR_COLUMN_BLOCK and NORB % PAIR_COLUMN_BLOCK
    assert NSTATE > PAIR_TILE_STATES and NSTATE > 2 * PAIR_TILE_MEMBERS


@pytest.mark.parametrize('kernel', ['one_thread', 'threaded'])
@pytest.mark.parametrize('which', ['dense', 'band', 'sparse'])
def test_tiles_are_the_column_dots(kernel, which):
    proj, cosft, slices, chi0 = screening()
    pairs = pair_lists()[which]
    got = serial(slices, chi0, pairs, kernel)
    want = reference(slices, chi0, pairs)
    for n, (g, w) in enumerate(zip(got, want)):
        scale = np.abs(w).max()
        assert np.abs(g - w).max() <= REF_RTOL * scale, (pairs[n], kernel)
    # the list entry point is the same call
    listed = cd.cd_pair_contraction_multi(proj, cosft, slices, pairs)
    want_rows = reference(slices, np.stack(
        [np.tensordot(cosft[k], proj, axes=1) for k in range(NFREQ)]), pairs)
    for g, w in zip(listed, want_rows):
        assert np.abs(g - w).max() <= REF_RTOL * np.abs(w).max()


def test_a_pair_is_its_own_bits_whatever_shares_the_call():
    _, _, slices, chi0 = screening()
    dense = pair_lists()['dense']
    whole = dict(zip(dense, serial(slices, chi0, dense)))
    for sub in (dense[NSTATE::11], [(5, 37)], [(37, 5), (0, 0), (20, 21)]):
        for ij, g in zip(sub, serial(slices, chi0, sub)):
            assert np.array_equal(g, whole[ij]), ij


def test_diagonal_is_the_full_width_column_dot_bitwise():
    _, _, slices, chi0 = screening()
    for which in ('dense', 'sparse'):
        pairs = pair_lists()[which]
        got = serial(slices, chi0, pairs)
        want = reference(slices, chi0, pairs)
        for n, (i, j) in enumerate(pairs):
            if i == j:
                assert np.array_equal(got[n], want[n]), (which, i)


def test_one_thread_kernel_bits_do_not_depend_on_workers(monkeypatch):
    _, _, slices, chi0 = screening()
    pairs = pair_lists()['band']
    got = []
    for workers in (1, 2, 3):
        monkeypatch.setattr(cd, 'budget', lambda w=workers: w)
        got.append(serial(slices, chi0, pairs, 'one_thread'))
    for other in got[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(got[0], other))


class ShapeSensitiveNumpy:
    """numpy, save a matmul whose result depends on the call's shape."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def matmul(a, b, out=None):
        r = np.matmul(a, b) * (1.0 + a.shape[0] * b.shape[-1] * SHAPE_SKEW)
        if out is None:
            return r
        out[...] = r
        return out


def ranked(slices, chi0, pairs, size, team):
    def run(comm):
        rank = comm.Get_rank()
        ks = team_frequencies(NFREQ, rank, size, team)
        owned = OwnedSlices(len(slices), slices[0].shape, comm)
        for i in owned.mine():
            owned.put(i, slices[i])
        return cd.streamed_pair_contraction(
            [(ks, chi0[ks] if ks else np.empty((0, NAUX, NAUX)))], 1, True,
            owned, pairs, [np.zeros((NFREQ, NORB)) for _ in pairs],
            team=team)
    parts = run_simulated(run, size)
    return [sum(p[n] for p in parts) for n in range(len(pairs))]


@pytest.mark.parametrize('size,team', [(1, 1), (2, 1), (3, 1), (4, 1),
                                       (2, 2), (4, 2)])
def test_ranks_sum_to_the_serial_bits_on_a_shape_sensitive_gemm(
        monkeypatch, size, team):
    monkeypatch.setattr(cd, 'np', ShapeSensitiveNumpy())
    _, _, slices, chi0 = screening()
    pairs = pair_lists()['band']
    want = serial(slices, chi0, pairs)
    got = ranked(slices, chi0, pairs, size, team)
    for n, (g, w) in enumerate(zip(got, want)):
        assert np.array_equal(g, w), (pairs[n], size, team)


def test_tiles_cut_by_the_team_fail_the_rank_gate(monkeypatch):
    monkeypatch.setattr(cd, 'np', ShapeSensitiveNumpy())
    _, _, slices, chi0 = screening()
    pairs = pair_lists()['band']
    want = serial(slices, chi0, pairs)
    plan = cd.pair_tile_plan

    def by_team(pairs, team=1, rows=PAIR_TILE_STATES, cols=PAIR_TILE_MEMBERS):
        return plan(pairs, team, rows, cols // team)
    monkeypatch.setattr(cd, 'pair_tile_plan', by_team)
    got = ranked(slices, chi0, pairs, 4, 2)
    assert any(not np.array_equal(g, w) for g, w in zip(got, want))


def test_fetch_batch_columns_and_empty_slots():
    n, team, size = 5, 2, 4
    want = [np.random.default_rng(50 + i).standard_normal((7, 9))
            for i in range(n)]

    def run(comm):
        owned = OwnedSlices(n, (7, 9), comm)
        for i in owned.mine():
            owned.put(i, want[i].copy())
        return comm.Get_rank(), [owned.fetch_batch(items, team, columns=(2, 6))
                                 for items in ([0, 3], [4, None], [None, 1])]
    for rank, got in run_simulated(run, size):
        colour = rank % team
        for items, out in zip(([0, 3], [4, None], [None, 1]), got):
            for m, (i, o) in enumerate(zip(items, out)):
                if m != colour or i is None:
                    assert o is None, (rank, items)
                else:
                    assert np.array_equal(o, want[i][:, 2:6]), (rank, i)


def test_row_map_threads_are_used(monkeypatch):
    calls = []
    real = threads.row_map

    def counted(fn, n, workers):
        calls.append(workers)
        return real(fn, n, workers)
    monkeypatch.setattr(cd, 'row_map', counted)
    _, _, slices, chi0 = screening()
    serial(slices, chi0, [(0, 1)], 'one_thread')
    assert calls and all(w >= 1 for w in calls)
