"""The explicit residue route holds C_ov by pair columns over the ranks.

C_ov = B[:, occ, virt], (naux, nocc*nvir), is the O(N^4) block of the
quasiparticle solves' explicit residue backend. It used to be built whole on
every rank, with its adjoint and a temporary of the same size beside it, and
was checked against a fixed size only: at 32 ranks on 4 nodes two such blocks
of 36 GB each added 67 GiB to every rank. Now each rank builds and keeps its
own pair columns (`qp_space_time.ColumnRealScreening`), chi0 and the slope are
reduced over the ranks, and the route is sized per rank against max_memory
(`explicit_residue_gb`, `require_explicit_fits`):

  * the per-rank estimate is the formula it states, and shrinks with the rank
    count;
  * a rank short of its budget refuses the route on EVERY rank, with what it
    needs and what is left;
  * on 2 and 3 simulated ranks no rank holds a whole (naux, nocc*nvir) block
    at any line of the solve;
  * on 2 and 4 simulated ranks every rank's roots, eps_bar, X_bar and D_bar
    equal the single rank's within summation order (each rank's verdict
    gathered);
  * a member the pole condition sends to the explicit residues is named with
    its root, Z and how far it failed, and the solve that decides it warns.

Water and ethylene/cc-pVDZ, RHF, the explicit set of `test_qp_solve_memory`
(HOMO-2..LUMO+1 widened by one deeper occupied state so that residues are
taken). The real-MPI twin is `test_explicit_residues_mpi.py`.
"""
import os
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import src.gradients.gwbse.qp_space_time as qp_space_time
from src.Base.numerics.constants import EXPLICIT_RESIDUE_BLOCKS, MB_PER_GB
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.test_qp_solve_memory import (RankCensus, qp_set_gradient, shapes_of,
                                        system)

#: |rank - serial| allowed: the reduced chi0, slope and adjoints re-associate
#: their sums with the partition (measured below 1e-13 on these systems)
OVER_RANKS_TOL = 1e-10


def weights_of(s):
    return np.linspace(0.4, 1.3, len(s['states']))


def n_ov_of(s):
    nocc = s['nocc']
    return nocc * (s['x_mo'].shape[1] - nocc)


def test_the_estimate_is_a_rank_share():
    naux, n_ov = 1200, 40 * 300
    for size in (1, 2, 3, 8):
        cols = -(-n_ov // size)
        want = ((EXPLICIT_RESIDUE_BLOCKS * naux * cols + 3 * naux * naux) * 8
                / 1e9)
        assert qp_space_time.explicit_residue_gb(naux, n_ov, size) \
            == pytest.approx(want, rel=1e-15)
    one = qp_space_time.explicit_residue_gb(naux, n_ov, 1)
    eight = qp_space_time.explicit_residue_gb(naux, n_ov, 8)
    assert eight < one / 4


def test_one_short_rank_refuses_on_every_rank(monkeypatch):
    """Only rank 1 falls short; every rank raises, none runs on."""
    naux, n_ov = 500, 2000
    need = qp_space_time.explicit_residue_gb(naux, n_ov, 3)
    left = {}

    def left_mb(max_memory):
        rank = left[threading.get_ident()]
        return (0.5 if rank == 1 else 2.0) * need * MB_PER_GB

    monkeypatch.setattr(qp_space_time, 'left_mb', left_mb)

    def rank(comm):
        left[threading.get_ident()] = comm.Get_rank()
        try:
            qp_space_time.require_explicit_fits(naux, n_ov, 7, 1, comm)
        except MemoryError as exc:
            return str(exc)
        return None

    out = run_simulated(rank, 3)
    assert all(msg is not None for msg in out), out
    for msg in out:
        assert f'{need:.3g} GB' in msg and '3 rank(s)' in msg, msg
        # the least any rank has left: rank 1's half of the need
        assert f'{0.5 * need:.3g} GB' in msg, msg


def test_no_budget_known_checks_nothing(monkeypatch):
    monkeypatch.setattr(qp_space_time, 'allocation_max_memory_mb',
                        lambda default=None: default)
    qp_space_time.require_explicit_fits(10 ** 6, 10 ** 8, 0, None)


@pytest.mark.parametrize('size', [2, 3])
def test_ranks_hold_their_columns_alone(system, size):
    """No whole C_ov (nor its adjoint) on any rank, forward or reverse."""
    s = system
    proj_shape, ov_shapes = shapes_of(s)
    census = RankCensus(proj_shape, ov_shapes)

    def rank(comm):
        census.rank_of[threading.get_ident()] = comm.Get_rank()
        return qp_set_gradient(s, 'explicit', weights_of(s), comm=comm)

    threading.settrace(census.tracer)
    try:
        out = run_simulated(rank, size)
    finally:
        threading.settrace(None)
    assert all('explicit' in ro['routes'].values() for _, ro in out)
    peaks = census.by_rank()
    assert sorted(peaks) == list(range(size))
    assert all(peak['ov'] == 0 for peak in peaks.values()), peaks


@pytest.mark.parametrize('size', [2, 4])
def test_ranks_agree_with_one_rank(system, size):
    """Every rank's roots and adjoints are the serial ones within
    OVER_RANKS_TOL; the routes are the same."""
    s = system
    (roots, eps_bar, X_bar, D_bar), ro = qp_set_gradient(s, 'explicit',
                                                         weights_of(s))
    assert 'explicit' in ro['routes'].values()

    def rank(comm):
        (r, e, x, d), rro = qp_set_gradient(s, 'explicit', weights_of(s),
                                            comm=comm)
        return (np.array(r), np.array(e), np.array(x), np.array(d),
                rro['routes'])

    for got in run_simulated(rank, size):
        r, e, x, d, routes = got
        assert routes == ro['routes']
        for a, b, name in ((r, roots, 'roots'), (e, eps_bar, 'eps_bar'),
                           (x, X_bar, 'X_bar'), (d, D_bar, 'D_bar')):
            err = float(np.abs(a - np.asarray(b)).max())
            assert err < OVER_RANKS_TOL, (size, name, err)


def test_a_member_on_the_explicit_residues_is_named(system, recwarn):
    """On the pole-model route the lowest valence orbital, added to the set,
    fails the pole condition: it takes the explicit residues, is named with its
    root, Z and how far it failed, and the solve that decides it (no frozen
    root yet) warns once for it."""
    # the first orbital above the 1s cores
    deep = int((system['eps'] < -5.0).sum())
    s = dict(system, states=np.union1d(system['states'], [deep]))
    (roots, _, _, _), ro = qp_set_gradient(s, 'sop', weights_of(s))
    members = ro['explicit_members']
    explicit = sorted(p for p, r in ro['routes'].items() if r == 'explicit')
    assert deep in explicit, ro['routes']
    assert [m['orbital'] for m in members] == explicit, (members, ro['routes'])
    for m in members:
        assert m['reach'] >= 1.0 and m['decided_here'], m
        assert m['distance_eV'] == pytest.approx(m['reach'] * m['gap_eV'])
        i = list(s['states']).index(m['orbital'])
        assert m['root_eV'] == pytest.approx(float(roots[i]) * 27.211386245988,
                                             rel=1e-9)
        assert 0.0 < m['z'] <= 1.0, m
    named = [w for w in recwarn.list
             if issubclass(w.category, qp_space_time.ExplicitResidueMember)]
    assert len(named) == len(members), [str(w.message) for w in named]
    for w, m in zip(named, members):
        text = str(w.message)
        assert (f"orbital {m['orbital']}" in text
                and 'pole condition' in text), text
        assert f"{m['reach']:.2f} times" in text, text
    # a solve on the reference's frozen roots names them again, silently
    w0 = {int(p): float(r) for p, r in zip(s['states'], roots)}
    recwarn.clear()
    _, again = qp_set_gradient(s, 'sop', weights_of(s), w0=w0,
                               sop_poles=ro['sop_poles'])
    assert [m['orbital'] for m in again['explicit_members']] == explicit
    assert not any(issubclass(w.category, qp_space_time.ExplicitResidueMember)
                   for w in recwarn.list)
