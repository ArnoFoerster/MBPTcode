"""The quasiparticle-set reverse pass takes a subspace of paired states by
orbital blocks (`QPSetPass._reverse_group`, `close`): each block's columns of
the states' slices, their solves and their B_p_bar terms, chained at once.

- streamed in blocks of two orbitals, the gradient is the one-block one to
  round-off (the column-block solves re-associate);
- over 2 and 4 simulated ranks it is the one-rank one to the bar of the other
  rank-count gates (`tests/test_simulated_ranks.py`): the blocks are cut by
  sizes alone, every rank walks them in step, and the columns' chain adds each
  element in the whole-slice chain's order.

Water/cc-pVDZ RHF, the explicit residues on four states around the gap, the
pairs (0, 1) and (1, 2) (one subspace of three) and (2, 3) joined to it.

Run: python -m pytest tests/test_qp_pairs_streamed.py
"""
import numpy as np
import pytest

import src.gradients.gwbse.qp_space_time as qp_space_time
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.gwbse.qp_space_time import qp_set_gradient
from tests.test_simulated_ranks import REL, close, water  # noqa: F401

SIZES = [2, 4]


def pairs_of(w):
    rng = np.random.default_rng(11)
    shape = (len(w['nu']), len(w['eps']))
    return [(0, 1, rng.normal(size=shape) * 0.05),
            (1, 2, rng.normal(size=shape) * 0.05),
            (2, 3, rng.normal(size=shape) * 0.05)]


def gradient(w, comm=None):
    args = (w['X'], w['D'], w['eps'], w['nocc'], w['grid'], w['nu'], w['wt'],
            w['states'], w['weights'])
    return qp_set_gradient(*args, mu=w['mu'], residue_route='explicit',
                           pairs=pairs_of(w), comm=comm)


def assert_close(got, want):
    for g, s in zip(got[1:], want[1:]):
        assert close(g, s), np.abs(np.asarray(g) - np.asarray(s)).max()


def test_streamed_blocks_are_the_one_block_gradient(water, monkeypatch):
    whole = gradient(water)
    cut, calls = qp_space_time.subspace_blocks, []

    def two_orbitals(naux, norb, g, block_gb, buffers=3):
        calls.append(norb)
        return [(q0, min(norb, q0 + 2)) for q0 in range(0, norb, 2)]
    monkeypatch.setattr(qp_space_time, 'subspace_blocks', two_orbitals)
    streamed = gradient(water)
    assert calls, 'no subspace was closed'
    np.testing.assert_array_equal(streamed[0], whole[0])
    assert_close(streamed, whole)


@pytest.mark.parametrize('size', SIZES)
def test_over_ranks_is_the_one_rank_gradient(water, size):
    serial = gradient(water)
    for got in run_simulated(lambda comm: gradient(water, comm), size):
        assert_close(got, serial)
