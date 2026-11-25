"""`threads.interleaved_memory` deals pages over the memory nodes, gives the
thread its own memory policy back, and moves no bits.

The X2C operator runs its dense eigensolve on one rank with its pages
interleaved over the node's memory nodes (`mpi_grid.on_root_with_node_cpus`);
where pages lie moves no arithmetic. Pinned here: inside, the thread's policy
is interleave over every node the process may use (where it may use more than
one); a thread started inside inherits it; on exit, by return or by raise, the
thread has its own policy back, including one that was not the default; where
the kernel has no memory policies (macOS) it is a no-op; and the X2C operator
of a small molecule is the same bits inside as outside.
"""
import os
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np                                                     # noqa: E402
import pytest                                                          # noqa: E402
from pyscf import gto                                                  # noqa: E402

from src.Base.pyscf.x2c_spin_orbit import _x2c_build                   # noqa: E402
from src.Base.utils.parallel import threads                            # noqa: E402
from src.Base.utils.parallel.threads import (interleaved_memory,       # noqa: E402
                                             memory_policy)

POLICIES = memory_policy() is not None
NODES = threads._allowed_memory_nodes()

#: The kernel's mode that prefers one node.
MPOL_PREFERRED = 1


def test_never_raises_and_leaves_the_policy():
    before = memory_policy()
    with interleaved_memory():
        pass
    assert memory_policy() == before


@pytest.mark.skipif(not POLICIES or len(NODES) < 2,
                    reason='no memory policies, or one memory node')
def test_inside_is_interleave_over_every_node():
    before = memory_policy()
    seen = {}

    def worker():
        seen['policy'] = memory_policy()

    with interleaved_memory():
        assert memory_policy() == (threads._MPOL_INTERLEAVE, frozenset(NODES))
        t = threading.Thread(target=worker)
        t.start()
        t.join()
    assert seen['policy'] == (threads._MPOL_INTERLEAVE, frozenset(NODES))
    assert memory_policy() == before


@pytest.mark.skipif(not POLICIES, reason='no memory policies on this OS')
def test_a_policy_of_its_own_comes_back_after_a_raise():
    default = memory_policy()
    one = frozenset({min(NODES)}) if NODES else frozenset({0})
    assert threads._set_memory_policy(MPOL_PREFERRED, one)
    try:
        own = memory_policy()
        assert own == (MPOL_PREFERRED, one)
        with pytest.raises(RuntimeError):
            with interleaved_memory():
                raise RuntimeError('inside')
        assert memory_policy() == own
    finally:
        assert threads._set_memory_policy(*default)
    assert memory_policy() == default


def test_x2c_operator_keeps_its_bits():
    mol = gto.M(atom='H 0 0 0; Cl 0 0 1.27', basis='cc-pvdz', verbose=0)
    plain = _x2c_build(mol)
    with interleaved_memory():
        dealt = _x2c_build(mol)
    assert np.abs(plain).max() > 0
    assert np.array_equal(plain, dealt)
