"""The array collectives (`src.Base.utils.parallel.collectives`) on one rank and on simulated ranks.

Gated: the helpers between numpy and device arrays leave numpy input alone; on one rank every collective returns its
argument; on 2-4 simulated ranks `sum` is the rank-ordered sum (the same bits on every rank and as a serial sum in
rank order), `bcast` gives rank 0's array, `allgather` concatenates in rank order; the transport is chosen from the
communicator and the array module, and NCCL is refused for numpy arrays or a simulated group; with cupy's stub NCCL
module (no libnccl) 'auto' falls back to the host transport on every rank and 'nccl' is refused. The NCCL transport
itself needs GPUs and runs only where cupy is installed (its gate is the GPU job of the distributed EOM line).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.utils.parallel.collectives import collectives, get_array_module, to_device, to_host
from src.Base.utils.parallel.simulated_comm import run_simulated


def _piece(rank, n=7):
    return np.random.default_rng(100 + rank).standard_normal(n)


def test_helpers_leave_numpy_alone():
    a = np.arange(5.0)
    assert get_array_module(a) is np
    assert to_host(a) is a
    assert to_host([1, 2]) == [1, 2]
    assert to_device(a) is a


def test_one_rank_is_identity():
    for comm in (None,):
        c = collectives(comm)
        a = np.arange(4.0)
        assert c.rank == 0 and c.size == 1 and c.transport == 'one rank'
        assert c.sum(a) is a and c.bcast(a) is a and c.allgather(a) is a


@pytest.mark.parametrize('size', [2, 3, 4])
def test_simulated_sum_bcast_allgather(size):
    def work(comm):
        c = collectives(comm)
        assert c.transport == 'host'
        r = comm.Get_rank()
        s = _piece(r).copy()
        c.sum(s)
        b = _piece(r).copy()
        c.bcast(b)
        g = c.allgather(_piece(r))
        return s, b, g

    out = run_simulated(work, size)
    serial = _piece(0).copy()
    for r in range(1, size):
        serial = serial + _piece(r)
    for s, b, g in out:
        assert np.array_equal(s, serial)                     # rank-ordered: the same bits
        assert np.array_equal(b, _piece(0))
        assert np.array_equal(g, np.concatenate([_piece(r) for r in range(size)]))


def test_transport_choice_and_refusals():
    def work(comm):
        with pytest.raises(ValueError):
            collectives(comm, transport='nccl')
        with pytest.raises(ValueError):
            collectives(comm, transport='other')
        return collectives(comm, transport='auto').transport

    assert run_simulated(work, 2) == ['host', 'host']


class _TwoRankComm:
    """An mpi4py-like communicator of two ranks seen from one of them (the other's allgather entry given)."""

    def __init__(self, rank, other):
        self.rank, self.other = rank, other

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return 2

    def allgather(self, x):
        return [x, self.other] if self.rank == 0 else [self.other, x]

    def bcast(self, x, root=0):
        raise AssertionError('no broadcast before the transport is decided')


def test_stub_nccl_falls_back_to_the_host_on_every_rank(monkeypatch):
    # cupy without libnccl imports a stub cupy.cuda.nccl (available False, no get_unique_id): 'auto' takes the host
    # transport on every rank, before any rank asks NCCL for an id; 'nccl' is refused
    import types
    stub = types.ModuleType('cupy.cuda.nccl')
    stub.available = False
    cuda = types.ModuleType('cupy.cuda')
    cuda.nccl = stub
    cupy = types.ModuleType('cupy')
    cupy.cuda = cuda
    monkeypatch.setitem(sys.modules, 'cupy', cupy)
    monkeypatch.setitem(sys.modules, 'cupy.cuda', cuda)
    monkeypatch.setitem(sys.modules, 'cupy.cuda.nccl', stub)
    for rank in (0, 1):
        assert collectives(_TwoRankComm(rank, True), xp=cupy).transport == 'host'
        assert collectives(_TwoRankComm(rank, False), xp=cupy).transport == 'host'
        with pytest.raises(ImportError):
            collectives(_TwoRankComm(rank, False), xp=cupy, transport='nccl')


def test_device_arrays_round_trip():
    cupy = pytest.importorskip('cupy')
    a = cupy.arange(3.0)
    assert get_array_module(a) is cupy
    h = to_host(a)
    assert isinstance(h, np.ndarray) and np.array_equal(h, [0.0, 1.0, 2.0])
    assert get_array_module(to_device(h, cupy)) is cupy


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
