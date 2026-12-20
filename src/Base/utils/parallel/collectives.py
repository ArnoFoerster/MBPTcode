"""Array collectives for solvers whose arrays may live on a GPU: one small surface (rank, size, `sum`, `bcast`,
`allgather`) with the transport chosen once, from the communicator and the array module.

* one rank (no communicator, or a communicator of size 1): every collective returns its argument;
* host transport: an mpi4py communicator or a `SimulatedComm` (tests). The sum goes through `mpi_grid.reduce_sum`
  (rank-ordered, the same bits on every rank, for the simulated group); device arrays are copied to the host and back;
* NCCL transport: device arrays (cupy) reduced and gathered by NCCL among the ranks of a node, nothing crossing PCIe.
  Chosen when the array module is cupy and cupy has NCCL on every rank (cupy without libnccl imports a stub
  cupy.cuda.nccl with available False); the host transport otherwise, decided by all ranks together.

The array module is the caller's, an xp=numpy|cupy keyword, numpy by default; `get_array_module`, `to_host` and
`to_device` are the helpers between the two. Nothing here imports cupy, mpi4py
or NCCL at module import; each transport imports what it needs when it is made. A collective is entered by every
rank, the same number of times and in the same order, as under MPI.
"""
import numpy as np

from src.Base.utils.parallel.mpi_grid import reduce_sum
from src.Base.utils.parallel.simulated_comm import SimulatedComm


def get_array_module(x):
    """cupy for a cupy array, numpy for anything else (without importing cupy when it is not loaded)."""
    mod = type(x).__module__
    if mod.startswith('cupy'):
        import cupy
        return cupy
    return np


def to_host(x):
    """numpy copy of a device (cupy) array; any other input is returned unchanged."""
    if type(x).__module__.startswith('cupy'):
        return x.get()
    return x


def to_device(x, xp=np):
    """x as an array of module xp (a copy onto the device for cupy; numpy input unchanged for numpy)."""
    return xp.asarray(x)


class _OneRank:
    rank, size, transport = 0, 1, 'one rank'

    def __init__(self, xp):
        self.xp = xp

    def sum(self, a):
        return a

    def bcast(self, a):
        return a

    def allgather(self, local):
        return local


class _HostTransport:
    """mpi4py communicator or SimulatedComm; arrays of `xp` staged through host memory."""

    transport = 'host'

    def __init__(self, comm, xp):
        self.comm, self.xp = comm, xp
        self.rank, self.size = comm.Get_rank(), comm.Get_size()

    def _back(self, a, h):
        if isinstance(a, np.ndarray):
            if h is not a:
                a[...] = h
        else:
            a[...] = self.xp.asarray(h)
        return a

    def sum(self, a):
        """a <- sum over the ranks of a, in place (contiguous float64)."""
        h = np.ascontiguousarray(to_host(a), dtype=np.float64)
        reduce_sum(h, self.comm)
        return self._back(a, h)

    def bcast(self, a):
        """a <- rank 0's a, in place."""
        h = np.ascontiguousarray(to_host(a), dtype=np.float64)
        if isinstance(self.comm, SimulatedComm):
            self.comm.bcast_into(h, root=0)
        else:
            self.comm.Bcast(h, root=0)
        return self._back(a, h)

    def allgather(self, local):
        """Concatenation over the ranks, in rank order, of equal-length local pieces; an array of `xp`."""
        h = np.ascontiguousarray(to_host(local), dtype=np.float64).ravel()
        full = np.empty(h.size * self.size)
        if isinstance(self.comm, SimulatedComm):
            full[self.rank * h.size:(self.rank + 1) * h.size] = h
            self.comm.allgather_blocks(full, [(r * h.size, (r + 1) * h.size) for r in range(self.size)])
        else:
            self.comm.Allgather(h, full)
        return full if self.xp is np else self.xp.asarray(full)


class _NCCLTransport:
    """Device arrays (cupy) among the ranks of an mpi4py communicator, one GPU per rank."""

    transport = 'nccl'

    def __init__(self, comm, xp):
        from cupy.cuda import nccl
        uid = nccl.get_unique_id() if comm.Get_rank() == 0 else None
        uid = comm.bcast(uid, root=0)
        self.nccl, self.xp = nccl, xp
        self.rank, self.size = comm.Get_rank(), comm.Get_size()
        self.nc = nccl.NcclCommunicator(self.size, uid, self.rank)

    def _run(self, fn):
        stream = self.xp.cuda.get_current_stream()
        fn(stream.ptr)
        stream.synchronize()

    def _check(self, a):
        if not (a.flags.c_contiguous and a.dtype == np.float64):
            raise TypeError(f'NCCL collectives move contiguous float64 device arrays, not {a.dtype}')

    def sum(self, a):
        self._check(a)
        self._run(lambda s: self.nc.allReduce(a.data.ptr, a.data.ptr, a.size, self.nccl.NCCL_FLOAT64,
                                              self.nccl.NCCL_SUM, s))
        return a

    def bcast(self, a):
        self._check(a)
        self._run(lambda s: self.nc.bcast(a.data.ptr, a.data.ptr, a.size, self.nccl.NCCL_FLOAT64, 0, s))
        return a

    def allgather(self, local):
        local = self.xp.ascontiguousarray(local, dtype=np.float64).ravel()
        full = self.xp.empty(local.size * self.size)
        self._run(lambda s: self.nc.allGather(local.data.ptr, full.data.ptr, local.size, self.nccl.NCCL_FLOAT64, s))
        return full


def _nccl_usable():
    """Whether cupy's NCCL binding works in this process: cupy.cuda.nccl imports and is not the stub that cupy
    installs without libnccl (available False, no get_unique_id)."""
    try:
        from cupy.cuda import nccl
    except ImportError:
        return False
    return bool(getattr(nccl, 'available', True)) and hasattr(nccl, 'get_unique_id')


def collectives(comm=None, xp=np, transport='auto'):
    """The collectives of `comm` for arrays of module `xp`.

    transport: 'auto' (NCCL for a cupy `xp` on a real communicator when cupy has NCCL, host otherwise), 'host' or
    'nccl' (refused when not possible). The returned object has rank, size, xp, transport, sum(a), bcast(a) and
    allgather(local)."""
    if transport not in ('auto', 'host', 'nccl'):
        raise ValueError(f"transport must be 'auto', 'host' or 'nccl', not {transport!r}")
    if comm is None or comm.Get_size() == 1:
        return _OneRank(xp)
    device = xp is not np
    if transport == 'nccl' or (transport == 'auto' and device and not isinstance(comm, SimulatedComm)):
        if not device or isinstance(comm, SimulatedComm):
            raise ValueError('NCCL collectives need cupy arrays and an MPI communicator')
        # every rank decides before rank 0 asks NCCL for the id (one rank failing there leaves the others in bcast)
        if all(comm.allgather(_nccl_usable())):
            return _NCCLTransport(comm, xp)
        if transport == 'nccl':
            raise ImportError('NCCL collectives: cupy has no usable NCCL on every rank (libnccl not loadable)')
    return _HostTransport(comm, xp)
