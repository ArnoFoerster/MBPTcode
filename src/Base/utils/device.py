"""The device a run's array work goes to: one object built from the run's
Numerics (`numerics.layout.device`, 'cpu' or 'gpu'), which every device
decision reads.

    dev = device_of(numerics)        # refuses 'gpu' without CuPy or a GPU
    a = dev.to_device(host_array)    # dev.xp is numpy or cupy
    s = dev.fixed_order_sum(a)       # a Python float, the same bits every run
    buf = dev.pinned_empty(shape)    # page-locked host memory on a GPU
    dev.to_host(a, out=buf)
    with dev.stage('fold'):          # the device's cached blocks freed at exit
        ...

On 'cpu' every call is the NumPy one and copies nothing: `to_device` and
`to_host` hand the array back, `pinned_empty` is `numpy.empty`, `release`
does nothing. On 'gpu' the arrays are CuPy's on this rank's GPU (one GPU per
rank: the rank's local index among the node's ranks, modulo the GPUs it
sees).

Sums that feed a result are fixed-order (`fixed_order_sum`): blocks of
DEVICE_SUM_BLOCK elements each summed by one matrix-vector product with a
ones vector, the blocks' sums added on the host correctly rounded
(`math.fsum`). A reduction whose order depends on the launch (atomics, a
grid sized by the device) never feeds a result, so one device gives the same
bits run after run and at every rank count.

`identity()` names what rounds the arithmetic: 'cpu' on the host; on a GPU
the device's name, multiprocessor count and compute capability with the CUDA
runtime, cuBLAS and CuPy versions (the BLAS gives the same bits on the same
architecture and multiprocessor count). A test that compares with pins
recorded on the host reads them under that identity (tests/pins.py
`on_device`): a GPU is another BLAS.

`NumPyStandIn` is the part of CuPy this module calls, on NumPy arrays: with
it (`device_of(numerics, backend=NumPyStandIn())`) the 'gpu' branches run on
a host without CUDA, which checks their logic, not the device.
"""
import math
import os

import numpy as np

from src.Base.numerics.constants import DEVICE_SUM_BLOCK
from src.Base.numerics.numerics import numerics_or_default

DEVICES = ('cpu', 'gpu')

#: The environment variables that give a rank its index among its node's
#: ranks, first found first taken.
LOCAL_RANK_VARIABLES = ('SLURM_LOCALID', 'OMPI_COMM_WORLD_LOCAL_RANK',
                        'MPI_LOCALRANKID', 'PMI_LOCAL_RANK')


class DeviceUnavailable(RuntimeError):
    """layout.device 'gpu' where CuPy or a GPU is missing."""


def cupy_module():
    """CuPy where it imports and sees a GPU, else None."""
    try:
        import cupy
    except Exception:                 # not installed, or its CUDA libraries are not
        return None
    try:
        return cupy if cupy.is_available() else None
    except Exception:
        return None


def local_rank():
    """This rank's index among its node's ranks (LOCAL_RANK_VARIABLES), 0
    where none is set."""
    for name in LOCAL_RANK_VARIABLES:
        value = os.environ.get(name)
        if value not in (None, ''):
            return int(value)
    return 0


def device_name(numerics):
    """numerics.layout.device, checked; None reads the default."""
    name = numerics_or_default(numerics).layout.device
    if name not in DEVICES:
        raise ValueError(f'numerics.layout.device={name!r}; expected one of {DEVICES}')
    return name


def device_of(numerics, backend=None):
    """The Device of `numerics` (layout.device; None: the defaults, 'cpu').
    'gpu' takes `backend` (default: CuPy, `cupy_module`) and is refused
    (DeviceUnavailable) where there is none: a run asked to compute on a GPU
    never falls back to the host."""
    name = device_name(numerics)
    if name == 'cpu':
        return Device('cpu', np)
    xp = cupy_module() if backend is None else backend
    if xp is None:
        raise DeviceUnavailable("numerics.layout.device='gpu' needs CuPy and a visible "
                                'GPU; this process has neither (or CuPy cannot reach '
                                'the CUDA libraries)')
    return Device('gpu', xp)


def is_device_array(x):
    """x is a CuPy array (its type is CuPy's), told without importing CuPy."""
    return type(x).__module__.split('.')[0] == 'cupy'


def get_array_module(x):
    """cupy for a CuPy array, numpy for anything else (CuPy imported only for
    a CuPy array)."""
    if is_device_array(x):
        import cupy
        return cupy
    return np


def to_host(x):
    """x as a NumPy array where it is a CuPy array (a copy); anything else
    unchanged."""
    if is_device_array(x):
        return x.get()
    return x


def to_device(x, xp=np):
    """x as an array of the module xp (a copy onto the device for CuPy; a
    NumPy array unchanged for numpy)."""
    return xp.asarray(x)


def free_bytes(xp):
    """The memory the current device of xp (CuPy, or a stand-in) can still
    give, in bytes: its free memory plus the blocks the memory pool caches
    but no array uses. A caller that wants those blocks handed back first
    calls `Device.release` before."""
    pool = getattr(xp, 'get_default_memory_pool', None)
    return xp.cuda.Device().mem_info[0] + (pool().free_bytes() if pool is not None else 0)


def array_module(a):
    """numpy for a NumPy array (or a number), else the array's own module
    (CuPy's, or a stand-in's)."""
    if isinstance(a, (np.ndarray, np.generic, float, int)):
        return np
    import cupy
    return cupy.get_array_module(a)


def host_copy(a):
    """`a` as a NumPy array: itself on the host, a copy from the device."""
    if isinstance(a, (np.ndarray, np.generic, float, int)):
        return np.asarray(a)
    return array_module(a).asnumpy(a)


def fixed_order_sum(a, block=DEVICE_SUM_BLOCK):
    """The sum of every element of `a` (a NumPy or device array) as a float,
    in an order fixed by the array's size alone: whole blocks of `block`
    elements (and the remainder) each summed by one matrix-vector product with
    a ones vector, those partial sums added on the host correctly rounded.
    The same array on the same device gives the same bits every time."""
    xp = array_module(a)
    # contiguous: a strided operand would take another BLAS path
    v = xp.ascontiguousarray(a).reshape(-1)
    n = int(v.size)
    full = n - n % block
    parts = []
    if full:
        parts.append(host_copy(v[:full].reshape(-1, block) @ xp.ones(block)).ravel())
    if n > full:
        parts.append(host_copy(v[full:] @ xp.ones(n - full)).ravel())
    return math.fsum(np.concatenate(parts).tolist()) if parts else 0.0


class Device:
    """Where a run's arrays live (module docstring): `name` 'cpu' or 'gpu',
    `xp` the array module (numpy, or CuPy or its stand-in). Counts the bytes
    it moves (`bytes_up`, `bytes_down`)."""

    def __init__(self, name, xp):
        if name not in DEVICES:
            raise ValueError(f'device {name!r}; expected one of {DEVICES}')
        self.name, self.xp = name, xp
        self.bytes_up = self.bytes_down = 0
        self.index = None
        if name == 'gpu':
            count = int(xp.cuda.runtime.getDeviceCount())
            if count < 1:
                raise DeviceUnavailable("numerics.layout.device='gpu': CuPy sees no GPU")
            self.index = local_rank() % count
            xp.cuda.Device(self.index).use()

    @property
    def on_gpu(self):
        return self.name == 'gpu'

    def __repr__(self):
        return f'Device({self.name!r})' if not self.on_gpu else (
            f'Device({self.name!r}, index={self.index})')

    # ------------------------------------------------------------ copies
    def to_device(self, a):
        """`a` (a host array) on the device; on 'cpu' `a` itself."""
        if not self.on_gpu:
            return a
        a = np.asarray(a)
        self.bytes_up += a.nbytes
        return self.xp.asarray(a)

    def to_host(self, a, out=None):
        """`a` (a device array) on the host, into `out` (a host array of its
        shape, pinned for speed: `pinned_empty`) when given; on 'cpu' `a`
        itself, or copied into `out`."""
        if not self.on_gpu:
            if out is None:
                return a
            np.copyto(out, a)
            return out
        self.bytes_down += int(a.nbytes)
        if out is None:
            return self.xp.asnumpy(a)
        return self.xp.asnumpy(a, out=out)

    def pinned_empty(self, shape, dtype=float):
        """An uninitialized host array, page-locked on a GPU (host <-> device
        copies at several times the pageable rate); `numpy.empty` on 'cpu'."""
        if not self.on_gpu:
            return np.empty(shape, dtype)
        dtype = np.dtype(dtype)
        count = int(np.prod(shape, dtype=np.int64))
        memory = self.xp.cuda.alloc_pinned_memory(max(count, 1) * dtype.itemsize)
        return np.frombuffer(memory, dtype, count).reshape(shape)

    # ------------------------------------------------------------- reductions
    def fixed_order_sum(self, a):
        """`fixed_order_sum(a)`, the module's."""
        return fixed_order_sum(a)

    # ------------------------------------------------------------- memory
    def synchronize(self):
        """Wait for the device's queued work (nothing on 'cpu')."""
        if self.on_gpu:
            self.xp.cuda.Device(self.index).synchronize()

    def release(self):
        """Hand the blocks the device's memory pools cache back to the driver
        (device and pinned host memory); nothing on 'cpu'. Arrays still
        referenced keep their memory."""
        if self.on_gpu:
            self.synchronize()
            self.xp.get_default_memory_pool().free_all_blocks()
            self.xp.get_default_pinned_memory_pool().free_all_blocks()

    def stage(self, label=None):
        """A context in which one stage runs; its cached device blocks are
        released (`release`) when it ends, by error or not. `label` names the
        stage for a reader."""
        return _Stage(self, label)

    # ------------------------------------------------------------- identity
    def identity(self):
        """What rounds this device's arithmetic (module docstring)."""
        if not self.on_gpu:
            return 'cpu'
        xp = self.xp
        props = xp.cuda.runtime.getDeviceProperties(self.index)
        name = props['name']
        name = name.decode() if isinstance(name, bytes) else str(name)
        parts = [f'{name}, {props["multiProcessorCount"]} multiprocessors, compute '
                 f'{props["major"]}.{props["minor"]}',
                 f'CUDA runtime {xp.cuda.runtime.runtimeGetVersion()}',
                 f'cuBLAS {_cublas_version(xp)}',
                 f'CuPy {getattr(xp, "__version__", "unknown")}']
        return '; '.join(parts)


def _cublas_version(xp):
    """The cuBLAS version CuPy calls, or 'unknown'."""
    try:
        from cupy_backends.cuda.libs import cublas
        return str(cublas.getVersion(xp.cuda.device.get_cublas_handle()))
    except Exception:
        return getattr(xp, 'cublas_version', 'unknown')


class _Stage:
    def __init__(self, device, label):
        self.device, self.label = device, label

    def __enter__(self):
        return self.device

    def __exit__(self, *exc):
        self.device.release()
        return False


# ----------------------------------------------------------------------
# the stand-in
# ----------------------------------------------------------------------

class _Pool:
    """A memory pool's free_all_blocks, counted."""

    def __init__(self):
        self.freed = 0

    def free_all_blocks(self):
        self.freed += 1

    @staticmethod
    def free_bytes():
        """No cached blocks: the stand-in keeps none."""
        return 0


class _Runtime:
    def __init__(self, count):
        self.count = count

    def getDeviceCount(self):
        return self.count

    @staticmethod
    def getDeviceProperties(index):
        return {'name': b'NumPy stand-in', 'multiProcessorCount': 1,
                'major': 0, 'minor': 0}

    @staticmethod
    def runtimeGetVersion():
        return 0


class _CudaDevice:
    def __init__(self, cuda, index=0):
        self.cuda, self.index = cuda, index

    def use(self):
        self.cuda.current = self.index

    @property
    def mem_info(self):
        """(free, total) bytes, the runtime's memGetInfo (a test sets it)."""
        return self.cuda.runtime.memGetInfo()

    def synchronize(self):
        self.cuda.synchronized += 1


class _Cuda:
    def __init__(self, count):
        self.runtime = _Runtime(count)
        self.current = None
        self.synchronized = 0
        self.pinned_bytes = 0

    def Device(self, index=0):
        return _CudaDevice(self, index)

    def alloc_pinned_memory(self, nbytes):
        self.pinned_bytes += nbytes
        return bytearray(nbytes)


class NumPyStandIn:
    """The part of CuPy this module calls, on NumPy arrays (module
    docstring); `count` GPUs it claims to see. Its pools count their
    releases, its runtime the synchronizations and pinned bytes."""

    __version__ = 'stand-in'
    cublas_version = 'stand-in'

    def __init__(self, count=1):
        self.cuda = _Cuda(count)
        self._pool, self._pinned = _Pool(), _Pool()

    @staticmethod
    def asarray(a):
        return np.array(a, copy=True)

    @staticmethod
    def asnumpy(a, out=None):
        if out is None:
            return np.array(a, copy=True)
        np.copyto(out, a)
        return out

    @staticmethod
    def ones(n):
        return np.ones(n)

    def get_default_memory_pool(self):
        return self._pool

    def get_default_pinned_memory_pool(self):
        return self._pinned
