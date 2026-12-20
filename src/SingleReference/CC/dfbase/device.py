"""Device placement of the DF coupled-cluster models (CC2, CCSD, CC3 and MLCC), set by Numerics cc3.device and
cc3.device_doubles: the array module of a run and the copies of its DF Hamiltonians, doubles and accumulators
between the host and a CUDA device.

Besides the CC3 triples passes, the CCSD-form term lists (CCSD ground-state residuals, the rows of the CC3 and EOM-CCSD
products and their left actions; dfbase.space.DFSpace.evaluate) run on the device: their DF factors and amplitudes are
copied in once per amplitude set, the trial vectors per evaluation, and the result comes back. In a CC3 product
the triples pass runs in a worker thread beside the rows (dfbase.space.concurrently). Several ranks may share one
device (CUDA MPS): the T3 cache budget is split between them (device_sharing).

On 'gpu' a triples pass copies its inputs to the device once (the DF factors of each Hamiltonian when a kernel first
asks for a spin block of them, the Fock blocks, the doubles and the rank-one factors of a derivative Hamiltonian), the
kernels run their GEMMs and element-wise work on the device (cuBLAS, CuPy), and the accumulators come back to the
host once per pass, before the MPI reduction. cuBLAS sums in another order than the host BLAS, so the images agree
with the CPU path to rounding, not bitwise; the moments of the triples correction are still summed per triple in
triple order on the host, so their bits do not depend on the rank count.
"""
import os
import platform
import weakref
from collections import OrderedDict

import numpy as np

from src.Base.numerics.constants import (CC2_TILE_ELEMENTS, EE_CC3_CC2_DEVICE_FRACTION, EE_CC3_CCSD_DEVICE_FRACTION,
                                         EE_CC3_CCSD_KERNEL_DOUBLES, EE_CC3_CCSD_KERNEL_FACTORS,
                                         EE_CC3_CCSD_KERNEL_MARGIN, EE_CC3_CCSD_KERNEL_PAIRS,
                                         EE_CC3_DEVICE_DOUBLES_COUNT,
                                         EE_CC3_DEVICE_DOUBLES_FRACTION,
                                         EE_CC3_HOST_DOUBLES_CACHE_FRACTION, EE_CC3_T3_DEVICE_CACHE_FRACTION,
                                         EE_CC3_T3_FREE_FRACTION)
from src.SingleReference.CC.dfbase.hamiltonian import DFHamiltonian

try:
    import cupy as cp
except ImportError:  # optional: only cc3.device='gpu' needs it
    cp = None

DEVICES = ('cpu', 'gpu')
DOUBLES = ('auto', 'device', 'host')


class _DevicePairs(dict):
    """The factor pairs {spin: [(left, right)]} of a DF Hamiltonian, each spin block copied to the device when a
    kernel first reads it (a singlet pass never reads the same-spin blocks)."""

    def __init__(self, pairs, xp, memo):
        super().__init__()
        self.host, self.xp, self.memo = pairs, xp, memo

    def __getitem__(self, spin):
        if not dict.__contains__(self, spin):
            dict.__setitem__(self, spin, on_device(self.host[spin], self.xp, self.memo))
        return dict.__getitem__(self, spin)

    def __contains__(self, spin):
        return spin in self.host

    def keys(self):
        return self.host.keys()


def array_module(device):
    """numpy for 'cpu', cupy for 'gpu'; 'gpu' is refused when CuPy cannot be imported or no CUDA device is visible."""
    if device not in DEVICES:
        raise ValueError(f'cc3.device={device!r}; expected one of {DEVICES}')
    if device == 'cpu':
        return np
    if cp is None:
        raise ImportError("cc3.device='gpu' needs CuPy, which is not importable")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        count = 0
    if count == 0:
        raise RuntimeError("cc3.device='gpu' needs a CUDA device, and none is visible")
    return cp


def on_device(obj, xp, memo=None, keep_doubles=False):
    """obj with its numpy arrays on xp's device: arrays, DF Hamiltonians (their factor pairs on first use), and dicts,
    lists and tuples of them; an object met twice (the same Hamiltonian in several roles, the same factor in several
    spin blocks) becomes one device object. The identity for numpy. keep_doubles: arrays with four axes (the doubles)
    stay on the host (their layouts become HostDoubles)."""
    if xp is np:
        return obj
    memo = {} if memo is None else memo
    if keep_doubles and isinstance(obj, np.ndarray) and obj.ndim == 4:
        return obj
    if isinstance(obj, dict):
        return {k: on_device(v, xp, memo, keep_doubles) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(on_device(v, xp, memo, keep_doubles) for v in obj)
    if isinstance(obj, DFHamiltonian):
        # the memo holds the device Hamiltonian weakly: its pairs hold the memo (their blocks are copied on first read),
        # so a strong entry would make a cycle (memo -> device H -> pairs -> memo) that keeps the device copy until the
        # cyclic collector runs; made again when asked after its last user dropped it (its arrays are in the memo)
        entry = memo.get(id(obj))
        out = None if entry is None else entry[1]()
        if out is None:
            out = _device_hamiltonian(obj, xp, memo)
            memo[id(obj)] = (obj, weakref.ref(out))
        return out
    if isinstance(obj, np.ndarray):
        key = id(obj)
        if key not in memo:
            # the host object is kept with its copy so that its id stays unique while the memo lives
            memo[key] = (obj, xp.asarray(obj))
        return memo[key][1]
    return obj


def to_host(x):
    """A device array as a numpy array; anything else unchanged (a numpy array is returned as is)."""
    if cp is not None and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return x


def module_of(x):
    """The array module of x: cupy for a device array, else numpy."""
    if cp is not None and isinstance(x, cp.ndarray):
        return cp
    return np


def device_identity():
    """This process's current CUDA device as a record entry: {'device' (the CuPy id), 'name', 'pci_bus_id',
    'cuda_visible_devices'}, so a run with one device per rank can show that its ranks hold separate devices."""
    if cp is None:
        raise ImportError('device_identity needs CuPy, which is not importable')
    dev = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(dev.id)['name']
    return dict(device=int(dev.id), name=name.decode() if isinstance(name, bytes) else str(name),
                pci_bus_id=cp.cuda.runtime.deviceGetPCIBusId(dev.id),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def device_sharing(comm):
    """The number of ranks of comm, this one included, on this rank's device (the same host and PCI bus id): several
    ranks on one device (CUDA MPS) split its memory; 1 without a communicator. A collective on comm."""
    if comm is None or comm.Get_size() == 1:
        return 1
    bus = getattr(cp.cuda.runtime, 'deviceGetPCIBusId', None)
    me = (platform.node(), bus(cp.cuda.Device().id) if bus is not None else None)
    return sum(x == me for x in comm.allgather(me))


def t3_cache_gb(xp):
    """The T3 cache budget on xp's device, GB: EE_CC3_T3_DEVICE_CACHE_FRACTION of the device memory (the triples past
    it are rebuilt, which costs less than copying them in from the host)."""
    return EE_CC3_T3_DEVICE_CACHE_FRACTION * xp.cuda.Device().mem_info[1] / 1e9


def t3_cache_budget_gb(xp, sharing=1):
    """The T3 cache budget on xp's device when its first batch is stored, GB: t3_cache_gb, and at most
    EE_CC3_T3_FREE_FRACTION of the memory free then (on the device plus CuPy's pool), split between the ranks sharing
    the device (the pass that stores it holds its own arrays at that point, so the cache leaves room for them)."""
    return min(t3_cache_gb(xp), EE_CC3_T3_FREE_FRACTION * free_bytes(xp) / 1e9) / sharing


def cc2_placement(xp, naux, n, no, wanted=True, sharing=1):
    """Where the CC2 products and the T1 dressing run: (xp for them, whether the DF factors b and the dressed factors
    bh stay on the device across the Jacobian products, the decision as a log line).

    The device (xp not numpy, wanted: Numerics cc3.cc2_on_device) takes them while their arrays, 8 B x [naux nv^2 (the
    dressed vir-vir factors) + (nv no)^2 (M_s) + 6 naux n^2 (the dressing's factors and temporaries) + 6 CC2 tiles],
    stay below EE_CC3_CC2_DEVICE_FRACTION of the device memory (shared between the ranks on it). The two factor
    arrays (b and bh, 2 x 8 B naux n^2) stay resident when they fit, with that model and the T3 cache budget, in
    EE_CC3_CC2_DEVICE_FRACTION of the memory the device can give (free_bytes) shared between the ranks; otherwise
    differentiated copies them in at every product."""
    if xp is np or not wanted:
        return np, False, 'CC2 on the host' + ('' if xp is np else ' (cc3.cc2_on_device off)')
    nv = n - no
    need = 8.0 * (naux * nv ** 2 + (nv * no) ** 2 + 6 * naux * n ** 2 + 6 * CC2_TILE_ELEMENTS)
    # of the device's memory, and of what it can give now (free outside CuPy's pool too: another process, a ballast)
    room = EE_CC3_CC2_DEVICE_FRACTION * min(device_bytes(xp), free_bytes(xp)) / sharing
    if need > room:
        return np, False, f'CC2 on the host: modelled {need / 1e9:.1f} GB against {room / 1e9:.1f} GB on the device'
    factors = 2 * 8.0 * naux * n ** 2
    free_room = EE_CC3_CC2_DEVICE_FRACTION * free_bytes(xp) / sharing
    resident = need + factors + t3_cache_gb(xp) * 1e9 / sharing <= free_room
    return xp, resident, (f'CC2 on the device, factors {"resident" if resident else "copied at every product"}: '
                          f'modelled {need / 1e9:.1f} GB + {factors / 1e9:.1f} GB of factors against {room / 1e9:.1f} GB '
                          f'({free_room / 1e9:.1f} GB free)')


def ccsd_device_bytes(no, nv, naux):
    """The modelled device bytes of an RI-CCSD kernel (ccsd.kernel.CCSDKernel) besides the intermediates it keeps for
    its groups of terms: EE_CC3_CCSD_KERNEL_MARGIN x 8 B x [EE_CC3_CCSD_KERNEL_DOUBLES o^2 nv^2 (T2 and its same-spin
    block, the H^ blocks and combined blocks it keeps, the temporaries of one product) + EE_CC3_CCSD_KERNEL_FACTORS
    naux n^2 (the dressed factors and their copies) + EE_CC3_CCSD_KERNEL_PAIRS naux o nv (its X.T2 contractions)]."""
    n = no + nv
    return EE_CC3_CCSD_KERNEL_MARGIN * 8.0 * (EE_CC3_CCSD_KERNEL_DOUBLES * (no * nv) ** 2
                                              + EE_CC3_CCSD_KERNEL_FACTORS * naux * n ** 2
                                              + EE_CC3_CCSD_KERNEL_PAIRS * naux * no * nv)


def ccsd_keep_bytes(no, nv, naux, xp, sharing=1):
    """The bytes an RI-CCSD kernel made now on xp's device may keep its intermediates in: EE_CC3_CCSD_DEVICE_FRACTION
    of what the device can still give (free_bytes), split between the ranks sharing it, less the kernel's own arrays
    (ccsd_device_bytes), at most EE_CC3_CC2_DEVICE_FRACTION of what the device can give; never below 0."""
    free = free_bytes(xp) / sharing
    return max(0.0, min(EE_CC3_CC2_DEVICE_FRACTION * free,
                        EE_CC3_CCSD_DEVICE_FRACTION * free - ccsd_device_bytes(no, nv, naux)))


def release_pool(xp):
    """Hand the blocks CuPy's pool keeps but no array uses back to the device (between stages: a stage's high-water
    mark is not kept for the next one); nothing on the host path."""
    pool = getattr(xp, 'get_default_memory_pool', None) if xp is not np else None
    if pool is not None:
        pool().free_all_blocks()


class DeviceWatch:
    """Logs the device memory at a labelled point when the pool's reserved bytes passed the last logged value by
    `step` GB (always with force): CuPy's pool in use (live arrays) and reserved, the device's free memory. Nothing on
    the host path. For a run that needs to say which stage holds the device."""

    def __init__(self, xp, step=2.0):
        self.xp, self.step, self.top = xp, step * 1e9, 0.0

    def __call__(self, label, log, force=False):
        pool = getattr(self.xp, 'get_default_memory_pool', None) if self.xp is not np else None
        if pool is None or log is None:
            return
        held = pool().total_bytes()
        if force or held >= self.top + self.step:
            self.top = max(self.top, held)
            log(f'device {label}: pool in use {pool().used_bytes() / 1e9:.1f} GB, reserved {held / 1e9:.1f} GB, '
                f'free {self.xp.cuda.Device().mem_info[0] / 1e9:.1f} GB')


def release_pinned(xp):
    """Hand the page-locked host blocks CuPy's pinned pool keeps but no array uses back to the system (the host
    doubles layouts of a finished triples pass: the pool would keep their bytes in the job's host memory)."""
    pool = getattr(xp, 'get_default_pinned_memory_pool', None) if xp is not np else None
    if pool is not None:
        pool().free_all_blocks()


def _device_hamiltonian(ham, xp, memo):
    out = DFHamiltonian(on_device(ham.f, xp, memo), {}, ham.no, ham.parity)
    out.pairs = _DevicePairs(ham.pairs, xp, memo)
    out.rank_one = on_device(ham.rank_one, xp, memo)
    return out


def host_doubles(device_doubles, no, nv, xp, count=EE_CC3_DEVICE_DOUBLES_COUNT):
    """True when a triples pass on xp's device keeps its doubles in host memory: cc3.device_doubles 'host', or
    'auto' with `count` doubles-sized arrays (o^2 nv^2; EE_CC3_DEVICE_DOUBLES_COUNT for a correction pass,
    EE_CC3_IMAGE_DOUBLES_COUNT for an image pass) above EE_CC3_DEVICE_DOUBLES_FRACTION of the device memory; never
    on the host path."""
    if device_doubles not in DOUBLES:
        raise ValueError(f'cc3.device_doubles={device_doubles!r}; expected one of {DOUBLES}')
    if xp is np or device_doubles == 'device':
        return False
    if device_doubles == 'host':
        return True
    need = count * 8.0 * no ** 2 * nv ** 2
    return need > EE_CC3_DEVICE_DOUBLES_FRACTION * device_bytes(xp)


def device_bytes(xp):
    """The total memory of the current device, in bytes."""
    return xp.cuda.Device().mem_info[1]


def free_bytes(xp):
    """The memory the current device can still give, in bytes: its free memory plus the blocks CuPy's memory pool
    holds unused."""
    pool = getattr(xp, 'get_default_memory_pool', None)
    return xp.cuda.Device().mem_info[0] + (pool().free_bytes() if pool is not None else 0)


class SliceCache:
    """Device copies of HostDoubles slices for one pass, least recently used dropped once their bytes pass budget;
    copied counts the bytes sent to the device, SliceCache.last_copied those of the latest one made (for timing
    tools). The cache holds its owners weakly (an owner's slices go when it does), so the layouts that read through
    it and the cache form no reference cycle: its device copies go when the pass drops its layouts, without the
    cyclic collector. Without a budget it is set at the first read (when the pass's setup holds its arrays):
    EE_CC3_HOST_DOUBLES_CACHE_FRACTION of the device memory, at most half of what is free then (free on the device
    plus CuPy's pool)."""

    last_copied = 0

    def __init__(self, xp, budget=None):
        SliceCache.last_copied = 0
        self.xp = xp
        self.budget = budget
        self.items, self.used, self.copied, self._owners = OrderedDict(), 0, 0, set()

    def get(self, owner, key):
        k = (id(owner), key)
        if k in self.items:
            self.items.move_to_end(k)
            return self.items[k]
        if self.budget is None:
            self.budget = min(EE_CC3_HOST_DOUBLES_CACHE_FRACTION * device_bytes(self.xp), 0.5 * free_bytes(self.xp))
        if id(owner) not in self._owners:
            # an owner's id may be reused once it is gone: its slices go with it
            self._owners.add(id(owner))
            weakref.finalize(owner, self._forget, id(owner))
        x = self.xp.asarray(owner.fetch(key))
        self.items[k] = x
        self.used += x.nbytes
        self.copied += x.nbytes
        SliceCache.last_copied = self.copied
        while self.used > self.budget and len(self.items) > 1:
            _, old = self.items.popitem(last=False)
            self.used -= old.nbytes
        return x

    def _forget(self, owner_id):
        self._owners.discard(owner_id)
        for k in [k for k in self.items if k[0] == owner_id]:
            self.used -= self.items.pop(k).nbytes


class HostDoubles:
    """A doubles layout in (page-locked) host memory whose [p] and [p, q] slices a kernel reads on the device: x[p]
    and x[p, q] are the device copies of those slices (from the pass's SliceCache), shape and dtype the layout's."""

    def __init__(self, host, cache):
        self.host, self.cache = host, cache
        self.shape, self.dtype, self.ndim = host.shape, host.dtype, host.ndim

    def __getitem__(self, key):
        if isinstance(key, tuple):
            key = tuple(int(k) for k in key)
        else:
            key = int(key)
        return self.cache.get(self, key)

    def fetch(self, key):
        return self.host[key]


class HostPairs(HostDoubles):
    """The [p, q] slices of a HostDoubles layout [p](a, b, q) as the layout [p, q](a, b), cut out of it on the host
    per read (no second copy of the doubles in host memory; the same values as the contiguous [p, q](a, b) layout)."""

    def __init__(self, parent):
        self.parent, self.cache, self.host = parent, parent.cache, None
        p, a, b, q = parent.shape
        self.shape, self.dtype, self.ndim = (p, q, a, b), parent.dtype, 4

    def fetch(self, key):
        if not (isinstance(key, tuple) and len(key) == 2):
            raise IndexError('HostPairs reads [p, q] slices only')
        return np.ascontiguousarray(self.parent.host[key[0]][:, :, key[1]])


def host_layout(x, axes, cache):
    """x (host) transposed to axes as a contiguous HostDoubles in page-locked memory when CuPy is the cache's module
    (pageable memory otherwise); the same values as contiguous(x.transpose(axes))."""
    shape = tuple(x.shape[a] for a in axes)
    if getattr(cache.xp, '__name__', '') == 'cupy':
        import cupyx
        out = cupyx.empty_pinned(shape, dtype=x.dtype)
    else:
        out = np.empty(shape, dtype=x.dtype)
    np.copyto(out, x.transpose(axes))
    return HostDoubles(out, cache)
