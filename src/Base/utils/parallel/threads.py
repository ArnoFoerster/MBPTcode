"""Which thread pool owns a stage: pyscf's OpenMP or the BLAS library's.

The two pools spin against each other, and on sixteen cores the split is an
order of magnitude either way: the SCF costs 117.5 s with both pools at sixteen
threads and 9.4 s with BLAS held at one (`get_veff` 10.38 -> 0.63 s, the DF K
1.90 -> 0.04 s), while a 4000^2 GEMM goes the other direction, 0.24 s at sixteen
BLAS threads against 3.36 s at one. So neither one environment setting nor one
thread count serves a whole run, and the choice is per stage: wrap the kernels
whose work is pyscf's own OpenMP -- K, v_xc, the numint grid pass, the libcint
integral passes -- in `blas_single_threaded`, and never the GEMM-dominated ones
(chi0, Sigma, the BSE block action, the Gram and Cholesky of the ISDF fit),
which need every core inside BLAS.

A wrapped region may still hold GEMM-bound stages: the distributed ISDF-K SCF
runs inside the SCF's wrap, and its row fit, its interaction's rows
Z = (M^T V) M and its K builds are numpy GEMMs -- at one thread the fit alone
costs a sixteen-core node three times its wall (98 s against 31.5 s at
pentacene/cc-pVTZ). `blas_full_pool` gives such a stage back the count the
innermost enclosing `blas_single_threaded` found on entry, and leaves the pool
alone where no wrap took one, so the stage runs on one count inside the SCF
and outside it, the count a one-rank reference ran on. A libcint or pyscf pass
nested inside it takes `blas_single_threaded` again and drops to one.

The gain is a contention effect, so it needs cores to appear, and below
`BLAS_WRAP_MIN_THREADS` there are too few to contend over: the wrap buys
nothing and costs its entry, 1-2 ms of rescanning the loaded pools. So the
threshold is IN the context manager rather than at each call site, and every
caller is free to wrap unconditionally.

What that gate protects is bitwise reproducibility on a workstation. Two threads
dropped to one re-associates the sums BLAS itself makes, which is invisible in
an energy and not invisible to a record compared with `==`: wrapping the SCF of
a quasiparticle route audit at two threads moved its `xc_correction_eV` by
1e-16 and failed six of the thirteen checks of the frozen record it is compared
against. Below the threshold nothing is limited and those gates hold.
`min_threads=1` exercises the mechanics where the ambient count is smaller.

The count is PROCESS-global, not thread-local, so only the main thread may move
it: a worker thread entering the wrap would re-associate a GEMM running on a
neighbouring thread mid-flight. That is not hypothetical -- a simulated-rank
test runs every rank in its own thread of one process, and wrapping the static
exchange build unconditionally scattered the excited-state chain's force by
1.3e-08 Ha/Bohr, past the 1e-08 ISDF reproducibility floor it is gated at. Off
the main thread the wrap is therefore a no-op, which costs a real MPI rank
nothing: ranks are processes and each calls this from its own main thread.

A THIRD POOL: numpy's element-wise work. A ufunc runs on the thread that
calls it, so an element-wise stage between the libcint and the BLAS calls --
the ISDF fit's test co-densities, a shell block of them gigabytes on a
large chromophore dimer -- runs on one core whatever OMP_NUM_THREADS says, and
more ranks are the only thing that divides it. `row_map` cuts such a stage's
rows over Python threads (numpy releases the GIL inside its loops), as many
as the process's OpenMP pool (`openmp_threads`). Every element is still made
by the one sequence of operations the unsplit call applies to it, and a
maximum is exact in any order, so the result is the same bits at every count.
It moves no library's thread count, so any thread may call it.

threadpoolctl is a SOFT dependency. Absent, `blas_single_threaded` and
`blas_full_pool` are no-ops, `blas_threads` returns None and `openmp_threads`
1: the process keeps whatever its environment set and every result is
unchanged, since thread counts move only the summation order inside BLAS,
never the arithmetic pyscf does.
"""
import contextlib
import contextvars
import ctypes
import os
import platform
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

from src.Base.numerics.constants import BLAS_WRAP_MIN_THREADS

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:                      # soft dependency: every routine no-ops
    threadpool_info = None
    threadpool_limits = None
try:
    from threadpoolctl import ThreadpoolController
except ImportError:                      # threadpoolctl < 3: scan on every call
    ThreadpoolController = None


#: Per thread, the BLAS count each enclosing `blas_single_threaded` found on
#: entry, innermost last: what `blas_full_pool` gives back. Only a thread
#: that owns the pool (`pool_is_ours`) ever fills it.
_TAKEN = threading.local()

#: Per process, the threadpoolctl controller of the libraries it has loaded
#: (`_controller`). Finding them is a dl_iterate_phdr walk with a Python
#: callback per shared object, about 1.7 ms on a cluster rank and two of them
#: per `blas_full_pool` (the limit and the count read back): the SCF's driver
#: wraps entered it 824 times in one CzBN1 force, 2.8 s on every rank. The
#: controller reads and sets the counts live, so only the list of libraries is
#: kept, and it is found again at every outermost `blas_single_threaded`,
#: which is where a stage begins.
_CONTROLLERS = {}

#: The process's executors (`pool`), one per (process, purpose, thread count),
#: made on first use and kept: a pass calls them several times per block.
_POOLS = {}
_POOLS_LOCK = threading.Lock()

#: `openmp_threads`' count per process, read once by the main thread.
_OPENMP_THREADS = {}

#: Linux's (set_mempolicy, get_mempolicy) system call numbers per machine:
#: `interleaved_memory` calls the kernel directly, so libnuma need not be there.
_MEMPOLICY_CALLS = {'x86_64': (238, 239), 'aarch64': (237, 236)}

#: The kernel's memory policy mode that deals pages round-robin over nodes.
_MPOL_INTERLEAVE = 3

#: Width in bits of the node masks passed to the kernel, its largest node count.
_NODE_MASK_BITS = 1024


class BlasLimit:
    """Every BLAS pool at `limit` threads from entry to exit, the counts found
    put back on exit, raise or no raise; `taken`, the count a one-thread wrap
    took away, is on `_TAKEN` while it holds."""

    def __init__(self, limit, taken=None):
        self.limit, self.taken = limit, taken
        self._limits = None

    def __enter__(self):
        controller = _controller()
        self._limits = (
            threadpool_limits(limits=self.limit, user_api='blas')
            if controller is None
            else controller.limit(limits=self.limit, user_api='blas'))
        if self.taken is not None:
            _taken().append(self.taken)
        return self

    def __exit__(self, *exc):
        if self.taken is not None:
            _taken().pop()
        self._limits.__exit__(*exc)
        return False


@contextlib.contextmanager
def spread_over(cpus):
    """Context manager moving every thread of this process onto `cpus` (a set
    of CPU ids) until exit, when each thread gets its own mask back and a
    thread started inside gets the main thread's.

    The thread COUNT is not touched, so a BLAS splits its work as before and
    returns the same bits; what moves is where the threads run, and with that
    which memory controllers serve them. A dense eigensolve on 16 threads bound
    to one 16-core NUMA domain of an AMD EPYC 7H12 node ran 3.3 times slower
    than on the same 16 threads free to run on the whole node: the reduction
    to tridiagonal form streams its matrix through memory. A no-op where the
    OS has no per-thread masks (no `/proc/self/task`, no `sched_setaffinity`)
    or `cpus` is empty.
    """
    tasks = '/proc/self/task'
    if not cpus or not hasattr(os, 'sched_setaffinity') or not os.path.isdir(tasks):
        yield
        return
    saved = {}
    for tid in (int(t) for t in os.listdir(tasks)):
        try:
            saved[tid] = os.sched_getaffinity(tid)
            os.sched_setaffinity(tid, cpus)
        except OSError:  # the thread has exited, or no CPU of `cpus` is allowed
            pass
    try:
        yield
    finally:
        main = saved.get(os.getpid())
        for tid in (int(t) for t in os.listdir(tasks)):
            mask = saved.get(tid, main)
            if mask is None:
                continue
            try:
                os.sched_setaffinity(tid, mask)
            except OSError:
                pass


@contextlib.contextmanager
def interleaved_memory():
    """Context manager dealing the pages this thread touches first, and those
    of any thread it starts, round-robin over every memory node this process
    may use until exit, when the thread's own memory policy comes back, raise
    or no raise.

    Where the pages lie moves no arithmetic, so every result keeps its bits.
    What moves is how many memory controllers serve a stage that streams large
    matrices: the dense eigensolve of the X2C decoupling of a 2546-function
    chromophore cluster ran on 16 threads in 2702 s with its pages where its
    threads first touched them and in 1649 s with them interleaved over the 8
    nodes of an AMD EPYC 7H12 machine, the same bits. A no-op where the
    kernel has no memory policies (not Linux, a machine not listed in
    `_MEMPOLICY_CALLS`, the call refused) or the process may use one node only;
    it never raises.
    """
    saved = memory_policy()
    nodes = _allowed_memory_nodes()
    if (saved is None or len(nodes) < 2
            or not _set_memory_policy(_MPOL_INTERLEAVE, nodes)):
        yield
        return
    try:
        yield
    finally:
        _set_memory_policy(*saved)


def memory_policy():
    """(mode, nodes) of this thread's memory policy -- the kernel's mode
    number with its flags, the set of node ids -- or None where it cannot be
    read (`interleaved_memory`)."""
    call = _mempolicy_call(1)
    if call is None:
        return None
    mode, mask = ctypes.c_int(), _node_mask(())
    if call(ctypes.byref(mode), mask, ctypes.c_ulong(_NODE_MASK_BITS + 1),
            ctypes.c_void_p(0), ctypes.c_ulong(0)) != 0:
        return None
    return mode.value, frozenset(
        n for n in range(_NODE_MASK_BITS) if mask[n // 64] >> (n % 64) & 1)


def _set_memory_policy(mode, nodes):
    """Whether the kernel took `mode` over `nodes` as this thread's policy."""
    call = _mempolicy_call(0)
    return call is not None and call(
        ctypes.c_int(mode), _node_mask(nodes),
        ctypes.c_ulong(_NODE_MASK_BITS + 1)) == 0


def _node_mask(nodes):
    """A kernel node mask holding `nodes`, one word spare past its width."""
    mask = (ctypes.c_ulong * (_NODE_MASK_BITS // 64 + 1))()
    for n in nodes:
        mask[n // 64] |= 1 << (n % 64)
    return mask


def _mempolicy_call(which):
    """set_mempolicy (0) or get_mempolicy (1) as a function of its arguments,
    or None where this kernel and machine have none to call."""
    numbers = _MEMPOLICY_CALLS.get(platform.machine())
    if numbers is None or not sys.platform.startswith('linux'):
        return None
    try:
        syscall = ctypes.CDLL(None, use_errno=True).syscall
    except (OSError, AttributeError):
        return None
    syscall.restype = ctypes.c_long
    return lambda *args: syscall(ctypes.c_long(numbers[which]), *args)


def _allowed_memory_nodes():
    """The memory nodes this process may allocate on (its cpuset's
    Mems_allowed_list), empty where the kernel does not say."""
    try:
        with open('/proc/self/status') as status:
            line = next((l for l in status if l.startswith('Mems_allowed_list:')),
                        '')
    except OSError:
        return set()
    nodes = set()
    for part in line.partition(':')[2].strip().split(','):
        first, _, last = part.partition('-')
        if first.isdigit() and (not last or last.isdigit()):
            nodes.update(range(int(first), int(last or first) + 1))
    return nodes


def blas_single_threaded(min_threads=BLAS_WRAP_MIN_THREADS):
    """Context manager holding every BLAS pool at one thread, OpenMP untouched.

    The limit is applied on entry and the counts it found are given back on
    exit, including when the body raises; while it holds, the count it found
    is what `blas_full_pool` restores. `contextlib.nullcontext()` in the three
    cases where the limit is not this caller's to set or not worth setting:
    threadpoolctl absent, a thread other than the main one -- the count is
    process-global -- and a BLAS pool already below `min_threads`, where there
    is nothing to win and a re-associated sum to lose.

    So the limit holds on the main thread only. A real MPI rank is a main
    thread, and no src path fits poles on a worker thread; the simulated
    ranks of the tests are threads, where a wrapped stage runs at the pool's
    count (tests/threads_helper.py `one_blas_thread`).
    """
    if not pool_is_ours():
        return contextlib.nullcontext()
    if not _taken():
        _controller(refresh=True)        # a stage begins: libraries loaded since
    found = blas_threads() or 1
    if found < min_threads:
        return contextlib.nullcontext()
    return BlasLimit(1, taken=found)


@contextlib.contextmanager
def blas_full_pool():
    """Context manager giving a GEMM-bound stage the BLAS pool the innermost
    enclosing `blas_single_threaded` took away, until exit.

    Yields the count the stage's GEMMs run on (None where it cannot be read).
    Where no wrap holds the pool -- none entered, one that stayed a no-op, a
    thread other than the main one, threadpoolctl absent -- the pool is the
    caller's and is left as it is, so a stage takes one count inside a wrapped
    region and outside it.
    """
    taken = _taken() if pool_is_ours() else None
    if not taken:
        yield blas_threads()
        return
    with BlasLimit(taken[-1]):
        yield blas_threads()


def pool_is_ours():
    """Whether this thread may move the BLAS pool: threadpoolctl loaded and
    the main thread, since the count is process-global."""
    return (threadpool_limits is not None
            and threading.current_thread() is threading.main_thread())


def _taken():
    """This thread's stack of the counts its wraps took away."""
    if not hasattr(_TAKEN, 'counts'):
        _TAKEN.counts = []
    return _TAKEN.counts


def blas_threads():
    """Threads the linked BLAS is set to now, or None if it cannot be read.

    The largest count over the loaded BLAS libraries -- there is more than one
    when MKL and OpenBLAS are both mapped in -- since that is the pool a GEMM
    would actually use. None in a thread other than the main one, which may
    not read the libraries (`_library_threads`).
    """
    counts = _library_threads('blas')
    if counts is None:
        return None
    return max(counts) if counts else None


def openmp_threads():
    """Threads the process's OpenMP pools are set to, the largest of them --
    the count OMP_NUM_THREADS gave the run, which no wrap here moves. Where
    no OpenMP library is loaded (pyscf's macOS wheels are built without one)
    the thread `budget`, which is that count too; 1 without threadpoolctl.

    Read once per process, by the main thread, and kept, since nothing moves
    it; another thread gets the main thread's count, or 1 before the main
    thread has read one (`_library_threads`)."""
    pid = os.getpid()
    if pid in _OPENMP_THREADS:
        return _OPENMP_THREADS[pid]
    counts = _library_threads('openmp')
    if counts is None:
        return 1
    _OPENMP_THREADS[pid] = max(counts) if counts else budget()
    return _OPENMP_THREADS[pid]


def _library_threads(user_api):
    """The thread counts of the loaded libraries of `user_api`, or None where
    they may not be read: threadpoolctl absent, or a thread other than the
    main one. threadpoolctl finds the libraries with dl_iterate_phdr and a
    Python callback, which holds the loader's lock while it waits for the
    GIL; a second thread that holds the GIL and needs that lock -- numpy's
    temporary elision walks the stack through dl_iterate_phdr -- waits for
    the first, and neither moves. Two simulated ranks deadlock so, one in
    `openmp_threads`, one in an array product."""
    if (threadpool_info is None
            or threading.current_thread() is not threading.main_thread()):
        return None
    return [lib['num_threads'] for lib in _library_info()
            if lib.get('user_api') == user_api and lib.get('num_threads')]


def _library_info():
    """threadpoolctl's description of every loaded library, counts read now;
    through the process's controller where there is one. Main thread only
    (`_library_threads`)."""
    controller = _controller()
    return threadpool_info() if controller is None else controller.info()


def _controller(refresh=False):
    """This process's `ThreadpoolController`, made on first use (or again with
    `refresh`); None without threadpoolctl >= 3, or where `threadpool_info` or
    `threadpool_limits` is not threadpoolctl's own (a test that removed one or
    put a stand-in pool in its place), so the callers use those two as before.
    Main thread only, like every reader here.
    """
    if (ThreadpoolController is None
            or any(getattr(f, '__module__', '') != 'threadpoolctl'
                   for f in (threadpool_info, threadpool_limits))):
        return None
    pid = os.getpid()
    if refresh or pid not in _CONTROLLERS:
        _CONTROLLERS[pid] = ThreadpoolController()
    return _CONTROLLERS[pid]


def blas_libraries():
    """The BLAS libraries this process loaded, {api, version, threads} each,
    or None where they may not be read (`_library_threads`)."""
    if (threadpool_info is None
            or threading.current_thread() is not threading.main_thread()):
        return None
    return [{'api': lib.get('internal_api'), 'version': lib.get('version'),
             'threads': lib.get('num_threads')}
            for lib in _library_info() if lib.get('user_api') == 'blas']


def row_map(fn, n, threads):
    """[fn(r0, r1)] over contiguous ranges tiling [0, n), one per thread of a
    pool of `threads`, in order; inline where one range is all there is.
    Each range runs in a copy of the caller's context, so a numerical flag
    raised in a worker lands in the caller's `numerical_flags.collecting`
    block."""
    parts = min(int(threads), n)
    if parts < 1:
        return []
    ranges = [(p * n // parts, (p + 1) * n // parts) for p in range(parts)]
    if parts == 1:
        return [fn(*ranges[0])]
    context = contextvars.copy_context()
    return list(pool(int(threads)).map(
        lambda r: context.copy().run(fn, *r), ranges))


def pool(workers, purpose='rows'):
    """This process's executor of `workers` threads for `purpose`, made once.
    Executors of different purposes are distinct, so a task running on one may
    wait on another and never on its own: 'rows' is `row_map`'s, 'stream' the
    ADC slab streams', 'accumulate' the CC antisymmetrizer's and 'copies' the
    threaded einsum copies'."""
    key = (os.getpid(), purpose, int(workers))
    with _POOLS_LOCK:
        if key not in _POOLS:
            _POOLS[key] = ThreadPoolExecutor(int(workers))
        return _POOLS[key]


def budget():
    """This process's thread budget: OMP_NUM_THREADS, else the CPUs in this
    thread's affinity mask (`resolve_workers` with no work-item cap). Every
    pool here is sized from it."""
    return resolve_workers(None, sys.maxsize)


def _positive_int_env(name):
    """The environment variable `name` as a positive int, or None."""
    value = os.environ.get(name, '').strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def resolve_workers(n_workers, n_states):
    """Threads for the per-state scan, and for the qsGW static self-energy.

    The keyword, else OMP_NUM_THREADS, the per-process thread budget BLAS reads
    too, else the CPUs in this thread's affinity mask. Never more than those
    CPUs, since the pool threads inherit the mask, and never more than there
    are states. A mask narrower than the request warns: with OMP_PROC_BIND set,
    the OpenMP runtime binds this thread to one core as pyscf loads, and the
    whole pool would share that core.
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    if n_workers is None:
        n_workers = _positive_int_env('OMP_NUM_THREADS') or cpus
    n_workers = int(n_workers)
    if n_workers > cpus:
        warnings.warn(
            f'{n_workers} threads requested for a thread pool, but this thread may '
            f'run on {cpus} CPU(s) and the pool inherits that; using {cpus}. '
            f'Unset OMP_PROC_BIND if it is set.', RuntimeWarning, stacklevel=3)
    return max(1, min(n_workers, cpus, n_states))
