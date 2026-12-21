"""A public timing hook for device work: contractions (`src/Base/utils/contract.py`) and kernel launches report here
when a profile is on, so a driver or probe reads per-call times without patching private names.

    from src.Base.utils import device_profile
    with device_profile.profiling() as prof:      # on for this block, in every thread of the process
        run()
    for label, row in prof.table().items():       # slowest first: n, s, flop, tflops
        print(label, row)

Each timed call waits for the device before and after it (one synchronization of the active CUDA stream each side),
so the times are the call's own; the synchronizations slow the run, and a profiled run's wall time is longer than an
unprofiled one. Off (the default), `timed` costs one check of a module flag and calls the function directly: nothing
is synchronized or recorded.

`sink`: an object with `record(label, seconds, flop)`; the default is a `Recorder`. One profile at a time per process.
"""
import contextlib
import threading
import time

_ACTIVE = {'sink': None}
_LOCK = threading.Lock()


class Recorder:
    """Counts, seconds and flops per label (thread safe)."""

    def __init__(self):
        self.rows = {}
        self._lock = threading.Lock()

    def record(self, label, seconds, flop):
        with self._lock:
            row = self.rows.setdefault(label, [0, 0.0, 0.0])
            row[0] += 1
            row[1] += seconds
            row[2] += flop

    def table(self):
        """{label: dict(n, s, flop, tflops)}, slowest first (tflops None without flops or time)."""
        with self._lock:
            items = sorted(self.rows.items(), key=lambda kv: -kv[1][1])
        return {k: dict(n=n, s=s, flop=f, tflops=(f / s / 1e12 if s > 0 and f > 0 else None))
                for k, (n, s, f) in items}

    def total_seconds(self):
        with self._lock:
            return sum(r[1] for r in self.rows.values())


def active():
    """True while a profile is on."""
    return _ACTIVE['sink'] is not None


def enable(sink=None):
    """Turn the profile on with `sink` (default a new Recorder) and return the sink; refused while one is on."""
    with _LOCK:
        if _ACTIVE['sink'] is not None:
            raise RuntimeError('a device profile is already on')
        _ACTIVE['sink'] = Recorder() if sink is None else sink
        return _ACTIVE['sink']


def disable():
    """Turn the profile off (nothing if it is off)."""
    with _LOCK:
        _ACTIVE['sink'] = None


@contextlib.contextmanager
def profiling(sink=None):
    """The profile on for the block (`enable`), off after it, by error or not; yields the sink."""
    s = enable(sink)
    try:
        yield s
    finally:
        disable()


def _synchronize(xp):
    if xp is not None and hasattr(xp, 'cuda'):
        xp.cuda.get_current_stream().synchronize()


def timed(label, fn, flop=None, xp=None):
    """fn() with its time recorded under `label` when a profile is on (`flop`: a number, or a callable evaluated
    only then); `xp`: the array module whose stream is synchronized around the call (numpy or None: none)."""
    sink = _ACTIVE['sink']
    if sink is None:
        return fn()
    _synchronize(xp)
    t = time.perf_counter()
    out = fn()
    _synchronize(xp)
    seconds = time.perf_counter() - t
    sink.record(label, seconds, float(flop() if callable(flop) else (flop or 0.0)))
    return out
