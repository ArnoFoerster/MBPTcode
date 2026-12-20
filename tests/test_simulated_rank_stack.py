"""The stack a simulated rank's thread runs on.

`simulated_comm.run_simulated` runs every rank in a thread of one process. A
thread gets the C library's default stack unless asked for more: 2 MiB on
glibc when the process's stack limit is unlimited, as on many cluster nodes.
The threaded LU behind numpy.linalg.solve in OpenBLAS puts about half a
megabyte on the stack per recursion level, so a solve the size of a
continuum model's surface response overflowed the rank thread's guard page
and the process died in SIGSEGV, with no Python traceback, where the same
solve on the main thread (the serial reference) never did. What is gated:

  the stack          every rank thread reports at least RANK_THREAD_STACK
                     bytes of its own stack (pthread_getattr_np on Linux,
                     pthread_get_stacksize_np on macOS);
  the process size   the stack size for threads started afterwards is the
                     one the caller had set. Note that
                     `threading.stack_size()` without an argument SETS the
                     size to 0 while returning it, so it is read here only
                     by setting it.
"""
import ctypes
import ctypes.util
import os
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.Base.numerics.constants import RANK_THREAD_STACK
from src.Base.utils.parallel.simulated_comm import run_simulated

_LIBC = ctypes.CDLL(ctypes.util.find_library('c') or None)
_LIBC.pthread_self.restype = ctypes.c_void_p


def own_stack():
    """Bytes of stack the calling thread has, or None where it cannot be read."""
    me = ctypes.c_void_p(_LIBC.pthread_self())
    if sys.platform.startswith('linux') and hasattr(_LIBC, 'pthread_getattr_np'):
        attr = ctypes.create_string_buffer(256)       # larger than pthread_attr_t
        if _LIBC.pthread_getattr_np(me, attr) != 0:
            return None
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        rc = _LIBC.pthread_attr_getstack(attr, ctypes.byref(base), ctypes.byref(size))
        _LIBC.pthread_attr_destroy(attr)
        return size.value if rc == 0 else None
    if sys.platform == 'darwin' and hasattr(_LIBC, 'pthread_get_stacksize_np'):
        _LIBC.pthread_get_stacksize_np.restype = ctypes.c_size_t
        return _LIBC.pthread_get_stacksize_np(me)
    return None


def test_every_rank_thread_has_the_rank_stack():
    """Two and three ranks: each rank thread's own stack is RANK_THREAD_STACK
    bytes or more (it was the C library's default, 2 MiB under glibc with an
    unlimited stack limit, 16 MiB from Python on macOS)."""
    if own_stack() is None:
        pytest.skip('no way to read a thread stack size on this platform')
    for size in (2, 3):
        stacks = run_simulated(lambda comm: own_stack(), size)
        assert all(s >= RANK_THREAD_STACK for s in stacks), (size, stacks)


def test_the_callers_stack_size_is_put_back():
    """A stack size the caller set holds for its own threads after the ranks
    ran, and threads started then get it, not RANK_THREAD_STACK."""
    mine = 4 * 2**20
    before = threading.stack_size(mine)
    try:
        run_simulated(lambda comm: None, 3)
        if own_stack() is not None:
            out = []
            th = threading.Thread(target=lambda: out.append(own_stack()))
            th.start()
            th.join()
            assert mine <= out[0] < RANK_THREAD_STACK, out
    finally:
        assert threading.stack_size(before) == mine
