"""One pyscf OpenMP thread for a test, so its K partials add in one order;
one BLAS thread for a block of it."""
import contextlib
import functools
import warnings

import pyscf.lib
import pytest


@pytest.fixture
def pyscf_one_thread():
    """pyscf's OpenMP GEMM on one thread, where it adds its K partials in one
    order, so repeated runs of one mean field repeat their bits."""
    threads = pyscf.lib.num_threads()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pyscf.lib.num_threads(1)
    yield
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pyscf.lib.num_threads(threads)


def one_thread_a_rank(fn):
    """`fn` with pyscf's OpenMP on one thread in the thread that calls it. A
    thread has its own OpenMP setting, so `pyscf_one_thread`, which sets the
    main thread's, does not reach the simulated ranks: hand `run_simulated`
    this instead, and every rank's mean field repeats its bits."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            threads = pyscf.lib.num_threads()
            pyscf.lib.num_threads(1)
        try:
            return fn(*args, **kwargs)
        finally:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pyscf.lib.num_threads(threads)
    return run


def one_blas_thread(on=True):
    """Every BLAS pool at one thread for the block (where `on`; a no-op
    without threadpoolctl). The simulated ranks are threads, and
    `blas_single_threaded` holds the pool on the main thread only, so a rank
    would place its poles at the pool's count where the serial run, wrapped,
    places them at one: around the comparison both run at one, as a real MPI
    rank, a main thread, does."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return (threadpool_limits(limits=1, user_api='blas') if on
            else contextlib.nullcontext())
