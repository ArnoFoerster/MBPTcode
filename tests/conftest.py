import os
import sys

# Test modules import `src` and `tests` as packages of the repository root.
# `python -m pytest` from the root (tools/ci/run_tier.py) has the root on
# sys.path through its working directory; a bare `pytest`, or a run from
# tests/, does not, so the root goes on it here, before any test module is
# imported (tests/test_collects_without_pythonpath.py).
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# scipy and pyscf's C libraries link Apple Accelerate on macOS, whose reductions
# follow VECLIB_MAXIMUM_THREADS; the bitwise refactor baseline
# (tests/baseline_forward_routes.json) was recorded with it at 2 (its
# `threads`), and left unset it runs on every core and moves the last bits
# (1e-17..1e-10).
# Pinned before any test module imports a BLAS user.
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2')

# test_mpi_grid_distribution.py initializes MPI and calls sys.exit at import
# time (it is meant for `mpirun -n 3 python tests/test_mpi_grid_distribution.py`);
# collected in-process it terminates the whole pytest session.
# test_mpi_routes.py is an mpirun script too, whose verdict is its exit status.
# test_elpa_casida.py is the same kind (`mpirun -n 4 python tests/test_elpa_casida.py`):
# it runs its checks and calls sys.exit at import, which ends a pytest session
# that collects it; test_elpa_eigh_mpi.py too.
collect_ignore = ['test_mpi_grid_distribution.py',
                  'test_mpi_routes.py',
                  'test_elpa_casida.py',
                  'test_elpa_eigh_mpi.py']


def pytest_configure(config):
    """A test that returns its verdict instead of asserting it passes whatever
    the verdict is; make pytest's warning about that a failure
    (tests/test_conventions.py checks the same by parsing)."""
    config.addinivalue_line('filterwarnings',
                            'error::pytest.PytestReturnNotNoneWarning')


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_correlation_fit():
    """Every test builds its own correlation fit: the one `correlation_df`
    keeps between calls at one geometry is dropped before and after, so a
    test that plants a different build never reads another test's."""
    from src.Base.factorization.distributed_df import release_correlation_fit
    release_correlation_fit()
    yield
    release_correlation_fit()
