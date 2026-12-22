"""A process that imports mpi4py without starting MPI (MPI4PY_RC_INITIALIZE=0)
runs serial: the probes report MPI unusable and `grid_comm` gives the serial
answer instead of calling a communicator before MPI_Init."""
import os
import subprocess
import sys

import pytest

pytest.importorskip('mpi4py')

PROBE = """
import sys
try:
    from mpi4py import MPI
except ImportError:
    sys.exit(77)
from src.Base.utils.parallel import mpi_grid
from src.Base.utils.linear_algebra import diagonalization as dg
assert not MPI.Is_initialized()
assert mpi_grid._try_init_mpi() is False
assert mpi_grid.grid_comm() == (None, 0, 1)
assert dg._try_init_mpi() is False
print('serial ok')
"""


def test_uninitialized_mpi_is_serial():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, MPI4PY_RC_INITIALIZE='0', PYTHONPATH=root)
    env.pop('MBPT_USE_MPI', None)
    env.pop('MBPT_USE_ELPA', None)
    out = subprocess.run([sys.executable, '-c', PROBE], env=env, cwd=root,
                         capture_output=True, text=True, timeout=300)
    if out.returncode == 77:
        pytest.skip('mpi4py does not import here (no MPI library)')
    assert out.returncode == 0 and 'serial ok' in out.stdout, (
        out.returncode, out.stdout, out.stderr[-2000:])
