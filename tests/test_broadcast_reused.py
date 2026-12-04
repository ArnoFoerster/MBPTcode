"""A broadcast into a reused buffer skips the staging over several nodes.

`broadcast_rows(..., reused=True)` sends the root's rows straight into the
caller's array where a communicator over several nodes would move a fresh one
through the per-thread staging buffer: the network registered the reused
buffer on its first call, while a fresh array is registered again on every
call, which is what the staging avoids (a broadcast into fresh arrays
between two nodes ran 36 times slower). Only `SlicedFactors.stream`, which
refills one buffer for every tile, says so.

What moves: nothing. A broadcast hands every rank the root's bits, staged
or not. A stand-in communicator (one Bcast per call, recorded) is enough
here; the real-MPI check is `tests/test_mpi_grid_distribution.py`.
"""
import os
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import src.Base.utils.parallel.mpi_grid as mpi_grid
from src.Base.utils.parallel.mpi_grid import broadcast_rows

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))


class RootComm:
    """Two ranks, this one not the root: each Bcast writes the root's rows
    into whatever buffer it is handed and records that buffer."""

    def __init__(self, root_rows):
        self.flat = np.ravel(root_rows)
        self.at = 0
        self.into = []

    def Get_size(self):
        return 2

    def Bcast(self, buf, root):
        arr = buf[0] if isinstance(buf, list) else buf
        self.into.append(arr)
        flat = arr.reshape(-1)
        flat[...] = self.flat[self.at:self.at + flat.size]
        self.at += flat.size


@pytest.fixture
def over_nodes(monkeypatch):
    """A communicator over several nodes, with a staging buffer of 7 doubles."""
    rowtype = SimpleNamespace(Commit=lambda: rowtype, Free=lambda: None)
    monkeypatch.setattr(mpi_grid, '_spans_nodes', lambda comm: True)
    monkeypatch.setattr(mpi_grid, 'MPI_STAGE_DOUBLES', 7)
    monkeypatch.setattr(mpi_grid, '_mpi', lambda: SimpleNamespace(
        DOUBLE=SimpleNamespace(Create_contiguous=lambda n: rowtype)))
    monkeypatch.setattr(mpi_grid._STAGE, 'buf', None, raising=False)


@pytest.mark.parametrize('reused', [False, True])
def test_the_root_bits_arrive_staged_or_not(over_nodes, reused):
    """The rows are the root's bit for bit either way; staged, the Bcasts
    run on the 7-double stage, reused, on the caller's own array, once."""
    root = np.random.default_rng(3).standard_normal((5, 4))
    a = np.full((5, 4), np.nan)
    comm = RootComm(root)
    assert broadcast_rows(a, 1, comm, reused=reused) is a
    assert np.array_equal(a, root)
    if reused:
        assert len(comm.into) == 1 and comm.into[0] is a
        assert mpi_grid._STAGE.buf is None
    else:
        assert len(comm.into) == 3
        assert all(np.shares_memory(x, mpi_grid._STAGE.buf) for x in comm.into)


def test_only_the_stream_says_its_buffer_is_reused():
    """`reused=True` appears once in the source tree: the stream's buffer."""
    hits = []
    for top, _, names in os.walk(SRC):
        for name in names:
            if name.endswith('.py'):
                path = os.path.join(top, name)
                with open(path) as fh:
                    for line in fh:
                        if re.search(r'\breused\s*=\s*True', line):
                            hits.append((os.path.relpath(path, SRC), line.strip()))
    assert hits == [(os.path.join('Base', 'factorization', 'sliced_factors.py'),
                     'broadcast_rows(view, t % self.size, self.comm, reused=True)')]
