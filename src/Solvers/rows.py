"""Storage of solver subspaces: vectors of one shape stacked in one preallocated array (Rows), in host memory or,
when the subspace would pass the host budget (host_budget_gb: what the job has free, less the reserve), in a file of
the temporary directory mapped into memory (the operating system keeps the pages it has room for; aug-cc-pVDZ CC3
roots at o ~ 50-56 hold ~2 GB per packed vector). The values, and the operations on them, are the same either way.
DeviceRows holds such a stack in the memory of a CUDA device. Users: the folded Davidson, GMRES and DIIS of this
package (the EE-CC3 roots and ground states). SlabRows is the distributed Davidson's subspace: one preallocated slab
per kind of this rank's rows, on the host or in the collectives' array module, rotated in place on a thick restart."""
import os
import tempfile

import numpy as np
from pyscf import lib

from src.Base.numerics.constants import EE_CC3_SOLVER_HOST_GB, EE_CC3_T3_HOST_RESERVE_GB
from src.Base.utils.parallel.memory import host_free_gb


def diis_directory(setting=None):
    """The directory of a spilled DIIS history, in this order: the cc3 section's diis_dir when given, else $TMPDIR (the
    node-local disk of a job), only then PYSCF_TMPDIR or pyscf's own default (a job's PYSCF_TMPDIR may be a shared
    file system, where a history of tens of GB must not go)."""
    return setting or os.environ.get('TMPDIR') or os.environ.get('PYSCF_TMPDIR') or lib.param.TMPDIR


def store_directory(numerics):
    """Where a solver subspace past the host budget goes: the cc3 section's diis_dir, else $TMPDIR, only then
    PYSCF_TMPDIR."""
    return diis_directory(getattr(getattr(numerics, 'cc3', None), 'diis_dir', None))


def host_budget_gb():
    """GB of host memory a DIIS history may take now: what the job has free (cgroup limit less its use, else MemAvailable,
    else PYSCF_MAX_MEMORY in MB, else EE_CC3_SOLVER_HOST_GB, the default of the cc3 section's solver_host_gb, less nothing) less EE_CC3_T3_HOST_RESERVE_GB."""
    free = host_free_gb()
    if free is None:
        cap = os.environ.get('PYSCF_MAX_MEMORY')
        return float(cap) / 1e3 - EE_CC3_T3_HOST_RESERVE_GB if cap else EE_CC3_SOLVER_HOST_GB
    return free - EE_CC3_T3_HOST_RESERVE_GB


def host_vectors(size, budget_gb):
    """Packed vectors of `size` elements that fit budget_gb of host memory (the cc3 section's solver_host_gb to size a
    subspace, host_budget_gb(): what the job has free, to place it)."""
    return budget_gb * 1e9 / (8.0 * size)


def solver_store(vectors, size, budget_gb, directory=None):
    """The directory for a subspace of `vectors` packed vectors of `size` elements: None (host memory) while they fit
    budget_gb (the callers pass host_budget_gb()), else `directory` (default tempfile.gettempdir(); the callers pass
    diis_directory(): the cc3 section's diis_dir, else $TMPDIR, only then PYSCF_TMPDIR; a node-local disk is
    best)."""
    return None if vectors * 8.0 * size <= budget_gb * 1e9 else (directory or tempfile.gettempdir())


class Rows:
    """Vectors of one shape stacked in one array, rows [0, n) in use: view() is the stack itself (no copy per use);
    rows[i] the i-th vector. The array is made for `capacity` rows at the first append (pages untouched until
    written) and doubled if more come; with a `store` directory it is a memory-mapped unnamed file there (deleted
    with the object), else host memory. dtype: of the rows (float unless given)."""

    def __init__(self, capacity, store=None, dtype=float):
        self.capacity, self.store, self.dtype, self.data, self.n, self._file = capacity, store, dtype, None, 0, None

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(self.view())

    def __getitem__(self, i):
        if not -self.n <= i < self.n:
            raise IndexError(i)
        return self.data[i % self.n]

    def _array(self, rows, shape):
        if self.store is None or not np.prod(shape):
            return np.empty((rows,) + shape, self.dtype), None
        f = tempfile.TemporaryFile(dir=self.store)
        return np.memmap(f, dtype=self.dtype, mode='w+', shape=(rows,) + shape), f

    def append(self, x):
        x = np.asarray(x, dtype=self.dtype)
        if self.data is None:
            self.data, self._file = self._array(self.capacity, x.shape)
        elif self.n == len(self.data):
            grown, f = self._array(2 * len(self.data), x.shape)
            grown[:self.n] = self.data[:self.n]
            self.data, self._file = grown, f
        self.data[self.n] = x
        self.n += 1

    def put(self, i, x):
        """Row i (in use) set to x."""
        if not 0 <= i < self.n:
            raise IndexError(i)
        self.data[i] = np.asarray(x, dtype=self.dtype)

    def view(self):
        return self.data[:self.n] if self.data is not None else np.empty((0,), self.dtype)

    def replace(self, rows):
        """The rows set to `rows` (an array made apart from this one's storage)."""
        rows = np.asarray(rows, dtype=self.dtype)
        self.n = 0
        for x in rows:
            self.append(x)


class DeviceRows:
    """Rows in the memory of xp's CUDA device (CuPy), the interface of Rows: view() the device stack, rows[i] a device
    row. The stack holds at most `budget` bytes; it grows by `grow` rows, each growth only while the new stack takes at
    most `free_fraction` of the device memory free then. reserve() says whether one more row fits (growing the stack if
    needed); append requires it. to_host() gives the same rows as host Rows (copies)."""
    store = None

    def __init__(self, xp, budget, grow, free_fraction, free_bytes):
        self.xp, self.budget, self.grow = xp, budget, grow
        self.free_fraction, self.free_bytes = free_fraction, free_bytes
        self.data, self.n = None, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(self.view())

    def __getitem__(self, i):
        if not -self.n <= i < self.n:
            raise IndexError(i)
        return self.data[i % self.n]

    def reserve(self, shape):
        """True when a row of `shape` fits (the stack grown by `grow` rows if it is full and the budget and the free
        memory allow), else False (nothing changed)."""
        if self.data is not None and self.n < len(self.data):
            return True
        row = 8.0 * float(np.prod(shape))
        rows = (0 if self.data is None else len(self.data)) + self.grow
        rows = min(rows, int(self.budget // row)) if row else rows
        if rows <= self.n or rows * row > self.free_fraction * (self.free_bytes(self.xp) +
                                                                (0 if self.data is None else self.data.nbytes)):
            return False
        grown = self.xp.empty((rows,) + tuple(shape))
        if self.n:
            grown[:self.n] = self.data[:self.n]
        self.data = grown
        return True

    def append(self, x):
        x = self.xp.asarray(x)
        if not self.reserve(x.shape):
            raise MemoryError('DeviceRows: no room for another row (reserve first)')
        self.data[self.n] = x
        self.n += 1

    def view(self):
        return self.data[:self.n] if self.data is not None else self.xp.empty((0,))

    def replace(self, rows):
        """The rows set to `rows` (an array made apart from this one's storage, at most as many rows as it holds)."""
        rows = self.xp.asarray(rows)
        if len(rows) and (self.data is None or len(rows) > len(self.data)):
            raise MemoryError('DeviceRows.replace: more rows than the stack holds')
        if len(rows):
            self.data[:len(rows)] = rows
        self.n = len(rows)

    def to_host(self, capacity, store=None):
        """The rows as host Rows of `capacity` rows (store: as Rows), this stack released."""
        out = Rows(max(self.n, capacity, 1), store)
        for k in range(self.n):
            out.append(self.xp.asnumpy(self.data[k]))
        self.data, self.n = None, 0
        return out


class SlabRows:
    """The stored subspace of the distributed Davidson: V (max_space x m) and one W per order, preallocated and
    rotated in place on a thick restart, in module `am` (numpy for 'host', the collectives' module xp for
    'device')."""

    def __init__(self, store, xp, max_space, m):
        if store not in ('device', 'host'):
            raise ValueError(f"store must be 'device' or 'host', not {store!r}")
        self.store = store
        self.am = np if store == 'host' else xp
        self.max_space, self.m = max_space, m
        self.V = self.am.zeros((max_space, m))
        self.W = None

    def ensure_orders(self, n):
        if self.W is None:
            self.W = [self.am.zeros((self.max_space, self.m)) for _ in range(n)]
        elif len(self.W) != n:
            raise ValueError(f'the matvec returned {n} orders after {len(self.W)}')
