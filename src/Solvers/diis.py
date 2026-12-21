# pdaggerq - A code for bringing strings of creation / annihilation operators to normal order.
# Copyright (C) 2020 A. Eugene DePrince III
#
# This file is part of the pdaggerq package.
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""DIIS (direct inversion in the iterative subspace) for fixed-point iterations: the next iterate is the combination of
the kept iterates whose error vectors combine to the smallest norm, the weights summing to one. One class, its
vectors in solver Rows (host memory, or a mapped file past the host budget: Solvers.rows), the error overlaps kept
and one row of them added per call. Three rules for the extrapolation:

- 'pyscf' (the default; the CC ground states): pyscf lib.diis.DIIS to the bit. A ring of `space` slots, the overlap
  of the new error vector with each kept one summed in pyscf's blocks of BLOCK_SIZE elements, the bordered matrix
  with +1 entries, eigh first and the weights from the eigenvectors above 1e-14 when the matrix is near singular,
  else solve. No warm-up.
- 'legacy': the rule this module had before (CC fixed_point, evGW, scGW, Faddeev ADC). The first start_iter iterates
  are returned unchanged and not kept, the kept vectors are ordered by age, the bordered matrix has -1 entries,
  and the weights come from solve. It is kept only for the numbers recorded with it and goes when their owners
  re-pin on 'pyscf'.
- 'chunked' (the device CCSDT ground state, CC/ccsdt/ground/device.py): pyscf's error vector (the change the CC
  update made) on a list of amplitude arrays of an array module (numpy or CuPy), kept in host memory (pinned for
  CuPy) and moved chunk by chunk (RCCSDT_DEVICE_DIIS_CHUNK elements), so the device holds no copy of the history.
  Error vectors in float32 (only the overlaps use them); amplitudes in float64, except arrays flagged `low` (the
  float32 T3 history), kept in float32 and extrapolated as x_new = x_latest + sum_k c_k (x32_k - x32_latest), so only
  the older entries carry float32 rounding. Overlap rows may be added over ranks (`reduce`, rows `count`ed on one
  rank only for replicated arrays); the weights always come from the eigenvectors above 1e-14. The other two rules
  cannot give these bits (float64 errors, solve, one host vector), so it is a rule of its own. Its history is one
  buffer per slot and array, not Rows: on a device the buffers are page-locked (CuPy pinned memory) so each chunk
  moves without a staging copy, which Rows (pageable host memory or a mapped file) does not give. start(arrays)
  keeps the first iterate (as the first update does); update(arrays) overwrites the arrays with the next iterate and
  returns the subspace size.

update(x, error) returns the next iterate; a singular system raises numpy.linalg.LinAlgError after the vectors are
kept. update_or_restart takes the plain step then and starts a fresh history."""
import numpy as np
import scipy.linalg

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import RCCSDT_DEVICE_DIIS_CHUNK
from src.Base.utils.parallel.collectives import to_host
from src.Solvers.rows import Rows, diis_directory, host_budget_gb

# pyscf.lib.diis: error overlaps and the new iterate are made in blocks of this many elements (its BLOCK_SIZE)
PYSCF_DIIS_BLOCK = 20000000
# pyscf.lib.diis: eigenvalues of the bordered matrix below this mark it near singular
PYSCF_DIIS_SINGULAR = 1e-14


def _blocks(n):
    return ((p, min(p + PYSCF_DIIS_BLOCK, n)) for p in range(0, n, PYSCF_DIIS_BLOCK))


class DIIS:

    def __init__(self, space, convention='pyscf', start_iter=0, store=None, sizes=None, low=None, count=None,
                 reduce=None, xp=np):
        """space: kept iterates. convention: 'pyscf', 'legacy' or 'chunked' (module docstring). start_iter: iterates
        returned unchanged before DIIS starts ('legacy' only). store: directory of a mapped file for the vectors (None:
        host memory). 'chunked' only: sizes (elements of each amplitude array), low (arrays with a float32 history),
        count (arrays in this rank's overlap row), reduce (sum of an overlap row over the ranks), xp (array module of
        the amplitudes)."""
        if convention not in ('pyscf', 'legacy', 'chunked'):
            raise ValueError(f"DIIS convention {convention!r}: 'pyscf', 'legacy' or 'chunked'")
        if convention == 'chunked':
            self._chunked_init(space, sizes, low, count, reduce, xp)
            return
        if convention == 'pyscf' and start_iter:
            raise ValueError("DIIS: the 'pyscf' rule has no warm-up (start_iter is 'legacy' only)")
        self.space, self.convention, self.start_iter, self.store = space, convention, start_iter, store
        self.iter_idx = 0
        self._x = self._e = None
        self._order = []             # 'legacy': slots oldest first
        self._overlaps = np.zeros((0, 0))
        self._head, self._count, self._h = 0, 0, None   # 'pyscf': next slot, kept vectors, bordered matrix

    def _put(self, slot, x, e):
        if self._x is None:
            self._x = Rows(self.space, self.store, x.dtype)
            self._e = Rows(self.space, self.store, e.dtype)
        for rows, v in ((self._x, x), (self._e, e)):
            if slot == len(rows):
                rows.append(v)
            else:
                rows.put(slot, v)

    def update(self, x, error=None):
        """The next iterate from the iterate x and its error vector ('chunked': x the list of arrays after the
        update, overwritten by the next iterate; returns the subspace size)."""
        if self.convention == 'chunked':
            return self._chunked(x)
        if self.convention == 'legacy':
            return self._legacy(x, error)
        return self._pyscf(x, error)

    # ---- 'pyscf' ------------------------------------------------------------------------------------------------
    def _pyscf(self, x, error):
        shape = x.shape
        x, error = x.ravel(), error.ravel()
        if self._head >= self.space:
            self._head = 0
        self._put(self._head, x, error)
        self._count = min(self._count + 1, self.space)
        self._head += 1
        nd = self._count
        dt = self._e[self._head - 1]
        if self._h is None:
            self._h = np.zeros((self.space + 1, self.space + 1), dt.dtype)
            self._h[0, 1:] = self._h[1:, 0] = 1
        for i in range(nd):
            tmp = 0
            dti = self._e[i]
            for p0, p1 in _blocks(dt.size):
                tmp += np.dot(dt[p0:p1].conj(), dti[p0:p1])
            self._h[self._head, i + 1] = tmp
            self._h[i + 1, self._head] = tmp.conjugate()
        return self._extrapolate(nd).reshape(shape)

    def _extrapolate(self, nd):
        h = self._h[:nd + 1, :nd + 1]
        g = np.zeros(nd + 1, h.dtype)
        g[0] = 1
        w, v = scipy.linalg.eigh(h)
        if np.any(abs(w) < PYSCF_DIIS_SINGULAR):
            idx = abs(w) > PYSCF_DIIS_SINGULAR
            c = np.dot(v[:, idx] * (1. / w[idx]), np.dot(v[:, idx].T.conj(), g))
        else:
            c = np.linalg.solve(h, g)
        xnew = None
        for i, ci in enumerate(c[1:]):
            xi = self._x[i]
            if xnew is None:
                xnew = np.zeros(xi.size, c.dtype)
            for p0, p1 in _blocks(xi.size):
                xnew[p0:p1] += xi[p0:p1] * ci
        return xnew

    # ---- 'chunked' ----------------------------------------------------------------------------------------------
    def _chunked_init(self, space, sizes, low, count, reduce, xp):
        self.convention, self.xp = 'chunked', xp
        self.sizes = [int(s) for s in sizes]
        self.low = list(low) if low is not None else [False] * len(self.sizes)
        self.count = list(count) if count is not None else [True] * len(self.sizes)
        self.reduce = reduce
        self.space, self.chunk = space, RCCSDT_DEVICE_DIIS_CHUNK
        self.xs = [[self._mk(np.float32 if lo else np.float64, sz) for sz, lo in zip(self.sizes, self.low)]
                   for _ in range(space)]
        self.es = [[self._mk(np.float32, sz) for sz in self.sizes] for _ in range(space)]
        self.prev = [self._mk(np.float32 if lo else np.float64, sz) for sz, lo in zip(self.sizes, self.low)]
        self.have_prev, self.slots, self.B, self.nupdates = False, [], np.zeros((space, space)), 0

    def _mk(self, dt, n):
        if self.xp is not np:
            import cupyx
            return cupyx.empty_pinned((n,), dtype=dt)
        return np.empty(n, dtype=dt)

    def _chunks(self, arrays):
        for n, (a, s) in enumerate(zip(arrays, self.sizes)):
            flat = a.reshape(-1)
            for i in range(0, s, self.chunk):
                yield n, flat, i, min(self.chunk, s - i)

    @staticmethod
    def _to_host(dev, host_view):
        host_view[...] = to_host(dev)

    def _to_xp(self, host_view):
        return self.xp.asarray(host_view)

    def start(self, arrays):
        """Keep the first iterate ('chunked')."""
        for n, flat, i, m in self._chunks(arrays):
            self._to_host(flat[i:i + m].astype(self.prev[n].dtype), self.prev[n][i:i + m])
        self.have_prev = True

    def _chunked(self, arrays):
        xp = self.xp
        if not self.have_prev:
            self.start(arrays)
            return 0
        slot = len(self.slots) if len(self.slots) < self.space else self.slots.pop(0)
        self.slots.append(slot)
        old = [k for k in self.slots if k != slot]
        rowd = xp.zeros(self.space)
        for n, flat, i, m in self._chunks(arrays):
            x = flat[i:i + m]
            e = x - self._to_xp(self.prev[n][i:i + m]).astype(np.float64)
            e32 = e.astype(np.float32)
            self._to_host(x.astype(self.xs[slot][n].dtype), self.xs[slot][n][i:i + m])
            self._to_host(e32, self.es[slot][n][i:i + m])
            if not self.count[n]:
                continue
            e = e32.astype(np.float64)
            rowd[slot] += xp.dot(e, e)
            for k in old:
                rowd[k] += xp.dot(e, self._to_xp(self.es[k][n][i:i + m]).astype(np.float64))
        row = np.asarray(to_host(rowd))
        if self.reduce is not None:
            row = self.reduce(np.array(row))
        for k in self.slots:
            self.B[slot, k] = self.B[k, slot] = row[k]
        idx = list(self.slots)
        nd = len(idx)
        h = np.zeros((nd + 1, nd + 1))
        h[0, 1:] = h[1:, 0] = 1.0
        h[1:, 1:] = self.B[np.ix_(idx, idx)]
        g = np.zeros(nd + 1)
        g[0] = 1.0
        w_, v = np.linalg.eigh(h)                    # pseudo-inverse, as pyscf.lib.diis
        keep = abs(w_) > 1e-14
        coef = np.dot(v[:, keep] * (1. / w_[keep]), np.dot(v[:, keep].T, g))[1:]
        ks = [(ck, k) for ck, k in zip(coef, idx) if k != slot]
        for n, flat, i, m in self._chunks(arrays):
            if self.low[n]:
                latest32 = flat[i:i + m].astype(np.float32).astype(np.float64)
                acc = flat[i:i + m].astype(np.float64)
                for ck, k in ks:
                    acc += ck * (self._to_xp(self.xs[k][n][i:i + m]).astype(np.float64) - latest32)
            else:
                acc = coef[idx.index(slot)] * flat[i:i + m]
                for ck, k in ks:
                    acc += ck * self._to_xp(self.xs[k][n][i:i + m])
            flat[i:i + m] = acc
            self._to_host(acc.astype(self.prev[n].dtype), self.prev[n][i:i + m])
        self.nupdates += 1
        return nd

    # ---- 'legacy' -----------------------------------------------------------------------------------------------
    def _legacy(self, iterate, error):
        if self.iter_idx < self.start_iter:
            self.iter_idx += 1
            return iterate
        self.iter_idx += 1
        if len(self._order) < self.space:
            slot = len(self._order)
        else:
            slot = self._order.pop(0)
            self._overlaps = self._overlaps[1:, 1:]
        self._put(slot, np.asarray(iterate), np.asarray(error))
        self._order.append(slot)
        dim = len(self._order)
        b = np.zeros((dim, dim))
        b[:dim - 1, :dim - 1] = self._overlaps
        new = self._e[slot]
        for i in range(dim):
            b[i, dim - 1] = self._edot(self._e[self._order[i]], new)
            b[dim - 1, i] = b[i, dim - 1]
        self._overlaps = b
        b = np.hstack((self._overlaps, -1 * np.ones((dim, 1))))
        b = np.vstack((b, -1 * np.ones((1, dim + 1))))
        b[-1, -1] = 0
        rhs = np.zeros((dim + 1, 1))
        rhs[-1, 0] = -1
        c = np.linalg.solve(b, rhs)
        first = self._x[self._order[0]]
        new_iterate = np.zeros(first.shape, first.dtype)
        for ii in range(dim):
            new_iterate += c[ii] * self._x[self._order[ii]]
        return new_iterate

    @staticmethod
    def _edot(e1, e2):
        """Dot product of two error vectors or matrices."""
        if len(e1.shape) == 1 and len(e2.shape) == 1:
            return e1.dot(e2)
        elif e1.shape[1] == 1 and e2.shape[1] == 1:
            return e1.T.dot(e2)
        elif len(e1.shape) == 2 and len(e2.shape) == 2 and e1.shape == e2.shape:
            return np.einsum('ij,ij', e1, e2)  # Tr[e1.T @ e2]
        else:
            raise TypeError("Can't take dot of this type of error vec")


def update_or_restart(diis, x, error, restart, label):
    """diis.update(x, error) and the DIIS, or x itself and restart() (a fresh DIIS) when the extrapolation raises
    numpy.linalg.LinAlgError. Near convergence the error overlaps fall to 1e-16 against the border of 1 and LAPACK's
    eigh can fail on that well-defined bordered matrix (an hps CC2 ground state). A run whose
    extrapolation never fails is unchanged to the bit. `label` names the iteration in the 'diis_restarted' warning."""
    try:
        return diis.update(x, error), diis
    except np.linalg.LinAlgError as err:
        flag('diis_restarted', f'{label}: DIIS extrapolation failed ({err}); plain step taken, history restarted',
             RuntimeWarning, stacklevel=2)
        return x, restart()


def make_diis(num, size, log=None):
    """The 'pyscf' DIIS of a CCSD-type ground state whose amplitude vectors have `size` elements: num.diis_space steps
    of an amplitude and an error vector, in host memory while the 2 x diis_space vectors fit host_budget_gb(), else
    in a mapped file of diis_directory(num.diis_dir) (deleted with the DIIS). The same values either way: the bits do
    not change. The choice and the path are logged (a CCSD vector at o 33, v 816 is 5.8 GB: 16 of them filled the
    host at the sixth iteration of anthracene aug-cc-pVTZ)."""
    need, budget = 2.0 * num.diis_space * 8.0 * size / 1e9, host_budget_gb()
    store = None if need <= budget else diis_directory(getattr(num, 'diis_dir', None))
    if log is not None:
        where = 'in memory' if store is None else f'in a file of {store}'
        log(f'DIIS history: {need:.1f} GB ({2 * num.diis_space} vectors) against {budget:.1f} GB of host memory: '
            f'{where}')
    return DIIS(num.diis_space, store=store)


def diis_host_gb(diis, size):
    """GB of host memory a DIIS of make_diis keeps for vectors of `size` elements at its full history (none when its
    vectors are in a mapped file)."""
    return 0.0 if diis.store is not None else 2.0 * diis.space * 8.0 * size / 1e9
