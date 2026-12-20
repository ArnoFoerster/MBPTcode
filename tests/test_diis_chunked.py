"""Solvers.DIIS, rule 'chunked' (the device CCSDT ground state): the same bits as the host-history DIIS it replaced.

Gated, on numpy: a frozen copy of that DIIS (`Reference`, below, as the device CCSDT ground state ran it before it
became a rule of Solvers.DIIS) and DIIS(convention='chunked') take the same sequence of amplitude lists and give
the same next iterates and subspace sizes, bit for bit, past a full subspace:
  * three arrays (T1, T2, T3 shapes), chunks smaller than an array (several chunks per array and a short last one);
  * the T3 history in float32 (`low`), as with Numerics.ccsdt.fp32_t3_diis;
  * overlap rows counted on one rank only and summed over two ranks (`count`, `reduce`), as with the T3 rows split.
The other two rules are untouched by 'chunked' (their tests: test_scaled_diis, the CC ground states).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import src.Solvers.diis as diis_module
from src.Solvers.diis import DIIS

CHUNK = 7          # elements per chunk here: several chunks per array, a short last one
SHAPES = [(3, 5), (3, 3, 5, 5), (4, 5, 5, 5)]
SPACE = 4
STEPS = 9          # past a full subspace: slots reused


class Reference:
    """The host-history DIIS of the device CCSDT ground state before it became Solvers.DIIS 'chunked', numpy only:
    the arithmetic copied unchanged (pinned buffers and device transfers dropped, which numpy never took)."""

    def __init__(self, sizes, space, low=None, count=None, reduce=None):
        self.sizes = [int(s) for s in sizes]
        self.low = list(low) if low is not None else [False] * len(self.sizes)
        self.count = list(count) if count is not None else [True] * len(self.sizes)
        self.reduce = reduce
        self.space, self.chunk = space, CHUNK
        self.xs = [[np.empty(sz, np.float32 if lo else np.float64) for sz, lo in zip(self.sizes, self.low)]
                   for _ in range(space)]
        self.es = [[np.empty(sz, np.float32) for sz in self.sizes] for _ in range(space)]
        self.prev = [np.empty(sz, np.float32 if lo else np.float64) for sz, lo in zip(self.sizes, self.low)]
        self.have_prev, self.slots, self.B = False, [], np.zeros((space, space))

    def _segments(self, arrays):
        for n, (a, s) in enumerate(zip(arrays, self.sizes)):
            flat = a.reshape(-1)
            for i in range(0, s, self.chunk):
                yield n, flat, i, min(self.chunk, s - i)

    def store_prev(self, arrays):
        for n, flat, i, m in self._segments(arrays):
            self.prev[n][i:i + m] = flat[i:i + m].astype(self.prev[n].dtype)
        self.have_prev = True

    def update(self, arrays):
        if not self.have_prev:
            self.store_prev(arrays)
            return 0
        slot = len(self.slots) if len(self.slots) < self.space else self.slots.pop(0)
        self.slots.append(slot)
        old = [k for k in self.slots if k != slot]
        rowd = np.zeros(self.space)
        for n, flat, i, m in self._segments(arrays):
            x = flat[i:i + m]
            e = x - self.prev[n][i:i + m].astype(np.float64)
            e32 = e.astype(np.float32)
            self.xs[slot][n][i:i + m] = x.astype(self.xs[slot][n].dtype)
            self.es[slot][n][i:i + m] = e32
            if not self.count[n]:
                continue
            e = e32.astype(np.float64)
            rowd[slot] += np.dot(e, e)
            for k in old:
                rowd[k] += np.dot(e, self.es[k][n][i:i + m].astype(np.float64))
        row = np.array(rowd)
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
        w_, v = np.linalg.eigh(h)
        keep = abs(w_) > 1e-14
        coef = np.dot(v[:, keep] * (1. / w_[keep]), np.dot(v[:, keep].T, g))[1:]
        ks = [(ck, k) for ck, k in zip(coef, idx) if k != slot]
        for n, flat, i, m in self._segments(arrays):
            if self.low[n]:
                latest32 = flat[i:i + m].astype(np.float32).astype(np.float64)
                acc = flat[i:i + m].astype(np.float64)
                for ck, k in ks:
                    acc += ck * (self.xs[k][n][i:i + m].astype(np.float64) - latest32)
            else:
                acc = coef[idx.index(slot)] * flat[i:i + m]
                for ck, k in ks:
                    acc += ck * self.xs[k][n][i:i + m]
            flat[i:i + m] = acc
            self.prev[n][i:i + m] = acc.astype(self.prev[n].dtype)
        return nd


def iterates(seed):
    """A contracting fixed-point sequence of amplitude lists (deterministic)."""
    rng = np.random.default_rng(seed)
    x = [rng.standard_normal(s) for s in SHAPES]
    target = [rng.standard_normal(s) for s in SHAPES]
    for _ in range(STEPS):
        x = [0.6 * a + 0.4 * t + 1e-3 * rng.standard_normal(a.shape) for a, t in zip(x, target)]
        yield [a.copy() for a in x]


def run(make, seed, start_first=True):
    out = []
    d = None
    for step, x in enumerate(iterates(seed)):
        if d is None:
            d = make([a.size for a in x])
            if start_first:
                (d.start if isinstance(d, DIIS) else d.store_prev)(x)
                continue
        nd = d.update(x)
        out.append((nd, [a.copy() for a in x]))
    return out


def same(a, b):
    assert len(a) == len(b)
    for (na, xa), (nb, xb) in zip(a, b):
        assert na == nb
        for u, v in zip(xa, xb):
            assert u.dtype == v.dtype and np.array_equal(u, v)


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    monkeypatch.setattr(diis_module, 'RCCSDT_DEVICE_DIIS_CHUNK', CHUNK)


@pytest.mark.parametrize('low', [[False, False, False], [False, False, True]])
def test_chunked_is_the_old_host_diis(low):
    want = run(lambda sizes: Reference(sizes, SPACE, low=low), seed=3)
    got = run(lambda sizes: DIIS(SPACE, convention='chunked', sizes=sizes, low=low), seed=3)
    same(want, got)
    assert want[-1][0] == SPACE


def test_chunked_rows_summed_over_ranks():
    """count/reduce as on rank 0 of a split run whose other rank adds a fixed row: the same bits."""
    other = np.linspace(0.1, 0.4, SPACE) * 1e-6

    def reduce(row):
        return row + other

    kw = dict(low=[False, False, True], count=[True, True, True], reduce=reduce)
    want = run(lambda sizes: Reference(sizes, SPACE, **kw), seed=5)
    got = run(lambda sizes: DIIS(SPACE, convention='chunked', sizes=sizes, **kw), seed=5)
    same(want, got)
    kw = dict(count=[False, False, True], reduce=reduce)
    same(run(lambda sizes: Reference(sizes, SPACE, **kw), seed=7),
         run(lambda sizes: DIIS(SPACE, convention='chunked', sizes=sizes, **kw), seed=7))


def test_first_update_keeps_the_iterate():
    """Without start(), the first update keeps the iterate and returns 0, as before."""
    same(run(lambda sizes: Reference(sizes, SPACE), seed=11, start_first=False),
         run(lambda sizes: DIIS(SPACE, convention='chunked', sizes=sizes), seed=11, start_first=False))


def test_unknown_convention_names_all_three():
    with pytest.raises(ValueError, match="'pyscf', 'legacy' or 'chunked'"):
        DIIS(3, convention='other')
