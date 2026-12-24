# Parts of this file are ports of PySCF (https://github.com/pyscf/pyscf): the CUDA kernels in KERNEL_SRC from
# pyscf/lib/ccsdt/rccsdt.c, and the per-iteration steps from pyscf/cc/rccsdt.py (authors Yu Jin and Huanchen Zhai).
# Modified as described in the module docstring and in NOTICE.
#
# Copyright 2014-2025 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Closed-shell CCSDT ground state on an array module (numpy, or cupy for a GPU): pyscf's RCCSDT (pyscf.cc.rccsdt,
T3 stored for occupied triples i <= j <= k only) run unchanged on a copy of its module namespace with some globals
replaced (`PYSCF_NS`; pyscf's module itself is never changed), as the ground-state source of the restricted
IP/EA-EOM-CCSDT sectors (`EOMCC(mf, ground_state=...)`, `eom.ip_ea_device.PackedT3`).

* Globals of the copy: `np` -> the namespace of the array module of `device_mode(xp)` (dtypes from numpy), `lib` ->
  pyscf.lib with einsum, direct_sum and tag_array on that module, `_einsum` -> an einsum with the out/alpha/beta
  convention of pyscf's.
* The six libccsdt routines (unpack a T3 block, accumulate it back, the spin summation) are CUDA kernels with the
  index arithmetic of pyscf's C code (`KERNEL_SRC`, compiled with --fmad=false), each checked once per device
  against pyscf's own routine (`check_kernels`); with numpy they are pyscf's routines.
* Per iteration: pyscf's intermediates and residual functions as they are; the steps that act on whole packed
  arrays are done row by row (a row: one occupied triple, nvir^3 numbers): symmetrization over equal occupied
  indices, the P3_full spin summation, purification, the orbital-energy denominators (`finalize_r3`). Same
  operations, same order as pyscf's update_amps_rccsdt_tri_.
* T1 dressing of <pq|rs>: pyscf's four transformations with one nmo^4 array on the device; the bare integrals may
  stay in host memory (`HostERI`).
* The CC loop (`_cc_loop`) replaces pyscf's: Pulay DIIS with the history in host memory (`Solvers.DIIS`, rule
  'chunked', pinned on a device), chunk by chunk, so the device holds no copy of it. T3 entries of that history in
  float32 only when the caller asks (`Numerics.ccsdt.fp32_t3_diis`, default off); the run then says so in a
  named flag and in its record.
  Convergence is decided by the float64 update either way.

* Several ranks (`from_mf(..., comm=...)`, one rank per device): the packed T3 and R3 are stored by rows, slab r
  on rank r, read and written by every rank (`RowSlabs`: CUDA IPC between processes, shared memory between the
  numpy rank threads of a SimulatedComm group). Work split (`RankSplit`, guards inserted into pyscf's own functions):
  every R3 output block has one owner rank that writes it; the T3 -> R1/R2 and T3 -> intermediates sums are split
  and added over the ranks; finalization, t3 += r3, norms and the DIIS history on each rank's own rows, the DIIS
  B matrix summed over the ranks. T1/T2 are replicated. One block size serves every loop nest.

On numpy the energy equals pyscf's CPU RCCSDT to the convergence tolerance (the DIIS history is kept differently,
the fixed point is the same); one rank runs the same arithmetic with or without the rank split code.
"""
import contextlib
import threading
import time
import types
from math import comb

import numpy as np
import pyscf
import pyscf.lib
from pyscf.lib import logger
from pyscf.cc import rccsdt

from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import Numerics
from src.Base.numerics.constants import (RCCSDT_DEVICE_DIIS_CHUNK, RCCSDT_DEVICE_ERI_BLOCK_BYTES,
                                         RCCSDT_DEVICE_ROW_CHUNK, RCCSDT_DEVICE_SPLIT_BLKSIZE)
from src.Base.utils.parallel.collectives import to_host
from src.Solvers.diis import DIIS

# pyscf's own routines: the numpy path, and the reference of the kernel check. The route follows pyscf 2.13's
# compute_r3_tri, which calls all six; pyscf 2.14 removed the single-pair two and rewrote compute_r3_tri around
# them, so there the module still imports and the route refuses, naming them (`require_pyscf_routines`).
PYSCF_ROUTINES = ('unpack_t3_tri2block_', 'unpack_t3_tri2single_pair_', 'unpack_t3_tri2block_pair_',
                  'accumulate_t3_block2tri_', 'accumulate_t3_single2tri_', 't3_spin_summation_inplace_')
ORIG = {k: getattr(rccsdt, k) for k in PYSCF_ROUTINES if hasattr(rccsdt, k)}
#: The routines of PYSCF_ROUTINES this pyscf lacks (empty on the pyscf the route follows).
MISSING_ROUTINES = tuple(k for k in PYSCF_ROUTINES if k not in ORIG)


class PyscfRoutinesMissing(RuntimeError):
    """The installed pyscf lacks routines of pyscf.cc.rccsdt that the device RCCSDT route calls."""


def require_pyscf_routines(names=None):
    """Refuse (`PyscfRoutinesMissing`) where this pyscf lacks any of `names` (None: every routine the route calls,
    PYSCF_ROUTINES), naming them; the route follows pyscf 2.13's compute_r3_tri."""
    missing = [k for k in (PYSCF_ROUTINES if names is None else names) if k not in ORIG]
    if missing:
        raise PyscfRoutinesMissing(
            f'pyscf {pyscf.__version__} has no pyscf.cc.rccsdt.{", ".join(missing)}: the device RCCSDT route follows '
            f'pyscf 2.13\'s compute_r3_tri, which calls them (pyscf 2.14 inlined them into a rewritten one); run it '
            f'with pyscf 2.13')


def _orig(name):
    """pyscf's routine `name`, refused by name where this pyscf lacks it."""
    require_pyscf_routines((name,))
    return ORIG[name]

# the array module of the active device_mode (process-wide, so one at a time)
_ACTIVE = {'xp': np}


def _xp():
    return _ACTIVE['xp']


def _on_device():
    return _xp() is not np


class RCCSDTNotConverged(RuntimeWarning):
    """The device RCCSDT stopped at its cycle cap above its tolerances."""


class FP32T3DIIS(RuntimeWarning):
    """The device RCCSDT kept the T3 part of its DIIS history in float32 (opt-in)."""


class FP32T3Storage(RuntimeWarning):
    """The device RCCSDT stored its packed T3 and R3 in float32 (opt-in); every operation on them runs in float64."""


# ----------------------------------------------------------------------------------------------------------------
# CUDA kernels: index arithmetic of pyscf/lib/ccsdt/rccsdt.c on one contiguous packed array
# ----------------------------------------------------------------------------------------------------------------
KERNEL_SRC = r'''
typedef long long ll;
// ST: storage type of the packed array (double, or float with -DST=float); every value read is widened to double,
// every value written is rounded once from double
#ifndef ST
#define ST double
#endif
// element p of a packed array stored as consecutive slabs of `slab` elements (one slab: an ordinary array)
__device__ __forceinline__ ST* slab_ptr(const unsigned long long* ptrs, ll slab, ll p) {
    return ((ST*) ptrs[p / slab]) + (p % slab);
}
__device__ __constant__ int TP[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};

// source offset (within the nvir^3 row) of destination element (x, y, z) under permutation s:
// the C routines scatter src[a,b,c] -> dst[abc[perm0], abc[perm1], abc[perm2]]
__device__ __forceinline__ ll src_off(int s, ll x, ll y, ll z, ll nv) {
    ll abc[3];
    abc[TP[s][0]] = x; abc[TP[s][1]] = y; abc[TP[s][2]] = z;
    return (abc[0] * nv + abc[1]) * nv + abc[2];
}

#define MAP(sym, x, y, z) map[(((ll)(sym) * nocc + (x)) * nocc + (y)) * nocc + (z)]
#define MASK(sym, x, y, z) mask[(((ll)(sym) * nocc + (x)) * nocc + (y)) * nocc + (z)]

extern "C" __global__
void r_unpack_block(const unsigned long long* ptrs, ll slab, double* blk, const ll* map, const bool* mask,
                    ll i0, ll i1, ll j0, ll j1, ll k0, ll k1, ll nocc, ll nv, ll bi, ll bj, ll bk, int pair) {
    const ll nv3 = nv * nv * nv;
    const ll ni = i1 - i0, nj = j1 - j0, nk = k1 - k0;
    const ll total = ni * nj * nk * nv3;
    const int tmp_idx[6] = {5, 3, 4, 1, 2, 0};
    const int trans_idx[6] = {1, 0, 3, 2, 5, 4};
    for (ll t = blockIdx.x * (ll)blockDim.x + threadIdx.x; t < total; t += (ll)gridDim.x * blockDim.x) {
        ll r = t % nv3, q = t / nv3;
        ll lk = q % nk; q /= nk;
        ll lj = q % nj; ll li = q / nj;
        ll i = i0 + li, j = j0 + lj, k = k0 + lk;
        ll z = r % nv, y = (r / nv) % nv, x = r / (nv * nv);
        int s = 0;
        while (s < 6 && !MASK(s, i, j, k)) s++;
        double v = 0.0;
        if (s < 6) v = (double) *slab_ptr(ptrs, slab, MAP(s, i, j, k) * nv3 + src_off(s, x, y, z, nv));
        if (pair) {
            int s2 = 0;
            while (s2 < 6 && !MASK(tmp_idx[s2], i, j, k)) s2++;
            if (s2 < 6) v += (double) *slab_ptr(ptrs, slab, MAP(tmp_idx[s2], i, j, k) * nv3
                                                + src_off(trans_idx[s2], x, y, z, nv));
        }
        blk[((li * bj + lj) * bk + lk) * nv3 + r] = v;
    }
}

extern "C" __global__
void r_unpack_single_pair(const unsigned long long* ptrs, ll slab, double* blk, const ll* map, const bool* mask,
                          ll i, ll j, ll k, ll nocc, ll nv) {
    const ll nv3 = nv * nv * nv;
    const int tmp2[6] = {2, 4, 0, 5, 1, 3};
    int s = 0;
    while (s < 6 && !MASK(s, i, j, k)) s++;
    int s2 = 0;
    while (s2 < 6 && !MASK(tmp2[s2], i, j, k)) s2++;
    const ll p1 = MAP(s, i, j, k) * nv3, p2 = MAP(tmp2[s2], i, j, k) * nv3;
    for (ll r = blockIdx.x * (ll)blockDim.x + threadIdx.x; r < nv3; r += (ll)gridDim.x * blockDim.x) {
        ll z = r % nv, y = (r / nv) % nv, x = r / (nv * nv);
        blk[r] = (double) *slab_ptr(ptrs, slab, p1 + src_off(s, x, y, z, nv))
               + (double) *slab_ptr(ptrs, slab, p2 + src_off(tmp2[s2], x, y, z, nv));
    }
}

extern "C" __global__
void r_accumulate_block(const unsigned long long* ptrs, ll slab, const double* blk, const ll* map,
                        ll i0, ll i1, ll j0, ll j1, ll k0, ll k1, ll nocc, ll nv, ll bi, ll bj, ll bk,
                        double alpha, double beta) {
    const ll nv3 = nv * nv * nv;
    const ll ni = i1 - i0, nj = j1 - j0, nk = k1 - k0;
    const ll total = ni * nj * nk * nv3;
    for (ll t = blockIdx.x * (ll)blockDim.x + threadIdx.x; t < total; t += (ll)gridDim.x * blockDim.x) {
        ll r = t % nv3, q = t / nv3;
        ll lk = q % nk; q /= nk;
        ll lj = q % nj; ll li = q / nj;
        ll i = i0 + li, j = j0 + lj, k = k0 + lk;
        if (j > k || i > j) continue;
        ST* d = slab_ptr(ptrs, slab, MAP(0, i, j, k) * nv3 + r);
        double b = blk[((li * bj + lj) * bk + lk) * nv3 + r];
        *d = (ST) ((beta == 0.0) ? alpha * b : beta * (double) (*d) + alpha * b);
    }
}

extern "C" __global__
void r_accumulate_single(const unsigned long long* ptrs, ll slab, const double* blk, const ll* map,
                         ll i, ll j, ll k, ll nocc, ll nv, double alpha, double beta) {
    const ll nv3 = nv * nv * nv;
    const ll p = MAP(0, i, j, k) * nv3;
    for (ll r = blockIdx.x * (ll)blockDim.x + threadIdx.x; r < nv3; r += (ll)gridDim.x * blockDim.x) {
        ST* d = slab_ptr(ptrs, slab, p + r);
        *d = (ST) ((beta == 0.0) ? alpha * blk[r] : beta * (double) (*d) + alpha * blk[r]);
    }
}

// t3_spin_summation_inplace_ of rccsdt.c on nrows contiguous rows: one thread per a >= b >= c
extern "C" __global__
void r_spin_sum(double* A, ll nrows, ll nv, double p0, double p1, double p2, double p3, double p4,
                double alpha, double beta) {
    const ll nvv = nv * nv, nv3 = nvv * nv;
    const ll total = nrows * nv3;
    for (ll t = blockIdx.x * (ll)blockDim.x + threadIdx.x; t < total; t += (ll)gridDim.x * blockDim.x) {
        ll r = t % nv3, h = (t / nv3) * nv3;
        ll c = r % nv, b = (r / nv) % nv, a = r / nvv;
        if (!(a >= b && b >= c)) continue;
        double* X = A + h;
        if (a > b && b > c) {
            ll i1 = a * nvv + b * nv + c, i2 = c * nvv + b * nv + a, i3 = a * nvv + c * nv + b;
            ll i4 = b * nvv + a * nv + c, i5 = b * nvv + c * nv + a, i6 = c * nvv + a * nv + b;
            double T0 = p0 * X[i1] + p1 * X[i2] + p2 * X[i4];
            double T1 = p0 * X[i2] + p1 * X[i1] + p2 * X[i5];
            double T2 = p0 * X[i3] + p1 * X[i5] + p2 * X[i6];
            double T3 = p0 * X[i4] + p1 * X[i6] + p2 * X[i1];
            double T4 = p0 * X[i5] + p1 * X[i3] + p2 * X[i2];
            double T5 = p0 * X[i6] + p1 * X[i4] + p2 * X[i3];
            X[i1] = beta * X[i1] + alpha * (p3 * T0 + p4 * T2);
            X[i2] = beta * X[i2] + alpha * (p3 * T1 + p4 * T5);
            X[i3] = beta * X[i3] + alpha * (p3 * T2 + p4 * T0);
            X[i4] = beta * X[i4] + alpha * (p3 * T3 + p4 * T4);
            X[i5] = beta * X[i5] + alpha * (p3 * T4 + p4 * T3);
            X[i6] = beta * X[i6] + alpha * (p3 * T5 + p4 * T1);
        } else if (a > b && b == c) {
            ll i1 = a * nvv + b * nv + b, i2 = b * nvv + b * nv + a, i4 = b * nvv + a * nv + b;
            double T0 = p0 * X[i1] + p1 * X[i2] + p2 * X[i4];
            double T1 = p0 * X[i2] + p1 * X[i1] + p2 * X[i2];
            double T2 = p0 * X[i4] + p1 * X[i4] + p2 * X[i1];
            X[i1] = beta * X[i1] + alpha * (p3 * T0 + p4 * T0);
            X[i2] = beta * X[i2] + alpha * (p3 * T1 + p4 * T2);
            X[i4] = beta * X[i4] + alpha * (p3 * T2 + p4 * T1);
        } else if (a == b && b > c) {
            ll i1 = a * nvv + a * nv + c, i2 = c * nvv + a * nv + a, i3 = a * nvv + c * nv + a;
            double T0 = p0 * X[i1] + p1 * X[i2] + p2 * X[i1];
            double T1 = p0 * X[i2] + p1 * X[i1] + p2 * X[i3];
            double T2 = p0 * X[i3] + p1 * X[i3] + p2 * X[i2];
            X[i1] = beta * X[i1] + alpha * (p3 * T0 + p4 * T2);
            X[i2] = beta * X[i2] + alpha * (p3 * T1 + p4 * T1);
            X[i3] = beta * X[i3] + alpha * (p3 * T2 + p4 * T0);
        } else {
            ll i1 = a * nvv + a * nv + a;
            double T0 = p0 * X[i1] + p1 * X[i1] + p2 * X[i1];
            X[i1] = beta * X[i1] + alpha * (p3 * T0 + p4 * T0);
        }
    }
}

// row q holds occupied triple occ[q] = (i, j, k): R[q, a, b, c] /= eia[i, a] + eia[j, b] + eia[k, c]
extern "C" __global__
void r_divide_rows(double* R, ll nrows, ll nv, const ll* occ, const double* eia) {
    const ll nv3 = nv * nv * nv;
    const ll total = nrows * nv3;
    for (ll t = blockIdx.x * (ll)blockDim.x + threadIdx.x; t < total; t += (ll)gridDim.x * blockDim.x) {
        ll r = t % nv3, q = t / nv3;
        ll c = r % nv, b = (r / nv) % nv, a = r / (nv * nv);
        ll i = occ[3 * q], j = occ[3 * q + 1], k = occ[3 * q + 2];
        R[t] /= eia[i * nv + a] + eia[j * nv + b] + eia[k * nv + c];
    }
}
'''

_MODULES = {}
_CHECKED = set()


def _kern(name, store=np.float64):
    """Kernel `name` of the module for packed arrays stored as `store` (float64 or float32), compiled once per
    device and storage type; every kernel is checked once per device (check_kernels) when the first is built."""
    import cupy
    dev = cupy.cuda.runtime.getDevice()
    store = np.dtype(store)
    mod = _MODULES.get((dev, store))
    if mod is None:
        opts = ('-std=c++14', '--fmad=false') + (('-DST=float',) if store == np.float32 else ())
        mod = _MODULES[(dev, store)] = cupy.RawModule(code=KERNEL_SRC, options=opts)
        if dev not in _CHECKED:
            _CHECKED.add(dev)
            check_kernels()
    return mod.get_function(name)


def _launch(name, total, args, store=np.float64):
    if total <= 0:
        return
    threads = 256
    blocks = int(min((total + threads - 1) // threads, 65535 * 8))
    _kern(name, store)((blocks,), (threads,), args)


def _ll(x):
    return np.int64(x)


_TABLES = {}


def _dev(a):
    """Device copy of a host index table (tri2block map / mask), cached per host array."""
    key = (id(a), a.__array_interface__['data'][0], a.shape)
    d = _TABLES.get(key)
    if d is None:
        if len(_TABLES) > 16:
            _TABLES.clear()
        d = _TABLES[key] = (_xp().asarray(a), a)        # the host array kept alive, so its id stays unique
    return d[0]


def _contiguous(a, what):
    if a.dtype != np.float64 or not a.flags.c_contiguous:
        raise ValueError(f'{what} must be a contiguous float64 array (a copy would lose the writes)')


_PTRS = {}


def _pointer_table(t3):
    """(device table of slab pointers, slab length in elements) of a packed array: its row slabs (RowSlabs) or one
    contiguous array (one slab)."""
    if isinstance(t3, RowSlabs):
        return t3.ptr_table, t3.slab_len
    _contiguous(t3, 'packed T3')
    tab = _PTRS.get(t3.data.ptr)
    if tab is None:
        if len(_PTRS) > 64:
            _PTRS.clear()
        tab = _PTRS[t3.data.ptr] = _xp().asarray(np.array([t3.data.ptr], dtype=np.uint64))
    return tab, max(t3.size, 1)


def _host_whole(t3):
    """The packed array pyscf's host routines work on: the array itself, or the shared array of row slabs."""
    return t3.whole if isinstance(t3, RowSlabs) else t3


def _store(t3):
    """Storage dtype of a packed array (RowSlabs: its slabs')."""
    return t3.store if isinstance(t3, RowSlabs) else np.dtype(t3.dtype)


def _host_read(t3):
    """pyscf's host routines read float64: a float32 packed array is read through a float64 copy (small systems)."""
    w = _host_whole(t3)
    return w if w.dtype == np.float64 else w.astype(np.float64)


def _host_accumulate(name, t3, rows, *args):
    """pyscf's host accumulate routine on a float32 packed array: run on a float64 copy, then the rows it writes
    rounded back (each row has one writer: the copy's other rows, read while other rank threads write them, are
    dropped)."""
    w = _host_whole(t3)
    if w.dtype == np.float64:
        return _orig(name)(w, *args)
    w64 = w.astype(np.float64)
    _orig(name)(w64, *args)
    w[rows] = w64[rows]
    return t3


def _block_rows(map_, i0, i1, j0, j1, k0, k1):
    """Rows (i <= j <= k) of the packed array that a block accumulate writes."""
    i, j, k = np.ix_(np.arange(i0, i1), np.arange(j0, j1), np.arange(k0, k1))
    keep = (i <= j) & (j <= k)
    return map_[0, i0:i1, j0:j1, k0:k1][keep]


# ---- pyscf's signatures --------------------------------------------------------------------------------------
def unpack_t3_tri2block_(t3, t3_blk, map_, mask, i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k):
    if not _on_device():
        return _orig('unpack_t3_tri2block_')(_host_read(t3), t3_blk, map_, mask, i0, i1, j0, j1, k0, k1, nocc, nvir,
                                            blk_i, blk_j, blk_k)
    tab, slab = _pointer_table(t3)
    _contiguous(t3_blk, 'T3 block')
    _launch('r_unpack_block', (i1 - i0) * (j1 - j0) * (k1 - k0) * nvir ** 3,
            (tab, _ll(slab), t3_blk, _dev(map_), _dev(mask), *map(_ll, (i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k)),
             np.int32(0)), _store(t3))
    return t3_blk


def unpack_t3_tri2block_pair_(t3, t3_blk, map_, mask, i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k):
    if not _on_device():
        return _orig('unpack_t3_tri2block_pair_')(_host_read(t3), t3_blk, map_, mask, i0, i1, j0, j1, k0, k1, nocc, nvir,
                                                 blk_i, blk_j, blk_k)
    tab, slab = _pointer_table(t3)
    _contiguous(t3_blk, 'T3 block')
    _launch('r_unpack_block', (i1 - i0) * (j1 - j0) * (k1 - k0) * nvir ** 3,
            (tab, _ll(slab), t3_blk, _dev(map_), _dev(mask), *map(_ll, (i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k)),
             np.int32(1)), _store(t3))
    return t3_blk


def unpack_t3_tri2single_pair_(t3, t3_blk, map_, mask, i0, j0, k0, nocc, nvir):
    if not _on_device():
        return _orig('unpack_t3_tri2single_pair_')(_host_read(t3), t3_blk, map_, mask, i0, j0, k0, nocc, nvir)
    tab, slab = _pointer_table(t3)
    _contiguous(t3_blk, 'T3 block')
    _launch('r_unpack_single_pair', nvir ** 3,
            (tab, _ll(slab), t3_blk, _dev(map_), _dev(mask), *map(_ll, (i0, j0, k0, nocc, nvir))), _store(t3))
    return t3_blk


def accumulate_t3_block2tri_(t3, t3_blk, map_, i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k, alpha, beta):
    if not _on_device():
        return _host_accumulate('accumulate_t3_block2tri_', t3, _block_rows(map_, i0, i1, j0, j1, k0, k1), t3_blk,
                                map_, i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k, alpha, beta)
    if j1 < i0 or k1 < j0:
        return t3
    tab, slab = _pointer_table(t3)
    _contiguous(t3_blk, 'T3 block')
    _launch('r_accumulate_block', (i1 - i0) * (j1 - j0) * (k1 - k0) * nvir ** 3,
            (tab, _ll(slab), t3_blk, _dev(map_), *map(_ll, (i0, i1, j0, j1, k0, k1, nocc, nvir, blk_i, blk_j, blk_k)),
             np.float64(alpha), np.float64(beta)), _store(t3))
    return t3


def accumulate_t3_single2tri_(t3, t3_blk, map_, i0, j0, k0, nocc, nvir, alpha, beta):
    if not _on_device():
        return _host_accumulate('accumulate_t3_single2tri_', t3, [map_[0, i0, j0, k0]], t3_blk, map_, i0, j0, k0,
                                nocc, nvir, alpha, beta)
    tab, slab = _pointer_table(t3)
    _contiguous(t3_blk, 'T3 block')
    _launch('r_accumulate_single', nvir ** 3,
            (tab, _ll(slab), t3_blk, _dev(map_), *map(_ll, (i0, j0, k0, nocc, nvir)), np.float64(alpha), np.float64(beta)),
            _store(t3))
    return t3


_PATTERNS = {'P3_full': (1., 1., 1., 1., 1.), 'P3_422': (2., -1., -1., 2., -1.), 'P3_201': (2., -1., -1., 1., 0.)}


def t3_spin_summation_inplace_(A, nocc3, nvir, pattern, alpha=1.0, beta=0.0):
    if not _on_device():
        return _orig('t3_spin_summation_inplace_')(A, nocc3, nvir, pattern, alpha, beta)
    _contiguous(A, 'spin-summed array')
    _launch('r_spin_sum', nocc3 * nvir ** 3, (A, _ll(nocc3), _ll(nvir), *map(np.float64, _PATTERNS[pattern]),
                                              np.float64(alpha), np.float64(beta)))
    return A


def _separate_steps(routine, x, alpha, beta):
    """numpy reference of a pyscf routine that does x <- beta*x + alpha*y on some entries of x, with the product
    and the sum as separate roundings, as the CUDA kernels (--fmad=false) do them. pyscf's own C code may be
    compiled with fused multiply-add (the x86 conda-forge build of pyscf 2.13.1 is), so it is not the reference for
    that one operation. `routine(array, alpha, beta)` is pyscf's routine on a copy of x. The values y come from
    pyscf's routine itself (alpha 1, beta 0: 0*x + 1*y is exact with or without FMA), the entries it touches from
    alpha 0, beta 2; the sums inside the spin summation have exact products (pattern weights 2, 1, 0, -1), so they
    do not depend on FMA either."""
    y = x.copy()
    routine(y, 1.0, 0.0)
    hit = x.copy()
    routine(hit, 0.0, 2.0)
    touched = hit != x
    out = x.copy()
    out[touched] = beta * x[touched] + alpha * y[touched]
    return out


def _spin_sum_reference(x, nvir, pattern, alpha, beta):
    """t3_spin_summation_inplace_ of pyscf's rccsdt.c written out in python, in the C source's order and with every
    product and sum rounded separately: `r_spin_sum` is a transcription of that source (checked bitwise on an H100
    against it, 3 patterns, nvir 3 and 18, five launches identical). pyscf's compiled routine is not the bar for it:
    the x86 build of pyscf 2.13.1 differs from its own source by compiler fusion and reassociation on the degenerate
    index classes (a = b or b = c; never on a > b > c) while the arm build equals the source."""
    p0, p1, p2, p3, p4 = _PATTERNS[pattern]
    nvv, nv3 = nvir * nvir, nvir ** 3
    out = np.array(x, dtype=np.float64)
    X = out.reshape(-1)
    for h in range(0, X.size, nv3):
        for a in range(nvir):
            for b in range(a + 1):
                for c in range(b + 1):
                    if a > b > c:
                        ix = (a * nvv + b * nvir + c, c * nvv + b * nvir + a, a * nvv + c * nvir + b,
                              b * nvv + a * nvir + c, b * nvv + c * nvir + a, c * nvv + a * nvir + b)
                        v = [X[h + i] for i in ix]
                        t = [p0 * v[0] + p1 * v[1] + p2 * v[3], p0 * v[1] + p1 * v[0] + p2 * v[4],
                             p0 * v[2] + p1 * v[4] + p2 * v[5], p0 * v[3] + p1 * v[5] + p2 * v[0],
                             p0 * v[4] + p1 * v[2] + p2 * v[1], p0 * v[5] + p1 * v[3] + p2 * v[2]]
                        new = [p3 * t[0] + p4 * t[2], p3 * t[1] + p4 * t[5], p3 * t[2] + p4 * t[0],
                               p3 * t[3] + p4 * t[4], p3 * t[4] + p4 * t[3], p3 * t[5] + p4 * t[1]]
                    elif a > b and b == c:
                        ix = (a * nvv + b * nvir + b, b * nvv + b * nvir + a, b * nvv + a * nvir + b)
                        v = [X[h + i] for i in ix]
                        t = [p0 * v[0] + p1 * v[1] + p2 * v[2], p0 * v[1] + p1 * v[0] + p2 * v[1],
                             p0 * v[2] + p1 * v[2] + p2 * v[0]]
                        new = [p3 * t[0] + p4 * t[0], p3 * t[1] + p4 * t[2], p3 * t[2] + p4 * t[1]]
                    elif a == b and b > c:
                        ix = (a * nvv + a * nvir + c, c * nvv + a * nvir + a, a * nvv + c * nvir + a)
                        v = [X[h + i] for i in ix]
                        t = [p0 * v[0] + p1 * v[1] + p2 * v[0], p0 * v[1] + p1 * v[0] + p2 * v[2],
                             p0 * v[2] + p1 * v[2] + p2 * v[1]]
                        new = [p3 * t[0] + p4 * t[2], p3 * t[1] + p4 * t[1], p3 * t[2] + p4 * t[0]]
                    else:
                        ix = (a * nvv + a * nvir + a,)
                        v = [X[h + ix[0]]]
                        t = [p0 * v[0] + p1 * v[0] + p2 * v[0]]
                        new = [p3 * t[0] + p4 * t[0]]
                    for i, nw in zip(ix, new):
                        X[h + i] = beta * v[ix.index(i)] + alpha * nw
    return out


def check_kernels(nocc=4, nvir=3, seed=11):
    """`_check_kernels` inside device_mode(cupy): the kernel signatures take pyscf's host path outside a device
    mode, so a bare call (the GPU gate tests) must enter it itself; a call from a running mode nests."""
    import cupy
    with device_mode(cupy):
        return _check_kernels(nocc, nvir, seed)


def _check_kernels(nocc=4, nvir=3, seed=11):
    """Every CUDA kernel against pyscf's routine on random packed data (bitwise), for float64 and float32 storage
    (float32: pyscf's routine on a float64 copy, rounded once per written number); raises on a difference. The
    copy and permutation kernels are compared with pyscf's C code; the kernels that compute alpha*x + beta*y are
    compared with a numpy reference of separate multiply and add steps (`_separate_steps`), and the spin summation
    with its source written out in python (`_spin_sum_reference`), because pyscf's C code may fuse or reassociate
    them. Run once per device, when its kernels are first compiled."""
    import cupy
    require_pyscf_routines()
    rng = np.random.default_rng(seed)
    mycc = rccsdt.RCCSDT.__new__(rccsdt.RCCSDT)
    mycc.nocc, mycc.nmo = nocc, nocc + nvir
    tri_map, tri_mask, _ = rccsdt.setup_tri2block_rhf(mycc)
    ntri = comb(nocc + 2, 3)
    t3h = rng.standard_normal((ntri, nvir, nvir, nvir))
    t3d = cupy.asarray(t3h)
    bad = []
    blk = (2, 3, 2)
    i0, i1, j0, j1, k0, k1 = 1, 3, 0, 3, 2, 4
    shape = blk + (nvir,) * 3
    for name in ('unpack_t3_tri2block_', 'unpack_t3_tri2block_pair_'):
        ref = np.zeros(shape)
        _orig(name)(t3h, ref, tri_map, tri_mask, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk)
        out = cupy.zeros(shape)
        globals()[name](t3d, out, tri_map, tri_mask, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk)
        bad += [name] if not np.array_equal(out.get(), ref) else []
    ref = np.zeros((nvir,) * 3)
    _orig('unpack_t3_tri2single_pair_')(t3h, ref, tri_map, tri_mask, 1, 2, 3, nocc, nvir)
    out = cupy.zeros((nvir,) * 3)
    unpack_t3_tri2single_pair_(t3d, out, tri_map, tri_mask, 1, 2, 3, nocc, nvir)
    bad += ['unpack_t3_tri2single_pair_'] if not np.array_equal(out.get(), ref) else []
    b = rng.standard_normal(shape)
    b1 = rng.standard_normal((nvir,) * 3)

    def block2tri(x, alpha, beta):
        _orig('accumulate_t3_block2tri_')(x, b, tri_map, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk, alpha, beta)

    def single2tri(x, alpha, beta):
        _orig('accumulate_t3_single2tri_')(x, b1, tri_map, 0, 1, 3, nocc, nvir, alpha, beta)
    ref = _separate_steps(block2tri, t3h, 0.5, 0.7)
    out = t3d.copy()
    accumulate_t3_block2tri_(out, cupy.asarray(b), tri_map, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk, 0.5, 0.7)
    bad += ['accumulate_t3_block2tri_'] if not np.array_equal(out.get(), ref) else []
    ref = _separate_steps(single2tri, t3h, 1.5, 1.0)
    out = t3d.copy()
    accumulate_t3_single2tri_(out, cupy.asarray(b1), tri_map, 0, 1, 3, nocc, nvir, 1.5, 1.0)
    bad += ['accumulate_t3_single2tri_'] if not np.array_equal(out.get(), ref) else []
    for pattern in _PATTERNS:
        ref = _spin_sum_reference(t3h, nvir, pattern, -1.0 / 6.0, 1.0)
        out = t3d.copy()
        t3_spin_summation_inplace_(out, ntri, nvir, pattern, -1.0 / 6.0, 1.0)
        bad += [f't3_spin_summation_inplace_ {pattern}'] if not np.array_equal(out.get(), ref) else []
    # float32 storage: the same routines on a float64 copy of the float32 array, each written number rounded once
    t3s = t3h.astype(np.float32)

    def slabs32(host):
        out = RowSlabs.single(host.shape, np.float32)
        out.local[...] = cupy.asarray(host)
        return out
    for name in ('unpack_t3_tri2block_', 'unpack_t3_tri2block_pair_'):
        ref = np.zeros(shape)
        _orig(name)(t3s.astype(np.float64), ref, tri_map, tri_mask, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk)
        out = cupy.zeros(shape)
        globals()[name](slabs32(t3s), out, tri_map, tri_mask, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk)
        bad += [name + ' float32'] if not np.array_equal(out.get(), ref) else []
    ref = np.zeros((nvir,) * 3)
    _orig('unpack_t3_tri2single_pair_')(t3s.astype(np.float64), ref, tri_map, tri_mask, 1, 2, 3, nocc, nvir)
    out = cupy.zeros((nvir,) * 3)
    unpack_t3_tri2single_pair_(slabs32(t3s), out, tri_map, tri_mask, 1, 2, 3, nocc, nvir)
    bad += ['unpack_t3_tri2single_pair_ float32'] if not np.array_equal(out.get(), ref) else []
    ref = _separate_steps(block2tri, t3s.astype(np.float64), 0.5, 0.7)
    out = slabs32(t3s)
    accumulate_t3_block2tri_(out, cupy.asarray(b), tri_map, i0, i1, j0, j1, k0, k1, nocc, nvir, *blk, 0.5, 0.7)
    bad += ['accumulate_t3_block2tri_ float32'] if not np.array_equal(out.local.get(), ref.astype(np.float32)) else []
    ref = _separate_steps(single2tri, t3s.astype(np.float64), 1.5, 1.0)
    out = slabs32(t3s)
    accumulate_t3_single2tri_(out, cupy.asarray(b1), tri_map, 0, 1, 3, nocc, nvir, 1.5, 1.0)
    bad += ['accumulate_t3_single2tri_ float32'] if not np.array_equal(out.local.get(), ref.astype(np.float32)) else []
    if bad:
        raise RuntimeError(f'device RCCSDT kernels differ from pyscf\'s routines: {bad}')
    return True


# ----------------------------------------------------------------------------------------------------------------
# pyscf's module globals on the array module
# ----------------------------------------------------------------------------------------------------------------
class _Namespace:
    """`np` as pyscf's routines see it in PYSCF_NS: array functions of the active module, dtypes from
    numpy."""
    _NUMPY_ONLY = {'float64', 'int64', 'int32', 'bool_', 'complex128', 'dtype', 'iscomplexobj', 'result_type'}

    def __getattr__(self, name):
        if name in self._NUMPY_ONLY:
            return getattr(np, name)
        try:
            return getattr(_xp(), name)
        except AttributeError:
            return getattr(np, name)

    @staticmethod
    def zeros_like(a, *args, **kw):
        if isinstance(a, RowSlabs):
            return a.split.zeros_like(a) if a.split is not None else RowSlabs.single(a.shape, a.store)
        return _xp().zeros_like(a, *args, **kw)


def _direct_sum(subscripts, *operands):
    if not _on_device():
        return pyscf.lib.direct_sum(subscripts, *operands)
    lhs, out = subscripts.replace(' ', '').split('->')
    terms, signs, cur, sign = [], [], '', 1
    for ch in lhs:
        if ch in '+-':
            if cur:
                terms.append(cur)
                signs.append(sign)
            cur, sign = '', (1 if ch == '+' else -1)
        else:
            cur += ch
    terms.append(cur)
    signs.append(sign)
    xp = _xp()
    res = None
    for t, s, op in zip(terms, signs, operands):
        op = xp.asarray(op)
        v = op.transpose([t.index(c) for c in out if c in t]).reshape(
            [op.shape[t.index(c)] if c in t else 1 for c in out])
        res = s * v if res is None else res + s * v
    return res


def _einsum_lib(subscripts, *operands, **kw):
    if not _on_device():
        return pyscf.lib.einsum(subscripts, *operands, **kw)
    xp = _xp()
    ops = [xp.asarray(o) for o in operands]
    return xp.einsum(subscripts, *ops, optimize=True) if len(ops) > 2 else xp.einsum(subscripts, *ops)


def _tag_array(a, **kw):
    a = to_host(a)
    a = float(a) if np.ndim(a) == 0 else np.asarray(a)
    return pyscf.lib.tag_array(np.asarray(a), **{k: float(to_host(v)) for k, v in kw.items()})


class _Lib:
    einsum = staticmethod(_einsum_lib)
    direct_sum = staticmethod(_direct_sum)
    tag_array = staticmethod(_tag_array)

    def __getattr__(self, name):
        return getattr(pyscf.lib, name)


_AXPBY = {}


def _einsum(backend, script, *tensors, out=None, alpha=1.0, beta=0.0):
    """pyscf.cc.rccsdt._einsum (out = alpha * contraction + beta * out) on the active array module (pyscf's own on
    numpy when pyscf names a backend)."""
    if not _on_device() and backend is not None:
        return _ORIG_EINSUM(backend, script, *tensors, out=out, alpha=alpha, beta=beta)
    xp = _xp()
    ops = [xp.asarray(t) for t in tensors]
    res = xp.einsum(script, *ops, optimize=True) if len(ops) > 2 else xp.einsum(script, *ops)
    if out is None:
        return res * alpha if alpha != 1.0 else res
    if beta == 0.0:
        if alpha == 1.0:
            out[...] = res
        else:
            xp.multiply(res, alpha, out=out)
    elif not _on_device():
        out *= beta
        out += alpha * res
    else:
        k = _AXPBY.get('k')
        if k is None:
            k = _AXPBY['k'] = xp.ElementwiseKernel('float64 x, float64 a, float64 b', 'float64 y',
                                                   'y = a * x + b * y', 'rccsdt_axpby')
        k(res, np.float64(alpha), np.float64(beta), out)
    return out


_ORIG_EINSUM = rccsdt._einsum


# ----------------------------------------------------------------------------------------------------------------
# T3 rows over ranks
# ----------------------------------------------------------------------------------------------------------------
class RowSlabs:
    """A packed T3/R3 array (rows: occupied triples i <= j <= k, nvir^3 numbers each) stored as consecutive slabs of
    whole rows, slab r on rank r; every rank reads and writes every slab (`whole` on the host, through the pointer
    table on a device), and works on its own rows (`local`, rows `row0:row0 + n_local`).

    Numpy ranks of one process (SimulatedComm threads): the slabs are views of one shared array `whole`. Device
    ranks: slab r in device memory of rank r, the others reached through CUDA IPC (separate processes) or directly
    (threads of one process: `peers`, every rank's slab); `whole` is None.

    `store` is the dtype the slabs hold (float64, or float32 with Numerics.ccsdt.t3_dtype); `dtype` is always
    float64, the dtype pyscf gives the blocks it unpacks into. One rank with float32 storage: one slab
    (`RowSlabs.single`, split None).

    Not a Solvers.rows.Rows: Rows stacks whole vectors of one process (host memory or a mapped file); this is ONE
    array whose rows are split over ranks, written by every rank in place through device pointers or CUDA IPC."""

    def __init__(self, split, shape, local, row0, rows_per, slabs, whole=None):
        self.split, self.shape, self.local, self.row0, self.rows_per = split, tuple(shape), local, row0, rows_per
        self.row = int(np.prod(self.shape[1:]))
        self.size, self.ndim, self.dtype = int(np.prod(self.shape)), len(self.shape), np.dtype(np.float64)
        self.store = np.dtype(local.dtype)
        self.whole, self.slab_len = whole, rows_per * self.row
        self.ptr_table = None
        if slabs is not None:
            self.ptr_table = _xp().asarray(np.array(slabs, dtype=np.uint64))

    @classmethod
    def single(cls, shape, store):
        """A zeroed one-slab RowSlabs of `shape` on the active array module (one rank)."""
        xp = _xp()
        local = xp.zeros(shape, dtype=store)
        if xp is np:
            return cls(None, shape, local, 0, max(1, int(shape[0])), None, whole=local)
        return cls(None, shape, local, 0, max(1, int(shape[0])), [local.data.ptr])

    @property
    def n_local(self):
        return self.local.shape[0]

    def __iadd__(self, other):
        self.local += other.local
        return self

    def gather_host(self):
        """The whole packed array on the host (collective on device ranks: every rank calls it)."""
        if self.whole is not None:
            return np.array(self.whole)
        if self.split is None:
            return np.array(to_host(self.local))
        if getattr(self, 'peers', None) is not None:          # rank threads of one process: every slab at hand
            _sync()
            flat = np.concatenate([np.asarray(to_host(a)) for a in self.peers])
            return flat[:self.size].reshape(self.shape)
        part = np.ascontiguousarray(to_host(self.local)).reshape(-1)
        pad = np.zeros(self.rows_per * self.row)
        pad[:part.size] = part
        full = np.asarray(to_host(self.split.coll.allgather(pad)))
        return full[:self.size].reshape(self.shape)


class RankSplit:
    """The work split of pyscf's RCCSDT over the ranks of `comm` (mpi4py or SimulatedComm), one per rank.

    compute_r3_tri: every output block (i0 // b, j0 // b, k0 // b) has one fixed owner (least-loaded by element
    count, the same table on every rank and in all five loop nests, which must share one block size b), which writes
    it straight into the shared R3 slabs; a barrier ends the call. r1r2_add_t3_tri_ and intermediates_t3_add_t3_tri:
    one least-loaded guard per loop nest, partial sums added over the ranks. Row-local steps (finalization, t3 += r3,
    norms, DIIS) on each rank's own rows. The guards are inserted into pyscf's own functions (source transformation,
    checked by the expected guard counts); the functions run in a copy of pyscf's module namespace."""

    R3_FUNC = 'compute_r3_tri'
    R3_GUARDS = 5
    PARTIAL = {'r1r2_add_t3_tri_': 2, 'intermediates_t3_add_t3_tri': 1}

    def __init__(self, comm, xp):
        from src.Base.utils.parallel.collectives import collectives
        from src.Base.utils.parallel.simulated_comm import SimulatedComm
        self.comm, self.xp = comm, xp
        self.rank, self.size = comm.Get_rank(), comm.Get_size()
        self.threads = isinstance(comm, SimulatedComm)
        if xp is np and not self.threads:
            raise ValueError('numpy ranks of the device RCCSDT share their T3 rows through memory: a SimulatedComm '
                             'group (separate processes need a device)')
        self.coll = collectives(comm, xp, transport='host')
        self.owner, self.b, self.loads = {}, None, None
        self.part_loads = np.zeros(self.size)
        self.funcs = None
        self._pool, self._free = [], []

    # ---- guards ----
    def owner_skip(self, i0, j0, k0):
        b = self.b
        return self.owner[(i0 // b, j0 // b, k0 // b)] != self.rank

    def part_skip(self, weight):
        r = int(np.argmin(self.part_loads))
        self.part_loads[r] += weight
        return r != self.rank

    def setup_owner(self, nocc, b):
        self.b = b
        nb = -(-nocc // b)
        blocks = []
        for bk in range(nb):
            for bj in range(bk + 1):
                for bi in range(bj + 1):
                    n = sum(1 for k in range(bk * b, min(nocc, bk * b + b))
                            for j in range(bj * b, min(nocc, bj * b + b))
                            for i in range(bi * b, min(nocc, bi * b + b)) if i <= j <= k)
                    blocks.append((n, (bi, bj, bk)))
        loads = np.zeros(self.size)
        self.owner = {}
        for n, key in sorted(blocks, key=lambda x: (-x[0], x[1])):
            r = int(np.argmin(loads))
            loads[r] += n
            self.owner[key] = r
        self.loads = loads

    def compile(self):
        """pyscf's three T3 loop functions with this rank's guards, in a copy of PYSCF_NS."""
        ns = dict(PYSCF_NS)
        ns['_owner_skip'], ns['_mpi_skip'] = self.owner_skip, self.part_skip
        exec(_guard_r3(self.R3_FUNC, self.R3_GUARDS), ns)
        funcs = {self.R3_FUNC: ns[self.R3_FUNC]}
        for name, expected in self.PARTIAL.items():
            exec(_guard_partial(name, expected), ns)
            funcs[name] = ns[name]
        self.funcs = funcs

    # ---- collectives ----
    def barrier(self):
        _sync()
        self.comm.allgather(None)

    def sum_into(self, a):
        _sync()
        self.coll.sum(a)
        return a

    def norm(self, a):
        _sync()
        s = np.array([_sq_norm(a.local) if a.n_local else 0.0])
        self.coll.sum(s)
        return float(np.sqrt(s[0]))

    # ---- row slabs ----
    def new(self, shape, store=np.float64):
        """A zeroed RowSlabs of `shape` holding `store` numbers (collective: every rank calls it, in the same
        order)."""
        xp = self.xp
        store = np.dtype(store)
        nrows, row = int(shape[0]), int(np.prod(shape[1:]))
        rows_per = max(1, -(-nrows // self.size))
        row0 = min(nrows, self.rank * rows_per)
        n_local = max(0, min(rows_per, nrows - row0))
        if xp is np:
            whole = np.zeros(shape, dtype=store) if self.rank == 0 else None
            whole = self.comm.allgather(whole)[0]
            local = whole[row0:row0 + n_local]
            return RowSlabs(self, shape, local, row0, rows_per, None, whole=whole)
        mem = xp.cuda.memory.Memory(max(n_local * row, 1) * store.itemsize)  # plain cudaMalloc: exportable by IPC
        flat = xp.ndarray((n_local * row,), dtype=store, memptr=xp.cuda.MemoryPointer(mem, 0))
        flat.fill(0.0)
        peers = None
        if self.threads:
            peers = self.comm.allgather(flat)
            ptrs = [a.data.ptr for a in peers]
        else:
            handles = self.comm.allgather(xp.cuda.runtime.ipcGetMemHandle(mem.ptr))
            ptrs = [mem.ptr if k == self.rank else xp.cuda.runtime.ipcOpenMemHandle(h, 1)
                    for k, h in enumerate(handles)]
        out = RowSlabs(self, shape, flat.reshape((n_local,) + tuple(shape[1:])), row0, rows_per, ptrs)
        out.mem, out.peers = mem, peers
        self.barrier()
        return out

    def zeros_like(self, a):
        """A zeroed RowSlabs like `a`, reusing one of the last iteration's (collective)."""
        for k, b in enumerate(self._free):
            if b.shape == a.shape and b.store == a.store:
                self._free.pop(k)
                b.local.fill(0.0)
                self.barrier()
                return b
        b = self.new(a.shape, a.store)
        self._pool.append(b)
        return b

    def release(self):
        """The R3 slabs of the last iteration become reusable."""
        self._free = list(self._pool)

    # ---- the split calls ----
    def _accumulate(self, outs, call):
        kept = [o.copy() for o in outs]
        for o in outs:
            o[...] = 0.0
        self.part_loads[:] = 0.0
        call()
        for o, k in zip(outs, kept):
            self.sum_into(o)
            o += k

    def r1r2_add_t3(self, mycc, imds, r1, r2, t3):
        self._accumulate([r1, r2], lambda: self.funcs['r1r2_add_t3_tri_'](mycc, imds, r1, r2, t3))

    def imds_add_t3(self, mycc, imds, t3):
        outs = [getattr(imds, n) for n in _einsum_outputs('intermediates_t3_add_t3_tri')]
        self._accumulate(outs, lambda: self.funcs['intermediates_t3_add_t3_tri'](mycc, imds, t3))

    def r3(self, mycc, imds, t2, t3):
        b = mycc.blksize
        if not (mycc.blksize_oovv == b and mycc.blksize_oooo == b):
            raise ValueError('the rank split of compute_r3_tri needs blksize == blksize_oovv == blksize_oooo')
        if self.b != b:
            self.setup_owner(mycc.nocc, b)
        r = self.funcs[self.R3_FUNC](mycc, imds, t2, t3)
        self.barrier()                          # every block of R3 written
        return r


def _source_tree(name):
    import ast
    import inspect
    import textwrap
    return ast.parse(textwrap.dedent(inspect.getsource(getattr(rccsdt, name))))


def _guard_r3(name, expected):
    """compute_r3_tri with `if _owner_skip(i0, j0, k0): continue` at the top of every loop over the output index
    i0."""
    import ast
    tree = _source_tree(name)
    guards = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            t = node.target
            first = t if isinstance(t, ast.Name) else (t.elts[0] if isinstance(t, ast.Tuple) else None)
            if isinstance(first, ast.Name) and first.id == 'i0':
                node.body.insert(0, ast.parse('if _owner_skip(i0, j0, k0):\n    continue').body[0])
                guards += 1
    if guards != expected:
        raise RuntimeError(f'unexpected loop structure in pyscf {name}: {guards} output loops, not {expected}')
    ast.fix_missing_locations(tree)
    return compile(tree, f'<rank split:{name}>', 'exec')


def _guard_partial(name, expected):
    """pyscf function `name` with `if _mpi_skip(<block volume>): continue` at the top of the deepest loop of each
    top-level loop nest."""
    import ast
    tree = _source_tree(name)
    fdef = tree.body[0]
    guards = 0
    for stmt in fdef.body:
        if not isinstance(stmt, ast.For):
            continue
        level, pairs = stmt, []
        while True:
            tgt = level.target
            if not (isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2):
                raise RuntimeError(f'unexpected loop target in pyscf {name}: {ast.unparse(tgt)}')
            pairs.append(tuple(ast.unparse(e) for e in tgt.elts))
            inner = [x for x in level.body if isinstance(x, ast.For)]
            if len(inner) != 1:
                break
            level = inner[0]
        weight = ' * '.join(f'({b} - {a})' for a, b in pairs)
        level.body.insert(0, ast.parse(f'if _mpi_skip({weight}):\n    continue').body[0])
        guards += 1
    for stmt in fdef.body:
        if isinstance(stmt, ast.Expr) and not isinstance(stmt.value, ast.Constant):
            raise RuntimeError(f'pyscf {name} has a top-level call: not safe to split')
    if guards != expected:
        raise RuntimeError(f'unexpected loop structure in pyscf {name}: {guards} loop nests, not {expected}')
    ast.fix_missing_locations(tree)
    return compile(tree, f'<rank split:{name}>', 'exec')


def _einsum_outputs(name):
    """The arrays pyscf function `name` accumulates into (`out=` of its einsum calls)."""
    import ast
    outs = set()
    for n in ast.walk(_source_tree(name)):
        if isinstance(n, ast.keyword) and n.arg == 'out':
            v = n.value.value if isinstance(n.value, ast.Subscript) else n.value
            outs.add(ast.unparse(v))
    return sorted(o.split('.')[-1] for o in outs)


# ----------------------------------------------------------------------------------------------------------------
# Row-local steps on the packed R3, and the per-iteration update
# ----------------------------------------------------------------------------------------------------------------
def occ_rows(nocc):
    """(ntri, 3) occupied triples i <= j <= k in pyscf's row order (setup_tri2block_rhf)."""
    idx = np.stack(np.meshgrid(*[np.arange(nocc)] * 3, indexing='ij'))
    w = np.where(np.all(np.diff(idx, axis=0) >= 0, axis=0))
    return np.stack(w, axis=1).astype(np.int64)


def finalize_r3(r3, nocc, nvir, eia, row0=0):
    """pyscf's symmetrize_tamps_tri_, t3_spin_summation_inplace_(P3_full, -1/6, 1), purify_tamps_tri_ and
    r3_tri_divide_e_ on the rows of r3 (same operations, same order); r3 holds rows row0, row0 + 1, ... of the
    packed array."""
    xp = _xp()
    n = r3.shape[0]
    if n == 0:
        return r3
    R = r3.reshape(n, nvir ** 3)
    occ = occ_rows(nocc)[row0:row0 + n]
    R4 = R.reshape(n, nvir, nvir, nvir)
    # symmetrize over (a, b) where i == j, then over (b, c) where j == k
    for p, axes in ((0, (0, 2, 1, 3)), (1, (0, 1, 3, 2))):
        rows = np.where(occ[:, p] == occ[:, p + 1])[0]
        for s in range(0, len(rows), RCCSDT_DEVICE_ROW_CHUNK):
            sel = xp.asarray(rows[s:s + RCCSDT_DEVICE_ROW_CHUNK])
            blk = R4[sel]
            blk += blk.transpose(axes).copy()
            blk *= 0.5
            R4[sel] = blk
    # P3_full spin summation: R = R - 1/6 sum_P R
    t3_spin_summation_inplace_(R, n, nvir, 'P3_full', -1.0 / 6.0, 1.0)
    # purify: rows with i == j == k, and a == b == c inside every row
    rows = np.where((occ[:, 0] == occ[:, 1]) & (occ[:, 1] == occ[:, 2]))[0]
    if len(rows):
        R[xp.asarray(rows)] = 0.0
    d = xp.arange(nvir)
    R4[:, d, d, d] = 0.0
    # divide by the orbital-energy denominators
    if _on_device():
        _launch('r_divide_rows', n * nvir ** 3, (R, _ll(n), _ll(nvir), xp.asarray(occ), xp.ascontiguousarray(eia)))
    else:
        for s in range(0, n, RCCSDT_DEVICE_ROW_CHUNK):
            o = occ[s:s + RCCSDT_DEVICE_ROW_CHUNK]
            den = eia[o[:, 0], :, None, None] + eia[o[:, 1], None, :, None] + eia[o[:, 2], None, None, :]
            R4[s:s + RCCSDT_DEVICE_ROW_CHUNK] /= den
    return r3


def finalize_rows(r3, nocc, nvir, eia, row0=0):
    """finalize_r3 on packed rows of any storage dtype: float64 rows in place, float32 rows through float64 copies of
    RCCSDT_DEVICE_ROW_CHUNK rows (every step of finalize_r3 is row-local, so the chunks give the same numbers)."""
    if r3.dtype == np.float64:
        return finalize_r3(r3, nocc, nvir, eia, row0=row0)
    for s in range(0, r3.shape[0], RCCSDT_DEVICE_ROW_CHUNK):
        blk = r3[s:s + RCCSDT_DEVICE_ROW_CHUNK].astype(np.float64)
        finalize_r3(blk, nocc, nvir, eia, row0=row0 + s)
        r3[s:s + RCCSDT_DEVICE_ROW_CHUNK] = blk
    return r3


def _sq_norm(a):
    """Squared norm of an array of any storage dtype, summed in float64 (float32 arrays in chunks)."""
    xp = _xp()
    v = a.reshape(-1)
    if v.dtype == np.float64:
        return float(to_host(xp.dot(v, v)))
    tot = 0.0
    for i in range(0, v.size, RCCSDT_DEVICE_DIIS_CHUNK):
        w = v[i:i + RCCSDT_DEVICE_DIIS_CHUNK].astype(np.float64)
        tot += float(to_host(xp.dot(w, w)))
    return tot


def _sync():
    if _on_device():
        _xp().cuda.get_current_stream().synchronize()


class StageTimer:
    """Wall time per stage of the update, the device synchronized at each mark (accumulated in mycc._stages)."""

    def __init__(self, mycc):
        self.acc = mycc.__dict__.setdefault('_stages', {})
        _sync()
        self.t = time.perf_counter()

    def mark(self, name):
        _sync()
        t = time.perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + t - self.t
        self.t = t


def update_amps(mycc, tamps, eris):
    """pyscf.cc.rccsdt.update_amps_rccsdt_tri_ with its whole-array R3 steps done row by row (finalize_r3)."""
    R = _PYSCF
    xp = _xp()
    nocc, nmo = mycc.nocc, mycc.nmo
    nvir = nmo - nocc
    t1, t2, t3 = tamps
    mo_energy = eris.mo_energy
    st = StageTimer(mycc)
    imds = R._IMDS()
    R.update_t1_fock_eris(mycc, imds, t1, eris)
    st.mark('t1_dressing')
    R.intermediates_t1t2(mycc, imds, t2)
    r1, r2 = R.compute_r1r2(mycc, imds, t2)
    st.mark('r1r2_t1t2')
    split = getattr(mycc, '_split', None)
    if split is not None:
        split.release()
        split.barrier()                         # every rank's T3 rows final (DIIS) before anyone reads them
        split.r1r2_add_t3(mycc, imds, r1, r2, t3)
    else:
        R.r1r2_add_t3_tri_(mycc, imds, r1, r2, t3)
    st.mark('r1r2_t3')
    r2 += r2.transpose(1, 0, 3, 2)
    R.r1r2_divide_e_(mycc, r1, r2, mo_energy)
    res_norm = [xp.linalg.norm(r1), xp.linalg.norm(r2)]
    t1 += r1
    t2 += r2
    R.intermediates_t3(mycc, imds, t2)
    st.mark('imds_t3')
    if split is not None:
        split.imds_add_t3(mycc, imds, t3)
    else:
        R.intermediates_t3_add_t3_tri(mycc, imds, t3)
    imds.t1_fock, imds.t1_eris = None, None
    st.mark('imds_t3_from_t3')
    r3 = split.r3(mycc, imds, t2, t3) if split is not None else R.compute_r3_tri(mycc, imds, t2, t3)
    imds = None
    st.mark('r3')
    eia = to_host(mo_energy)[:nocc, None] - to_host(mo_energy)[None, nocc:] - mycc.level_shift
    if split is not None:
        finalize_rows(r3.local, nocc, nvir, xp.asarray(eia), row0=r3.row0)
        res_norm.append(split.norm(r3))
    elif isinstance(r3, RowSlabs):                  # one rank, float32 storage
        finalize_rows(r3.local, nocc, nvir, xp.asarray(eia))
        res_norm.append(np.sqrt(_sq_norm(r3.local)))
    else:
        finalize_r3(r3, nocc, nvir, xp.asarray(eia))
        res_norm.append(xp.linalg.norm(r3))
    t3 += r3
    st.mark('finalize')
    return res_norm


# ---- T1-dressed integrals ------------------------------------------------------------------------------------
class HostERI:
    """A 4-index integral block kept in host memory; slicing returns the slice on the device."""

    def __init__(self, a):
        self.a, self.shape, self.dtype, self.ndim = a, a.shape, a.dtype, a.ndim

    def __getitem__(self, key):
        return _xp().asarray(np.ascontiguousarray(self.a[key]))


def update_eris(mycc, x, y, eris, blk=None):
    """pyscf.cc.rccsdt.update_eris: out[p,r,q,s] = sum x[p,t] x[r,v] y[q,u] y[s,w] pppp[t,v,u,w], with one nmo^4
    array on the device (pass 1 over blocks of u: x on t, v; pass 2 over blocks of p: y on u, w, in place)."""
    xp = _xp()
    pppp = eris.pppp
    nmo = pppp.shape[0]
    blk = blk or max(1, min(nmo, int(RCCSDT_DEVICE_ERI_BLOCK_BYTES // (8 * nmo ** 3))))
    x, y = xp.asarray(x), xp.asarray(y)
    out = xp.empty((nmo,) * 4)
    for u0 in range(0, nmo, blk):
        u1 = min(nmo, u0 + blk)
        a = xp.asarray(pppp[:, :, u0:u1, :])
        a = _einsum(None, 'tvuw,pt->pvuw', a, x)
        out[:, :, u0:u1, :] = _einsum(None, 'pvuw,rv->pruw', a, x)
    for p0 in range(0, nmo, blk):
        p1 = min(nmo, p0 + blk)
        a = _einsum(None, 'pruw,qu->prqw', out[p0:p1], y)
        out[p0:p1] = _einsum(None, 'prqw,sw->prqs', a, y)
    return out


def update_fock(mycc, x, y, t1, eris):
    """pyscf.cc.rccsdt.update_fock on the array module."""
    xp = _xp()
    nocc = mycc.nocc
    pppp = eris.pppp
    f = xp.asarray(eris.fock) + _einsum(None, 'risa,ia->rs', pppp[:, :nocc, :, nocc:], t1) * 2.0
    f -= _einsum(None, 'rias,ia->rs', pppp[:, :nocc, nocc:, :], t1)
    return x @ f @ y.T


# ----------------------------------------------------------------------------------------------------------------
# DIIS with the history in host memory
# ----------------------------------------------------------------------------------------------------------------
def _cc_loop(mycc, eris=None, tamps=None, **kw):
    """pyscf.cc.rccsdt.kernel (same signature, called by RCCSDT.ccsdt) with Solvers.DIIS ('chunked'); converged when
    the energy change and the norm of the update are below pyscf's tol and tolnormt."""
    tol, tolnormt, cycles = kw['tol'], kw['tolnormt'], kw['max_cycle']
    log = logger.new_logger(mycc, kw.get('verbose'))
    callback = kw.get('callback')
    name = mycc.__class__.__name__
    cput1 = cput0 = (logger.process_clock(), logger.perf_counter())
    e_corr = float(mycc.energy(tamps, eris))
    mycc.e_corr_ss = mycc.e_corr_os = 0.0
    log.info('Init E_corr(%s) = %.15g', name, e_corr)
    diis = None
    split = getattr(mycc, '_split', None)
    with_t3 = bool(getattr(mycc, 'diis_t3', True))

    def arrays():
        t3 = tamps[2].local if isinstance(tamps[2], RowSlabs) else tamps[2]
        return [tamps[0], tamps[1]] + ([t3] if with_t3 else [])
    if mycc.diis:
        low32 = bool(getattr(mycc, 'fp32_t3_diis', False)) or _store(tamps[2]) == np.float32
        low = [False, False] + ([low32] if with_t3 else [])
        if split is None:
            diis = DIIS(mycc.diis_space, convention='chunked', sizes=[a.size for a in arrays()], low=low, xp=_xp())
        else:
            first = split.rank == 0
            diis = DIIS(mycc.diis_space, convention='chunked', sizes=[a.size for a in arrays()], low=low,
                        count=[first, first] + ([True] if with_t3 else []), reduce=split.sum_into, xp=_xp())
        diis.start(arrays())
    converged = False
    mycc.cycles = 0
    for istep in range(cycles):
        res_norm = [float(to_host(r)) for r in mycc.update_amps_(tamps, eris)]
        normt = float(np.linalg.norm(res_norm))
        nd = 0
        t_diis = time.perf_counter()
        if diis is not None and istep >= mycc.diis_start_cycle:
            nd = diis.update(arrays())
        elif diis is not None:
            diis.start(arrays())
        _sync()
        st = mycc.__dict__.setdefault('_stages', {})
        st['diis'] = st.get('diis', 0.0) + time.perf_counter() - t_diis
        e = mycc.energy(tamps, eris)
        mycc.e_corr_ss = float(getattr(e, 'e_corr_ss', 0))
        mycc.e_corr_os = float(getattr(e, 'e_corr_os', 0))
        e_corr_old, e_corr = e_corr, float(e)
        mycc.cycles = istep + 1
        if callback is not None:
            callback(dict(istep=istep, tamps=tamps, e_corr=e_corr, res_norm=res_norm, normt=normt, ndiis=nd))
        log.info("cycle = %2d  E_corr(%s) = % .12f  dE = % .12e  norm(d tamps) = %.8e  ndiis %d" % (
            istep + 1, name, e_corr, e_corr - e_corr_old, normt, nd))
        cput1 = log.timer(f'{name} iter', *cput1)
        stop = abs(e_corr - e_corr_old) < tol and normt < tolnormt
        if split is not None:
            stop = split.comm.allgather(stop)[0]    # one decision: the ranks' T1 and T2 can differ in the last bit
        if stop:
            converged = True
            break
    if split is not None:
        split.barrier()                         # every rank's T3 rows final (the last DIIS step) for any reader
    log.timer(name, *cput0)
    return converged, e_corr, tamps


MODULE_PATCH = dict(np=_Namespace(), lib=_Lib(), _einsum=_einsum, kernel=_cc_loop,
                    unpack_t3_tri2block_=unpack_t3_tri2block_, unpack_t3_tri2block_pair_=unpack_t3_tri2block_pair_,
                    unpack_t3_tri2single_pair_=unpack_t3_tri2single_pair_,
                    accumulate_t3_block2tri_=accumulate_t3_block2tri_,
                    accumulate_t3_single2tri_=accumulate_t3_single2tri_,
                    t3_spin_summation_inplace_=t3_spin_summation_inplace_,
                    update_eris=update_eris, update_fock=update_fock, update_amps_rccsdt_tri_=update_amps)


def _rebound(fn, ns):
    """pyscf function `fn` with `ns` as its module globals (same code, defaults and closure)."""
    g = types.FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)
    g.__kwdefaults__, g.__qualname__, g.__doc__, g.__module__ = (fn.__kwdefaults__, fn.__qualname__, fn.__doc__,
                                                                 fn.__module__)
    return g


def _own_function(v):
    return isinstance(v, types.FunctionType) and v.__globals__ is vars(rccsdt)


# pyscf.cc.rccsdt's namespace with MODULE_PATCH, every function of the module rebound to it: pyscf's routines as they
# are, read once at import. Nothing is patched in pyscf's module, so rank threads of one process (SimulatedComm) and
# any other user of pyscf.cc.rccsdt in the process see consistent globals at every moment.
PYSCF_NS = dict(vars(rccsdt))
PYSCF_NS.update(MODULE_PATCH)
PYSCF_NS.update({k: _rebound(v, PYSCF_NS) for k, v in vars(rccsdt).items() if k not in MODULE_PATCH and
                 _own_function(v)})
_PYSCF = types.SimpleNamespace(**PYSCF_NS)

# pyscf's setup routines that build index tables and log on the host, and ao2mo (host integrals that rank threads of
# one process build while another rank is already inside device_mode): pyscf's own (numpy as `np`)
_HOST_METHODS = ('setup_tri2block', 'build_unique_tamps_map', 'dump_flags', 'memory_estimate_log', 'ao2mo')


RCCSDT = type('RCCSDT', (rccsdt.RCCSDT,), {
    **{k: _rebound(v, PYSCF_NS) for k, v in vars(rccsdt.RCCSDT).items() if k not in _HOST_METHODS and _own_function(v)},
    'update_amps_': update_amps, '__module__': __name__,
    '__doc__': "pyscf's RCCSDT with its methods on PYSCF_NS (the host setup routines `_HOST_METHODS` as pyscf's) and "
               "update_amps_ = `update_amps`."})


_MODE = {'depth': 0, 'prev': None}
_MODE_LOCK = threading.Lock()


@contextlib.contextmanager
def device_mode(xp=np):
    """The array module xp for the kernels and PYSCF_NS's `np` and `lib`; the previous one back on exit. Rank threads
    of one process (SimulatedComm) enter it together with the same xp: the first sets it, the last resets it. Only
    this module's own state changes (pyscf's module is never patched)."""
    with _MODE_LOCK:
        if _MODE['depth'] == 0:
            _MODE['prev'] = _ACTIVE['xp']
            _ACTIVE['xp'] = xp
        elif _ACTIVE['xp'] is not xp:
            raise RuntimeError('device_mode entered with two array modules at once')
        _MODE['depth'] += 1
    try:
        yield
    finally:
        with _MODE_LOCK:
            _MODE['depth'] -= 1
            if _MODE['depth'] == 0:
                _ACTIVE['xp'] = _MODE['prev']


# ----------------------------------------------------------------------------------------------------------------
# The ground-state object
# ----------------------------------------------------------------------------------------------------------------
def _new_t3(shape, store, split):
    """The zeroed packed T3 of a run: a plain float64 array on one rank (pyscf's own layout), else row slabs holding
    `store` numbers (one slab on one rank)."""
    if split is not None:
        return split.new(shape, store)
    if np.dtype(store) == np.float64:
        return _xp().zeros(shape)
    return RowSlabs.single(shape, store)


def _init_t12(mycc, eris):
    """MP2 T1/T2 of pyscf.cc.rccsdt.init_amps_rhf (host), without the full T3."""
    nocc = mycc.nocc
    mo_e = np.asarray(to_host(eris.mo_energy))
    eia = mo_e[:nocc, None] - mo_e[None, nocc:]
    eijab = eia[:, None, :, None] + eia[None, :, None, :]
    pppp = eris.pppp.a if isinstance(eris.pppp, HostERI) else np.asarray(to_host(eris.pppp))
    t1 = np.asarray(to_host(eris.fock))[:nocc, nocc:] / eia
    t2 = pppp[:nocc, :nocc, nocc:, nocc:] / eijab
    return t1, np.ascontiguousarray(t2)


def _node_integrals(mycc, comm):
    """pyscf's integrals of the correlated orbitals (`eris`) and their RestrictedHamiltonian, held once per node.

    On a genuine mpi4py communicator the node's first rank runs pyscf's ao2mo and writes <pq|rs> and the same-spin
    <pq||rs> = <pq|rs> - <pq|sr> into node-shared memory (mpi_grid.NodeShared); the other ranks of the node map both
    and receive the Fock matrix and orbital energies from it, so a node holds two nmo^4 arrays whatever its rank
    count. One rank or a SimulatedComm: the caller's own arrays, the same numbers. Either way <pq|rs> is pyscf's
    eris.pppp itself (read only: the T1 dressing writes a new array)."""
    from src.Base.utils.parallel.mpi_grid import NodeShared, genuine_mpi
    from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedHamiltonian
    nocc = mycc.nocc
    if not genuine_mpi(comm):
        eris = mycc.ao2mo(mycc.mo_coeff)
        pppp = eris.pppp
        return eris, RestrictedHamiltonian(np.array(eris.fock), pppp - pppp.transpose(0, 1, 3, 2), pppp, nocc)
    shape = (mycc.nmo,) * 4
    g, anti = NodeShared(shape, comm), NodeShared(shape, comm)
    small = None
    if g.fills:
        eris = mycc.ao2mo(mycc.mo_coeff)
        g.array[...] = eris.pppp
        eris.pppp = None
        np.subtract(g.array, g.array.transpose(0, 1, 3, 2), out=anti.array)
        small = {k: v for k, v in vars(eris).items() if k not in ('pppp', 'mol')}
    small = g.node.bcast(small, root=0)
    g.ready()
    anti.ready()
    eris = rccsdt._PhysicistsERIs(mycc.mol)
    for k, v in small.items():
        setattr(eris, k, v)
    eris.pppp = g.array
    return eris, RestrictedHamiltonian(np.array(eris.fock), anti.array, g.array, nocc)


def _eris_to(eris, xp, host_integrals):
    for k, v in list(vars(eris).items()):
        if k == 'pppp':
            setattr(eris, k, HostERI(np.asarray(v)) if host_integrals else xp.asarray(v))
        elif isinstance(v, np.ndarray) and k != 'mo_coeff':
            setattr(eris, k, xp.asarray(v))
    return eris


class DeviceRCCSDTGroundState:
    """Closed-shell CCSDT ground state from pyscf's RCCSDT on an array module: the ground-state source of the
    restricted IP/EA-EOM-CCSDT sectors.

    ham: RestrictedHamiltonian of the correlated orbitals (Fock matrix and <pq|rs> of pyscf's integrals); t1 (i, a),
    t2 (i, j, a, b), t3p (packed, i <= j <= k rows): pyscf's amplitudes on the array module; tri_map, tri_mask:
    pyscf's index tables of t3p; e_cc: the CC energy of the amplitudes with this Hamiltonian, reference included
    (the energy the sectors subtract); e_tot: pyscf's total energy; converged; record: settings, cycles, stage
    times and the fp32_t3_diis switch. `amplitudes` (host, ground.restricted layout, full T3 blocks) and
    `t3_source` (a PackedT3 on the array module) feed the CPU and the device sectors."""

    def __init__(self, ham, t1, t2, t3p, tri_map, tri_mask, e_cc, e_tot, converged, xp=np, record=None):
        self.ham, self.t1, self.t2, self.t3p = ham, t1, t2, t3p
        self.tri_map, self.tri_mask, self.xp = tri_map, tri_mask, xp
        self.e_cc, self.e_tot, self.converged = float(e_cc), float(e_tot), bool(converged)
        self.record = record or {}
        self._amps = None

    @classmethod
    def from_mf(cls, mf, numerics=None, xp=np, frozen=None, tamps=None, host_integrals=None, verbose=0, comm=None):
        """pyscf's RCCSDT of a closed-shell RHF reference (`frozen` core orbitals as pyscf's) on array module xp,
        with the settings of numerics.ccsdt (Numerics; None: the defaults); tamps: starting (t1, t2, t3p) in pyscf's
        layout (t3p: the whole packed array, every rank passes the same). comm: an mpi4py communicator (one rank per
        device) or a SimulatedComm group; with more than one rank the T3 rows are split over the ranks (RowSlabs,
        RankSplit), every rank calls this together, and one block size serves every loop nest (numerics.ccsdt.blksize,
        else RCCSDT_DEVICE_SPLIT_BLKSIZE). host_integrals: the bare <pq|rs> stays in host memory and only the T1-dressed
        copy is on the device; None (default) = True with more than one rank, False with one. The integrals and
        the RestrictedHamiltonian are held once per node (`_node_integrals`)."""
        require_pyscf_routines()
        s = (numerics if numerics is not None else Numerics()).ccsdt
        split = RankSplit(comm, xp) if comm is not None and comm.Get_size() > 1 else None
        mycc = RCCSDT(mf, frozen=frozen)
        mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = s.energy_tol, s.normt_tol, s.max_cycle
        mycc.diis_space, mycc.fp32_t3_diis, mycc.verbose = s.diis_space, s.fp32_t3_diis, verbose
        if s.blksize:
            mycc.blksize = mycc.blksize_oovv = mycc.blksize_oooo = s.blksize
        elif split is not None:
            mycc.blksize = mycc.blksize_oovv = mycc.blksize_oooo = RCCSDT_DEVICE_SPLIT_BLKSIZE
        mycc.diis_t3 = s.diis_t3
        store = np.dtype(s.t3_dtype)
        if s.fp32_t3_diis and (split is None or split.rank == 0):
            flag('rccsdt_t3_diis_fp32', 'device RCCSDT keeps the T3 part of its DIIS history in float32 '
                 '(Numerics.ccsdt.fp32_t3_diis); convergence is still decided in float64', FP32T3DIIS)
        if store == np.float32 and (split is None or split.rank == 0):
            flag('rccsdt_t3_fp32', 'device RCCSDT stores its packed T3 and R3 in float32 '
                 '(Numerics.ccsdt.t3_dtype); they are read into float64 and every sum runs in float64',
                 FP32T3Storage)
        t0 = time.perf_counter()
        eris, ham = _node_integrals(mycc, comm)
        nocc = mycc.nocc
        t_ao2mo = time.perf_counter() - t0
        if host_integrals is None:
            host_integrals = split is not None
        eris = _eris_to(eris, xp, host_integrals)
        nvir = mycc.nmo - nocc
        t3_shape = (comb(nocc + 2, 3), nvir, nvir, nvir)
        t0 = time.perf_counter()
        with device_mode(xp):
            if tamps is None:
                t1, t2 = _init_t12(mycc, eris)
                t3 = _new_t3(t3_shape, store, split)
                tamps = [xp.asarray(t1), xp.asarray(t2), t3]
            elif split is None and store == np.float64:
                tamps = [xp.ascontiguousarray(xp.asarray(a)) for a in tamps]
            elif split is None:
                t3 = _new_t3(t3_shape, store, None)
                t3.local[...] = xp.asarray(tamps[2]).reshape(t3_shape)
                tamps = [xp.ascontiguousarray(xp.asarray(tamps[0])), xp.ascontiguousarray(xp.asarray(tamps[1])), t3]
            else:
                t3 = split.new(t3_shape, store)
                rows = np.asarray(to_host(tamps[2])).reshape(t3_shape)[t3.row0:t3.row0 + t3.n_local]
                t3.local[...] = xp.asarray(rows)
                split.barrier()
                tamps = [xp.ascontiguousarray(xp.asarray(tamps[0])), xp.ascontiguousarray(xp.asarray(tamps[1])), t3]
            if split is not None:
                split.compile()
                mycc._split = split
            mycc.kernel(tamps=tamps, eris=eris)
        t1, t2, t3p = mycc.tamps
        record = dict(energy_tol=s.energy_tol, normt_tol=s.normt_tol, cycles_cap=s.max_cycle,
                      host_integrals=bool(host_integrals), diis_space=s.diis_space,
                      fp32_t3_diis=bool(s.fp32_t3_diis), t3_dtype=s.t3_dtype, diis_t3=bool(s.diis_t3),
                      cycles=int(mycc.cycles),
                      converged=bool(mycc.converged), time_ao2mo_s=t_ao2mo, time_cc_s=time.perf_counter() - t0,
                      blksize=[mycc.blksize, mycc.blksize_oovv, mycc.blksize_oooo],
                      stages_s=dict(getattr(mycc, '_stages', {})), ranks=1 if split is None else split.size)
        if split is not None:
            record['r3_owner_loads'] = [float(x) for x in split.loads]
        if not mycc.converged and (split is None or split.rank == 0):
            flag('rccsdt_device_not_converged', f'device RCCSDT not converged in {s.max_cycle} cycles (energy tol '
                 f'{s.energy_tol:.1e}, update norm tol {s.normt_tol:.1e}); the last amplitudes are kept',
                 RCCSDTNotConverged)
        e_cc = _cc_energy(ham, to_host(t1), to_host(t2))
        return cls(ham, t1, t2, t3p, mycc.tri2block_map, mycc.tri2block_mask, e_cc, float(mycc.e_tot),
                   mycc.converged, xp=xp, record=record)

    @property
    def nocc(self):
        return self.ham.no

    @property
    def nvir(self):
        return self.ham.nv

    def t3_source(self, xp=None):
        """PackedT3 of these amplitudes on array module xp (default the run's), unpacked by the device kernel on a
        device."""
        from src.SingleReference.CC.ccsdt.eom.ip_ea_device import PackedT3
        xp = xp if xp is not None else self.xp
        if isinstance(self.t3p, RowSlabs):
            # every rank reads every slab: the run's array module only
            if xp is not self.xp:
                raise ValueError('a T3 split over ranks is read on the array module of its run')
            return PackedT3(self.t3p, self.tri_map, self.tri_mask, self.nocc, self.nvir, xp=xp,
                            unpack=_device_unpack(xp))
        t3p = xp.ascontiguousarray(xp.asarray(self.t3p))
        unpack = None if xp is np else _device_unpack(xp)
        return PackedT3(t3p, self.tri_map, self.tri_mask, self.nocc, self.nvir, xp=xp, unpack=unpack)

    def t3_packed_host(self):
        """The whole packed T3 on the host (with T3 split over device ranks: collective, every rank calls it)."""
        if isinstance(self.t3p, RowSlabs):
            return self.t3p.gather_host().astype(np.float64, copy=False)
        return np.asarray(to_host(self.t3p))

    def restricted_t1_t2ab(self):
        """t1 (a, i) and t2(ab) (a, b, i, j) of ground.restricted's layout, on the host."""
        t1, t2 = np.asarray(to_host(self.t1)), np.asarray(to_host(self.t2))
        return np.ascontiguousarray(t1.T), np.ascontiguousarray(t2.transpose(2, 3, 0, 1))

    @property
    def amplitudes(self):
        """(t1_aa, t2_aaaa, t2_abab, t3_aaaaaa, t3_aabaab, t3_abbabb) on the host, ground.restricted's layout
        (full T3 blocks: small systems only)."""
        if self._amps is None:
            from src.SingleReference.CC.ccsdt.eom.ip_ea_device import same_spin_t3
            t1, t2ab = self.restricted_t1_t2ab()
            mycc = rccsdt.RCCSDT.__new__(rccsdt.RCCSDT)
            mycc.nocc, mycc.nmo = self.nocc, self.nocc + self.nvir
            mycc.tri2block_map, mycc.tri2block_mask = self.tri_map, self.tri_mask
            t3f = rccsdt.tamps_tri2full_rhf(mycc, self.t3_packed_host())
            aab = np.ascontiguousarray((t3f - t3f.transpose(1, 0, 2, 3, 4, 5)).transpose(3, 4, 5, 0, 1, 2))
            self._amps = (t1, t2ab - t2ab.transpose(1, 0, 2, 3), t2ab, same_spin_t3(aab), aab,
                          np.ascontiguousarray(np.einsum('bcajki->abcijk', aab)))
        return self._amps


def _cc_energy(ham, t1, t2):
    """CC energy (reference included) of pyscf's T1, T2 with the restricted Hamiltonian: the generated expression
    of ground.restricted."""
    from src.SingleReference.CC.ccsdt.generated.restricted import amplitudes_restricted as TR
    t1w = np.ascontiguousarray(t1.T)
    t2ab = np.ascontiguousarray(t2.transpose(2, 3, 0, 1))
    t2aa = t2ab - t2ab.transpose(1, 0, 2, 3)
    return float(TR.cc_energy_restricted(t1w, t1w, t2aa, t2ab, t2aa, ham.f, ham.f, ham.g_aaaa, ham.g_abab,
                                         ham.g_aaaa, ham.o, ham.v))


def _device_unpack(xp):
    """pyscf's unpack_t3_tri2block_ signature, run by the device kernel (for PackedT3 on a device)."""
    def unpack(*args):
        prev = _ACTIVE['xp']
        _ACTIVE['xp'] = xp
        try:
            return unpack_t3_tri2block_(*args)
        finally:
            _ACTIVE['xp'] = prev
    return unpack
