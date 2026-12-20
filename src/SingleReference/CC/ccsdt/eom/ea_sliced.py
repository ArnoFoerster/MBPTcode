"""EA-EOM-CCSDT matrix-vector product for molecules whose 3p2h block does not fit one device: the 3p2h part of the
vector and of the sigma is never held whole.

At aug-cc-pVDZ size (20 occupied, about 190 virtual orbitals) one unpacked 3p2h spin block (nv^3 no^2) is about 23 GB;
the three blocks, the sigma blocks and the temporaries of the full device sector (eom.ip_ea_device.DeviceEOMSector)
do not fit one GPU. Here:

* Vector layout (EALayout): rank-major. Rank r owns the first particle indices A_r = {r, r + size, ...} and holds the
  unique elements of every 3p2h block whose first index (the smallest of the antisymmetric group that holds a) lies
  in A_r; rank 0 also holds the 1p and 2p1h blocks in front (BlockPacker order of eom.ip_ea_restricted). Each rank's
  segment is padded to the longest one (m), so the distributed Davidson (Solvers.distributed_davidson, LocalRows)
  gathers equal pieces.
* Input: every rank gets the whole padded vector; a 3p2h block is a LazyR3 that unpacks any slab on demand (sorting
  the antisymmetric groups, with the permutation sign): one CUDA pass on a GPU, checked once against the array
  version; array operations otherwise.
* Output: the 3p2h sigma of rank r is only its slab sigma[A_r, ...] (SlabSigma). Every r-linear contraction whose
  result is 3p2h shaped is deferred (LazyTerm) and evaluated when it is accumulated, restricted to the label that lands
  on the slab axis (one evaluation per distinct label among the antisymmetrizer's permutations), with its LazyR3 or
  LazyT3 operand read slab by slab. Everything else (1p/2p1h sigma, r-dependent prefixes) is shared over the ranks
  (r3 slabs or T3 blocks round robin, large plain contractions cut) and summed.
* Intermediates: built one sigma block (k, l) at a time; on a device those above EOM_SLICED_HOST_INTER_ELEMS are kept
  in pinned host memory and copied to the device at each use (counted in `profile`: bytes and seconds).

Same generated equations and the same matrix as the restricted sector; omega = E(N+1) - E_CC, EA = -omega.
"""
import threading
import time
from itertools import product

import numpy as np

from src.Base.numerics.constants import (EOM_DEVICE_T3_BLOCK_ELEMS, EOM_SLICED_HOST_INTER_ELEMS,
                                         EOM_SLICED_R3_CHUNK_ELEMS)
from src.Solvers.distributed_davidson import LocalRows
from src.SingleReference.CC.ccsdt.eom import ip_ea_device as dev
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import SECTOR_BLOCKS, BlockPacker

BLOCKS3 = ('r3_aaaaa', 'r3_aabab', 'r3_abbbb')
OCC = set('ijklmnopqrstIJKLMNOPQRST')

# CUDA source of one slab unpack: out[q0, ..., q4] = sign * x[packed index of the sorted tuple] (0 when an
# antisymmetric pair repeats)
_UNPACK_SRC = r'''
long long r = i;
long long q4 = r % n4; r /= n4;
long long q3 = r % n3; r /= n3;
long long q2 = r % n2; r /= n2;
long long q1 = r % n1; r /= n1;
long long q0 = r;
long long A = s0 + q0 * t0, B = s1 + q1 * t1, Cv = s2 + q2 * t2, P = s3 + q3 * t3, Q = s4 + q4 * t4;
long long nij = no * (no - 1) / 2;
double sg = 1.0;
long long idx = -1, tt;
if (blk == 0) {
  if (A != B && A != Cv && B != Cv && P != Q) {
    long long u = A, v = B, w = Cv, p = P, q = Q;
    if (u > v) { tt = u; u = v; v = tt; sg = -sg; }
    if (v > w) { tt = v; v = w; w = tt; sg = -sg; }
    if (u > v) { tt = u; u = v; v = tt; sg = -sg; }
    if (p > q) { tt = p; p = q; q = tt; sg = -sg; }
    long long bb = v - u - 1, cc = w - u - 1;
    idx = aoff[u] + (cc * (cc - 1) / 2 + bb) * nij + q * (q - 1) / 2 + p;
  }
} else if (blk == 1) {
  if (A != B) {
    long long u = A, v = B;
    if (u > v) { tt = u; u = v; v = tt; sg = -sg; }
    idx = aoff[u] + (v - u - 1) * (nv * no * no) + Cv * (no * no) + P * no + Q;
  }
} else {
  if (B != Cv && P != Q) {
    long long v = B, w = Cv, p = P, q = Q;
    if (v > w) { tt = v; v = w; w = tt; sg = -sg; }
    if (p > q) { tt = p; p = q; q = tt; sg = -sg; }
    idx = aoff[A] + (w * (w - 1) / 2 + v) * nij + q * (q - 1) / 2 + p;
  }
}
out = (idx >= 0) ? sg * x[idx] : 0.0;
'''
_KERNEL = {}
_KERNEL_LOCK = threading.Lock()


def _c2(n):
    return n * (n - 1) // 2


def _is_device(xp):
    return xp is not np


def _sync(xp):
    if _is_device(xp):
        xp.cuda.get_current_stream().synchronize()


class Profile:
    """Seconds and bytes per category of one matvec (device synchronized), e.g. 'h2d_inter_s', 'h2d_inter_bytes'."""

    def __init__(self, xp):
        self.xp, self.data = xp, {}

    def add(self, key, value):
        self.data[key] = self.data.get(key, 0) + value

    def timed(self, key):
        return _Timer(self, key)


class _Timer:
    def __init__(self, prof, key):
        self.prof, self.key = prof, key

    def __enter__(self):
        _sync(self.prof.xp)
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        _sync(self.prof.xp)
        self.prof.add(self.key + '_s', time.perf_counter() - self.t0)


class EALayout:
    """Rank-major packed layout of the anion vector (module docstring). Rank r owns the first particle indices
    a = r, r + size, ... (strided: the packed rows and the slab work are both balanced)."""

    def __init__(self, no, nv, size, xp=np):
        self.no, self.nv, self.size, self.xp = no, nv, size, xp
        self.A = [slice(r, nv, size) for r in range(size)]
        blocks = SECTOR_BLOCKS['ea']
        self.small = [BlockPacker(types, groups, no, nv) for k in (1, 2) for _, types, groups in blocks[k]]
        self.small_names = [name for k in (1, 2) for name, _, _ in blocks[k]]
        self.n_small = sum(p.size for p in self.small)
        nij = _c2(no)
        # unique elements whose first (smallest, for an antisymmetric group) index is a, per block
        per_a = {'r3_aaaaa': [_c2(nv - 1 - a) * nij for a in range(nv)],
                 'r3_aabab': [(nv - 1 - a) * nv * no * no for a in range(nv)],
                 'r3_abbbb': [_c2(nv) * nij for a in range(nv)]}
        cnt, base = {}, {}
        for b in BLOCKS3:
            bt = np.zeros(nv, dtype=np.int64)
            for r in range(size):
                o = 0
                for a in range(r, nv, size):
                    bt[a] = o
                    o += per_a[b][a]
                cnt[r, b] = o
            base[b] = bt
        self.n_local = [(self.n_small if r == 0 else 0) + sum(cnt[r, b] for b in BLOCKS3) for r in range(size)]
        self.m = max(self.n_local)
        self.dim = sum(self.n_local)
        self.seg = {}                                    # (rank, block) -> offset inside the rank's segment
        for r in range(size):
            o = self.n_small if r == 0 else 0
            for b in BLOCKS3:
                self.seg[r, b] = o
                o += cnt[r, b]
        # per block and first index a: padded global offset of a's elements (rank a % size, segment at rank * m)
        self.aoff_host = {b: np.array([(a % size) * self.m + self.seg[a % size, b] + base[b][a] for a in range(nv)],
                                      dtype=np.int64) for b in BLOCKS3}
        self.aoff = {b: xp.asarray(v) for b, v in self.aoff_host.items()}
        self.kernel_checked = False

    def n1_local(self, rank):
        return self.nv if rank == 0 else 0

    def rows(self, rank):
        return range(rank, self.nv, self.size)

    def index(self, blk, a, b, c, i, j, xp=None):
        """Padded global index of canonical elements (a<b<c, i<j for aaaaa; a<b for aabab; b<c, i<j for abbbb),
        broadcast int64 arrays."""
        xp = self.xp if xp is None else xp
        aoff = self.aoff_host[blk] if xp is np else self.aoff[blk]
        nv, no = self.nv, self.no
        nij = _c2(no)
        if blk == 'r3_aaaaa':
            bb, cc = b - a - 1, c - a - 1
            loc = (cc * (cc - 1) // 2 + bb) * nij + j * (j - 1) // 2 + i
        elif blk == 'r3_aabab':
            loc = (b - a - 1) * (nv * no * no) + c * (no * no) + i * no + j
        else:
            loc = (c * (c - 1) // 2 + b) * nij + j * (j - 1) // 2 + i
        return aoff[a] + loc

    # -- slabs of the full antisymmetric blocks ------------------------------------------------------------------
    def unpack(self, x, blk, sl):
        """Slab x_blk[sl] (sl: five slices) of the full antisymmetric block from the padded vector x: one CUDA pass on
        a device (checked once against the array version, which it replaces), array operations otherwise."""
        if not _is_device(self.xp):
            return self._unpack_arrays(x, blk, sl)
        if not self.kernel_checked:
            small = tuple(slice(0, min(d, 3)) for d in (self.nv,) * 3 + (self.no,) * 2)
            sl0 = (slice(0, min(self.nv, 5)),) + small[1:]
            for b in BLOCKS3:
                if not bool((self._unpack_kernel(x, b, sl0) == self._unpack_arrays(x, b, sl0)).all()):
                    raise RuntimeError(f'the slab unpack kernel differs from the array version on block {b}')
            self.kernel_checked = True
        return self._unpack_kernel(x, blk, sl)

    def _unpack_kernel(self, x, blk, sl):
        xp = self.xp
        with _KERNEL_LOCK:
            if 'unpack' not in _KERNEL:
                pars = ', '.join(f'int64 {n}' for n in ('s0', 't0', 'n0', 's1', 't1', 'n1', 's2', 't2', 'n2', 's3',
                                                        't3', 'n3', 's4', 't4', 'n4', 'blk', 'nv', 'no'))
                # no fused multiply-add: the kernel's index arithmetic and sign product are exact either way, the
                # flag keeps every device kernel of the package bit-reproducible
                _KERNEL['unpack'] = xp.ElementwiseKernel(f'raw float64 x, raw int64 aoff, {pars}', 'float64 out',
                                                         _UNPACK_SRC, 'eom_ea_unpack_r3', options=('--fmad=false',))
        dims = (self.nv,) * 3 + (self.no,) * 2
        args, shp = [], []
        for s_, d in zip(sl, dims):
            st, sp_, stp = s_.indices(d)
            n = len(range(st, sp_, stp))
            shp.append(n)
            args += [np.int64(st), np.int64(stp), np.int64(n)]
        out = xp.empty(tuple(shp))
        if out.size:
            _KERNEL['unpack'](x, self.aoff[blk], *args, np.int64(BLOCKS3.index(blk)), np.int64(self.nv),
                              np.int64(self.no), out)
        return out

    def _unpack_arrays(self, x, blk, sl):
        xp = self.xp
        dims = (self.nv,) * 3 + (self.no,) * 2
        ar = [xp.arange(*s.indices(d), dtype=np.int64) for s, d in zip(sl, dims)]
        shp = [len(a) for a in ar]
        g = [a.reshape([-1 if k == n else 1 for k in range(5)]) for n, a in enumerate(ar)]
        a, b, c, i, j = g
        if blk == 'r3_aaaaa':
            sign = 1 - 2 * (((a > b).astype(np.int64) + (a > c) + (b > c) + (i > j)) % 2)
            valid = (a != b) & (a != c) & (b != c) & (i != j)
            s0 = xp.minimum(xp.minimum(a, b), c)
            s2 = xp.maximum(xp.maximum(a, b), c)
            s1 = a + b + c - s0 - s2
            idx = self.index(blk, s0, s1, s2, xp.minimum(i, j), xp.maximum(i, j))
        elif blk == 'r3_aabab':
            sign = 1 - 2 * (a > b).astype(np.int64)
            valid = (a != b) & (c >= 0)
            idx = self.index(blk, xp.minimum(a, b), xp.maximum(a, b), c, i, j)
        else:
            sign = 1 - 2 * (((b > c).astype(np.int64) + (i > j)) % 2)
            valid = (b != c) & (i != j) & (a >= 0)
            idx = self.index(blk, a, xp.minimum(b, c), xp.maximum(b, c), xp.minimum(i, j), xp.maximum(i, j))
        idx = xp.broadcast_to(idx, shp)
        valid = xp.broadcast_to(valid, shp)
        out = xp.where(valid, x[xp.where(valid, idx, 0)], 0.0)
        return out * xp.broadcast_to(sign, shp)

    def _canonical_a(self, blk, a, xp=None):
        """(mask over (b, c, i, j), padded global index of the masked elements) for one first index a."""
        xp = self.xp if xp is None else xp
        nv, no = self.nv, self.no
        b = xp.arange(nv).reshape(-1, 1, 1, 1)
        c = xp.arange(nv).reshape(1, -1, 1, 1)
        i = xp.arange(no).reshape(1, 1, -1, 1)
        j = xp.arange(no).reshape(1, 1, 1, -1)
        if blk == 'r3_aaaaa':
            mask = (b > a) & (c > b) & (j > i)
        elif blk == 'r3_aabab':
            mask = (b > a) & (c >= 0) & (i >= 0) & (j >= 0)
        else:
            mask = (c > b) & (j > i) & (i >= 0)
        mask = xp.broadcast_to(mask, (nv, nv, no, no))
        idx = xp.broadcast_to(self.index(blk, a, b, c, i, j, xp=xp), (nv, nv, no, no))[mask]
        return mask, idx

    def pack_slab(self, slab, blk, rank, out):
        """out (rank segment, length m) <- unique elements of slab = sigma_blk[A_rank, ...]."""
        base = rank * self.m
        for k, a in enumerate(self.rows(rank)):
            mask, idx = self._canonical_a(blk, a)
            out[idx - base] = slab[k][mask]
        return out

    def diag_local(self, rank, eps_o, eps_v):
        """Orbital-energy differences of rank `rank`'s segment (host, length n_local[rank])."""
        d = np.zeros(self.m)
        if rank == 0:
            d[:self.n_small] = np.concatenate([p.diagonal(eps_o, eps_v) for p in self.small])
        eo, ev = np.asarray(eps_o), np.asarray(eps_v)
        dv = ev.reshape(-1, 1, 1, 1) + ev.reshape(1, -1, 1, 1) - eo.reshape(1, 1, -1, 1) - eo.reshape(1, 1, 1, -1)
        for blk in BLOCKS3:
            for a in self.rows(rank):
                mask, idx = self._canonical_a(blk, a, xp=np)
                d[idx - rank * self.m] = (ev[a] + dv)[mask]
        return d[:self.n_local[rank]]

    # -- conversion from and to the packed vector of eom.ip_ea_restricted (small systems: full blocks) -----------
    def from_packed(self, x, blocks):
        """Padded rank-major vector (host, size * m) of a RestrictedEOMSector-packed EA vector x; blocks: that
        sector's (k, name, BlockPacker) list."""
        out = np.zeros(self.size * self.m)
        off = 0
        full = {}
        for k, name, p in blocks:
            seg = np.asarray(x[off:off + p.size])
            off += p.size
            if k < 3:
                out[self._small_offset(name):self._small_offset(name) + p.size] = seg
            else:
                full[name] = p.unpack(seg)
        for blk in BLOCKS3:
            for a in range(self.nv):
                mask, idx = self._canonical_a(blk, a, xp=np)
                out[idx] = full[blk][a][mask]
        return out

    def to_packed(self, y, blocks):
        """Inverse of from_packed: RestrictedEOMSector-packed vector of a padded rank-major vector y."""
        y = np.asarray(y)
        parts = []
        for k, name, p in blocks:
            if k < 3:
                parts.append(y[self._small_offset(name):self._small_offset(name) + p.size])
            else:
                x = np.zeros(self.size * self.m)
                x[:] = y
                full = self._unpack_host(x, name)
                parts.append(p.pack(full))
        return np.concatenate(parts)

    def _unpack_host(self, x, blk):
        keep = self.xp
        self.xp = np
        try:
            return self._unpack_arrays(x, blk, (slice(None),) * 5)
        finally:
            self.xp = keep

    def _small_offset(self, name):
        i = self.small_names.index(name)
        return sum(p.size for p in self.small[:i])


class LazyR3:
    """One 3p2h spin block of the trial vector, read slab by slab from the padded packed vector."""

    def __init__(self, x, layout, blk, prof):
        self.x, self.layout, self.blk, self.prof = x, layout, blk, prof
        nv, no = layout.nv, layout.no
        self.shape, self.ndim = (nv, nv, nv, no, no), 5

    def get(self, sl):
        with self.prof.timed('r3_unpack'):
            return self.layout.unpack(self.x, self.blk, sl)


class LazyTerm:
    """A deferred r-linear contraction with a 3p2h-shaped result (optionally transposed)."""

    def __init__(self, subs, ops, perm=None):
        self.subs, self.ops = subs, ops
        self.out = subs.split('->')[1]
        self.perm = tuple(range(len(self.out))) if perm is None else perm
        self.ndim = len(self.out)

    def transpose(self, *axes):
        p = axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes
        return LazyTerm(self.subs, self.ops, tuple(self.perm[k] for k in p))


class SlabSigma:
    """sigma[rows, ...] of one rank: rows is its (strided) slice of the first axis."""

    def __init__(self, rows, shape, xp):
        self.rows = rows
        self.data = xp.zeros((len(range(*rows.indices(shape[0]))),) + tuple(shape[1:]))


def _sizes(ins, ops, restrict):
    sizes = {}
    for s, o in zip(ins, ops):
        sizes.update(zip(s, o.shape))
    for c, sl in restrict.items():
        if c in sizes:
            sizes[c] = len(range(*sl.indices(sizes[c])))
    return sizes


def _cut(sub, o, restrict, extra=None):
    sl = tuple((extra or {}).get(c, restrict.get(c, slice(None))) for c in sub)
    return o[sl] if any(s != slice(None) for s in sl) else o


def _chunks(rng, n, per):
    """(absolute slice, slice relative to rng) pairs covering rng (a slice of range(n)) in pieces of `per`."""
    start, stop, stride = rng.indices(n)
    pos = range(start, stop, stride)
    return [(slice(pos[s], pos[min(len(pos), s + per) - 1] + 1, stride), slice(s, min(len(pos), s + per)))
            for s in range(0, len(pos), per)]


def _is_3p2h(out):
    return len(out) == 5 and sum(c in OCC for c in out) == 2 and all(c not in OCC for c in out[:3])


class _Namespace:
    """The generated module's `np` under the sliced engine: the array module, except that a 3p2h-shaped sigma
    allocated while the slab mode is on is this rank's slab."""

    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, name):
        return getattr(self.engine.xp, name)

    def zeros(self, shape, *a, **kw):
        e = self.engine
        lay = e.layout
        if e.slab and tuple(shape) == (lay.nv,) * 3 + (lay.no,) * 2:
            return SlabSigma(lay.A[e.rank], shape, e.xp)
        return e.xp.zeros(shape, *a, **kw)


class _SlicedEngine(dev.Engine):
    """The contractions of the sliced EA sector (module docstring) on top of the device engine."""

    def __init__(self, xp, coll, block_elems, layout, chunk_elems, prof):
        super().__init__(xp, coll, block_elems)
        self.layout, self.chunk_elems, self.prof = layout, chunk_elems, prof
        self.slab = False
        self.namespace = _Namespace(self)

    def evaluate(self, subs, ops, restrict, split):
        """einsum(subs, *ops) with every label in `restrict` limited to its slice, LazyR3 / LazyT3 operands read slab
        by slab. split: share the slabs or blocks over the ranks and sum (else this rank computes all of it)."""
        xp = self.xp
        lhs, out = subs.split('->')
        ins = lhs.split(',')
        r3k = [k for k, o in enumerate(ops) if isinstance(o, LazyR3)]
        t3k = [k for k, o in enumerate(ops) if isinstance(o, dev.LazyT3)]
        if len(r3k) + len(t3k) > 1:
            raise NotImplementedError(f'two lazy operands in {subs}')
        nshare = self.size if split else 1
        sizes = _sizes(ins, ops, restrict)
        res = xp.zeros(tuple(sizes[c] for c in out))
        if r3k:
            k = r3k[0]
            rsub = ins[k]
            # chunk axis: a restricted label first (smaller slab), then an output label (disjoint writes), else summed
            cand = [c for c in rsub if c in restrict] or [c for c in rsub if c in out] or list(rsub)
            L = max(cand, key=lambda c: sizes[c])
            nL = ops[k].shape[rsub.index(L)]
            rng = restrict.get(L, slice(0, nL))
            other = int(np.prod([sizes[c] for c in rsub if c != L]))
            per = max(1, min(sizes[L], self.chunk_elems // max(1, other)))
            if nshare > 1:
                per = min(per, max(1, -(-sizes[L] // (2 * nshare))))
            for n, (ch, loc) in enumerate(_chunks(rng, nL, per)):
                if nshare > 1 and n % nshare != self.rank:
                    continue
                rsl = tuple(ch if c == L else restrict.get(c, slice(0, d)) for c, d in zip(rsub, ops[k].shape))
                args = [ops[k].get(rsl) if q == k else _cut(s, o, restrict, {L: ch})
                        for q, (s, o) in enumerate(zip(ins, ops))]
                if L in out:
                    res[tuple(loc if c == L else slice(None) for c in out)] += self.plain(subs, *args)
                else:
                    res += self.plain(subs, *args)
        elif t3k:
            t3 = ops[t3k[0]]
            occ = ins[t3k[0]][3:]
            vir = ins[t3k[0]][:3]
            dims = self.block_dims(t3.no, t3.nv, occ, out, size=nshare)
            for n, rng in enumerate(product(*[dev.ranges(t3.no, d) for d in dims])):
                if nshare > 1 and n % nshare != self.rank:
                    continue
                sl = dict(zip(occ, rng))
                blk = t3.block(*rng)
                vcut = tuple(restrict.get(c, slice(None)) for c in vir)
                if any(s != slice(None) for s in vcut):
                    blk = blk[vcut]
                args = [blk if o is t3 else _cut(s, o, restrict, sl) for s, o in zip(ins, ops)]
                res[tuple(sl.get(c, slice(None)) for c in out)] += self.plain(subs, *args)
        else:
            args = [_cut(s, o, restrict) for s, o in zip(ins, ops)]
            if split and not restrict:
                r = self.split(subs, args)
                return self.plain(subs, *args) if r is None else r
            return self.plain(subs, *args)
        if nshare > 1:
            self.coll.sum(res)
        return res

    def einsum(self, subs, *ops, optimize=True):
        if self.slab and _is_3p2h(subs.split('->')[1]):
            return LazyTerm(subs, ops)
        if not any(isinstance(o, (LazyR3, dev.LazyT3)) for o in ops):
            res = self.split(subs, ops)
            return self.plain(subs, *ops) if res is None else res
        return self.evaluate(subs, ops, {}, split=True)

    def pacc(self, res, terms):
        if not isinstance(res, SlabSigma):
            return dev.Engine.pacc(res, terms)
        # one restricted evaluation per distinct label landing on the slab axis, freed before the next one
        groups = {}
        for c, t in terms:
            groups.setdefault((id(t.ops), t.subs, t.out[t.perm[0]]), []).append((c, t))
        for (_, subs, L), members in groups.items():
            val0 = self.evaluate(subs, members[0][1].ops, {L: res.rows}, split=False)
            for c, t in members:
                val = val0.transpose(t.perm)
                if c == 1:
                    res.data += val
                elif c == -1:
                    res.data -= val
                else:
                    res.data += c * val
            del val0
        return res


class HostIntermediates(dict):
    """Intermediates: on a device, entries above EOM_SLICED_HOST_INTER_ELEMS are kept in pinned host memory and
    copied to the device at each use (bytes and seconds counted in the profile)."""

    def __init__(self, xp, prof, host_elems=EOM_SLICED_HOST_INTER_ELEMS):
        super().__init__()
        self.xp, self.prof, self.host_elems = xp, prof, host_elems
        self.host_bytes, self.dev_bytes = 0, 0

    def put(self, key, val):
        if _is_device(self.xp) and getattr(val, 'size', 1) > self.host_elems:
            import cupyx
            h = cupyx.empty_pinned(val.shape, dtype=val.dtype)
            self.xp.ascontiguousarray(val).get(out=h)
            dict.__setitem__(self, key, h)
            self.host_bytes += h.nbytes
        else:
            dict.__setitem__(self, key, val)
            self.dev_bytes += int(getattr(val, 'nbytes', 8))

    def __getitem__(self, key):
        v = dict.__getitem__(self, key)
        if _is_device(self.xp) and isinstance(v, np.ndarray):
            self.prof.add('h2d_inter_bytes', v.nbytes)
            with self.prof.timed('h2d_inter'):
                return self.xp.asarray(v)
        return v


class SlicedEASector(dev.DeviceEOMSector):
    """EA-EOM-CCSDT with the sliced 3p2h layout (module docstring); arguments as ip_ea_device.DeviceEOMSector
    (sector 'ea'). chunk_elems: elements of one unpacked 3p2h slab chunk. Each rank calls matvec_local with the same
    whole padded vector and gets its own rows; `local_rows()` hands that to Solvers.distributed_davidson."""

    FULL_PACK = False

    def __init__(self, f, g, nocc, t1, t2ab, t3, e_cc, xp=np, coll=None, block_elems=EOM_DEVICE_T3_BLOCK_ELEMS,
                 chunk_elems=EOM_SLICED_R3_CHUNK_ELEMS):
        super().__init__('ea', f, g, nocc, t1, t2ab, t3, e_cc, xp=xp, coll=coll, block_elems=block_elems)
        self.rank = self.coll.rank
        self.layout = EALayout(self.no, self.nv, self.coll.size, xp=xp)
        self.small_packers = [dev.DevicePacker(p, xp) for p in self.layout.small]
        self.prof = Profile(xp)
        self.engine = _SlicedEngine(xp, self.coll, block_elems, self.layout, chunk_elems, self.prof)
        self.profile = []          # one dict per matvec: seconds and bytes per category

    def build_intermediates(self):
        """One (k, l) sigma block at a time, so that only that block's intermediates are on the device together; the
        large ones go to host memory on a device (HostIntermediates)."""
        inter = HostIntermediates(self.xp, self.prof)
        with dev.active(self.engine, self.terms):
            for k in (1, 2, 3):
                for l in (1, 2, 3):
                    part = self.terms.build_intermediates({(k, l)}, *self.args)
                    for key in list(part):
                        if key not in inter:
                            inter.put(key, part[key])
                        del part[key]
                    del part
                    if _is_device(self.xp):
                        self.xp.get_default_memory_pool().free_all_blocks()
        self.inter = inter

    def diag_local(self):
        return self.layout.diag_local(self.rank, self.eps[:self.no], self.eps[self.no:])

    def local_rows(self):
        lay = self.layout
        return LocalRows(lay.m, lay.n_local[self.rank], self.diag_local(), self.matvec_local,
                         n_lead_local=lay.n1_local(self.rank))

    def matvec(self, x):
        raise NotImplementedError('the sliced sector has no whole-vector matvec: use matvec_local')

    def matvec_local(self, x):
        """This rank's segment (length layout.m) of M x; x: the whole padded vector (size * m) on the device."""
        if self.inter is None:
            self.build_intermediates()
        self.n_matvec += 1
        self.prof.data = {}
        t0 = time.perf_counter()
        lay, xp, eng = self.layout, self.xp, self.engine
        x = xp.asarray(x)
        r, off = {}, 0
        with self.prof.timed('pack'):
            for name, pk in zip(lay.small_names, self.small_packers):
                r[name] = pk.unpack(x[off:off + pk.size])
                off += pk.size
        for b in BLOCKS3:
            r[b] = LazyR3(x, lay, b, self.prof)
        blocks = SECTOR_BLOCKS['ea']
        rk = {k: [r[name] for name, _, _ in blocks[k]] for k in (1, 2, 3)}
        y = xp.zeros(lay.m)
        rows = lay.A[self.rank]
        off = 0
        with dev.active(eng, self.terms):
            try:
                for k in (1, 2, 3):
                    for name, _, _ in blocks[k]:
                        spin = name.split('_')[1]
                        eng.slab = k == 3
                        fn = [getattr(self.terms, f'{self.prefix}{k}{l}_{spin}') for l in (1, 2, 3)]
                        if k < 3:
                            s = -self.e_cc * r[name]
                            for l in (1, 2, 3):
                                s = s + fn[l - 1](*rk[l], *self.args, self.inter)
                            pk = self.small_packers[lay.small_names.index(name)]
                            if self.rank == 0:
                                y[off:off + pk.size] = pk.pack(s)
                            off += pk.size
                        else:
                            slab = -self.e_cc * r[name].get((rows,) + (slice(None),) * 4)
                            for l in (1, 2, 3):
                                slab += fn[l - 1](*rk[l], *self.args, self.inter).data
                            with self.prof.timed('pack'):
                                lay.pack_slab(slab, name, self.rank, y)
                            del slab
            finally:
                eng.slab = False
        _sync(xp)
        rec = dict(self.prof.data)
        rec['wall_s'] = time.perf_counter() - t0
        self.profile.append(rec)
        return y
