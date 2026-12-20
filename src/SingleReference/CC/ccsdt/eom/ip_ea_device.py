"""Device realization of the restricted IP- and EA-EOM-CCSDT matrix-vector product (eom/ip_ea_restricted.py) for
large systems: the same generated sigma, run on an array module chosen by the caller (numpy, or cupy for GPUs), with
T3 never expanded and the work shared over the ranks of a collectives object.

* T3: a source gives T3(aab)[a, b, c, I, J, K] for blocks I, J, K of occupied indices (`DenseT3` from the six
  restricted blocks; `PackedT3` from pyscf's RCCSDT triangular storage, i <= j <= k rows). Each spin block of the
  sigma is a `LazyT3` of that source:
      T3(abb)[a, b, c, i, j, k] = T3(aab)[b, c, a, j, k, i],   T3(aaa) = T3(bbb) = same_spin_t3(T3(aab)),
  the last by virtual permutations only, so block by block.
* Integrals: <pq|rs> (physicist, real orbitals) kept once per symmetry orbit of its o/v blocks (`SymG`); the
  same-spin <pq||rs> is built per requested block (`AntiG`), large blocks (vvvv) at each use, so no second nmo^4
  array is held.
* The generated module runs unchanged with its globals `np`, `einsum` and `pacc` swapped, while a sector is active,
  for those of the array module: `einsum` contracts a term with a LazyT3 operand block by block over the three
  occupied T3 labels (the other operands and the output sliced along the same labels). With more than one rank the
  T3 blocks are shared out round-robin, and contractions above EOM_DEVICE_SPLIT_MIN_FLOPS are cut along their largest
  output label; the partial results are summed over the ranks. Everything else is replicated, so every rank calls
  the matvec with the same vector and returns the same image.
* Vectors: the packed layout of the CPU realization (one element per determinant), unpacked and packed on the device
  through precomputed index tables.

On one rank with numpy the matvec equals RestrictedEOMSector.matvec to rounding (the blocked contractions sum in
another order); the root search is the caller's (Solvers.distributed_davidson).
"""
import threading
from itertools import product

import numpy as np

from src.Base.numerics.constants import (EOM_DEVICE_ANTI_CACHE_ELEMS, EOM_DEVICE_SPLIT_MIN_FLOPS,
                                         EOM_DEVICE_T3_BLOCK_ELEMS)
from src.Base.utils.parallel.collectives import collectives, to_host
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import SECTOR_BLOCKS, SECTOR_TERMS, BlockPacker


def same_spin_t3(t3aab):
    """Closed-shell T3(aaa) = 1/2 sum over the virtual permutations P of sign(P) T3(aab) with P applied (any array
    module; the occupied axes are untouched, so it applies block by block)."""
    out = t3aab - t3aab.transpose(0, 2, 1, 3, 4, 5) - t3aab.transpose(2, 1, 0, 3, 4, 5)
    out += t3aab.transpose(1, 2, 0, 3, 4, 5) + t3aab.transpose(2, 0, 1, 3, 4, 5) - t3aab.transpose(1, 0, 2, 3, 4, 5)
    out *= 0.5
    return out


class DenseT3:
    """T3 source from the restricted T3(aab) block held whole, (a, b, c, i, j, k)."""

    def __init__(self, t3aab, xp=np):
        self.t3 = xp.asarray(t3aab)
        self.nv, self.no = self.t3.shape[0], self.t3.shape[3]

    def aab(self, I, J, K):
        return self.t3[:, :, :, I, J, K]


class PackedT3:
    """T3 source from pyscf's RCCSDT triangular storage: t3p with the tables of pyscf.cc.rccsdt.setup_tri2block_rhf.
    The full spin-adapted t[i, j, k, a, b, c] of a block is unpacked by `unpack(t3p, out, map, mask, i0, i1, j0, j1,
    k0, k1, nocc, nvir, ni, nj, nk)` (default pyscf's host routine; a device kernel with the same signature for
    device arrays), and T3(aab)[a, b, c, i, j, k] = t[i, j, k, a, b, c] - t[j, i, k, a, b, c]. Float32 storage
    (ground.device.RowSlabs with t3_dtype 'float32') is unpacked into float64 blocks by the same kernels; a plain
    float32 array with the default host routine is read through one float64 copy."""

    def __init__(self, t3p, tri_map, tri_mask, nocc, nvir, xp=np, unpack=None):
        if unpack is None and getattr(t3p, 'dtype', None) == np.float32:
            t3p = t3p.astype(np.float64)                # pyscf's host routine reads float64 (small systems)
        self.t3p, self.map, self.mask, self.no, self.nv, self.xp = t3p, tri_map, tri_mask, nocc, nvir, xp
        if unpack is None:
            from pyscf.cc.rccsdt import unpack_t3_tri2block_ as unpack
        self.unpack = unpack

    def _full(self, I, J, K):
        ni, nj, nk = I.stop - I.start, J.stop - J.start, K.stop - K.start
        buf = self.xp.empty((ni, nj, nk) + (self.nv,) * 3)
        self.unpack(self.t3p, buf, self.map, self.mask, I.start, I.stop, J.start, J.stop, K.start, K.stop,
                    self.no, self.nv, ni, nj, nk)
        return buf

    def aab(self, I, J, K):
        x = self._full(I, J, K)
        x -= self._full(J, I, K).transpose(1, 0, 2, 3, 4, 5)
        return x.transpose(3, 4, 5, 0, 1, 2)


class LazyT3:
    """One closed-shell spin block of T3 ('aaa', 'aab' or 'abb'), (a, b, c, i, j, k), read block by block from a T3
    source; only `blocked_einsum` contracts it."""

    def __init__(self, kind, source):
        self.kind, self.source = kind, source
        self.no, self.nv = source.no, source.nv
        self.shape = (self.nv,) * 3 + (self.no,) * 3
        self.ndim = 6

    def block(self, I, J, K):
        s = self.source
        if self.kind == 'aab':
            return s.aab(I, J, K)
        if self.kind == 'abb':
            return s.aab(J, K, I).transpose(2, 0, 1, 5, 3, 4)
        return same_spin_t3(s.aab(I, J, K))


def _perm_group():
    """Index permutations P with <p0 p1|p2 p3> = <p_P0 p_P1|p_P2 p_P3> for real orbitals."""
    gens = [(2, 1, 0, 3), (0, 3, 2, 1), (1, 0, 3, 2)]       # p<->r, q<->s, (pr)<->(qs)
    grp = {(0, 1, 2, 3)}
    while True:
        new = {tuple(a[b[i]] for i in range(4)) for a in grp for b in gens} | grp
        if new == grp:
            return sorted(grp)
        grp = new


class SymG:
    """<pq|rs> (physicist, real orbitals) kept as one block per symmetry orbit of the o/v block types; any requested
    o/v block is a transposed view of its stored representative. g: the full array (any module; the caller may drop
    it afterwards)."""

    PERMS = _perm_group()

    def __init__(self, g, nocc, xp=np):
        nmo = g.shape[0]
        self.o, self.v = slice(0, nocc), slice(nocc, nmo)
        self.shape, self.ndim = g.shape, 4
        self.store, self.map = {}, {}
        for T in product('ov', repeat=4):
            T = ''.join(T)
            for P in self.PERMS:
                TP = ''.join(T[P[k]] for k in range(4))
                if TP in self.store:
                    # X[i0..i3] = B[i_P0..i_P3]: axis k of B is index P[k] of X
                    self.map[T] = (TP, tuple(int(np.argsort(P)[j]) for j in range(4)))
                    break
            else:
                sl = tuple(self.o if c == 'o' else self.v for c in T)
                self.store[T] = xp.ascontiguousarray(xp.asarray(g[sl]))
                self.map[T] = (T, (0, 1, 2, 3))
        self.nbytes = sum(b.nbytes for b in self.store.values())

    def _type(self, s):
        if s.start in (0, None) and s.stop == self.o.stop:
            return 'o'
        if s.start == self.v.start:
            return 'v'
        raise KeyError(f'SymG: block slice {s} is neither o nor v')

    def __getitem__(self, key):
        B, ax = self.map[''.join(self._type(s) for s in key)]
        b = self.store[B]
        return b if ax == (0, 1, 2, 3) else b.transpose(ax)


class AntiG:
    """Same-spin <pq||rs> = <pq|rs> - <pq|sr> per requested block of a SymG; blocks up to EOM_DEVICE_ANTI_CACHE_ELEMS
    are kept, larger ones rebuilt at each use."""

    def __init__(self, g):
        self.g, self.cache = g, {}
        self.shape, self.ndim = g.shape, 4

    def __getitem__(self, key):
        k = tuple((s.start, s.stop) for s in key)
        if k in self.cache:
            return self.cache[k]
        blk = self.g[key] - self.g[key[0], key[1], key[3], key[2]].transpose(0, 1, 3, 2)
        if blk.size <= EOM_DEVICE_ANTI_CACHE_ELEMS:
            self.cache[k] = blk
        return blk


def ranges(n, b):
    return [slice(s, min(n, s + b)) for s in range(0, n, b)]


def _flops(subs, ops):
    """Floating-point operations of one contraction (two operands: 2 x product of every label's extent)."""
    lhs = subs.split('->')[0].split(',')
    if len(ops) <= 2:
        sizes = {}
        for sub, o in zip(lhs, ops):
            sizes.update(zip(sub, o.shape))
        return 2.0 * float(np.prod([sizes[c] for c in sizes]))
    info = np.einsum_path(subs, *[np.broadcast_to(0.0, o.shape) for o in ops], optimize='greedy')[1]
    return 2.0 * float([ln for ln in info.split('\n') if 'Optimized FLOP count' in ln][0].split(':')[1])


class Engine:
    """The contractions of one active sector: array module, rank share and T3 block size."""

    def __init__(self, xp, coll, block_elems):
        self.xp, self.coll, self.block_elems = xp, coll, block_elems
        self.rank, self.size = coll.rank, coll.size
        self.namespace = xp          # what the generated module sees as `np`

    def plain(self, subs, *ops):
        ops = [self.xp.asarray(o) for o in ops]
        return self.xp.einsum(subs, *ops, optimize=True) if len(ops) > 2 else self.xp.einsum(subs, *ops)

    def split(self, subs, ops):
        """This rank's share of a contraction cut along its largest output label, summed over the ranks; None when
        there is one rank or the contraction is too small to share."""
        lhs, out = subs.split('->')
        if not out or self.size == 1:
            return None
        ops = [self.xp.asarray(o) for o in ops]
        if _flops(subs, ops) < EOM_DEVICE_SPLIT_MIN_FLOPS:
            return None
        ins = lhs.split(',')
        sizes = {}
        for sub, o in zip(ins, ops):
            sizes.update(zip(sub, o.shape))
        c = max(out, key=lambda x: sizes[x])
        n = sizes[c]
        if n < self.size:
            return None
        step = -(-n // self.size)
        sl = slice(min(n, self.rank * step), min(n, (self.rank + 1) * step))
        res = self.xp.zeros(tuple(sizes[x] for x in out))
        if sl.stop > sl.start:
            args = [o[tuple(sl if x == c else slice(None) for x in sub)] if c in sub else o
                    for sub, o in zip(ins, ops)]
            res[tuple(sl if x == c else slice(None) for x in out)] = self.plain(subs, *args)
        self.coll.sum(res)
        return res

    def block_dims(self, no, nv, occ, out, size=None):
        """Occupied block extents of a T3 operand: summed labels kept whole first (long inner dimension), then the
        output labels, within block_elems; at least two blocks per rank when shared over `size` ranks (default
        all)."""
        size = self.size if size is None else size
        cap = max(1, self.block_elems // nv ** 3)
        dims, rem = [1, 1, 1], cap
        for p in sorted(range(3), key=lambda p: occ[p] in out):
            dims[p] = max(1, min(no, rem))
            rem = max(1, rem // dims[p])
        if size > 1:
            while True:
                nblk = np.prod([-(-no // d) for d in dims])
                big = max(range(3), key=lambda p: (dims[p], occ[p] in out))
                if nblk >= 2 * size or dims[big] == 1:
                    break
                dims[big] = -(-dims[big] // 2)
        return dims

    def einsum(self, subs, *ops, optimize=True):
        """numpy.einsum semantics; an operand that is a LazyT3 is contracted block by block over its occupied
        labels."""
        lazy = [k for k, o in enumerate(ops) if isinstance(o, LazyT3)]
        if not lazy:
            res = self.split(subs, ops)
            return self.plain(subs, *ops) if res is None else res
        if len(lazy) > 1:
            raise NotImplementedError('two T3 operands in one contraction')
        lhs, out = subs.split('->')
        ins = lhs.split(',')
        t3 = ops[lazy[0]]
        occ = ins[lazy[0]][3:]
        if len(set(occ)) != 3:
            raise NotImplementedError(f'repeated occupied label on T3 in {subs}')
        sizes = {}
        for s, o in zip(ins, ops):
            sizes.update(zip(s, o.shape))
        res = self.xp.zeros(tuple(sizes[c] for c in out))
        dims = self.block_dims(t3.no, t3.nv, occ, out)
        for n, rng in enumerate(product(*[ranges(t3.no, d) for d in dims])):
            if n % self.size != self.rank:
                continue
            sl = dict(zip(occ, rng))
            args = [t3.block(*rng) if o is t3 else o[tuple(sl.get(c, slice(None)) for c in s)]
                    for s, o in zip(ins, ops)]
            res[tuple(sl.get(c, slice(None)) for c in out)] += self.plain(subs, *args)
        if self.size > 1:
            self.coll.sum(res)
        return res

    @staticmethod
    def pacc(res, terms):
        """In-place res += sum(coef * arr)."""
        for c, a in terms:
            if c == 1:
                res += a
            elif c == -1:
                res -= a
            else:
                res += c * a
        return res


_TLS = threading.local()        # the active engine of this thread (simulated ranks run as threads)


class _ArrayModule:
    """Stands in for a generated module's `np`: the active engine's namespace (its array module)."""

    def __getattr__(self, name):
        return getattr(_TLS.engine.namespace, name)


def _einsum(subs, *ops, optimize=True):
    return _TLS.engine.einsum(subs, *ops, optimize=optimize)


def _pacc(res, terms):
    return _TLS.engine.pacc(res, terms)


class active:
    """Run the generated modules on `engine` in this thread: their globals swapped for the dispatchers while any
    thread has a sector active (reference counted per module), the engine bound to the calling thread."""

    _lock = threading.Lock()
    _count, _saved = {}, {}

    def __init__(self, engine, *mods):
        self.engine, self.mods = engine, mods

    def __enter__(self):
        self.previous = getattr(_TLS, 'engine', None)
        _TLS.engine = self.engine
        with active._lock:
            for m in self.mods:
                if active._count.get(m, 0) == 0:
                    active._saved[m] = {k: getattr(m, k) for k in ('np', 'einsum', 'pacc') if hasattr(m, k)}
                    m.np, m.einsum, m.pacc = _ArrayModule(), _einsum, _pacc
                active._count[m] = active._count.get(m, 0) + 1
        return self

    def __exit__(self, *exc):
        with active._lock:
            for m in self.mods:
                active._count[m] -= 1
                if active._count[m] == 0:
                    for k, v in active._saved.pop(m).items():
                        setattr(m, k, v)
        _TLS.engine = self.previous


class DevicePacker:
    """A BlockPacker's unpack/pack on the device: flat indices and signs of every permutation choice, precomputed."""

    def __init__(self, p, xp=np):
        self.shape, self.size, self.xp = p.shape, p.size, xp
        full = int(np.prod(p.shape))
        dt = np.int32 if full < 2 ** 31 else np.int64
        self.idx, self.sign = [], []
        for choice in product(*p.perms):
            ix = np.ravel_multi_index([np.broadcast_to(a, [len(c) for c in p.combos]) for a in p._index(choice)],
                                      p.shape).ravel()
            self.idx.append(xp.asarray(ix.astype(dt)))
            self.sign.append(float(np.prod([s for _, s in choice])))
        self.ident = self.idx[0]           # product() starts with the identity of every group

    def unpack(self, x):
        full = self.xp.zeros(int(np.prod(self.shape)))
        for ix, s in zip(self.idx, self.sign):
            full[ix] = s * x
        return full.reshape(self.shape)

    def pack(self, full):
        return full.reshape(-1)[self.ident]


class DeviceEOMSector:
    """IP- or EA-EOM-CCSDT M x = (Hbar - E_CC) x on an array module, the packed layout of RestrictedEOMSector.

    sector: 'ip' or 'ea'; f: spatial MO Fock matrix; g: <pq|rs> (physicist, real) as an array or a SymG; nocc:
    occupied spatial orbitals; t1 (a, i), t2ab (a, b, i, j): ground.restricted layout (t1_aa, t2_abab); t3: a T3
    source (DenseT3, PackedT3); e_cc: CC electronic energy of the amplitudes; xp: array module; coll: collectives
    (default one rank); block_elems: elements of one unpacked T3 block."""

    FULL_PACK = True

    def __init__(self, sector, f, g, nocc, t1, t2ab, t3, e_cc, xp=np, coll=None,
                 block_elems=EOM_DEVICE_T3_BLOCK_ELEMS):
        if sector not in SECTOR_BLOCKS:
            raise ValueError(f"sector must be 'ip' or 'ea', not {sector!r}")
        self.sector, self.xp, self.e_cc = sector, xp, float(e_cc)
        self.coll = coll if coll is not None else collectives(xp=xp)
        self.engine = Engine(xp, self.coll, block_elems)
        self.terms, self.prefix = SECTOR_TERMS[sector]
        self.layout = SECTOR_BLOCKS[sector]
        f = xp.asarray(f)
        nmo = f.shape[0]
        self.no, self.nv = nocc, nmo - nocc
        o, v = slice(0, nocc), slice(nocc, nmo)
        self.eps = to_host(xp.diagonal(f)).copy()
        g = g if isinstance(g, SymG) else SymG(g, nocc, xp=xp)
        ga = AntiG(g)
        self.blocks = [(k, name, BlockPacker(types, groups, self.no, self.nv))
                       for k in (1, 2, 3) for name, types, groups in self.layout[k]]
        # index tables of every block on the device (a subclass with its own vector layout skips them)
        self.packers = [DevicePacker(p, xp) for _, _, p in self.blocks] if self.FULL_PACK else None
        self.offsets = np.cumsum([0] + [p.size for _, _, p in self.blocks])
        self.dim = int(self.offsets[-1])
        self.n1 = int(self.offsets[1])
        t1 = xp.ascontiguousarray(xp.asarray(t1))
        t2ab = xp.ascontiguousarray(xp.asarray(t2ab))
        t2aa = t2ab - t2ab.transpose(1, 0, 2, 3)
        lz = {k: LazyT3(k, t3) for k in ('aaa', 'aab', 'abb')}
        self.args = (t1, t1, t2aa, t2ab, t2aa, lz['aaa'], lz['aab'], lz['abb'], lz['aaa'], f, f, ga, g, ga, o, v)
        self.inter = None
        self.n_matvec = 0

    def diagonal(self):
        """Orbital-energy differences of every packed element (host)."""
        eo, ev = self.eps[:self.no], self.eps[self.no:]
        return np.concatenate([p.diagonal(eo, ev) for _, _, p in self.blocks])

    def build_intermediates(self):
        with active(self.engine, self.terms):
            self.inter = self.terms.build_intermediates({(k, l) for k in (1, 2, 3) for l in (1, 2, 3)}, *self.args)

    def matvec(self, x):
        """M x on the packed vector, x and the result in the array module (every rank, the same x)."""
        if self.inter is None:
            self.build_intermediates()
        self.n_matvec += 1
        x = self.xp.asarray(x)
        r = {name: pk.unpack(x[self.offsets[i]:self.offsets[i + 1]])
             for i, ((_, name, _), pk) in enumerate(zip(self.blocks, self.packers))}
        rk = {k: [r[name] for name, _, _ in self.layout[k]] for k in (1, 2, 3)}
        out = []
        with active(self.engine, self.terms):
            for (k, name, _), pk in zip(self.blocks, self.packers):
                spin = name.split('_')[1]
                s = -self.e_cc * r[name]
                for l in (1, 2, 3):
                    s = s + getattr(self.terms, f'{self.prefix}{k}{l}_{spin}')(*rk[l], *self.args, self.inter)
                out.append(pk.pack(s))
        return self.xp.concatenate(out)
