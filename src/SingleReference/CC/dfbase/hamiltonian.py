"""Density-fitted coupled-cluster term evaluation: pdaggerq term lists of the bare f and v on a DF Hamiltonian that
may be T1-dressed or differentiated along R1, with large integral blocks built per index block and never whole.

T1 dressing (a_i^+ -> a_i^+ - sum_a t_ai a_a^+, a_a -> a_a + sum_i t_ai a_i): with T the n x n matrix holding t1 in
its (vir, occ) block, h^ = (1 - T) h (1 + T) and B^Q^ = (1 - T) B^Q (1 + T), (p^r|q^s) = sum_Q B^Q^_pr B^Q^_qs
(Koch, Sanchez de Meras, Helgaker, Christiansen, JCP 104, 4929 (1996)); f^ = h^ + sum_k [2 (pq|kk)^ - (pk|kq)^].
e^{-T1} H e^{T1} is then the bare Hamiltonian with these integrals, so a term list derived for the bare f and v
holds for H^ unchanged (verified against the explicit-T1 generated code).
The R1 derivative [H^, R1] replaces one B^ (or h^) at a time by dB = -R B (1 + T) + (1 - T) B R. For a triplet R1
(R1_beta = -R1_alpha) it is spin-dependent: dB_beta = s dB_alpha with s = -1, so (pr|qs)_abab = dB B^ + s B^ dB,
the bbbb block and f_bb carry the factor s, and the Coulomb part of f from dB_kk vanishes.

Integrals: <pq||rs>_abab = (pr|qs) (p, r alpha; q, s beta), <pq||rs>_aaaa = (pr|qs) - (ps|qr), built from the DF
factors for the index ranges a term needs and cached by range (DF_CC_INTEGRAL_CACHE_GB). A term with an integral of
three or more virtual indices is evaluated in blocks of one of them (vir_block), so no o v^3 or v^4 block exists.
A term's virtual permutation operators P(a,b) act on its evaluated value as X - X^(a<->b) (output axes swapped),
except on the blocked label, where they are expanded into relabelled terms.

DF-direct mode (df_direct=True): an integral enters the contraction as its two factors, (pr|qs) -> B[Q,p,r] B[Q,q,s]
(and the exchange product for a same-spin block), and the contraction order is left to opt_einsum under a memory cap
of DF_CC_MEMORY_LIMIT elements. A singles/doubles term such as <ak||cd> t_ik^cd then costs o^2 v^2 N_aux (B t first)
instead of building the o v^3 integral block. The triples kernels keep explicit integral blocks (per batch the v^3
block is reused by every term and every block of the other occupied indices).
Vectors are full spin blocks: r, t (vir.., occ..), l (occ.., vir..) as pdaggerq stores them.
"""
from collections import OrderedDict
from itertools import permutations

import numpy as np
from opt_einsum import contract, contract_path

from src.Base.numerics.constants import DF_CC_INTEGRAL_CACHE_GB, DF_CC_MEMORY_LIMIT, DF_CC_THREADED_ELEMENTS
from src.Base.utils.parallel.threads import budget, pool

OCC = frozenset('ijklmnopqrst')
# auxiliary-index labels of DF-direct integrals (disjoint from pdaggerq's lowercase orbital labels)
AUX_LABELS = 'ZYXWVU'


class DFHamiltonian:
    """Spin blocks f['aa'], f['bb'] (n x n) and (pr|qs)_spin = sum_t sum_Q left_t[Q,p,r] right_t[Q,q,s] for spin
    'aaaa', 'abab', 'bbbb' on n = no + nv orbitals (not Hermitian in general); parity is the spin-flip parity of the
    operator (+1: singlet-coupled, -1: the derivative along a triplet R1)."""

    def __init__(self, f, pairs, no, parity=1.0):
        self.f, self.pairs, self.no, self.parity = f, pairs, no, parity
        # factors of the rank-one derivative integrals (differentiated), None otherwise
        self.rank_one = None
        self.n = f['aa'].shape[0]
        self._cache, self._bytes = OrderedDict(), 0

    def coulomb(self, spin, p, r, q, s):
        """(pr|qs) of one spin block on the index ranges p, r, q, s, axes (p, q, r, s)."""
        out = 0.0
        for left, right in self.pairs[spin]:
            x = np.tensordot(left[:, p, r], right[:, q, s], axes=([0], [0]))
            out = out + x.transpose(0, 2, 1, 3)
        return out

    def integral(self, spin, ranges):
        """<pq||rs> of spin block 'aaaa'/'bbbb' (antisymmetrized) or 'abab' (Coulomb) on four index ranges."""
        key = (spin,) + tuple((x.start, x.stop) for x in ranges)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        p, q, r, s = ranges
        g = self.coulomb(spin, p, r, q, s)
        if spin != 'abab':
            g = g - self.coulomb(spin, p, s, q, r).transpose(0, 1, 3, 2)
        g = contiguous(g)
        self._cache[key] = g
        self._bytes += g.nbytes
        while self._bytes > DF_CC_INTEGRAL_CACHE_GB * 1e9 and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._bytes -= old.nbytes
        return g


_AUTO = object()


_PATHS = {}
_PATHS_MAX = 20000


def _planned(eq, ops, limit=None):
    """(path, naive, flops) of eq on the shapes of ops under the element cap limit (default DF_CC_MEMORY_LIMIT): the
    path opt_einsum finds (optimize='auto', memory_limit=...), whether it holds a step over three or more operands
    (its fallback when no pairwise order fits: numpy's einsum loop, single-threaded), and its flop count. A path is a
    function of the equation, the operand shapes and the cap alone, found once per key: the search ran two or three
    times for every term of every row evaluation."""
    cap = limit or DF_CC_MEMORY_LIMIT
    key = (eq, tuple(tuple(o.shape) for o in ops), cap, isinstance(ops[0], np.ndarray))
    plan = _PATHS.get(key)
    if plan is None:
        path, info = contract_path(eq, *ops, optimize='auto', memory_limit=cap)
        plan = (path, any(len(step[0]) > 2 for step in info.contraction_list), float(info.opt_cost))
        if len(_PATHS) >= _PATHS_MAX:
            _PATHS.clear()
        _PATHS[key] = plan
    return plan


def _naive(eq, ops, limit=None):
    """True when opt_einsum's path for eq under DF_CC_MEMORY_LIMIT holds a step over three or more operands (its
    fallback when no pairwise order fits: numpy's einsum loop, single-threaded)."""
    return _planned(eq, ops, limit)[1]


def _pairwise_path(eq, ops, limit=None):
    """opt_einsum's path for eq under DF_CC_MEMORY_LIMIT (the one contract(optimize='auto', memory_limit=...) takes);
    a path with a naive step over three or more operands is refused rather than run."""
    path, naive, cost = _planned(eq, ops, limit)
    if naive:
        raise RuntimeError(f'DF term {eq} with operand shapes {[tuple(o.shape) for o in ops]} has no pairwise '
                           f'contraction order under DF_CC_MEMORY_LIMIT = {DF_CC_MEMORY_LIMIT} elements; numpy\'s '
                           f'naive einsum would take {cost:.2e} flops on one thread. Block the term '
                           f'in a virtual label (TermEvaluator._term_label).')
    return path


def _contract(eq, ops, limit=None):
    """contract(eq, *ops) on the pairwise path opt_einsum finds under DF_CC_MEMORY_LIMIT (limit: another element cap,
    for tests). When no pairwise path exists because an intermediate that carries two virtual output labels cannot fit
    (the particle-particle ladder Zac,Zbd,cdij->abij once v^3 > the limit: Zac Zbd is a block of a, b, c, d), the term
    is split in blocks of one output label, halved until the first block has a path, and the blocks are written into
    the output: every output element is the same sum over the same contracted indices, in a different GEMM shape (the
    same value to rounding, not bit for bit). The largest virtual output label is split first; a block that still has
    no order (one a-row of the v 816 ladder keeps a b c d at 5.4e8) is split in the next label, and a term no split
    helps is refused as before."""
    if not _naive(eq, ops, limit):
        return contract(eq, *ops, optimize=_pairwise_path(eq, ops, limit), **_backend(ops))
    lhs, out = eq.split('->')
    subs = lhs.split(',')
    size = {x: ops[n].shape[subs[n].index(x)] for n in range(len(ops)) for x in subs[n]}
    labels = sorted((x for x in out if x not in OCC and size[x] > 1), key=lambda x: -size[x])
    if not labels:
        return contract(eq, *ops, optimize=_pairwise_path(eq, ops, limit), **_backend(ops))
    label = labels[0]

    def cut(lo, hi):
        return [o[tuple(slice(lo, hi) if x == label else slice(None) for x in sb)] if label in sb else o
                for o, sb in zip(ops, subs)]
    blk = size[label]
    while blk > 1 and _naive(eq, cut(0, blk), limit):
        blk = (blk + 1) // 2
    axis = out.index(label)
    res = None
    for lo in range(0, size[label], blk):
        hi = min(lo + blk, size[label])
        part = _contract(eq, cut(lo, hi), limit)     # a block that still has no order is split in the next label
        if res is None:
            res = _zeros(part, tuple(size[label] if k == axis else d for k, d in enumerate(part.shape)))
        res[tuple(slice(lo, hi) if k == axis else slice(None) for k in range(res.ndim))] = part
    return res


class TermEvaluator:
    """Sums of pdaggerq terms (coef, [(kind, block, labels)], virtual_perms) on a DFHamiltonian and vector blocks."""

    def __init__(self, no, nv, vir_block=None, df_direct=False):
        self.no, self.nv, self.vir_block, self.df_direct = no, nv, vir_block, df_direct
        self._slices = {}
        # evaluate_in_spaces: [variants contracted, variants derived from a parent's result]
        self.variant_counts = [0, 0]

    def _range(self, label, ranges):
        """Index range of a label in its own space (occupied 0..no, virtual 0..nv)."""
        if label in ranges:
            return ranges[label]
        return slice(0, self.no) if label in OCC else slice(0, self.nv)

    def _mo(self, label, ranges):
        r = self._range(label, ranges)
        return r if label in OCC else slice(self.no + r.start, self.no + r.stop)

    def _operands(self, factors, ham, vectors, ranges, triples):
        """[(sign, operands, subscripts)]: one entry, or in DF-direct mode one per DF product of the integrals."""
        out = [(1.0, [], [])]
        aux = iter(AUX_LABELS)
        for kind, block, labels in factors:
            if kind == 'g' and self.df_direct:
                p, q, r, s = labels
                mo = {x: self._mo(x, ranges) for x in labels}
                z = next(aux)
                alts = []
                for left, right in ham.pairs[block]:
                    alts.append((1.0, [left[:, mo[p], mo[r]], right[:, mo[q], mo[s]]], [z + p + r, z + q + s]))
                    if block != 'abab':
                        alts.append((-1.0, [left[:, mo[p], mo[s]], right[:, mo[q], mo[r]]], [z + p + s, z + q + r]))
                out = [(c * a, o + ao, sb + asb) for c, o, sb in out for a, ao, asb in alts]
                continue
            if kind == 'g':
                op = ham.integral(block, [self._mo(x, ranges) for x in labels])
            elif kind == 'f':
                op = ham.f[block][self._mo(labels[0], ranges), self._mo(labels[1], ranges)]
            elif kind == 'r3':
                # a triples batch holds its occupied ranges already; virtual labels may be blocked
                op = triples[block][tuple(slice(None) if x in OCC else self._range(x, ranges) for x in labels)]
            else:
                # contiguous slices of the vectors, made once per evaluation and shared by its terms
                idx = tuple(self._range(x, ranges) for x in labels)
                key = (kind, block) + tuple((r.start, r.stop) for r in idx)
                if key not in self._slices:
                    self._slices[key] = contiguous(vectors[f'{kind}_{block}'][idx])
                op = self._slices[key]
            out = [(c, o + [op], sb + [''.join(labels)]) for c, o, sb in out]
        return out

    def _block_label(self, factors, ranges):
        """The virtual label a term is evaluated in blocks of (None: in one piece). Explicit integrals: any with
        three or more virtual indices; DF-direct: only the v^4 (ladder) ones, the others contract B with the
        amplitudes first and need no block."""
        if not self.vir_block:
            return None
        nvir = 4 if self.df_direct else 3
        big = next((f for f in factors if f[0] == 'g' and sum(x not in OCC for x in f[2]) >= nvir), None)
        return None if big is None else next((x for x in big[2] if x not in OCC and x not in ranges), None)

    def _term_label(self, factors, out_labels, ham, vectors, ranges, triples, vperms=()):
        """_block_label, and in DF-direct mode also a term whose unblocked contraction has no pairwise path under
        DF_CC_MEMORY_LIMIT (opt_einsum would fall back to one naive many-operand einsum, single-threaded and orders
        of magnitude slower). Such a term is blocked in one virtual label: of an integral with three or more virtual
        indices if it has one and its first block gives a pairwise path in every virtual-permutation copy of the term
        (g(akcd) r1 t2 once o nv^3 > 2^28), else the first virtual label, in factor order, whose first block does
        (g(akcj) t2 once the o^2 nv^2 intermediate exceeds the limit, e.g. o 55, nv 305; g(kacd) r1(cj) t2(dbik),
        whose P(a,b) copy keeps the o^2 nv^2 intermediate g(kjbd) when blocked in a); labels outside the permutation
        pairs are tried first. Terms with a pairwise path keep their unblocked evaluation (the same bits as before)."""
        label = self._block_label(factors, ranges)
        if label is not None or not (self.vir_block and self.df_direct):
            return label
        eq_out = ''.join(out_labels)

        def naive_at(rr, label=None):
            variants = [factors]
            for p, q in (pq for pq in vperms if label in pq):
                swap = {p: q, q: p}
                variants += [[(k, b, tuple(swap.get(x, x) for x in lab)) for k, b, lab in fs] for fs in variants]
            return any(_naive(','.join(subs) + '->' + eq_out, ops)
                       for fs in variants for _, ops, subs in self._operands(fs, ham, vectors, rr, triples))
        if not naive_at(ranges):
            return None
        first = index_blocks(self.nv, self.vir_block)[0]
        big = next((f for f in factors if f[0] == 'g' and sum(x not in OCC for x in f[2]) >= 3), None)
        if big is not None:
            x = next((x for x in big[2] if x not in OCC and x not in ranges), None)
            if x is None or not naive_at(dict(ranges, **{x: first}), x):
                return x
        paired = {x for pq in vperms for x in pq}
        seen = []
        for _, _, labels in factors:
            seen += [x for x in labels if x not in OCC and x not in ranges and x not in seen]
        for x in sorted(seen, key=lambda y: y in paired):
            if not naive_at(dict(ranges, **{x: first}), x):
                return x
        return None

    def _term(self, coef, factors, vperms, out_labels, ham, vectors, ranges, triples, add, antisymmetrize=True,
              label=_AUTO):
        """add(coef * value, ranges) for the term, in blocks of one virtual label if needed (label: the caller's
        _term_label, default _block_label); the coefficient is folded into the smallest operand (no full-size scaling
        pass). Every contraction runs on the path opt_einsum chooses under DF_CC_MEMORY_LIMIT (the same as before)
        and is refused if that path holds a naive step over three or more operands."""
        if label is _AUTO:
            label = self._block_label(factors, ranges)
        variants = [(coef, factors)]
        for p, q in (pq for pq in vperms if label in pq):
            swap = {p: q, q: p}
            variants += [(-c, [(k, b, tuple(swap.get(x, x) for x in lab)) for k, b, lab in fs]) for c, fs in variants]
        keep = [(out_labels.index(p), out_labels.index(q)) for p, q in vperms if label not in (p, q)]
        for blk in ([None] if label is None else index_blocks(self.nv, self.vir_block)):
            rr = ranges if blk is None else dict(ranges, **{label: blk})
            y = None
            for c, fs in variants:
                for sign, ops, subs in self._operands(fs, ham, vectors, rr, triples):
                    k = int(np.argmin([x.size for x in ops]))
                    ops[k] = (c * sign) * ops[k]
                    eq = ','.join(subs) + '->' + ''.join(out_labels)
                    t = _contract(eq, ops)
                    if y is None:
                        y = t
                    else:
                        y += t
            if antisymmetrize:
                for i, j in keep:
                    y = y - y.swapaxes(i, j)
            add(y, rr)

    def evaluate(self, spec, ham, vectors, ranges=None):
        """spec = {'out': labels, 'terms': [...]} on the output ranges (default: full). Unblocked terms that share
        their virtual permutation operators are summed first and antisymmetrized once."""
        ranges = ranges or {}
        self._slices = {}
        out_labels = spec['out']
        shape = tuple(_length(self._range(x, ranges)) for x in out_labels)
        res, groups = _zeros(ham.f['aa'], shape), {}
        for coef, factors, vperms in spec['terms']:
            label = self._term_label(factors, out_labels, ham, vectors, ranges, None, vperms)
            if vperms and label is None:
                acc = groups.setdefault(vperms, _zeros(ham.f['aa'], shape))

                def add(y, rr, acc=acc):
                    acc += y
                self._term(coef, factors, vperms, out_labels, ham, vectors, ranges, None, add, antisymmetrize=False,
                           label=None)
                continue

            def add(y, rr):
                res[tuple(rr[x] if x in rr and x not in ranges else slice(None) for x in out_labels)] += y
            self._term(coef, factors, vperms, out_labels, ham, vectors, ranges, None, add, label=label)
        for vperms, acc in groups.items():
            for p, q in vperms:
                i, j = out_labels.index(p), out_labels.index(q)
                acc = acc - acc.swapaxes(i, j)
            res += acc
        return res

    def evaluate_in_spaces(self, spec, ham, vectors, spaces, out=None):
        """spec with some factors confined to leading orbital ranges: every label of a factor whose kind is a key of
        spaces ({kind: (occupied range, virtual range)}, e.g. 't2' for all of its spin blocks) runs on that range
        only, exact when the factor vanishes outside it (the summed and output labels it carries are restricted, the
        cost falls with them); out ({label: range}): output labels confined likewise (default: full ranges). Returns
        the output on out's ranges. A term's virtual permutation operators are expanded into relabelled terms (the
        two labels may run on different ranges); a term with an empty range drops out."""
        out = out or {}
        self._slices = {}
        out_labels = spec['out']
        shape = tuple(_length(self._range(x, out)) for x in out_labels)
        # where the Hamiltonian lives (a device run evaluates on the device)
        res = _zeros(ham.f['aa'], shape)

        def add(y, r2, sign=1.0):
            # the term's output ranges relative to the result's
            idx = tuple(slice(r2[x].start - self._range(x, out).start, r2[x].stop - self._range(x, out).start)
                        if x in r2 else slice(None) for x in out_labels)
            if sign > 0:
                res[idx] += y
            else:
                res[idx] -= y

        for coef, factors, vperms in spec['terms']:
            # variants[v] = (coefficient, factors, ranges, parent, swapped pair): the term and its virtual permutations,
            # the parent the variant that the pair's swap made it from
            variants = [(coef, factors, self._variant_ranges(factors, spaces, out), None, None)]
            for p, q in vperms:
                swap = {p: q, q: p}
                variants += [(-c, [(k, b, tuple(swap.get(x, x) for x in lab)) for k, b, lab in fs],
                              self._variant_ranges([(k, b, tuple(swap.get(x, x) for x in lab)) for k, b, lab in fs],
                                                   spaces, out), v, (p, q))
                             for v, (c, fs, _, _, _) in enumerate(list(variants))]
            # a variant whose ranges are its parent's with the pair's two labels exchanged is the parent's result with
            # the two output axes exchanged and the sign changed: it is not contracted again
            derived = {}
            for v, (c, fs, rr, par, pair) in enumerate(variants):
                if par is None or any(r.stop <= r.start for r in rr.values()):
                    continue
                pr, (p, q) = variants[par][2], pair
                labels = set(rr) | set(pr)
                if all(self._range(x, rr) == self._range(swap_label(x, p, q), pr) for x in labels | {p, q}):
                    derived.setdefault(par, []).append((v, pair))
            from_parent = {v for ds in derived.values() for v, _ in ds}
            self.variant_counts[1] += len(from_parent)

            def emit(v, y, r2, sign):
                add(y, r2, sign)
                for child, (p, q) in derived.get(v, ()):
                    r3 = dict(r2)
                    for a, b in ((p, q), (q, p)):
                        if b in r2:
                            r3[a] = r2[b]
                        else:
                            r3.pop(a, None)
                    emit(child, y.swapaxes(out_labels.index(p), out_labels.index(q)), r3, -sign)

            for v, (c, fs, rr, par, pair) in enumerate(variants):
                if v in from_parent or any(r.stop <= r.start for r in rr.values()):
                    continue
                self.variant_counts[0] += 1
                label = self._term_label(fs, out_labels, ham, vectors, rr, None)
                self._term(c, fs, (), out_labels, ham, vectors, rr, None,
                           lambda y, r2, v=v: emit(v, y, r2, 1.0), label=label)
        # emit calls itself through its closure cell: the cycle (emit -> cell -> emit -> add -> res) would hold the
        # result (a device array on a device) until the cyclic collector runs; emptying the cell ends it now
        emit = None
        self._slices = {}
        return res

    def _variant_ranges(self, factors, spaces, out):
        """The label ranges of one variant of a term: the output's, intersected with the leading ranges of every factor
        whose kind is confined (evaluate_in_spaces)."""
        rr = dict(out)
        for kind, _, labels in factors:
            if kind not in spaces:
                continue
            occ, vir = spaces[kind]
            for x in labels:
                r = occ if x in OCC else vir
                old = rr.get(x)
                rr[x] = r if old is None else slice(max(old.start, r.start), min(old.stop, r.stop))
        return rr

    def contract_triples(self, specs, ham, triples, occ, out):
        """Add to out[spin] (full arrays) the images of triples batches: specs[spin] terms with one 'r3' factor,
        triples[block] the batch on the occupied ranges occ[block]."""
        self._slices = {}
        for spin, spec in specs.items():
            for coef, factors, vperms in spec['terms']:
                t3 = next(f for f in factors if f[0] == 'r3')
                if t3[1] not in triples:
                    continue
                ranges = dict(zip(t3[2][3:], occ[t3[1]]))

                def add(y, rr, spin=spin):
                    out[spin][tuple(self._range(x, rr) for x in spec['out'])] += y
                self._term(coef, factors, vperms, spec['out'], ham, None, ranges, triples, add)


def swap_label(x, p, q):
    """x with the labels p and q exchanged."""
    return q if x == p else p if x == q else x


class FixedTerms:
    """The terms of one spec with some occupied labels held at single values (one occupied triple of a triples
    kernel): each term is one tensordot of two operands with the fixed labels dropped, permuted into the output.
    fixed = 'out': the output's occupied labels are fixed (triples builds W, L1, L2); fixed = 'r3': each term's
    triples factor's occupied labels are (back-contractions B1, B2). stack: a leading label of the 'r3' operand that
    is kept as the leading output axis (Taylor orders evaluated together)."""

    def __init__(self, spec, fixed, stack=None):
        self.out, self.stack, self.plans = spec['out'], stack, []
        for coef, factors, vperms in spec['terms']:
            if fixed == 'out':
                held = [x for x in self.out if x in OCC]
            else:
                held = [x for x in next(f for f in factors if f[0] == 'r3')[2] if x in OCC]
            reduced = [self._reduced(f, held) for f in factors]
            summed = [x for x in reduced[0] if x in reduced[1]]
            result = [x for r in reduced for x in r if x not in summed]
            free = ([stack] if stack and stack in result else []) + [x for x in self.out if x not in held]
            self.plans.append(dict(
                coef=coef, factors=factors, held=held,
                block=next((f[1] for f in factors if f[0] == 'r3'), None),
                other=next((f[0] for f in factors if f[0] != 'r3'), None),
                axes=([reduced[0].index(x) for x in summed], [reduced[1].index(x) for x in summed]),
                perm=[result.index(x) for x in free],
                swaps=[(free.index(p), free.index(q)) for p, q in vperms],
                # fixed = 'out': the output array holds only the free labels
                index=[(x, x in held) for x in self.out if fixed != 'out' or x not in held]))

    def _reduced(self, factor, held):
        kind, _, labels = factor
        rest = [x for x in labels if x not in held]
        return ([self.stack] if kind == 'r3' and self.stack else []) + rest

    def add(self, operand, occupied, out, block=None, other=None):
        """out[...] += the terms (those whose triples factor is of spin block `block` and whose other factor is of
        kind `other`, where given); occupied: the values of the held labels in their order (output order, or the
        triples factor's), operand(factor, values) the factor with its held labels at values {label: index}."""
        lead = (slice(None),) if self.stack else ()
        for plan in self.plans:
            if (block is not None and plan['block'] != block) or (other is not None and plan['other'] != other):
                continue
            values = dict(zip(plan['held'], occupied))
            a, b = (operand(f, values) for f in plan['factors'])
            if a.size <= b.size:
                a = plan['coef'] * a
            else:
                b = plan['coef'] * b
            terms = [(1.0, np.tensordot(a, b, axes=plan['axes']).transpose(plan['perm']))]
            for p, q in plan['swaps']:
                terms += [(-c, y.swapaxes(p, q)) for c, y in terms]
            accumulate(out[lead + tuple(values[x] if held else slice(None) for x, held in plan['index'])], terms)


class HeldIntegrals:
    """<pq||rs> (or (pr|qs) for 'abab') of one Hamiltonian for an occupied/virtual pattern of its four labels, with the
    held positions as leading axes, indexed by the held values. A pattern with one held (occupied) label and three
    virtual ones (o v^3) is built per block of occupied indices (blocks), the others whole; the arrays are kept
    least-recently-used within budget_gb."""

    def __init__(self, ham, nv, blocks=None, budget_gb=DF_CC_INTEGRAL_CACHE_GB):
        self.ham, self.nv, self.store, self.bytes, self.limit = ham, nv, OrderedDict(), 0, budget_gb * 1e9
        self.blocks = blocks or [slice(0, ham.no)]
        self.owner = np.empty(ham.no, dtype=int)
        for b, blk in enumerate(self.blocks):
            self.owner[blk] = b

    def get(self, block, labels, held, values):
        pos = tuple(n for n, x in enumerate(labels) if x in held)
        occ = tuple(x in OCC for x in labels)
        split = len(pos) == 1 and sum(occ) == 1
        b = int(self.owner[values[labels[pos[0]]]]) if split else None
        key = (block, occ, pos, b)
        if key in self.store:
            self.store.move_to_end(key)
        else:
            no = self.ham.no
            r = [slice(0, no) if o else slice(no, no + self.nv) for o in occ]
            if split:
                blk = self.blocks[b]
                r[pos[0]] = blk
            g = self.ham.coulomb(block, r[0], r[2], r[1], r[3])
            if block != 'abab':
                g = g - self.ham.coulomb(block, r[0], r[3], r[1], r[2]).transpose(0, 1, 3, 2)
            rest = tuple(n for n in range(4) if n not in pos)
            self.store[key] = g = contiguous(g.transpose(pos + rest))
            self.bytes += g.nbytes
            while self.bytes > self.limit and len(self.store) > 1:
                _, old = self.store.popitem(last=False)
                self.bytes -= old.nbytes
        idx = tuple(values[labels[n]] for n in pos)
        if split:
            idx = (idx[0] - self.blocks[b].start,)
        return self.store[key][idx]


def _zeros(ref, shape):
    """Zeros of `shape` where ref lives: numpy for a host array, else ref's own array module (CuPy) through numpy's
    dispatch, so a term list on device operands accumulates on the device. CuPy's zeros_like reads shape=() as no
    shape (ref's own), so a scalar result (an energy) is made as one element and reshaped."""
    if isinstance(ref, np.ndarray):
        return np.zeros(shape)
    shape = tuple(shape)
    return np.zeros_like(ref, shape=shape) if shape else np.zeros_like(ref, shape=(1,)).reshape(())


def _backend(ops):
    """opt_einsum's backend keyword for the operands: none for host arrays (its default, the same calls as ever),
    'cupy' for CuPy arrays, and numpy's functions (which dispatch to the array's own module) for any other array."""
    if isinstance(ops[0], np.ndarray):
        return {}
    return {'backend': 'cupy' if type(ops[0]).__module__.split('.')[0] == 'cupy' else 'numpy'}


def contiguous(x):
    """x as a C-contiguous array of its own array module: numpy's ascontiguousarray for host arrays (and scalars), a
    C-order copy of a device (CuPy) array that is not contiguous (numpy cannot take a device array)."""
    if isinstance(x, np.ndarray) or not hasattr(x, 'flags'):
        return np.ascontiguousarray(x)
    return x if x.flags.c_contiguous else x.copy(order='C')


def assemble(out, terms, axis=0):
    """out = sum of c * x over terms [(c, x)] (arrays or views of out's shape), each element summed in term order,
    threaded over blocks of out's axis (the same bits at any thread count). On a CuPy array one fused kernel (the
    same operations per element in the same order, so the same bits as one kernel per term)."""
    if _fused(out, terms, False):
        return out

    def work(ix):
        (c, x), o = terms[0], out[ix]
        if c == 1:
            np.copyto(o, x[ix])
        else:
            np.multiply(x[ix], c, out=o)
        _add(o, terms[1:], ix)
    return threaded(work, out, axis)


def accumulate(out, terms, axis=0):
    """out += c * x for the terms [(c, x)] in order, threaded (or fused) as assemble."""
    if _fused(out, terms, True):
        return out
    return threaded(lambda ix: _add(out[ix], terms, ix), out, axis)


def product(out, x, y, axis=0):
    """out = x * y (x may be out), threaded as assemble."""
    return threaded(lambda ix: np.multiply(x[ix], y[ix], out=out[ix]), out, axis)


def reciprocal(out, shift, d, axis=0):
    """out = 1 / (shift - d), threaded as assemble."""
    def work(ix):
        np.subtract(shift, d[ix], out=out[ix])
        np.reciprocal(out[ix], out=out[ix])
    return threaded(work, out, axis)


def threaded(work, out, axis):
    """work(index) on blocks of out's axis over the thread budget; one call on all of out below
    DF_CC_THREADED_ELEMENTS elements, with one thread, or on a device array (one kernel over all of it)."""
    n = 1 if out.size < DF_CC_THREADED_ELEMENTS or not isinstance(out, np.ndarray) else budget()
    rows = out.shape[axis]
    if n == 1 or rows < 2:
        work((slice(None),) * (axis + 1))
        return out
    bounds = np.linspace(0, rows, min(n, rows) + 1).astype(int)
    blocks = [(slice(None),) * axis + (slice(lo, hi),) for lo, hi in zip(bounds[:-1], bounds[1:])]
    list(pool(len(blocks), 'accumulate').map(work, blocks))
    return out


_FUSED_KERNELS = {}


def _fused(out, terms, add):
    """out (+)= sum c x as ONE CuPy elementwise kernel, True when done; False (nothing done) for a host or any other
    array, a dtype other than float64, or a term that shares memory with out. Per element the kernel does what
    assemble/accumulate do with one kernel per term, in term order: s = x0 (c0 = 1) or x0 c0, or s = out; then
    s + x (c = 1), s - x (c = -1) or s + (c x) (the product rounded first); compiled without FMA contraction, so its
    bits are those of the separate kernels. One pass over out instead of one (two with a coefficient) per term: the
    triples' permutation sums are memory bound."""
    if type(out).__module__.split('.')[0] != 'cupy' or not terms:
        return False
    import cupy
    if out.dtype != np.float64 or any(not isinstance(x, cupy.ndarray) or x.dtype != np.float64 or
                                      cupy.may_share_memory(out, x) for _, x in terms):
        return False
    kinds = tuple('p' if c == 1 else 'm' if c == -1 else 'c' for c, _ in terms)
    if not add and kinds[0] == 'm':  # assemble's first term is x0 * c0 for any c0 != 1, -1 included
        kinds = ('c',) + kinds[1:]
    kernel = _FUSED_KERNELS.get((kinds, add))
    if kernel is None:
        n = len(kinds)
        ins = [f'float64 x{i}' for i in range(n)] + [f'float64 c{i}' for i, k in enumerate(kinds) if k == 'c']
        body = ['double s = o;'] if add else [f'double s = x0{" * c0" if kinds[0] == "c" else ""};']
        for i, k in enumerate(kinds):
            if i == 0 and not add:
                continue
            body.append(f's = s + x{i};' if k == 'p' else f's = s - x{i};' if k == 'm' else
                        f'double t{i} = c{i} * x{i}; s = s + t{i};')
        kernel = cupy.ElementwiseKernel(', '.join(ins), 'float64 o', ' '.join(body + ['o = s;']),
                                        f'df_cc_fused_{"a" if add else "s"}_{"".join(kinds)}',
                                        options=('--fmad=false',))
        _FUSED_KERNELS[(kinds, add)] = kernel
    kernel(*[x for _, x in terms], *[float(c) for (c, _), k in zip(terms, kinds) if k == 'c'], out)
    return True


def _add(o, terms, ix):
    for c, x in terms:
        if c == 1:
            o += x[ix]
        elif c == -1:
            o -= x[ix]
        else:
            o += c * x[ix]


def merged_terms(table):
    """A term table ({group: {key: spec}} or {group: spec}, spec = {'out', 'terms'}) with the terms of each spec that
    are the same expression up to a renaming of their summed labels combined into one (coefficients added; the first
    one's labels kept). pdaggerq lists such terms separately (sum_kl g_klcj x_cabilk and sum_kl g_lkcj x_cabikl,
    say); a renaming of summed labels keeps every factor's index ranges, so the merge holds on blocked and batched
    evaluations too. A pair of terms where one is minus the other with two output virtual labels swapped (T and
    -P(ab) T) becomes T with the antisymmetrizer P(ab) added to its virtual permutation operators (exact; one
    contraction instead of two), when neither label is in an operator the term already carries (the operators then
    commute).
    """
    def merged(spec):
        return dict(spec, terms=_merge(spec['terms'], spec['out']))
    return {group: merged(specs) if 'terms' in specs else {key: merged(spec) for key, spec in specs.items()}
            for group, specs in table.items()}


def _merge(terms, out):
    groups = {}
    for coef, factors, vperms in terms:
        key = _canonical(factors, vperms, out)
        if key in groups:
            groups[key][0] += coef
        else:
            groups[key] = [coef, factors, vperms]
    terms = [tuple(t) for t in groups.values() if t[0] != 0.0]
    keys = [_canonical(f, vp, out) for _, f, vp in terms]
    vir = [x for x in out if x not in OCC]
    used, merged = set(), []
    for n, (coef, factors, vperms) in enumerate(terms):
        if n in used:
            continue
        used.add(n)
        for p, q in ((p, q) for i, p in enumerate(vir) for q in vir[i + 1:]):
            if any(p in pq or q in pq for pq in vperms):
                continue
            swap = {p: q, q: p}
            key = _canonical([(k, b, tuple(swap.get(x, x) for x in lab)) for k, b, lab in factors], vperms, out)
            partner = next((m for m in range(n + 1, len(terms))
                            if m not in used and keys[m] == key and terms[m][0] == -coef), None)
            if partner is not None:
                used.add(partner)
                vperms = vperms + ((p, q),)
                break
        merged.append((coef, factors, vperms))
    return merged


def _canonical(factors, vperms, out):
    """The smallest form of a term over the renamings of its summed occupied and virtual labels."""
    summed = sorted({x for _, _, lab in factors for x in lab} - set(out))
    occ, vir = [x for x in summed if x in OCC], [x for x in summed if x not in OCC]
    best = None
    for po in permutations(occ):
        for pv in permutations(vir):
            m = dict(zip(occ, po), **dict(zip(vir, pv)))
            key = tuple(sorted((k, b, tuple(m.get(x, x) for x in lab)) for k, b, lab in factors)) + (vperms,)
            if best is None or key < best:
                best = key
    return best


def index_blocks(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def _length(r):
    return r.stop - r.start


def fock(h1, pairs, no, coulomb_weight=2.0):
    """f = h + sum_k [w (pq|kk) - (pk|kq)] of a DF Hamiltonian (w = 2: both spins of k)."""
    o = slice(0, no)
    f = h1.copy()
    for left, right in pairs:
        naux, n = left.shape[0], left.shape[1]
        # Coulomb: the trace of the occupied block of every right factor, contracted with the left factors (one GEMV)
        trace = np.einsum('Qkk->Q', right[:, o, o])
        f += coulomb_weight * (trace @ left.reshape(naux, n * n)).reshape(n, n)
        # exchange: sum over (Q, k) of left[Q,p,k] right[Q,k,q] (one GEMM)
        f -= left[:, :, o].transpose(1, 0, 2).reshape(n, naux * no) @ right[:, o, :].reshape(naux * no, n)
    return f


def t1_matrix(t1, n):
    """n x n matrix with t1 (vir, occ) in its (vir, occ) block."""
    no = t1.shape[1]
    t = np.zeros((n, n), dtype=t1.dtype)
    t[no:, :no] = t1
    return t


def bare(h1, b, no):
    """The untransformed DF Hamiltonian."""
    f = fock(h1, [(b, b)], no)
    return DFHamiltonian({'aa': f, 'bb': f}, {spin: [(b, b)] for spin in ('aaaa', 'abab', 'bbbb')}, no)


def _sandwich(xp, c, b, d):
    """c B d, [Q, p, q] = sum_rs c_pr B_Qrs d_sq: the host einsum (the reference bits), on a device two batched products."""
    if xp is np:
        return np.einsum('pr,Qrs,sq->Qpq', c, b, d, optimize=True)
    return xp.matmul(xp.matmul(c, b), d)


def dressed(h1, b, t1, xp=np):
    """T1-dressed DF Hamiltonian H^ from the bare core Hamiltonian h1 and DF factors b[Q, p, q]; xp a CuPy module:
    made on that device (batched matrix products, equal to the host einsums to rounding) and returned on the host."""
    n, no = h1.shape[0], t1.shape[1]
    t = t1_matrix(t1, n)
    c, d = xp.asarray(np.eye(n) - t), xp.asarray(np.eye(n) + t)
    bh = _sandwich(xp, c, xp.asarray(b), d)
    f = to_host_array(fock(c @ xp.asarray(h1) @ d, [(bh, bh)], no))
    bh = to_host_array(bh)
    return DFHamiltonian({'aa': f, 'bb': f}, {spin: [(bh, bh)] for spin in ('aaaa', 'abab', 'bbbb')}, no)


def differentiated(h1, b, t1, r1, s=1.0, bh=None, xp=np, resident=None):
    """[H^, R1]: the derivative of the T1-dressed DF Hamiltonian along T1 -> T1 + R1, R1_beta = s R1_alpha; bh: the
    T1-dressed factors (1 - T) B (1 + T) of the same t1 when the caller has them (dressed's, the same bits); xp a CuPy
    module: made on that device (batched products for the three-index einsums, equal to the host einsums to rounding),
    returned on the host. resident: (b, bh) already on that device (dfbase.device.cc2_placement), used instead of
    copying b and bh in; b and bh stay the host arrays the result is made of."""
    n, no = h1.shape[0], t1.shape[1]
    t, r = t1_matrix(t1, n), t1_matrix(r1, n)
    c, d, r_x = xp.asarray(np.eye(n) - t), xp.asarray(np.eye(n) + t), xp.asarray(r)
    h_x = xp.asarray(h1)
    if resident is not None:
        if bh is None:
            raise ValueError('differentiated: resident factors go with the dressed factors bh')
        b_x, bh_x = resident
    else:
        b_x = xp.asarray(b)
        bh_x = _sandwich(xp, c, b_x, d) if bh is None else xp.asarray(bh)
    # -(r B d) + (c B r), the same bits as the sum in that order, one factor-sized temporary fewer
    db = _sandwich(xp, c, b_x, r_x)
    db -= _sandwich(xp, r_x, b_x, d)
    dh = -r_x @ h_x @ d + c @ h_x @ r_x
    zero = xp.zeros_like(h_x)
    # f_alpha: Coulomb with dB_pq over both spins of k (weight 2), with dB_kk over k alpha and beta (1 + s), exchange
    f = to_host_array(dh + fock(zero, [(db, bh_x)], no) + fock(zero, [(bh_x, db)], no, 1.0 + s))
    # dB vanishes on (occ, vir); dB_vv = -r B(1 + T), dB_oo = (1 - T) B r: the two-electron derivative integrals of
    # (vir vir|occ vir) and (occ occ|occ vir) type are rank one in r1, (db|kc)' = -sum_l r_dl (B(1+T)_lb | B^_kc),
    # (il|kc)' = sum_e ((1-T)B_ie | B^_kc) r_el
    o, v = slice(0, no), slice(no, n)
    if xp is np:
        vv = np.einsum('Qrs,sq->Qrq', b[:, o, :], d[:, v], optimize=True)
        oo = np.einsum('pr,Qrs->Qps', c[o], b[:, :, v], optimize=True)
    else:
        vv, oo = xp.matmul(b_x[:, o, :], d[:, v]), xp.matmul(c[o], b_x[:, :, v])
    rank_one = dict(r1=r1, vv=to_host_array(vv), oo=to_host_array(oo),
                    ov=bh[:, o, v] if bh is not None else to_host_array(bh_x[:, o, v]))
    db = to_host_array(db)
    bh = to_host_array(bh_x) if bh is None else bh
    # s dB made once (dB itself for s = +1: the same bits as 1.0 * dB)
    sdb = db if s == 1.0 else s * db
    same = [(db, bh), (bh, db)]
    pairs = {'aaaa': same, 'abab': [(db, bh), (bh, sdb)], 'bbbb': [(sdb, bh), (bh, sdb)]}
    ham = DFHamiltonian({'aa': f, 'bb': s * f}, pairs, no, parity=s)
    ham.rank_one = rank_one
    return ham


def to_host_array(x):
    """A device array as a numpy array (dfbase.device.to_host; anything else as it is)."""
    from src.SingleReference.CC.dfbase.device import to_host   # noqa: PLC0415 -- dfbase.device imports this module
    return to_host(x)
