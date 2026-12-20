"""Reference CC3 triples: the generated term lists of cc3/generated/ee_cc3_triples_terms.py evaluated without the
spin-adapted algebra, the checks of the production kernels in src/SingleReference/CC/cc3/triples.py
(SingletTriples, TripletTriples).

ReferenceCorrection and ReferencePass(route='batched') evaluate the term lists on whole occupied batches (one block of
each occupied index of the triple, full virtual ranges, TriplesKernel); ReferencePass(route='spin_blocks') on single
occupied triples in spin blocks (SpinBlockTriples: aabaab for i < j and aaaaaa for i < j < k, the integrals per
occupied/virtual pattern with the held indices leading). Both take the arguments and return the output of the
production classes, and a space runs on them when its TRIPLES_PASS / TRIPLES_CORRECTION class attribute is set to
them (test_cc3_kernels)."""
from itertools import permutations

import numpy as np

from src.Base.numerics.constants import DF_CC_BLOCK_ELEMENTS, DF_CC_INTEGRAL_CACHE_GB
from src.Base.utils.parallel.mpi_grid import current_comm, grid_comm, ordered_sum, partition, reduce_sum
from src.SingleReference.CC.cc3.generated.ee_cc3_triples_terms import TERMS as GENERATED
from src.SingleReference.CC.cc3.triples import (CYCLIC, SINGLET_SLICES, TRIPLE_WEIGHT, TriplesCorrection, TriplesPass, _sign,
                                                _signed, antisymmetrized)
from src.SingleReference.CC.dfbase.hamiltonian import (OCC, DFHamiltonian, FixedTerms, HeldIntegrals, TermEvaluator, assemble,
                                                       index_blocks, merged_terms)

TERMS = merged_terms(GENERATED)
TRIPLE_SPINS = ('aaaaaa', 'aabaab')
# leading label of stacked triples operands (the Taylor orders of the fold)
STACK = '#'


def occupied_block(nv):
    """Occupied indices per batch so that a batch (nv^3 block^3) stays near DF_CC_BLOCK_ELEMENTS."""
    return max(1, int((DF_CC_BLOCK_ELEMENTS / nv ** 3) ** (1.0 / 3.0)))


def singlet_block(no, nv, nt=None):
    """Occupied indices per integral block of the singlet kernel: the slices of three blocks (the indices of one
    triple) for SINGLET_SLICES kinds within DF_CC_INTEGRAL_CACHE_GB; nt: the virtuals of a triples space (slices of
    nv nt^2 per index), None for nv."""
    size = nv ** 3 if nt is None else max(1, nv * nt * nt)
    return max(1, min(no, int(DF_CC_INTEGRAL_CACHE_GB * 1e9 / (3 * SINGLET_SLICES * 8 * size))))


class TriplesKernel:
    """The triples term lists on one occupied batch."""

    def __init__(self, no, nv):
        self.ev = TermEvaluator(no, nv)

    def build(self, kind, spin, ham, vectors, occ):
        """Triples block `spin` of kind 'W', 'L1' or 'L2' on the occupied ranges occ = (I, J, K) of (i, j, k)."""
        spec = TERMS[kind][spin]
        return self.ev.evaluate(spec, ham, vectors, dict(zip(spec['out'][3:], occ)))

    def build_pair(self, kinds, sources, occ, same_spin, singlet):
        """{'aabaab': x[, 'aaaaaa': y]}: the sum of the kinds' blocks over sources [(H', vectors)]; y only when
        same_spin, as the antisymmetrized x when the sources are singlet-coupled, else built from its own terms."""
        out = {'aabaab': sum(self.build(k, 'aabaab', h, v, occ) for k in kinds for h, v in sources)}
        if same_spin:
            out['aaaaaa'] = (antisymmetrized(out['aabaab']) if singlet else
                             sum(self.build(k, 'aaaaaa', h, v, occ) for k in kinds for h, v in sources))
        return out

    def contract_into(self, kind, ham, triples, occ, out):
        """Add the singles ('B1') or doubles ('B2') images of the triples batches to out[spin] (full arrays)."""
        self.ev.contract_triples(TERMS[kind], ham, triples, occ, out)


class ReferenceCorrection(TriplesCorrection):
    """TriplesCorrection on the term lists over whole occupied batches, for every Hamiltonian (any spin parity)."""

    def __init__(self, no, nv, eps, block=None, **kwargs):
        super().__init__(no, nv, eps, block=block, **kwargs)
        self.kernel = TriplesKernel(no, nv)
        self.blocks = index_blocks(no, block or occupied_block(nv))

    def denominator(self, occ):
        """D3 = e_a + e_b + e_c - e_i - e_j - e_k on the batch (full virtual ranges, occupied ranges occ)."""
        ev, (i, j, k) = self.ev, occ
        d = ev[:, None, None] + ev[None, :, None] + ev[None, None, :]
        dij = self.eo[i][:, None, None] + self.eo[j][None, :, None] + self.eo[k][None, None, :]
        return d[:, :, :, None, None, None] - dij[None, None, None]

    def batches(self):
        """(occupied ranges, aabaab block permutations, aaaaaa block permutations or None) of the unique batches:
        aabaab for block indices I <= J (any K), with the aaaaaa batch of the same ranges when also J <= K; the
        permutations (with sign) give the batches each unique one stands for."""
        nb = len(self.blocks)
        for x in range(nb):
            for y in range(x, nb):
                for z in range(nb):
                    idx = (x, y, z)
                    ab = [((0, 1, 2), 1.0)] + ([((1, 0, 2), -1.0)] if y != x else [])
                    aa = None
                    if z >= y:
                        aa = list({tuple(idx[q] for q in p): (p, _sign(p)) for p in permutations(range(3))}.values())
                    yield tuple(self.blocks[q] for q in idx), ab, aa

    def contract(self, spin, x, occ, perms, s, targets, out):
        """Images of one unique batch and the batches it stands for (signed transposes), spin-flip parity s:
        targets [(kind, H', key)] add the 'B1'/'B2' images on H' into out[key]."""
        for perm, sign in perms:
            # signed transposes as views where the sign is +1 (no full-size copy)
            y = _signed(x.transpose(0, 1, 2, *(3 + q for q in perm)), sign)
            r = tuple(occ[q] for q in perm)
            if spin == 'aaaaaa':
                blocks, ranges = {'aaaaaa': y, 'bbbbbb': _signed(y, s)}, {'aaaaaa': r, 'bbbbbb': r}
            else:
                # abbabb(a,b,c,i,j,k) = s aabaab(b,c,a,j,k,i)
                blocks = {'aabaab': y, 'abbabb': _signed(y.transpose(2, 0, 1, 5, 3, 4), s)}
                ranges = {'aabaab': r, 'abbabb': (r[2], r[0], r[1])}
            for kind, ham, key in targets:
                self.kernel.contract_into(kind, ham, blocks, ranges, out[key])

    def run(self, right, left, omega0, ground=None, comm=None, singlet=False, release=False, densities=False):
        """TriplesCorrection.run on the term lists (release is accepted and has no effect)."""
        k = self.kernel
        comm = comm if comm is not None else current_comm()
        comm, rank, size = grid_comm(comm) if comm is not None else (None, 0, 1)
        if self.xp is not np:
            raise ValueError("cc3.device='gpu' runs the spin-adapted singlet and triplet triples corrections only")
        if densities:
            raise ValueError('triples densities come from a singlet state on the spin-adapted kernel only')
        batches = list(self.batches())
        addends = []
        d2 = None
        if ground is not None:
            d2 = {'d2': {spin: np.zeros((self.nv,) * 2 + (self.no,) * 2) for spin in ('aaaa', 'abab')}}
        for index in partition(len(batches), rank, size):
            occ, perms_ab, perms_aa = batches[index]
            same = perms_aa is not None
            d3 = self.denominator(occ)
            dinv = 1.0 / (omega0 - d3)
            u = k.build_pair(['W'], right, occ, same, singlet)
            v = k.build_pair(['L1', 'L2'], [left], occ, same, singlet)
            moments = np.zeros(self.nmom)
            for spin, perms in (('aabaab', perms_ab), ('aaaaaa', perms_aa)):
                if perms is None:
                    continue
                p = (len(perms) * TRIPLE_WEIGHT[spin]) * u.pop(spin) * v.pop(spin)
                for n in range(self.nmom):
                    p *= dinv
                    moments[n] += p.sum()
                del p
            addends.append((int(index), moments))
            if ground is not None:
                hd, t2, hr = ground
                # the ground state is a singlet
                t3 = k.build_pair(['W'], [(hd, t2)], occ, same, True)
                for spin, perms in (('aabaab', perms_ab), ('aaaaaa', perms_aa)):
                    if perms is not None:
                        self.contract(spin, -t3.pop(spin) / d3, occ, perms, 1.0, [('B2', hr, 'd2')], d2)
        if d2 is not None:
            d2 = d2['d2']
            for x in d2.values():
                reduce_sum(x, comm)
        return ordered_sum(addends, comm, shape=(self.nmom,)), d2

class ReferencePass(TriplesPass):
    """TriplesPass on the term lists over whole occupied batches (route 'batched') or in spin blocks on single
    occupied triples (route 'spin_blocks')."""
    route = 'batched'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.c = ReferenceCorrection(self.no, self.nv, np.concatenate([self.eo, self.ev]), block=self.block)

    def run(self, t3=None, fold=None, comm=None, cache=None):
        """cache: a T3Cache of this rank's ground-state T3 batches (fixed amplitudes), filled and reused."""
        c, k = self.c, self.c.kernel
        comm = comm if comm is not None else current_comm()
        comm, rank, size = grid_comm(comm) if comm is not None else (None, 0, 1)
        kernel = self.route
        if self.xp is not np:
            raise ValueError('the reference passes run on the host')
        if self.space is not None:
            raise ValueError('a triples space is covered by the singlet and triplet kernels (CC3 ground state and '
                             'Jacobian passes), not by this pass')
        if kernel == 'spin_blocks':
            return SpinBlockTriples(c.no, c.nv, np.concatenate([c.eo, c.ev]), block=self.block).run(
                t3, fold, comm, rank, size, cache)

        def blocks():
            return {'aa': np.zeros((c.nv, c.no)), 'aaaa': np.zeros((c.nv,) * 2 + (c.no,) * 2),
                    'abab': np.zeros((c.nv,) * 2 + (c.no,) * 2)}
        out, orders = {}, 1
        if t3 is not None:
            out.update({key: blocks() for _, _, key in t3[2]})
        if fold is not None:
            orders = fold[4] if len(fold) > 4 else 1
            out.update({key: [blocks() for _ in range(orders)] for _, _, key in fold[3]})
        batches = list(c.batches())
        for index in partition(len(batches), rank, size):
            occ, perms_ab, perms_aa = batches[index]
            same = perms_aa is not None
            d3 = c.denominator(occ)
            if t3 is not None:
                hd, t2, targets = t3
                x = cache.get(index) if cache is not None else None
                if x is None:
                    x = {spin: -y / d3 for spin, y in k.build_pair(['W'], [(hd, t2)], occ, same, True).items()}
                    if cache is not None:
                        cache.put(index, x)
                for spin, perms in (('aabaab', perms_ab), ('aaaaaa', perms_aa)):
                    if perms is not None:
                        c.contract(spin, x[spin], occ, perms, 1.0, targets, out)
            if fold is not None:
                right, w, s, targets = fold[:4]
                dinv = 1.0 / (w - d3)
                x = k.build_pair(['W'], right, occ, same, s > 0)
                for spin, perms in (('aabaab', perms_ab), ('aaaaaa', perms_aa)):
                    if perms is None:
                        continue
                    y = x.pop(spin)
                    for n in range(orders):
                        y *= dinv
                        c.contract(spin, y, occ, perms, s, targets, {key: out[key][n] for _, _, key in targets})
        for value in out.values():
            for blk in (value if isinstance(value, list) else [value]):
                for arr in blk.values():
                    reduce_sum(arr, comm)
        if fold is not None and orders == 1:
            for key in {key for _, _, key in fold[3]}:
                out[key] = out[key][0]
        return out

class SpinBlockPass(ReferencePass):
    route = 'spin_blocks'


class SpinBlockTriples:
    """Triples of either spin-flip parity in spin blocks, one occupied triple at a time: aabaab for i < j (any k) and
    aaaaaa for i < j < k (the blocks vanish at equal same-spin indices); the generated W and B1/B2 term lists at
    those single indices (FixedTerms), the integrals per occupied/virtual pattern with the held indices leading
    (HeldIntegrals). The unique triple stands for its signed occupied permutations and the spin-flip partner as in
    TriplesCorrection.contract, the Taylor orders of the fold are contracted together."""

    def __init__(self, no, nv, eps, block=None):
        self.no, self.nv, self.eo, self.ev = no, nv, eps[:no], eps[no:]
        self.blocks = index_blocks(no, block or singlet_block(no, nv))
        self.w = {spin: FixedTerms(TERMS['W'][spin], 'out') for spin in TRIPLE_SPINS}
        self.l = {spin: [FixedTerms(TERMS[kind][spin], 'out') for kind in ('L1', 'L2')] for spin in TRIPLE_SPINS}
        self.b = {kind: {spin: FixedTerms(spec, 'r3', stack=STACK) for spin, spec in TERMS[kind].items()}
                  for kind in ('B1', 'B2')}
        self.z = {}

    def _l(self, spin, left, ijk, integrals):
        """v = <L1 + L2| [H^, tau_3] |0> on block `spin` of one triple."""
        ham, vectors = left
        out = np.zeros((self.nv,) * 3)
        for terms in self.l[spin]:
            terms.add(_operand(ham, integrals(ham), vectors, None), ijk, out)
        return out

    def rank_one_lists(self, s):
        """The B2 two-electron terms on a rank-one [H^, R1] of parity s as intermediates of the triples alone:
        {(out spin, 'v' or 'o', position, virtual permutations): FixedTerms}. In each Coulomb piece (pr|qs)' one pair
        is (occ, vir) and carries B^, the other carries dB: dB_xy = -sum_l r_xl B(1+T)_ly for a (vir, vir) pair,
        dB_xy = sum_e (1-T)B_xe r_ey for (occ, occ), with s on a beta electron. The rotated label (x, or y) is an
        output label; it becomes a new label of the intermediate, contracted with r1 per product ('v': -r_xl,
        sign folded in; 'o': r_ey), and the term's permutation operators act after that contraction."""
        if s in self.z:
            return self.z[s]
        lists = {}
        for spin, spec in TERMS['B2'].items():
            out = spec['out']
            for coef, factors, vperms in spec['terms']:
                g = next((f for f in factors if f[0] == 'g'), None)
                if g is None:
                    continue
                r3 = next(f for f in factors if f[0] == 'r3')
                block, (p, q, r, t) = g[1], g[2]
                pieces = [(1.0, (p, r), (q, t))] + ([(-1.0, (p, t), (q, r))] if block != 'abab' else [])
                used = {x for f in factors for x in f[2]}
                for sign, one, two in pieces:
                    for elec, pair, ov in ((0, one, two), (1, two, one)):
                        if ov[0] in OCC and ov[1] not in OCC and (pair[0] in OCC) == (pair[1] in OCC):
                            break
                    else:
                        raise ValueError(f'B2 integral {g} has no (occ, vir) pair in a Coulomb piece')
                    sfac = s if block[elec] == 'b' else 1.0
                    if pair[0] in OCC:
                        kind, rot = 'o', pair[1]
                        new = next(x for x in 'efgh' if x not in used)
                        z = ('g', 'abab', (pair[0], ov[0], new, ov[1]))
                        c = coef * sign * sfac
                    else:
                        kind, rot = 'v', pair[0]
                        new = next(x for x in 'mnop' if x not in used)
                        z = ('g', 'abab', (new, ov[0], pair[1], ov[1]))
                        c = -coef * sign * sfac
                    if rot not in out:
                        raise ValueError(f'rotated label {rot} of {g} is not an output label')
                    pos = out.index(rot)
                    key = (spin, kind, pos, vperms)
                    lists.setdefault(key, {'out': tuple(new if x == rot else x for x in out), 'terms': []})
                    lists[key]['terms'].append((c, [z, r3], ()))
        self.z[s] = {key: FixedTerms(spec, 'r3') for key, spec in lists.items()}
        return self.z[s]

    def triples(self):
        """(spin, (i, j, k), [(occupied permutation, sign)]) of the unique triples, grouped by occupied blocks so the
        integral slices of three blocks serve a run of triples."""
        out, bl = [], self.blocks
        for bi in range(len(bl)):
            for bj in range(bi, len(bl)):
                for bk in range(len(bl)):
                    for i in range(bl[bi].start, bl[bi].stop):
                        for j in range(max(i + 1, bl[bj].start), bl[bj].stop):
                            for k in range(bl[bk].start, bl[bk].stop):
                                out.append(('aabaab', (i, j, k), [((0, 1, 2), 1.0), ((1, 0, 2), -1.0)]))
                                if k > j:
                                    out.append(('aaaaaa', (i, j, k), [(p, _sign(p)) for p in permutations(range(3))]))
        return out

    def denominator(self, ijk):
        """D3 of one triple, axes (a, b, c)."""
        ev = self.ev
        return ev[:, None, None] + ev[None, :, None] + ev[None, None, :] - sum(self.eo[x] for x in ijk)

    def run(self, t3, fold, comm, rank, size, cache):
        """TriplesPass.run in spin blocks (same arguments and output)."""
        no, nv = self.no, self.nv
        ints, acc, orders = {}, {}, 1

        def integrals(ham):
            if ham not in ints:
                ints[ham] = HeldIntegrals(ham, nv, self.blocks)
            return ints[ham]

        def target_arrays(n, targets):
            for _, _, key in targets:
                acc.setdefault(key, {'aa': np.zeros((n, nv, no)), 'aaaa': np.zeros((n, nv, nv, no, no)),
                                     'abab': np.zeros((n, nv, nv, no, no))})
        if t3 is not None:
            target_arrays(1, t3[2])
        if fold is not None:
            orders = fold[4] if len(fold) > 4 else 1
            target_arrays(orders, fold[3])
        inter, build = None, False
        if t3 is not None:
            hd, t2, targets = t3
            # T3 term on [H^, R1]: two-electron part through intermediates of T3 (built on the first pass, kept in
            # the cache; partial sums of this rank's triples), Fock part directly
            rank_one = [t for t in targets if t[0] == 'B2' and t[1].rank_one is not None]
            inter = cache.get(('blocks', 'Z')) if cache is not None and rank_one else None
            build = bool(rank_one) and inter is None and cache is not None
            if build:
                zlists = self.rank_one_lists(rank_one[0][1].parity)
                zops = _rank_one_operands(rank_one[0][1].rank_one, no, nv, self.blocks)
                zarr = {key: np.zeros(tuple(no if x in OCC else nv for x in terms.out))
                        for key, terms in zlists.items()}
            direct = targets if inter is None else [t for t in targets if t not in rank_one]
        triples = self.triples()
        for index in partition(len(triples), rank, size):
            spin, ijk, perms = triples[index]
            d3 = self.denominator(ijk)
            if t3 is not None:
                x = cache.get(('blocks', int(index))) if cache is not None else None
                if x is None:
                    # singlet-coupled: aaaaaa is the antisymmetrized aabaab of the same triple
                    w = self._w('aabaab', [(hd, t2)], ijk, integrals)
                    if spin == 'aaaaaa':
                        w = _antisymmetrized3(w)
                    x = {'x': -w / d3}
                    if cache is not None:
                        cache.put(('blocks', int(index)), x)
                self._contract(spin, x['x'][None], ijk, perms, 1.0, direct, integrals, acc)
                if inter is not None:
                    self._contract(spin, x['x'][None], ijk, perms, 1.0, rank_one, integrals, acc, other='f')
                if build:
                    self._intermediates(spin, x['x'], ijk, perms, zlists, zops, zarr)
            if fold is not None:
                right, w, s, targets = fold[:4]
                dinv = 1.0 / (w - d3)
                x = np.empty((orders, nv, nv, nv))
                x[0] = self._w(spin, right, ijk, integrals) * dinv
                for n in range(1, orders):
                    np.multiply(x[n - 1], dinv, out=x[n])
                self._contract(spin, x, ijk, perms, s, targets, integrals, acc)
        if inter is not None:
            for _, ham, key in rank_one:
                r1 = ham.rank_one['r1']
                for (name, kind, pos, vperms), z in inter.items():
                    # 'v': -sum_l r_xl Z(..l..) (sign in Z); 'o': sum_e Z(..e..) r_ey
                    y = np.moveaxis(np.tensordot(z, r1, axes=([pos], [1 if kind == 'v' else 0])), -1, pos)
                    out_labels = TERMS['B2'][name]['out']
                    for p, q in vperms:
                        y = y - y.swapaxes(out_labels.index(p), out_labels.index(q))
                    acc[key][name][0] += y
        if build:
            cache.put(('blocks', 'Z'), zarr, keep=True)
        for blocks in acc.values():
            for arr in blocks.values():
                reduce_sum(arr, comm)
        single = ({key for _, _, key in t3[2]} if t3 is not None else set()) | (
            {key for _, _, key in fold[3]} if fold is not None and orders == 1 else set())
        out = {}
        for key, blocks in acc.items():
            per = [{name: arr[n] for name, arr in blocks.items()} for n in range(len(blocks['aa']))]
            out[key] = per[0] if key in single else per
        return out

    def _w(self, spin, sources, ijk, integrals):
        """W = sum over the sources (H', doubles vectors) of <mu_3|[H', X2]|0> on block `spin` of one triple."""
        out = np.zeros((self.nv,) * 3)
        for ham, vectors in sources:
            self.w[spin].add(_operand(ham, integrals(ham), vectors, None), ijk, out)
        return out

    def _contract(self, spin, x, ijk, perms, s, targets, integrals, acc, other=None):
        """B1/B2 images of the triple x (stacked orders, axes (n, a, b, c)) and the triples it stands for (only the
        terms whose non-triples factor is of kind `other`, if given)."""
        for block, z, occ in _stands_for(spin, x, ijk, perms, s, 1):
            for kind, ham, key in targets:
                op = _operand(ham, integrals(ham), None, {block: z})
                for name, terms in self.b[kind].items():
                    terms.add(op, occ, acc[key][name], block=block, other=other)

    def _intermediates(self, spin, x, ijk, perms, zlists, zops, zarr):
        """Add one triple of the ground-state T3 (axes (a, b, c)) to the rank-one intermediates."""
        for block, z, occ in _stands_for(spin, x, ijk, perms, 1.0, 0):
            for key, terms in zlists.items():
                kind = key[1]
                terms.add(_operand(zops[kind][0], zops[kind][1], None, {block: z}), occ, zarr[key], block=block)


def _stands_for(spin, x, ijk, perms, s, lead):
    """[(spin block, triples array, occupied indices)] that one unique triple x stands for: its signed occupied
    permutations and the spin-flip partner block of parity s; the virtual axes of x start at axis `lead`."""
    out = []
    for perm, sign in perms:
        y = _signed(x, sign)
        r = tuple(ijk[q] for q in perm)
        if spin == 'aaaaaa':
            out += [('aaaaaa', y, r), ('bbbbbb', _signed(y, s), r)]
        else:
            # abbabb(a,b,c,i,j,k) = s aabaab(b,c,a,j,k,i)
            v = tuple(range(lead)) + (lead + 2, lead, lead + 1)
            out += [('aabaab', y, r), ('abbabb', _signed(y.transpose(v), s), (r[2], r[0], r[1]))]
    return out


def _rank_one_operands(f, no, nv, blocks):
    """{'v': (H, integrals), 'o': (H, integrals)}: auxiliary DF Hamiltonians whose 'abab' Coulomb integrals are
    (l y|k c) = sum_Q B(1+T)_ly B^_kc ('v') and (x e|k c) = sum_Q (1-T)B_xe B^_kc ('o'), from the rank-one factors."""
    n = no + nv
    out = {}
    for kind, left in (('v', f['vv']), ('o', f['oo'])):
        a, b = np.zeros((left.shape[0], n, n)), np.zeros((left.shape[0], n, n))
        a[:, :no, no:], b[:, :no, no:] = left, f['ov']
        zero = np.zeros((n, n))
        ham = DFHamiltonian({'aa': zero, 'bb': zero}, {'abab': [(a, b)]}, no)
        out[kind] = (ham, HeldIntegrals(ham, nv, blocks))
    return out


def _operand(ham, integrals, vectors, triples):
    """operand(factor, values) of FixedTerms: integrals, Fock blocks, vector blocks or the triples at the held
    values (the held labels dropped)."""
    no = ham.no

    def operand(factor, values):
        kind, block, labels = factor
        if kind == 'r3':
            return triples[block]
        if kind == 'g':
            return integrals.get(block, labels, values, values)
        if kind == 'f':
            # held labels are occupied
            return ham.f[block][tuple(values[x] if x in values else slice(0, no) if x in OCC else slice(no, None)
                                      for x in labels)]
        return vectors[f'{kind}_{block}'][tuple(values[x] if x in values else slice(None) for x in labels)]
    return operand


def _antisymmetrized3(x):
    """antisymmetrized of one triple (axes (a, b, c)): 1/2 sum_P sign(P) x(P(abc)) as antisymmetrized."""
    terms = [(0.5 * c, x.transpose(tuple(q[k] for k in p))) for p in CYCLIC for c, q in ((1.0, (0, 1, 2)),
                                                                                         (-1.0, (0, 2, 1)))]
    return assemble(np.empty_like(x), terms)
