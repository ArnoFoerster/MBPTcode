"""Closed-shell RI-CCSD on the T1-dressed DF factors: the ground-state doubles residual and the CCSD-form Jacobian rows
on the right and on the left (EOM-CCSD, CCSDR(3), the SD part of CC3), singlet and triplet, with the doubles of every
product dealt over the MPI ranks in tiles of occupied rows and the (vir vir|vir vir) ladder in tiles of virtual rows
(the structure of the RI-CC2 kernel, cc2/kernel.py).

Notation. X[Q, p, q] = the T1-dressed factors (dfbase.hamiltonian.dressed), (pq|rs)^ = sum_Q X_pq X_rs, F the dressed
Fock matrix, s = +1 (singlet) / -1 (triplet) the spin-flip parity; vectors as in DFSpace: r1 (vir, occ), doubles (aaaa,
abab) blocks (a, b, i, j), the bbbb block s * aaaa.

Formulation. With T1 in the integrals the CCSD residual Omega(H^, T2) = <mu| H^ + [H^, T2] + 1/2 [[H^, T2], T2] |0>
is the pdaggerq ground-state term list (ccsd.generated.ee_cc_sd_terms, 'GS') of the bare f and v of H^. The
Jacobian is its derivative: along T1 -> T1 + R1 the Hamiltonian moves by [H^, R1] = dH, the DF Hamiltonian with the
factor X + dX, dX = X R - R X (R holding r1 in its (vir, occ) block; dX_ov = 0, dX_vv = -r X_ov of rank occ), and
along T2 -> T2 + R2 the doubles move. So
    A (r1, r2) = Omega(dH, T2) + d/de Omega(H^, T2 + e R2),
every term of the ground-state list differentiated by the product rule (one factor at a time: f, g -> dH; a T2
slot -> R2). The triplet derivative is spin-dependent (beta factor s dX, dfbase.hamiltonian.differentiated). The left
rows L A are the adjoint of this linear map in the Ms = 0 determinant metric <L|X> = 2 l1.x1 + 1/2 l2aa.x2aa +
l2ab.x2ab: each term's transposed contraction (the adjoint of R1 -> dH carried to r1), mapped onto the spin-adapted
representative (triplet: antisymmetrized aaaa and parity-symmetrized abab; singlet: only the abab rows are formed
and the representative follows from <L|X> on singlets, y_ab = (2 G + G~) / 3, ~: a <-> b, y_aa = y_ab - y_ab~).
The singles rows of dH are A_11 of CC2 (cc2.kernel.CC2Fold.a11, a11_left; equal for CCSD), and the ground-state singles
residual and energy come from CC2Fold.ground (the same equations). Equal to the term lists (R, L, GS; evaluated in
tests/ccsd_term_lists.py, the oracle) to round-off (tests/test_ccsd_kernel.py, the gate of any change to either).

Evaluation. Every other term is one contraction (opt_einsum, GEMMs) of its explicit operands: integral blocks of at
most two virtual indices built from the factors (those of H^ kept for the amplitudes; those of dH per product, the
dX_vv part through r and the bare (occ vir|..) block), blocks with three virtual indices as DF factor pairs, and
vectors. The ladders sum_cd (ac|bd)^ x(c,d,i,j) are built per tile of virtual rows (a, then c on the left), never
whole; the dH ladder is -sum_m r_am W(m,b,i,j) - s sum_m r_bm W(m,a,j,i) with the ground-state intermediate
W(m,b,i,j) = sum_cd (mc|bd)^ t(c,d,i,j), built once per amplitude set.

Output range (multilevel models). ground, right and left take space = (o_S, v_S): the doubles rows (columns on the
left) only for every index in the leading o_S occupied and v_S virtual orbitals, (v_S, v_S, o_S, o_S), from whole
T2, R2 / L2; the singles whole. Every term restricts its output labels, so the ladder costs o_S^2 v_S^2 v^2 and the
rest scales alike. The orbitals may be non-canonical (the kernel reads the dressed Fock matrix, never the orbital
energies). space None (or the whole space) is the full call, bit for bit.

Ranks. A product's doubles (and singles) are formed per tile of occupied output rows i (the tiles of the RI-CC2
kernel: CC2_TILE_ELEMENTS elements of the doubles at most, at least CC2_MIN_TILES tiles; sizes independent of the rank
count), tiles dealt round-robin over the ranks of the current communicator and gathered (allgather_ranges): rows are
computed once and move verbatim. The ladders likewise over virtual rows. The left singles from dH are summed over the
tiles in tile order (ordered_sum). Every rank holds the same bits at every rank count.

Memory. The ground-state intermediates of the R2 terms (one C per group) are kept while they fit what the rank may
take: on the host what the job has free at the first one less the reserve (Solvers.rows.host_budget_gb); on a device
what is left, when the kernel is made, of EE_CC3_CCSD_DEVICE_FRACTION of what the device can still give
(dfbase.device.free_bytes) once the kernel's own arrays (dfbase.device.ccsd_device_bytes: its blocks, caches and the
temporaries of one product, with a margin) are taken out, at most EE_CC3_CC2_DEVICE_FRACTION of it
(dfbase.device.ccsd_keep_bytes); the rest are formed again in each product, the same bits. A device kernel's kept
intermediates are dropped before each triples pass of its space (release_kept: the pass sizes its batches from the
memory free when it starts) and made again in the next product.

Device. One implementation over an array module xp (numpy, or CuPy on a GPU): the factors, the Fock matrix and T2 are
copied to xp once, every array is made through xp, and opt_einsum runs on xp's backend. The entries take and return
host arrays; the MPI gathers and the tile-ordered sums go through the host. The CC2 singles pieces come from the CC2
kernel on the same module (CC2Fold with xp). With xp = numpy every call is the host code itself (asarray and
to_host are the identity), so the host bits do not depend on the device code.
"""
import numpy as np
from opt_einsum import contract

from src.Base.numerics.constants import CC2_MIN_TILES, CC2_TILE_ELEMENTS, DF_CC_BLOCK_ELEMENTS, DF_CC_MEMORY_LIMIT
from src.Base.utils.parallel.mpi_grid import allgather_ranges, current_comm, ordered_sum
from src.SingleReference.CC.cc2.kernel import CC2Fold
from src.SingleReference.CC.dfbase.device import ccsd_keep_bytes, to_host
from src.SingleReference.CC.dfbase.hamiltonian import OCC, merged_terms
from src.SingleReference.CC.ccsd.generated.ee_cc_sd_terms import TERMS as GENERATED
from src.Solvers.rows import host_budget_gb

_BLOCK = {'aaaa': 'aa', 'abab': 'ab', 'bbbb': 'bb'}
_AUX = 'Z'


def _pattern(letters):
    return ''.join('o' if x in OCC else 'v' for x in letters)


def _converted(spec):
    """A pdaggerq spec as {'out', 'terms': [(coef, [(kind, name, letters)], vperms)]}: kind 'f' (name 'a'/'b'),
    'g' (name 'aa'/'ab'/'bb', letters pqrs = (pq|rs); <pq||rs> = (pr|qs) - (ps|qr)), 'v' (doubles slot 'x_aa',
    'x_ab', 'x_bb' for the first T2 factor, 'y_...' for the second)."""
    terms = []
    for coef, factors, vperms in spec['terms']:
        alts, slots = [(coef, [])], iter('xy')
        for kind, block, lab in factors:
            lab = ''.join(lab)
            if kind == 'g':
                p, q, r, s = lab
                b = _BLOCK[block]
                opts = [(1.0, ('g', b, p + r + q + s))]
                if b != 'ab':
                    opts.append((-1.0, ('g', b, p + s + q + r)))
            elif kind == 'f':
                opts = [(1.0, ('f', block[0], lab))]
            elif kind == 't2':
                opts = [(1.0, ('v', f'{next(slots)}_{_BLOCK[block]}', lab))]
            else:
                raise ValueError(f'unexpected factor {kind} in a ground-state term')
            alts = [(c * c2, fs + [f]) for c, fs in alts for c2, f in opts]
        terms += [(c, fs, tuple(vperms)) for c, fs in alts]
    return dict(out=''.join(spec['out']), terms=terms)


def _is_ladder(factor):
    return factor[0] in ('g', 'dg') and _pattern(factor[2]) == 'vvvv'


def _ground(spec):
    """The ground-state terms on T2 (both slots t), the ladder left out."""
    terms = [(c, [(k, 't' + n[1:] if k == 'v' else n, l) for k, n, l in fs], p) for c, fs, p in spec['terms']
             if not any(_is_ladder(f) for f in fs)]
    return dict(out=spec['out'], terms=terms)


def _halves(coef, fs, n, perms):
    """The terms of factor n of fs, a g factor (pq|rs) of spin block B, replaced by the two halves of its derivative
    (pq|rs)' = c1 (dX_pq|X_rs) + c2 (X_pq|dX_rs), (c1, c2) = (1, 1), (1, s), (s, s) for B = aa, ab, bb: a half with
    dX_ov vanishes; one with dX_vo or dX_oo is a factor ('dx', B + '1' or '2', pqrs); one with dX_vv = -r X_ov is
    -sum_m r1(p, m) (m q|r s) (resp. r1(r, m) (p q|m s)), its r1 slot 'r1' (c = 1) or 'r1s' (= s r1)."""
    kind, b, lab = fs[n]
    used = set(''.join(f[2] for f in fs))
    m = next(c for c in 'mnopqrst' if c not in used)
    out = []
    for which, (c_is_s, part) in enumerate(((b == 'bb', lab[:2]), (b != 'aa', lab[2:])), start=1):
        pat = _pattern(part)
        if pat == 'ov':
            continue
        if pat == 'vv':
            g = ('g', b, m + lab[1:]) if which == 1 else ('g', b, lab[:2] + m + lab[3])
            r = ('v', 'r1s' if c_is_s else 'r1', part[0] + m)
            out.append((-coef, fs[:n] + [r, g] + fs[n + 1:], perms))
        else:
            out.append((coef, fs[:n] + [('dx', f'{b}{which}', lab)] + fs[n + 1:], perms))
    return out


def _derivative(spec, singles):
    """The product-rule terms of a ground-state spec: each f factor -> 'df' (the dH Fock matrix), each g factor ->
    the halves of its dH derivative (_halves), each T2 slot -> 'r_...' (the others -> 't_...'); ladder terms (left
    to the ladder kernels) and, for the singles row, the dH terms (A_11, from CC2Fold) left out."""
    terms = []
    for coef, fs, perms in spec['terms']:
        if any(_is_ladder(f) for f in fs):
            continue
        base = [(k, 't' + nm[1:] if k == 'v' else nm, l) for k, nm, l in fs]
        for n, (kind, name, lab) in enumerate(fs):
            if kind in ('f', 'g') and singles:
                continue
            if kind == 'f':
                terms.append((coef, base[:n] + [('df', name, lab)] + base[n + 1:], perms))
            elif kind == 'g':
                terms += _halves(coef, base, n, perms)
            else:
                terms.append((coef, base[:n] + [('v', 'r' + name[1:], lab)] + base[n + 1:], perms))
    return dict(out=spec['out'], terms=terms)


def _merged_blocks(spec):
    """The spec with terms that differ only in their H^ integral block (at most two virtual indices: explicit)
    combined into one term on a combined block ('J', [(coef, letters)], letters of the first), contracted once."""
    found, order = {}, []
    for coef, fs, perms in spec['terms']:
        gs = [n for n, f in enumerate(fs) if f[0] == 'g' and _pattern(f[2]).count('v') <= 2]
        if len(gs) != 1:
            order.append((coef, fs, perms))
            continue
        n = gs[0]
        key = (tuple(perms), tuple(fs[:n]), tuple(fs[n + 1:]))
        if key not in found:
            found[key] = [n, []]
            order.append(key)
        found[key][1].append((coef, fs[n][2]))
    terms = []
    for item in order:
        if not isinstance(item[0], tuple):
            terms.append(item)
            continue
        n, parts = found[item]
        perms, before, after = item
        lab = parts[0][1]
        if len(parts) == 1:
            terms.append((parts[0][0], list(before) + [('g', 'ab', lab)] + list(after), perms))
        else:
            terms.append((1.0, list(before) + [('J', tuple(parts), lab)] + list(after), perms))
    return dict(out=spec['out'], terms=terms)


_GS = {key: _converted(spec) for key, spec in merged_terms(GENERATED)['GS'].items()}
# the rows: ground state (abab doubles), right (singles, aaaa, abab), the ladder terms they leave out
GROUND = {'ab': _merged_blocks(_ground(_GS[(2, 'abab')]))}
RIGHT = {'1': _derivative(_GS[(1, 'aa')], True), 'aa': _derivative(_GS[(2, 'aaaa')], False),
         'ab': _derivative(_GS[(2, 'abab')], False)}


_SUMMED = {'o': 'klmn', 'v': 'cdef'}
_INNER = {'o': 'opqrst', 'v': 'ghuwxy'}


def _plan(spec, no, nv):
    """Split a right-hand spec into groups of R2 terms that share one per-product contraction C (x) r -> out, C the
    contraction of the term's other factors (H^ blocks, F, T2; made once per amplitude set and summed over the group),
    and direct terms (the dH terms, those with a DF factor, and those cheaper as two steps with r). Letters of a
    grouped term are renamed canonically: the output's kept, the summed letters of r in order, the rest apart."""
    out = spec['out']
    dims = {c: (no if c in OCC else nv) for c in 'abcdefghuwxyijklmnopqrst'}

    def size(letters):
        p = 1
        for c in set(letters):
            p *= dims[c]
        return p
    groups, direct = {}, []
    for coef, fs, perms in spec['terms']:
        rf = [f for f in fs if f[0] == 'v' and f[1][0] == 'r']
        rest = [f for f in fs if not (rf and f is rf[0])]
        if not rf or any(f[0] == 'g' and _pattern(f[2]).count('v') >= 3 for f in rest):
            direct.append((coef, fs, perms))
            continue
        r = rf[0]
        ren, pool = {c: c for c in out}, {k: iter(v) for k, v in _SUMMED.items()}
        for c in r[2]:
            if c not in ren:
                ren[c] = next(pool['o' if c in OCC else 'v'])
        inner = {k: iter(v) for k, v in _INNER.items()}
        for f in rest:
            for c in f[2]:
                if c not in ren:
                    ren[c] = next(inner['o' if c in OCC else 'v'])
        rest = [(k, n, ''.join(ren[c] for c in lab)) for k, n, lab in rest]
        rl = ''.join(ren[c] for c in r[2])
        have = set(''.join(f[2] for f in rest))
        cl = ''.join(sorted(have & (set(out) | set(rl))))
        if len(rest) == 2:
            two = min(size(rest[n][2] + rl) + size(set(rest[n][2] + rl + rest[1 - n][2])) for n in (0, 1))
            if size(cl) > no * no * nv * nv or size(cl + rl) > two:
                direct.append((coef, fs, perms))
                continue
        key = (r[1], rl, cl, tuple(perms))
        groups.setdefault(key, []).append((coef, rest))
    groups = [dict(r=k[0], rl=k[1], cl=k[2], perms=k[3],
                   members=[(c, fs) for c, fs, _ in _merged_blocks(dict(out=k[2], terms=[(c, f, ()) for c, f in m]))[
                       'terms']]) for k, m in groups.items()]
    return dict(out=out, groups=groups, direct=_merged_blocks(dict(out=out, terms=direct)))


def _ladders_left_out():
    """The ladder terms of the doubles rows: exactly (ac|bd) x_ab (abab) and 1/2 <ab||cd> x_aa (aaaa)."""
    found = {}
    for key, b in (((2, 'abab'), 'ab'), ((2, 'aaaa'), 'aa')):
        found[b] = sorted((c, [(k, n, l) for k, n, l in fs]) for c, fs, _ in _GS[key]['terms']
                          if any(_is_ladder(f) for f in fs))
    return found


assert _ladders_left_out() == {'ab': [(1.0, [('g', 'ab', 'acbd'), ('v', 'x_ab', 'cdij')])],
                               'aa': [(-0.5, [('g', 'aa', 'adbc'), ('v', 'x_aa', 'cdij')]),
                                      (0.5, [('g', 'aa', 'acbd'), ('v', 'x_aa', 'cdij')])]}


def _tiles(n, per_row, min_tiles):
    """Tiles [(start, stop)] of n rows, each at most CC2_TILE_ELEMENTS / per_row rows, at least min_tiles of them."""
    k = max(1, min(CC2_TILE_ELEMENTS // max(1, per_row), -(-n // min_tiles)))
    return [(k0, min(k0 + k, n)) for k0 in range(0, n, k)]


class _Bare:
    """H^: one factor X for both electrons and every spin block; explicit blocks of at most two virtual indices kept
    whole by pattern."""

    def __init__(self, x, f, no, xp):
        self.x, self.f, self.no, self.n, self.xp, self._cache = x, f, no, f.shape[0], xp, {}

    def _range(self, c):
        return slice(0, self.no) if c == 'o' else slice(self.no, self.n)

    def fock(self, name, pat, sl):
        a, b = (self._range(c) for c in pat)
        return self.f[a, b][sl[0], sl[1]]

    def whole(self, pat):
        """The whole block of a pattern; (pq|rs) = (rs|pq), so a pattern and its swap share one array."""
        swap = pat[2:] + pat[:2]
        if swap in self._cache and swap != pat:
            return self._cache[swap].transpose(2, 3, 0, 1)
        if pat not in self._cache:
            a, b, c, d = (self._range(ch) for ch in pat)
            naux = self.x.shape[0]
            left = self.x[:, a, b].reshape(naux, -1)
            right = self.x[:, c, d].reshape(naux, -1)
            self._cache[pat] = (left.T @ right).reshape(self.x[0, a, b].shape + self.x[0, c, d].shape)
        return self._cache[pat]

    def block(self, name, pat, sl):
        return self.whole(pat)[sl]

    def pairs(self, name, pat, sl):
        a, b, c, d = (self._range(ch) for ch in pat)
        return [(1.0, self.x[:, a, b][:, sl[0], sl[1]], self.x[:, c, d][:, sl[2], sl[3]])]


class _Derivative:
    """dH = [H^, R1] for parity s: factors X and dX = X R - R X (dX_vo = X_vv r - r X_oo, dX_oo = X_ov r,
    dX_vv = -r X_ov, dX_ov = 0), (pq|rs)_aa = dX X + X dX, _ab = dX X + s X dX, _bb = s (dX X + X dX); f' the
    derivative of the dressed Fock matrix (fb = s fa). Explicit blocks only (at most two virtual indices); the
    adjoint (vjp_*) carries gradients of blocks and of f' to r1."""

    def __init__(self, bare, h, r, s):
        xp = self.xp = bare.xp
        self.bare, self.r, self.s, self.no, self.n = bare, r, float(s), bare.no, bare.n
        x, no = bare.x, bare.no
        o, v = slice(0, no), slice(no, bare.n)
        self.dvo = xp.matmul(x[:, v, v], r) - xp.matmul(r, x[:, o, o])
        self.doo = xp.matmul(x[:, o, v], r)
        self.h, self._cache = h, {}
        # f' = [h^, R] + 2 sum_k dX_pq X_kk - sum_k dX_pk X_kq + (1 + s) sum_k X_pq dX_kk - sum_k X_pk dX_kq
        n = bare.n
        big_r = xp.zeros((n, n))
        big_r[v, o] = r
        self.big_r = big_r
        tr = xp.einsum('Qkk->Q', x[:, o, o])
        dtr = xp.einsum('Qkk->Q', self.doo)
        xt = xp.tensordot(tr, x, axes=1)
        f = h @ big_r - big_r @ h + 2.0 * (xt @ big_r - big_r @ xt) + (1.0 + s) * xp.tensordot(dtr, x, axes=1)
        f -= self._exchange()
        self.fa = f

    def _dx(self, pat, sl):
        """dX[:, pat] sliced, or None where it vanishes; dX_vv is returned as ('rank', rows of r, cols of X_ov)."""
        no = self.no
        if pat == 'vo':
            return self.dvo[:, sl[0], sl[1]]
        if pat == 'oo':
            return self.doo[:, sl[0], sl[1]]
        if pat == 'ov':
            return None
        return ('rank', self.r[sl[0]], self.bare.x[:, :no, no:][:, :, sl[1]])

    def _exchange(self):
        """sum_k (dX_pk X_kq + X_pk dX_kq), n x n."""
        xp = self.xp
        x, no, n = self.bare.x, self.no, self.n
        o, v = slice(0, no), slice(no, n)
        dxo = xp.zeros((x.shape[0], n, no))       # dX[:, :, occ]
        dxo[:, o] = self.doo
        dxo[:, v] = self.dvo
        out = xp.einsum('Qpk,Qkq->pq', dxo, x[:, o, :], optimize=True)
        dox = xp.zeros((x.shape[0], no, n))       # dX[:, occ, :] (dX_ov = 0)
        dox[:, :, o] = self.doo
        out += xp.einsum('Qpk,Qkq->pq', x[:, :, o], dox, optimize=True)
        return out

    def fock(self, name, pat, sl):
        a, b = (self.bare._range(c) for c in pat)
        f = self.fa[a, b][sl[0], sl[1]]
        return f if name == 'a' else self.s * f

    def _pairs(self, name):
        s = self.s
        return {'aa': ((1.0, 1.0)), 'ab': ((1.0, s)), 'bb': ((s, s))}[name]

    def _half(self, d_first, pat, sl):
        """sum_Q dX_pq X_rs (d_first) or sum_Q X_pq dX_rs on the pattern and slices, or None."""
        xp = self.xp
        dpat, dsl = (pat[:2], sl[:2]) if d_first else (pat[2:], sl[2:])
        xpat, xsl = (pat[2:], sl[2:]) if d_first else (pat[:2], sl[:2])
        dx = self._dx(dpat, dsl)
        if dx is None:
            return None
        b = self.bare
        xa, xb = (b._range(c) for c in xpat)
        xo = b.x[:, xa, xb][:, xsl[0], xsl[1]]
        naux = xo.shape[0]
        if isinstance(dx, tuple):
            # dX_vv = -r X_ov: -sum_m r_pm (m q|r s)
            _, rr, xov = dx
            mid = (xov.reshape(naux, -1).T @ xo.reshape(naux, -1)).reshape(xov.shape[1:] + xo.shape[1:])
            if d_first:
                return -xp.tensordot(rr, mid, axes=([1], [0]))
            # X_pq dX_rs, dX_rs = -sum_m r_rm X_ms: (pq|ms) then r
            mid = xp.moveaxis(mid, (0, 1), (2, 3))
            return -xp.moveaxis(xp.tensordot(mid, rr, axes=([2], [1])), 3, 2)
        if d_first:
            return (dx.reshape(naux, -1).T @ xo.reshape(naux, -1)).reshape(dx.shape[1:] + xo.shape[1:])
        return (xo.reshape(naux, -1).T @ dx.reshape(naux, -1)).reshape(xo.shape[1:] + dx.shape[1:])

    def block(self, name, pat, sl):
        xp = self.xp
        key = (name, pat) if all(x == slice(None) for x in sl) else None
        if key is not None and key in self._cache:
            return self._cache[key]
        c1, c2 = self._pairs(name)
        out = None
        for d_first, c in ((True, c1), (False, c2)):
            h = self._half(d_first, pat, sl)
            if h is not None:
                out = c * h if out is None else out + c * h
        if out is None:
            out = xp.zeros(tuple(len(range(*x.indices(self.no if p == 'o' else self.n - self.no)))
                                 for p, x in zip(pat, sl)))
        if key is not None:
            self._cache[key] = out
        return out

    def half(self, name, lab, sl, df):
        """The half ('dx', name = B + which) of a derivative block on the letters' patterns and slices: explicit
        c sum_Q dX X (or X dX), or (df) its DF alternatives [(c, left, right)]."""
        b, which = name[:2], int(name[2])
        c = self._pairs(b)[which - 1]
        pat = _pattern(lab)
        dpat, dsl = (pat[:2], sl[:2]) if which == 1 else (pat[2:], sl[2:])
        xpat, xsl = (pat[2:], sl[2:]) if which == 1 else (pat[:2], sl[:2])
        bare = self.bare
        xa, xb = (bare._range(ch) for ch in xpat)
        xo = bare.x[:, xa, xb][:, xsl[0], xsl[1]]
        dx = self._dx(dpat, dsl)
        left, right = (dx, xo) if which == 1 else (xo, dx)
        if df:
            return [(c, left, right)]
        naux = xo.shape[0]
        return c * (left.reshape(naux, -1).T @ right.reshape(naux, -1)).reshape(left.shape[1:] + right.shape[1:])

    def vjp_half(self, name, lab, sl, gq, rbar):
        """rbar += d/dr1 of sum(gq * dX-factor) for the half name, gq the gradient of its dX factor
        (naux, ...)."""
        b, which = name[:2], int(name[2])
        c = self._pairs(b)[which - 1]
        pat = _pattern(lab)
        dpat, dsl = (pat[:2], sl[:2]) if which == 1 else (pat[2:], sl[2:])
        self._vjp_dx(dpat, dsl, c * gq, rbar)

    def vjp_half_block(self, name, lab, sl, gbar, rbar):
        """rbar += d/dr1 of sum(gbar * explicit half block)."""
        xp = self.xp
        b, which = name[:2], int(name[2])
        pat = _pattern(lab)
        xpat, xsl = (pat[2:], sl[2:]) if which == 1 else (pat[:2], sl[:2])
        bare = self.bare
        xa, xb = (bare._range(ch) for ch in xpat)
        xo = bare.x[:, xa, xb][:, xsl[0], xsl[1]]
        naux = xo.shape[0]
        g = gbar if which == 1 else xp.moveaxis(gbar, (0, 1), (2, 3))
        gq = (xo.reshape(naux, -1) @ g.reshape(g.shape[0] * g.shape[1], -1).T).reshape((naux,) + g.shape[:2])
        self.vjp_half(name, lab, sl, gq, rbar)

    # ---- adjoint ------------------------------------------------------------------------------------------------
    def vjp_block(self, name, pat, sl, gbar, rbar):
        """rbar += d/dr1 of sum(gbar * block)."""
        xp = self.xp
        c1, c2 = self._pairs(name)
        b = self.bare
        for d_first, c in ((True, c1), (False, c2)):
            dpat, dsl = (pat[:2], sl[:2]) if d_first else (pat[2:], sl[2:])
            if dpat == 'ov':
                continue
            xpat, xsl = (pat[2:], sl[2:]) if d_first else (pat[:2], sl[:2])
            xa, xb = (b._range(ch) for ch in xpat)
            xo = b.x[:, xa, xb][:, xsl[0], xsl[1]]
            naux = xo.shape[0]
            g = gbar if d_first else xp.moveaxis(gbar, (0, 1), (2, 3))
            dshape = g.shape[:2]
            # gradient of the dX block: G[Q, p, q] = c sum_rs g[p, q, r, s] X[Q, r, s]
            gq = c * (xo.reshape(naux, -1) @ g.reshape(dshape[0] * dshape[1], -1).T).reshape((naux,) + dshape)
            self._vjp_dx(dpat, dsl, gq, rbar)

    def _vjp_dx(self, pat, sl, gq, rbar):
        """rbar += d/dr1 of sum(gq * dX[:, pat][sl])."""
        xp = self.xp
        x, no, r = self.bare.x, self.no, self.r
        o, v = slice(0, no), slice(no, self.n)
        if pat == 'vo':
            # dX_ai = sum_c X_ac r_ci - sum_k r_ak X_ki
            xvv = x[:, v, v][:, sl[0], :]
            rbar[:, sl[1]] += xp.einsum('Qac,Qai->ci', xvv, gq, optimize=True)
            rbar[sl[0], :] -= xp.einsum('Qai,Qki->ak', gq, x[:, o, o][:, :, sl[1]], optimize=True)
        elif pat == 'oo':
            # dX_ij = sum_a X_ia r_aj
            rbar[:, sl[1]] += xp.einsum('Qia,Qij->aj', x[:, o, v][:, sl[0], :], gq, optimize=True)
        elif pat == 'vv':
            # dX_ab = -sum_m r_am X_mb
            rbar[sl[0], :] -= xp.einsum('Qab,Qmb->am', gq, x[:, o, v][:, :, sl[1]], optimize=True)

    def vjp_fock(self, fbar, rbar):
        """rbar += d/dr1 of sum(fbar * f'_alpha) (fbar n x n, the beta block's gradient times s added by the
        caller)."""
        xp = self.xp
        x, no, n, s, h = self.bare.x, self.no, self.n, self.s, self.h
        o, v = slice(0, no), slice(no, n)
        tr = xp.einsum('Qkk->Q', x[:, o, o])
        xt = xp.tensordot(tr, x, axes=1)
        big = h.T @ fbar - fbar @ h.T + 2.0 * (xt.T @ fbar - fbar @ xt.T)
        rbar += big[v, o]
        # (1 + s) sum_Q (sum_pq fbar X^Q_pq) dtr_Q, dtr_Q = sum_ka X^Q_ka r_ak
        phi = xp.einsum('pq,Qpq->Q', fbar, x)
        rbar += (1.0 + s) * xp.einsum('Q,Qka->ak', phi, x[:, o, v])
        # -sum_Q sum_pk dX_pk E_pk, E^Q_pk = sum_q fbar_pq X^Q_kq (columns k occupied)
        e = -xp.einsum('pq,Qkq->Qpk', fbar, x[:, o, :], optimize=True)
        self._vjp_dx('oo', (slice(None), slice(None)), e[:, o], rbar)
        self._vjp_dx('vo', (slice(None), slice(None)), e[:, v], rbar)
        # -sum_Q sum_kq dX_kq G_kq, G^Q_kq = sum_p X^Q_pk fbar_pq (rows k occupied; dX_ov = 0)
        g = -xp.einsum('Qpk,pq->Qkq', x[:, :, o], fbar, optimize=True)
        self._vjp_dx('oo', (slice(None), slice(None)), g[:, :, o], rbar)


class CCSDKernel:
    """The CCSD pieces of one dressed Hamiltonian hd (dfbase.hamiltonian.dressed), orbital energies eps (the CC2
    kernel's singles take them) and ground-state doubles t2ab (a, b, i, j), pair-symmetric; s the default spin parity of
    the products (each product may ask for the other one: the kept intermediates do not depend on it)."""

    def __init__(self, hd, eps, no, s, t2ab, comm=None, xp=np, sharing=1):
        (x, y), = hd.pairs['abab']
        if x is not y or hd.parity != 1:
            raise ValueError('CCSDKernel needs the T1-dressed Hamiltonian (one factor for both electrons)')
        self.xp, self.sharing = xp, sharing
        # room for kept intermediates (bytes): on a device fixed now, before the kernel's own arrays are made (their
        # model is taken out of it); on the host taken at the first one (_keep)
        self._room = None if xp is np else ccsd_keep_bytes(no, x.shape[1] - no, x.shape[0], xp, sharing)
        # opt_einsum's backend: its default on the host (the same calls as ever), CuPy's on a device
        self._bk = {} if xp is np else {'backend': 'cupy' if getattr(xp, '__name__', '') == 'cupy' else 'numpy'}
        hd_host, t2ab_host = hd, t2ab
        x, f, t2ab = xp.asarray(x), xp.asarray(hd.f['aa']), xp.asarray(t2ab)
        n = x.shape[1]
        self.no, self.nv, self.naux, self.s = no, n - no, x.shape[0], float(s)
        self.bare = _Bare(x, f, no, xp)
        self._hd, self._eps, self._t2ab, self._cc2 = hd_host, eps, t2ab_host, {}
        self.comm = current_comm() if comm is None else comm
        self.rank, self.size = (0, 1) if self.comm is None else (self.comm.Get_rank(), self.comm.Get_size())
        nv = self.nv
        self.tiles = _tiles(no, no * nv * nv, CC2_MIN_TILES)
        self.t = dict(t_ab=t2ab, t_aa=t2ab - t2ab.transpose(1, 0, 2, 3))
        self.t['t_bb'] = self.t['t_aa']
        self._w, self._c = None, {}
        self.plans = {key: _plan(spec, no, nv) for key, spec in RIGHT.items()}
        # h^ = F - G(X) (the dressed one-electron part)
        o = slice(0, no)
        tr = xp.einsum('Qkk->Q', x[:, o, o])
        self.h = f - 2.0 * xp.tensordot(tr, x, axes=1) + xp.einsum('Qpk,Qkq->pq', x[:, :, o], x[:, o, :],
                                                                            optimize=True)

    # ---- term evaluation ----------------------------------------------------------------------------------------
    def _operand(self, factor, ham, vecs, rows, df=False):
        """(alternatives) [(coef, [arrays], [subscripts])] of one factor with the restricted labels rows
        {label: slice}."""
        xp = self.xp
        kind, name, lab = factor
        sl = tuple(rows.get(c, slice(None)) for c in lab)
        if kind == 'v':
            return [(1.0, [vecs[name][sl]], [lab])]
        if kind == 'xf':
            # a bare factor X[Q, p, q] (lab = Z + pq), the partner of a dX factor in an adjoint
            a, b = (self.bare._range(c) for c in _pattern(lab[1:]))
            return [(1.0, [self.bare.x[:, a, b][(slice(None),) + sl[1:]]], [lab])]
        if kind == 'J':
            # a combined H^ block sum_n c_n (block with letters_n), in the letters lab
            key = ('J', name, lab)
            if key not in self._c:
                acc = None
                for c, letters in name:
                    blk = self.bare.whole(_pattern(letters))
                    y = c * xp.einsum(letters + '->' + lab, blk)
                    acc = y if acc is None else acc + y
                self._c[key] = acc
            return [(1.0, [self._c[key][sl]], [lab])]
        if kind == 'dx':
            if df:
                return [(c, [left, right], [_AUX + lab[:2], _AUX + lab[2:]])
                        for c, left, right in ham['d'].half(name, lab, sl, True)]
            return [(1.0, [ham['d'].half(name, lab, sl, False)], [lab])]
        h = ham['d'] if kind[0] == 'd' else ham['h']
        pat = _pattern(lab)
        if kind[-1] == 'f':
            return [(1.0, [h.fock(name, pat, sl)], [lab])]
        if pat.count('v') >= 3:
            return [(c, [left, right], [_AUX + lab[:2], _AUX + lab[2:]]) for c, left, right in h.pairs(name, pat, sl)]
        return [(1.0, [h.block(name, pat, sl)], [lab])]

    def _term(self, factors, ham, vecs, rows, out):
        """sum over the DF alternatives of the contraction of the factors into the subscripts out."""
        if len(factors) == 2 and factors[0][0] == 'dx' and factors[1][0] == 'v' and factors[1][1].startswith('t_'):
            got = self._coulomb_half(factors, ham, vecs, rows, out)
            if got is not None:
                return got
        alts = [(1.0, [], [])]
        for n, f in enumerate(factors):
            others = [set(g[2]) for m, g in enumerate(factors) if m != n]
            # a derivative half contracts through its DF factors when one factor pair meets one other factor whole
            # (Coulomb-like, or alone); else as an explicit block
            df = f[0] == 'dx' and (not others or any(set(f[2][:2]) <= o or set(f[2][2:]) <= o for o in others))
            alts = [(c * c2, a + a2, s + s2) for c, a, s in alts
                    for c2, a2, s2 in self._operand(f, ham, vecs, rows, df)]
        y = None
        for c, arrays, subs in alts:
            k = int(np.argmin([a.size for a in arrays]))
            arrays[k] = c * arrays[k]
            z = contract(','.join(subs) + '->' + out, *arrays, optimize='auto', memory_limit=DF_CC_MEMORY_LIMIT,
                         **self._bk)
            y = z if y is None else y + z
        return y

    def _coulomb_half(self, factors, ham, vecs, rows, out):
        """A derivative half whose X factor meets T2 whole, c sum_Q dX_pq G_Q.., G = X . T2 made once per amplitude
        set (the G of RI-CC2) and kept; None for other halves."""
        (_, name, lab), (_, tname, tlab) = factors
        which = int(name[2])
        dl, xl = (lab[:2], lab[2:]) if which == 1 else (lab[2:], lab[:2])
        if not set(xl) <= set(tlab):
            return None
        rest, g = self._gcache(xl, tname, tlab, rows)
        (c, left, right), = ham['d'].half(name, lab, tuple(rows.get(ch, slice(None)) for ch in lab), True)
        dx = left if which == 1 else right
        return contract(_AUX + dl + ',' + _AUX + rest + '->' + out, c * dx, g, optimize='auto',
                        memory_limit=DF_CC_MEMORY_LIMIT, **self._bk)

    def _gcache(self, xl, tname, tlab, rows):
        """(letters, G) of G[Q, rest] = sum X[Q, xl] T2[tlab] over the letters xl, on rows, made once and kept."""
        rest = ''.join(c for c in tlab if c not in xl)
        own = tuple(sorted((c, (x.start, x.stop)) for c, x in rows.items() if c in rest))
        key = ('G', _pattern(xl), tname, tlab, xl, own)
        if key not in self._c:
            self._c[key] = self._term([('xf', '', _AUX + xl), ('v', tname, tlab)], dict(h=self.bare), self.t, rows,
                                      _AUX + rest)
        return rest, self._c[key]

    def _forward(self, spec, ham, vecs, rows):
        out = spec['out']
        res = None
        for coef, fs, perms in spec['terms']:
            y = coef * self._term(fs, ham, vecs, rows, out)
            for p, q in perms:
                i, j = out.index(p), out.index(q)
                y = y - y.swapaxes(i, j)
            res = y if res is None else res + y
        return res

    def _adjoint(self, spec, ham, vecs, gbar, wrt, rows_of):
        """{(kind, name): [(subscripts, slices, gradient)]} of sum(gbar * spec) for the factors f with wrt(f);
        rows_of(factor) gives the label restriction {label: slice} under which each gradient is formed."""
        out = spec['out']
        grads = {}
        for coef, fs, perms in spec['terms']:
            g = gbar
            for p, q in perms:
                i, j = out.index(p), out.index(q)
                g = g - g.swapaxes(i, j)
            for n, f in enumerate(fs):
                if not wrt(f):
                    continue
                rows = rows_of(f)
                others = fs[:n] + fs[n + 1:]
                val = coef * self._term(others + [('v', '_g', out)], ham, dict(vecs, _g=g), rows, f[2])
                sl = tuple(rows.get(c, slice(None)) for c in f[2])
                grads.setdefault((f[0], f[1]), []).append((f[2], sl, val))
        return grads

    # ---- grouped R2 terms ---------------------------------------------------------------------------------------
    def _cgroup(self, key, n, rows):
        """C of group n of plan key restricted to rows (on its letters), made once and kept."""
        g = self.plans[key]['groups'][n]
        own = tuple(sorted((c, (x.start, x.stop)) for c, x in rows.items() if c in g['cl']))
        ck = (key, n, own)
        if ck in self._c:
            return self._c[ck]
        ham = dict(h=self.bare)
        c = None
        for coef, fs in g['members']:
            y = coef * self._term(fs, ham, self.t, rows, g['cl'])
            c = y if c is None else c + y
        # kept while they fit the room (on the host the memory this rank had free at the first one, Solvers.rows.
        # host_budget_gb: what the job has free, less the reserve; on a device set when the kernel was made), else
        # formed again in each product (the same bits)
        if self._room is None:
            self._room = self._keep_bytes()
        if c.nbytes <= self._room:
            self._c[ck] = c
            self._room -= c.nbytes
        return c

    def _planned(self, key, ham, vecs, rows):
        """The right-hand row key on rows: the groups' C (x) r plus the direct terms."""
        plan = self.plans[key]
        out = plan['out']
        res = self._forward(plan['direct'], ham, vecs, rows) if plan['direct']['terms'] else None
        for n, g in enumerate(plan['groups']):
            r = vecs[g['r']][tuple(rows.get(c, slice(None)) for c in g['rl'])]
            y = contract(g['cl'] + ',' + g['rl'] + '->' + out, self._cgroup(key, n, rows), r, optimize='auto',
                         memory_limit=DF_CC_MEMORY_LIMIT, **self._bk)
            for p, q in g['perms']:
                i, j = out.index(p), out.index(q)
                y = y - y.swapaxes(i, j)
            res = y if res is None else res + y
        return res

    def _planned_slots(self, key, ham, vecs, gbar, k0, k1, got, block=None):
        """got[slot] += gradient rows k0:k1 (third index) of sum(gbar * row key) wrt the R2 slots; block = (o_S, v_S):
        only its leading o_S occupied and v_S virtual indices."""
        plan = self.plans[key]
        out = plan['out']

        def rows_of(lab):
            rows = {lab[2]: slice(k0, k1)}
            if block is not None:
                rows.update({lab[0]: slice(0, block[1]), lab[1]: slice(0, block[1]), lab[3]: slice(0, block[0])})
            return rows
        gr = self._adjoint(plan['direct'], ham, vecs, gbar, lambda f: f[0] == 'v' and f[1].startswith('r_'),
                           lambda f: rows_of(f[2]))
        for (_, name), items in gr.items():
            for _, _, val in items:
                got[name] = val if name not in got else got[name] + val
        for n, g in enumerate(plan['groups']):
            if not g['r'].startswith('r_'):
                continue
            rows = rows_of(g['rl'])
            gg = gbar
            for p, q in g['perms']:
                i, j = out.index(p), out.index(q)
                gg = gg - gg.swapaxes(i, j)
            gg = gg[tuple(rows.get(c, slice(None)) for c in out)]
            val = contract(g['cl'] + ',' + out + '->' + g['rl'], self._cgroup(key, n, rows), gg, optimize='auto',
                           memory_limit=DF_CC_MEMORY_LIMIT, **self._bk)
            name = g['r']
            got[name] = val if name not in got else got[name] + val

    def _r1_adjoint(self, key, ham, vecs, gbar, rows, rbar, fbar, s):
        """rbar += d/dr1 of sum(gbar * row key) over the output rows `rows` from its dH terms (derivative halves,
        r1 slots), fbar += the gradient of the dH Fock matrix (alpha; the beta block's times s)."""
        plan, der = self.plans[key], ham['d']
        out = plan['out']
        for coef, fs, perms in plan['direct']['terms']:
            g = gbar
            for p, q in perms:
                i, j = out.index(p), out.index(q)
                g = g - g.swapaxes(i, j)
            gv = dict(vecs, _g=g)
            for n, f in enumerate(fs):
                kind, name, lab = f
                if kind not in ('dx', 'df') and not (kind == 'v' and name in ('r1', 'r1s')):
                    continue
                others = fs[:n] + fs[n + 1:]
                sl = tuple(rows.get(c, slice(None)) for c in lab)
                grad = others + [('v', '_g', out)]
                if kind == 'dx':
                    which = int(name[2])
                    dl, xl = (lab[:2], lab[2:]) if which == 1 else (lab[2:], lab[:2])
                    if (len(others) == 1 and others[0][0] == 'v' and others[0][1].startswith('t_')
                            and set(xl) <= set(others[0][2])):
                        rest, gt = self._gcache(xl, others[0][1], others[0][2], rows)
                        gq = coef * contract(_AUX + rest + ',' + out + '->' + _AUX + dl, gt,
                                             g[tuple(rows.get(c, slice(None)) for c in out)], optimize='auto',
                                             memory_limit=DF_CC_MEMORY_LIMIT, **self._bk)
                        der.vjp_half(name, lab, sl, gq, rbar)
                    elif not others or any(set(dl) <= set(o[2]) or set(xl) <= set(o[2]) for o in others):
                        gq = coef * self._term(grad + [('xf', '', _AUX + xl)], ham, gv, rows, _AUX + dl)
                        der.vjp_half(name, lab, sl, gq, rbar)
                    else:
                        der.vjp_half_block(name, lab, sl, coef * self._term(grad, ham, gv, rows, lab), rbar)
                elif kind == 'df':
                    a, b = (self.bare._range(c) for c in _pattern(lab))
                    val = coef * self._term(grad, ham, gv, rows, lab)
                    fbar[a, b][sl] += val if name == 'a' else s * val
                else:
                    val = coef * self._term(grad, ham, gv, rows, lab)
                    rbar[sl] += val if name == 'r1' else s * val
        for n, gr in enumerate(plan['groups']):
            if gr['r'] not in ('r1', 'r1s'):
                continue
            gg = gbar
            for p, q in gr['perms']:
                i, j = out.index(p), out.index(q)
                gg = gg - gg.swapaxes(i, j)
            gg = gg[tuple(rows.get(c, slice(None)) for c in out)]
            val = contract(gr['cl'] + ',' + out + '->' + gr['rl'], self._cgroup(key, n, rows), gg, optimize='auto',
                           memory_limit=DF_CC_MEMORY_LIMIT, **self._bk)
            rbar += val if gr['r'] == 'r1' else s * val

    # ---- ladders ------------------------------------------------------------------------------------------------
    def _ladder_tiles(self):
        nv = self.nv
        return _tiles(nv, nv * nv * nv, CC2_MIN_TILES)

    def ladder(self, x, side='right', space=None):
        """sum_cd (ac|bd)^ x(c,d,i,j) (right) or sum_ab (ac|bd)^ x(a,b,i,j) -> (c,d,i,j) (left: the same with X_vv
        transposed), x (v, v, o, o). In pair form: with x+-(c,d) = (x(c,d) +- x(d,c)) / 2, y+-(a,b) = (y(a,b) +-
        y(b,a)) / 2 = sum_{c <= d} [(ac|bd) +- (ad|bc)] x+-(c,d) (the c = d term halved) for a <= b, formed per tile of
        virtual rows a (pairs a <= b of a tile are one range of the packed pair index) and gathered."""
        nv, no, naux, xp = self.nv, self.no, self.naux, self.xp
        xvv = self.bare.x[:, no:, no:]
        if side == 'left':
            xvv = xp.ascontiguousarray(xvv.transpose(0, 2, 1))
        iu, iu1 = self._indices(nv), self._indices(nv, 1)
        if space is not None and tuple(space) != (no, nv):
            return self._ladder_block(x, xvv, int(space[0]), int(space[1]), iu, iu1)
        xsym = 0.5 * (x + x.transpose(1, 0, 2, 3))
        xm = 0.5 * (x - x.transpose(1, 0, 2, 3))
        xpw = xsym[iu].reshape(-1, no * no)
        xpw[self._diagonal(nv)] *= 0.5
        xmw = xm[iu1].reshape(-1, no * no)
        del xsym, xm
        npair = nv * (nv + 1) // 2
        start = [a * nv - a * (a - 1) // 2 for a in range(nv + 1)]
        tiles = self._ladder_tiles()
        yp, ym = xp.zeros((npair, no * no)), xp.zeros((npair, no * no))
        for t, (a0, a1) in enumerate(tiles):
            if t % self.size != self.rank:
                continue
            for a in range(a0, a1):
                left = xvv[:, a, :]                                              # [Q, c]
                bblk = max(1, min(nv, DF_CC_BLOCK_ELEMENTS // (nv * nv)))
                for b0 in range(a, nv, bblk):
                    b1 = min(b0 + bblk, nv)
                    right = xvv[:, b0:b1, :].reshape(naux, -1)
                    k = (left.T @ right).reshape(nv, b1 - b0, nv).transpose(1, 0, 2)   # [b, c, d] = (ac|bd)
                    vp = k[:, iu[0], iu[1]] + k[:, iu[1], iu[0]]
                    vm = k[:, iu1[0], iu1[1]] - k[:, iu1[1], iu1[0]]
                    p0 = start[a] + b0 - a
                    yp[p0:p0 + b1 - b0] = vp @ xpw
                    ym[p0:p0 + b1 - b0] = vm @ xmw
        ranges = [[(start[tiles[t][0]], start[tiles[t][1]]) for t in range(r, len(tiles), self.size)]
                  for r in range(self.size)]
        yp, ym = self._gather(yp, ranges), self._gather(ym, ranges)
        y = xp.empty((nv, nv, no * no))
        y[iu] = yp + ym
        off = self._diagonal(nv, False)
        y[iu[1][off], iu[0][off]] = yp[off] - ym[off]
        return y.reshape(nv, nv, no, no)

    def _ladder_block(self, x, xvv, os_, vs, iu, iu1):
        """The pair-form ladder on the output rows a <= b < v_S, i, j < o_S (x whole on its virtual indices)."""
        nv, naux, xp = self.nv, self.naux, self.xp
        x = x[:, :, :os_, :os_]
        xsym = 0.5 * (x + x.transpose(1, 0, 2, 3))
        xm = 0.5 * (x - x.transpose(1, 0, 2, 3))
        xpw = xsym[iu].reshape(-1, os_ * os_)
        xpw[self._diagonal(nv)] *= 0.5
        xmw = xm[iu1].reshape(-1, os_ * os_)
        del xsym, xm
        ju = self._indices(vs)
        start = [a * vs - a * (a - 1) // 2 for a in range(vs + 1)]
        tiles = _tiles(vs, vs * nv * nv, CC2_MIN_TILES)
        npair = start[vs]
        yp, ym = xp.zeros((npair, os_ * os_)), xp.zeros((npair, os_ * os_))
        for t, (a0, a1) in enumerate(tiles):
            if t % self.size != self.rank:
                continue
            for a in range(a0, a1):
                left = xvv[:, a, :]
                bblk = max(1, min(vs, DF_CC_BLOCK_ELEMENTS // (nv * nv)))
                for b0 in range(a, vs, bblk):
                    b1 = min(b0 + bblk, vs)
                    right = xvv[:, b0:b1, :].reshape(naux, -1)
                    k = (left.T @ right).reshape(nv, b1 - b0, nv).transpose(1, 0, 2)
                    p0 = start[a] + b0 - a
                    yp[p0:p0 + b1 - b0] = (k[:, iu[0], iu[1]] + k[:, iu[1], iu[0]]) @ xpw
                    ym[p0:p0 + b1 - b0] = (k[:, iu1[0], iu1[1]] - k[:, iu1[1], iu1[0]]) @ xmw
        ranges = [[(start[tiles[t][0]], start[tiles[t][1]]) for t in range(r, len(tiles), self.size)]
                  for r in range(self.size)]
        yp, ym = self._gather(yp, ranges), self._gather(ym, ranges)
        y = xp.empty((vs, vs, os_ * os_))
        y[ju] = yp + ym
        off = self._diagonal(vs, False)
        y[ju[1][off], ju[0][off]] = yp[off] - ym[off]
        return y.reshape(vs, vs, os_, os_)

    def _ranges(self, tiles):
        return [[tiles[t] for t in range(r, len(tiles), self.size)] for r in range(self.size)]

    def _gather(self, a, ranges):
        """allgather_ranges of a (the rows of `ranges[r]` from rank r), through the host on a device."""
        if self.size == 1:
            return a
        return self.xp.asarray(allgather_ranges(to_host(a), ranges, self.comm))

    def _indices(self, n, k=0):
        """np.triu_indices(n, k) in this kernel's array module."""
        return tuple(self.xp.asarray(i) for i in np.triu_indices(n, k))

    def _diagonal(self, n, equal=True):
        """The mask of the pairs a = b (equal) or a < b among np.triu_indices(n), made on the host and given in this
        kernel's array module."""
        iu = np.triu_indices(n)
        return self.xp.asarray(iu[0] == iu[1] if equal else iu[0] != iu[1])

    def release_kept(self):
        """Drop the intermediates kept for the groups of terms (the next product makes them again, the same bits) and
        give their bytes back to the room; the H^ blocks, the X.T2 contractions and W stay."""
        for key in [k for k in self._c if k[0] in self.plans]:
            nbytes = self._c.pop(key).nbytes
            if self._room is not None:
                self._room += nbytes

    def _keep_bytes(self):
        """Bytes the kept intermediates may take on the host: what the job has free less the reserve
        (Solvers.rows.host_budget_gb); a device kernel's room is set when it is made (dfbase.device.ccsd_keep_bytes)."""
        return host_budget_gb() * 1e9

    def _wint(self):
        """W(m,b,i,j) = sum_cd (mc|bd)^ t(c,d,i,j), once per amplitude set, over tiles of m."""
        xp = self.xp
        if self._w is None:
            no, nv, naux = self.no, self.nv, self.naux
            x = self.bare.x
            tf = self.t['t_ab'].reshape(nv * nv, no * no)
            w = xp.empty((no, nv, no, no))
            tiles = _tiles(no, nv * nv * nv, CC2_MIN_TILES)
            for t, (m0, m1) in enumerate(tiles):
                if t % self.size != self.rank:
                    continue
                left = x[:, m0:m1, no:].reshape(naux, -1)
                right = x[:, no:, no:].reshape(naux, -1)
                k = (left.T @ right).reshape(m1 - m0, nv, nv, nv).transpose(0, 2, 1, 3)     # [m, b, c, d]
                w[m0:m1] = (k.reshape((m1 - m0) * nv, nv * nv) @ tf).reshape(m1 - m0, nv, no, no)
            self._w = self._gather(w, self._ranges(tiles))
        return self._w

    def _dladder(self, r, k0, k1, want_aa, s, os_=None, vs=None):
        """dH ladder rows i in [k0, k1): abab -sum_m r_am W(m,b,i,j) - s sum_m r_bm W(m,a,j,i); aaaa with
        W_aa(m,b,i,j) = W(m,b,i,j) - W(m,b,j,i): -sum_m r_am W_aa(m,b,i,j) + sum_m r_bm W_aa(m,a,i,j)."""
        xp = self.xp
        w = self._wint()
        if os_ is not None and (os_, vs) != (self.no, self.nv):
            r, w = r[:vs], w[:, :vs, :os_, :os_]
        ab = -xp.einsum('am,mbij->abij', r, w[:, :, k0:k1], optimize=True)
        ab -= s * xp.einsum('bm,maji->abij', r, w[:, :, :, k0:k1], optimize=True)
        if not want_aa:
            return ab, None
        waa = w[:, :, k0:k1] - w[:, :, :, k0:k1].transpose(0, 1, 3, 2)
        aa = -xp.einsum('am,mbij->abij', r, waa, optimize=True)
        aa = aa - aa.transpose(1, 0, 2, 3)
        return ab, aa

    def _dladder_vjp(self, gab, gaa, k0, k1, s):
        """d/dr1 of sum(gab * abab + gaa * aaaa) of _dladder over the rows k0:k1 (gab, gaa those rows)."""
        xp = self.xp
        w = self._wint()
        rbar = -xp.einsum('abij,mbij->am', gab, w[:, :, k0:k1], optimize=True)
        rbar -= s * xp.einsum('baij,mbji->am', gab, w[:, :, :, k0:k1], optimize=True)
        if gaa is not None:
            waa = w[:, :, k0:k1] - w[:, :, :, k0:k1].transpose(0, 1, 3, 2)
            g = gaa - gaa.transpose(1, 0, 2, 3)
            rbar -= xp.einsum('abij,mbij->am', g, waa, optimize=True)
        return rbar

    # ---- products -----------------------------------------------------------------------------------------------
    def _vectors(self, r2, s, r1=None):
        v = dict(self.t)
        if r1 is not None:
            v.update(r1=r1, r1s=s * r1)
        if r2 is not None:
            v.update(r_aa=r2[0], r_ab=r2[1], r_bb=s * r2[0])
        return v

    def _parity(self, s):
        return self.s if s is None else float(s)

    def cc2(self, s=None):
        """The RI-CC2 kernel (cc2.kernel.CC2Fold) of the same amplitudes at parity s: the singles rows of dH (A_11), the
        ground-state singles residual and the energy, made once per parity."""
        s = self._parity(s)
        if s not in self._cc2:
            self._cc2[s] = CC2Fold(self._hd, self._eps, self.no, s, self._t2ab, self.comm, xp=self.xp)
        return self._cc2[s]

    def _rows(self, compute, width, tiles=None):
        """[rows (n, ...)] of compute(k0, k1) -> [arrays (k1 - k0, ...)] over this rank's tiles (default the occupied
        tiles; n the rows they cover), gathered."""
        xp = self.xp
        tiles = self.tiles if tiles is None else tiles
        n = tiles[-1][1]
        outs = None
        for t, (k0, k1) in enumerate(tiles):
            if t % self.size != self.rank:
                continue
            parts = compute(k0, k1)
            if outs is None:
                outs = [xp.zeros((n,) + p.shape[1:]) for p in parts]
            for o, p in zip(outs, parts):
                o[k0:k1] = p
        if outs is None:
            outs = [xp.zeros((n,) + w) for w in width]
        return [self._gather(o, self._ranges(tiles)) for o in outs]

    def _space(self, space):
        """(o_S, v_S, doubles tiles, restriction of the output labels) of an output range; None or the whole space:
        the whole doubles, no restriction beyond the tiles (the full call's bits)."""
        os_, vs = (self.no, self.nv) if space is None else (int(space[0]), int(space[1]))
        if not (0 < os_ <= self.no and 0 < vs <= self.nv):
            raise ValueError(f'space {space!r} must be (o_S, v_S) with 0 < o_S <= {self.no}, 0 < v_S <= {self.nv}')
        if (os_, vs) == (self.no, self.nv):
            return os_, vs, self.tiles, {}
        tiles = _tiles(os_, os_ * vs * vs, CC2_MIN_TILES)
        return os_, vs, tiles, dict(j=slice(0, os_), a=slice(0, vs), b=slice(0, vs))

    def ground(self, space=None):
        """(Omega_1 (vir, occ), Omega_2 abab (a, b, i, j), E) at the dressed Hamiltonian and t2ab: the CCSD residual
        and the energy <0|H^ + [H^, T2]|0> (the reference energy included). space = (o_S, v_S): Omega_2 only on the
        leading o_S occupied and v_S virtual orbitals, (v_S, v_S, o_S, o_S); Omega_1 and E whole."""
        os_, vs, tiles, fixed = self._space(space)
        ham, vecs = dict(h=self.bare), dict(self.t)

        def compute(k0, k1):
            y = self._forward(GROUND['ab'], ham, vecs, dict(fixed, i=slice(k0, k1)))
            return [y.transpose(2, 0, 1, 3)]
        ab, = self._rows(compute, [(vs, vs, os_)], tiles)
        omega2 = ab.transpose(1, 2, 0, 3) + self.ladder(self.t['t_ab'], space=(os_, vs))
        omega1, e = self.cc2().ground()
        return omega1, to_host(omega2), e

    def right(self, r1, r2, s=None, space=None):
        """A (r1, r2) at parity s (default the kernel's): (y1, [y2 aaaa, y2 abab]) of the CCSD-form rows. A singlet's
        r2 must be singlet-coupled, r2_aaaa = r2_abab - r2_abab^(ab) (only the abab rows are formed). space = (o_S, v_S):
        the doubles rows only on the leading o_S occupied and v_S virtual orbitals, (v_S, v_S, o_S, o_S) (r1, r2 whole;
        the singles rows whole)."""
        nv, s, xp = self.nv, self._parity(s), self.xp
        trip = s < 0
        os_, vs, tiles, fixed = self._space(space)
        # the vectors where the kernel runs (the same objects on the host); r1 on the host for the CC2 singles
        r1d, r2 = xp.asarray(r1), [xp.asarray(x) for x in r2]
        der = _Derivative(self.bare, self.h, r1d, s)
        ham, vecs = dict(h=self.bare, d=der), self._vectors(r2, s, r1d)
        one, = self._rows(lambda k0, k1: [self._planned('1', ham, vecs, dict(i=slice(k0, k1))).T], [(nv,)])

        # collective: made here by every rank, one that holds no occupied tile too
        self._wint()

        def compute(k0, k1):
            rows = dict(fixed, i=slice(k0, k1))
            ab = self._planned('ab', ham, vecs, rows)
            dab, daa = self._dladder(r1d, k0, k1, trip, s, os_, vs)
            out = [(ab + dab).transpose(2, 0, 1, 3)]
            if trip:
                out.append((self._planned('aa', ham, vecs, rows) + daa).transpose(2, 0, 1, 3))
            return out
        parts = self._rows(compute, [(vs, vs, os_)] * (2 if trip else 1), tiles)
        y1 = to_host(one.T) + self.cc2(s).a11(r1)
        ab = parts[0].transpose(1, 2, 0, 3) + self.ladder(r2[1], space=(os_, vs))
        if trip:
            aa = parts[1].transpose(1, 2, 0, 3) + self.ladder(r2[0], space=(os_, vs))
        else:
            aa = ab - ab.transpose(1, 0, 2, 3)
        return y1, [to_host(aa), to_host(ab)]

    def left(self, l1, l2, s=None, space=None):
        """L A at parity s (default the kernel's): (y1, [y2 aaaa, y2 abab]) of the CCSD-form rows, the spin-adapted
        representative of the gradient in <L|X>. space = (o_S, v_S): the doubles
        columns only on the leading o_S occupied and v_S virtual orbitals, (v_S, v_S, o_S, o_S) (l1, l2 whole; the
        singles whole)."""
        xp = self.xp
        nv, no, s = self.nv, self.no, self._parity(s)
        os_, vs, tiles, fixed = self._space(space)
        block = (os_, vs) if fixed else None
        trip = s < 0
        der = _Derivative(self.bare, self.h, xp.zeros((nv, no)), s)
        ham, vecs = dict(h=self.bare, d=der), self._vectors([xp.zeros((nv, nv, no, no))] * 2, s)
        # the vectors where the kernel runs (the same objects on the host); l1 on the host for the CC2 singles
        l2 = [xp.asarray(x) for x in l2]
        g1 = 2.0 * xp.asarray(l1)
        gab = l2[1] if trip else l2[0] + l2[1]
        gaa = 0.5 * l2[0] if trip else None
        gbar = {'1': g1, 'ab': gab, 'aa': gaa}
        keys = ['1', 'ab'] + (['aa'] if trip else [])

        # collective: made here by every rank, one that holds no occupied tile too
        self._wint()

        def compute(k0, k1):
            got = {}
            for key in keys:
                self._planned_slots(key, ham, vecs, gbar[key], k0, k1, got, block)
            return [xp.moveaxis(got[nm], 2, 0) if nm in got else xp.zeros((k1 - k0, vs, vs, os_))
                    for nm in ('r_aa', 'r_ab', 'r_bb')]
        raa, rab, rbb = self._rows(compute, [(vs, vs, os_)] * 3, tiles)
        g2aa = xp.moveaxis(raa, 0, 2) + s * xp.moveaxis(rbb, 0, 2)
        g2ab = xp.moveaxis(rab, 0, 2) + self.ladder(gab, 'left', space=(os_, vs))
        if trip:
            g2aa = g2aa + self.ladder(gaa, 'left', space=(os_, vs))
        # gradient of r1: A_11 on the left, the dH terms summed over tiles in tile order
        parts = []
        n = no + nv
        for t, (k0, k1) in enumerate(self.tiles):
            if t % self.size != self.rank:
                continue
            rbar, fbar = xp.zeros((nv, no)), xp.zeros((n, n))
            rows = dict(i=slice(k0, k1))
            for key in keys[1:]:
                self._r1_adjoint(key, ham, vecs, gbar[key], rows, rbar, fbar, s)
            der.vjp_fock(fbar, rbar)
            rbar += self._dladder_vjp(gab[:, :, k0:k1], gaa[:, :, k0:k1] if trip else None, k0, k1, s)
            parts.append((t, to_host(rbar)))
        g1r = ordered_sum(parts, self.comm, shape=(nv, no), onto=np.zeros((nv, no)))
        y1 = 0.5 * g1r + self.cc2(s).a11_left(l1)
        # the spin-adapted representative of the gradient in <L|X>
        if trip:
            y2aa = 0.5 * (g2aa - g2aa.transpose(1, 0, 2, 3) - g2aa.transpose(0, 1, 3, 2) + g2aa.transpose(1, 0, 3, 2))
            y2ab = 0.5 * (g2ab + s * g2ab.transpose(1, 0, 3, 2))
        else:
            g = g2ab + g2aa - g2aa.transpose(1, 0, 2, 3)
            g = 0.5 * (g + g.transpose(1, 0, 3, 2))
            y2ab = (2.0 * g + g.transpose(1, 0, 2, 3)) / 3.0
            y2aa = y2ab - y2ab.transpose(1, 0, 2, 3)
        return y1, [to_host(y2aa), to_host(y2ab)]
