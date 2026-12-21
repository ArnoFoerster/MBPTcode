"""The CC3 Lagrangian in spin orbitals, explicit, with its reverse pass: the dense oracle of the CC3 forces
(src.gradients.cc3). A reference, not a production path: whole triples arrays, small molecules only (formaldehyde
cc-pVDZ is about the largest), the reverse pass through the reference tape cc3.oracle_tape.

One scalar carries every CC3 derivative:

    S(t; f, B) = energy_weight E_c(t; f, B) + w . Omega(t; f, B),

t = (t1, t2, t3) the CC3 amplitudes, w the same blocks of multipliers, f the active Fock matrix (n x n, or a pair
(f_alpha, f_beta)) and B[Q, p, q] the active MO DF factors (symmetric in p, q). `reverse` returns dS/dt, dS/df and
dS/dB at fixed w, through the reverse-mode tape of oracle_tape. Real or complex alike, never conjugated, so a complex
step t + i h R through `reverse` gives the derivative of the reverse pass along R (the excited-state Lagrangian
<L| A(t) |R>), for singlet and triplet R alike.

Layout (`Layout`). Spin orbitals ordered [occupied alpha, occupied beta, virtual alpha, virtual beta]. Singles
t1[a, i] (2 nv, 2 no) and doubles t2[a, b, i, j] (2 nv, 2 nv, 2 no, 2 no) are dense spin-orbital arrays,
antisymmetric, zero on spin-changing blocks. Triples t3[a, b, c, i, j, k] are stored as four spin blocks
'aaa', 'aab', 'abb', 'bbb' (the beta indices last in both the virtual and the occupied triple), each (nv^3, no^3),
antisymmetric within equal spins; any spin pattern is a signed transpose of one of them (`triples_pattern`). The
metric w . Omega is the plain sum over every stored element (`Amplitudes.dot`).

The Hamiltonian, as in RI-CC2 (gradients.cc2): h = f - G[B] the bare one-body part (so the DF Fock matrix of the reference is
f itself), T1 by dressing, B^ = (1 - T) B (1 + T), h^ = (1 - T) h (1 + T), F^ = h^ + sum_k <pk||qk>^, and
<pq||rs>^ = sum_Q B^_Q,pr B^_Q,qs - B^_Q,ps B^_Q,qr. The CC3 equations (Koch, Christiansen, Jorgensen, Sanchez de
Meras, Helgaker, JCP 106, 1808 (1997)):

    Omega_1 = <mu_1| H^ + [H^, T2] + [H^, T3] |0>,
    Omega_2 = <mu_2| H^ + [H^, T2] + 1/2 [[H^, T2], T2] + [H^, T3] |0>,
    Omega_3 = <mu_3| [f, T3] + [H^, T2] |0>          (the bare f),
    E_c     = sum f_ia t_ai + 1/2 <ij||ab> t_ai t_bj + 1/4 <ij||ab> t_abij.

Singles and doubles are the CCSD equations of the dressed Hamiltonian (Stanton and Gauss, JCP 94, 4334 (1991), with
T1 = 0) plus the T3 terms

    Omega_ai   += 1/4 sum <mn||ef> t_imn^aef,
    Omega_abij += sum F^_kc t_ijk^abc + 1/2 P(ab) sum <bk||cd>^ t_ijk^acd - 1/2 P(ij) sum <kl||jc>^ t_ikl^abc,

and the triples source is P(a/bc) P(k/ij) sum_d <bc||dk>^ t_ij^ad - P(c/ab) P(i/jk) sum_l <lc||jk>^ t_il^ab. They equal the singles
and doubles of CCSDT and the [f, T3] + [H^, T2] part of its triples (tests/test_cc3_lagrangian.py, against the
generated CCSDT equations of CC.ccsdt.ground.amplitudes).

ee-cc3 vectors map in by `from_ee_right` (r1, r2 = (r2aa, r2ab) of spin-flip parity s: r1b = s r1, r2bb = s r2aa) or
`from_closed_shell` (a singlet ground state t1, t2ab).
"""
import itertools

import numpy as np

from src.SingleReference.CC.cc3 import oracle_tape as tp
from src.SingleReference.CC.cc3.oracle_tape import add, assemble, contract, contract_sum, getitem, lincomb, scale, transpose

TRIPLES = ('aaa', 'aab', 'abb', 'bbb')
# the spin pattern (0 alpha, 1 beta) of each stored triples block, the same for the virtual and the occupied triple
BLOCK_SPINS = {'aaa': (0, 0, 0), 'aab': (0, 0, 1), 'abb': (0, 1, 1), 'bbb': (1, 1, 1)}
# P(a/bc) and P(k/ij) as (axis permutation, sign) of a triple
_P_A_BC = (((0, 1, 2), 1.0), ((1, 0, 2), -1.0), ((2, 1, 0), -1.0))
_P_K_IJ = (((0, 1, 2), 1.0), ((2, 1, 0), -1.0), ((0, 2, 1), -1.0))
# P(c/ab) and P(i/jk)
_P_C_AB = (((0, 1, 2), 1.0), ((2, 1, 0), -1.0), ((0, 2, 1), -1.0))
_P_I_JK = (((0, 1, 2), 1.0), ((1, 0, 2), -1.0), ((2, 1, 0), -1.0))


class Layout:
    """Spin-orbital index ranges of no occupied and nv virtual active spatial orbitals."""

    def __init__(self, no, nv):
        self.no, self.nv, self.n = no, nv, no + nv
        self.n2 = 2 * self.n
        self.o, self.v = slice(0, 2 * no), slice(2 * no, self.n2)
        # spin slices inside the occupied (os) and the virtual (vs) block
        self.os = (slice(0, no), slice(no, 2 * no))
        self.vs = (slice(0, nv), slice(nv, 2 * nv))
        occ, vir = np.arange(no), np.arange(no, self.n)
        self.spatial = np.concatenate([occ, occ, vir, vir])
        self.spin = np.concatenate([np.zeros(no, int), np.ones(no, int), np.zeros(nv, int), np.ones(nv, int)])
        self.same = (self.spin[:, None] == self.spin[None, :]).astype(float)
        sv, so = self.spin[self.v], self.spin[self.o]
        self.mask1 = (sv[:, None] == so[None, :]).astype(float)
        self.mask2 = ((sv[:, None, None, None] + sv[None, :, None, None])
                      == (so[None, None, :, None] + so[None, None, None, :])).astype(float)


class Amplitudes:
    """CC3 amplitudes, multipliers or vectors: t1, t2 dense spin-orbital and t3 a dict of the four triples blocks
    (module docstring)."""

    def __init__(self, t1, t2, t3):
        self.t1, self.t2, self.t3 = t1, t2, dict(t3)

    def blocks(self):
        return [self.t1, self.t2] + [self.t3[k] for k in TRIPLES]

    @classmethod
    def from_list(cls, xs):
        return cls(xs[0], xs[1], dict(zip(TRIPLES, xs[2:])))

    def map(self, fn, other=None):
        if other is None:
            return Amplitudes.from_list([fn(x) for x in self.blocks()])
        return Amplitudes.from_list([fn(x, y) for x, y in zip(self.blocks(), other.blocks())])

    def __add__(self, other):
        return self.map(lambda x, y: x + y, other)

    def __sub__(self, other):
        return self.map(lambda x, y: x - y, other)

    def scale(self, c):
        return self.map(lambda x: c * x)

    def dot(self, other):
        """The plain sum over every stored element (no conjugation)."""
        return sum(np.sum(x * y) for x, y in zip(self.blocks(), other.blocks()))

    def ravel(self):
        return np.concatenate([x.ravel() for x in self.blocks()])

    def like(self, vec):
        out, k = [], 0
        for x in self.blocks():
            out.append(vec[k:k + x.size].reshape(x.shape))
            k += x.size
        return Amplitudes.from_list(out)

    def sd(self):
        """The same amplitudes with the triples set to zero."""
        return Amplitudes(self.t1, self.t2, {k: np.zeros_like(x) for k, x in self.t3.items()})

    @property
    def real(self):
        return self.map(np.real)

    @property
    def imag(self):
        return self.map(np.imag)

    def project(self, lay):
        """Restricted to the stored manifold (spin-conserving, antisymmetric): a derivative with respect to every
        stored element becomes the derivative along that manifold."""
        t2 = 0.5 * (self.t2 - self.t2.transpose(0, 1, 3, 2))
        t2 = 0.5 * (t2 - t2.transpose(1, 0, 2, 3))
        t3 = {k: antisymmetrize_block(k, x) for k, x in self.t3.items()}
        return Amplitudes(self.t1 * lay.mask1, t2 * lay.mask2, t3)


def _antisym(x, axes):
    """The antisymmetric part of x in the listed axes (2 or 3 of them)."""
    out = np.zeros_like(x)
    perms = list(itertools.permutations(range(len(axes))))
    for p in perms:
        sign = np.linalg.det(np.eye(len(axes))[list(p)])
        full = list(range(x.ndim))
        for q, a in enumerate(axes):
            full[a] = axes[p[q]]
        out += sign * x.transpose(full)
    return out / len(perms)


def antisymmetrize_block(key, x):
    """A triples block projected on its antisymmetric part (within equal spins)."""
    groups = {'aaa': ((0, 1, 2), (3, 4, 5)), 'aab': ((0, 1), (3, 4)), 'abb': ((1, 2), (4, 5)),
              'bbb': ((0, 1, 2), (3, 4, 5))}[key]
    for axes in groups:
        x = _antisym(x, axes)
    return x


def zeros(no, nv, dtype=float):
    return Amplitudes(np.zeros((2 * nv, 2 * no), dtype), np.zeros((2 * nv, 2 * nv, 2 * no, 2 * no), dtype),
                      {k: np.zeros((nv,) * 3 + (no,) * 3, dtype) for k in TRIPLES})


def dense_doubles(t2aa, t2ab, t2bb, lay):
    """The dense spin-orbital doubles of the spin blocks t2aa, t2ab, t2bb ([a, b, i, j]; t2ab: a, i alpha, b, j
    beta)."""
    A, B = lay.vs
    I, J = lay.os
    nv, no = lay.nv, lay.no
    t = np.zeros((2 * nv, 2 * nv, 2 * no, 2 * no), np.result_type(t2aa, t2ab, t2bb))
    t[A, A, I, I] = t2aa
    t[B, B, J, J] = t2bb
    t[A, B, I, J] = t2ab
    t[B, A, J, I] = t2ab.transpose(1, 0, 3, 2)
    t[A, B, J, I] = -t2ab.transpose(0, 1, 3, 2)
    t[B, A, I, J] = -t2ab.transpose(1, 0, 2, 3)
    return t


def from_blocks(t1a, t1b, t2aa, t2ab, t2bb, lay):
    """Amplitudes (triples zero) of spin blocks: t1a, t1b (v, o) and t2aa, t2ab, t2bb (v, v, o, o)."""
    t1 = np.zeros((2 * lay.nv, 2 * lay.no), np.result_type(t1a, t1b))
    t1[lay.vs[0], lay.os[0]] = t1a
    t1[lay.vs[1], lay.os[1]] = t1b
    t3 = {k: np.zeros((lay.nv,) * 3 + (lay.no,) * 3, t1.dtype) for k in TRIPLES}
    return Amplitudes(t1, dense_doubles(t2aa, t2ab, t2bb, lay), t3)


def from_closed_shell(t1, t2ab, lay):
    """Amplitudes (triples zero) of a singlet ground state (t1 (nv, no), t2ab): t2aa = t2ab - t2ab(a <-> b)."""
    t2aa = t2ab - t2ab.transpose(1, 0, 2, 3)
    return from_blocks(t1, t1, t2aa, t2ab, t2aa, lay)


def from_ee_right(r1, r2, s, lay):
    """Amplitudes (triples zero) of an ee-cc3 right vector (r1, (r2aa, r2ab)) of spin-flip parity s."""
    return from_blocks(r1, s * r1, r2[0], r2[1], s * r2[0], lay)


def to_blocks(x, lay):
    """(t1a, t1b, t2aa, t2ab, t2bb) of the dense singles and doubles of x."""
    A, B = lay.vs
    I, J = lay.os
    return (x.t1[A, I], x.t1[B, J], x.t2[A, A, I, I], x.t2[A, B, I, J], x.t2[B, B, J, J])


def _parity(p):
    p, sign = list(p), 1.0
    for i in range(len(p)):
        while p[i] != i:
            j = p[i]
            p[i], p[j] = p[j], p[i]
            sign = -sign
    return sign


def triples_pattern(t3, spins):
    """(sign, view): the triples array of spin pattern spins = (sa, sb, sc, si, sj, sk) (0 alpha, 1 beta) is sign
    times the view, a transpose of a stored block; None where the pattern breaks the spin (unequal beta counts)."""
    sv, so = spins[:3], spins[3:]
    if sum(sv) != sum(so):
        return None
    key = TRIPLES[sum(sv)]
    pv = sorted(range(3), key=lambda q: sv[q])
    po = sorted(range(3), key=lambda q: so[q])
    # stored axis m holds the label at position pv[m]: result axis q is stored axis pv.index(q)
    axes = [pv.index(q) for q in range(3)] + [3 + po.index(q) for q in range(3)]
    return _parity(pv) * _parity(po), transpose(t3[key], axes)


def dense_triples(t3, lay):
    """The dense spin-orbital triples (2 nv)^3 (2 no)^3 of the stored blocks (small systems only)."""
    nv, no = lay.nv, lay.no
    first = tp.val(t3['aaa'])
    out = np.zeros((2 * nv,) * 3 + (2 * no,) * 3, np.result_type(*[tp.val(x) for x in t3.values()]))
    for spins in np.ndindex(*(2,) * 6):
        p = triples_pattern(t3, spins)
        if p is None:
            continue
        idx = tuple(lay.vs[s] for s in spins[:3]) + tuple(lay.os[s] for s in spins[3:])
        out[idx] = p[0] * tp.val(p[1])
    del first
    return out


def spin_orbital(f, B, lay):
    """(f_so, B_so) of a spatial f (or a pair (f_alpha, f_beta)) and B[Q, p, q]."""
    idx = lay.spatial
    if isinstance(f, (tuple, list)):
        fa = tp.mul(tp.gather(f[0], (idx, idx)), lay.same * (lay.spin[:, None] == 0))
        fb = tp.mul(tp.gather(f[1], (idx, idx)), lay.same * (lay.spin[:, None] == 1))
        fso = add(fa, fb)
    else:
        fso = tp.mul(tp.gather(f, (idx, idx)), lay.same)
    naux = tp.val(B).shape[0]
    Bso = tp.mul(tp.gather(B, (np.arange(naux), idx, idx)), lay.same[None])
    return fso, Bso


class Forward:
    """The dressed Hamiltonian and the residuals of the CC3 equations at (t; f, B) (module docstring); on tape
    values when t, f or B are Vars."""

    def __init__(self, t, f, B, no):
        nv = tp.val(B).shape[1] - no
        self.lay = lay = Layout(no, nv)
        self.t = t
        o, v, n2 = lay.o, lay.v, lay.n2
        self.f, self.B = spin_orbital(f, B, lay)
        eye, eo = np.eye(n2), np.eye(2 * no)
        Bo = getitem(self.B, (slice(None), o, o))
        J0 = contract('Qkl,kl->Q', Bo, eo)
        G = add(contract('Qpq,Q->pq', self.B, J0),
                scale(contract('Qpk,Qkq->pq', getitem(self.B, (slice(None), slice(None), o)),
                               getitem(self.B, (slice(None), o, slice(None)))), -1.0))
        h = add(self.f, scale(G, -1.0))
        T = assemble((n2, n2), [((v, o), t.t1)])
        c, d = add(eye, scale(T, -1.0)), add(eye, T)
        self.Bh = Bh = contract('pr,Qrs,sq->Qpq', c, self.B, d)
        hh = contract('pr,rs,sq->pq', c, h, d)
        Jh = contract('Qkl,kl->Q', getitem(Bh, (slice(None), o, o)), eo)
        self.F = add(hh, contract('Qpq,Q->pq', Bh, Jh),
                     scale(contract('Qpk,Qkq->pq', getitem(Bh, (slice(None), slice(None), o)),
                                    getitem(Bh, (slice(None), o, slice(None)))), -1.0))
        self._g = {}

    def g(self, blk, bare=False):
        """<pq||rs> on the blocks blk (a string of 'o' and 'v', e.g. 'vovv'), dressed or bare."""
        key = (blk, bare)
        if key not in self._g:
            lay = self.lay
            s = [lay.o if c == 'o' else lay.v for c in blk]
            B = self.B if bare else self.Bh
            al = slice(None)
            self._g[key] = add(contract('Qpr,Qqs->pqrs', getitem(B, (al, s[0], s[2])), getitem(B, (al, s[1], s[3]))),
                               scale(contract('Qps,Qqr->pqrs', getitem(B, (al, s[0], s[3])),
                                              getitem(B, (al, s[1], s[2]))), -1.0))
        return self._g[key]

    def energy(self):
        lay, t = self.lay, self.t
        o, v = lay.o, lay.v
        gb = self.g('oovv', bare=True)
        return add(contract('ia,ai->', getitem(self.f, (o, v)), t.t1),
                   scale(contract('ijab,ai,bj->', gb, t.t1, t.t1), 0.5),
                   scale(contract('ijab,abij->', gb, t.t2), 0.25))

    def singles(self):
        lay, t = self.lay, self.t
        o, v = lay.o, lay.v
        F = self.F
        out = add(getitem(F, (v, o)), contract('me,aeim->ai', getitem(F, (o, v)), t.t2),
                  scale(contract('amef,efim->ai', self.g('vovv'), t.t2), 0.5),
                  scale(contract('nmei,aemn->ai', self.g('oovo'), t.t2), -0.5))
        return add(out, self._triples_to_singles())

    def _triples_to_singles(self):
        lay, t3 = self.lay, self.t.t3
        goovv = self.g('oovv')
        pieces = []
        for s in (0, 1):
            acc = []
            for sm, sn, se, sf in np.ndindex(2, 2, 2, 2):
                p = triples_pattern(t3, (s, se, sf, s, sm, sn))
                if p is None:
                    continue
                gs = getitem(goovv, (lay.os[sm], lay.os[sn], lay.vs[se], lay.vs[sf]))
                acc.append((0.25 * p[0], contract('mnef,aefimn->ai', gs, p[1])))
            pieces.append(((lay.vs[s], lay.os[s]), lincomb(acc)))
        return assemble((2 * lay.nv, 2 * lay.no), pieces)

    def doubles(self):
        lay, t = self.lay, self.t
        o, v = lay.o, lay.v
        t2, F = t.t2, self.F
        goovv = self.g('oovv')
        Fbe = add(getitem(F, (v, v)), scale(contract('bfmn,mnef->be', t2, goovv), -0.5))
        Fmj = add(getitem(F, (o, o)), scale(contract('efjn,mnef->mj', t2, goovv), 0.5))
        Wmnij = add(self.g('oooo'), scale(contract('efij,mnef->mnij', t2, goovv), 0.5))
        Wmbej = add(self.g('ovvo'), scale(contract('fbjn,mnef->mbej', t2, goovv), -0.5))
        pab = contract('aeij,be->abij', t2, Fbe)
        pij = contract('abim,mj->abij', t2, Fmj)
        pp = contract('aeim,mbej->abij', t2, Wmbej)
        pp = add(pp, scale(transpose(pp, (1, 0, 2, 3)), -1.0))
        out = add(self.g('vvoo'),
                  pab, scale(transpose(pab, (1, 0, 2, 3)), -1.0),
                  scale(pij, -1.0), transpose(pij, (0, 1, 3, 2)),
                  scale(contract('abmn,mnij->abij', t2, Wmnij), 0.5),
                  scale(contract('efij,abef->abij', t2, self.g('vvvv')), 0.5),
                  pp, scale(transpose(pp, (0, 1, 3, 2)), -1.0))
        return add(out, self._triples_to_doubles())

    def _triples_to_doubles(self):
        lay, t3 = self.lay, self.t.t3
        o, v = lay.o, lay.v
        Fov = getitem(self.F, (o, v))
        gvovv, gooov = self.g('vovv'), self.g('ooov')
        os, vs = lay.os, lay.vs
        fa, ra, rc = [], [], []
        for sa, sb, si, sj in np.ndindex(2, 2, 2, 2):
            if sa + sb != si + sj:
                continue
            out = (vs[sa], vs[sb], os[si], os[sj])
            a_, b_, c_ = [], [], []
            for sk, sc in np.ndindex(2, 2):
                p = triples_pattern(t3, (sa, sb, sc, si, sj, sk))
                if p is not None:
                    a_.append((p[0], contract('kc,abcijk->abij', getitem(Fov, (os[sk], vs[sc])), p[1])))
                for sd in (0, 1):
                    p = triples_pattern(t3, (sa, sc, sd, si, sj, sk))
                    if p is not None:
                        b_.append((p[0], contract('bkcd,acdijk->abij',
                                                  getitem(gvovv, (vs[sb], os[sk], vs[sc], vs[sd])), p[1])))
                for sl in (0, 1):
                    p = triples_pattern(t3, (sa, sb, sc, si, sk, sl))
                    if p is not None:
                        c_.append((p[0], contract('kljc,abcikl->abij',
                                                  getitem(gooov, (os[sk], os[sl], os[sj], vs[sc])), p[1])))
            for lst, acc in ((a_, fa), (b_, ra), (c_, rc)):
                if lst:
                    acc.append((out, lincomb(lst)))
        shape = (2 * lay.nv, 2 * lay.nv, 2 * lay.no, 2 * lay.no)
        A, Bt, C = assemble(shape, fa), assemble(shape, ra), assemble(shape, rc)
        return add(A, scale(Bt, 0.5), scale(transpose(Bt, (1, 0, 2, 3)), -0.5),
                   scale(C, -0.5), scale(transpose(C, (0, 1, 3, 2)), 0.5))

    def triples_source(self):
        """{block: <mu_3|[H^, T2]|0>} of the four stored blocks."""
        lay, t2 = self.lay, self.t.t2
        os, vs = lay.os, lay.vs
        gvvvo, govoo = self.g('vvvo'), self.g('ovoo')
        out = {}
        for key in TRIPLES:
            sv = BLOCK_SPINS[key]
            terms = []
            for which, (pvs, pos) in enumerate(((_P_A_BC, _P_K_IJ), (_P_C_AB, _P_I_JK))):
                for pv, cv in pvs:
                    for po, co in pos:
                        # a transposition (or the identity) of the labels: slot m of the term holds label pv[m]
                        sa, sb, sc = (sv[pv[m]] for m in range(3))
                        si, sj, sk = (sv[po[m]] for m in range(3))
                        o3 = ''.join('abc'[pv[m]] for m in range(3)) + ''.join('ijk'[po[m]] for m in range(3))
                        A, Bv, C = o3[0], o3[1], o3[2]
                        I, J, K = o3[3], o3[4], o3[5]
                        if which == 0:
                            spec = f'{Bv}{C}d{K},{A}d{I}{J}->abcijk'
                            ops = (getitem(gvvvo, (vs[sb], vs[sc], slice(None), os[sk])),
                                   getitem(t2, (vs[sa], slice(None), os[si], os[sj])))
                        else:
                            spec = f'l{C}{J}{K},{A}{Bv}{I}l->abcijk'
                            ops = (getitem(govoo, (slice(None), vs[sc], os[sj], os[sk])),
                                   getitem(t2, (vs[sa], vs[sb], os[si], slice(None))))
                        terms.append((cv * co * (1.0 if which == 0 else -1.0), spec, ops))
            out[key] = contract_sum(terms)
        return out

    def triples(self):
        """{block: Omega_3} (module docstring), with the bare f."""
        lay, t3 = self.lay, self.t.t3
        o, v = lay.o, lay.v
        src = self.triples_source()
        fvv, foo = getitem(self.f, (v, v)), getitem(self.f, (o, o))
        out = {}
        for key in TRIPLES:
            s = BLOCK_SPINS[key]
            fv = [getitem(fvv, (lay.vs[q], lay.vs[q])) for q in s]
            fo = [getitem(foo, (lay.os[q], lay.os[q])) for q in s]
            x = t3[key]
            fock = contract_sum([(1.0, 'ad,dbcijk->abcijk', (fv[0], x)), (1.0, 'bd,adcijk->abcijk', (fv[1], x)),
                                 (1.0, 'cd,abdijk->abcijk', (fv[2], x)), (-1.0, 'li,abcljk->abcijk', (fo[0], x)),
                                 (-1.0, 'lj,abcilk->abcijk', (fo[1], x)), (-1.0, 'lk,abcijl->abcijk', (fo[2], x))])
            out[key] = add(src[key], fock)
        return out

    def residual(self):
        return Amplitudes(self.singles(), self.doubles(), self.triples())


def _dot(w, r):
    """w . r over every stored block (w constant, r on the tape)."""
    terms = [contract('ai,ai->', w.t1, r.t1), contract('abij,abij->', w.t2, r.t2)]
    terms += [contract('abcijk,abcijk->', w.t3[k], r.t3[k]) for k in TRIPLES]
    return add(*terms)


def residual(t, f, B, no):
    return Forward(t, f, B, no).residual()


def energy(t, f, B, no):
    return Forward(t, f, B, no).energy()


def triples_source(t, f, B, no):
    """<mu_3|[H^, T2]|0> per stored block (the triples residual at T3 = 0 without its f part)."""
    return Forward(t, f, B, no).triples_source()


def lagrangian(t, w, f, B, no, energy_weight=1.0):
    """S = energy_weight E_c + w . Omega."""
    fw = Forward(t, f, B, no)
    return energy_weight * fw.energy() + _dot(w, fw.residual())


def reverse(t, w, f, B, no, energy_weight=1.0, forward=None):
    """(dS/dt (Amplitudes, every stored element), dS/df (n, n; a pair for a pair f), dS/dB (naux, n, n)) of
    S = energy_weight E_c + w . Omega at fixed w. Real or complex alike, no conjugation; dS/dt is not projected
    (Amplitudes.project restricts it to the stored manifold). forward(t, f, B): the Forward the tape records
    (default this module's, on `no` occupied orbitals; the multilevel oracle passes its own)."""
    tape = tp.Tape()
    tl = [tape.leaf(x) for x in t.blocks()]
    tv = Amplitudes.from_list(tl)
    pair = isinstance(f, (tuple, list))
    fl = [tape.leaf(x) for x in f] if pair else [tape.leaf(f)]
    Bl = tape.leaf(B)
    fw = (forward or (lambda t_, f_, B_: Forward(t_, f_, B_, no)))(tv, tuple(fl) if pair else fl[0], Bl)
    terms = [_dot(w, fw.residual())]
    if energy_weight != 0.0:
        terms.append(scale(fw.energy(), energy_weight))
    S = add(*terms)
    grads = tape.gradients(S, tl + fl + [Bl])
    nt = len(tl)
    dt = Amplitudes.from_list(grads[:nt])
    df = tuple(grads[nt:nt + 2]) if pair else grads[nt]
    return dt, df, grads[-1]
