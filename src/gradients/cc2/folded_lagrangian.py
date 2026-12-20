"""The RI-CC2 Lagrangian's reverse pass on a closed-shell reference, its doubles read one occupied tile at a time: the
derivative engine of the folded CC2 route, which never holds a doubles-sized array.

One scalar carries every CC2 derivative:

    S(t; f, B) = E_c(t; f, B) + w . Omega(t; f, B),

t = (t1a, t1b, t2aa, t2ab, t2bb) the CC2 amplitudes, w the same blocks of multipliers, f the active Fock matrix
(n x n) and B[Q, p, q] the active MO DF factors (symmetric in p, q); w . Omega is the plain sum over every element of
every spin block (the "block metric"), t1 (vir, occ) and t2[a, b, i, j] (a <- i, b <- j; aaaa and bbbb
antisymmetric, abab with a, i alpha). The Hamiltonian (RI-CC2; Christiansen, Koch, Jorgensen, CPL 243, 409 (1995);
Haettig, Weigend, JCP 113, 5154 (2000)): the bare one-body part is h = f - G[B], G[B]_pq = sum_Q [2 B_pq sum_k B_kk
- sum_k B_pk B_kq] over the active occupied k, so that the DF Fock matrix of the reference is f itself. T1 enters by
dressing: with T the n x n matrix holding t1 in its (vir, occ) block, per spin s

    B^_s = (1 - T_s) B (1 + T_s),    h^_s = (1 - T_s) h (1 + T_s),
    F^_s = h^_s + sum_Q B^_s,Q (J_a,Q + J_b,Q) - sum_Q B^_s,Q[:, o] B^_s,Q[o, :],   J_s,Q = sum_k B^_s,Q,kk.

Residuals (spin orbitals: the T1-dressed CCSD singles, the CC2 doubles <mu_2| H^ + [F, T2] |0> with the bare f):

    Omega_ai = F^_ai + sum_me F^_me t_im^ae + 1/2 sum_mef <am||ef>^ t_im^ef - 1/2 sum_mne <nm||ei>^ t_mn^ae,
    Omega_abij = <ab||ij>^ + P [sum_c f_ac t_cbij - sum_k f_ki t_abkj],

in spin blocks (alpha singles; beta by the alpha <-> beta swap)

    Omega1a = F^a_vo + F^a_ov . t2aa + F^b_ov . t2ab + sum_Q (B^a_vv Y_Q - Y_Q B^a_oo),
    Y_Q[x, y] = sum_mf t2aa[x, f, y, m] B^a_Q,mf + t2ab[x, f, y, m] B^b_Q,mf.

The energy is exact in t1 at second order (the dressed reference energy minus the bare one):

    E_c = sum_s f_ov . t1s + 1/2 sum_Q (X_a,Q + X_b,Q)^2 - 1/2 sum_s sum_Q tr(K_s,Q K_s,Q)
          + 1/2 (ia|jb) (t2aa + t2bb)[a, b, i, j] + (ia|jb) t2ab[a, b, i, j],
    X_s,Q = sum_ia B_Q,ia t1s_ai,  K_s,Q[i, j] = sum_b B_Q,ib t1s_bj.

`reverse` is the reverse pass of S (dS/dt, dS/df, dS/dB at fixed w) for a closed-shell reference, where the beta-spin
quantities follow from the alpha ones, with every doubles quantity (the amplitudes T2 and their tangent R2, the
multipliers' doubles) handed in as tiles over the first occupied index. Its dense spin-block form, which holds every
block whole, is the test oracle (tests/cc2_lagrangian.py).

Parity duals. The derivatives of <L| A(t) |R> are directional derivatives along R. Every quantity is a `Dual` (base,
tangent): base at t, tangent its derivative along R (exact; no finite step, no complex arithmetic). A Dual carries
the spin-flip parity p of its base (+1 at the singlet amplitudes, s for a quantity linear in a vector of parity s);
its tangent has parity p s, s the parity of R. The
beta-spin copy of an alpha quantity is then `beta(x)` = (p base, p s tangent): no beta array is formed, and a triplet
step (s = -1) needs no unrestricted dressing. For an alpha-beta doubles block the same relation is the pair
transposition (a, b, i, j) -> (b, a, j, i) (the spin flip of t2ab), and for a same-spin block that transposition is
the identity (antisymmetric in both pairs): this is how a contraction that frees two first occupied indices is made
from tiles over one of them.

Accumulation. The spin-block pass loops over the spins and writes into alpha and beta accumulators; by the spin
symmetry the beta accumulator is beta(alpha), so only the writes into alpha are made here: the alpha iteration's own
writes, and beta() of its writes into the other spin. Spin-free totals (dS/df, dS/dB) are alpha + beta(alpha).

Inputs (block metric, alpha blocks): t1 (vir, occ), the doubles providers t2 and w2 (`Doubles`:
same-spin and alpha-beta tiles, same-spin blocks antisymmetric in both pairs); f the active Fock matrix, diagonal
(canonical; its off-diagonal derivatives are returned); B [Q, p, q] the active factors.
"""
import numpy as np
from opt_einsum import contract

from src.Base.numerics.constants import CC2_TILE_ELEMENTS


class Dual:
    """(base, tangent) with the base's spin-flip parity p (module docstring); tangent None is zero."""
    __slots__ = ('b', 't', 'p')

    def __init__(self, b, t=None, p=1):
        self.b, self.t, self.p = b, t, p

    def __add__(self, o):
        o = lift(o)
        if self.p != o.p:
            raise ValueError('a sum of duals of different parity')
        return Dual(self.b + o.b, _add(self.t, o.t), self.p)

    def __sub__(self, o):
        return self + lift(o).scale(-1.0)

    def __neg__(self):
        return self.scale(-1.0)

    def scale(self, c):
        return Dual(c * self.b, None if self.t is None else c * self.t, self.p)

    __rmul__ = scale

    def __getitem__(self, ix):
        return Dual(self.b[ix], None if self.t is None else self.t[ix], self.p)

    def transpose(self, *axes):
        return Dual(self.b.transpose(*axes), None if self.t is None else self.t.transpose(*axes), self.p)

    @property
    def T(self):
        return self.transpose()

    @property
    def shape(self):
        return self.b.shape


def _add(x, y):
    if x is None:
        return y
    if y is None:
        return x
    return x + y


def lift(x):
    return x if isinstance(x, Dual) else Dual(np.asarray(x))


def C(spec, *ops):
    """contract of duals and plain arrays, the tangent by the product rule."""
    ops = [lift(x) for x in ops]
    base = contract(spec, *[x.b for x in ops])
    tan = None
    for k, x in enumerate(ops):
        if x.t is not None:
            tan = _add(tan, contract(spec, *[y.t if j == k else y.b for j, y in enumerate(ops)]))
    p = 1
    for x in ops:
        p *= x.p
    return Dual(base, tan, p)


def beta(x, s):
    """The beta copy of an alpha dual (module docstring): (p base, p s tangent); a factor +1 shares the array (read
    only: accumulators are never beta copies)."""
    def sign(c, a):
        return a if c == 1 else c * a
    return Dual(sign(x.p, x.b), None if x.t is None else sign(x.p * s, x.t), x.p)


def zeros(shape, p=1):
    return Dual(np.zeros(shape), None, p)


def tmat(t1, n):
    """The n x n dual with t1 in its (vir, occ) block."""
    no = t1.shape[1]
    b = np.zeros((n, n))
    b[no:, :no] = t1.b
    t = None
    if t1.t is not None:
        t = np.zeros((n, n))
        t[no:, :no] = t1.t
    return Dual(b, t, t1.p)


def core_g(B, no):
    """G[B]_pq = sum_Qk [2 B_pq B_kk - B_pk B_kq] of the active factors B [Q, p, q] (contiguous): the Coulomb part
    one matrix-vector product over Q, the exchange part from the occupied rows and columns (no copy of B)."""
    o = slice(0, no)
    naux, n = B.shape[0], B.shape[1]
    J = np.einsum('Qkk->Q', B[:, o, o])
    g = 2.0 * (J @ B.reshape(naux, n * n)).reshape(n, n)
    col, row = np.ascontiguousarray(B[:, :, o]), np.ascontiguousarray(B[:, o, :])
    g -= np.einsum('Qpk,Qkq->pq', col, row, optimize=True)
    return g


class Doubles:
    """Doubles tiles of the alpha blocks: tile(k0, k1) -> (same-spin, alpha-beta) duals (a, b, i, j) over the tile's
    first occupied index i. aa, ab: whole dual arrays, or blocks with a tile(k0, k1) method (`PairSum` and the
    operations on it), which make each tile from rank-m factors and hold nothing doubles-sized."""

    def __init__(self, aa, ab, tiles):
        self.aa, self.ab, self.tiles = aa, ab, tiles

    def tile(self, k0, k1):
        return tuple(x[:, :, k0:k1, :] if isinstance(x, Dual) else x.tile(k0, k1) for x in (self.aa, self.ab))


class PairSum:
    """X[a, b, i, j] = sum_k c_k sum_m P_k[a, i, m] Q_k[b, j, m]: a doubles block from rank-m dual factors (v, o, m).
    tile, and the tiles of its pair permutations (ab: a <-> b; ij: i <-> j), from the factors."""

    def __init__(self, terms=()):
        self.terms = list(terms)

    def add(self, c, P, Q):
        self.terms.append((c, lift(P), lift(Q)))
        return self

    def __add__(self, other):
        return PairSum(self.terms + other.terms)

    def scale(self, c):
        return PairSum([(c * k, P, Q) for k, P, Q in self.terms])

    def tile(self, k0, k1, perm=''):
        out = None
        for c, P, Q in self.terms:
            if perm == '':
                x = C('aim,bjm->abij', P[:, k0:k1], Q)
            elif perm == 'ab':
                x = C('bim,ajm->abij', P[:, k0:k1], Q)
            elif perm == 'ij':
                x = C('ajm,bim->abij', P, Q[:, k0:k1])
            else:                                            # 'abij'
                x = C('bjm,aim->abij', P, Q[:, k0:k1])
            x = x.scale(c)
            out = x if out is None else out + x
        return out

    def tangent(self, s):
        """The PairSum of the tangents (product rule), as base-only duals; s the parity of the tangent direction
        (a factor's tangent has parity p s)."""
        out = PairSum()
        for c, P, Q in self.terms:
            if P.t is not None:
                out.add(c, Dual(P.t, None, P.p * s), Dual(Q.b, None, Q.p))
            if Q.t is not None:
                out.add(c, Dual(P.b, None, P.p), Dual(Q.t, None, Q.p * s))
        return out


class DualBlock:
    """A doubles block whose tiles are Dual(base tile, tangent tile) of two base-only blocks."""

    def __init__(self, base, tan):
        self.base, self.tan = base, tan

    def tile(self, k0, k1):
        b, t = self.base.tile(k0, k1), self.tan.tile(k0, k1)
        return Dual(b.b, t.b, b.p)


class Anti:
    """(1 - P_ab)(1 - P_ij) / 4 of a PairSum (the same-spin projection: a derivative with respect to antisymmetric
    same-spin doubles)."""

    def __init__(self, x):
        self.x = x

    def tile(self, k0, k1):
        x = self.x
        return (x.tile(k0, k1) - x.tile(k0, k1, 'ab') - x.tile(k0, k1, 'ij') + x.tile(k0, k1, 'abij')).scale(0.25)


class ABMinus:
    """X - X(b, a, i, j) of a PairSum."""

    def __init__(self, x):
        self.x = x

    def tile(self, k0, k1):
        return self.x.tile(k0, k1) - self.x.tile(k0, k1, 'ab')


class Over:
    """A block divided element-wise by (omega - D2) (omega None: by -D2), D2 = e_a + e_b - e_i - e_j."""

    def __init__(self, x, eo, ev, omega=None, scale=1.0):
        self.x, self.eo, self.ev, self.omega, self.c = x, eo, ev, omega, scale

    def tile(self, k0, k1):
        d2 = (self.ev[:, None, None, None] + self.ev[None, :, None, None]
              - self.eo[None, None, k0:k1, None] - self.eo[None, None, None, :])
        den = (0.0 if self.omega is None else self.omega) - d2
        x = self.x.tile(k0, k1)
        return Dual(self.c * x.b / den, None if x.t is None else self.c * x.t / den, x.p)


# ---- the factors' virtual-virtual block, read through contractions only ----------------------------------------------

class RawVV:
    """The virtual-virtual block of the active factors B [Q, p, q] (a view, never copied whole), read through
    batched products over Q or through contractions over Q in chunks of at most CC2_TILE_ELEMENTS elements."""

    def __init__(self, B, no):
        self.vv = B[:, no:, no:]
        naux, nv = self.vv.shape[0], self.vv.shape[1]
        step = max(1, CC2_TILE_ELEMENTS // max(1, nv * nv))
        self.chunks = [(q0, min(q0 + step, naux)) for q0 in range(0, naux, step)]

    def right(self, x):
        """sum_b B_ab x[b, k] -> [Q, a, k]."""
        return np.matmul(self.vv, x)

    def left(self, x):
        """sum_a B_ab x[a, k] -> [Q, b, k]."""
        return np.matmul(self.vv.transpose(0, 2, 1), x)

    def aux(self, c):
        """sum_Q c_Q B^Q_ab -> (v, v)."""
        out = 0.0
        for q0, q1 in self.chunks:
            out = out + np.tensordot(c[q0:q1], self.vv[q0:q1], axes=1)
        return out

    def pq(self, M):
        """sum_ab B^Q_ab M_ab -> (Q,)."""
        return np.concatenate([np.tensordot(self.vv[q0:q1], M, axes=([1, 2], [0, 1])) for q0, q1 in self.chunks])

    def back(self, Z):
        """sum_Qc B^Q_ca Z[Q, c, k] -> (a, k)."""
        out = 0.0
        for q0, q1 in self.chunks:
            out = out + np.matmul(self.vv[q0:q1].transpose(0, 2, 1), Z[q0:q1]).sum(axis=0)
        return out


def raw(fn, x):
    """fn (linear, on the base-only factors) applied to a dual."""
    x = lift(x)
    return Dual(fn(x.b), None if x.t is None else fn(x.t), x.p)


class Factors:
    """The active factors B [Q, p, q] with their oo, ov and vo blocks made contiguous once (read only) and the
    virtual-virtual block as RawVV, for every reverse pass and dressing on the same factors."""

    def __init__(self, B, no):
        o, v = slice(0, no), slice(no, B.shape[1])
        self.B, self.raw = B, RawVV(B, no)
        self.Boo, self.Bov, self.Bvo = (np.ascontiguousarray(B[:, a, b]) for a, b in ((o, o), (o, v), (v, o)))


def factors(B, no):
    """B itself if it is a Factors, else Factors(B, no)."""
    return B if isinstance(B, Factors) else Factors(B, no)


class Dressed:
    """The T1-dressed factors B^ = (1 - T) B (1 + T) by blocks, duals in t1: oo = B_oo + B_ov t1, ov = B_ov,
    vo = B_vo + B_vv t1 - t1 B_oo - t1 B_ov t1 (o n naux arrays), and vv = B_vv - t1 B_ov only through its contractions
    (the raw block's, RawVV, minus the rank-no correction): never formed. B: the factors array or a Factors."""

    def __init__(self, B, no, t1):
        fac = factors(B, no)
        self.t1, self.raw = t1, fac.raw
        self.Boo, self.Bov, self.Bvo = fac.Boo, fac.Bov, fac.Bvo
        self.oo = lift(self.Boo) + C('Qib,bj->Qij', self.Bov, t1)
        self.vo = (lift(self.Bvo) + raw(self.raw.right, t1) - C('aj,Qji->Qai', t1, self.Boo)
                   - C('aj,Qjb,bi->Qai', t1, self.Bov, t1))

    def vv_left(self, x):
        """sum_a B^_ab x[a, k] -> [Q, b, k]."""
        return raw(self.raw.left, x) - C('aj,Qjb,ak->Qbk', self.t1, self.Bov, x)

    def vv_aux(self, c):
        """sum_Q c_Q B^Q^_ab -> (v, v)."""
        return raw(self.raw.aux, c) - C('aj,Qjb,Q->ab', self.t1, self.Bov, c)

    def vv_back(self, Z):
        """sum_Qc B^Q^_ca Z[Q, c, k] -> (a, k)."""
        return raw(self.raw.back, Z) - C('cj,Qja,Qck->ak', self.t1, self.Bov, Z)

    def coulomb(self, c, n):
        """sum_Q B^Q^_pq c_Q (n, n)."""
        no = self.Boo.shape[1]
        return _full2(n, no, C('Qij,Q->ij', self.oo, c), C('Qia,Q->ia', self.Bov, c), C('Qai,Q->ai', self.vo, c),
                      self.vv_aux(c))

    def exchange(self, n):
        """sum_Qk B^Q^_pk B^Q^_kq (n, n), from the occupied rows and columns."""
        no = self.Boo.shape[1]
        return _full2(n, no, C('Qik,Qkj->ij', self.oo, self.oo), C('Qik,Qkb->ib', self.oo, self.Bov),
                      C('Qak,Qkj->aj', self.vo, self.oo), C('Qak,Qkb->ab', self.vo, self.Bov))


def _full2(n, no, oo, ov, vo, vv):
    """The (n, n) dual of four blocks."""
    parts = [lift(x) for x in (oo, ov, vo, vv)]
    p = parts[0].p
    b = np.block([[parts[0].b, parts[1].b], [parts[2].b, parts[3].b]])
    t = None
    if any(x.t is not None for x in parts):
        z = [np.zeros_like(x.b) if x.t is None else x.t for x in parts]
        t = np.block([[z[0], z[1]], [z[2], z[3]]])
    return Dual(b, t, p)


class VV:
    """A virtual-virtual term of a derivative with respect to the factors, of rank k: side 'second':
    sum_k q[a, k] P[Q, b, k]; side 'first': sum_k P[Q, a, k] q[b, k]; scaled by cb in its base and ct in its tangent
    (a spin sum X + beta(X) is cb = 1 + p, ct = 1 + p s)."""
    __slots__ = ('q', 'P', 'side', 'cb', 'ct')

    def __init__(self, q, P, side, cb=1.0, ct=1.0):
        self.q, self.P, self.side, self.cb, self.ct = lift(q), lift(P), side, cb, ct

    def products(self, which):
        """[(coefficient, q, P)] numpy pieces of the base ('b') or the tangent ('t') by the product rule."""
        if which == 'b':
            return [(self.cb, self.q.b, self.P.b)]
        out = []
        if self.q.t is not None:
            out.append((self.ct, self.q.t, self.P.b))
        if self.P.t is not None:
            out.append((self.ct, self.q.b, self.P.t))
        return out

    def tdot(self, t1):
        """sum_a t1[a, i] (this term)[Q, a, b] -> [Q, i, b]."""
        if self.side == 'second':
            return C('ai,ak,Qbk->Qib', t1, self.q, self.P)
        return C('ai,Qak,bk->Qib', t1, self.P, self.q)

    def with_ov(self, Bov):
        """sum_Qb (this term)[Q, a, b] Bov[Q, i, b] -> (a, i)."""
        if self.side == 'second':
            return C('ak,Qbk,Qib->ai', self.q, self.P, Bov)
        return C('Qak,bk,Qib->ai', self.P, self.q, Bov)


def vv_dense(q, P, side):
    """The [Q, a, b] array of one numpy VV piece."""
    x = np.matmul(q[None], P.transpose(0, 2, 1))           # sum_k q[a, k] P[Q, b, k]
    return x if side == 'second' else x.transpose(0, 2, 1)


class Blocks:
    """A derivative with respect to the active factors by blocks: oo, ov, vo duals [Q, ., .] and the virtual-virtual
    block as VV terms (never formed whole)."""

    def __init__(self, naux, no, nv, p, alloc=True):
        self.oo = self.ov = self.vo = None
        if alloc:
            self.oo, self.ov, self.vo = zeros((naux, no, no), p), zeros((naux, no, nv), p), zeros((naux, nv, no), p)
        self.vv = []

    def dense(self, which='b'):
        """The whole [Q, n, n] array of the base ('b') or the tangent ('t')."""
        naux, no, nv = self.ov.shape[0], self.ov.shape[1], self.ov.shape[2]
        n = no + nv
        out = np.zeros((naux, n, n))
        for blk, ix in ((self.oo, (slice(None), slice(0, no), slice(0, no))),
                        (self.ov, (slice(None), slice(0, no), slice(no, n))),
                        (self.vo, (slice(None), slice(no, n), slice(0, no)))):
            x = getattr(blk, which)
            if x is not None:
                out[ix] += x
        for term in self.vv:
            for c, q, P in term.products(which):
                out[:, no:, no:] += c * vv_dense(q, P, term.side)
        return out


def reverse(t1, t2, w1, w2, f, B, no, s=1, energy_weight=1.0, fock_spins=False):
    """(dS/dt1 alpha, dS/df, dS/dB (Blocks), (dS/dt2 aa, ab)) duals of S = energy_weight E_c + w . Omega (module
    docstring); s the parity of the tangent direction. fock_spins: dS/df as the pair (dS/df_alpha, dS/df_beta) of
    the Fock matrix of each spin (a spin-free perturbation X has dS = X . (alpha + beta), the Ms = 0 spin
    perturbation X . (alpha - beta)) instead of their sum. B [Q, p, q] the active factors (contiguous; its
    virtual-virtual block is only read through contractions), or a Factors of them that several passes share. dS/dB
    comes by blocks: oo, ov, vo whole (o n naux) and the virtual-virtual block as rank-no VV terms. dS/dt2 comes as
    PairSums (alpha blocks, not projected) without the doubles residual's D2 w2 term (the multiplier equations add it
    where they eliminate w2)."""
    fac = factors(B, no)
    B = fac.B
    n = f.shape[0]
    nv = n - no
    o, v = slice(0, no), slice(no, n)
    naux = B.shape[0]
    tiles = t2.tiles
    every = Ellipsis
    # ---- forward --------------------------------------------------------------------------------------------------
    G = core_g(B, no)
    hsp = f - G
    eye = np.eye(n)
    T = tmat(t1, n)
    cm, dm = lift(eye) - T, lift(eye) + T
    Bs = Dressed(fac, no, t1)
    Boo, Bov, Bvo = Bs.Boo, Bs.Bov, Bs.Bvo
    Bbvo = beta(Bs.vo, s)
    hs = C('pr,rs,sq->pq', cm, hsp, dm)
    J = C('Qkk->Q', Bs.oo)
    Jt = J + beta(J, s)
    F = hs + Bs.coulomb(Jt, n) - Bs.exchange(n)
    Fb = beta(F, s)
    Yparts = []
    for k0, k1 in tiles:
        aa, ab = t2.tile(k0, k1)
        # the dressed B^_ov is the bare B_ov (and its beta copy the same)
        Yparts.append((k0, k1, C('xfym,Qmf->Qxy', aa, Bov) + C('xfym,Qmf->Qxy', ab, Bov)))
    Y = _stack_occ(Yparts, (naux, nv, no), t1.p, axis=2)
    del Yparts

    wp = w1.p if w1 is not None else (w2.tile(*tiles[0])[1].p if w2 is not None else 1)
    p_s = t1.p * wp                                        # parity of S's gradient (the bilinear's)
    dt1 = zeros((nv, no), p_s)
    dfa = zeros((n, n), p_s)                               # alpha part of dS/df
    dB = Blocks(naux, no, nv, p_s, alloc=False)            # spin-free dS/dB (its oo and vo set below)
    dB.ov = zeros((naux, no, nv), p_s)
    dBs = Blocks(naux, no, nv, p_s)                        # alpha dS/dB^
    dF = zeros((n, n), p_s)                                # alpha dS/dF^
    dFo = zeros((n, n), p_s)                               # alpha iteration's writes into the beta dS/dF^
    dBo = zeros((naux, no, nv), p_s)                       # ... into the beta dS/dB^ (its ov block)

    # ---- energy ---------------------------------------------------------------------------------------------------
    if energy_weight != 0.0:
        c = energy_weight
        dfa = _set(dfa, (o, v), c * t1.T)
        dt1 = dt1 + lift(c * f[o, v].T)
        tt = t1 + beta(t1, s)
        X = C('Qia,ai->Q', Bov, tt)
        dX = c * X
        dt1 = dt1 + C('Q,Qia->ai', dX, Bov)
        _set(dB.ov, every, C('Q,ai->Qia', dX, tt))
        K = C('Qib,bj->Qij', Bov, t1)
        dK = (-c) * K.transpose(0, 2, 1)
        e = C('Qij,bj->Qib', dK, t1)
        _set(dB.ov, every, e + beta(e, s))
        dt1 = dt1 + C('Qib,Qij->bj', Bov, dK)
        for k0, k1 in tiles:
            aa, ab = t2.tile(k0, k1)
            W = 0.5 * (aa + beta(aa, s)) + ab
            W2 = 0.5 * (aa + beta(aa, s)) + beta(ab, s)
            g = c * (C('Qjb,abij->Qia', Bov, W) + C('Qjb,abij->Qia', Bov, W2))
            _set(dB.ov, (slice(None), slice(k0, k1), slice(None)), g)

    # ---- doubles --------------------------------------------------------------------------------------------------
    if w2 is not None:
        for k0, k1 in tiles:
            xa, xb = t2.tile(k0, k1)
            wa, wb = w2.tile(k0, k1)
            # same-spin block (all four f terms into alpha); the alpha-beta block (its alpha a, i terms)
            g = (C('abij,cbij->ac', wa, xa) + C('abij,acij->bc', wa, xa) + C('abij,cbij->ac', wb, xb))
            dfa = _set(dfa, (v, v), g)
            # [k, j]: free second occupied indices, tile-local
            dfa = _set(dfa, (o, o), -C('abij,abik->kj', wa, xa))
            # [k, i]: two first occupied indices, from the pair-transposed tiles (module docstring)
            sub = -(C('baji,bajk->ki', wa, xa) + C('baji,bajk->ki', beta(wb, s), beta(xb, s)))
            dfa = _set(dfa, (o, o), sub)
            # dB^_vo: same-spin (both terms equal for antisymmetric w2), alpha-beta
            # (wA = w2aa - w2aa^(ij) = 2 w2aa, and the spin-block pass's two wA terms are equal: 4 w2aa)
            g = 4.0 * C('abij,Qbj->Qai', wa, Bs.vo) + C('abij,Qbj->Qai', wb, Bbvo)
            _set(dBs.vo, (slice(None), slice(None), slice(k0, k1)), g)

    # ---- singles --------------------------------------------------------------------------------------------------
    dY = None
    if w1 is not None:
        dF = _set(dF, (v, o), w1)
        dBs.vv.append(VV(w1, Y, 'second'))                 # dS/dB^_ae = sum_i w1[a, i] Y[Q, e, i]
        _set(dBs.oo, every, -C('Qam,ai->Qmi', Y, w1))
        dY = Bs.vv_left(w1) - C('ai,Qmi->Qam', w1, Bs.oo)
        for k0, k1 in tiles:
            aa, ab = t2.tile(k0, k1)
            wt = w1[:, k0:k1]
            dF = _set(dF, (o, v), C('ai,aeim->me', wt, aa))
            dFo = _set(dFo, (o, v), C('ai,aeim->me', wt, ab))
            dYt = dY[:, :, k0:k1]
            _set(dBs.ov, every, C('Qxy,xfym->Qmf', dYt, aa))
            _set(dBo, every, C('Qxy,xfym->Qmf', dYt, ab))
        dF = dF + beta(dFo, s)
        _set(dBs.ov, every, beta(dBo, s))
    del dFo, dBo

    # ---- Fock -----------------------------------------------------------------------------------------------------
    dFoo, dFov, dFvo, dFvv = dF[o, o], dF[o, v], dF[v, o], dF[v, v]
    if np.any(dFvv.b) or (dFvv.t is not None and np.any(dFvv.t)):
        raise RuntimeError('dS/dF^ has a virtual-virtual block: the folded reverse pass assumes none')
    j = C('ij,Qij->Q', dFoo, Bs.oo) + C('ia,Qia->Q', dFov, Bov) + C('ai,Qai->Q', dFvo, Bs.vo)
    dJt = j + beta(j, s)
    _set(dBs.oo, every, C('ij,Q->Qij', dFoo, Jt))
    _set(dBs.ov, every, C('ia,Q->Qia', dFov, Jt))
    _set(dBs.vo, every, C('ai,Q->Qai', dFvo, Jt))
    idx = np.arange(no)
    dBs.oo = _diag_add(dBs.oo, idx, dJt)
    # dS/dB^[:, :, o] -= dF B^[:, o, :]^T and dS/dB^[:, o, :] -= B^[:, :, o]^T dF, by blocks (dF_vv = 0)
    _set(dBs.oo, every, -(C('iq,Qkq->Qik', dFoo, Bs.oo) + C('ib,Qkb->Qik', dFov, Bov)))
    _set(dBs.vo, every, -C('aq,Qkq->Qak', dFvo, Bs.oo))
    _set(dBs.oo, every, -(C('Qjk,jq->Qkq', Bs.oo, dFoo) + C('Qak,aq->Qkq', Bs.vo, dFvo)))
    _set(dBs.ov, every, -C('Qjk,jb->Qkb', Bs.oo, dFov))

    # ---- dressing -------------------------------------------------------------------------------------------------
    # dT[v, o] of the factors' dressing:
    #   -sum dS/dB^[Q, a, q] (B (1 + T))[Q, i, q] + sum ((1 - T) B)[Q, p, a] dS/dB^[Q, p, i]
    dTvo = -C('Qak,Qik->ai', dBs.vo, Bs.oo)
    for term in dBs.vv:
        dTvo = dTvo - term.with_ov(Bov)
    dTvo = dTvo + C('Qka,Qki->ai', Bov, dBs.oo) + Bs.vv_back(dBs.vo)
    # e = (1 - T)^T dS/dB^ (1 + T)^T by blocks: X = (1 - T)^T dS/dB^ (rows o: minus t1^T times rows v), then e = X +
    # X[:, :, o] t1^T on the virtual columns
    # (in place on dS/dB^'s own oo and ov arrays, which nothing reads after this)
    Xoo = _set(dBs.oo, every, C('ai,Qaj->Qij', t1, dBs.vo).scale(-1.0))
    Xov = dBs.ov
    for term in dBs.vv:
        _set(Xov, every, term.tdot(t1).scale(-1.0))
    e_ov = _set(Xov, every, C('Qik,bk->Qib', Xoo, t1))
    cb, ct = 1.0 + p_s, 1.0 + p_s * s                       # X + beta(X) of a quantity of parity p_s
    J0 = np.einsum('Qkk->Q', Boo)
    Pvo = dBs.vo - 2.0 * C('Q,ai->Qai', J0, dFvo)          # the virtual-virtual term below, before dBs.vo is summed
    dB.oo, dB.vo = _spin_sum(Xoo, cb, ct), _spin_sum(dBs.vo, cb, ct)
    _set(dB.ov, every, _spin_sum(e_ov, cb, ct))
    del Xoo, Xov, e_ov
    dhsp = C('rp,rs,qs->pq', cm, dF, dm)
    dfa = dfa + dhsp
    dh = dhsp + beta(dhsp, s)
    dT = -C('pr,qr->pq', dF, C('rs,sq->rq', hsp, dm)) + C('rp,rq->pq', C('rs,sq->rq', cm, hsp), dF)
    dt1 = dt1 + dTvo + dT[v, o]

    # ---- h = f - G[B] ---------------------------------------------------------------------------------------------
    df = (dfa, beta(dfa, s)) if fock_spins else dfa + beta(dfa, s)
    dhoo, dhov, dhvo, dhvv = dh[o, o], dh[o, v], dh[v, o], dh[v, v]
    for blk, d in ((dB.oo, dhoo), (dB.ov, dhov), (dB.vo, dhvo)):
        _set(blk, every, (-2.0) * C('pq,Q->Qpq', d, J0))
    tr = (C('ij,Qij->Q', dhoo, Boo) + C('ia,Qia->Q', dhov, Bov) + C('ai,Qai->Q', dhvo, Bvo)
          + raw(Bs.raw.pq, dhvv))
    dB.oo = _diag_add(dB.oo, idx, (-2.0) * tr)
    _set(dB.oo, every, C('iq,Qkq->Qik', dhoo, Boo) + C('ib,Qkb->Qik', dhov, Bov))
    _set(dB.vo, every, C('aq,Qkq->Qak', dhvo, Boo) + C('ab,Qkb->Qak', dhvv, Bov))
    _set(dB.oo, every, C('Qjk,jq->Qkq', Boo, dhoo) + C('Qak,aq->Qkq', Bvo, dhvo))
    _set(dB.ov, every, C('Qjk,jb->Qkb', Boo, dhov) + C('Qak,ab->Qkb', Bvo, dhvv))
    # the virtual-virtual block, spin-summed: the dressing's (dS/dB^_vv, and dS/dB^_vo t1^T) and -2 J0 dh_vv with
    # dh_vv = dF_vo t1^T + beta (dF_vv = 0), the last two one term
    for term in dBs.vv:
        dB.vv.append(VV(term.q, term.P, term.side, cb, ct))
    dB.vv.append(VV(t1, Pvo, 'first', cb, ct))
    del dBs, Pvo

    # ---- dS/dt2 without the doubles residual's D2 w2 term, as pair sums (alpha blocks, not projected) -------------
    aa, ab = PairSum(), PairSum()
    if energy_weight != 0.0:
        bov = Bov.transpose(2, 1, 0)                          # [a, i, Q]
        aa.add(0.5 * energy_weight, bov, bov)
        ab.add(energy_weight, bov, bov)
    if w1 is not None:
        bovt = Bov.transpose(2, 1, 0)
        fov = F[o, v].T[:, :, None]                           # [e, m, 1]
        aa.add(1.0, w1[:, :, None], fov)
        aa.add(1.0, dY.transpose(1, 2, 0), bovt)
        ab.add(1.0, w1[:, :, None], Fb[o, v].T[:, :, None])
        ab.add(1.0, dY.transpose(1, 2, 0), bovt)
        # the beta iteration's alpha-beta writes: pairT(beta(d2mx))[a, b, i, j] = beta(w1)[b, j] F[i, a] + ...
        ab.add(1.0, fov, beta(w1, s)[:, :, None])
        ab.add(1.0, bovt, beta(dY, s).transpose(1, 2, 0))
    return dt1, df, dB, (aa, ab)


def _set(acc, ix, val):
    """acc with val added into its block ix (in place on acc's arrays)."""
    acc.b[ix] += val.b
    if val.t is not None:
        if acc.t is None:
            acc.t = np.zeros_like(acc.b)
        acc.t[ix] += val.t
    return acc


def _spin_sum(x, cb, ct):
    """x + beta(x) in place on x's arrays: each part times 1 + its sign, 2 x (= x + x) or zero (= x - x)."""
    for c, a in ((cb, x.b), (ct, x.t)):
        if a is not None:
            if c == 0.0:
                a.fill(0.0)
            else:
                a *= c
    return x


def _diag_add(acc, idx, val):
    """acc[:, k, k] += val[:] for the occupied k."""
    acc.b[:, idx, idx] += val.b[:, None]
    if val.t is not None:
        if acc.t is None:
            acc.t = np.zeros_like(acc.b)
        acc.t[:, idx, idx] += val.t[:, None]
    return acc


def _stack_occ(parts, shape, p, axis):
    out = zeros(shape, p)
    for k0, k1, x in parts:
        ix = [slice(None)] * len(shape)
        ix[axis] = slice(k0, k1)
        out = _set(out, tuple(ix), x)
    return out
