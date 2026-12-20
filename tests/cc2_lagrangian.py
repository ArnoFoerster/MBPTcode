"""The RI-CC2 Lagrangian in spin blocks, explicit and dense, with its hand-written reverse pass: the test oracle of the
folded CC2 Lagrangian (src.gradients.cc2.folded_lagrangian, the production route), which is its closed-shell form with
the doubles made per occupied tile.

One scalar carries every CC2 derivative:

    S(t; f, B) = E_c(t; f, B) + w . Omega(t; f, B),

t = (t1a, t1b, t2aa, t2ab, t2bb) the CC2 amplitudes, w the same blocks of multipliers, f the active Fock matrix
(n x n) and B[Q, p, q] the active MO DF factors (symmetric in p, q). `reverse` returns dS/dt, dS/df and dS/dB at fixed
w. Everything is plain sums over the full spin-block arrays (the "block metric": w . Omega = sum over every element
of every block), t1 (vir, occ) and t2[a, b, i, j] (a <- i, b <- j; aaaa and bbbb antisymmetric, abab with a, i alpha).

The Hamiltonian (RI-CC2; Christiansen, Koch, Jorgensen, CPL 243, 409 (1995); Haettig, Weigend, JCP 113, 5154
(2000)). The bare one-body part is h = f - G[B], G[B]_pq = sum_Q [2 B_pq sum_k B_kk - sum_k B_pk B_kq] over the
active occupied k, so that the DF Fock matrix of the reference is f itself (dfbase.space.core_hamiltonian). T1 enters
by dressing: with T the n x n matrix holding t1 in its (vir, occ) block, per spin s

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

The doubles Jacobian block is diagonal for a canonical f (A_22 = D2 = e_a + e_b - e_i - e_j), but the reverse pass
keeps the general f, so dS/df has its occupied-occupied and virtual-virtual off-diagonal parts.

Every function takes real or complex arrays and never conjugates: a complex step t + i eps R through `reverse` gives
the directional derivative of the reverse pass along R exactly (to O(eps^2)), which is how the Jacobian's second
derivatives (the excited-state Lagrangian <L| A(t) |R>) are taken in the dense oracle (tests/cc2_dense.py).

drivers.ee conventions: its singlet/triplet vectors (r1, r2 = (aaaa, abab)) map to the blocks by the spin-flip parity
s (r1b = s r1, r2bb = s r2aa); its left vectors (determinant metric <L|X> = 2 l1.x1 + 1/2 l2aa.x2aa + l2ab.x2ab) to
the block metric as l1 -> (l1, s l1), l2aa -> l2aa / 4 (both same-spin blocks), l2ab -> l2ab (`from_ee_left`).
"""
from dataclasses import dataclass

import numpy as np
from opt_einsum import contract


@dataclass
class Amplitudes:
    """Spin blocks t1a, t1b (v, o) and t2aa, t2ab, t2bb (v, v, o, o) of CC2 amplitudes, multipliers or vectors."""
    t1a: np.ndarray
    t1b: np.ndarray
    t2aa: np.ndarray
    t2ab: np.ndarray
    t2bb: np.ndarray

    def blocks(self):
        return (self.t1a, self.t1b, self.t2aa, self.t2ab, self.t2bb)

    def map(self, fn, other=None):
        if other is None:
            return Amplitudes(*[fn(x) for x in self.blocks()])
        return Amplitudes(*[fn(x, y) for x, y in zip(self.blocks(), other.blocks())])

    def __add__(self, other):
        return self.map(lambda x, y: x + y, other)

    def __sub__(self, other):
        return self.map(lambda x, y: x - y, other)

    def scale(self, c):
        return self.map(lambda x: c * x)

    def dot(self, other):
        """Block metric: the plain sum over every element of every block (no conjugation)."""
        return sum(np.sum(x * y) for x, y in zip(self.blocks(), other.blocks()))

    def ravel(self):
        return np.concatenate([x.ravel() for x in self.blocks()])

    def like(self, vec):
        out, k = [], 0
        for x in self.blocks():
            out.append(vec[k:k + x.size].reshape(x.shape))
            k += x.size
        return Amplitudes(*out)

    @property
    def real(self):
        return self.map(np.real)

    @property
    def imag(self):
        return self.map(np.imag)

    def project(self):
        """The same-spin doubles projected on the antisymmetric ones, (1 - P_ab)(1 - P_ij) / 4: a derivative with
        respect to every element of t2aa, t2bb restricted to antisymmetric variations."""
        def anti(x):
            x = 0.5 * (x - x.transpose(0, 1, 3, 2))
            return 0.5 * (x - x.transpose(1, 0, 2, 3))
        return Amplitudes(self.t1a, self.t1b, anti(self.t2aa), self.t2ab, anti(self.t2bb))


def zeros(no, nv, dtype=float):
    return Amplitudes(np.zeros((nv, no), dtype), np.zeros((nv, no), dtype), np.zeros((nv, nv, no, no), dtype),
                      np.zeros((nv, nv, no, no), dtype), np.zeros((nv, nv, no, no), dtype))


def singlet(t1, t2ab):
    """Blocks of a singlet (closed-shell) amplitude set: t2aa = t2ab - t2ab(a <-> b)."""
    t2aa = t2ab - t2ab.transpose(1, 0, 2, 3)
    return Amplitudes(t1, t1, t2aa, t2ab, t2aa)


def from_ee_right(r1, r2, s):
    """Blocks of an drivers.ee right vector (r1, (r2aa, r2ab)) of spin-flip parity s."""
    return Amplitudes(r1, s * r1, r2[0], r2[1], s * r2[0])


def from_ee_left(l1, l2, s):
    """Blocks of an drivers.ee left vector in the block metric (module docstring)."""
    return Amplitudes(l1, s * l1, 0.25 * l2[0], l2[1], 0.25 * s * l2[0])


def swap(x):
    """alpha <-> beta: (t1b, t1a, t2bb, t2ab(b, a, j, i), t2aa)."""
    return Amplitudes(x.t1b, x.t1a, x.t2bb, x.t2ab.transpose(1, 0, 3, 2), x.t2aa)


def _tmat(t1, n):
    no = t1.shape[1]
    t = np.zeros((n, n), dtype=t1.dtype)
    t[no:, :no] = t1
    return t


def spin_fock(f):
    """{'a': f_alpha, 'b': f_beta} of a spin-free f (n, n) or a pair (f_alpha, f_beta)."""
    if isinstance(f, (tuple, list)):
        return {'a': f[0], 'b': f[1]}
    return {'a': f, 'b': f}


def core_g(B, no):
    """G[B]_pq = sum_Q [2 B_pq sum_k B_kk - sum_k B_pk B_kq] over the occupied k (both spins)."""
    o = slice(0, no)
    J = contract('Qkk->Q', B[:, o, o])
    return 2.0 * contract('Qpq,Q->pq', B, J) - contract('Qpk,Qkq->pq', B[:, :, o], B[:, o, :])


class Forward:
    """The intermediates of S at (t; f, B) that the reverse pass reuses."""

    def __init__(self, t, f, B, no):
        self.t, self.B, self.no = t, B, no
        self.fs = spin_fock(f)
        self.f = self.fs['a']
        n = self.f.shape[0]
        self.n, self.nv = n, n - no
        o, v = slice(0, no), slice(no, n)
        self.o, self.v = o, v
        G = core_g(B, no)
        # the bare one-body part of each spin (f_alpha and f_beta differ only under a spin-dependent perturbation)
        self.hsp = {s: self.fs[s] - G for s in 'ab'}
        eye = np.eye(n)
        self.T = {'a': _tmat(t.t1a, n), 'b': _tmat(t.t1b, n)}
        self.Bs, self.hs, self.J = {}, {}, {}
        for s in 'ab':
            c, d = eye - self.T[s], eye + self.T[s]
            self.Bs[s] = contract('pr,Qrs,sq->Qpq', c, B, d)
            self.hs[s] = c @ self.hsp[s] @ d
            self.J[s] = contract('Qkk->Q', self.Bs[s][:, o, o])
        self.Jt = self.J['a'] + self.J['b']
        self.F = {s: self.hs[s] + contract('Qpq,Q->pq', self.Bs[s], self.Jt)
                  - contract('Qpk,Qkq->pq', self.Bs[s][:, :, o], self.Bs[s][:, o, :]) for s in 'ab'}
        # Y of each spin (module docstring); for beta through the alpha <-> beta swap of t
        tb = swap(t)
        self.Y = {'a': self._y(t, self.Bs['a'], self.Bs['b']), 'b': self._y(tb, self.Bs['b'], self.Bs['a'])}

    def _y(self, t, Bown, Bother):
        o, v = self.o, self.v
        return contract('xfym,Qmf->Qxy', t.t2aa, Bown[:, o, v]) + contract('xfym,Qmf->Qxy', t.t2ab, Bother[:, o, v])

    def singles(self, s):
        """Omega1 of spin s ('a' or 'b')."""
        o, v = self.o, self.v
        t = self.t if s == 'a' else swap(self.t)
        own, oth = s, 'b' if s == 'a' else 'a'
        Fo, Fx, Bo, Y = self.F[own], self.F[oth], self.Bs[own], self.Y[own]
        return (Fo[v, o] + contract('me,aeim->ai', Fo[o, v], t.t2aa) + contract('me,aeim->ai', Fx[o, v], t.t2ab)
                + contract('Qae,Qei->ai', Bo[:, v, v], Y) - contract('Qam,Qmi->ai', Y, Bo[:, o, o]))

    def doubles(self):
        """(Omega2aa, Omega2ab, Omega2bb)."""
        o, v = self.o, self.v
        fs = self.fs

        def ff(x, sa, sb):
            # a, i of spin sa; b, j of spin sb
            return (contract('ac,cbij->abij', fs[sa][v, v], x) + contract('bc,acij->abij', fs[sb][v, v], x)
                    - contract('ki,abkj->abij', fs[sa][o, o], x) - contract('kj,abik->abij', fs[sb][o, o], x))
        Ba, Bb = self.Bs['a'][:, v, o], self.Bs['b'][:, v, o]
        caa = contract('Qai,Qbj->abij', Ba, Ba)
        cbb = contract('Qai,Qbj->abij', Bb, Bb)
        cab = contract('Qai,Qbj->abij', Ba, Bb)
        return (caa - caa.transpose(0, 1, 3, 2) + ff(self.t.t2aa, 'a', 'a'), cab + ff(self.t.t2ab, 'a', 'b'),
                cbb - cbb.transpose(0, 1, 3, 2) + ff(self.t.t2bb, 'b', 'b'))

    def residual(self):
        d = self.doubles()
        return Amplitudes(self.singles('a'), self.singles('b'), d[0], d[1], d[2])

    def energy(self):
        """E_c (module docstring)."""
        o, v = self.o, self.v
        t, B, fs = self.t, self.B, self.fs
        Bov = B[:, o, v]
        e = np.sum(fs['a'][o, v] * t.t1a.T) + np.sum(fs['b'][o, v] * t.t1b.T)
        X = contract('Qia,ai->Q', Bov, t.t1a + t.t1b)
        e = e + 0.5 * np.sum(X * X)
        for t1 in (t.t1a, t.t1b):
            K = contract('Qib,bj->Qij', Bov, t1)
            e = e - 0.5 * contract('Qij,Qji->', K, K)
        W = 0.5 * (t.t2aa + t.t2bb) + t.t2ab
        return e + contract('Qia,Qjb,abij->', Bov, Bov, W)


def residual(t, f, B, no):
    return Forward(t, f, B, no).residual()


def energy(t, f, B, no):
    return Forward(t, f, B, no).energy()


def reverse(t, w, f, B, no, energy_weight=1.0, fw=None, factored=False):
    """(dS/dt (Amplitudes, every element), dS/df (n, n), dS/dB (naux, n, n)) of S = energy_weight E_c + w . Omega at
    fixed w (module docstring). Real or complex alike, no conjugation. dS/dt is not projected (Amplitudes.project
    restricts it to antisymmetric same-spin variations). f is spin-free (n, n), or (f_alpha, f_beta), and then
    dS/df is the pair (dS/df_alpha, dS/df_beta): a spin-free perturbation X has dS = X . (dS/df_a + dS/df_b), the
    Ms = 0 spin perturbation (alpha minus beta) X . (dS/df_a - dS/df_b).

    factored=True appends (y, X): the virtual-virtual block of dS/dB in the tiled force's factored form, up to a
    transpose of (a, b) (the force reads it symmetrized),

        dS/dB_Q,ab ~ sum_m y[m, a] X[m, b, Q],   y = [w1a^T; w1b^T; t1a^T; t1b^T]  (4 no, nv),

    the singles' B^_vv Y term (X = Y) and the dressing's and core Hamiltonian's (B^_vo and f_vo against t1)."""
    if fw is None:
        fw = Forward(t, f, B, no)
    o, v, n = fw.o, fw.v, fw.n
    fs = fw.fs
    dtype = np.result_type(*t.blocks(), *w.blocks(), fs['a'], fs['b'], B)
    dt = Amplitudes(*[np.zeros(x.shape, dtype) for x in t.blocks()])
    dfs = {s: np.zeros((n, n), dtype) for s in 'ab'}
    dB = np.zeros(B.shape, dtype)
    dBs = {s: np.zeros_like(dB) for s in 'ab'}
    dF = {s: np.zeros((n, n), dtype) for s in 'ab'}
    Bov = B[:, o, v]

    # ---- energy -------------------------------------------------------------------------------------------------
    if energy_weight != 0.0:
        c = energy_weight
        dfs['a'][o, v] += c * t.t1a.T
        dfs['b'][o, v] += c * t.t1b.T
        dt.t1a += c * fs['a'][o, v].T
        dt.t1b += c * fs['b'][o, v].T
        X = contract('Qia,ai->Q', Bov, t.t1a + t.t1b)
        dX = c * X
        for blk in ('t1a', 't1b'):
            getattr(dt, blk)[...] += contract('Q,Qia->ai', dX, Bov)
        dB[:, o, v] += contract('Q,ai->Qia', dX, t.t1a + t.t1b)
        for blk in ('t1a', 't1b'):
            t1 = getattr(t, blk)
            K = contract('Qib,bj->Qij', Bov, t1)
            dK = -c * K.transpose(0, 2, 1)
            dB[:, o, v] += contract('Qij,bj->Qib', dK, t1)
            getattr(dt, blk)[...] += contract('Qib,Qij->bj', Bov, dK)
        W = 0.5 * (t.t2aa + t.t2bb) + t.t2ab
        I = contract('Qia,Qjb->abij', Bov, Bov)
        dt.t2aa += 0.5 * c * I
        dt.t2bb += 0.5 * c * I
        dt.t2ab += c * I
        dB[:, o, v] += c * (contract('Qjb,abij->Qia', Bov, W) + contract('Qjb,baji->Qia', Bov, W))

    # ---- doubles ------------------------------------------------------------------------------------------------
    for blk, sa, sb in (('t2aa', 'a', 'a'), ('t2ab', 'a', 'b'), ('t2bb', 'b', 'b')):
        x, wx = getattr(t, blk), getattr(w, blk)
        getattr(dt, blk)[...] += (contract('ac,abij->cbij', fs[sa][v, v], wx)
                                  + contract('bc,abij->acij', fs[sb][v, v], wx)
                                  - contract('ki,abij->abkj', fs[sa][o, o], wx)
                                  - contract('kj,abij->abik', fs[sb][o, o], wx))
        dfs[sa][v, v] += contract('abij,cbij->ac', wx, x)
        dfs[sb][v, v] += contract('abij,acij->bc', wx, x)
        dfs[sa][o, o] -= contract('abij,abkj->ki', wx, x)
        dfs[sb][o, o] -= contract('abij,abik->kj', wx, x)
    for s, wx in (('a', w.t2aa), ('b', w.t2bb)):
        wA = wx - wx.transpose(0, 1, 3, 2)
        Bvo = fw.Bs[s][:, v, o]
        dBs[s][:, v, o] += contract('abij,Qbj->Qai', wA, Bvo) + contract('baji,Qbj->Qai', wA, Bvo)
    dBs['a'][:, v, o] += contract('abij,Qbj->Qai', w.t2ab, fw.Bs['b'][:, v, o])
    dBs['b'][:, v, o] += contract('abij,Qai->Qbj', w.t2ab, fw.Bs['a'][:, v, o])

    # ---- singles ------------------------------------------------------------------------------------------------
    for s in 'ab':
        oth = 'b' if s == 'a' else 'a'
        ts = t if s == 'a' else swap(t)
        w1 = w.t1a if s == 'a' else w.t1b
        Bo, Bx = fw.Bs[s], fw.Bs[oth]
        Y = fw.Y[s]
        dF[s][v, o] += w1
        dF[s][o, v] += contract('ai,aeim->me', w1, ts.t2aa)
        dF[oth][o, v] += contract('ai,aeim->me', w1, ts.t2ab)
        d2aa = contract('ai,me->aeim', w1, fw.F[s][o, v])
        d2mx = contract('ai,me->aeim', w1, fw.F[oth][o, v])
        dBs[s][:, v, v] += contract('ai,Qei->Qae', w1, Y)
        dBs[s][:, o, o] -= contract('Qam,ai->Qmi', Y, w1)
        dY = contract('Qae,ai->Qei', Bo[:, v, v], w1) - contract('ai,Qmi->Qam', w1, Bo[:, o, o])
        d2aa = d2aa + contract('Qxy,Qmf->xfym', dY, Bo[:, o, v])
        d2mx = d2mx + contract('Qxy,Qmf->xfym', dY, Bx[:, o, v])
        dBs[s][:, o, v] += contract('Qxy,xfym->Qmf', dY, ts.t2aa)
        dBs[oth][:, o, v] += contract('Qxy,xfym->Qmf', dY, ts.t2ab)
        if s == 'a':
            dt.t2aa += d2aa
            dt.t2ab += d2mx
        else:
            dt.t2bb += d2aa
            dt.t2ab += d2mx.transpose(1, 0, 3, 2)

    # ---- Fock of each spin --------------------------------------------------------------------------------------
    dhs = {}
    dJt = sum(contract('pq,Qpq->Q', dF[s], fw.Bs[s]) for s in 'ab')
    for s in 'ab':
        Bsx = fw.Bs[s]
        dhs[s] = dF[s]
        dBs[s] += contract('pq,Q->Qpq', dF[s], fw.Jt)
        idx = np.arange(fw.no)
        dBs[s][:, idx, idx] += dJt[:, None]
        dBs[s][:, :, o] -= contract('pq,Qkq->Qpk', dF[s], Bsx[:, o, :])
        dBs[s][:, o, :] -= contract('Qpk,pq->Qkq', Bsx[:, :, o], dF[s])

    if factored:
        J0 = contract('Qkk->Q', B[:, o, o])
        ys, Xs = [w.t1a.T, w.t1b.T, t.t1a.T, t.t1b.T], [fw.Y['a'].transpose(2, 1, 0), fw.Y['b'].transpose(2, 1, 0)]
        for s in 'ab':
            Xs.append(dBs[s][:, v, o].transpose(2, 1, 0) - 2.0 * dF[s][v, o].T[:, :, None] * J0[None, None, :])
        vv = (np.concatenate(ys), np.concatenate(Xs))

    # ---- dressing -----------------------------------------------------------------------------------------------
    eye = np.eye(n)
    dh = np.zeros_like(dfs['a'])
    for s, blk in (('a', 't1a'), ('b', 't1b')):
        T = fw.T[s]
        c, d = eye - T, eye + T
        dB += contract('pr,Qpq,sq->Qrs', c, dBs[s], d)
        dT = (-contract('Qpq,Qrq->pr', dBs[s], contract('Qrs,sq->Qrq', B, d))
              + contract('Qpr,Qpq->rq', contract('pr,Qrs->Qps', c, B), dBs[s]))
        dhsp = c.T @ dhs[s] @ d.T
        dfs[s] += dhsp
        dh += dhsp
        dT = dT - dhs[s] @ (fw.hsp[s] @ d).T + (c @ fw.hsp[s]).T @ dhs[s]
        getattr(dt, blk)[...] += dT[v, o]

    # ---- h_s = f_s - G[B] ---------------------------------------------------------------------------------------
    df = (dfs['a'], dfs['b']) if isinstance(f, (tuple, list)) else dfs['a'] + dfs['b']
    J0 = contract('Qkk->Q', B[:, o, o])
    dB -= 2.0 * contract('pq,Q->Qpq', dh, J0)
    idx = np.arange(fw.no)
    dB[:, idx, idx] -= 2.0 * contract('pq,Qpq->Q', dh, B)[:, None]
    dB[:, :, o] += contract('pq,Qkq->Qpk', dh, B[:, o, :])
    dB[:, o, :] += contract('Qpk,pq->Qkq', B[:, :, o], dh)
    if factored:
        return dt, df, dB, vv
    return dt, df, dB
