"""Determinant-space oracle for closed-shell CCSD, EOM-CCSD, CC3 and CCSDR(3) excitation energies of a tiny molecule.

Everything is built from second-quantized operators on the Ms = 0 determinants (alpha string x beta string), with
no coupled-cluster algebra: H from h and (pq|rs), excitation operators as products of spin-conserving E_ai, the
similarity transforms applied to vectors, projections <mu| = (tau_mu |0>)^T. Spin-orbital amplitudes (one per
determinant), so singlets and triplets come out together; a root's spin is read from its singles.

    H^ = exp(-T1) H exp(T1)
    CCSD  Omega_mu = <mu| H^ + [H^, T2] + 1/2 [[H^, T2], T2] |0>          (mu = singles, doubles)
    CC3   the same + <mu|[H^, T3]|0>,  <mu_3| [F, T3] + [H^, T2] |0> = 0
Jacobians are the exact directional derivatives of these residuals (d H^ = [H^, X1]). CCSDR(3) on the EOM-CCSD pair
(R, L), <L|R> = 1, at the CCSD T1, T2 and T3 = T3[CCSD]:
    w = <L|A_SD,SD|R> + <L|A_SD,T (w - D3)^-1 A_T,SD|R> + <L|(d/dT A^CCSD_SD,SD) dT|R>,   dT = -<mu|[H^, T3]|0>/D,
A_SD,SD and the triples blocks those of the CC3 Jacobian at these amplitudes, the last term the first-order feedback
of T3 into the CCSD ground state (a numerical derivative, Richardson-extrapolated).
"""
import itertools

import numpy as np
import scipy.linalg
import scipy.sparse as sp


def _strings(n, k):
    return [sum(1 << p for p in occ) for occ in itertools.combinations(range(n), k)]


def _one_body(strs, index, p, q):
    """a+_p a_q on the strings (creators ordered by orbital index)."""
    rows, cols, vals = [], [], []
    for j, s in enumerate(strs):
        if not (s >> q) & 1:
            continue
        s1 = s ^ (1 << q)
        if (s1 >> p) & 1:
            continue
        sign = (-1) ** bin(s & ((1 << q) - 1)).count('1') * (-1) ** bin(s1 & ((1 << p) - 1)).count('1')
        rows.append(index[s1 | (1 << p)])
        cols.append(j)
        vals.append(sign)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(strs),) * 2)


class DeterminantCC:
    """h (n, n) and eri (pq|rs) in the canonical MO basis of a closed-shell determinant with no doubly occupied
    orbitals, eps the orbital energies (diag of its Fock matrix)."""

    def __init__(self, h, eri, eps, no):
        n = h.shape[0]
        self.n, self.no, self.eps = n, no, np.asarray(eps)
        strs = _strings(n, no)
        index = {s: i for i, s in enumerate(strs)}
        ns = len(strs)
        one = sp.identity(ns, format='csr')
        e1 = [[_one_body(strs, index, p, q) for q in range(n)] for p in range(n)]
        # spin-orbital E (sigma, p, q): alpha acts on the left string, beta on the right one (an even number of
        # alpha creators passed: no sign)
        self.e = {(0, p, q): sp.kron(e1[p][q], one, format='csr') for p in range(n) for q in range(n)}
        self.e.update({(1, p, q): sp.kron(one, e1[p][q], format='csr') for p in range(n) for q in range(n)})
        es = [[self.e[0, p, q] + self.e[1, p, q] for q in range(n)] for p in range(n)]
        ham = sum(h[p, q] * es[p][q] for p in range(n) for q in range(n))
        for p in range(n):
            for q in range(n):
                g = sum(eri[p, q, r, s] * es[r][s] for r in range(n) for s in range(n))
                ham = ham + 0.5 * (es[p][q] @ g)
                ham = ham - 0.5 * sum(eri[p, q, q, s] * es[p][s] for s in range(n))
        self.h = ham.toarray()
        self.dim = ns * ns
        self.ref = np.zeros(self.dim)
        self.ref[index[(1 << no) - 1] * ns + index[(1 << no) - 1]] = 1.0
        self._excitations()

    def _excitations(self):
        """Spin-conserving excitations by rank: operators, their determinant index and sign, denominators."""
        n, no = self.n, self.no
        occ = [(s, i) for s in (0, 1) for i in range(no)]
        vir = [(s, a) for s in (0, 1) for a in range(no, n)]
        self.ops, self.det, self.sign, self.den, self.rank = [], [], [], [], []
        for k in (1, 2, 3):
            for oset in itertools.combinations(occ, k):
                for vset in itertools.combinations(vir, k):
                    if sorted(s for s, _ in oset) != sorted(s for s, _ in vset):
                        continue
                    # pair each occupied spin orbital with a virtual one of its spin (first free, in order)
                    left, pairs = list(vset), []
                    for s, i in oset:
                        a = next(x for x in left if x[0] == s)
                        left.remove(a)
                        pairs.append((s, a[1], i))
                    op = self.e[pairs[0]]
                    for p in pairs[1:]:
                        op = op @ self.e[p]
                    v = op @ self.ref
                    d = int(np.flatnonzero(v)[0])
                    self.ops.append(op)
                    self.det.append(d)
                    self.sign.append(v[d])
                    self.den.append(sum(self.eps[a] for _, a in vset) - sum(self.eps[i] for _, i in oset))
                    self.rank.append(k)
        self.det, self.sign = np.array(self.det), np.array(self.sign)
        self.den, self.rank = np.array(self.den), np.array(self.rank)
        self.sl = {k: np.flatnonzero(self.rank == k) for k in (1, 2, 3)}
        self.sd = np.flatnonzero(self.rank < 3)

    # ---- operators -------------------------------------------------------------------------------------------
    def op(self, amp, rank):
        idx = self.sl[rank]
        return sum((amp[m] * self.ops[m] for m in idx if amp[m] != 0.0), sp.csr_matrix((self.dim, self.dim)))

    def proj(self, v, idx=None):
        idx = np.arange(len(self.det)) if idx is None else idx
        return self.sign[idx] * v[self.det[idx]]

    def hhat(self, t1):
        """v -> H^ v = exp(-T1) H exp(T1) v (the exponentials as their finite series: T1 is nilpotent)."""
        t = self.op(t1, 1)

        def expo(sign, v):
            out, term = v.copy(), v
            for k in range(1, 2 * self.no + 1):
                term = sign * (t @ term) / k
                out += term
            return out
        return lambda v: expo(-1.0, self.h @ expo(1.0, v))

    # ---- residuals and Jacobian products ------------------------------------------------------------------------
    @staticmethod
    def _c(a, b):
        """[A, B] for callables on vectors."""
        return lambda v: a(b(v)) - b(a(v))

    def residual(self, amp, cc3):
        """(Omega over every excitation) at amplitudes amp (singles, doubles, triples); cc3=False: CCSD (the triples
        rows and T3 are ignored)."""
        h = self.hhat(amp)
        t2 = self.op(amp, 2)
        t2f = lambda v: t2 @ v
        ht2 = self._c(h, t2f)
        out = h(self.ref) + ht2(self.ref) + 0.5 * self._c(ht2, t2f)(self.ref)
        r = self.proj(out)
        if cc3:
            t3 = self.op(amp, 3)
            r += self.proj(self._c(h, lambda v: t3 @ v)(self.ref))
            r[self.sl[3]] = self.den[self.sl[3]] * amp[self.sl[3]] + self.proj(ht2(self.ref), self.sl[3])
        else:
            r[self.sl[3]] = 0.0
        return r

    def jacobian(self, amp, cc3, columns=None):
        """Dense Jacobian dOmega/dt (CC3, or the CCSD rows and columns with T3 terms dropped when cc3=False)."""
        h = self.hhat(amp)
        t2, t3 = self.op(amp, 2), self.op(amp, 3)
        t2f, t3f = (lambda v: t2 @ v), (lambda v: t3 @ v)
        cols = np.arange(len(self.det)) if columns is None else columns
        if not cc3:
            cols = [c for c in cols if self.rank[c] < 3]
        out = np.zeros((len(self.det), len(cols)))
        for n, c in enumerate(cols):
            x = self.ops[c]
            xf = lambda v: x @ v
            k = self.rank[c]
            v = np.zeros(self.dim)
            if k == 1:
                dh = self._c(h, xf)
                dht2 = self._c(dh, t2f)
                v += dh(self.ref) + dht2(self.ref) + 0.5 * self._c(dht2, t2f)(self.ref)
                if cc3:
                    v += self._c(dh, t3f)(self.ref)
            elif k == 2:
                hx = self._c(h, xf)
                v += hx(self.ref) + self._c(hx, t2f)(self.ref)
            else:
                v += self._c(h, xf)(self.ref)
            col = self.proj(v)
            if cc3:
                if k == 3:
                    col[self.sl[3]] = 0.0
                    col[c] = self.den[c]
                elif k == 1:
                    col[self.sl[3]] = self.proj(self._c(self._c(h, xf), t2f)(self.ref), self.sl[3])
                else:
                    col[self.sl[3]] = self.proj(self._c(h, xf)(self.ref), self.sl[3])
            else:
                col[self.sl[3]] = 0.0
            out[:, n] = col
        return out

    def jvec_ccsd(self, amp, x):
        """The CCSD Jacobian at amp (singles, doubles) times x over every excitation (its triples ignored): the
        directional derivative of the CCSD residual, projected on the singles and doubles."""
        h = self.hhat(amp)
        t2, x1, x2 = self.op(amp, 2), self.op(x, 1), self.op(x, 2)
        t2f, x1f, x2f = (lambda v: t2 @ v), (lambda v: x1 @ v), (lambda v: x2 @ v)
        dh = self._c(h, x1f)
        dht2 = self._c(dh, t2f)
        hx = self._c(h, x2f)
        v = dh(self.ref) + dht2(self.ref) + 0.5 * self._c(dht2, t2f)(self.ref) + hx(self.ref) + \
            self._c(hx, t2f)(self.ref)
        return self.proj(v, self.sd)

    # ---- solvers ---------------------------------------------------------------------------------------------
    def ground(self, cc3, tol=1e-11, max_cycle=500):
        """CCSD or CC3 amplitudes (Jacobi + DIIS); the CC3 T3 solved exactly at every step."""
        amp = np.zeros(len(self.det))
        hist, err = [], []
        for _ in range(max_cycle):
            if cc3:
                amp[self.sl[3]] -= self.residual(amp, True)[self.sl[3]] / self.den[self.sl[3]]
            r = self.residual(amp, cc3)
            r[self.sl[3]] = 0.0
            if np.max(np.abs(r)) < tol:
                return amp
            new = amp - r / self.den
            hist.append(new[self.sd])
            err.append((new - amp)[self.sd])
            hist, err = hist[-8:], err[-8:]
            m = len(hist)
            b = -np.ones((m + 1, m + 1))
            b[m, m] = 0.0
            b[:m, :m] = np.array([[e1 @ e2 for e2 in err] for e1 in err])
            c = np.linalg.solve(b, np.r_[np.zeros(m), -1.0])[:m]
            amp[self.sd] = sum(ci * hi for ci, hi in zip(c, hist))
        raise RuntimeError('ground state not converged')

    def spin_of(self, x):
        """'singlet' or 'triplet' from the singles of a vector over the singles and doubles."""
        s1 = self.sl[1]
        a = {(int(i), int(j)): x[m] for m, (i, j) in zip(s1, self._single_labels())}
        sym = sum(abs(a[0, k] - a[1, k]) for k in range(len(s1) // 2))
        anti = sum(abs(a[0, k] + a[1, k]) for k in range(len(s1) // 2))
        return 'singlet' if sym < anti else 'triplet'

    def _single_labels(self):
        """(spin, pair index) of each single, the pair index equal for the alpha and beta single of one ai."""
        n, no = self.n, self.no
        out = []
        for s in (0, 1):
            for i in range(no):
                for a in range(no, n):
                    out.append((s, i * (n - no) + a - no))
        return out

    def lowest(self, a, nroots=1):
        """{spin: [(w, R, L)]} the lowest singles-dominated roots of each spin of the SD matrix a, <L|R> = 1."""
        w, vl, vr = scipy.linalg.eig(a, left=True, right=True)
        out = {'singlet': [], 'triplet': []}
        for k in np.argsort(w.real):
            r = vr[:, k].real
            if np.linalg.norm(r[:len(self.sl[1])]) ** 2 < 0.5 * np.linalg.norm(r) ** 2:
                continue
            spin = self.spin_of(r)
            if len(out[spin]) < nroots:
                lv = vl[:, k].real
                out[spin].append((w[k].real, r, lv / (lv @ r)))
        return out

    def excitation_energies(self, nroots=1):
        """{method: {spin: [w]}} for eom_ccsd, ccsdr3 (with its 'ccsdr3_feedback' part) and cc3."""
        res = {}
        t = self.ground(False)
        ns, nd = len(self.sl[1]), len(self.sd)
        a_ccsd = self.jacobian(t, False)[np.ix_(self.sd, range(nd))]
        eom = self.lowest(a_ccsd, nroots)
        res['eom_ccsd'] = {s: [x[0] for x in v] for s, v in eom.items()}
        # T3[CCSD] and the CC3-form Jacobian at the CCSD amplitudes
        t[self.sl[3]] = -self.residual(t, True)[self.sl[3]] / self.den[self.sl[3]]
        j = self.jacobian(t, True)
        tr = self.sl[3]
        a_sdsd, a_sdt, a_tsd = j[np.ix_(self.sd, self.sd)], j[np.ix_(self.sd, tr)], j[np.ix_(tr, self.sd)]
        d3 = self.den[tr]
        # feedback of T3 into the CCSD ground state
        dt = np.zeros_like(t)
        r = self.residual(t, True) - self.residual(np.where(self.rank < 3, t, 0.0), False)
        dt[self.sd] = -r[self.sd] / self.den[self.sd]
        res['ccsdr3'], res['ccsdr3_feedback'] = {}, {}
        for spin, roots in eom.items():
            res['ccsdr3'][spin], res['ccsdr3_feedback'][spin] = [], []
            for _, rv, lv in roots:
                rfull = np.zeros(len(self.det))
                rfull[self.sd] = rv

                def e(hstep):
                    return lv @ self.jvec_ccsd(np.where(self.rank < 3, t + hstep * dt, 0.0), rfull)
                h = 1e-3
                d1, d2 = (e(h) - e(-h)) / (2 * h), (e(h / 2) - e(-h / 2)) / h
                fb = (4 * d2 - d1) / 3
                e0 = lv @ a_sdsd @ rv + fb
                u, v = lv @ a_sdt, a_tsd @ rv
                w = e0
                for _ in range(100):
                    g = e0 + np.sum(u * v / (w - d3)) - w
                    if abs(g) < 1e-13:
                        break
                    w -= g / (-np.sum(u * v / (w - d3) ** 2) - 1.0)
                res['ccsdr3'][spin].append(w)
                res['ccsdr3_feedback'][spin].append(fb)
        # CC3: the full Jacobian at the CC3 amplitudes, its lowest singles-dominated roots of each spin
        t3 = self.ground(True)
        w, vr = scipy.linalg.eig(self.jacobian(t3, True))
        res['cc3'] = {'singlet': [], 'triplet': []}
        for k in np.argsort(w.real):
            x = vr[:, k].real
            if np.linalg.norm(x[:ns]) ** 2 < 0.5 * np.linalg.norm(x) ** 2:
                continue
            spin = self.spin_of(x)
            if len(res['cc3'][spin]) < nroots:
                res['cc3'][spin].append(w[k].real)
        return res
