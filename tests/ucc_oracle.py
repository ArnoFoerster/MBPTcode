"""Determinant-space oracle of IP-UCC: the transformed Hamiltonian at any number of commutators, or exactly.

Everything acts on full-CI vectors of the active space (pyscf string basis, alpha x beta strings), independently of
the generated equations:

  * H x by pyscf's direct_spin1 (the frozen-core active Hamiltonian, the same one SpinOrbitalHamiltonian builds);
  * sigma x for sigma = T1 + T2 - h.c. of a closed-shell singlet, spin-free:
    T1 = sum t1(a,i) E_ai, T2 = 1/2 sum t2(a,i,b,j) E_ai E_bj (t2(a,i,b,j) = t2(b,j,a,i)), by direct_nosym;
  * Hbar_M x = sum_{m <= M} (1/m!) sum_j (-1)^j binom(m, j) sigma^j H sigma^(m-j) x, or, with M=None, the exact
    e^{-sigma} H e^{sigma} x (Taylor series of each exponential to machine precision).

The ground state solves the projective conditions on the alpha-beta singles and doubles determinants (quasi-Newton
plus DIIS); the cation is the matrix <I| Hbar_M - E_0 |J> over the ion determinants with at most K holes in the
occupied orbitals (classes 1h .. (K)h(K-1)p), its root of largest weight on a Koopmans determinant found by
Davidson. full_ci_ips gives the FCI references of the same Koopmans holes.

    oracle = UCCOracle(mf, frozen_core=1)
    oracle.solve_ground(bch=3)
    ip = oracle.ip(orbital=oracle.nocc - 1, kmax=3)
"""
from math import comb, factorial

import numpy as np
from pyscf import ao2mo, fci, lib, scf
from pyscf.fci import cistring, direct_nosym, direct_spin1

# The oracle keeps its own tolerances on purpose: it shares nothing with the code it checks.
GROUND_TOL = 1e-10          # max |projective residual| (Ha)
GROUND_MAX_CYCLE = 300
DIIS_SPACE = 8
EXP_TOL = 1e-16             # norm of the last Taylor term of e^{+-sigma} x
EXP_MAX_TERMS = 80
ROOT_TOL = 1e-12            # eigenvalue change of a Davidson root (Ha)
ROOT_RESIDUAL = 1e-7        # its residual norm


class UCCOracle:
    """The active space of a closed-shell RHF (frozen_core lowest spatial orbitals frozen) in the string basis."""

    def __init__(self, mf, frozen_core=0):
        mol, c = mf.mol, np.asarray(mf.mo_coeff)
        nocc_all = int(np.count_nonzero(np.asarray(mf.mo_occ) == 2.0))
        core, act = c[:, :frozen_core], c[:, frozen_core:]
        hcore = mf.get_hcore()
        if frozen_core:
            vj, vk = scf.hf.get_jk(mol, 2.0 * core @ core.T)
            hcore = hcore + vj - 0.5 * vk
        self.norb = act.shape[1]
        self.nocc = nocc_all - frozen_core
        self.h1 = act.T @ hcore @ act
        self.eri = ao2mo.restore(1, ao2mo.kernel(mol, act), self.norb)
        fock = self.h1 + 2.0 * np.einsum('pqii->pq', self.eri[:, :, :self.nocc, :self.nocc]) \
            - np.einsum('piiq->pq', self.eri[:, :self.nocc, :self.nocc, :])
        self.eps = np.diag(fock).copy()
        self.nelec = (self.nocc, self.nocc)
        self._h2e = {}
        self.t1 = self.t2 = None
        self.bch = None
        self.e0 = None

    # ---- operators on CI vectors of one sector
    def H(self, x, nelec):
        if nelec not in self._h2e:
            self._h2e[nelec] = direct_spin1.absorb_h1e(self.h1, self.eri, self.norb, nelec, 0.5)
        return direct_spin1.contract_2e(self._h2e[nelec], x, self.norb, nelec)

    def _sigma_tensors(self):
        no, n = self.nocc, self.norb
        one = np.zeros((n, n))
        two = np.zeros((n, n, n, n))
        o, v = slice(0, no), slice(no, n)
        one[v, o] = self.t1
        one[o, v] = -self.t1.T
        # X[p,q,r,s] multiplies E_pq E_rs: +1/2 t2(a,i,b,j) E_ai E_bj, -1/2 t2(a,i,b,j) E_jb E_ia
        two[v, o, v, o] = 0.5 * self.t2
        two[o, v, o, v] = -0.5 * self.t2.transpose(3, 2, 1, 0)
        # direct_nosym.contract_2e(Y) applies sum Y[p,q,r,s] E_rs E_pq
        return one, np.ascontiguousarray(two.transpose(2, 3, 0, 1))

    def sigma(self, x, nelec):
        one, two = self._sig
        return (direct_nosym.contract_1e(one, x, self.norb, nelec)
                + direct_nosym.contract_2e(two, x, self.norb, nelec))

    def _exp(self, x, nelec, sign):
        out, term = x.copy(), x
        for k in range(1, EXP_MAX_TERMS):
            term = sign * self.sigma(term, nelec) / k
            out = out + term
            if np.linalg.norm(term) < EXP_TOL:
                return out
        raise RuntimeError('exponential series not converged')

    def hbar(self, x, nelec, bch):
        """Hbar_M x (bch = M), or e^{-sigma} H e^{sigma} x with bch=None."""
        return self.transform(lambda y: self.H(y, nelec), x, nelec, nelec, bch)

    def transform(self, op, x, nin, nout, bch):
        """Obar_M x = sum_{m <= M} ad_sigma^m(O) x / m! for an operator O from sector nin to sector nout (a function of
        a CI vector), ad_sigma(O) = O sigma - sigma O; with bch=None e^{-sigma} O e^{sigma} x."""
        if bch is None:
            return self._exp(op(self._exp(x, nin, 1.0)), nout, -1.0)
        u = [x]
        for _ in range(bch):
            u.append(self.sigma(u[-1], nin))
        out = None
        for m in range(bch + 1):
            for j in range(m + 1):
                w = op(u[m - j])
                for _ in range(j):
                    w = self.sigma(w, nout)
                w = ((-1) ** j * comb(m, j) / factorial(m)) * w
                out = w if out is None else out + w
        return out

    # ---- ground state
    def _addresses(self):
        """String addresses of the reference and of the alpha-beta singles and doubles."""
        no, n = self.nocc, self.norb
        occ = list(range(no))

        def addr(orbs):
            return int(cistring.str2addr(n, no, _bits(orbs)))
        ref = addr(occ)
        swap = {(i, a): addr([p for p in occ if p != i] + [a]) for i in range(no) for a in range(no, n)}
        sign = {(i, a): (-1) ** (no - 1 - i) for i in range(no) for a in range(no, n)}
        return ref, swap, sign

    def solve_ground(self, bch):
        """Projective UCCSD with Hbar_bch (None: exact). Sets t1, t2 and e0 (active electronic energy)."""
        no, nv = self.nocc, self.norb - self.nocc
        ref, swap, sign = self._addresses()
        phi0 = np.zeros((cistring.num_strings(self.norb, no),) * 2)
        phi0[ref, ref] = 1.0
        eo, ev = self.eps[:no], self.eps[no:]
        d1 = ev[:, None] - eo[None, :]
        d2 = d1[:, :, None, None] + d1[None, None, :, :]
        self.t1, self.t2 = np.zeros((nv, no)), np.zeros((nv, no, nv, no))
        diis = lib.diis.DIIS()
        diis.space, diis.incore = DIIS_SPACE, True
        for _ in range(GROUND_MAX_CYCLE):
            self._sig = self._sigma_tensors()
            h = self.hbar(phi0, self.nelec, bch)
            # residual of t1(a,i): <Phi_{i alpha}^{a alpha}|; of t2(a,i,b,j): <Phi_{i alpha j beta}^{a alpha b beta}|
            r1 = np.array([[sign[i, a] * h[swap[i, a], ref] for i in range(no)] for a in range(no, self.norb)])
            r2 = np.zeros((nv, no, nv, no))
            for a in range(nv):
                for i in range(no):
                    for b in range(nv):
                        for j in range(no):
                            r2[a, i, b, j] = (sign[i, a + no] * sign[j, b + no]
                                              * h[swap[i, a + no], swap[j, b + no]])
            res = max(np.abs(r1).max(), np.abs(r2).max())
            self.e0 = float(h[ref, ref])
            if res < GROUND_TOL:
                self.bch = bch
                self.residual = float(res)
                return self.e0
            x = np.concatenate([(self.t1 - r1 / d1).ravel(), (self.t2 - r2 / d2).ravel()])
            x = diis.update(x, xerr=x - np.concatenate([self.t1.ravel(), self.t2.ravel()]))
            self.t1 = x[:nv * no].reshape(nv, no)
            t2 = x[nv * no:].reshape(nv, no, nv, no)
            self.t2 = 0.5 * (t2 + t2.transpose(2, 3, 0, 1))
        raise RuntimeError(f'oracle ground state not converged (max|r| {res:.1e})')

    # ---- cation
    def _ion_classes(self):
        """Holes in the occupied orbitals of every ion determinant (alpha hole sector), as an (na, nb) array."""
        no, n = self.nocc, self.norb
        nel = (no - 1, no)
        mask = (1 << no) - 1
        ha = np.array([no - bin(s & mask).count('1') for s in cistring.make_strings(range(n), nel[0])])
        hb = np.array([no - bin(s & mask).count('1') for s in cistring.make_strings(range(n), nel[1])])
        return ha[:, None] + hb[None, :]

    def koopmans(self, orbital):
        """The ion determinant with an alpha hole in `orbital` (unit CI vector)."""
        no, n = self.nocc, self.norb
        x = np.zeros((cistring.num_strings(n, no - 1), cistring.num_strings(n, no)))
        ia = int(cistring.str2addr(n, no - 1, _bits([p for p in range(no) if p != orbital])))
        ib = int(cistring.str2addr(n, no, _bits(range(no))))
        x[ia, ib] = 1.0
        return x

    def ip(self, orbital, kmax):
        """(IP in Hartree, 1h weight) of the root of largest weight on the Koopmans determinant of `orbital`, the
        cation matrix restricted to classes <= kmax."""
        if self.e0 is None:
            raise RuntimeError('solve_ground first')
        nel = (self.nocc - 1, self.nocc)
        keep = self._ion_classes() <= kmax
        shape = keep.shape
        idx = np.flatnonzero(keep.ravel())
        k0 = self.koopmans(orbital).ravel()[idx]

        def mv(xs):
            out = []
            for x in xs:
                full = np.zeros(shape[0] * shape[1])
                full[idx] = x
                y = self.hbar(full.reshape(shape), nel, self.bch).ravel()[idx]
                out.append(y - self.e0 * x)
            return out
        e, x = follow(mv, k0, self._diag_energies(nel).ravel()[idx])
        one_h = self._ion_classes().ravel()[idx] == 1
        return e, float(np.sum(x[one_h] ** 2))

    def _diag_energies(self, nel):
        """Zeroth-order ion energies relative to the reference: sum of eps over removed minus added orbitals."""
        no, n = self.nocc, self.norb
        e_ref = 2.0 * self.eps[:no].sum()

        def strings(ne):
            return [sum(self.eps[p] for p in range(n) if s >> p & 1)
                    for s in cistring.make_strings(range(n), ne)]
        return np.add.outer(strings(nel[0]), strings(nel[1])) - e_ref


class DysonOracle:
    """The Dyson-form matrix of an oracle ground state in the determinant basis (Tarantelli and Cederbaum, Phys. Rev.
    A 45, 2790 (1992)): orbital vectors p (alpha), satellites the determinants of the alpha-particle anion with
    2..kmax particles and of the alpha-hole cation with 2..kmax holes (kmax None: all of them), every element from the
    oracle's transform at its bch, in the superoperator form of the generated equations:

        F_pq = h_pq + sum_rs [2 (pq|rs) - (ps|rq)] gamma_rs,  gamma_pq = <0| (a+_p a_q)bar |0>   (alpha, closed shell)
        S = [<nu| (a+_p)bar |0>, <mu| (a_p)bar |0>],  U = [<nu| [H, a+_p]bar |0>, -<mu| [H, a_p]bar |0>]
        C = (<nu| Hbar |nu'> - E_0) (+) -(<mu| Hbar |mu'> - E_0)

    partitioned as [[F, U~], [U~^T, C~]] with the satellites orthogonalized to the orbital vectors."""

    def __init__(self, oracle, kmax=None):
        if oracle.e0 is None:
            raise RuntimeError('solve_ground first')
        self.oracle = oracle
        no, n = oracle.nocc, oracle.norb
        self.n = n
        self.sectors = {'ea': (no + 1, no), 'ip': (no - 1, no)}
        ref = np.zeros((cistring.num_strings(n, no),) * 2)
        ref[oracle._addresses()[0], oracle._addresses()[0]] = 1.0
        self.ref = ref
        self.sat = {}
        for sector, nel in self.sectors.items():
            k = _class_of(oracle, nel, sector).ravel()
            self.sat[sector] = np.flatnonzero((k >= 2) & ((k <= kmax) if kmax is not None else True))
        self._build()

    def _op(self, kind, p, nel):
        """a+_p alpha (kind 'cre') or a_p alpha ('des') on a CI vector of sector nel."""
        n = self.n
        return (lambda y: fci.addons.cre_a(y, n, nel, p)) if kind == 'cre' else \
            (lambda y: fci.addons.des_a(y, n, nel, p))

    def _build(self):
        o, n, bch = self.oracle, self.n, self.oracle.bch
        n0 = (o.nocc, o.nocc)
        rows = {}
        for sector, kind in (('ea', 'cre'), ('ip', 'des')):
            nel = self.sectors[sector]
            s_rows, u_rows = [], []
            for p in range(n):
                a = self._op(kind, p, n0)
                s_rows.append(o.transform(a, self.ref, n0, nel, bch).ravel()[self.sat[sector]])
                comm = (lambda y, a=a, nel=nel: o.H(a(y), nel) - a(o.H(y, n0)))
                u = o.transform(comm, self.ref, n0, nel, bch).ravel()[self.sat[sector]]
                u_rows.append(u if sector == 'ea' else -u)
            rows[sector] = np.array(s_rows), np.array(u_rows)
        gamma = np.zeros((n, n))
        for p in range(n):
            for q in range(n):
                cre, des = self._op('cre', p, (o.nocc - 1, o.nocc)), self._op('des', q, n0)
                gamma[p, q] = np.vdot(self.ref, o.transform(lambda y: cre(des(y)), self.ref, n0, n0, bch))
        self.gamma = gamma
        self.F = o.h1 + 2.0 * np.einsum('pqrs,rs->pq', o.eri, gamma) - np.einsum('psrq,rs->pq', o.eri, gamma)
        self.C = {}
        for sector, sign in (('ea', 1.0), ('ip', -1.0)):
            nel = self.sectors[sector]
            shape = (cistring.num_strings(n, nel[0]), cistring.num_strings(n, nel[1]))
            idx = self.sat[sector]
            cols = []
            for d in idx:
                e = np.zeros(shape[0] * shape[1])
                e[d] = 1.0
                cols.append(o.hbar(e.reshape(shape), nel, bch).ravel()[idx] - o.e0 * e[idx])
            self.C[sector] = sign * np.array(cols).T
        self.S = np.hstack([rows['ea'][0], rows['ip'][0]])
        self.U = np.hstack([rows['ea'][1], rows['ip'][1]])
        na = self.sat['ea'].size
        c = np.zeros((self.S.shape[1],) * 2)
        c[:na, :na] = self.C['ea']
        c[na:, na:] = self.C['ip']
        w, v = np.linalg.eigh(np.eye(c.shape[0]) - self.S.T @ self.S)
        x = (v / np.sqrt(w)) @ v.T
        ut = (self.U - self.F @ self.S) @ x
        ct = x @ (c - self.U.T @ self.S - self.S.T @ self.U + self.S.T @ self.F @ self.S) @ x
        self.matrix = np.block([[self.F, ut], [ut.T, ct]])

    def principal(self, p):
        """(eigenvalue, weight on orbital vector p) of the root of largest weight on p: minus the IP of an occupied p,
        minus the EA of a virtual p."""
        w, v = np.linalg.eigh(0.5 * (self.matrix + self.matrix.T))
        b = int(np.argmax(v[p] ** 2))
        return float(w[b]), float(v[p, b] ** 2)

    def satellite(self, sector, ops):
        """(address in self.sat[sector], sign) of the determinant ops |0>, ops a list of (orbital, spin 'a'|'b',
        creator?) applied first to last."""
        o, n = self.oracle, self.n
        x, nel = self.ref, (o.nocc, o.nocc)
        for p, spin, create in ops:
            f = {('a', True): fci.addons.cre_a, ('b', True): fci.addons.cre_b,
                 ('a', False): fci.addons.des_a, ('b', False): fci.addons.des_b}[(spin, create)]
            x = f(x, n, nel, p)
            da, db = (1 if create else -1, 0) if spin == 'a' else (0, 1 if create else -1)
            nel = (nel[0] + da, nel[1] + db)
        if nel != self.sectors[sector]:
            raise ValueError(f'{ops}: not a determinant of the {sector} sector')
        flat = x.ravel()
        d = int(np.argmax(np.abs(flat)))
        pos = np.flatnonzero(self.sat[sector] == d)
        if abs(abs(flat[d]) - 1.0) > 1e-14 or pos.size != 1:
            raise ValueError(f'{ops}: not a satellite determinant')
        return int(pos[0]), float(np.sign(flat[d]))


def sector_spectrum(oracle, nelec):
    """Every eigenvalue of the active Hamiltonian in the sector nelec (dense; small spaces)."""
    n = oracle.norb
    shape = (cistring.num_strings(n, nelec[0]), cistring.num_strings(n, nelec[1]))
    dim = shape[0] * shape[1]
    h = np.array([oracle.H(np.eye(1, dim, j)[0].reshape(shape), nelec).ravel() for j in range(dim)])
    return np.linalg.eigvalsh(0.5 * (h + h.T))


def _class_of(oracle, nelec, sector):
    """Satellite class of every determinant of a sector: electrons in the virtual orbitals (anion, 'ea') or holes in
    the occupied orbitals (cation, 'ip'), as an (alpha string, beta string) array."""
    no, n = oracle.nocc, oracle.norb
    occ = (1 << no) - 1

    def count(ne):
        strings = cistring.make_strings(range(n), ne)
        return np.array([bin(s & occ).count('1') for s in strings])
    ca, cb = count(nelec[0]), count(nelec[1])
    if sector == 'ip':
        return 2 * no - (ca[:, None] + cb[None, :])
    return (nelec[0] - ca)[:, None] + (nelec[1] - cb)[None, :]


def _bits(orbs):
    """The occupation bit string of a set of orbitals."""
    return sum(1 << p for p in orbs)


def follow(matvec, guess, diag):
    """The eigenpair of largest overlap with `guess` (Davidson, root following, Jacobi preconditioner on `diag`)."""
    def precond(r, e, x):
        d = diag - e
        d[np.abs(d) < 1e-8] = 1e-8
        return r / d

    def pick(w, v, nroots, envs):
        ov = np.array([x @ guess for x in envs['xs']]) @ v
        order = np.argsort(-ov ** 2)[:nroots]
        return w[order], v[:, order], order
    conv, e, x = lib.davidson1(matvec, [guess / np.linalg.norm(guess)], precond, nroots=1, tol=ROOT_TOL,
                               tol_residual=ROOT_RESIDUAL, lindep=1e-14, max_cycle=300, max_space=60, pick=pick,
                               verbose=0)
    if not conv[0]:
        raise RuntimeError('oracle root not converged')
    return float(e[0]), np.asarray(x[0])


def full_ci_ips(oracle, orbitals):
    """FCI ground energy (active, electronic) and, per orbital, the FCI IP (Ha) of the ion root of largest
    overlap with the orbital's Koopmans hole on the FCI ground state, and that squared overlap."""
    n, no = oracle.norb, oracle.nocc
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-13
    e0, c0 = solver.kernel(oracle.h1, oracle.eri, n, (no, no))
    nel = (no - 1, no)
    shape = oracle.koopmans(0).shape
    diag = oracle._diag_energies(nel).ravel()

    def mv(xs):
        return [oracle.H(x.reshape(shape), nel).ravel() - e0 * x for x in xs]
    out = {}
    for p in orbitals:
        hole = fci.addons.des_a(c0, n, (no, no), p).ravel()
        ip, x = follow(mv, hole, diag)
        out[p] = (ip, float((x @ hole) ** 2 / (hole @ hole)))
    return float(e0), out
