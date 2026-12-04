"""Dyson-form IP/EA-UCC: the propagator of the UCC ground state on the union of the (N+1)- and (N-1)-electron spaces.

The propagator is the resolvent of the composite Hamiltonian (H - E_0) (+) -(H - E_0) on the union of the (N+1)- and
(N-1)-electron spaces (Tarantelli and Cederbaum, Phys. Rev. A 45, 2790 (1992)), projected on the bare orbital vectors
(a+_p Psi ; a_p Psi) of the UCC ground state Psi and the UCC satellites: (K)p(K-1)h of the alpha-particle anion and
(K)h(K-1)p of the alpha-hole cation for 2 <= K <= kmax. Every transformed operator is truncated at M nested
commutators; the elements are those of CodeGeneration/ucc/dyson.py:

    F   = f + v[gamma - gamma_HF]                     orbital block (gamma from {a+_p a_q}bar)
    S   = <sat| (a+_p)bar |0>, <sat| (a_p)bar |0>      orbital-satellite overlaps
    U   = <sat| [H, a+_p]bar |0>, -<sat| [H, a_p]bar |0>
    C   = (Hbar_M - E_0) (+) -(Hbar_M - E_0)           satellite block (the cation part is the non-Dyson IP matrix)

The satellites are orthogonalized to the orbital vectors and orthonormalized (Loewdin; the overlap has rank at most
the number of orbitals), which gives the Dyson partition

    [[F, U~], [U~^T, C~]],  U~ = (U - F S) X,  C~ = X (C - U^T S - S^T U + S^T F S) X,  X = (1 - S^T S)^(-1/2),

whose eigenvalues of large orbital weight are minus the IPs (occupied orbitals) and minus the EAs (virtual orbitals);
Sigma(omega) = F - eps + U~ (omega - C~)^-1 U~^T. With every class, every rank and the exact transform the roots are
the full-CI IPs and EAs.

    from pyscf import gto, scf
    from src.CodeGeneration.ucc.generate import GenerateUCC
    from src.SingleReference.CC.ucc.cache import UCCSpec
    from src.SingleReference.CC.ucc.dyson import DysonUCC
    GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'),
                UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True))
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g')).run()
    dy = DysonUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
    dy.solve_ground()
    ip, z = dy.ip(dy.homo())
    ea, z = dy.ea(dy.lumo())

Spin: the closed-shell reference and the restricted spin blocks; the orbital vectors are alpha, so every principal
root is a doublet. A doublet's satellite blocks follow from one representative block per sector and class
(DOUBLET_REP, DOUBLET_DERIVED); the Davidson works on doublets (matvec_doublet), forming only the representative blocks
of the satellite matrix and removing the quartet part of the class-3 ones. The amplitudes are made exactly closed
shell (t2_aaaa from t2_abab) before the matrix is built, so the matrix conserves the spin.
"""
from itertools import permutations

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import UCC_LOWDIN_SERIES_S2
from src.SingleReference.CC.ucc.cache import UCCSpec, attachment_blocks, equations, same_spin_groups, spin_blocks
from src.SingleReference.CC.ucc.ucc import IPUCC, AntisymmetricBlock
from src.Solvers.davidson import overlap_pick, solve_symmetric

# A doublet's spin blocks of one satellite class follow from its representative block:
# block = sum_k c_k rep.transpose(order_k) (axes vir.., occ..; the class-2 cation relation is that of EOM-RCCSD).
DOUBLET_REP = {('ip', 2): 'bab', ('ea', 2): 'abb', ('ip', 3): 'abaab', ('ea', 3): 'aabab'}
DOUBLET_DERIVED = {
    ('ip', 2, 'aaa'): (((0, 1, 2), 1), ((0, 2, 1), -1)),
    ('ea', 2, 'aaa'): (((0, 1, 2), 1), ((1, 0, 2), -1)),
    ('ip', 3, 'aaaaa'): (((0, 1, 2, 3, 4), 1), ((0, 1, 2, 4, 3), -1), ((0, 1, 4, 2, 3), 1)),
    ('ip', 3, 'bbabb'): (((0, 1, 2, 3, 4), 1), ((0, 1, 2, 4, 3), -1), ((1, 0, 4, 2, 3), 1)),
    ('ea', 3, 'aaaaa'): (((0, 1, 2, 3, 4), 1), ((0, 2, 1, 3, 4), -1), ((2, 0, 1, 3, 4), 1)),
    ('ea', 3, 'abbbb'): (((0, 1, 2, 3, 4), 1), ((0, 2, 1, 3, 4), -1), ((2, 0, 1, 4, 3), 1)),
}
# the class-3 representative block of a doublet has no part antisymmetric in the first axes and symmetric in the
# second: that combination of its copies of a set of distinct orbitals is the quartet
DOUBLET_QUARTET_AXES = {('ip', 3): ((2, 3, 4), (0, 1)), ('ea', 3): ((0, 1, 2), (3, 4))}
SECTORS = ('ea', 'ip')


class DysonRootNotConverged(RuntimeWarning):
    """A Dyson-UCC root's Davidson stopped above its tolerances: the root is the last iterate, its entry in self.roots
    says converged False and the named flag 'dyson_ucc_root_unconverged' is raised."""


class DysonMetricSingular(RuntimeWarning):
    """An orbital vector lies (almost) in the span of the satellites: 1 - S^T S has an eigenvalue below
    ucc.lowdin_floor, which is used in its place; the named flag 'dyson_ucc_metric_singular' is raised."""


class DysonUCC:
    """Dyson-form UCC(rank, bch) with satellites up to class kmax of both sectors (module docstring).

    mf: the converged closed-shell RHF. rank: cluster rank r, 2 (UCCSD) only. bch: nested commutators M. kmax: highest satellite
    class K (2: 2h1p + 2p1h, 3: + 3h2p + 3p2h). frozen_core: spatial orbitals left out of the correlation.
    numerics: the Numerics object (its `ucc` section). The ground state and the cation satellite block are those of
    IPUCC(spin='restricted') of the same rank, bch and kmax (self.ipucc).
    """

    def __init__(self, mf, rank=2, bch=2, kmax=2, frozen_core=0, numerics=None):
        if rank != 2:
            raise ValueError(f'rank={rank!r}: the Dyson form is built for UCCSD (rank 2), whose amplitudes '
                             'closed_shell makes exactly spin adapted')
        self.spec = UCCSpec(rank=rank, bch=bch, kmax=kmax, dyson=True, spin='restricted')
        self.dy = equations(self.spec)
        self.ipucc = IPUCC(mf, rank=rank, bch=bch, kmax=kmax, spin='restricted', frozen_core=frozen_core,
                           numerics=numerics)
        self.numerics = self.ipucc.numerics
        self.ham = self.ipucc.ham
        no, nv = self.ham.no, self.ham.nv
        self.n = no + nv
        # satellite blocks (sector, class, spin pattern, packing): anion classes, then cation classes
        self.blocks = []
        for k in range(2, kmax + 1):
            for p in attachment_blocks(k):
                self.blocks.append(('ea', k, p, AntisymmetricBlock([nv] * k + [no] * (k - 1), same_spin_groups(p, k))))
        for k in range(2, kmax + 1):
            for p in spin_blocks(k - 1, k, True):
                self.blocks.append(('ip', k, p, AntisymmetricBlock([nv] * (k - 1) + [no] * k,
                                                                   same_spin_groups(p, k - 1))))
        self.offsets = np.cumsum([0] + [b.size for *_, b in self.blocks])
        self.nsat = int(self.offsets[-1])
        self.dim = self.n + self.nsat
        self.rep = {(s, k): i for i, (s, k, p, _) in enumerate(self.blocks) if DOUBLET_REP[(s, k)] == p}
        rows = self.n * self.nsat
        if rows > self.numerics.ucc.dyson_row_limit:
            raise ValueError(f'Dyson-UCC kmax={kmax}: the dense orbital-satellite rows S and U would hold {rows:.3e} '
                             f'elements each, above ucc.dyson_row_limit {self.numerics.ucc.dyson_row_limit:.3e}; '
                             'this size needs the matrix-free orbital-satellite products (Sdot, STdot, Udot, '
                             'UTdot), which are not built')
        self.e0 = None
        self.roots = {}
        self.numerical_flags = self.ipucc.numerical_flags

    @property
    def classes(self):
        return range(2, self.spec.kmax + 1)

    # ---- ground state and the orbital pieces
    def solve_ground(self):
        """Projective UCC ground state (IPUCC.solve_ground), then the Dyson matrix of its amplitudes (set_amplitudes).
        Returns the total energy E_0 + e_core."""
        self.ipucc.solve_ground()
        return self.set_amplitudes(self.ipucc.ground['t'])

    def set_amplitudes(self, t):
        """The Dyson matrix of the amplitude blocks t (IPUCC.amp_blocks order), made exactly closed shell first: E_0,
        the orbital pieces F, S, U and the Loewdin factor of the satellite metric. Returns E_0 + e_core."""
        t = closed_shell(t, self.ipucc.amp_blocks)
        self.args = self.ipucc.amp_args(t)
        self.e0 = float(self.ipucc.eqs.energy(*self.args))
        self.t = t
        self.roots = {}
        pairs = [(k, l) for k in self.classes for l in self.classes]
        self.ip_inter = self.ipucc.eqs.build_intermediates(set(pairs), *self.args)
        self.ea_inter = self.dy.build_intermediates({('ea', k, l) for k, l in pairs}, *self.args)
        no = self.ham.no
        dg = np.zeros((self.n, self.n))
        dg[:no, :no] = self.dy.dgamma_oo(*self.args)
        dg[:no, no:] = self.dy.dgamma_ov(*self.args)
        dg[no:, :no] = self.dy.dgamma_vo(*self.args)
        dg[no:, no:] = self.dy.dgamma_vv(*self.args)
        self.dgamma = 0.5 * (dg + dg.T)
        self.F = self.ham.f + mean_field(self.ham.g_abab, self.dgamma)
        self._build_rows()
        # X = (1 - S^T S)^(-1/2) = 1 + S^T W diag(r) W^T S with S S^T = W diag(s^2) W^T (n x n, rank <= n)
        g = np.column_stack([self.Sdot(self.STdot(e)) for e in np.eye(self.n)])
        s2, w = np.linalg.eigh(0.5 * (g + g.T))
        s2 = np.clip(s2, 0.0, None)
        floor = self.numerics.ucc.lowdin_floor
        if s2.size and 1.0 - s2.max() < floor:
            flag('dyson_ucc_metric_singular',
                 f'Dyson-UCC satellite metric 1 - S^T S has the eigenvalue {1.0 - s2.max():.2e} below '
                 f'ucc.lowdin_floor {floor:.1e} (largest orbital-satellite overlap {np.sqrt(s2.max()):.6f}); the '
                 'floor is used in its place.', DysonMetricSingular, into=self.numerical_flags)
            s2 = np.minimum(s2, 1.0 - floor)
        small = s2 < UCC_LOWDIN_SERIES_S2                   # the series of r at s^2 -> 0
        safe = np.where(small, 1.0, s2)
        self.xw, self.xr = w, np.where(small, 0.5 + 0.375 * s2, (1.0 / np.sqrt(1.0 - s2) - 1.0) / safe)
        return self.e0 + self.ham.e_core

    def _build_rows(self):
        """The dense orbital-satellite rows S and U; a matrix-free class-3 path replaces this, Sdot, STdot, Udot and
        UTdot."""
        self.S = self._rows('srow')
        self.U = self._rows('urow')

    def _rows(self, kind):
        """S or U rows (n x nsat): orbitals occupied then virtual, satellites in self.blocks order."""
        self._ready()
        no = self.ham.no
        out = np.zeros((self.n, self.nsat))
        for i, (sector, k, pat, b) in enumerate(self.blocks):
            lo, hi = self.offsets[i], self.offsets[i + 1]
            for sp, rows in (('o', range(0, no)), ('v', range(no, self.n))):
                full = getattr(self.dy, f'{kind}_{sector}{k}_{sp}_{pat}')(*self.args)
                for j, p in enumerate(rows):
                    out[p, lo:hi] = b.pack(full[j])
        return out

    def _ready(self):
        if self.e0 is None:
            raise RuntimeError('solve_ground() first')

    # ---- the satellite block and the Dyson matrix
    def unpack(self, z):
        return [b.unpack(z[self.offsets[i]:self.offsets[i + 1]]) for i, (*_, b) in enumerate(self.blocks)]

    def pack(self, arrs):
        return np.concatenate([b.pack(a) for (*_, b), a in zip(self.blocks, arrs)])

    def C(self, z, only_rep=False):
        """(C+ (+) C-) z on the packed satellites; only_rep: the representative output blocks alone, the others zero
        (a doublet's image follows from them, doublet())."""
        self._ready()
        arrs = self.unpack(z)
        out = []
        for i, (sector, k, pat, _) in enumerate(self.blocks):
            if only_rep and self.rep[(sector, k)] != i:
                out.append(np.zeros_like(arrs[i]))
                continue
            s = -self.e0 * arrs[i]
            for l in self.classes:
                vec = [a for (sc, kc, _, _), a in zip(self.blocks, arrs) if sc == sector and kc == l]
                if sector == 'ea':
                    s = s + getattr(self.dy, f'sigma_ea{k}{l}_{pat}')(*vec, *self.args, self.ea_inter)
                else:
                    s = s + getattr(self.ipucc.eqs, f'sigma{k}{l}_{pat}')(*vec, *self.args, self.ip_inter)
            out.append(s if sector == 'ea' else -s)
        return self.pack(out)

    # orbital-satellite products: dense rows here; a matrix-free class-3 path replaces these four and _build_rows
    def Sdot(self, z):
        """S z: packed satellites -> orbitals."""
        return self.S @ z

    def STdot(self, y):
        """S^T y: orbitals -> packed satellites."""
        return self.S.T @ y

    def Udot(self, z):
        """U z: packed satellites -> orbitals."""
        return self.U @ z

    def UTdot(self, y):
        """U^T y: orbitals -> packed satellites."""
        return self.U.T @ y

    def X(self, z):
        """(1 - S^T S)^(-1/2) z = z + S^T W diag(r) W^T S z."""
        return z + self.STdot(self.xw @ (self.xr * (self.xw.T @ self.Sdot(z))))

    def _matvec(self, y, doublet):
        self._ready()
        yo, ys = y[:self.n], y[self.n:]
        if doublet:
            ys = self.doublet(ys)
        x = self.X(ys)
        sx = self.Sdot(x)
        top = self.F @ yo + self.Udot(x) - self.F @ sx
        c = self.doublet(self.C(x, only_rep=True)) if doublet else self.C(x)
        # X [U~^T yo + (C - U^T S - S^T U + S^T F S) x] = X [C x + U^T (yo - S x) - S^T top]
        bottom = self.X(c + self.UTdot(yo - sx) - self.STdot(top))
        if doublet:
            bottom = self.doublet(bottom)
        return np.concatenate([top, bottom])

    def matvec(self, y):
        """The Dyson matrix [[F, U~], [U~^T, C~]] times y (orbital part, then the packed satellites)."""
        return self._matvec(y, False)

    def matvec_doublet(self, y):
        """matvec for a doublet y, from the representative satellite blocks alone: equal to matvec on doublets, and the
        image is a doublet again (the quartet part of class 3 removed), so a Davidson started on an orbital vector
        stays among the doublets."""
        return self._matvec(y, True)

    def doublet(self, z):
        """Packed satellites rebuilt from their representative blocks (DOUBLET_DERIVED), the quartet part of class 3
        removed: the identity on doublets."""
        arrs = self.unpack(z)
        out = list(arrs)
        for i, (sector, k, pat, _) in enumerate(self.blocks):
            if self.rep[(sector, k)] == i and k == 3:
                out[i] = arrs[i] - antisym_sym(arrs[i], *DOUBLET_QUARTET_AXES[(sector, k)])
        for i, (sector, k, pat, _) in enumerate(self.blocks):
            if self.rep[(sector, k)] != i:
                src = out[self.rep[(sector, k)]]
                out[i] = sum(c * src.transpose(order) for order, c in DOUBLET_DERIVED[(sector, k, pat)])
        return self.pack(out)

    def diagonal(self):
        """diag(F) and the zeroth-order satellite energies: sum eps_a - sum eps_i (anion), minus that (cation)."""
        h = self.ham
        eo, ev = h.eps[h.o], h.eps[h.v]
        d = [np.diag(self.F)]
        for sector, k, _, b in self.blocks:
            if sector == 'ea':
                d.append(b.diagonal([ev] * k + [-eo] * (k - 1)))
            else:
                d.append(-b.diagonal([ev] * (k - 1) + [-eo] * k))
        return np.concatenate(d)

    def dense_matrix(self):
        """The Dyson matrix, column by column (small spaces and checks)."""
        return np.column_stack([self.matvec(np.eye(1, self.dim, j)[0]) for j in range(self.dim)])

    def hermiticity(self, nvec=8, seed=0):
        """max |A - A^T| of the Dyson matrix on nvec random vectors."""
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((nvec, self.dim))
        x /= np.linalg.norm(x, axis=1)[:, None]
        mx = np.array([self.matvec(v) for v in x])
        a = x @ mx.T
        return float(np.max(np.abs(a - a.T)))

    # ---- roots
    def homo(self):
        """The highest occupied active orbital."""
        return self.ham.no - 1

    def lumo(self):
        """The lowest virtual orbital (active-space index)."""
        return self.ham.no

    def principal_root(self, p):
        """(eigenvalue, eigenvector, pole strength x_p^2) of the root of largest weight on orbital vector p (an
        active orbital index). Dense (eigh of the whole matrix, quartets included, which carry no orbital weight) when
        the matrix has at most ucc.dense_limit rows, else Davidson on doublets following the orbital vector. self.roots[p] records whether the root converged; an unconverged one is kept and
        flagged 'dyson_ucc_root_unconverged'."""
        num = self.numerics.ucc
        if not (isinstance(p, (int, np.integer)) and 0 <= p < self.n):
            raise ValueError(f'p={p!r}: an active orbital index below {self.n}')
        self._ready()
        unit = np.eye(1, self.dim, p)[0]
        converged = True
        if self.dim <= num.dense_limit:
            a = self.dense_matrix()
            w, v = np.linalg.eigh(0.5 * (a + a.T))
            b = int(np.argmax(v[p] ** 2))
            e, x = float(w[b]), v[:, b]
        else:
            w, X, conv = solve_symmetric(self.matvec_doublet, self.diagonal(), nroots=1, x0=unit,
                                         pick=overlap_pick(unit), tol_residual=num.root_residual_tol,
                                         tol_eig=num.root_eig_tol, max_cycle=num.root_max_cycle,
                                         max_subspace=num.root_max_subspace, label='Dyson-UCC')
            e, x, converged = float(w[0]), np.asarray(X[:, 0]), bool(conv[0])
            if not converged:
                flag('dyson_ucc_root_unconverged',
                     f'Dyson-UCC root of orbital {p} not converged in {num.root_max_cycle} Davidson cycles (residual '
                     f'tolerance {num.root_residual_tol:.1e}, eigenvalue tolerance {num.root_eig_tol:.1e} Ha). The '
                     'root is the last iterate; raise ucc.root_max_cycle.', DysonRootNotConverged,
                     into=self.numerical_flags)
        z = float(x[p] ** 2)
        self.roots[int(p)] = dict(eigenvalue=e, z=z, converged=converged)
        return e, x, z

    def ip(self, i):
        """(IP in Hartree, pole strength) of occupied active orbital i: minus the principal root."""
        if not (isinstance(i, (int, np.integer)) and 0 <= i < self.ham.no):
            raise ValueError(f'i={i!r}: an occupied active orbital below {self.ham.no}')
        e, _, z = self.principal_root(i)
        return -e, z

    def ea(self, a):
        """(electron affinity E_0 - E_{N+1} in Hartree, pole strength) of virtual orbital a (active-space index, no <=
        a < n): minus the principal root.

        Sign: positive for a bound anion (E_{N+1} below E_0), negative for an unbound N+1 state; a large negative
        value (tens of eV) is an attachment root far above E_0, typically a continuum-like state of a diffuse basis,
        not a root below E_0."""
        if not (isinstance(a, (int, np.integer)) and self.ham.no <= a < self.n):
            raise ValueError(f'a={a!r}: a virtual active orbital index in [{self.ham.no}, {self.n})')
        e, _, z = self.principal_root(a)
        return -e, z


def closed_shell(t, amp_blocks):
    """Restricted amplitude blocks made exactly closed shell: t_bb = t_aa, t2_abab(a,b,i,j) = t2_abab(b,a,j,i),
    t2_aaaa = t2_bbbb = t2_abab - t2_abab(b,a,i,j). Ranks above 2 are returned unchanged."""
    t = {(n, p): x for (n, p, _), x in zip(amp_blocks, t)}
    if (1, 'aa') in t:
        t[(1, 'aa')] = t[(1, 'bb')] = 0.5 * (t[(1, 'aa')] + t[(1, 'bb')])
    if (2, 'abab') in t:
        ab = 0.5 * (t[(2, 'abab')] + t[(2, 'abab')].transpose(1, 0, 3, 2))
        t[(2, 'abab')] = ab
        t[(2, 'aaaa')] = ab - ab.transpose(1, 0, 2, 3)
        t[(2, 'bbbb')] = t[(2, 'aaaa')].copy()
    return [t[(n, p)] for n, p, _ in amp_blocks]


def mean_field(g_abab, dg):
    """v[dg] = sum_rs [2 (pq|rs) - (ps|rq)] dg_rs for the closed-shell alpha density dg (g_abab[p, r, q, s] =
    (pq|rs))."""
    return 2.0 * np.einsum('prqs,rs->pq', g_abab, dg) - np.einsum('prsq,rs->pq', g_abab, dg)


def antisym_sym(x, anti, sym):
    """Average of sign(pi) x over the permutations pi of the axes anti and all permutations of the axes sym."""
    out = np.zeros_like(x)
    n = 0
    for pa in permutations(range(len(anti))):
        sign = round(np.linalg.det(np.eye(len(anti))[list(pa)]))
        for pb in permutations(range(len(sym))):
            order = list(range(x.ndim))
            for k, j in zip(anti, pa):
                order[k] = anti[j]
            for k, j in zip(sym, pb):
                order[k] = sym[j]
            out += sign * x.transpose(order)
            n += 1
    return out / n
