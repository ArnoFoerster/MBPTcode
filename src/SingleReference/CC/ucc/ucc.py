"""Ionization potentials from unitary coupled cluster with a commutator-truncated similarity transform.

Ground state: sigma = sum_{n <= r} (T_n - T_n^dagger), Hbar_M = sum_{m <= M} ad_sigma^m(H) / m!, amplitudes from the
projective conditions <Phi_nu| Hbar_M |0> = 0 for every excitation of rank n <= r, E_0 = <0| Hbar_M |0>. Cation: the
Hermitian matrix <I| Hbar_M - E_0 |J> over the ion classes 1h, 2h1p, ..., (K)h(K-1)p in the orthonormal determinant
basis (the non-Dyson form). Its eigenvalues are ionization potentials; the principal one of an orbital is the root of
largest weight on that orbital's Koopmans determinant.

    from pyscf import gto, scf
    from src.SingleReference.CC.ucc.ucc import IPUCC
    mol = gto.M(atom='Ne', basis='6-31g')
    mf = scf.RHF(mol).run()
    ucc = IPUCC(mf, rank=2, bch=3, kmax=3, frozen_core=1)
    ucc.solve_ground()
    ip, vector, z = ucc.principal_ip(ucc.homo())

rank 2, bch 2 is the UCCSD of the quadratic (two-commutator) transform; kmax 2 keeps 1h + 2h1p, kmax 3 adds 3h2p.
With every class, every rank and bch -> infinity the IPs are the full-CI ones. The equations of a variant
(rank, bch, kmax, sector, dyson, spin) are generated once per machine (cache.py names the call when they are
missing or stale). Here: the non-Dyson IP form.

spin='so' works in spin orbitals, laid out [occ_a, occ_b, vir_a, vir_b], and holes are spin-orbital indices.
spin='restricted' works in the spin blocks of the closed-shell reference (cache.spin_blocks): the same equations
integrated over spin, on spatial integrals, with the alpha-hole cation (M_s = -1/2); holes are spatial indices of
the active occupied orbitals. Both give the same energies; at small bases the restricted path is the slower one,
because below four commutators the spin-integrated terms are not merged (many small contractions). frozen_core
removes the lowest spatial orbitals, which enter only through the core Fock operator and the constant energy.
"""
from itertools import combinations, permutations, product

import numpy as np
from pyscf import ao2mo, lib, scf

from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.pyscf_interface import spin_orbital_chemist
from src.SingleReference.CC.ccsdt.integrals import refuse_environment
from src.SingleReference.CC.ucc.cache import UCCSpec, equations, same_spin_groups, spin_blocks
from src.Solvers.davidson import overlap_pick, solve_symmetric

MANIFOLDS = ('ip',)


class UCCGroundNotConverged(RuntimeWarning):
    """The projective UCC ground state stopped above its residual tolerance: the amplitudes are the last iterate,
    self.ground['converged'] is False and the named flag 'ucc_ground_unconverged' is raised."""


class UCCRootNotConverged(RuntimeWarning):
    """A cation root's Davidson stopped above its tolerances: the root is the last iterate, its entry in self.roots
    says converged False and the named flag 'ucc_root_unconverged' is raised."""


class SpinOrbitalHamiltonian:
    """Fock matrix f and antisymmetrized <pq||rs> g of the active spin orbitals ([occ_a, occ_b, vir_a, vir_b]),
    their slices o, v, orbital energies eps, and e_core, the frozen-core and nuclear energy added to the active
    electronic energy."""

    def __init__(self, h1, eri, nocc, e_core=0.0):
        n = h1.shape[0]
        nv = n - nocc
        spat = np.concatenate([np.arange(nocc), np.arange(nocc), np.arange(nocc, n), np.arange(nocc, n)])
        spin = np.concatenate([np.zeros(nocc), np.ones(nocc), np.zeros(nv), np.ones(nv)]).astype(int)
        same = (spin[:, None] == spin[None, :]).astype(float)
        eri = eri if eri.ndim == 4 else ao2mo.restore(1, eri, n)
        # <pq|rs> = (pr|qs) delta(s_p, s_r) delta(s_q, s_s): the interleaved spin-orbital (pq|rs) in this ordering
        order = 2 * spat + spin
        pqrs = spin_orbital_chemist(eri)[np.ix_(order, order, order, order)].transpose(0, 2, 1, 3)
        self.g = pqrs - pqrs.transpose(0, 1, 3, 2)
        self.no, self.nv = 2 * nocc, 2 * nv
        self.o, self.v = slice(0, self.no), slice(self.no, self.no + self.nv)
        self.f = h1[np.ix_(spat, spat)] * same + np.einsum('piqi->pq', self.g[:, self.o, :, self.o])
        self.eps = np.diag(self.f).copy()
        self.spatial, self.spin = spat, spin
        self.e_core = float(e_core)

    @classmethod
    def from_mf(cls, mf, frozen_core=0):
        """The active space of a closed-shell RHF reference with the lowest frozen_core spatial orbitals frozen."""
        return cls(*active_space(mf, frozen_core, cls.__name__))


class RestrictedHamiltonian:
    """Spatial Fock matrix f and the spin blocks of <pq||rs> (g_aaaa = g_bbbb antisymmetrized, g_abab = <pq|rs>) of
    the active orbitals of a closed-shell reference, their slices o, v, orbital energies eps, and e_core."""

    def __init__(self, h1, eri, nocc, e_core=0.0):
        n = h1.shape[0]
        eri = eri if eri.ndim == 4 else ao2mo.restore(1, eri, n)
        self.g_abab = np.ascontiguousarray(eri.transpose(0, 2, 1, 3))
        self.g_aaaa = self.g_abab - self.g_abab.transpose(0, 1, 3, 2)
        self.no, self.nv = nocc, n - nocc
        self.o, self.v = slice(0, nocc), slice(nocc, n)
        o = self.o
        self.f = (h1 + 2.0 * np.einsum('piqi->pq', self.g_abab[:, o, :, o])
                  - np.einsum('piiq->pq', self.g_abab[:, o, o, :]))
        self.eps = np.diag(self.f).copy()
        self.e_core = float(e_core)

    @classmethod
    def from_mf(cls, mf, frozen_core=0):
        """The active space of a closed-shell RHF reference with the lowest frozen_core spatial orbitals frozen."""
        return cls(*active_space(mf, frozen_core, cls.__name__))

    def integral_args(self):
        """f_aa, f_bb, g_aaaa, g_abab, g_bbbb: the beta blocks equal the alpha ones."""
        return self.f, self.f, self.g_aaaa, self.g_abab, self.g_aaaa


def active_space(mf, frozen_core, who):
    """(h1, (pq|rs), nocc, e_core) of the active spatial orbitals of a closed-shell RHF reference with the lowest
    frozen_core orbitals frozen: the core enters through its exact Coulomb and exchange operator and its energy."""
    refuse_environment(mf, who)
    if not isinstance(mf, scf.hf.RHF) or isinstance(mf, scf.rohf.ROHF):
        raise ValueError(f'{type(mf).__name__}: a closed-shell RHF reference')
    mo_occ = np.asarray(mf.mo_occ)
    if not np.all(np.isin(mo_occ, (0.0, 2.0))):
        raise ValueError('the reference is not closed shell')
    nocc = int(np.count_nonzero(mo_occ == 2.0))
    if not (isinstance(frozen_core, int) and 0 <= frozen_core < nocc):
        raise ValueError(f'frozen_core={frozen_core!r}: a count of occupied orbitals below {nocc}')
    mol, c = mf.mol, np.asarray(mf.mo_coeff)
    core, act = c[:, :frozen_core], c[:, frozen_core:]
    hcore = mf.get_hcore()
    e_core = mol.energy_nuc()
    if frozen_core:
        dm_core = 2.0 * core @ core.T
        vj, vk = scf.hf.get_jk(mol, dm_core)          # exact, like the active integrals
        v_core = vj - 0.5 * vk
        e_core += float(np.einsum('pq,qp->', dm_core, hcore + 0.5 * v_core))
        hcore = hcore + v_core
    h1 = act.T @ hcore @ act
    eri = ao2mo.restore(1, ao2mo.kernel(mol, act), act.shape[1])
    return h1, eri, nocc - frozen_core, e_core


class AntisymmetricBlock:
    """An array antisymmetric within axis groups <-> its unique elements (sorted index tuples per group)."""

    def __init__(self, dims, groups):
        self.shape = tuple(dims)
        self.groups = list(groups)
        self.combos = [np.array(list(combinations(range(self.shape[g[0]]), len(g))), dtype=int).reshape(-1, len(g))
                       for g in self.groups]
        self.size = int(np.prod([len(c) for c in self.combos]))
        self.perms = [[(p, _perm_sign(p)) for p in permutations(range(len(g)))] for g in self.groups]

    def _index(self, choice):
        idx = [None] * len(self.shape)
        for gi, (g, c, (p, _)) in enumerate(zip(self.groups, self.combos, choice)):
            shape = [1] * len(self.groups)
            shape[gi] = len(c)
            for t, ax in enumerate(g):
                idx[ax] = c[:, p[t]].reshape(shape)
        return tuple(idx)

    def index_tuples(self):
        """The index tuple of every packed element, in packing order (array (size, ndim)): each group sorted."""
        idx = self._index([(tuple(range(len(g))), 1) for g in self.groups])
        return np.stack([x.ravel() for x in np.broadcast_arrays(*idx)], axis=1)

    def unpack(self, x):
        full = np.zeros(self.shape)
        grid = x.reshape([len(c) for c in self.combos])
        for choice in product(*self.perms):
            full[self._index(choice)] = np.prod([s for _, s in choice]) * grid
        return full

    def pack(self, full):
        return full[self._index([(tuple(range(len(g))), 1) for g in self.groups])].ravel()

    def diagonal(self, energies):
        """Sum over axes of energies[axis][index] on the unique grid."""
        idx = self._index([(tuple(range(len(g))), 1) for g in self.groups])
        d = 0.0
        for ax, e in enumerate(energies):
            d = d + e[idx[ax]]
        return np.broadcast_to(d, [len(c) for c in self.combos]).ravel()


def ion_block(k, no, nv):
    """Packing of class k, r_k(a_1..a_{k-1}, i_1..i_k), antisymmetric among the a's and among the i's."""
    groups = [g for g in (tuple(range(k - 1)), tuple(range(k - 1, 2 * k - 1))) if g]
    return AntisymmetricBlock([nv] * (k - 1) + [no] * k, groups)


class IPUCC:
    """IP-UCC(rank, bch, kmax) of a closed-shell RHF reference (module docstring).

    mf: the converged RHF. rank: cluster rank r. bch: nested commutators M. kmax: highest ion class K.
    dyson: the Dyson form (not built here, refused). spin: 'so' or 'restricted'. manifold: 'ip'.
    frozen_core: spatial orbitals left out of the correlation. numerics: the Numerics object (its `ucc` section).
    Restricted spin at bch >= 4 runs merged equations that take each abab block equal to its spin flip
    (t2_abab(a,b,i,j) = t2_abab(b,a,j,i)); the iteration keeps that symmetry, and it is not checked.
    """

    def __init__(self, mf, rank=2, bch=2, kmax=2, dyson=False, spin='so', manifold='ip', frozen_core=0,
                 numerics=None):
        if manifold not in MANIFOLDS:
            raise ValueError(f'manifold={manifold!r}: one of {MANIFOLDS}')
        if dyson:
            raise ValueError('dyson=True: IPUCC solves the non-Dyson cation matrix and would run the Dyson equations '
                             'as if they were that matrix; the Dyson form is the class DysonUCC '
                             '(SingleReference.CC.ucc.dyson)')
        self.spec = UCCSpec(rank=rank, bch=bch, kmax=kmax, sector=manifold, dyson=dyson, spin=spin)
        self.numerics = numerics_or_default(numerics)
        self.eqs = equations(self.spec)
        self.restricted = spin == 'restricted'
        hamiltonian = RestrictedHamiltonian if self.restricted else SpinOrbitalHamiltonian
        self.ham = hamiltonian.from_mf(mf, frozen_core)
        self.frozen_core = frozen_core
        self._layout()

    def _layout(self):
        """Amplitude and ion blocks of self.spec on self.ham, and an empty state."""
        no, nv, kmax = self.ham.no, self.ham.nv, self.spec.kmax
        # amplitude blocks (rank n, spin pattern, antisymmetric groups); ion blocks (class k, pattern, packing).
        # Spin orbitals: one block per rank and class, pattern ''.
        if self.restricted:
            self.amp_blocks = [(n, p, same_spin_groups(p, n)) for n in self.ranks for p in spin_blocks(n, n, False)]
            self.ion = [(k, p, AntisymmetricBlock([nv] * (k - 1) + [no] * k, same_spin_groups(p, k - 1)))
                        for k in range(1, kmax + 1) for p in spin_blocks(k - 1, k, True)]
        else:
            self.amp_blocks = [(n, '', None) for n in self.ranks]
            self.ion = [(k, '', ion_block(k, no, nv)) for k in range(1, kmax + 1)]
        self.solved, self.mirrors = spin_flip_mirrors(self.amp_blocks)
        self.blocks = [b for _, _, b in self.ion]
        self.offsets = np.cumsum([0] + [b.size for b in self.blocks])
        self.dim = int(self.offsets[-1])
        self.ground = None
        self.roots = {}
        self.numerical_flags = []
        self._inter = None
        self._bare = None

    @property
    def ranks(self):
        return self.spec.ranks

    def amp_args(self, t):
        """(t blocks, l blocks, integrals, o, v), l = t^dagger in (occ.., vir..) order; the integrals are f, g in
        spin orbitals and f_aa, f_bb, g_aaaa, g_abab, g_bbbb restricted."""
        h = self.ham
        ls = [x.transpose(list(range(x.ndim // 2, x.ndim)) + list(range(x.ndim // 2))).copy() for x in t]
        ints = h.integral_args() if self.restricted else (h.f, h.g)
        return tuple(t) + tuple(ls) + ints + (h.o, h.v)

    @staticmethod
    def _suffix(pattern):
        return f'_{pattern}' if pattern else ''

    def solve_ground(self):
        """Projective UCC: t_n <- t_n - r_n / (sum eps_a - sum eps_i), DIIS, until max |r| < ucc.conv_tol. Returns the
        total energy E_0 + e_core; self.ground holds t, the active energy e0, the residual and the iterations.
        Restricted: only the blocks with at least as many alpha as beta virtual labels are solved; the others are
        their spin flips (spin_flip_mirrors), equal on a closed-shell reference."""
        h, num = self.ham, self.numerics.ucc
        eo, ev = h.eps[h.o], h.eps[h.v]
        blocks = [self.amp_blocks[i] for i in self.solved]
        dens = []
        for n, _, _ in blocks:
            d = 0.0
            for k in range(n):
                d = np.add.outer(d, ev) if k else ev
            for k in range(n):
                d = np.add.outer(d, -eo)
            dens.append(d)
        t = [np.zeros(d.shape) for d in dens]
        sizes = np.cumsum([0] + [x.size for x in t])
        diis = lib.diis.DIIS()
        diis.space, diis.incore = num.diis_space, True
        rmax = np.inf
        for it in range(num.max_cycle):
            args = self.amp_args(self.all_blocks(t))
            # projected: the DIIS extrapolation and the update can leave the antisymmetric subspace
            res = [antisymmetrize(getattr(self.eqs, f'residual{n}{self._suffix(p)}')(*args), g)
                   for n, p, g in blocks]
            rmax = max(float(np.max(np.abs(r))) for r in res)
            e0 = float(self.eqs.energy(*args))
            if rmax < num.conv_tol:
                break
            if it == num.max_cycle - 1:
                flag('ucc_ground_unconverged',
                     f'UCC ground state not converged in {num.max_cycle} cycles: max |residual| {rmax:.2e} Ha '
                     f'against conv_tol {num.conv_tol:.1e} Ha. The amplitudes are the last iterate; raise '
                     f'ucc.max_cycle.', UCCGroundNotConverged, into=self.numerical_flags)
                break
            x = np.concatenate([(a - r / d).ravel() for a, r, d in zip(t, res, dens)])
            x = diis.update(x, xerr=x - np.concatenate([a.ravel() for a in t]))
            t = [antisymmetrize(x[sizes[k]:sizes[k + 1]].reshape(dens[k].shape), g)
                 for k, (_, _, g) in enumerate(blocks)]
        self.ground = dict(t=self.all_blocks(t), e0=e0, residual=rmax, iterations=it,
                           converged=bool(rmax < num.conv_tol))
        self._inter = None
        self._bare = None
        self.roots = {}
        return e0 + h.e_core

    def all_blocks(self, solved):
        """Every amplitude block, in amp_blocks order, from the solved ones and the spin flips of their mirrors."""
        return fill_mirrors(len(self.amp_blocks), self.solved, self.mirrors, solved)

    def _ready(self):
        if self.ground is None:
            raise RuntimeError('solve_ground() first')
        if self._inter is None:
            self._args = self.amp_args(self.ground['t'])
            blocks = {(k, l) for k in range(1, self.spec.kmax + 1) for l in range(1, self.spec.kmax + 1)}
            self._inter = self.eqs.build_intermediates(blocks, *self._args)

    def matvec(self, x, bare33=False):
        """(Hbar_M - E_0) x on the packed ion vector. bare33 (restricted, kmax 3): the 3h2p-3h2p block replaced by
        <I| H - E_HF |J> of the untransformed Hamiltonian, every other block exact (the first stage of the two-step
        root search)."""
        self._ready()
        if bare33:
            self._ready_bare()
        kmax = self.spec.kmax
        r = [b.unpack(x[self.offsets[i]:self.offsets[i + 1]]) for i, b in enumerate(self.blocks)]
        by_class = {l: [r[i] for i, (k, _, _) in enumerate(self.ion) if k == l] for l in range(1, kmax + 1)}
        out = []
        for i, (k, p, block) in enumerate(self.ion):
            s = -self.class_energy(k) * r[i]
            for l in range(1, kmax + 1):
                if bare33 and k == l == 3:
                    # E_0 subtracted above becomes E_HF on this block
                    s = s + (self.ground['e0'] - self._e_hf) * r[i] + getattr(self._bare, f'sigma33_{p}')(
                        *by_class[3], *self._args, self._bare_inter)
                    continue
                s = s + getattr(self.eqs, f'sigma{k}{l}{self._suffix(p)}')(*by_class[l], *self._args, self._inter)
            out.append(block.pack(s))
        return np.concatenate(out)

    def _ready_bare(self):
        """The bare 3h2p-3h2p equations (UCCSpec truncation 'bare33') and the active Hartree-Fock energy."""
        if not (self.restricted and self.spec.kmax == 3 and self.spec.truncation == 'full'):
            raise ValueError('the bare 3h2p block (two_step) is built for the restricted kmax 3 IP-UCC')
        if getattr(self, '_bare', None) is None:
            self._bare = equations(UCCSpec(rank=2, bch=2, kmax=3, spin='restricted', truncation='bare33'))
            self._bare_inter = self._bare.build_intermediates({(3, 3)}, *self._args)
            zero = self.amp_args([np.zeros_like(t) for t in self.ground['t']])
            self._e_hf = float(self.eqs.energy(*zero))

    def class_energy(self, k):
        """E_0 subtracted from the diagonal block of ion class k (the same for every class here)."""
        return self.ground['e0']

    def diagonal(self):
        """Zeroth-order diagonal: sum eps_a - sum eps_i of every ion determinant."""
        h = self.ham
        eo, ev = h.eps[h.o], h.eps[h.v]
        return np.concatenate([b.diagonal([ev] * (k - 1) + [-eo] * k) for k, _, b in self.ion])

    def dense_matrix(self):
        """The cation matrix, column by column (small spaces and checks)."""
        return np.column_stack([self.matvec(np.eye(1, self.dim, j)[0]) for j in range(self.dim)])

    def hermiticity(self, nvec=8, seed=0):
        """max |A - A^T| of the cation matrix on nvec random vectors."""
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((nvec, self.dim))
        x /= np.linalg.norm(x, axis=1)[:, None]
        mx = np.array([self.matvec(v) for v in x])
        a = x @ mx.T
        return float(np.max(np.abs(a - a.T)))

    def homo(self):
        """The hole index of the highest occupied (alpha) orbital, the Koopmans determinant of the first IP."""
        return self.ham.no - 1 if self.restricted else self.ham.no // 2 - 1

    def principal_ip(self, hole, two_step=False):
        """The root of largest weight on the Koopmans determinant of `hole`, a spin orbital (restricted: an active
        occupied orbital): (IP in Hartree, the ion vector, its 1h weight). Only the determinants of the hole's M_s
        enter, so a root never mixes with its degenerate partner of the other spin. Dense (eigh) when that sector has
        at most ucc.dense_limit determinants, else Davidson following the Koopmans vector (the matrix conserves M_s).
        self.roots[hole] records whether the root converged; an unconverged one is kept and flagged
        'ucc_root_unconverged'.

        two_step (restricted, kmax 3, Davidson branch): the root is first converged with the 3h2p-3h2p block of the
        bare Hamiltonian (a few bare-integral terms, while the transformed block holds hundreds of contractions),
        then the Davidson continues with the full matrix from that vector, following it. The result is the full root;
        self.roots[hole]['two_step'] holds the bare-block IP and the products of each stage."""
        num = self.numerics.ucc
        if not (isinstance(hole, (int, np.integer)) and 0 <= hole < self.ham.no):
            raise ValueError(f'hole={hole!r}: an occupied orbital index below {self.ham.no}')
        self._ready()
        ms = self.ion_ms()
        sector = np.flatnonzero(ms == ms[hole])
        koopmans = np.eye(1, self.dim, hole)[0]
        converged, stages = True, {}
        if sector.size <= num.dense_limit:
            a = np.column_stack([self.matvec(np.eye(1, self.dim, j)[0])[sector] for j in sector])
            w, v = np.linalg.eigh(0.5 * (a + a.T))
            b = int(np.argmax(v[int(np.flatnonzero(sector == hole)[0])] ** 2))
            ip, x = float(w[b]), np.zeros(self.dim)
            x[sector] = v[:, b]
        else:
            start = koopmans
            if two_step:
                start, stages = self._bare_stage(koopmans)
            count = [0]

            def full(v):
                count[0] += 1
                return self.matvec(v)
            e, X, conv = solve_symmetric(full, self.diagonal(), nroots=1, x0=start,
                                         pick=overlap_pick(start), tol_residual=num.root_residual_tol,
                                         tol_eig=num.root_eig_tol, max_cycle=num.root_max_cycle,
                                         max_subspace=num.root_max_subspace, label='IP-UCC')
            ip, x, converged = float(e[0]), np.asarray(X[:, 0]), bool(conv[0])
            if two_step:
                stages['two_step']['products_full'] = count[0]
            if not converged:
                flag('ucc_root_unconverged',
                     f'IP-UCC root of hole {hole} not converged in {num.root_max_cycle} Davidson cycles '
                     f'(residual tolerance {num.root_residual_tol:.1e}, eigenvalue tolerance {num.root_eig_tol:.1e} '
                     f'Ha). The root is the last iterate; raise ucc.root_max_cycle.', UCCRootNotConverged,
                     into=self.numerical_flags)
        n1 = self.blocks[0].size
        z = float(np.sum(x[:n1] ** 2))
        self.roots[int(hole)] = dict(ip=ip, z=z, converged=converged, **stages)
        return ip, x, z

    def _bare_stage(self, koopmans):
        """(start vector, stage record) of the two-step search: the root of the bare-3h2p matrix following the
        Koopmans vector."""
        num = self.numerics.ucc
        self._ready_bare()
        count = [0]

        def bare(v):
            count[0] += 1
            return self.matvec(v, bare33=True)
        e, X, conv = solve_symmetric(bare, self.diagonal(), nroots=1, x0=koopmans, pick=overlap_pick(koopmans),
                                     tol_residual=num.root_residual_tol, tol_eig=num.root_eig_tol,
                                     max_cycle=num.root_max_cycle, max_subspace=num.root_max_subspace,
                                     label='IP-UCC bare 3h2p')
        return np.asarray(X[:, 0]), dict(two_step=dict(ip_bare=float(e[0]), converged_bare=bool(conv[0]),
                                                        products_bare=count[0]))

    def ion_ms(self):
        """Twice the M_s of every packed ion determinant (removing an alpha electron gives -1); the restricted
        cation space is the alpha-hole sector alone."""
        if self.restricted:
            return np.full(self.dim, -1)
        no = self.ham.no
        sz2 = 1 - 2 * self.ham.spin                       # +1 alpha, -1 beta
        out = []
        for k, block in enumerate(self.blocks, start=1):
            parts = []
            for g, combo in zip(block.groups, block.combos):
                virtual = g[0] < k - 1
                labels = combo + no if virtual else combo
                parts.append((1 if virtual else -1) * sz2[labels].sum(axis=1))
            m = parts[0]
            for p in parts[1:]:
                m = np.add.outer(m, p)
            out.append(np.asarray(m).ravel())
        return np.concatenate(out)


def spin_flip_mirrors(amp_blocks):
    """(solved block indices, {mirror index: (solved index, axes)}). A restricted block (n, p) with fewer alpha than
    beta virtual labels is the spin flip of the block whose pattern swaps alpha and beta: with alpha before beta in
    each group, t_flip = t.transpose(axes), the beta run of each group moved to the front. No sign: an amplitude has as
    many alpha virtual as alpha occupied labels, so both groups take the same permutation and its parity cancels.
    Spin-orbital blocks (pattern '') are all solved."""
    index = {(n, p): i for i, (n, p, _) in enumerate(amp_blocks)}
    solved, mirrors = [], {}
    for j, (n, p, _) in enumerate(amp_blocks):
        if not p or p[:n].count('a') >= p[:n].count('b'):
            solved.append(j)
            continue
        ka, ko = p[:n].count('a'), p[n:].count('a')
        source = 'a' * (n - ka) + 'b' * ka + 'a' * (n - ko) + 'b' * ko       # p with alpha and beta swapped
        vir = list(range(n - ka, n)) + list(range(n - ka))
        occ = [n + k for k in list(range(n - ko, n)) + list(range(n - ko))]
        mirrors[j] = (index[(n, source)], vir + occ)
    return solved, mirrors


def fill_mirrors(nblocks, solved, mirrors, arrays):
    """All nblocks amplitude blocks from the arrays of the solved ones (spin_flip_mirrors gives solved and mirrors)."""
    out = [None] * nblocks
    for i, x in zip(solved, arrays):
        out[i] = x
    for j, (i, axes) in mirrors.items():
        out[j] = out[i].transpose(axes)
    return out


def antisymmetrize(x, groups=None):
    """Projection of an amplitude onto the space antisymmetric within each axis group (default: the virtual and the
    occupied axes of a spin-orbital (a.., i..) amplitude)."""
    if groups is None:
        n = x.ndim // 2
        groups = [tuple(range(n)), tuple(range(n, 2 * n))]
    for g in groups:
        if len(g) < 2:
            continue
        out = np.zeros_like(x)
        perms = list(permutations(g))
        for p in perms:
            axes = list(range(x.ndim))
            for src, dst in zip(g, p):
                axes[src] = dst
            out += _perm_sign([g.index(k) for k in p]) * x.transpose(axes)
        x = out / len(perms)
    return x


def _perm_sign(p):
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s
