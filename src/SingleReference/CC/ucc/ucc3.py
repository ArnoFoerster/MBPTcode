"""IP-UCC3: the fourth-order member of the IP-UCC ladder (IP-UCC2, IP-UCCSD[M=2], IP-UCC3) for a closed-shell
reference.

Ground state |Psi_0> = exp(sigma_2 + sigma_3) exp(sigma_1) |Phi_0>. exp(sigma_1) is a unitary orbital rotation kept to
all orders and fixed by the singles condition <Phi_i^a| Hbar |0> = 0 at T_1 = 0 in the rotated, semicanonical orbitals
(as the singles of CC3); T_2 solves its equation through third order and T_3 is the leading, second-order triples.
Cation: the Hermitian matrix over 1h + 2h1p + 3h2p, each block through the order a fourth-order principal IP needs
(1h/1h 4, 1h/2h1p 3, 2h1p/2h1p and 1h/3h2p 2, 2h1p/3h2p 1, 3h2p/3h2p 0), each diagonal block minus E_0 through its own
order (4, 2, 0). The principal IP is exact through fourth order. The equations are those of UCCSDT with four nested
commutators filtered by perturbation order (UCCSpec(truncation='ucc3'), src/CodeGeneration/ucc/generate.py).

    from pyscf import gto, scf
    from src.CodeGeneration.ucc.generate import GenerateUCC
    from src.SingleReference.CC.ucc.cache import UCCSpec
    from src.SingleReference.CC.ucc.ucc3 import IPUCC3
    GenerateUCC(UCCSpec(rank=3, bch=4, kmax=3, spin='restricted', truncation='ucc3'))
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g')).run()
    ucc3 = IPUCC3(mf, frozen_core=1)
    ucc3.solve_ground()
    ip, vector, z = ucc3.principal_ip(ucc3.homo())

The rotation stops when max |R1| < ucc.conv_tol within ucc.max_cycle rotations; at each rotation the doubles (DIIS)
and the triples (a direct update: their residual is the orbital-energy denominator times t3 plus doubles-only terms,
so no triples copies are stored) solve to ucc.conv_tol within ucc.max_cycle iterations. A checkpoint file keeps the
orbitals and amplitudes after every rotation, and solve_ground resumes from it.
"""
import os

import numpy as np
from pyscf import ao2mo, lib
from scipy.linalg import eigh, expm

from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import numerics_or_default
from src.SingleReference.CC.ucc.cache import UCCSpec, equations
from src.SingleReference.CC.ucc.ucc import (IPUCC, RestrictedHamiltonian, SpinOrbitalHamiltonian, active_space,
                                            antisymmetrize)

#: E_0 subtracted from the diagonal block of ion class k: the energy through the order of that block
BLOCK_ENERGY = {1: 'energy4', 2: 'energy2', 3: 'energy0'}


class UCC3RotationNotConverged(RuntimeWarning):
    """The IP-UCC3 orbital rotation stopped above its singles tolerance: the orbitals and amplitudes are the last
    iterate, self.ground['converged'] is False and the named flag 'ucc3_rotation_unconverged' is raised."""


class UCC3AmplitudesNotConverged(RuntimeWarning):
    """The IP-UCC3 doubles and triples at fixed orbitals stopped above ucc.conv_tol: the rotation goes on from the last
    iterate and the named flag 'ucc3_amplitudes_unconverged' is raised (once per solve)."""


class IPUCC3(IPUCC):
    """IP-UCC3 of a closed-shell RHF reference (module docstring).

    mf: the converged RHF. spin: 'restricted' (spatial holes) or 'so'. frozen_core: spatial orbitals left out of the
    correlation. numerics: the Numerics object (its `ucc` section). from_integrals builds the same solver on given
    active-space integrals.
    """

    def __init__(self, mf, spin='restricted', frozen_core=0, numerics=None):
        h1, eri, nocc, e_core = active_space(mf, frozen_core, type(self).__name__)
        self._setup(h1, eri, nocc, e_core, spin, numerics)
        self.frozen_core = frozen_core
        # AO coefficients of the orbitals h1 is given in, and the AO overlap: a resumed rotation is mapped into them
        self.frame = (np.asarray(mf.mo_coeff)[:, frozen_core:], mf.get_ovlp())

    @classmethod
    def from_integrals(cls, h1, eri, nocc, e_core=0.0, spin='restricted', numerics=None):
        """IP-UCC3 on the active-space Hamiltonian h1, (pq|rs) with nocc doubly occupied orbitals, in the orbitals the
        reference determinant is built from (the first nocc). eri: (n, n, n, n) or pyscf's 4-fold (pairs, pairs) or
        8-fold (pairs * (pairs + 1) / 2,) packing, pairs = n (n + 1) / 2."""
        h1 = np.asarray(h1, dtype=float)
        eri = np.asarray(eri, dtype=float)
        if h1.ndim != 2 or h1.shape[0] != h1.shape[1]:
            raise ValueError(f'h1 of shape {h1.shape}: a square (n, n) matrix')
        n = h1.shape[0]
        pairs = n * (n + 1) // 2
        if eri.shape not in ((n, n, n, n), (pairs, pairs), (pairs * (pairs + 1) // 2,)):
            raise ValueError(f'eri of shape {eri.shape}: (pq|rs) of the {n} orbitals of h1, as (n, n, n, n) or '
                             f'pyscf\'s 4-fold ({pairs}, {pairs}) or 8-fold ({pairs * (pairs + 1) // 2},) packing')
        if isinstance(nocc, bool) or not isinstance(nocc, (int, np.integer)) or not 0 < nocc < n:
            raise ValueError(f'nocc={nocc!r}: a count of doubly occupied orbitals with 0 < nocc < {n}')
        self = cls.__new__(cls)
        self._setup(h1, eri if eri.ndim == 4 else ao2mo.restore(1, eri, h1.shape[0]), nocc, e_core, spin, numerics)
        self.frozen_core, self.frame = 0, None
        return self

    def _setup(self, h1, eri, nocc, e_core, spin, numerics):
        self.spec = UCCSpec(rank=3, bch=4, kmax=3, spin=spin, truncation='ucc3')
        self.numerics = numerics_or_default(numerics)
        self.eqs = equations(self.spec)
        self.restricted = spin == 'restricted'
        self.h1, self.eri, self.nocc, self.e_core = h1, eri, nocc, float(e_core)
        self.U = np.eye(h1.shape[0])
        self._hamiltonian()
        self._layout()

    def _hamiltonian(self):
        """Semicanonical orbitals of the determinant of U's first nocc orbitals; self.ham in them."""
        o = self.nocc
        D = self.U[:, :o] @ self.U[:, :o].T
        f = (self.h1 + 2 * np.einsum('pqrs,rs->pq', self.eri, D, optimize=True)
             - np.einsum('prsq,rs->pq', self.eri, D, optimize=True))
        fr = self.U.T @ f @ self.U
        V = np.zeros_like(fr)
        V[:o, :o], V[o:, o:] = eigh(fr[:o, :o])[1], eigh(fr[o:, o:])[1]
        self.U = self.U @ V
        U = self.U
        eri = np.einsum('pqrs,pi,qj,rk,sl->ijkl', self.eri, U, U, U, U, optimize=True)
        cls = RestrictedHamiltonian if self.restricted else SpinOrbitalHamiltonian
        self.ham = cls(U.T @ self.h1 @ U, eri, o, self.e_core)

    def _orbital_energies(self):
        """Spatial (occupied, virtual) semicanonical orbital energies."""
        o, eps = self.nocc, self.ham.eps
        nv = self.h1.shape[0] - o
        return (eps[:o], eps[o:]) if self.restricted else (eps[:o], eps[2 * o:2 * o + nv])

    def _singles(self, args):
        """Alpha block (a, i) of the singles residual."""
        if self.restricted:
            return self.eqs.residual1_aa(*args)
        return self.eqs.residual1(*args)[:self.h1.shape[0] - self.nocc, :self.nocc]

    def _denominators(self):
        """sum eps_a - sum eps_i of every solved amplitude block."""
        h = self.ham
        eo, ev = h.eps[h.o], h.eps[h.v]
        dens = []
        for n, _, _ in (self.amp_blocks[i] for i in self.solved):
            d = ev
            for _ in range(n - 1):
                d = np.add.outer(d, ev)
            for _ in range(n):
                d = np.add.outer(d, -eo)
            dens.append(d)
        return dens

    def _amplitudes(self, t):
        """Doubles (DIIS) and triples (direct update) of the solved blocks at fixed orbitals, from t (None: zero).
        Returns (t, max |residual|, converged)."""
        num = self.numerics.ucc
        blocks = [self.amp_blocks[i] for i in self.solved]
        dens = self._denominators()
        if t is None:
            t = [np.zeros(d.shape) for d in dens]
        direct = [n == 3 for n, _, _ in blocks]
        kept = [k for k in range(len(blocks)) if not direct[k]]
        sizes = np.cumsum([0] + [dens[k].size for k in kept])
        diis = lib.diis.DIIS()
        diis.space, diis.incore = num.diis_space, True
        rmax = np.inf
        for _ in range(num.max_cycle):
            args = self.amp_args(self.all_blocks(t))
            # projected: the update can leave the antisymmetric subspace
            res = [antisymmetrize(getattr(self.eqs, f'residual{n}{self._suffix(p)}')(*args), g) for n, p, g in blocks]
            rmax = max(float(np.max(np.abs(r))) for r in res)
            if rmax < num.conv_tol:
                return t, rmax, True
            x = np.concatenate([(t[k] - res[k] / dens[k]).ravel() for k in kept])
            x = diis.update(x, xerr=x - np.concatenate([t[k].ravel() for k in kept]))
            new = list(t)
            for j, k in enumerate(kept):
                new[k] = antisymmetrize(x[sizes[j]:sizes[j + 1]].reshape(dens[k].shape), blocks[k][2])
            for k in range(len(blocks)):
                if direct[k]:
                    new[k] = antisymmetrize(t[k] - res[k] / dens[k], blocks[k][2])
            t = new
        return t, rmax, False

    def solve_ground(self, checkpoint=None):
        """Rotate the orbitals until the singles condition holds, solving T_2 and T_3 in each orbital set. Returns the
        total energy through fourth order (energy4 + e_core). checkpoint: an .npz file written after every rotation;
        an existing one is resumed (its orbitals mapped into this reference's frame, whose canonical orbitals may
        differ in sign or within degenerate sets); one at or past ucc.max_cycle rotations is refused. self.ground
        holds t, e0 (= e0_block[1]), e0_block {class: E_0 through that block's order}, the residuals, the rotations
        taken and the singles residual of each."""
        num = self.numerics.ucc
        t, it0, history = None, 0, []
        if checkpoint is not None and os.path.exists(checkpoint):
            t, it0, history = self._resume(checkpoint)
            if it0 >= num.max_cycle:
                raise ValueError(f'{checkpoint}: the checkpoint is at rotation {it0}, at or past ucc.max_cycle = '
                                 f'{num.max_cycle}; resume it with ucc.max_cycle above {it0}')
            self._hamiltonian()                       # self.ham in the resumed orbitals
        amp_flagged, ok = False, False
        r = rmax = np.inf
        it = it0
        for it in range(it0, num.max_cycle):
            self._hamiltonian()
            t, rmax, ok = self._amplitudes(t)
            if not ok and not amp_flagged:
                flag('ucc3_amplitudes_unconverged',
                     f'IP-UCC3 doubles and triples not converged in {num.max_cycle} cycles at rotation {it}: max '
                     f'|residual| {rmax:.2e} Ha against conv_tol {num.conv_tol:.1e} Ha. The rotation continues from '
                     'the last iterate; raise ucc.max_cycle.', UCC3AmplitudesNotConverged, into=self.numerical_flags)
                amp_flagged = True
            r1 = self._singles(self.amp_args(self.all_blocks(t)))
            r = float(np.max(np.abs(r1))) if r1.size else 0.0
            history.append(r)
            if r < num.conv_tol:
                break
            if it == num.max_cycle - 1:
                flag('ucc3_rotation_unconverged',
                     f'IP-UCC3 orbital rotation not converged in {num.max_cycle} rotations: max |R1| {r:.2e} Ha '
                     f'against conv_tol {num.conv_tol:.1e} Ha. The orbitals and amplitudes are the last iterate; '
                     'raise ucc.max_cycle.', UCC3RotationNotConverged, into=self.numerical_flags)
                break
            eo, ev = self._orbital_energies()
            n, o = self.h1.shape[0], self.nocc
            K = np.zeros((n, n))
            K[o:, :o] = -r1 / (ev[:, None] - eo[None, :])
            K[:o, o:] = -K[o:, :o].T
            self.U = self.U @ expm(K)
            if checkpoint is not None:
                self._save(checkpoint, t, it + 1, history)
        args = self.amp_args(self.all_blocks(t))
        e0 = {k: float(getattr(self.eqs, name)(*args)) for k, name in BLOCK_ENERGY.items()}
        self.ground = dict(t=self.all_blocks(t), e0=e0[1], e0_block=e0, residual=rmax, singles_residual=r,
                           rotations=it, rotation=float(np.linalg.norm(self.U[self.nocc:, :self.nocc])),
                           singles_history=[float(x) for x in history], converged=bool(r < num.conv_tol and ok))
        self._inter = None
        self.roots = {}
        return e0[1] + self.e_core

    def class_energy(self, k):
        """E_0 through the order of the diagonal block of ion class k (BLOCK_ENERGY)."""
        return self.ground['e0_block'][k]

    def _save(self, path, t, it, history):
        """Orbitals, solved amplitude blocks, the next rotation, the singles history and the frame, atomically."""
        tmp = path + '.tmp.npz'
        extra = {} if self.frame is None else {'C': self.frame[0]}
        np.savez(tmp, U=self.U, nt=len(t), it=it, r1=np.asarray(history, float), **extra,
                 **{f't{k}': x for k, x in enumerate(t)})
        os.replace(tmp, path)

    def _resume(self, path):
        with np.load(path) as ck:
            U = ck['U']
            t = [ck[f't{k}'] for k in range(int(ck['nt']))]
            it, history = int(ck['it']), list(ck['r1'])
            C_old = ck['C'] if 'C' in ck else None
        if U.shape != self.U.shape or len(t) != len(self.solved):
            raise ValueError(f'{path}: checkpoint of another system ({U.shape[0]} orbitals, {len(t)} blocks)')
        if self.frame is not None and C_old is not None:
            # the stored orbitals in this reference's orbital frame: U <- C^T S C_old U
            U = self.frame[0].T @ self.frame[1] @ C_old @ U
        self.U = U
        return t, it, history
