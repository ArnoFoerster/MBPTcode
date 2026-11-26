"""IP-UCC2: the unitary counterpart of CC2 for ionization potentials of a closed-shell reference.

Ground state |Psi_0> = exp(sigma_2) exp(sigma_1) |Phi_0>, sigma_n = T_n - T_n^dagger. exp(sigma_1) is an orbital
rotation kept to all orders; the doubles are first order in the rotated orbitals,

    t_ij^ab = <ij||ab> / (e_i + e_j - e_a - e_b),

with e_p the semicanonical orbital energies of the rotated determinant. The rotation is fixed by the CC2 singles
condition <Phi_i^a| H~ + [H~, sigma_2] |Phi_0> = 0, H~ = exp(-sigma_1) H exp(sigma_1), the CCSD singles equation at
T_1 = 0 in the rotated orbitals.

Cation: the Hermitian matrix over 1h + 2h1p with the 1h block through second order, the 1h/2h1p coupling <ij||ka> at
first order and the 2h1p block at zeroth order (e_a - e_i - e_j). Without the rotation (rotate=False) it is the
non-Dyson IP-ADC(2) matrix; the principal IP is exact through second order either way. The 2h1p block is diagonal,
so a root solves the folded 1h problem omega = eig[A + C (omega - D)^-1 C^T] exactly, by a secant iteration on the
root of largest weight on the chosen hole.

    from pyscf import gto, scf
    from src.SingleReference.CC.ucc.ucc2 import IPUCC2
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g')).run()
    ucc2 = IPUCC2(mf, frozen_core=1)
    e = ucc2.solve_ground()
    ip, vector, z = ucc2.principal_ip(ucc2.homo())

Holes are spatial indices of the active occupied orbitals (alpha); spin orbitals are interleaved (alpha, beta).
"""
import numpy as np
from scipy.linalg import eigh, expm

from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import numerics_or_default
from src.SingleReference.CC.ucc.ucc import active_space


class UCC2RotationNotConverged(RuntimeWarning):
    """The IP-UCC2 orbital rotation stopped above its singles tolerance: the orbitals are the last iterate,
    self.ground['converged'] is False and the named flag 'ucc2_rotation_unconverged' is raised."""


class UCC2RootNotConverged(RuntimeWarning):
    """The IP-UCC2 secant search stopped above its tolerance: the root is the last iterate, self.roots[hole] says
    converged False and the named flag 'ucc2_root_unconverged' is raised."""


class IPUCC2:
    """IP-UCC2 of a closed-shell RHF reference (module docstring).

    mf: the converged RHF. frozen_core: spatial orbitals left out of the correlation. rotate: False keeps the
    canonical orbitals (non-Dyson IP-ADC(2)). numerics: the Numerics object; its `ucc` section gives the singles
    tolerance (conv_tol) and cap (max_cycle), and the secant tolerance (root_eig_tol) and cap (root_max_cycle).
    """

    def __init__(self, mf, frozen_core=0, rotate=True, numerics=None):
        if not isinstance(rotate, bool):
            raise ValueError(f'rotate={rotate!r}: True or False')
        self.numerics = numerics_or_default(numerics)
        self.h1, eri, self.no, self.e_core = active_space(mf, frozen_core, type(self).__name__)
        self.nmo = self.h1.shape[0]
        self.eri = eri
        self.frozen_core, self.rotate = frozen_core, rotate
        self.U = np.eye(self.nmo)
        self.ground = None
        self.roots = {}
        self.numerical_flags = []

    def solve_ground(self):
        """Rotate the orbitals until max |singles residual| < ucc.conv_tol (rotate=False: canonical orbitals, one
        pass). Returns the total energy: the energy of the rotated determinant plus the second-order doubles energy
        (1/4) sum <ij||ab> t_ij^ab, which is the MP2 energy at rotate=False. self.ground holds that energy, the
        residual, the rotations taken, the norm of the occupied-virtual rotation and whether the singles condition was
        met (an unmet one keeps the last orbitals, flagged 'ucc2_rotation_unconverged')."""
        num = self.numerics.ucc
        o, n = self.no, self.nmo
        r = np.inf
        for it in range(num.max_cycle):
            self._build()
            res = self.singles_residual()
            r = float(np.max(np.abs(res))) if res.size else 0.0
            if not self.rotate or r < num.conv_tol:
                break
            if it == num.max_cycle - 1:
                flag('ucc2_rotation_unconverged',
                     f'IP-UCC2 orbital rotation not converged in {num.max_cycle} steps: max |R1| {r:.2e} Ha against '
                     f'conv_tol {num.conv_tol:.1e} Ha. The orbitals are the last iterate; raise ucc.max_cycle.',
                     UCC2RotationNotConverged, into=self.numerical_flags)
                break
            e = self.eps
            step = -res / (e[None, o:] - e[:o, None])
            K = np.zeros((n, n))
            K[o:, :o] = step.T
            K[:o, o:] = -step
            self.U = self.U @ expm(K)
        self.ground = dict(energy=self.energy(), residual=r, iterations=it, rotation=self.rotation_norm(),
                           converged=bool(not self.rotate or r < num.conv_tol))
        self.roots = {}
        self.__dict__.pop('A', None)
        return self.ground['energy']

    def energy(self):
        """Total energy of the current orbitals: e_core + sum_i (h + f)_ii over the occupied rotated orbitals, plus
        (1/4) sum <ij||ab> t_ij^ab."""
        o = self.no
        h = self.U.T @ self.h1 @ self.U
        e_det = float(np.trace(h[:o, :o] + self.f[:o, :o]))
        return self.e_core + e_det + 0.25 * float(np.sum(self.oovv * self.t2))

    def rotation_norm(self):
        """Norm of the occupied-virtual block of the accumulated rotation (0 for the canonical orbitals)."""
        return float(np.linalg.norm(self.U[self.no:, :self.no]))

    def _build(self):
        """Fock operator of the rotated determinant, semicanonical orbitals, rotated integrals, first-order doubles."""
        o = self.no
        D = self.U[:, :o] @ self.U[:, :o].T
        f = (self.h1 + 2 * np.einsum('pqrs,rs->pq', self.eri, D, optimize=True)
             - np.einsum('prsq,rs->pq', self.eri, D, optimize=True))
        fr = self.U.T @ f @ self.U
        eo, vo = eigh(fr[:o, :o])
        ev, vv = eigh(fr[o:, o:])
        V = np.zeros_like(fr)
        V[:o, :o], V[o:, o:] = vo, vv
        self.U = self.U @ V
        self.f = V.T @ fr @ V
        self.eps = np.concatenate([eo, ev])
        g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', self.eri, self.U, self.U, self.U, self.U, optimize=True)
        self.g = g.transpose(0, 2, 1, 3)                    # <pq|rs>
        es = np.repeat(self.eps, 2)
        self.eo, self.ev = es[:2 * o], es[2 * o:]
        self.fso = np.kron(self.f, np.eye(2))
        self.oovv = self.so_block('o', 'o', 'v', 'v')
        self.t2 = self.oovv / (self.eo[:, None, None, None] + self.eo[None, :, None, None]
                               - self.ev[None, None, :, None] - self.ev[None, None, None, :])

    def so_block(self, *spaces):
        """Antisymmetrized spin-orbital <pq||rs> on the 'o'/'v' spaces given (spin orbitals interleaved)."""
        o = self.no
        sl = {'o': slice(0, o), 'v': slice(o, self.nmo)}
        P, Q, R, S = (sl[s] for s in spaces)
        a = self.g[P, Q, R, S]
        b = self.g[P, Q, S, R].transpose(0, 1, 3, 2)
        G = np.zeros(tuple(2 * x for x in a.shape))
        for s in (0, 1):
            for t in (0, 1):
                G[s::2, t::2, s::2, t::2] += a
                G[s::2, t::2, t::2, s::2] -= b
        return G

    def singles_residual(self):
        """CC2 singles residual at T_1 = 0 in the rotated orbitals, its alpha block (occ, vir)."""
        o2 = 2 * self.no
        fov = self.fso[:o2, o2:]
        t2 = self.t2
        r = (fov + np.einsum('imae,me->ia', t2, fov, optimize=True)
             - 0.5 * np.einsum('imef,maef->ia', t2, self.so_block('o', 'v', 'v', 'v'), optimize=True)
             - 0.5 * np.einsum('mnae,nmei->ia', t2, self.so_block('o', 'o', 'v', 'o'), optimize=True))
        return r[0::2, 0::2]

    def cation_blocks(self):
        """The 1h block A (second order), the coupling C (1h x 2h1p with i < j) and the 2h1p diagonal D."""
        if self.ground is None:
            raise RuntimeError('solve_ground() first')
        o2 = 2 * self.no
        t2 = self.t2
        x = 0.25 * np.einsum('kmab,lmab->kl', self.oovv, t2, optimize=True)
        A = -self.fso[:o2, :o2] - x - x.T
        ooov = self.so_block('o', 'o', 'o', 'v')
        iu, ju = np.triu_indices(o2, 1)
        C = ooov[iu, ju].transpose(1, 0, 2).reshape(o2, -1)
        D = (self.ev[None, :] - self.eo[iu][:, None] - self.eo[ju][:, None]).reshape(-1)
        self.A, self.C, self.D = A, C, D
        return A, C, D

    def homo(self):
        """The spatial index of the highest occupied active orbital."""
        return self.no - 1

    def principal_ip(self, hole, level=None):
        """The root of largest weight on `hole` (or on the degenerate holes in `level`, which holds `hole`): (IP in
        Hartree, the normalized eigenvector of the cation matrix over 1h + 2h1p in the order of cation_blocks, its
        total 1h weight z). self.roots[hole] also records the weight on the holes and whether the root converged."""
        num = self.numerics.ucc

        def is_hole(h):
            return isinstance(h, (int, np.integer)) and 0 <= h < self.no
        if not is_hole(hole):
            raise ValueError(f'hole={hole!r}: an active occupied orbital index below {self.no}')
        if level is not None and not (all(is_hole(h) for h in level) and hole in level):
            raise ValueError(f'level={level!r}: active occupied orbital indices below {self.no} that include hole '
                             f'{hole}')
        if not hasattr(self, 'A'):
            self.cation_blocks()
        k = [2 * h for h in (level if level else [hole])]

        def folded(w):
            val, vec = eigh(self.A + (self.C / (w - self.D)) @ self.C.T)
            j = int(np.argmax(np.sum(vec[k] ** 2, axis=0)))
            return val[j], vec[:, j]

        w0 = -self.eps[hole]
        l0, _ = folded(w0)
        w1, g0 = l0, l0 - w0
        converged = False
        for _ in range(num.root_max_cycle):
            l1, v = folded(w1)
            g1 = l1 - w1
            if abs(g1) < num.root_eig_tol:
                converged = True
                break
            w0, w1, g0 = w1, (w1 - g1 * (w1 - w0) / (g1 - g0)) if g1 != g0 else l1, g1
        if not converged:
            flag('ucc2_root_unconverged',
                 f'IP-UCC2 root of hole {hole} not converged in {num.root_max_cycle} secant steps: |omega - '
                 f'eig(omega)| {abs(g1):.1e} Ha against root_eig_tol {num.root_eig_tol:.1e} Ha. The root is the last '
                 f'iterate; raise ucc.root_max_cycle.', UCC2RootNotConverged, into=self.numerical_flags)
        y = (self.C.T @ v) / (w1 - self.D)
        z = 1.0 / (1.0 + float(y @ y))
        self.roots[int(hole)] = dict(ip=float(w1), z=z, weight=float(np.sum(v[k] ** 2) * z), converged=converged)
        return float(w1), np.sqrt(z) * np.concatenate([v, y]), z
