"""Second nuclear derivatives of a continuum's terms at a fixed AO density D.

With V the potential of D and the nuclei on the cavity's sites, Q the
symmetrized response and q = Q V, the solvation energy is V^T Q V / 2.
Superscripts are nuclear derivatives, the sites and the basis functions moving
with their atoms.

`EquilibriumCurvature` has every charge follow the nuclei; its pieces are
pyscf's (`pyscf.solvent.hessian.pcm`).

`HeldSlowCurvature` splits q = q_s + q_f, q_f = Q_f V at eps_inf and
q_s = M V, M = Q - Q_f, the orientational part. A molecular vibration is
faster than the solvent's reorientation: q_s is held, each charge riding its
own atom, and q_f follows. The continuum's energy is then

    q_s . V + V^T Q_f V / 2 - q_s^T M^-1 q_s / 2 ,

the functional of `solvation_loop`'s G_neq with its slow charges fixed. At the
geometry where q_s was found its gradient is the equilibrium one's, so the
two curvatures belong to one stationary point. The last term's second
derivative at fixed q_s is

    V^T M^xy V / 2 - (M^x V)^T M^-1 (M^y V) .

Each gives, at D:
    fixed (natm, natm, 3, 3), the energy's second derivative at fixed D;
    operator (natm, 3, nao, nao), the change of the charges' operator on the
      electrons, D fixed;
    answer(dD) (nsites,), the charges the change dD of the density induces;
    force_change(dD) (natm, 3), the change with dD of the continuum's force.
"""
import numpy as np
from pyscf.solvent.hessian import pcm as pyscf_hessian

from src.environments.pcm_derivatives import (potential_integral_gradient,
                                              reaction_field_fock_skeleton,
                                              require_pcm_hessian_blocks)


def _by_columns(blocks):
    """(natm, natm, 3, 3) of an array (natm, 3, natm, 3)."""
    return blocks.transpose(0, 2, 1, 3)


class _AtDensity:
    """One continuum at D: the first derivatives pyscf's Hessian reads."""

    def __init__(self, pcm, dm):
        self.pcm, self.dm = require_pcm_hessian_blocks(pcm), dm
        pcm._intermediates.pop('dm', None)
        pcm._get_vind(dm)
        atoms = range(pcm.mol.natm)
        # pyscf hands out both with the opposite sign
        self.dV = -np.asarray(pyscf_hessian.get_dvgrids(pcm, dm, atoms))
        self.dQ_V = -np.asarray(
            pyscf_hessian.get_dqsym_dx_fix_vgrids(pcm, atoms))
        self.dq = -np.asarray(pyscf_hessian.get_dqsym_dx(pcm, dm, atoms))

    def explicit(self):
        """q . V^xy at fixed charges q = Q V."""
        whole = (pyscf_hessian.analytical_hess_nuc(self.pcm, self.dm)
                 + pyscf_hessian.analytical_hess_qv(self.pcm, self.dm))
        return whole - np.einsum('Adk,Bek->ABde', self.dq, self.dV,
                                 optimize=True)


class EquilibriumCurvature:
    """Every charge follows the nuclei (module docstring)."""

    name = 'equilibrium'

    def __init__(self, field, dm):
        self.field, self.dm = field, np.asarray(dm, float)
        self.pcm = require_pcm_hessian_blocks(field.continuum('static'))
        self.pcm._get_vind(self.dm)

    def fixed(self):
        return np.asarray(self.pcm.hess(self.dm))

    def operator(self):
        return np.asarray(pyscf_hessian.analytical_grad_vmat(self.pcm,
                                                             self.dm))

    def answer(self, dD):
        return self.field.charges(self.field.electronic_potential(dD),
                                  'static')

    def force_change(self, dD):
        return reaction_field_fock_skeleton(self.pcm, self.dm, dD)


class HeldSlowCurvature:
    """The slow charges held at their values here (module docstring)."""

    name = 'fast'

    def __init__(self, field, dm):
        self.field, self.dm = field, np.asarray(dm, float)
        self.static = _AtDensity(field.continuum('static'), self.dm)
        self.fast = _AtDensity(field.continuum('fast'), self.dm)
        self.V = field.potential(self.dm)
        self.q_slow = (field.charges(self.V, 'static')
                       - field.charges(self.V, 'fast'))

    def _cavity_second(self, at, response):
        """V^T Q^xy V / 2 of one continuum."""
        natm, nsites = at.pcm.mol.natm, len(self.V)
        whole = np.asarray(pyscf_hessian.analytical_hess_solver(at.pcm,
                                                                self.dm))
        cross = np.array([self.field.response_force(dV, self.V, response)
                          for dV in at.dV.reshape(-1, nsites)])
        return whole - _by_columns(cross.reshape(natm, 3, natm, 3))

    def slow_self(self):
        """The second derivative of -q_s^T M^-1 q_s / 2 at fixed q_s; zero
        where the medium has no slow part."""
        M = (self.field.response_matrix('static')
             - self.field.response_matrix('fast'))
        natm = self.static.pcm.mol.natm
        if not np.any(M):
            return np.zeros((natm, natm, 3, 3))
        dM_V = (self.static.dQ_V - self.fast.dQ_V).reshape(3 * natm, -1)
        relaxed = dM_V @ np.linalg.solve(M, dM_V.T)
        return (self._cavity_second(self.static, 'static')
                - self._cavity_second(self.fast, 'fast')
                - _by_columns(relaxed.reshape(natm, 3, natm, 3)))

    def fixed(self):
        return (np.asarray(self.fast.pcm.hess(self.dm))
                + self.static.explicit() - self.fast.explicit()
                + self.slow_self())

    def operator(self):
        whole = np.asarray(pyscf_hessian.analytical_grad_vmat(
            self.static.pcm, self.dm))
        moved = (self.static.dq - self.fast.dq).reshape(-1, len(self.V))
        held = np.array([self.field.operator(q)[0] for q in moved])
        return whole - held.reshape(whole.shape)

    def answer(self, dD):
        return self.field.charges(self.field.electronic_potential(dD), 'fast')

    def force_change(self, dD):
        return (reaction_field_fock_skeleton(self.fast.pcm, self.dm, dD)
                + potential_integral_gradient(self.static.pcm, dD,
                                              q_sym=self.q_slow))


CURVATURES = {c.name: c for c in (EquilibriumCurvature, HeldSlowCurvature)}
