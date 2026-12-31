"""The curvature Im <d_R Psi|d_B Psi> of the direct-RPA energy between every
nuclear coordinate and a magnetic perturbation: `berry_curvature` on the
ground-state chains' factorization. On the nuclear tangents the analytic Hessian
takes, a perturbation costs what a few gradients do.

i dh, dh real and antisymmetric, turns the orbitals by i Q, Q symmetric between
occupied and virtual ones. With D the relaxed density of E_c (and of the double
counting on a Kohn-Sham reference) beside the determinant's, i D^B its change
along the field, and K the orbitals' motion along a nucleus,

    curvature = 2 sum_ia Q_ai K_ai
              + [d/dR d/dl E_c(h + l q)] / 2 + sum_pq (Q D)_pq <p|d q>_basis
              - sum_pq D^B_pq K_pq / 2
              + pair state's (`pair_curvature`) ,

q the one-electron operator whose matrix over the orbitals is Q. The change of
D along the nucleus, one response a coordinate, is traded for the change of the
force along q, one a perturbation; the orbital response its frame carries
cancels against the commutator of Q and K. The pair state's part is the force of
fixed adjoints on the orbital energies and the factor.
"""
import numpy as np

from src.Base.pyscf import cphf
from src.SingleReference.common.mean_field_operators import mean_field_static_operator
from src.gradients.orbital_coupling import (
    ov_coupling, sigma_contraction, weighted_configuration_coupling)
from src.gradients.rpa.pair_curvature import PairCurvature
from src.SingleReference.LinearResponse.pair_response import MeanFieldPairs


class MagneticGround:
    """What one mean field gives every perturbation: the relaxed density,
    the factor and the pair state.

    chain: an `RPAGroundStateChain`, separable or density-fitted; mf its mean
    field at mol; density_ao: `chain.correlation_density`'s."""

    def __init__(self, chain, mol, mf, density_ao):
        self.chain, self.mol, self.mf = chain, mol, mf
        self.numerics = chain.settings
        self.C, self.nocc = np.asarray(mf.mo_coeff, float), chain.nocc
        self.SC = mf.get_ovlp() @ self.C
        self.eps = np.asarray(mf.mo_energy, float)
        self.gamma = self.SC.T @ density_ao @ self.SC
        self.B = chain.hessian_factor(mol, mf)
        o = slice(0, self.nocc)
        grid = chain.grid
        self.pairs = PairCurvature(self.eps, self.B[:, o, self.nocc:],
                                   grid.omega_points, grid.omega_weights)
        self.theta = self.pairs.theta()
        self.operator = MeanFieldPairs(mf)
        fock = np.diag(self.eps)
        #: the Hartree-Fock matrix of the determinant and the response of the
        #: reference's Fock matrix to the relaxed density
        self.hartree_fock = fock + self.C.T @ mean_field_static_operator(
            mf) @ self.C
        self.of_gamma = self.C.T @ np.asarray(
            mf.gen_response(hermi=1)(density_ao)) @ self.C

    def _solve(self, rhs):
        """x of (A - B) x = rhs over the pairs, (nocc, nvir)."""
        gaps = self.operator.gaps

        def coupling(z):
            return self.operator.sum_and_difference(z, z)[1] - gaps * z
        return cphf.solve_many(coupling, gaps, rhs[None], self.numerics)[0]

    def _turned(self, m, Q):
        """The imaginary part of a symmetric operator's change with the
        orbitals: m Q - Q m."""
        return m @ Q - Q @ m

    def _exchange(self, d_mo, whole):
        """C^T V[C d C^T] C of an imaginary density's part d: the reference's
        response, or the whole exact exchange's."""
        d = self.C @ d_mo @ self.C.T
        v = (-0.5 * self.mf.get_k(self.mol, d, hermi=2) if whole
             else self.operator.imaginary(d))
        return self.C.T @ np.asarray(v).reshape(d.shape) @ self.C

    def along(self, dh_ao):
        """(Q, D^B, `MagneticPairs`) of the perturbation i dh_ao."""
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        norb = len(self.eps)
        dh = self.C.T @ dh_ao @ self.C
        x = self._solve(-dh[v, o].T)
        Q = np.zeros((norb, norb))
        Q[o, v], Q[v, o] = x, x.T
        # the density's change i (Q n - n Q), n the occupations
        n = np.diag(2.0 * (np.arange(norb) < self.nocc))
        moved = Q @ n - n @ Q
        fock = np.diag(self.eps)
        f = dh + self._turned(fock, Q) + self._exchange(moved, False)
        whole = dh + self._turned(self.hartree_fock, Q) + self._exchange(
            moved, True)
        b = self.B @ Q - Q @ self.B
        f_blocks = f.copy()
        f_blocks[o, v] = f_blocks[v, o] = 0.0
        pairs = self.pairs.magnetic(f_blocks, b[:, o, v])
        # the multiplier: the energy stays stationary under occupied-virtual
        # rotations along the field (pairs.density is a partial on F_pq, as an
        # operator's matrix its transpose)
        g = f @ self.gamma - fock @ pairs.density
        g[:, o] += 2.0 * (
            self._exchange(Q @ self.gamma - self.gamma @ Q - pairs.density,
                           False)
            + self._turned(self.of_gamma, Q) + whole)[:, o]
        g[:, o] += 2.0 * (np.einsum('Pta,Pia->ti', b[:, :, v], self.theta)
                          - np.einsum('Pta,Pia->ti', self.B[:, :, v],
                                      pairs.theta))
        g[:, v] += 2.0 * (np.einsum('Pti,Pia->ta', b[:, :, o], self.theta)
                          + np.einsum('Pti,Pia->ta', self.B[:, :, o],
                                      pairs.theta))
        z = self._solve(g[v, o].T + g[o, v])
        density = pairs.density.copy()
        density[v, o], density[o, v] = z.T, -z
        return Q, density, pairs

    def curvature(self, dh_ao, operators=()):
        """((k, natm, 3) of the perturbations i dh_ao (k, nao, nao), and the
        chain's `field_columns` of further real `operators`, which share the
        nuclear tangents)."""
        mol, mf, C = self.mol, self.mf, self.C
        moved = [self.along(dh) for dh in dh_ao]
        columns = self.chain.field_columns(
            [self.SC @ Q @ self.SC.T for Q, _, _ in moved] + list(operators),
            mol, mf)
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        out = []
        for (Q, density, pairs), column in zip(moved, columns):
            w = -2.0 * Q[o, v] - density[o, v]
            out.append(
                0.5 * column
                + ov_coupling(mol, mf, self.nocc, w, self.numerics)
                + weighted_configuration_coupling(
                    mol, mf, self.nocc, -0.5 * density, self.numerics)
                + sigma_contraction(mol, C, Q @ self.gamma, False)
                + self.chain.factor_force(pairs.eps_bar, pairs.B_bar, mol,
                                          mf))
        return np.array(out), columns[len(moved):]


def magnetic_curvature(chain, dh_ao, mol=None, mf=None):
    """(k, natm, 3): Im <d_R Psi|d_B Psi> of the chain's energy E_0 = E_HF +
    E_c^dRPA for the perturbations i dh_ao (k, nao, nao), dh_ao real and
    antisymmetric: `berry_curvature`'s between a nucleus and the field."""
    mol, mf = chain.mean_field(mol, mf)
    density = chain.correlation_density(mol, mf)[0]
    return MagneticGround(chain, mol, mf, density).curvature(dh_ao)[0]
