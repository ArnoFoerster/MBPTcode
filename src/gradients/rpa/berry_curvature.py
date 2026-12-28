"""The axial tensor's curvature for the direct-RPA ground-state energy,
E_0 = E_HF + E_c^dRPA, in the molecular orbitals. The orbitals are those of
F = h + J - x K / 2, Hartree-Fock's at x = 1 and those of a hybrid's exact
exchange alone below it, where E_HF is no longer stationary in them.

A correlation energy has no wavefunction to differentiate. What replaces it is
its action for slowly moving parameters X,

    L = -E(X) + sum_X A_X dX/dt ,

whose connection A is the overlap <Psi|i dPsi/dX> of a wavefunction where one
exists. In the frame of the moving orbitals a velocity enters as the
one-electron operator -i<p|dq/dt>, and the change of an energy with a
one-electron operator is its relaxed density D, so

    A_X = sum_pq D_pq i<p|d_X q> + A_X^boson ,

the last term the connection of the RPA's pair state exp(b+ T* b+ / 2)|0>,
with T the ring amplitudes. Along a real direction R (a nucleus) with orbital
motion K_pq = <p|d_R q> and an imaginary one B (a magnetic field) with
<p|d_B q> = i Q_pq, the curvature gives

    Im <d_R Psi|d_B Psi>
        = sum_pq [D^R_pq Q_pq - D^B_pq K_pq] / 2 + Tr(D [Q, K]) / 2
          + Tr[(1 - T^2)^-1 T^R (1 - T^2)^-1 T^B] / 2 ,

D^R the change of D along R, i D^B that along B, T^B that of T* likewise. For
the determinant alone it is 2 sum_ia Q_ai K_ai. The sum does not depend on
the frame, the choice of rotation inside the occupied and inside the virtual
orbitals along either direction, though every term does.

Four-index and dense in the pairs, norb^4 memory and (nocc nvir)^3 work per
direction: the reference a factorized route is measured against.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_sylvester

from src.SingleReference.LinearResponse.quasi_boson_rpa import RPA


@dataclass(eq=False)
class FrameTangent:
    """The frame's quantities along one direction: rotation (norb, norb),
    <p|dq> of a real direction and its imaginary part of an imaginary one;
    density D^R or D^B; amplitudes T^R or T^B (n_ov, n_ov); fock the Fock
    matrix's, whose occupied-virtual block is zero at the solved rotation."""

    rotation: np.ndarray
    density: np.ndarray
    amplitudes: np.ndarray
    fock: np.ndarray


def _contract(h, gamma, eri, Gamma):
    """G_tp of dE = sum_tp conj(x_tp) G_tp + c.c. when the orbitals move by
    dphi_p = sum_t x_tp phi_t, for E = gamma.h + Gamma.(pq|rs), Gamma
    symmetric in its two electrons."""
    return h @ gamma.T + 2.0 * np.einsum('tqrs,pqrs->tp', eri, Gamma,
                                         optimize=True)


class DirectRPACurvature:
    """E_0's relaxed density and pair amplitudes at one geometry, their
    tangents and the curvature between two of them.

    h, eri: the core Hamiltonian and (pq|rs) over the canonical orbitals of a
    closed-shell determinant, nocc its doubly occupied ones; exchange: the
    fraction x of exact exchange in the Fock matrix they diagonalize."""

    def __init__(self, h, eri, nocc, exchange=1.0):
        self.exchange = float(exchange)
        self.h, self.eri = np.asarray(h, float), np.asarray(eri, float)
        self.norb, self.nocc = len(self.h), int(nocc)
        self.fock = self.fock_of(self.h, self.eri)
        A, B = self._blocks(self.fock, self.eri)
        qb = RPA(A, B)
        self.e_corr = qb.e_corr()
        self.T = T = -(qb.Vt * np.tanh(-qb.wt)) @ qb.Vt.T
        self.dressed = A + B @ T
        eye = np.eye(len(T))
        self.metric = np.linalg.inv(eye - T @ T)
        self.number = self.metric @ T @ T
        self.pairs = T @ (eye + self.number)
        self.gamma = self._one_body(self.number)
        self.Gamma = self._two_body(self.number, self.pairs, self.pairs)
        own, own_pairs = self._determinant()
        g = self._stationarity(self.h, self.gamma + own, self.eri,
                               self.Gamma + own_pairs
                               + self._fold(self.gamma), 1.0)
        a, b = self._reference_blocks()
        self.real, self.imaginary = a + b, a - b
        z = -np.linalg.solve(self.real, g.ravel()).reshape(g.shape)
        relaxed = self.gamma + self._multiplier(z, 1.0)
        #: D: spin-summed relaxed one-electron density of E_0
        self.density = relaxed + own
        self.pair_density = self.Gamma + own_pairs + self._fold(relaxed)

    # -- the energy's pieces in the frame -----------------------------------
    def fock_of(self, h, eri):
        """F of (h, (pq|rs)), or its tangent of theirs, over the orbitals."""
        o = slice(0, self.nocc)
        return (h + 2.0 * np.einsum('pqkk->pq', eri[:, :, o, o])
                - self.exchange * np.einsum('pkkq->pq', eri[:, o, o, :]))

    def _blocks(self, fock, eri):
        """(A, B) over pairs (i a): A = F_ab - F_ji + 2 (ai|jb),
        B = 2 (ai|bj), linear in (fock, eri)."""
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        no, nv = self.nocc, self.norb - self.nocc
        A = (2.0 * eri[v, o, o, v].transpose(1, 0, 2, 3)
             + np.einsum('ij,ab->iajb', np.eye(no), fock[v, v])
             - np.einsum('ji,ab->iajb', fock[o, o], np.eye(nv)))
        B = 2.0 * eri[v, o, v, o].transpose(1, 0, 3, 2)
        return A.reshape(no * nv, -1), B.reshape(no * nv, -1)

    def _determinant(self):
        """dE_HF/dh and dE_HF/d(pq|rs) of the determinant."""
        k = np.arange(self.nocc)
        g, G = np.zeros((self.norb,) * 2), np.zeros((self.norb,) * 4)
        g[k, k] = 2.0
        for i in k:
            G[i, i, k, k] += 2.0
            G[i, k, k, i] -= 1.0
        return g, G

    def _reference_blocks(self):
        """The (A, B) of the reference's own time-dependent response."""
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        n = self.nocc * (self.norb - self.nocc)
        A, B = self._blocks(self.fock, self.eri)
        exchange = self.eri[o, o, v, v].transpose(0, 2, 1, 3).reshape(n, n)
        swapped = self.eri[o, v, o, v].transpose(0, 3, 2, 1).reshape(n, n)
        return A - self.exchange * exchange, B - self.exchange * swapped

    def _pair_view(self, m):
        nv = self.norb - self.nocc
        return m.reshape(self.nocc, nv, self.nocc, nv)

    def _one_body(self, number):
        """dE_c/dF of the pair densities N_IJ = <b+_I b_J>."""
        N, o, v = self._pair_view(number), slice(0, self.nocc), slice(
            self.nocc, None)
        g = np.zeros((self.norb, self.norb))
        g[v, v] = np.einsum('iaib->ab', N)
        g[o, o] = -np.einsum('iaja->ji', N)
        return g

    def _two_body(self, number, pairs, pairs_conj):
        """dE_c/d(pq|rs) of N, <b+ b+> and its conjugate <b b>."""
        N, M, Mc = (self._pair_view(m) for m in (number, pairs, pairs_conj))
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        G = np.zeros((self.norb,) * 4)
        G[v, o, o, v] = N.transpose(1, 0, 2, 3)
        G[o, v, v, o] = N.transpose(2, 3, 1, 0)
        G[v, o, v, o] = M.transpose(1, 0, 3, 2)
        G[o, v, o, v] = Mc
        return G

    def _fold(self, gamma):
        """The two-electron part of gamma.F."""
        G = np.zeros((self.norb,) * 4)
        for k in range(self.nocc):
            G[:, :, k, k] += gamma
            G[k, k, :, :] += gamma
            G[:, k, k, :] -= 0.5 * self.exchange * gamma
            G[k, :, :, k] -= 0.5 * self.exchange * gamma.T
        return G

    def _stationarity(self, h, gamma, eri, Gamma, sign, *more):
        """(nocc, nvir) dE under an occupied-virtual rotation, real (sign 1)
        or, for quantities that are imaginary parts, imaginary (-1)."""
        G = _contract(h, gamma, eri, Gamma)
        for part in more:
            G = G + _contract(*part)
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        return G[v, o].T - sign * G[o, v]

    def _multiplier(self, z, sign):
        L = np.zeros((self.norb, self.norb))
        L[self.nocc:, :self.nocc] = z.T
        L[:self.nocc, self.nocc:] = sign * z
        return L

    # -- tangents -----------------------------------------------------------
    def rotated(self, rotation, dh, deri, imaginary=False):
        """(h, (pq|rs)) tangents over the orbitals from their change at fixed
        coefficients (dh, deri) and the coefficients' motion C -> C U, or the
        imaginary parts of both."""
        U, s = np.asarray(rotation, float), -1.0 if imaginary else 1.0
        eri = deri + (
            s * np.einsum('tp,tqrs->pqrs', U, self.eri, optimize=True)
            + np.einsum('tq,ptrs->pqrs', U, self.eri, optimize=True)
            + s * np.einsum('tr,pqts->pqrs', U, self.eri, optimize=True)
            + np.einsum('ts,pqrt->pqrs', U, self.eri, optimize=True))
        return dh + self.h @ U + s * U.T @ self.h, eri

    def field_rotation(self, dh):
        """The symmetric Q, zero inside the occupied and inside the virtual
        orbitals, by which the perturbation i dh (antisymmetric dh over the
        orbitals) turns them."""
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        x = -np.linalg.solve(self.imaginary, dh[v, o].T.ravel())
        return self._multiplier(x.reshape(self.nocc, -1), 1.0)

    def tangent(self, rotation, h, eri, imaginary=False):
        """`FrameTangent` along one direction.

        rotation: <p|dq> between the orbitals, basis motion included, or its
        imaginary part Q (symmetric); h, eri: the integrals' whole tangents
        over the moving orbitals (`rotated`), or their imaginary parts. The
        motion must keep the occupied-virtual Fock element at zero."""
        U, s = np.asarray(rotation, float), -1.0 if imaginary else 1.0
        fock = self.fock_of(h, eri)
        A, B = self._blocks(fock, eri)
        T, R = self.T, self.metric
        rhs = -(B + T @ B @ T) - (A @ T + T @ A)
        if imaginary:
            rhs = (B - T @ B @ T) + (A @ T - T @ A)
        dT = solve_sylvester(self.dressed.T, self.dressed, rhs)
        dN = R @ (dT @ T + T @ dT if not imaginary
                  else T @ dT - dT @ T) @ R
        eye = np.eye(len(T))
        dM = dT @ (eye + self.number) + T @ dN
        dN = dN.T
        dgamma = self._one_body(dN)
        dGamma = self._two_body(dN, dM, s * dM)
        g = self._stationarity(
            h, self.density, eri, self.pair_density, s,
            (self.h, dgamma, self.eri, dGamma + self._fold(dgamma)))
        # the condition reads the multiplier's (i, a) element, conj(z)
        z = -s * np.linalg.solve(self.imaginary if imaginary else self.real,
                                 g.ravel()).reshape(g.shape)
        return FrameTangent(rotation=U, fock=fock,
                            density=dgamma + self._multiplier(z, s),
                            amplitudes=-dT if imaginary else dT)

    def curvature(self, real, imaginary):
        """Im <d_R Psi|d_B Psi> of two tangents (module docstring)."""
        K, Q, D = real.rotation, imaginary.rotation, self.density
        electrons = 0.5 * (np.sum(real.density * Q)
                           - np.sum(imaginary.density * K)
                           + np.sum(D * (Q @ K - K @ Q)))
        R = self.metric
        return float(electrons + 0.5 * np.einsum(
            'ij,ji->', R @ real.amplitudes, R @ imaginary.amplitudes))
