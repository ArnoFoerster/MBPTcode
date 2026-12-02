"""First and second nuclear derivatives of density-fitted four-index integrals,
for the analytic Hessian on a fitted dense route.

    (ab|cd) = sum_PQ J_ab,P W_PQ J_cd,Q,   W = V^-1,   V_PQ = (P|Q)

First derivative along a coordinate x (dW = -W dV W):

    d(ab|cd) = dJ W J^T + J W dJ^T - K dV K^T,     K = J W

Second derivative contracted with a fixed two-particle density G (symmetric
over the eight permutations), with Gamma3 = G K and Gamma2 = K^T G K:

    sum G d2(ab|cd) = 2 sum Gamma3 d2J - sum Gamma2 d2V
                    + 2 sum (dJ_x W) (G dJ_y)
                    - 2 sum ((dJ_x W)^T Gamma3) dV_y - 2 sum ((dJ_y W)^T Gamma3) dV_x
                    + 2 Tr[dV_x W dV_y Gamma2]

The first two terms are the fixed-density skeleton (three- and two-centre
second-derivative integrals); the rest are products of first derivatives that
the inverse metric couples, which an exact four-index integral does not have.

pyscf's derivative integrals carry the gradient on the electron: a function
centred on atom A moves as d/dR_A = -grad, so one nuclear derivative carries a
minus and two of them a plus.

Four-index tensors throughout: this is the check route for small molecules,
the fitted twin of `second_derivative_skeleton`.
"""
import numpy as np
from pyscf import gto

from src.gradients.second_derivative_skeleton import symmetrize_eight


def _three_centre(mol, auxmol, intor, comp):
    """(comp, nao, nao, naux) of a three-centre integral, AO pair first."""
    pmol = gto.mole.conc_mol(mol, auxmol)
    nb = mol.nbas
    out = pmol.intor(intor, comp=comp,
                     shls_slice=(0, nb, 0, nb, nb, nb + auxmol.nbas))
    return out.reshape(comp, mol.nao, mol.nao, auxmol.nao)


class FittedIntegrals:
    """J, V, W = V^-1 and their nuclear derivatives for one geometry."""

    def __init__(self, mol, auxmol):
        self.mol, self.auxmol = mol, auxmol
        nao, naux = mol.nao, auxmol.nao
        self.J = _three_centre(mol, auxmol, 'int3c2e', 1)[0]
        self.V = auxmol.intor('int2c2e')
        self.W = np.linalg.inv(self.V)
        self.W = 0.5 * (self.W + self.W.T)
        self.K = self.J @ self.W
        self.ip1 = _three_centre(mol, auxmol, 'int3c2e_ip1', 3)
        self.ip2 = _three_centre(mol, auxmol, 'int3c2e_ip2', 3)
        self.v1 = auxmol.intor('int2c2e_ip1', comp=3)
        self.ao = mol.aoslice_by_atom()
        self.aux = auxmol.aoslice_by_atom()
        self.shape = (nao, nao, naux)

    def dJ(self, iatm):
        """(3, nao, nao, naux): dJ/dR_A."""
        p0, p1 = self.ao[iatm, 2:]
        q0, q1 = self.aux[iatm, 2:]
        d = np.zeros((3,) + self.shape)
        d[:, p0:p1] -= self.ip1[:, p0:p1]
        d[:, :, p0:p1] -= self.ip1[:, p0:p1].transpose(0, 2, 1, 3)
        d[..., q0:q1] -= self.ip2[..., q0:q1]
        return d

    def dV(self, iatm):
        """(3, naux, naux): dV/dR_A."""
        q0, q1 = self.aux[iatm, 2:]
        naux = self.auxmol.nao
        d = np.zeros((3, naux, naux))
        d[:, q0:q1] -= self.v1[:, q0:q1]
        d[:, :, q0:q1] -= self.v1[:, q0:q1].transpose(0, 2, 1)
        return d

    def eri_derivative(self, iatm):
        """(3, nao, nao, nao, nao): d(ab|cd)_fit/dR_A."""
        dJ, dV = self.dJ(iatm), self.dV(iatm)
        out = []
        for x in range(3):
            t = np.einsum('abP,cdP->abcd', dJ[x] @ self.W, self.J,
                          optimize=True)
            t = t + t.transpose(2, 3, 0, 1)
            t -= np.einsum('abP,PQ,cdQ->abcd', self.K, dV[x], self.K,
                           optimize=True)
            out.append(t)
        return np.array(out)

    def second(self, G_ao):
        """(natm, natm, 3, 3): sum G d2(ab|cd)_fit (module docstring)."""
        mol, auxmol = self.mol, self.auxmol
        natm, nao, naux = mol.natm, mol.nao, auxmol.nao
        G = symmetrize_eight(np.asarray(G_ao, float))
        g3 = np.einsum('abcd,cdP->abP', G, self.K, optimize=True)
        g2 = np.einsum('abP,abQ->PQ', self.K, g3, optimize=True)
        g2 = 0.5 * (g2 + g2.T)
        out = 2.0 * self._three_centre_second(g3) - self._two_centre_second(g2)
        # products of first derivatives, coordinate by coordinate
        dJ, dV = [], []
        for a in range(natm):
            dJa, dVa = self.dJ(a), self.dV(a)
            dJ += [dJa[x].reshape(nao * nao, naux) for x in range(3)]
            dV += [dVa[x] for x in range(3)]
        Gm = G.reshape(nao * nao, nao * nao)
        g3m = g3.reshape(nao * nao, naux)
        X = [d @ self.W for d in dJ]
        GdJ = [Gm @ d for d in dJ]
        Y = [x.T @ g3m for x in X]
        VW = [v @ self.W for v in dV]
        Vg = [v @ g2 for v in dV]
        n = len(dJ)
        prod = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                prod[i, j] = (2.0 * np.sum(X[i] * GdJ[j])
                              - 2.0 * np.sum(Y[i] * dV[j])
                              - 2.0 * np.sum(Y[j] * dV[i])
                              + 2.0 * np.sum(VW[i] * Vg[j].T))
        return out + prod.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)

    def _three_centre_second(self, g3):
        """(natm, natm, 3, 3): sum Gamma3 d2J, Gamma3 symmetric in (a, b)."""
        mol, auxmol = self.mol, self.auxmol
        natm = mol.natm
        ipip1 = _three_centre(mol, auxmol, 'int3c2e_ipip1', 9)
        ipvip1 = _three_centre(mol, auxmol, 'int3c2e_ipvip1', 9)
        ip1ip2 = _three_centre(mol, auxmol, 'int3c2e_ip1ip2', 9)
        ipip2 = _three_centre(mol, auxmol, 'int3c2e_ipip2', 9)
        out = np.zeros((natm, natm, 3, 3))
        for a in range(natm):
            p0, p1 = self.ao[a, 2:]
            q0, q1 = self.aux[a, 2:]
            out[a, a] += 2.0 * np.einsum('kabP,abP->k', ipip1[:, p0:p1],
                                         g3[p0:p1]).reshape(3, 3)
            out[a, a] += np.einsum('kabP,abP->k', ipip2[..., q0:q1],
                                   g3[..., q0:q1]).reshape(3, 3)
            for b in range(natm):
                r0, r1 = self.ao[b, 2:]
                s0, s1 = self.aux[b, 2:]
                out[a, b] += 2.0 * np.einsum(
                    'kabP,abP->k', ipvip1[:, p0:p1, r0:r1],
                    g3[p0:p1, r0:r1]).reshape(3, 3)
                # AO on a (gradient x), auxiliary on b (gradient y), and the
                # reverse with the components swapped
                out[a, b] += 2.0 * np.einsum(
                    'kabP,abP->k', ip1ip2[:, p0:p1, :, s0:s1],
                    g3[p0:p1, :, s0:s1]).reshape(3, 3)
                out[a, b] += 2.0 * np.einsum(
                    'kabP,abP->k', ip1ip2[:, r0:r1, :, q0:q1],
                    g3[r0:r1, :, q0:q1]).reshape(3, 3).T
        return out

    def _two_centre_second(self, g2):
        """(natm, natm, 3, 3): sum Gamma2 d2V, Gamma2 symmetric."""
        auxmol = self.auxmol
        natm = self.mol.natm
        naux = auxmol.nao
        ipip1 = auxmol.intor('int2c2e_ipip1', comp=9).reshape(9, naux, naux)
        ip1ip2 = auxmol.intor('int2c2e_ip1ip2', comp=9).reshape(9, naux, naux)
        out = np.zeros((natm, natm, 3, 3))
        for a in range(natm):
            q0, q1 = self.aux[a, 2:]
            out[a, a] += 2.0 * np.einsum('kPQ,PQ->k', ipip1[:, q0:q1],
                                         g2[q0:q1]).reshape(3, 3)
            for b in range(natm):
                s0, s1 = self.aux[b, 2:]
                out[a, b] += 2.0 * np.einsum('kPQ,PQ->k',
                                             ip1ip2[:, q0:q1, s0:s1],
                                             g2[q0:q1, s0:s1]).reshape(3, 3)
        return out
