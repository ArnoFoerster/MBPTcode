"""The two-electron half of an analytic Hessian on the density-fitted factor:
the twin of `hessian_engine.FourIndexCorrelation` for a target that is a
function of (eps, B), B = V^(-1/2) (P|pq) (`df_factorization`).

The target's gradient through the factor, at the adjoint B_bar on B, is

    sum J_bar dJ + sum V_bar dV,
    J_bar = R B_bar,   V_bar = -R S R / 2,   S_PQ = sum_pq B_bar[P,p,q] B[Q,p,q],

R = V^(-1/2). Every target here is invariant under B -> Q B, Q an orthogonal
rotation of the auxiliary index (chi0, W and the two-electron integrals are),
so S is symmetric and the root's own derivative, a divided difference in the
metric's eigenbasis, never enters: along a direction any root of V^-1 serves,
and

    dR = -R dV V^-1 / 2

is the one used. J_bar and V_bar do not depend on the root chosen, so their
tangents follow from dR, dB and dB_bar by the product rule. The part of B along
a direction is

    dB = R (C^T dJ_ao C) - (R dV R) B / 2 + U^T B + B U

with C U the orbitals' change, and the orbital-rotation gradient
Y = 2 sum_P B[P] B_bar[P] is bilinear.

A metric with a direction removed (`separable_ri.metric_spectrum`) is refused:
R is then not a root of V^-1 and dR has a part between the kept and the
removed space.
"""
import numpy as np

from src.gradients.hessian_engine import WholeColumns
from src.gradients.rpa.df_factorization import symmetric_part


def aux_transform(R, B):
    """(naux, n, n): sum_Q R[P,Q] B[Q]."""
    return np.tensordot(R, B, axes=1)


def rotated(U, B):
    """U^T B[P] + B[P] U for symmetric B[P]."""
    t = np.matmul(B, U)
    return t + t.transpose(0, 2, 1)


def corotated(U, B):
    """U B[P] + B[P] U^T: the MO adjoint's change when its back-transform's
    orbitals move by C U."""
    t = np.matmul(U, B)
    return t + t.transpose(0, 2, 1)


def orbital_bilinear(B, B_bar):
    """2 sum_P B[P] B_bar[P]: the orbital-rotation gradient of an adjoint on
    B."""
    return 2.0 * np.einsum('Prq,Pqp->rp', B, B_bar, optimize=True)


def refuse_truncated_metric(factors, what):
    """Refuse a metric whose inverse root leaves a direction out."""
    n = len(factors.V)
    off = np.abs(factors.R @ factors.V @ factors.R - np.eye(n)).max()
    if off > 1e-3:
        raise NotImplementedError(
            f'{what}: the auxiliary metric is linearly dependent and its '
            f'inverse root leaves directions out (|R V R - 1| = {off:.1e}); '
            'the second derivative needs the whole metric. Take a smaller '
            'auxiliary basis')


class SummedTarget:
    """The sum of several targets on one factor, as one target."""

    def __init__(self, *targets):
        self.targets = targets

    @staticmethod
    def _sum(parts):
        eps_bar, B_bar, weights = zip(*parts)
        held = [w for w in weights if w is not None]
        return sum(eps_bar), sum(B_bar), (sum(held) if held else None)

    def _dressed(self):
        """The one part that carries a `dressed_exchange.DressedExchange`, or
        None."""
        return next((t for t in self.targets
                     if getattr(t, 'exchange', None) is not None), None)

    @property
    def exchange(self):
        return getattr(self._dressed(), 'exchange', None)

    @property
    def exchange_bar(self):
        return getattr(self._dressed(), 'exchange_bar', None)

    def partials(self):
        return self._sum([t.partials() for t in self.targets])

    def tangent(self, deps, dB, dO):
        return self._sum([t.tangent(deps, dB, dO) for t in self.targets])


class FactorCorrelation(WholeColumns):
    """The target's two-electron half (module docstring).

    fit: the `FittedIntegrals` of the factor's own auxiliary basis; factors:
    its `DFFactors`; target: an object with
      partials() -> (eps_bar (norb,), B_bar, shift weights or None),
      tangent(deps, dB, dO) -> their tangents along a direction, deps the
      change of the canonical orbital energies and dO (norb, norb) that of
      <p|Sigma_x - v_xc|q> (None where the target reads none)."""

    def __init__(self, fit, factors, target):
        self.fit, self.f, self.target = fit, factors, target
        eps_bar, B_bar, self.weights = target.partials()
        self.gammaF = np.diag(eps_bar)
        self.B_bar = symmetric_part(B_bar)
        self.J_bar = aux_transform(factors.R.T, self.B_bar)
        self.S = self._gram(self.B_bar, factors.B)

    @staticmethod
    def _gram(a, b):
        n = len(a)
        return a.reshape(n, -1) @ b.reshape(n, -1).T

    def rotation_gradient(self):
        return orbital_bilinear(self.f.B, self.B_bar)

    def _to_ao(self, J_bar):
        """(nao, nao, naux) of an MO adjoint on (P|pq)."""
        C = self.f.C
        return np.einsum('mp,Ppq,nq->mnP', C, J_bar, C, optimize=True)

    def second(self):
        R = self.f.R
        return self.fit.fixed_second(
            self._to_ao(self.J_bar),
            -0.5 * R.T @ (0.5 * (self.S + self.S.T)) @ R)

    def factor_tangent(self, dJ, dV, U):
        """dB along a direction."""
        f, C = self.f, self.f.C
        dJ_mo = np.einsum('mp,mnP,nq->Ppq', C, dJ, C, optimize=True)
        return (aux_transform(f.R, dJ_mo)
                - 0.5 * aux_transform(f.R @ dV @ f.R.T, f.B)
                + rotated(U, f.B))

    def along(self, v, U, dF, dO):
        """(d gammaF, dY, column (natm, 3), d shift weights or None) along
        v, as `FourIndexCorrelation.along`; dF is diagonal in the canonical
        gauge the tangents are taken in."""
        f, R = self.f, self.f.R
        dJ, dV = self.fit.along(v)
        dB = self.factor_tangent(dJ, dV, U)
        del dJ
        deps_bar, dB_bar, dw = self.target.tangent(np.diag(dF).copy(), dB, dO)
        dB_bar = symmetric_part(dB_bar)
        dY = orbital_bilinear(dB, self.B_bar) + orbital_bilinear(f.B, dB_bar)
        dR = -0.5 * R @ dV @ self.fit.W
        dJ_bar = (aux_transform(dR.T, self.B_bar)
                  + aux_transform(R.T, dB_bar) + corotated(U, self.J_bar))
        S = 0.5 * (self.S + self.S.T)
        dS = self._gram(dB_bar, f.B) + self._gram(self.B_bar, dB)
        dS = 0.5 * (dS + dS.T)
        half = dR.T @ S @ R
        dV_bar = -0.5 * (half + half.T + R.T @ dS @ R)
        col = self.fit.first(self._to_ao(dJ_bar), dV_bar)
        return np.diag(deps_bar), dY, col, dw
