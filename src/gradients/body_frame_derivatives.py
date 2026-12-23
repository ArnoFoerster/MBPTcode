"""First and second derivatives of the body frame's rotation
(`Base.geometry.body_frame.BodyFrame`, mode 'kabsch') with the nuclei: with
A = (R0 - c0)^T (R - c) and K = Q^T A symmetric,

    dQ = Q Omega,   K Omega + Omega K = Q^T dA - dA^T Q,
    dA = (R0 - c0)^T (dR - dc).
"""
import numpy as np

from src.Base.geometry.body_frame import centred
from src.Base.numerics.constants import BODY_FRAME_MIN_SPREAD


def has_derivatives(body):
    """Whether these are the derivatives of `body`'s rotation: the superposing
    one, or a single atom's, which stays put. A linear reference turns by its
    axis and a nearly linear one by a blend of the two."""
    return body.fixed or body.mode == 'kabsch'


class _Kabsch:
    """The body-frame rotation at `coords` and the Sylvester solve its
    derivatives share: K Omega + Omega K = C for antisymmetric C."""

    def __init__(self, body, coords):
        self.a0 = centred(body.reference)
        q = body.rotation(coords)
        self.q = np.eye(3) if q is None else q
        self.k = self.q.T @ (self.a0.T @ centred(coords))
        self.k = 0.5 * (self.k + self.k.T)
        lam, self.w = np.linalg.eigh(self.k)
        self.pair = lam[:, None] + lam[None, :]
        off = self.pair[~np.eye(3, dtype=bool)]
        if off.min() <= BODY_FRAME_MIN_SPREAD * max(abs(lam).max(), 1.0):
            raise ValueError(
                'the geometry is (nearly) linear or turned by 180 degrees '
                'against the reference: the superposing rotation is not '
                'unique there and has no derivative')
        # Omega is antisymmetric: its diagonal is zero, and on a planar
        # molecule 2 k_a is a rounding-sized divisor there (as in
        # `rotation_adjoint`)
        np.fill_diagonal(self.pair, 1.0)

    def solve(self, c):
        c = self.w.T @ c @ self.w
        np.fill_diagonal(c, 0.0)
        return self.w @ (c / self.pair) @ self.w.T

    def da(self, dcoords):
        return self.a0.T @ centred(dcoords)

    def omega(self, dcoords):
        da = self.da(dcoords)
        return self.solve(self.q.T @ da - da.T @ self.q)


def rotation_tangent(body, coords, dcoords):
    """dQ of the body-frame rotation at `coords` along `dcoords` (natm, 3);
    zero for a single atom (`BodyFrame.fixed`)."""
    if body.fixed:
        return np.zeros((3, 3))
    kb = _Kabsch(body, coords)
    return kb.q @ kb.omega(dcoords)


def rotation_second(body, coords, d1, d2):
    """d^2 Q along the displacements d1 and d2 (natm, 3). With dQ_i = Q
    Omega_i, differentiating K Omega_1 + Omega_1 K = Q^T dA_1 - dA_1^T Q
    along d2 (A is linear in the coordinates, K = Q^T A symmetric, dK_2 =
    -Omega_2 K + Q^T dA_2):

        K W + W K = dQ_2^T dA_1 - dA_1^T dQ_2 - dK_2 Omega_1 - Omega_1 dK_2,
        d^2 Q = dQ_2 Omega_1 + Q W.
    """
    if body.fixed:
        return np.zeros((3, 3))
    kb = _Kabsch(body, coords)
    q, k = kb.q, kb.k
    da1, da2 = kb.da(d1), kb.da(d2)
    om1, om2 = kb.omega(d1), kb.omega(d2)
    dq2 = q @ om2
    dk2 = -om2 @ k + q.T @ da2
    dk2 = 0.5 * (dk2 + dk2.T)
    w = kb.solve(dq2.T @ da1 - da1.T @ dq2 - dk2 @ om1 - om1 @ dk2)
    return dq2 @ om1 + q @ w
