"""The orientation of a molecule against a reference geometry, and its derivative.

A convention frozen at a reference geometry R0 that carries a direction -- the
local frames the ISDF interpolation clouds are turned by -- is a function of
the geometry only if it turns with the molecule. Held in the lab frame it is
not: a rigid rotation then moves the molecule against it, the energy changes
under a motion that changes no physics, and its gradient carries a net torque
that an optimizer follows.

The body frame is the proper rotation Q that superposes R0 on R in the least-
squares sense (Kabsch, Acta Cryst. A 32, 922 (1976); A 34, 827 (1978)),

    Q = argmax_{Q in SO(3)} < Q, A >,   A = (R0 - c0)^T (R - c),

so that (R - c) ~ (R0 - c0) Q with c, c0 the centroids. A lab-frame direction
frozen at R0, a row vector f, becomes f Q at R: invariant under any rigid
motion of R, the identity at R0, and smooth wherever the superposition is
unique.

THE DERIVATIVE. Q is stationary on SO(3), so K = Q^T A is symmetric. Varying A
and writing dQ = Q Omega with Omega antisymmetric gives

    K Omega + Omega K = Q^T dA - dA^T Q,

solved in K's eigenbasis by Omega'_ab = C'_ab / (k_a + k_b). The adjoint of
sum Q_bar . Q is then A_bar = 2 Q Y, with Y the same solve applied to the
antisymmetric part of Q^T Q_bar, and dA = (R0 - c0)^T dR closes it on the
nuclei. Both sums k_a + k_b stay positive on a planar molecule (one k is
zero) and vanish only for a linear one, whose rotation about its axis no
superposition can fix.

A LINEAR REFERENCE. Its axis u0 is determined and its twist about the axis is
not, so Q is the smallest rotation taking u0 to the principal axis u of the
geometry (the leading eigenvector of (R - c)^T (R - c), signed toward u0):
in column form M u0 = u, M = c I + [v]x + v v^T / (1 + c), c = u0 . u,
v = u0 x u, and Q = M^T. At every linear geometry this is the rigid motion
itself up to a twist about the axis, which moves no nucleus, so a convention
turned by it is invariant under every rigid motion there; off the line a
rigid rotation may twist it about the axis by an amount of the order of the
bend, which no convention smooth through the line can avoid. Its adjoint is
the eigenvector adjoint of u (gap lambda_0 - lambda_1, which stays open near
the line) chained through M.

A NEARLY LINEAR REFERENCE (bent by at most BODY_FRAME_LINEAR_BEND of its
length, a walk's minimum on a linear molecule, say) takes the axis frame too:
the Kabsch denominators a step away are about s_1 s_1' cos(turn of the bend
plane), and near the line a walk turns that plane freely. Its conventions then
do not turn with a rotation about the axis; the energy is still a smooth
function of the geometry and the force its slope. Flagged
'bent_reference_on_axis_frame'.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BODY_FRAME_LINEAR_BEND,
                                         BODY_FRAME_MIN_SPREAD)


class BodyFrame:
    """The rotation of a geometry against the reference it was frozen at.

    `rotation(coords)` is None at the reference itself, bit for bit, so a
    convention read there is the one frozen there without a product by an
    identity; elsewhere it is the Kabsch Q, or for a linear reference
    (`linear`) the smallest rotation of its axis onto the geometry's
    (`axis_rotation`). A single atom determines nothing, and its conventions
    stay where they were frozen (`fixed`).
    """

    def __init__(self, reference):
        self.reference = np.array(reference, dtype=float)
        self.fixed = len(self.reference) < 2
        self.linear = not self.fixed and is_linear(self.reference)
        self.axis = (principal_axis(self.reference) if self.linear
                     else None)
        if self.linear:
            s = principal_spreads(self.reference)
            if len(s) > 1 and s[1] ** 2 > BODY_FRAME_MIN_SPREAD * s[0] ** 2:
                flag('bent_reference_on_axis_frame',
                     f'the reference is bent by {s[1] / s[0]:.2e} of its '
                     f'length, within BODY_FRAME_LINEAR_BEND = '
                     f'{BODY_FRAME_LINEAR_BEND:g}: its conventions turn with '
                     f'its axis, and a rotation about the axis does not '
                     f'turn them', RuntimeWarning)

    def same(self, other):
        """Whether `other` turns conventions the same way."""
        return (other is not None and self.fixed == other.fixed
                and self.linear == other.linear
                and np.array_equal(self.reference, other.reference))

    def rotation(self, coords):
        """Q at `coords`, or None where it is the identity by construction."""
        coords = np.asarray(coords, float)
        if self.fixed or np.array_equal(coords, self.reference):
            return None
        if self.linear:
            return axis_rotation(self.axis,
                                 principal_axis(coords, toward=self.axis))
        return kabsch_rotation(self.reference, coords)

    def rotation_adjoint(self, coords, q_bar):
        """(natm, 3) gradient of sum_ab q_bar[a, b] Q[a, b] at `coords`."""
        coords = np.asarray(coords, float)
        if self.fixed:
            return np.zeros_like(coords)
        if self.linear:
            return axis_rotation_adjoint(self.axis, coords, q_bar)
        a0 = centred(self.reference)
        a = a0.T @ centred(coords)
        q = self.rotation(coords)
        q = np.eye(3) if q is None else q
        k = q.T @ a
        lam, w = np.linalg.eigh(0.5 * (k + k.T))
        pair = lam[:, None] + lam[None, :]
        np.fill_diagonal(pair, 1.0)
        if pair.min() <= BODY_FRAME_MIN_SPREAD * max(abs(lam).max(), 1.0):
            raise ValueError(
                'the geometry is (nearly) linear or turned by 180 degrees '
                'against the reference: the superposing rotation is not '
                'unique there and has no derivative')
        b = q.T @ np.asarray(q_bar, float)
        y = w @ ((w.T @ (0.5 * (b - b.T)) @ w) / pair) @ w.T
        return a0 @ (2.0 * q @ y)


def centred(coords, weights=None):
    """Coordinates about their centroid, or about their weighted centroid
    sum_i w_i r_i / sum_i w_i."""
    coords = np.asarray(coords, float)
    if weights is None:
        return coords - coords.mean(axis=0)
    w = np.asarray(weights, float)
    return coords - (w[:, None] * coords).sum(0) / w.sum()


def kabsch_rotation(reference, coords, weights=None):
    """Proper Q with (coords - c) ~ (reference - c0) Q, least squares; with
    `weights` (masses, say) both sets about their weighted centroids and the
    squares weighted per atom."""
    if weights is None:
        a = centred(reference).T @ centred(coords)
    else:
        w = np.asarray(weights, float)
        a = (w[:, None] * centred(reference, w)).T @ centred(coords, w)
    u, _, vt = np.linalg.svd(a)
    # det(u @ vt) is +1 or -1 (u and vt are orthogonal); -1 is a reflection,
    # which the last singular direction's sign turns proper
    d = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def aligned_displacement(reference, coords):
    """Largest atomic displacement of `coords` from `reference` once the
    rigid motion between them is removed (Kabsch superposition)."""
    q = kabsch_rotation(reference, coords)
    return float(np.abs(centred(coords) @ q.T - centred(reference)).max())


def principal_axis(coords, toward=None):
    """The unit leading eigenvector of (R - c)^T (R - c), the line the atoms
    lie closest to, signed to a positive overlap with `toward` (default: its
    largest component positive)."""
    x = centred(coords)
    lam, w = np.linalg.eigh(x.T @ x)
    u = w[:, -1]
    ref = u[int(np.argmax(np.abs(u)))] if toward is None else u @ toward
    return -u if ref < 0 else u


def _axis_map(u0, u):
    """M with M u0 = u, the smallest rotation between two unit vectors with
    u0 . u > -1 (column form; the body frame's Q is M^T)."""
    c = float(u0 @ u)
    v = np.cross(u0, u)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return c * np.eye(3) + vx + np.outer(v, v) / (1.0 + c)


def axis_rotation(u0, u):
    """Q, rows turned: u0 Q = u, the smallest proper rotation doing so."""
    return _axis_map(u0, u).T


def axis_rotation_adjoint(u0, coords, q_bar):
    """(natm, 3) gradient of sum_ab q_bar[a, b] Q[a, b], Q =
    axis_rotation(u0, principal_axis(coords, toward=u0))."""
    x = centred(coords)
    lam, w = np.linalg.eigh(x.T @ x)
    u = w[:, -1]
    if u @ u0 < 0:
        u = -u
    if lam[2] - lam[1] <= BODY_FRAME_MIN_SPREAD * max(lam[2], 1.0):
        raise ValueError(
            'the geometry has no leading axis: the axis rotation of a linear '
            'reference has no derivative there')
    m_bar = np.asarray(q_bar, float).T          # sum q_bar . Q = sum m_bar . M
    c = float(u0 @ u)
    v = np.cross(u0, u)
    u_bar = np.zeros(3)
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        dc, dv = u0[k], np.cross(u0, e)
        dvx = np.array([[0.0, -dv[2], dv[1]], [dv[2], 0.0, -dv[0]],
                        [-dv[1], dv[0], 0.0]])
        dm = (dc * np.eye(3) + dvx
              + (np.outer(dv, v) + np.outer(v, dv)) / (1.0 + c)
              - np.outer(v, v) * dc / (1.0 + c) ** 2)
        u_bar[k] = float(np.sum(m_bar * dm))
    # du = sum_{b<2} w_b (w_b^T dC u) / (lam_2 - lam_b), C = x^T x
    c_bar = np.zeros((3, 3))
    for b in range(2):
        c_bar += (float(u_bar @ w[:, b]) / (lam[2] - lam[b])) * np.outer(w[:, b], u)
    x_bar = x @ (c_bar + c_bar.T)
    return x_bar - x_bar.mean(axis=0)


def principal_spreads(coords):
    """The singular values of the centred coordinates, largest first."""
    return np.linalg.svd(centred(coords), compute_uv=False)


def is_linear(coords):
    """True when the atoms lie on a line to BODY_FRAME_LINEAR_BEND: second
    principal spread at most that fraction of the first. The Kabsch
    denominators at a geometry are about s_1 s_1' cos(turn of the bend
    plane) against the reference's s_1, so a reference bent by less has none
    a step away, where the walk turns its bend plane; it is turned by its
    axis (`axis_rotation`) instead."""
    s = principal_spreads(coords)
    return len(s) < 2 or s[1] <= BODY_FRAME_LINEAR_BEND * s[0]
