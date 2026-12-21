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

A LINEAR REFERENCE (second principal spread at most BODY_FRAME_LINEAR_BEND
of the first: a linear molecule, or a walk's minimum on one). Its axis u0 is
determined and its twist about the axis is not, and Kabsch cannot fix it a
step away: its denominators are about s_1 s_1' cos(turn of the bend plane),
and near the line a walk turns that plane freely. Its conventions are built
for it instead (`separable_ri.atomic_frames`, `ao_product_fit.pivoted_points`):
every atom's cloud sits on the reference's principal-axis frame and its
pivots are closed under the rotations by 90 degrees about the axis that the
Lebedev cloud carries (C4), so a twist about the axis by a multiple of 90
degrees moves no point. The frame is then

    Q = A T(theta),

A the smallest rotation taking u0 to the principal axis u of the geometry
(column form M u0 = u, M = c I + [v]x + v v^T / (1 + c), c = u0 . u,
v = u0 x u, A = M^T), T(phi) the twist by phi about u. The twist is read
modulo 90 degrees from the perpendicular parts of the geometry: beta_i =
x_i . e1 A + i x_i . (u x e1 A) with e1 a fixed unit vector normal to u0,
Gamma = sum_i beta_i^2, theta = arg(Gamma^2 conj(gamma_0)^2 + Gamma_0^2) / 4
with gamma_0 the reference's own Gamma over its modulus (1 on the line) and
Gamma_0 = (BODY_FRAME_TWIST_GAMMA0 s_0)^2. Far from the line the offset is
negligible and Q turns with every rigid motion (a global rotation by alpha
about the axis turns Gamma by 2 alpha); where the geometry straightens,
Gamma vanishes and theta fades smoothly to 0. Where the argument crosses the
negative real axis theta jumps by exactly 90 degrees, which the C4 clouds do
not see; the adjoint differentiates arg on its smooth branch. The frame's one
stated discontinuity is thus the twist left untracked near the line, a share
of about Gamma_0^2 / |Gamma|^2, whose energy cost on the C4 clouds falls as
the bend to the fourth power (about 2e-12 Ha at a bend of
BODY_FRAME_TWIST_GAMMA0 on cyanogen cc-pVDZ).

A MODERATELY BENT REFERENCE (BODY_FRAME_LINEAR_BEND < s_1 / s_0 <
BODY_FRAME_KABSCH_BEND) keeps today's clouds and blends a twist frame that
winds once, Q_z = A T(w arg Z), Z = sum_i a_i . x_i + i u . sum_i a_i x x_i
with a_i = a0_i A the reference's perpendicular parts carried by A,
w = |Z|^2 / (|Z|^2 + Z_0^2), Z_0 = (BODY_FRAME_TWIST_Z0 s_0)^2, into Kabsch:
Q = polar((1 - b) Q_z + b Q_k), b a smoothstep across the band, so the
frame turns into Kabsch smoothly in the reference and both ends are the
frames themselves. The polar factor's adjoint is Kabsch's own solve.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BODY_FRAME_KABSCH_BEND,
                                         BODY_FRAME_NEAR_DEGENERATE,
                                         BODY_FRAME_LINEAR_BEND,
                                         BODY_FRAME_MIN_SPREAD,
                                         BODY_FRAME_TWIST_GAMMA0,
                                         BODY_FRAME_TWIST_Z0)


class BodyFrameNearDegenerate(RuntimeWarning):
    """A blended body frame's winding twist is read near |Z| = 0 (below
    BODY_FRAME_NEAR_DEGENERATE Z_0): the force through its adjoint may reach
    max|a_perp| / (2 Z_0) times the energy's twist derivative."""


class BodyFrame:
    """The rotation of a geometry against the reference it was frozen at.

    `rotation(coords)` is None at the reference itself, bit for bit, so a
    convention read there is the one frozen there without a product by an
    identity; elsewhere it is the Kabsch Q (`mode` 'kabsch', a reference bent
    by at least BODY_FRAME_KABSCH_BEND of its length), the axis-and-twist
    frame of a linear reference ('axial', `linear`), or the blend of a
    winding twist frame into Kabsch between the two ('blend'); see the
    module. A single atom determines nothing, and its conventions stay where
    they were frozen (`fixed`).
    """

    def __init__(self, reference):
        self.reference = np.array(reference, dtype=float)
        self.fixed = len(self.reference) < 2
        self.linear, self.axis, self.mode = False, None, None
        if self.fixed:
            return
        s = principal_spreads(self.reference)
        ratio = s[1] / s[0] if s[0] > 0 else 0.0
        if ratio >= BODY_FRAME_KABSCH_BEND:
            self.mode = 'kabsch'
            return
        u0 = principal_axis(self.reference)
        self.axis, self.s0 = u0, float(s[0])
        a0 = centred(self.reference)
        if ratio <= BODY_FRAME_LINEAR_BEND:
            self.mode, self.linear = 'axial', True
            self.e1 = normal_to(u0)
            self.width = (BODY_FRAME_TWIST_GAMMA0 * self.s0) ** 2
            g = _gamma(a0, self.e1, np.cross(u0, self.e1))
            self.gamma0 = g / abs(g) if abs(g) > 0.0 else 1.0 + 0.0j
        else:
            self.mode = 'blend'
            self.a_perp = a0 - np.outer(a0 @ u0, u0)
            self.width = (BODY_FRAME_TWIST_Z0 * self.s0) ** 2
            t = ((ratio - BODY_FRAME_LINEAR_BEND)
                 / (BODY_FRAME_KABSCH_BEND - BODY_FRAME_LINEAR_BEND))
            self.blend = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)

    def same(self, other):
        """Whether `other` turns conventions the same way."""
        return (other is not None and self.fixed == other.fixed
                and self.mode == other.mode
                and np.array_equal(self.reference, other.reference))

    def rotation(self, coords):
        """Q at `coords`, or None where it is the identity by construction."""
        coords = np.asarray(coords, float)
        if self.fixed or np.array_equal(coords, self.reference):
            return None
        if self.mode == 'kabsch':
            return kabsch_rotation(self.reference, coords)
        q = self._twisted(coords)[0]
        if self.mode == 'axial':
            return q
        return _polar((1.0 - self.blend) * q
                      + self.blend * kabsch_rotation(self.reference, coords))

    def rotation_adjoint(self, coords, q_bar):
        """(natm, 3) gradient of sum_ab q_bar[a, b] Q[a, b] at `coords`."""
        coords = np.asarray(coords, float)
        q_bar = np.asarray(q_bar, float)
        if self.fixed:
            return np.zeros_like(coords)
        if self.mode == 'kabsch':
            q = self.rotation(coords)
            return _kabsch_adjoint(self.reference, coords,
                                   np.eye(3) if q is None else q, q_bar)
        if self.mode == 'axial':
            return self._twist_adjoint(coords, q_bar)
        self._warn_near_degenerate(coords)
        qt = self._twisted(coords)[0]
        qk = kabsch_rotation(self.reference, coords)
        m = (1.0 - self.blend) * qt + self.blend * qk
        m_bar = _polar_adjoint(m, _polar(m), q_bar)
        return ((1.0 - self.blend) * self._twist_adjoint(coords, m_bar)
                + self.blend * _kabsch_adjoint(self.reference, coords, qk,
                                               m_bar))

    def _warn_near_degenerate(self, coords):
        """Warn (`BodyFrameNearDegenerate`, flag 'body_frame_near_degenerate')
        when a blended frame's winding twist reading |Z| is below
        BODY_FRAME_NEAR_DEGENERATE Z_0: the geometry is nearly straight, or
        bent normal to the reference's pattern, and the force through the
        twist adjoint is bounded only by max|a_perp| / (2 Z_0) per unit of
        the energy's twist derivative."""
        p = self._parts(coords)[3]
        if abs(p) >= BODY_FRAME_NEAR_DEGENERATE * self.width:
            return
        gain = np.linalg.norm(self.a_perp, axis=1).max() / (2.0 * self.width)
        flag('body_frame_near_degenerate',
             f'body frame near degenerate: the blended reference (spread '
             f'ratio between BODY_FRAME_LINEAR_BEND and BODY_FRAME_KABSCH_BEND)'
             f' reads its twist from |Z| = {abs(p):.2e}, below '
             f'{BODY_FRAME_NEAR_DEGENERATE:g} Z_0 = '
             f'{BODY_FRAME_NEAR_DEGENERATE * self.width:.2e} Bohr^2 (the '
             f'geometry is nearly straight or bent normal to the reference): '
             f'force bound {gain:.1e} /Bohr times dE/dtwist (about 1-2e-4 '
             f'Ha/rad on plain clouds, so up to {gain * 2e-4:.0e} Ha/Bohr)',
             BodyFrameNearDegenerate, stacklevel=3)

    def twist_weight(self, coords):
        """The share w of the twist the frame tracks at `coords` (None for
        Kabsch): near 0 where the geometry has straightened (or, blended,
        where its bend is normal to the reference's), 1 where its twist is
        determined. The untracked twist is at most of order (1 - w) theta."""
        if self.fixed or self.mode == 'kabsch':
            return None
        return self._twisted(np.asarray(coords, float))[1]

    # ---------------------------------------------------------- the twist
    def _parts(self, coords):
        """(x centred, u, A, the complex twist reading P, its parts' bases)."""
        x = centred(coords)
        u = principal_axis(coords, toward=self.axis)
        a = axis_rotation(self.axis, u)
        if self.mode == 'axial':
            e1 = self.e1 @ a
            e2 = np.cross(u, e1)
            p = _gamma(x, e1, e2)
        else:
            ap = self.a_perp @ a
            p = complex(np.sum(ap * x), float(u @ np.cross(ap, x).sum(0)))
        return x, u, a, p

    def _angle(self, p):
        """theta of the reading p: arg(Gamma^2 conj(gamma_0)^2 + Gamma_0^2) / 4
        (axial; 0 on the line), arg Z (blend; 0 where Z vanishes)."""
        if self.mode == 'axial':
            return float(np.angle(p * p * np.conj(self.gamma0) ** 2
                                  + self.width ** 2)) / 4.0
        return 0.0 if abs(p) == 0.0 else float(np.angle(p))

    def _weight(self, p):
        """w of the reading p: the share of the twist the frame tracks,
        |Gamma|^2 / (|Gamma|^2 + Gamma_0^2) (axial: it only reports, the
        offset Gamma_0^2 inside the arg does the fading) or |Z|^2 / (|Z|^2 +
        Z_0^2) (blend: it multiplies the twist)."""
        n2 = abs(p) ** 2
        return n2 / (n2 + self.width ** 2)

    def _twisted(self, coords):
        """(A T(phi), w) at `coords`: phi = theta (axial) or w theta."""
        _, u, a, p = self._parts(coords)
        w = self._weight(p)
        phi = self._angle(p) * (1.0 if self.mode == 'axial' else w)
        return a @ _twist(u, phi), w

    def _twist_adjoint(self, coords, q_bar):
        """(natm, 3) gradient of sum q_bar . A T(phi) at `coords`."""
        x, u, a, p = self._parts(coords)
        pr, pi = p.real, p.imag
        n2 = pr * pr + pi * pi
        axial = self.mode == 'axial'
        w = 1.0 if axial else n2 / (n2 + self.width ** 2)
        theta = self._angle(p)
        phi = w * theta
        t = _twist(u, phi)
        a_bar = q_bar @ t.T
        t_bar = a.T @ q_bar
        k = _cross_matrix(u)
        c, s = np.cos(phi), np.sin(phi)
        # T = I - sin(phi) K + (1 - cos(phi)) K^2, K = [u]x
        phi_bar = float(np.sum(t_bar * (-c * k + s * (k @ k))))
        u_bar = np.zeros(3)
        for j in range(3):
            ej = _cross_matrix(np.eye(3)[j])
            u_bar[j] = float(np.sum(t_bar * (-s * ej + (1.0 - c)
                                             * (ej @ k + k @ ej))))
        theta_bar, w_bar = w * phi_bar, theta * phi_bar
        x_bar = np.zeros_like(x)
        if axial:
            # theta = arg(zeta) / 4, zeta = Gamma^2 k + Gamma_0^2, k =
            # conj(gamma_0)^2: dtheta = Im(Gamma k dGamma / zeta) / 2
            eta = p * np.conj(self.gamma0) ** 2 / (
                p * p * np.conj(self.gamma0) ** 2 + self.width ** 2)
            pr_bar = 0.5 * theta_bar * eta.imag
            pi_bar = 0.5 * theta_bar * eta.real
        elif n2 > 0.0:
            dw = 2.0 * self.width ** 2 / (n2 + self.width ** 2) ** 2
            pr_bar = -theta_bar * pi / n2 + w_bar * dw * pr
            pi_bar = theta_bar * pr / n2 + w_bar * dw * pi
        if axial or n2 > 0.0:
            if axial:
                e1 = self.e1 @ a
                e2 = np.cross(u, e1)
                b1, b2 = x @ e1, x @ e2
                # Gamma = sum (b1 + i b2)^2: real sum(b1^2 - b2^2), imag 2 sum b1 b2
                b1_bar = 2.0 * b1 * pr_bar + 2.0 * b2 * pi_bar
                b2_bar = -2.0 * b2 * pr_bar + 2.0 * b1 * pi_bar
                x_bar += np.outer(b1_bar, e1) + np.outer(b2_bar, e2)
                e2_bar = b2_bar @ x
                e1_bar = b1_bar @ x + np.cross(e2_bar, u)
                u_bar += np.cross(e1, e2_bar)
                a_bar += np.outer(self.e1, e1_bar)
            else:
                ap = self.a_perp @ a
                cr = np.cross(ap, x).sum(0)
                sv = pi_bar * u                       # the bar of sum ap x x
                ap_bar = pr_bar * x + np.cross(x, sv)
                x_bar += pr_bar * ap + np.cross(sv, ap)
                u_bar += pi_bar * cr
                a_bar += self.a_perp.T @ ap_bar
        g = _axis_u_bar(self.axis, u, a_bar, u_bar)
        g = x_bar + _principal_axis_adjoint(coords, self.axis, g)
        return g - g.mean(axis=0)


def frame_kind_matches(kind, reference):
    """Whether a record's body frame `kind` ('kabsch', 'axial', 'blend';
    None in a record written before the kind was kept, all of them Kabsch
    or the axis frame) is the one `BodyFrame(reference)` is now: a linear
    reference's clouds are C4-closed and its twist read modulo 90 degrees,
    so points pivoted under the axis frame cannot be read under it."""
    now = BodyFrame(np.asarray(reference, float)).mode
    return kind == now if kind is not None else now in ('kabsch', None)


def normal_to(u):
    """A fixed unit vector normal to `u`: the lab x axis projected off `u`,
    or the y axis where `u` lies within 25 degrees of x."""
    ref = (np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9
           else np.array([0.0, 1.0, 0.0]))
    e = ref - (ref @ u) * u
    return e / np.linalg.norm(e)


def _gamma(x, e1, e2):
    """sum_i (x_i . e1 + i x_i . e2)^2."""
    b = x @ e1 + 1j * (x @ e2)
    return complex(np.sum(b * b))


def _cross_matrix(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def _twist(u, phi):
    """The row-form rotation by `phi` about `u`: the transpose of Rodrigues'
    I + sin(phi) K + (1 - cos(phi)) K^2."""
    k = _cross_matrix(u)
    return np.eye(3) - np.sin(phi) * k + (1.0 - np.cos(phi)) * (k @ k)


def _polar(m):
    """The proper rotation nearest `m` (its polar factor)."""
    u, _, vt = np.linalg.svd(m)
    d = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _sylvester(q, m, q_bar):
    """2 Q Y, the bar of `m` under its polar factor `q` (`THE DERIVATIVE`)."""
    k = q.T @ m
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
    return 2.0 * q @ y


def _polar_adjoint(m, q, q_bar):
    return _sylvester(q, m, q_bar)


def _kabsch_adjoint(reference, coords, q, q_bar):
    a0 = centred(reference)
    return a0 @ _sylvester(q, a0.T @ centred(coords), q_bar)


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
    u = principal_axis(coords, toward=u0)
    return _principal_axis_adjoint(
        coords, u0, _axis_u_bar(u0, u, np.asarray(q_bar, float), np.zeros(3)))


def _axis_u_bar(u0, u, q_bar, u_bar):
    """`u_bar` plus the bar of u under Q = axis_rotation(u0, u) and q_bar."""
    m_bar = q_bar.T                              # sum q_bar . Q = sum m_bar . M
    c = float(u0 @ u)
    v = np.cross(u0, u)
    u_bar = np.array(u_bar, float)
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        dc, dv = u0[k], np.cross(u0, e)
        dvx = _cross_matrix(dv)
        dm = (dc * np.eye(3) + dvx
              + (np.outer(dv, v) + np.outer(v, dv)) / (1.0 + c)
              - np.outer(v, v) * dc / (1.0 + c) ** 2)
        u_bar[k] += float(np.sum(m_bar * dm))
    return u_bar


def _principal_axis_adjoint(coords, u0, u_bar):
    """(natm, 3) bar of the nuclei under u = principal_axis(coords,
    toward=u0) and `u_bar`."""
    x = centred(coords)
    lam, w = np.linalg.eigh(x.T @ x)
    u = w[:, -1]
    if u @ u0 < 0:
        u = -u
    if lam[2] - lam[1] <= BODY_FRAME_MIN_SPREAD * max(lam[2], 1.0):
        raise ValueError(
            'the geometry has no leading axis: the axis rotation of a linear '
            'reference has no derivative there')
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
    principal spread at most that fraction of the first. Such a geometry,
    frozen as a reference, takes the axial frame and C4-closed clouds
    (`BodyFrame`, `separable_ri.atomic_frames`,
    `ao_product_fit.pivoted_points`)."""
    s = principal_spreads(coords)
    return len(s) < 2 or s[1] <= BODY_FRAME_LINEAR_BEND * s[0]
