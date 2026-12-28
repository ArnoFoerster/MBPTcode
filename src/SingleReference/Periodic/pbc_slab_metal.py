"""The screened interaction of a metal slab in the cell around zero momentum transfer.

A mesh of N in-plane k-points needs one value of W at q = 0 that stands for what its sum over the
transfers misses, {W}_0 of equation (1) in `pbc_slab_limit`. In a slab with a gap this is the W made
at q = 0 and one number (`pbc_slab_limit.SlabHeadLimit`). In a metal it is not: electrons at the Fermi
surface screen a charge completely as k -> 0 at zero frequency and not at all at any other, with the
crossover at nu = v k inside the cell. Here W is made at every momentum k of the rule and then averaged.

NOTATION. Fitting functions of zero transfer (interpolation points or auxiliary functions), V and P matrices
between them, W = (1 - V P)^-1 V. B: the functions at G_par = 0 on the plane waves G_z, so that

    V(k) = V_r + B u(k) B^+ ,        u(k) = v(k, G_z) ,                                          (1)

with the exact kernel u of the slab, diagonal in G_z. V_r, all G_par != 0, is taken at k = 0.

THE POLARIZABILITY. The levels j at the Fermi surface, of density rho_j, static response g_j = -df/de
and speed v_j, respond within their band. The average over the direction of their velocity in the plane is

    P(k, i nu) = P_b(i nu) - sum_j c g_j S_j rho_j rho_j^+ - k^2 a |s)(s| ,
    S_j = 1 - nu / sqrt(nu^2 + v_j^2 k^2) ,                                                      (2)

P_b all other pairs at q = 0. At nu = 0 S = 1 and c = 1, and g_j is the static response that the levels have at every other transfer,
-2 dF/de with the filling F of `pbc_occupations.screening_occupation`. For nu >> v k the
sum is k^2 D/nu^2, D = sum c g v^2/2 per area the Drude weight.
c: a coarse mesh has few levels at the Fermi surface, and its sum of g v^2/2 is wrong by a factor of up to
two or more in either direction. `pbc_fermi_velocity.fermi_surface_motion` gives the response to a long wave at nu = 2 pi T, the first
frequency after zero, almost free of the mesh, and c sets the sum to that value at nu != 0. In a real metal it holds more than
the bands' own motion: pairs that a gap below about nu separates at the Fermi level follow the wave as well. What the pairs with larger gaps add at
higher frequencies is left to a.
a (bohr): transitions between bands in the plane, on the profile s of the valence density, |s) = B^+ s. See `transitions`.

THE AVERAGE. The ladder of V_r and P_b does not depend on k. With W_r = (1 - V_r P_b)^-1 V_r,
C = 1 + W_r P_b on B, p = B^+ (P_b + P_b W_r P_b) B - k^2 a |s)(s|, r = B^+ (1 + P_b W_r) rho, m = rho^+ W_r rho:

    W(k) = W_r + ( C  W_r rho ) M(k) ( C  W_r rho )^+ ,
    M = ( w  0 ) - ( w r ) X ( r^+ w  1 ) ,    w = u (1 - p u)^-1 ,
        ( 0  0 )   (  1  )
    X = [ (c g S)^-1 + m + r^+ w r ]^-1 .                                                        (3)

Everything that depends on k is in M, of the size of the G_z and the levels, so {W}_0 is (3) with {M}_0. The densities of
the many levels of a mesh are combinations of a few, rho = Q R with orthonormal Q, and these take the place of the levels: Q that
of rho, and R (c g S) R^+ that of c g S.
The levels have a channel of their own because they polarize V_r as well. Without V_r, as in a film
that is uniform in the plane, (3) is w with (2) in the place of p.

THE STATIC RESPONSE. At a fixed k, W(k, i nu) of a metal has no step at nu = 0: for nu -> 0 (2) has the response c g_j of all levels that
move, and at nu = 0 the static one. A mesh with few levels near the Fermi level, or none, can give the two very different values, and
the constant 2 pi/k then stays in W at nu = 0 alone, or goes there alone. The difference times T is the strength of a pole that the self-energy of
each level gets at the energy of the level itself. `SlabMetalScreening.constant_left` measures it; it is flagged, and refused where it is large.

WHAT IS LEFT OUT. At nu = 0 W stays finite. Terms linear in k average to zero, those in k^2 cost nothing in
the rule, and the error is of order (N A)^(-5/2) in a level. At nu != 0 the charge is not screened as
k -> 0; a coupling linear in k, taken twice with 2 pi/k, leaves |k| and an error of order (N A)^(-3/2).
Pairs of subbands closer than v k are among it, in thick films. The levels that W acts on are taken as flat
over the cell around q = 0. For an adsorbate they are; a level of the metal itself moves by v times the
radius of the cell, and what this does to its energy, and to the Fermi level, is not in {W}_0.
The average over the direction needs an isotropic Fermi surface or an axis of order three or more.
"""
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from pyscf.pbc import tools
from pyscf.pbc.df.ft_ao import ft_aopair_kpts

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (PBC_SLAB_CONSTANT_LEFT, PBC_SLAB_CONSTANT_LEFT_MAX, PBC_SLAB_DENSITY_CUT,
                                         PBC_SLAB_DRUDE_SCALE_MAX, PBC_SLAB_FLAT_SHARE, PBC_SLAB_TRANSITIONS_NEGATIVE)
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.Base.utils.grids.matsubara import beta_from_mf
from src.SingleReference.Periodic.pbc_fermi_velocity import motion_of_mean_field
from src.SingleReference.Periodic.pbc_head import is_slab, plane_wave_elements, refuse_slab_head
from src.SingleReference.Periodic.pbc_head_limit import fit_weights, inverse_dielectric, shell_index
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map, zero_transfer
from src.SingleReference.Periodic.pbc_isdf import waves_along_normal
from src.SingleReference.Periodic.pbc_occupations import (fermi_width, is_integer_occupation, stacked_Lw, static_level_response,
                                                          static_screening_change, transition_pairs)
from src.SingleReference.Periodic.pbc_rpa import check_reference_filling
from src.SingleReference.Periodic.pbc_rpa_damping import points_per_axis
from src.SingleReference.Periodic.pbc_slab_limit import SlabHeadLimit


class SlabMetalScreeningUncertain(RuntimeWarning):
    """The k-mesh determines the screening of a metal slab around zero momentum transfer badly; the message says why."""


@dataclass(frozen=True)
class FermiSurfaceLevels:
    """The levels at the Fermi surface in the response at zero transfer.

    density: (M, n), rho_j on the fitting functions. response: (n,), g_j = -df/de per k-point and cell. static: (n,), g_j at zero frequency,
    whose term is -density static density^+. speed2: (n,), the squared length of the velocity in the plane. drude: the Drude weight of
    the cell, sum_j c g_j v_j^2/2 (`pbc_fermi_velocity.FermiSurfaceMotion.drude`)."""
    density: np.ndarray
    response: np.ndarray
    static: np.ndarray
    speed2: np.ndarray
    drude: float

    @property
    def scale(self):
        """c of equation (2); one for a slab with a gap, which has neither levels nor a Drude weight."""
        if not len(self.response) and not self.drude > 0.0:
            return 1.0
        mesh = 0.5 * float(self.response @ self.speed2)
        if not (mesh > 0.0 and self.drude > 0.0):
            raise RuntimeError(f'the levels at the Fermi surface have a Drude weight of {mesh:.3g} on this k-mesh, and all occupied '
                               f'ones {self.drude:.3g}: the mesh has no moving level there. Take a finer mesh or a wider smearing')
        return self.drude / mesh

    def moving(self, k, nu):
        """(n,) c g_j S_j at the momentum k and the frequency nu."""
        if nu == 0.0:
            return self.static
        x = self.speed2 * (k / nu) ** 2
        root = np.sqrt(1.0 + x)
        return self.scale * self.response * x / (root * (1.0 + root))            # 1 - 1/root

    def others(self, P, nu):
        """P_b of equation (2) from P, the polarizability of all pairs at q = 0. At nu != 0 a level has no response with itself there; at
        nu = 0 it has the static one, which comes off."""
        return P + (self.density * self.static) @ self.density.conj().T if nu == 0.0 else P


def fermi_surface_levels(motion, densities):
    """`FermiSurfaceLevels` of a mesh: `motion` of `pbc_fermi_velocity`, and densities[k] (M, nmo) those of its orbitals on the fitting functions."""
    nk = len(motion.response)
    k, n = np.nonzero(np.maximum(motion.response, motion.static) > 1e-10 * motion.response.max())
    density = np.concatenate([np.asarray(d)[:, n[k == i]] for i, d in enumerate(densities)], axis=1)
    return FermiSurfaceLevels(density, motion.response[k, n] / nk, motion.static[k, n] / nk, motion.speed2[k, n], motion.drude)


class Background:
    """What of equation (3) does not depend on k, for P_b at one frequency. density: Q, the combinations of the levels."""

    def __init__(self, V_r, B, density, P_b):
        one = np.eye(len(V_r))
        self.W_r = np.linalg.solve(one - V_r @ P_b, V_r)
        self.C = B + self.W_r @ (P_b @ B)
        self.p = B.conj().T @ (P_b @ self.C)
        self.r = self.C.conj().T @ density
        self.to_levels = self.W_r @ density
        self.m = density.conj().T @ self.to_levels


class SlabMetalScreening:
    """{W}_0 of a metal slab on a k-mesh (module docstring).

    cell, kpts: the slab, dimension = 2, and its mesh. gz: (nz,) the plane waves G_z, in any order, G_z = 0 among them.
    V_r, B: equation (1), B of shape (M, nz), so that B `slab.bare_line(gz)` B^+ + V_r is the interaction V_0 that
    exchange and correlation hold at q = 0. levels: `FermiSurfaceLevels`. profile: (nz,) the Fourier coefficients
    int dz s(z) e^{-i G_z z} of the valence density along z, normalized to one electron."""

    def __init__(self, cell, kpts, gz, V_r, B, levels, profile):
        self.far = SlabHeadLimit(cell, kpts, 2)
        self.other, self.used = _transfers(self.far)
        self.slab, self.gz = self.far.slab, np.asarray(gz, dtype=float)
        self.zero = int(np.flatnonzero(np.abs(self.gz) < 1e-8)[0])
        if abs(profile[self.zero] - 1.0) > 1e-3:
            raise ValueError(f'the profile of the valence density holds {complex(profile[self.zero]):.4f} electrons, not one')
        self.cell, self.V_r, self.B, self.levels = cell, V_r, B, levels
        Q, size, _ = np.linalg.svd(levels.density * np.sqrt(np.maximum(levels.response, levels.static)), full_matrices=False)
        keep = size > PBC_SLAB_DENSITY_CUT * size.max(initial=0.0)
        self.shapes = Q[:, keep]                                  # Q and R of the module docstring
        self.shares = self.shapes.conj().T @ levels.density
        self.s = np.conj(profile) / np.sqrt(self.slab.height)     # |s) = B^+ s, as p = B^+ P B of equation (3)
        self.kmesh, self.negative = points_per_axis(cell, kpts), []
        self.bare = self.slab.bare_line(self.gz)
        self.u = np.array([self.kernel(k) for k in self.slab.k])
        if not 1.0 / PBC_SLAB_DRUDE_SCALE_MAX < levels.scale < PBC_SLAB_DRUDE_SCALE_MAX:
            flag('pbc_slab_drude_weight', 'the levels at the Fermi surface make up '
                 f'{1.0 / levels.scale:.2f} of the response of the slab to a long wave on the {self.kmesh[0]}x{self.kmesh[1]} mesh. Their response is '
                 'scaled to it, but which levels carry it is not known to better than that; use a finer mesh or a wider smearing.',
                 SlabMetalScreeningUncertain)
        self._check_constant()

    def kernel(self, k):
        """(nz,) u(k) of equation (1) at a momentum k > 0 (bohr^2), which may lie outside the plane waves of the cell:
        pyscf would fold it back to a small one."""
        along = np.zeros((len(self.gz), 3))
        along[:, 2] = self.gz
        return np.asarray(tools.get_coulG(self.cell, k=np.array([k, 0.0, 0.0]), Gv=along, wrap_around=False), dtype=float)

    def background(self, P_b):
        """The `Background` for P_b, the polarizability at q = 0 without the pairs of `levels`."""
        return Background(self.V_r, self.B, self.shapes, P_b)

    def _line(self, ground, u, k, a):
        """w - u of equation (3), and S (1 - S p S)^-1 S = w itself, S = sqrt(u)."""
        root = np.sqrt(u)
        p = ground.p - k * k * a * np.outer(self.s, self.s.conj())
        inside = root[:, None] * p * root
        full = np.linalg.inv(np.eye(len(u)) - 0.5 * (inside + inside.conj().T))
        return root[:, None] * (full @ inside) * root, root[:, None] * full * root

    def constant_left(self):
        """What {W}_0 at zero frequency has more than its limit from small frequencies, for the charge that moves (the levels weighted by
        g v^2), over the constant part {2 pi/k}_0 of the interaction for the same charge: 0 in a metal that the mesh resolves, near 1 where nothing
        screens at zero frequency, less what the thickness of the slab takes off. Only the levels differ, by their response in (3). P_b is left
        out: it changes the interaction inside the cell and hardly the constant, and a mesh can be judged before any polarizability is made."""
        levels = self.levels
        moving = levels.response * levels.speed2
        if not moving.any():
            return 0.0
        charge = levels.density @ moving / moving.sum()
        limit = levels.scale * levels.response * (levels.speed2 > 0.0)
        ground, left = self.background(np.zeros_like(self.V_r)), 0.0
        outer = ground.C.conj().T @ charge
        for weight, u in zip(self.slab.w, self.u):
            if weight == 0.0:
                continue
            m = ground.m + (ground.r.conj().T * u) @ ground.r                  # w = u without P_b
            felt = ground.r.conj().T @ (u * outer) + ground.to_levels.conj().T @ charge
            left -= weight * np.vdot(felt, (self._levels(m, levels.static) - self._levels(m, limit)) @ felt).real
        # the charge is outer sqrt(V), and the constant between two charges of the cell {2 pi/k}_0 / A
        return float(left / (abs(outer[self.zero]) ** 2 * self.slab.constant * self.slab.size * self.slab.height))

    def _check_constant(self):
        left = self.constant_left()
        if abs(left) <= PBC_SLAB_CONSTANT_LEFT:
            return
        text = (f'on the {self.kmesh[0]}x{self.kmesh[1]} mesh the levels near the Fermi level respond at zero frequency otherwise than at small '
                f'ones: the static screened interaction is off from its limit there by {left:+.2f} of the constant part of the interaction '
                'around zero momentum transfer. This gives the self-energy of each level a pole at its own energy. Take a finer k-mesh or a '
                'wider smearing')
        if abs(left) > PBC_SLAB_CONSTANT_LEFT_MAX:
            raise RuntimeError(text)
        flag('pbc_slab_static_screening', text + '.', SlabMetalScreeningUncertain)

    def _levels(self, m, response):
        """[G^-1 + m]^-1 of equation (3), G = R (c g S) R^+, which may be singular. response: (n,) c g S."""
        G = (self.shares * response) @ self.shares.conj().T
        X = np.linalg.solve(np.eye(len(G)) + G @ m, G)
        return 0.5 * (X + X.conj().T)

    def correction(self, ground, nu, a=0.0):
        """{W}_0 - V_0 (M, M), what the correlation takes at q = 0 and the frequency nu, a from `transitions`."""
        nz, n = len(self.gz), self.shapes.shape[1]
        M = np.zeros((nz + n, nz + n), dtype=np.complex128)
        for k, weight, u in zip(self.slab.k, self.slab.w, self.u):
            if weight == 0.0:
                continue
            change, w = self._line(ground, u, k, a)
            side = np.concatenate([w @ ground.r, np.eye(n)])
            M[:nz, :nz] += weight * change
            M -= weight * (side @ self._levels(ground.m + ground.r.conj().T @ side[:nz], self.levels.moving(k, nu))) @ side.conj().T
        M[:nz, :nz] += np.diag(self.bare)
        L = np.concatenate([ground.C, ground.to_levels], axis=1)
        out = ground.W_r - self.V_r + L @ M @ L.conj().T - (self.B * self.bare) @ self.B.conj().T
        return 0.5 * (out + out.conj().T)

    def at(self, ground, k, nu, a=0.0):
        """W(k) (M, M) of equation (3) at one momentum: to compare with the mesh."""
        _, w = self._line(ground, self.kernel(k), k, a)
        side = ground.C @ w @ ground.r + ground.to_levels
        X = self._levels(ground.m + ground.r.conj().T @ w @ ground.r, self.levels.moving(k, nu))
        return ground.W_r + ground.C @ w @ ground.C.conj().T - side @ X @ side.conj().T

    def _head(self, ground, k, nu):
        """(chi_00, t, w_ss) at the momentum k without the k^2 term: the full response of the slab to a potential constant
        in z, per area; the potential of the charge s inside the slab, screened, that the same constant probes; and its
        interaction with itself."""
        u = self.kernel(k)
        p = ground.p - ground.r @ self._levels(ground.m, self.levels.moving(k, nu)) @ ground.r.conj().T
        chi = np.linalg.solve(np.eye(len(u)) - p * u, p)
        t = self.s[self.zero] + chi[self.zero] @ (u * self.s)
        w_s = u * self.s + u * (chi @ (u * self.s))
        return chi[self.zero, self.zero].real, t, (self.s.conj() @ w_s).real

    def transitions(self, ground, nu, change):
        """(a, other), a of equation (2) at the frequency nu from the mesh, by a fit through two shells of transfers, and
        that of a second fit: through one shell or, where the crystal has no axis of order three or more and one shell determines
        nothing, through the next larger set that differs. other is None where the mesh has no second set of transfers; it then gives no
        estimate. The difference of `correction` for the two shows what the form of the fit leaves open. It does not show the noise of
        a coarse mesh, which both take up: on a 4x4 mesh of a two-layer film the error was seven times this difference. What tests the mesh
        is a second mesh.

        change: {q: eps^-1_00(q, i nu) - 1} for the transfers `used`, F(q) times the full response per area. At each of them a is what
        equation (2) lacks to give this response. With chi' and w' made without a, and d = chi'_00 - chi_00,

            k^2 a = d / (|t|^2 - d w'_ss) ,     t = <1|1 + chi' u|s) .

        (2) leaves out the recoil k^2/2 of the levels, which makes a small negative a in a system without such transitions.
        A negative a would put a pole into the average. It counts as zero, and is noted for `flag_negative` above PBC_SLAB_TRANSITIONS_NEGATIVE of
        the response k^2 D/nu^2 or, where that is saturated, of the levels at the shortest transfer."""
        found = np.zeros(self.far.weights.shape[1])
        inside = np.inf
        for q in self.used:
            k = self.far.qnorm[q]
            chi, t, w_ss = self._head(ground, k, nu)
            d = chi * self.slab.height - change[q] / self.slab.head(k)
            found[q] = d / (abs(t) ** 2 * self.slab.height - d * w_ss) / k ** 2
            surface = self.levels.moving(k, nu) @ np.abs(self.B.conj().T[self.zero] @ self.levels.density) ** 2
            inside = min(inside, surface * self.slab.height / k ** 2)
        a = float(self.far.weights[0] @ found)
        other = None if self.other is None else float(self.other @ found)
        least = a if other is None else min(a, other)
        if least < -PBC_SLAB_TRANSITIONS_NEGATIVE * inside:
            self.negative.append((nu, least, inside))
        return max(a, 0.0), None if other is None else max(other, 0.0)

    def flag_negative(self):
        """One flag for all frequencies at which `transitions` found a negative a, which `negative` lists."""
        if not self.negative:
            return
        nu, least, inside = max(self.negative, key=lambda x: -x[1] / x[2])
        flag('pbc_slab_transitions_negative', f'at {len(self.negative)} frequencies, from {min(x[0] for x in self.negative):.4f} Ha on, the transfers of '
             f'the {self.kmesh[0]}x{self.kmesh[1]} mesh give the transitions between bands a negative polarizability, at worst {least:.3g} bohr at '
             f'{nu:.4f} Ha, beside {inside:.3g} bohr of the levels at the Fermi surface. It counts as zero there. The mesh does not resolve the '
             'Fermi surface.', SlabMetalScreeningUncertain)


@dataclass(frozen=True)
class SlabScreeningReport:
    """What the k-mesh knows of the screening around zero momentum transfer. What tests it is a second mesh.

    drude: the Drude weight (electrons per cell) that a long wave finds; drude_levels: that of the levels at the Fermi surface of this mesh
    alone, whose response is scaled by the ratio of the two at nu != 0. Far from each other they say that the mesh is coarse.
    flat: the levels (k, n) at the Fermi level that do not move with k, those of a molecule for example.
    transitions: rows nu (Ha), a, other of `SlabMetalScreening.transitions` (bohr), other nan where the mesh has no second fit."""
    drude: float
    drude_levels: float
    flat: list
    transitions: np.ndarray


def takes_the_average(cell, mo_occ):
    """Whether head=True of a Bethe-Salpeter equation means the average of a metal slab: a slab with partly filled levels, or with a number of
    filled ones that changes with k. Any other slab has the head of an insulator (`pbc_head`)."""
    f = np.asarray(mo_occ, dtype=float)
    return is_slab(cell) and (not is_integer_occupation(f) or np.ptp((f > 1.0).sum(axis=1)) > 0)


def metal_slab(mf, coulG_fn, exxdiv='slab'):
    """The `MetalSlab` of the mean field `mf`, or the refusal of what the average does not go with: the one gate of the self-energy and of the
    Bethe-Salpeter equation, for either factorization. coulG_fn: the Coulomb kernel of the interaction; exxdiv: the convention of the exchange
    beside it. `MetalSlab` and `SlabMetalScreening` refuse exact exchange and a mesh that does not know the screening."""
    beta = beta_from_mf(mf)
    if beta is None:
        raise ValueError('head=True of a metal slab needs a mean field with Fermi smearing (pyscf.pbc.scf.addons.smearing_)')
    if not is_slab(mf.cell):
        raise ValueError('head=True: the average of the screened interaction around q = 0 is that of a metal slab, cell.dimension = 2')
    mf = without_placeholders(mf)
    e, f, kpts = np.asarray(mf.mo_energy, dtype=float), np.asarray(mf.mo_occ, dtype=float), np.asarray(mf.kpts)
    check_reference_filling(e, f, mf.cell, kpts)
    refuse_slab_head(mf.cell, kpts, mf, coulG_fn, exxdiv)
    if np.ptp((f > 1.0).sum(axis=1)) == 0 and not static_level_response(0.5 * f, 1.0 / beta).any():
        raise ValueError('head=True: this slab has a gap on this mesh. Its screened interaction around q = 0 is that of an insulator, which '
                         'pbc_isdf_gw.qp_energy_thc and pbc_bse_operator.KPointBSE have, for a mean field with occupations of 2 and 0')
    return MetalSlab(mf, 1.0 / beta)


class MetalSlab:
    """What {W}_0 needs from the mean field `mf` of a metal slab with Fermi smearing, for any fitting functions: the velocities, the
    products of the orbitals with a plane wave at small transfers, and the profile of the density.

    `on` gives the `ZeroTransfer` for one set of fitting functions, `on_points` that for interpolation points and `on_integrals` a
    `FittedZeroTransfer` for density-fitted integrals; `report` what was found. The functional has no exact exchange. A level
    that is partly filled and flat is flagged: nothing but the smearing says how much of it responds at zero frequency."""

    def __init__(self, mf, width):
        self.mf, self.cell, self.kpts = mf, mf.cell, np.asarray(mf.kpts)
        self.limit = SlabHeadLimit(self.cell, self.kpts, 2)
        self.other, self.used = _transfers(self.limit)
        self.kplus = get_momentum_transfer_map(self.cell, self.kpts)
        self.motion = motion_of_mean_field(mf)
        self.elements = plane_wave_elements(self.cell, self.kpts, mf.mo_coeff, self.kplus, self.limit.qvec, self.used)
        self.flat, self.found = self._flat_levels(width), {}
        if self.flat:
            named = {}
            for k, n in self.flat:
                named.setdefault(n, []).append(k)
            flag('pbc_slab_flat_level', 'levels that do not move with k lie at the Fermi level: '
                 + '; '.join(f'level {n} at k-points {", ".join(map(str, ks))}' for n, ks in named.items())
                 + '. A molecule on a metal can have such a level. How much of it screens at zero frequency, its own charge included, depends on the '
                 'smearing: compare with another width.', SlabMetalScreeningUncertain)

    def _flat_levels(self, width):
        """[(k, n)] of the levels with a static response that move by less than the width over the cell around q = 0 and whose orbital is, at each
        nearest k-point, that of levels within a width of it."""
        e, reach = np.asarray(self.mf.mo_energy, dtype=float), 2.0 * np.sqrt(np.pi / self.limit.slab.size)
        near = [q for q in self.used if self.limit.qnorm[q] < 1.001 * self.limit.qnorm[self.used].min()]
        out = []
        for k, n in np.argwhere((self.motion.static > 0.0) & (np.sqrt(self.motion.speed2) * reach < width)):
            there = [np.abs(e[self.kplus[q][k]] - e[k, n]) < width for q in near]
            if all((np.abs(self.elements[q][k][n, at]) ** 2).sum() > PBC_SLAB_FLAT_SHARE for q, at in zip(near, there)):
                out.append((int(k), int(n)))
        return out

    def profile(self, gz):
        """(nz,) int e^{-i gz z} of the density of the mean field over the cell, per electron."""
        Gv, out = np.zeros((len(gz), 3)), 0.0
        Gv[:, 2] = gz
        for dm, pair in zip(self.mf.make_rdm1(), ft_aopair_kpts(self.cell, Gv, kptjs=self.kpts)):
            out = out + np.einsum('gij,ji->g', pair, dm)
        return out / np.asarray(self.mf.mo_occ).sum()

    def on(self, V_0, gz, B, density):
        """`ZeroTransfer` over M fitting functions of zero transfer. V_0 (M, M): the interaction between them that exchange and correlation hold there,
        with the kernel of `pbc_slab_limit.make_coulG_slab`; gz, B: as `SlabMetalScreening`; density(k, C): |C|^2 of the orbitals C, columns over the
        atomic orbitals, on the functions, (M, n)."""
        return ZeroTransfer(self, V_0, gz, B, [density(k, c) for k, c in enumerate(self.motion.mo_coeff)])

    def on_points(self, fit, V_0):
        """`on` for the interpolation points of the `pbc_isdf.isdf_prepare` context `fit`."""
        def density(k, C):                              # C in the span of the orbitals that X holds
            return np.abs(fit['X'][k] @ np.linalg.lstsq(self.mf.mo_coeff[k], C, rcond=None)[0]) ** 2

        return self.on(V_0, *waves_along_normal(fit), density)

    def on_integrals(self, dfints):
        return FittedZeroTransfer(self, dfints)

    def static_on_points(self, fit, V_0, P):
        """{W}_0 (M, M) at zero frequency, whole, for a Bethe-Salpeter equation; P (M, M): the static polarizability at q = 0, all pairs."""
        return V_0 + self.on_points(fit, V_0).correction(np.asarray(P)[None], np.zeros(1), {})[0]

    def static_on_integrals(self, dfints):
        """The same between the fitting functions of `dfints`, in the place of W^0 of `pbc_casida.build_static_W_all_Q`."""
        change = self.on_integrals(dfints).correction(np.zeros(1))[0]
        return np.eye(len(change)) + change

    @property
    def report(self):
        rows = [(nu, *self.found[nu]) for nu in sorted(self.found)]
        return SlabScreeningReport(self.motion.drude, self.motion.drude_levels, self.flat, np.array(rows, dtype=float).reshape(-1, 3))


class ZeroTransfer:
    """{W}_0 of a `MetalSlab` over one set of fitting functions, as `pbc_isdf_gw.sigma_c_matsubara_levels` takes it.

    THE CHARGE. The fitting functions give a product of two orbitals its charge, delta_mn, up to an error eps, and the kernel 2 pi/k magnifies
    it: a slab would screen a uniform potential by eps where it must not at all. B^+ rho at G_z = 0 is known, so every density is moved to
    the nearest vector that has it, rho + y (delta_mn/sqrt(V) - b^+ rho), b the column G_z = 0 of B and y = b/(b^+ b)."""

    def __init__(self, slab, V_0, gz, B, densities):
        self.slab = slab
        levels = fermi_surface_levels(slab.motion, densities)
        b = B[:, np.abs(gz) < 1e-8][:, 0]
        y = b / np.vdot(b, b).real
        self.raw, self.keep = levels, np.eye(len(b)) - np.outer(y, b.conj())
        exact = replace(levels, density=levels.density + np.outer(y, 1.0 / np.sqrt(slab.cell.vol) - b.conj() @ levels.density))
        bare = slab.limit.slab.bare_line(gz)
        self.screening = SlabMetalScreening(slab.cell, slab.kpts, gz, V_0 - (B * bare) @ B.conj().T, B, exact, slab.profile(gz))

    def plane_wave(self, q):
        return self.slab.elements.get(q)

    def share(self, q, Pi, Vq, Wt):
        """eps^-1_00(q) - 1 at every frequency, from Pi with the plane wave as the last function and the screened less the bare interaction Wt."""
        limit = self.slab.limit
        coulomb = limit.slab.head(limit.qnorm[q]) * limit.slab.height / self.slab.cell.vol
        return inverse_dielectric(coulomb, Pi, lambda m, x: Wt[m] @ x + Vq @ x).real

    def correction(self, P, nu, change):
        """{W}_0 - V_0 (nw, M, M) from P (nw, M, M), all pairs at q = 0, at the frequencies nu; change: {q: `share`}."""
        out = np.empty_like(P)
        for value in np.unique(nu):                       # both signs of a Matsubara frequency are listed
            same = np.flatnonzero(nu == value)
            P_b = self.keep @ self.raw.others(P[same[0]], value) @ self.keep.conj().T
            ground, a = self.screening.background(P_b), 0.0
            if value > 0.0:
                a, other = self.screening.transitions(ground, value, {q: c[same[0]] for q, c in change.items()})
                self.slab.found[float(value)] = a, np.nan if other is None else other
            out[same] = self.screening.correction(ground, value, a)
        self.screening.flag_negative()
        return out


class FittedZeroTransfer:
    """{W}_0 of a `MetalSlab` over the fitting functions of the integrals `dfints` of `pbc_damped_integrals.build_dfintegrals_coulG`, between
    which the interaction is one. The polarizability is made here, from the levels of the integrals.

    THE ORDER OF THE FUNCTIONS. The integrals L_P = (f_P|v|m^* n) hold the complex conjugate of f_P, their polarizability is a sum of
    L L^+, and that over interpolation points is a sum of (L L^+)^*. `ZeroTransfer` takes the order of the points. So everything is conjugated on
    the way in and on the way out. Forgotten, it would put the mirror image of the slab into the screening."""

    def __init__(self, slab, dfints):
        held = getattr(dfints, 'waves_along_normal', None)
        if held is None:
            raise ValueError('the average of the screened interaction around q = 0 of a metal slab needs the plane waves along the normal in the '
                             'fitting functions, which the integrals of pbc_damped_integrals.build_dfintegrals_coulG(mf, '
                             'make_coulG_slab(cell, kmesh)) hold. A slab in an environment has no such average')
        self.dfints, self.zero = dfints, zero_transfer(dfints)
        L = dfints.L[self.zero]

        def density(k, C):
            U = np.linalg.lstsq(slab.mf.mo_coeff[k], C, rcond=None)[0]
            return np.einsum('am,Pab,bm->Pm', U.conj(), L[k], U, optimize=True).conj()

        self.transfer = slab.on(np.eye(L.shape[1]), *held, density)

    def _polarizability(self, q, nu, wave=None):
        """(nw, M, M) from the pairs of `transition_pairs` in the order of the points; wave: the plane wave between the orbitals, one function more."""
        d = self.dfints
        M, pairs, _, _, _, gap = stacked_Lw(d, d.kconserv_pair[q])
        if wave is not None:
            M = np.vstack([M, np.concatenate([wave[k][m, n] * np.sqrt(w) for k, (m, n, w, _) in enumerate(pairs)])])
        M = M.conj()
        return np.array([-(2.0 / d.nkpts) * (M * (gap / (x * x + gap * gap))) @ M.conj().T for x in nu])

    def correction(self, nu):
        """{W}_0 - 1 (nw, M, M) in the order of the integrals, as W of `pbc_casida.build_static_W_all_Q` is, at the frequencies nu >= 0."""
        nu, back = np.unique(np.asarray(nu, dtype=float), return_inverse=True)
        d, change, moving = self.dfints, {}, nu > 0.0
        P = self._polarizability(self.zero, nu)
        if not moving.all():
            e, f = d.mo_energy, d.mo_occ
            P[~moving] += static_screening_change(d, d.kconserv_pair[self.zero], e, f, fermi_width(e, f, d.mf), partial(transition_pairs, e, f)).conj()
        if moving.any():
            for q in self.transfer.slab.used:
                Pi = self._polarizability(q, nu[moving], self.transfer.plane_wave(q))
                one = np.eye(Pi.shape[1] - 1)
                change[q] = np.full(len(nu), np.nan)      # not asked for at nu = 0
                change[q][moving] = self.transfer.share(q, Pi, one, np.linalg.inv(one - Pi[:, :-1, :-1]) - one)
        return self.transfer.correction(P, nu, change).conj()[back]


def _transfers(limit):
    """(other, used): the weights `_other_weights` of a second fit, and the transfers that it or that of `limit` uses."""
    other = _other_weights(limit)
    return other, np.flatnonzero(np.abs(limit.weights[0]) + (0.0 if other is None else np.abs(other)) > 1e-12)


def _other_weights(limit):
    """(nk,) the weights in a_0 of a set of transfers other than that of `limit`, a `SlabHeadLimit` of two shells: one shell, else the
    next larger set. None if the mesh has no other."""
    shells = 1 + shell_index(limit.qnorm[limit.qnorm > 1e-10]).max()
    for count in (1, *range(3, shells + 1)):
        try:
            weights = fit_weights(limit.qvec, count, limit.tensors)[0]
        except ValueError:                                        # no larger set determines the fit
            return None
        if np.abs(weights - limit.weights[0]).max() > 1e-10:
            return weights
    return None
