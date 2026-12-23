"""Which orbitals carry an explicitly solved quasiparticle energy, and what the
rest carry instead.

A BSE diagonal is built from eps^QP_p, but solving the quasiparticle equation
for every orbital is neither affordable nor meaningful: the deep states have no
compressible self-energy, and a root that has walked past a neighbouring
orbital energy is a satellite as often as a quasiparticle. So a surface names a
SET. Inside it every orbital is solved; outside it every orbital keeps its
mean-field eigenvalue plus a frozen scissor. Five declarations of that set are
in use:

    admitted   the orbitals the pole condition admits: |omega_p - eps_q| < Om_1
               for every pole q the contour deformation sweeps, Om_1 the lowest
               neutral dRPA excitation. threshold='gap' tests against the
               particle-hole gap E_g, which the dRPA guarantees is a lower
               bound on Om_1 and which needs no screening, no fit and no solve.
               Since E_g <= Om_1, the reach measured in units of E_g is the
               larger one, so the gap admits FEWER states than Om_1 would:
               every orbital it admits, Om_1 admits too. threshold='omega1'
               tests against a caller-supplied Om_1, which is the condition
               itself and is looser.
    frontier   retired and refused: a half-width around the gap solves too
               few orbitals for the lowest excitations' diagonal.
    valence    every valence occupied orbital plus extra_virtuals virtuals,
               optionally filtered on pole strength Z > QP_WINDOW_Z_MIN. The
               core is read off the molecule, so the window is chemical rather
               than a count of orbitals.
    all        every orbital, which is the reference the others are
               approximations to.
    adaptive   the admitted orbitals as CANDIDATES, of which the surface
               solves the subset an analytic-continuation GW at the reference
               geometry selects (`qp_selection`); the rest of the window
               carries per-orbital scissor tiers (`calibrate_scissor_tiers`).

THE SET IS DECIDED ONCE, AT THE REFERENCE GEOMETRY, AND FROZEN. Membership is
a discrete function of the mean-field spectrum, so a set re-decided at each
geometry steps whenever an orbital crosses the criterion -- a state at reach
1.04 at one geometry and 0.87 at the next would be solved in one and shifted in
the other, and the energy difference between the two treatments lands in the
surface as a discontinuity with no derivative. For the same reason `admitted`
takes omega_p = eps_p: the root is not known before the solve, and a criterion
evaluated on the converged root would depend on where the iteration started.

The orbitals outside the set carry a SCISSOR: one frozen shift per state,
calibrated at the reference geometry on the explicitly solved roots
(`calibrate_scissor`) and spent unchanged at every displaced geometry
(`scissor_route`). The shift is a number, not a functional, so it contributes
nothing to the force beyond moving the diagonal -- which is what makes it safe
for the deep states, whose leverage on a frontier quasiparticle is 0.05 meV per
20 eV for the core and 3.6-10 meV per eV for the inner valence.

Beyond the window the correction is not flat: it rises through the virtual
continuum and falls through the inner valence and core. An `OutsideCurve`
freezes Delta(eps) per side instead of a number, read at the orbital's current
eigenvalue, so the force gains dDelta/deps on that eigenvalue's seed.

A ROOT OF POLE STRENGTH OUTSIDE (0, 1] IS KEPT. A declaration names the
orbitals before anything is solved, so it cannot know that the root the solve
converges on has a pole strength outside (0, 1] (`is_quasiparticle_root`).
The surface that solves the set keeps such a root as solved, warns, and
records it at the reference geometry (`qp_z_outside`); it neither refuses it
nor moves the orbital to the scissor: such roots are rare and often
harmless.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np
from pyscf.data.elements import chemcore
from scipy.interpolate import CubicSpline

from src.Base.numerics.constants import (HARTREE_TO_EV, OUTSIDE_CURVE_BIN_EV,
                                         OUTSIDE_CURVE_GAP_EV,
                                         OUTSIDE_CURVE_OUTLIER_EV,
                                         OUTSIDE_CURVE_OVERSHOOT_EV,
                                         OUTSIDE_CURVE_TAIL_EV,
                                         QP_WINDOW_Z_MIN)
from src.Base.declaration import QPStates
from src.Base.numerical_flags import flag
from src.Base.utils.smoothstep import quintic_step
from src.SingleReference.GW.sum_over_poles import compressible, pole_condition
from src.Solvers.qp_equation import quasiparticle_weight


@dataclass(frozen=True)
class ResolvedQPStates:
    """A `QPStates` declaration turned into orbital indices at one spectrum.

    explicit: the orbitals solved explicitly, sorted.
    outside:  the orbitals carrying the scissor; with `explicit` a partition of
              range(norb).
    reach:    kind='admitted' only, and for EVERY orbital, not just the
              excluded ones: the worst swept pole in units of the threshold, so
              a record shows why an orbital was left out and by how much.
    """
    explicit: Tuple[int, ...]
    outside: Tuple[int, ...]
    spec: QPStates
    reach: Dict[int, float] = field(default_factory=dict, hash=False)
    label: str = ''


class CurveOvershoots(RuntimeWarning):
    """An outside curve's spline leaves the range of its neighbouring knots
    by more than OUTSIDE_CURVE_OVERSHOOT_EV at a member's eigenvalue; the
    curve is kept as fitted."""


class CurveCrossesGap(ValueError):
    """An outside curve puts a member's quasiparticle energy across the gap
    (a virtual member below the window edge's, an occupied one above it):
    wrong by construction, so the curve is refused rather than handed to
    the BSE."""


class FallbackRootNotQuasiparticle(ValueError):
    """An explicit orbital's pole fit has no quasiparticle and the root it
    takes on the log-spaced start poles is far from the analytic
    continuation's: wrong by construction, so it is refused rather than
    handed to the BSE."""


@dataclass(frozen=True)
class OutsideCurve:
    """The frozen correction Delta(eps) one side of the spectrum beyond the
    explicit window carries: eps^QP_p = eps_p + Delta(eps_p).

    A natural cubic spline (C2: the second derivative is continuous at every
    knot and zero at the outermost ones) through the window edge's own
    correction and the median analytic-continuation correction of each energy
    bin of probes. Beyond the outermost knot the curve has no data, so it
    holds the end value instead of continuing a slope: Delta = y_end + s_end *
    L * tanh(u / L), u the distance past the knot and L =
    OUTSIDE_CURVE_TAIL_EV. Value, slope and curvature (tanh'' = 0 at u = 0,
    the natural end's own) meet at the knot, so the curve stays C2 there; the
    tail leaves y_end by at most |s_end| * L and its slope decays to zero. A
    linear continuation carried one noisy end pair over hundreds of eV
    (benzene-TCNE/cc-pVTZ: end slope -2.9 over 300 eV of virtuals, Delta -981
    eV and 16 members across the window edge).

    A GAP between two neighbouring knots wider than OUTSIDE_CURVE_GAP_EV is
    spanned by no cubic: the knots on either side are separate natural
    splines (clusters), each leaves its inner end on the same bounded tail,
    and a quintic smoothstep w(t) = 10 t^3 - 15 t^4 + 6 t^5 (w' = w'' = 0 at
    t = 0 and 1) carries the left tail T_l into the right one T_r: Delta =
    (1 - w) T_l + w T_r. Value, slope and curvature meet the splines at both
    ends, so the curve stays C2, and inside the gap it lies between the two
    tails, each within |s_end| * L of its knot. A cubic across a gap swings
    with its end slopes instead (aniline/def2-TZVPP: -597 eV between knots of
    6 and 24 eV). A curve without such a gap is one spline, as before.

    C2 matters because a knot sits on a member's
    eigenvalue at the geometry the curve is built at: a C1 interpolant puts a
    curvature jump into the surface exactly there. The knots are frozen; the
    orbital's CURRENT eigenvalue is what is read, so the force carries
    dDelta/deps * deps_p/dR and no orbital identity is tracked.

    side:    'occupied' (below the window) or 'virtual' (above it).
    members: the orbitals that carry it, frozen by index.
    anchor:  the explicit edge orbital whose correction is the first knot.
    knots:   (eps, Delta) pairs in Hartree, eps ascending.
    probes:  {orbital: {'eps', 'ac', 'z', 'used' or 'dropped'}}, Hartree.
    peak:    where the spline leaves its bracketing knots most at the members'
             eigenvalues when it was fitted (`peak_overshoot`), eV; empty
             when no member lies between two knots.
    bins:    the probe orbitals of each knot after the anchor's, by index;
             with the dropped probes' verdicts the structure a refreeze
             loop's later pass keeps (`structure`, `fit_outside_curve`
             layout); empty in a curve fitted before it was kept.
    decided_at: the refreeze-loop pass whose rebuild decided that structure
             (`Base.curve_layout`), None where it was decided outside the
             loop (the surface a walk started on, a convention refreeze
             during a walk).
    """
    side: str
    members: Tuple[int, ...]
    anchor: int
    knots: Tuple[Tuple[float, float], ...]
    probes: Dict[int, dict] = field(default_factory=dict, hash=False)
    peak: Dict[str, float] = field(default_factory=dict, hash=False)
    bins: Tuple[Tuple[int, ...], ...] = field(default=(), hash=False)
    decided_at: int = field(default=None, hash=False)

    def structure(self):
        """What a refreeze loop's later pass keeps of this curve
        (`fit_outside_curve`, layout): {'bins': the probes of each knot,
        'dropped': {probe: the reason it is no knot}, 'decided_at': the pass
        that decided them}; None for a curve fitted before bins were kept."""
        if not self.bins:
            return None
        return {'bins': tuple(tuple(int(q) for q in b) for b in self.bins),
                'dropped': {int(p): str(rec['dropped'])
                            for p, rec in sorted(self.probes.items())
                            if 'dropped' in rec},
                'decided_at': self.decided_at}

    def _spline(self):
        x = np.array([k[0] for k in self.knots])
        y = np.array([k[1] for k in self.knots])
        return x, y, CubicSpline(x, y, bc_type='natural', extrapolate=False)

    def clusters(self):
        """The knot index ranges [(i0, i1)] no gap wider than
        OUTSIDE_CURVE_GAP_EV splits, ascending; one range for a curve
        without such a gap."""
        x = np.array([k[0] for k in self.knots])
        cut = np.flatnonzero(np.diff(x) > OUTSIDE_CURVE_GAP_EV / HARTREE_TO_EV)
        starts = [0] + [int(c) + 1 for c in cut]
        ends = [int(c) + 1 for c in cut] + [len(x)]
        return list(zip(starts, ends))

    def __call__(self, e):
        """(Delta(e), dDelta/de) at the eigenvalues e, Hartree."""
        e = np.asarray(e, float)
        if len(self.knots) == 1:
            return np.full_like(e, self.knots[0][1]), np.zeros_like(e)
        if len(self.clusters()) > 1:
            return self._across_gaps(e)
        x, y, fit = self._spline()
        slope = fit.derivative()
        inner = np.clip(e, x[0], x[-1])
        delta, d = fit(inner), slope(inner)
        # beyond the outermost knots: the bounded tail, u the distance past
        # the knot outward
        length = OUTSIDE_CURVE_TAIL_EV / HARTREE_TO_EV
        for end, outward, past in ((0, -1.0, e < x[0]), (-1, 1.0, e > x[-1])):
            s = float(slope(x[end]))
            t = np.tanh(outward * (e - x[end]) / length)
            delta = np.where(past, y[end] + outward * s * length * t, delta)
            d = np.where(past, s * (1.0 - t * t), d)
        return delta, d

    def curvature(self, e):
        """d2Delta/de2 at the eigenvalues e, Hartree: the second derivative of
        `__call__`'s pieces, continuous over all of them."""
        e = np.asarray(e, float)
        out = np.zeros(e.shape)
        if len(self.knots) == 1:
            return out
        x = np.array([k[0] for k in self.knots])
        y = np.array([k[1] for k in self.knots])
        length = OUTSIDE_CURVE_TAIL_EV / HARTREE_TO_EV
        ends = []                   # per cluster: (x, y, slope) at both ends
        for i0, i1 in self.clusters():
            if i1 - i0 == 1:
                ends.append(((x[i0], y[i0], 0.0),) * 2)
                continue
            fit = CubicSpline(x[i0:i1], y[i0:i1], bc_type='natural',
                              extrapolate=False)
            slope = fit.derivative()
            a, b = x[i0], x[i1 - 1]
            ends.append(((a, y[i0], float(slope(a))),
                         (b, y[i1 - 1], float(slope(b)))))
            out = np.where((e >= a) & (e <= b),
                           fit.derivative(2)(np.clip(e, a, b)), out)

        def tail(end):
            x0, y0, s0 = end
            t = np.tanh((e - x0) / length)
            d = 1.0 - t * t
            return y0 + s0 * length * t, s0 * d, -2.0 * s0 * t * d / length
        for end, past in ((ends[0][0], e < x[0]), (ends[-1][1], e > x[-1])):
            out = np.where(past, tail(end)[2], out)
        for left, right in zip(ends[:-1], ends[1:]):
            lo, hi = left[1][0], right[0][0]
            t = np.clip((e - lo) / (hi - lo), 0.0, 1.0)
            w, dw = quintic_step(t)
            dw = dw / (hi - lo)
            d2w = 60.0 * t * (1.0 - t) * (1.0 - 2.0 * t) / (hi - lo) ** 2
            (vl, dl, cl), (vr, dr, cr) = tail(left[1]), tail(right[0])
            out = np.where((e > lo) & (e < hi),
                           (1.0 - w) * cl + w * cr + 2.0 * dw * (dr - dl)
                           + d2w * (vr - vl), out)
        return out

    def _across_gaps(self, e):
        """`__call__` of a curve with gaps (class docstring): each cluster's
        natural spline inside it, the bounded tail of each cluster end
        (y_end + s_end L tanh(u / L), u signed from the knot), the outermost
        ones alone and an inner gap's two blended by the smoothstep."""
        x = np.array([k[0] for k in self.knots])
        y = np.array([k[1] for k in self.knots])
        length = OUTSIDE_CURVE_TAIL_EV / HARTREE_TO_EV
        ends = []                   # per cluster: (x, y, slope) at both ends
        delta, d = np.zeros(e.shape), np.zeros(e.shape)
        for i0, i1 in self.clusters():
            if i1 - i0 == 1:
                ends.append(((x[i0], y[i0], 0.0), (x[i0], y[i0], 0.0)))
                here = e == x[i0]
                delta = np.where(here, y[i0], delta)
                continue
            fit = CubicSpline(x[i0:i1], y[i0:i1], bc_type='natural',
                              extrapolate=False)
            slope = fit.derivative()
            ends.append(((x[i0], y[i0], float(slope(x[i0]))),
                         (x[i1 - 1], y[i1 - 1], float(slope(x[i1 - 1])))))
            here = (e >= x[i0]) & (e <= x[i1 - 1])
            inner = np.clip(e, x[i0], x[i1 - 1])
            delta = np.where(here, fit(inner), delta)
            d = np.where(here, slope(inner), d)

        def tail(end):
            x0, y0, s0 = end
            t = np.tanh((e - x0) / length)
            return y0 + s0 * length * t, s0 * (1.0 - t * t)
        for end, past in ((ends[0][0], e < x[0]), (ends[-1][1], e > x[-1])):
            v, dv = tail(end)
            delta, d = np.where(past, v, delta), np.where(past, dv, d)
        for left, right in zip(ends[:-1], ends[1:]):
            lo, hi = left[1][0], right[0][0]
            gap = (e > lo) & (e < hi)
            t = np.clip((e - lo) / (hi - lo), 0.0, 1.0)
            w, dw = quintic_step(t)
            dw = dw / (hi - lo)
            (vl, dl), (vr, dr) = tail(left[1]), tail(right[0])
            delta = np.where(gap, (1.0 - w) * vl + w * vr, delta)
            d = np.where(gap, (1.0 - w) * dl + w * dr + dw * (vr - vl), d)
        return delta, d

    def excursions(self, e):
        """Hartree by which Delta at each eigenvalue in `e` leaves [min, max]
        of the two knots bracketing it: the spline's excursion where members
        read it; 0 beyond the knots, where the curve is the bounded tail."""
        e = np.asarray(e, float)
        out = np.zeros(e.shape)
        if len(self.knots) < 2:
            return out
        x, y, fit = self._spline()
        inside = (e >= x[0]) & (e <= x[-1])
        if not inside.any():
            return out
        i = np.clip(np.searchsorted(x, e[inside], side='right') - 1, 0,
                    len(x) - 2)
        lo, hi = np.minimum(y[i], y[i + 1]), np.maximum(y[i], y[i + 1])
        delta = (fit(e[inside]) if len(self.clusters()) == 1
                 else self(e[inside])[0])
        out[inside] = np.maximum(delta - hi, lo - delta).clip(0.0)
        return out

    def overshoot(self, e):
        """The largest of `excursions(e)`, Hartree."""
        e = np.asarray(e, float)
        return float(np.max(self.excursions(e))) if e.size else 0.0

    def peak_overshoot(self, eps):
        """Where the members read the curve furthest outside its bracketing
        knots, at the full eigenvalue array `eps` (Hartree): {'overshoot_eV',
        'orbital', 'beyond_edge_eV' (that orbital's distance past the window
        edge, outward), 'slope' (dDelta/deps there)}; empty when no member
        lies between two knots."""
        eps = np.asarray(eps, float)
        members = np.asarray(self.members, int)
        if len(self.knots) < 2 or not members.size:
            return {}
        x = self.knots
        e = eps[members]
        inside = (e >= x[0][0]) & (e <= x[-1][0])
        if not inside.any():
            return {}
        over = self.excursions(e)
        k = int(np.argmax(np.where(inside, over, -1.0)))
        p = int(members[k])
        _, slope = self(e[k:k + 1])
        return {'overshoot_eV': float(over[k]) * HARTREE_TO_EV, 'orbital': p,
                'beyond_edge_eV': abs(float(eps[p]) - float(eps[self.anchor]))
                * HARTREE_TO_EV,
                'slope': float(slope[0])}

    def as_record(self):
        """The curve in eV, for a record."""
        return {'side': self.side, 'n_members': len(self.members),
                'members': [int(p) for p in self.members],
                'anchor': int(self.anchor),
                'knots_eV': [[float(e) * HARTREE_TO_EV, float(v) * HARTREE_TO_EV]
                             for e, v in self.knots],
                'probes': {int(p): {k: (v * HARTREE_TO_EV
                                        if k in ('eps', 'ac') and v is not None
                                        else v) for k, v in rec.items()}
                           for p, rec in sorted(self.probes.items())},
                'overshoot': dict(self.peak),
                # the anchor's knot and every bin's: which pass decided the
                # probes each is made of (`Base.curve_layout`)
                'knots_decided_at_pass': [self.decided_at] * len(self.knots),
                'n_satellite_probes': sum(
                    1 for rec in self.probes.values()
                    if str(rec.get('dropped', '')).startswith('a satellite'))}


def admitted_by_pole_condition(eps, nocc, p, limit):
    """(ok, reach) of the pole condition for orbital p against a
    caller-supplied Om_1.

    `compressible` is this test with limit fixed to the particle-hole gap, the
    dRPA lower bound on Om_1 that needs no solve. Passing the lowest dRPA root
    instead tests the condition as it is written, which is looser: reach falls
    as the limit grows, so with Om_1 >= E_g every state the gap admits is
    admitted by Om_1 too, and Om_1 may admit some the gap does not.

    reach: the worst swept pole in units of `limit`. ok is reach < 1.
    """
    return pole_condition(float(eps[int(p)]), eps, nocc, float(limit))


def is_quasiparticle_root(z):
    """Whether a converged root's pole strength Z = [1 - dSigma/dw]^-1 is a
    quasiparticle's: 0 < Z <= 1.

    A self-energy with positive spectral weights has dSigma/dw <= 0 wherever
    it is finite, so every root of w = eps_p + Sigma(w) has Z in (0, 1]. A
    root outside it sits on a branch only a negative weight can make: the
    pole model's amplitudes are a least-squares fit, not spectral weights, and
    a pole clipped onto the fit's lower bound E_g can carry one, which puts a
    falling flank of Sigma next to an orbital at reach close to 1.

    No tolerance: the bounds are those of the definition.
    """
    return quasiparticle_weight(z, 0.0)


def valence_qp_states(mol, norb, nocc, extra_virtuals=10, filter_z=False,
                      z=None):
    """The valence quasiparticle window: all valence occupied, nocc+extra_virtuals virtual.

    The core comes from the molecule (`chemcore`), so the window is the same
    chemical set whatever basis carries it.

    filter_z: keep only the orbitals whose pole strength exceeds
              QP_WINDOW_Z_MIN. A root below it is a satellite, and the state is
              better served by the frozen scissor than by the number the root search
              converged on.
    """
    ncore = chemcore(mol)
    n_vir = min(norb - nocc, nocc + extra_virtuals)
    window = list(range(ncore, nocc)) + list(range(nocc, nocc + n_vir))
    if not filter_z:
        return window
    if z is None:
        raise ValueError(
            'filter_z=True needs the pole strengths: pass z= (an array over '
            'orbitals), or ask for the unfiltered window')
    return [p for p in window if z[p] > QP_WINDOW_Z_MIN]


def resolve_qp_states(spec: QPStates, eps, nocc, *, degeneracy_tol,
                      mol=None, omega1: Optional[float] = None,
                      z=None) -> ResolvedQPStates:
    """Turn a `QPStates` declaration into the orbital indices one spectrum gives it.

    This is the ONE place a declaration becomes a set: two routes that resolve
    the same spec here cannot disagree about which orbitals were solved, which
    is what makes their energies differenceable.

    degeneracy_tol: required: a surface's own degeneracy tolerance is a
                    frozen convention of that surface, so there is no default
                    here to inherit silently. No declared kind reads it since
                    kind='frontier' was retired.
    omega1:         the lowest neutral dRPA excitation, required by
                    threshold='omega1'.
    mol/z:          the molecule kind='valence' reads its core off, and the
                    pole strengths its Z filter reads.
    """
    eps = np.asarray(eps, float)
    norb = len(eps)
    nocc = int(nocc)
    reach: Dict[int, float] = {}
    if spec.kind in ('admitted', 'adaptive'):
        if spec.threshold == 'gap':
            tested = [compressible(float(eps[p]), eps, nocc)
                      for p in range(norb)]
        else:
            if omega1 is None:
                raise ValueError(
                    "QPStates(threshold='omega1') needs the lowest dRPA "
                    "excitation: pass omega1= (in Hartree). Only "
                    "threshold='gap' can be resolved from the spectrum alone")
            tested = [admitted_by_pole_condition(eps, nocc, p, omega1)
                      for p in range(norb)]
        reach = {p: r for p, (_, r) in enumerate(tested)}
        explicit = [p for p, (ok, _) in enumerate(tested) if ok]
        name = f'admitted({spec.threshold})'
    elif spec.kind == 'valence':
        if mol is None:
            raise ValueError(
                "QPStates(kind='valence') reads its core off the molecule: "
                'pass mol=')
        explicit = valence_qp_states(mol, norb, nocc, spec.extra_virtuals,
                                     spec.filter_z, z)
        name = f'valence(+{spec.extra_virtuals} virtuals)'
        if spec.filter_z:
            name += f', Z > {QP_WINDOW_Z_MIN}'
    else:
        explicit = range(norb)
        name = 'all'
    explicit = tuple(sorted(int(p) for p in explicit))
    outside = tuple(p for p in range(norb) if p not in set(explicit))
    label = f'{name}: {len(explicit)} of {norb} orbitals explicit'
    if spec.kind == 'adaptive':
        # The admitted window is the OUTER bound: the selection solves a
        # subset of it and never an orbital outside it.
        label = f'adaptive({name}) candidates: {len(explicit)} of {norb}'
    return ResolvedQPStates(
        explicit=explicit, outside=outside, spec=spec, reach=reach,
        label=label)


def frozen_scissor(scissor, p):
    """The frozen quasiparticle shift for orbital p, or None if it has none.

    A scalar applies to every state the pole model cannot carry; a mapping
    applies per orbital, and an orbital absent from it has no shift.
    """
    if scissor is None or isinstance(scissor, str):
        # A string is a REQUEST to calibrate, carried until the reference
        # geometry has solved the excluded states and turned it into a mapping.
        return None
    if isinstance(scissor, Mapping):
        got = scissor.get(int(p))
        return None if got is None else float(got)
    return float(scissor)


def scissor_route(scissor, p, eps, nocc, start):
    """(route, shift) for orbital p: a frozen shift, or the pole model.

    A MAPPING is the frozen tier assignment and is authoritative -- a state in
    it is shifted whatever its reach, so the tier cannot move between
    geometries. That matters at the boundary: benzene's orbital 9 reads reach
    1.04 at the search start and 0.87 at its converged root, because the
    quasiparticle correction lifts it 2.2 eV, so a per-geometry test puts it on
    either side depending on where the iteration began.

    A scalar is auto-detected against `compressible` at the start instead,
    which is convenient and only safe when no state sits near reach = 1.
    """
    shift = frozen_scissor(scissor, p)
    if isinstance(scissor, str):
        return 'sop', None
    if isinstance(scissor, Mapping):
        return ('scissor', shift) if shift is not None else ('sop', None)
    if shift is not None and not compressible(start, eps, nocc)[0]:
        return 'scissor', shift
    return 'sop', None


def calibrate_scissor(eps, nocc, roots, excluded, carried=None):
    """Frozen shifts for the states the pole condition excludes, from explicit
    roots.

    `roots` maps a few probe orbitals to quasiparticle energies solved the
    expensive way at the reference geometry; every excluded orbital takes the
    shift of the probe nearest it in orbital energy ON ITS OWN SIDE OF THE
    GAP. Two tiers are enough because the sensitivity splits that way: a 20 eV
    error on a core state moves a frontier quasiparticle by 0.05 meV, while
    the inner valence costs 3.6-10 meV per eV, so the inner valence is what
    the probes must bracket.

    A shift is never lent across the gap: an occupied probe's correction
    lowers an orbital and a virtual one's raises it, so a virtual orbital
    scissored by an occupied probe takes a hole's correction and every
    excitation into it falls by eV. A side with no probe takes `carried`
    ({orbital: shift}, the side's shifts from its last valid placement), and
    without it the calibration is refused.

    The shifts are frozen here and never re-derived per geometry: a tier
    boundary re-decided at a displaced geometry puts a step in the surface for
    the same reason a per-geometry residue set does.
    """
    eps = np.asarray(eps, float)
    probes = sorted(roots)
    if not probes:
        raise ValueError('a scissor needs at least one explicitly solved root')
    deltas = {q: float(roots[q]) - eps[q] for q in probes}
    carried = {} if carried is None else carried
    out = {}
    for p in excluded:
        p = int(p)
        mine = same_side_probes(nocc, probes, p)
        if mine:
            out[p] = deltas[nearest_probe(eps, mine, p)]
        elif p in carried:
            out[p] = float(carried[p])
        else:
            raise ValueError(
                f'orbital {p} is on the {gap_side(nocc, p)} side of the gap, '
                f'where no explicitly solved root lies and no shift is '
                f'carried: a scissor is never lent across the gap')
    return out


def gap_side(nocc, p):
    """'occupied' or 'virtual': the side of the gap orbital p lies on."""
    return 'occupied' if int(p) < int(nocc) else 'virtual'


def same_side_probes(nocc, probes, p):
    """The probes on orbital p's side of the gap, sorted."""
    side = int(p) < int(nocc)
    return sorted(int(q) for q in probes if (int(q) < int(nocc)) == side)


def sides_without_probes(nocc, probes, excluded):
    """The sides of the gap ('occupied', 'virtual') that hold a member of
    `excluded` and no probe: where `calibrate_scissor` needs a carried
    shift."""
    return sorted({gap_side(nocc, p) for p in excluded
                   if not same_side_probes(nocc, probes, p)})


def nearest_probe(eps, probes, p, nocc=None):
    """The probe orbital nearest p in orbital energy, the lowest index on a
    tie: the one whose shift a scissor lends p. With `nocc`, the nearest on
    p's own side of the gap where that side has one."""
    if nocc is not None:
        probes = same_side_probes(nocc, probes, p) or probes
    return min(sorted(int(q) for q in probes),
               key=lambda q: abs(eps[q] - eps[int(p)]))


def calibrate_scissor_tiers(eps, roots, tier_of):
    """Frozen shifts for the holes of an adaptive set, each from its own probe.

    tier_of maps a hole to the explicit orbital, or the degenerate block of
    explicit orbitals, whose shift it borrows; a block lends the MEAN of its
    members' shifts, which does not depend on the rotation inside it. The map
    is frozen at the reference geometry and the values are this geometry's
    explicit roots minus eps, so the scissor is a number like
    `calibrate_scissor`'s.
    """
    eps = np.asarray(eps, float)
    out = {}
    for p, probe in tier_of.items():
        block = np.atleast_1d(probe).astype(int)
        out[int(p)] = float(np.mean([float(roots[int(q)]) - eps[int(q)]
                                     for q in block]))
    return out


def curve_sides(eps, nocc, explicit, outside):
    """{side: (anchor, members)}: the outside orbitals beyond the explicit
    window on each side, and the explicit edge orbital nearest them.

    Occupied members lie below the lowest explicit occupied orbital, virtual
    ones above the highest explicit virtual; an outside orbital between
    explicit ones is not on either curve.
    """
    eps = np.asarray(eps, float)
    explicit = [int(p) for p in explicit]
    out = {}
    occ = [p for p in explicit if p < nocc]
    vir = [p for p in explicit if p >= nocc]
    if occ:
        edge = min(occ, key=lambda p: eps[p])
        members = [int(p) for p in outside if p < nocc and eps[p] < eps[edge]]
        if members:
            out['occupied'] = (edge, tuple(sorted(members)))
    if vir:
        edge = max(vir, key=lambda p: eps[p])
        members = [int(p) for p in outside
                   if p >= nocc and eps[p] > eps[edge]]
        if members:
            out['virtual'] = (edge, tuple(sorted(members)))
    return out


def continuation_failed(p, failures):
    """The reason a state whose continuation failed is dropped, naming the
    exception where `failures` ({p: 'Class: message'}) holds one."""
    why = None if failures is None else failures.get(int(p))
    return 'continuation failed' + ('' if why is None else f' ({why})')


def fit_outside_curve(eps, side, anchor, anchor_shift, members, ac_shift, z,
                      bin_ev=OUTSIDE_CURVE_BIN_EV, failures=None, core=None,
                      layout=None, npass=None):
    """The frozen `OutsideCurve` of one side from its probes' corrections.

    ac_shift/z: {probe: AC correction (without its orbital's own Eq. (18)
    term), pole strength}, Hartree. A probe whose continuation failed or whose
    Z lies outside (0, 1] is dropped (`is_quasiparticle_root`), and so is one
    whose Z lies below QP_WINDOW_Z_MIN, the bound that demotes a window
    orbital: its root is a satellite, and alone in a bin it would be a knot
    (thiophosgene/def2-TZVPP, BHLYP: a probe of Z 0.104 read +36 eV and
    swung the spline 210 eV below its knots 50 eV further out). Bins of width
    bin_ev start at the anchor and step outward; each bin's knot is its mean
    eps and median correction, the median so that one odd orbital in a bin
    does not move the curve. The first bin is the anchor's: probes within it
    are left to the explicit root, which keeps the window edge continuous.
    failures: {probe: 'Class: message'} of the failed continuations.
    core: an orbital energy (Ha), or None: a probe below it is a core level
    and no knot, since a core level from a continuation route is not reliable
    data; the core members still carry the curve, read past its outermost
    knot on its bounded tail (`OutsideCurve`).

    layout: the structure of the curve a refreeze loop's later pass is
    rebuilt from (`OutsideCurve.structure`, in this geometry's indices),
    kept instead of deciding afresh (`Base.curve_layout`): the same probes
    make each knot, each knot the mean eps and median correction of its
    probes here, and each dropped probe stays dropped for the reason it was;
    only the values are this geometry's. Where the structure no longer
    holds -- the probes are not the ones it was decided on, or a probe of a
    knot is now dropped for its own root (continuation failed, Z_AC outside
    (0, 1] or below QP_WINDOW_Z_MIN, a core level) -- the curve is decided
    afresh, warned about and flagged 'outside_curve_layout_redecided'.
    npass: the refreeze-loop pass this fit belongs to, recorded as the
    curve's `decided_at` where it decides afresh (None outside the loop).

    A curve decided afresh drops an inner knot that departs from its
    neighbours' line by more than OUTSIDE_CURVE_OUTLIER_EV
    (`drop_outlier_knots`); a carried layout keeps its knots as decided.

    A C2 spline gives up the no-overshoot of a shape-preserving cubic: where
    it reads furthest past its bracketing knots at a member is recorded on
    the curve (`peak`), and past OUTSIDE_CURVE_OVERSHOOT_EV it is warned
    about and flagged 'outside_curve_overshoot' (CurveOvershoots); the curve
    is kept as fitted. A curve that puts a member across the window edge is
    refused (`refuse_gap_crossing`).
    """
    eps = np.asarray(eps, float)
    e0 = float(eps[int(anchor)])
    width = float(bin_ev) / HARTREE_TO_EV
    probes, used = {}, []
    for p in sorted(ac_shift):
        a, zp = ac_shift[p], None if z is None else z.get(int(p))
        rec = {'eps': float(eps[p]), 'ac': None if a is None else float(a),
               'z': None if zp is None else float(zp)}
        if a is None or not np.isfinite(a):
            rec['dropped'] = continuation_failed(p, failures)
        elif core is not None and float(eps[p]) < float(core):
            rec['dropped'] = f'core level, below {float(core)} Ha'
        elif zp is None or not np.isfinite(zp) or not is_quasiparticle_root(zp):
            rec['dropped'] = f'Z_AC {zp} outside (0, 1]'
        elif zp < QP_WINDOW_Z_MIN:
            rec['dropped'] = (f'a satellite: Z_AC {zp} below '
                              f'QP_WINDOW_Z_MIN = {QP_WINDOW_Z_MIN}')
        elif abs(float(eps[p]) - e0) < width:
            rec['dropped'] = 'within the window edge bin'
        else:
            rec['used'] = True
            used.append(int(p))
        probes[int(p)] = rec
    decided = npass
    if layout is not None:
        why = structure_lost(layout, probes)
        if why is None:
            bins = keep_structure(layout, probes)
            decided = layout.get('decided_at')
        else:
            flag('outside_curve_layout_redecided',
                 f'the {side} outside curve decided at refreeze pass '
                 f"{layout.get('decided_at')} no longer holds at pass {npass}: "
                 f'{why}; its probes are binned afresh here and that layout '
                 f'is carried from this pass on', RuntimeWarning)
            layout = None
    if layout is None:
        bins = binned(used, eps, e0, width)
        bins = drop_outlier_knots(side, bins, eps, ac_shift, e0,
                                  float(anchor_shift), probes)
    knots = [(e0, float(anchor_shift))]
    for b in bins:
        knots.append(bin_knot(b, eps, ac_shift))
    knots.sort()
    curve = OutsideCurve(side=side, members=tuple(int(p) for p in members),
                         anchor=int(anchor), knots=tuple(knots), probes=probes,
                         bins=bins, decided_at=decided)
    peak = curve.peak_overshoot(eps)
    curve = replace(curve, peak=peak)
    refuse_gap_crossing(curve, eps, e0 + float(anchor_shift))
    if peak and peak['overshoot_eV'] > OUTSIDE_CURVE_OVERSHOOT_EV:
        flag('outside_curve_overshoot',
             f'the {side} outside curve overshoots its knot values by '
             f"{peak['overshoot_eV']:.3f} eV (warning above "
             f'OUTSIDE_CURVE_OVERSHOOT_EV = {OUTSIDE_CURVE_OVERSHOOT_EV} eV) '
             f"at orbital {peak['orbital']}, {peak['beyond_edge_eV']:.3f} eV "
             f"past the window edge, slope dDelta/deps {peak['slope']:.3g}; "
             f'the curve is kept', CurveOvershoots)
    return curve


def bin_knot(b, eps, ac_shift):
    """(eps, Delta) of the knot of bin `b`: its mean eigenvalue and median
    correction, Hartree."""
    return (float(np.mean([eps[q] for q in b])),
            float(np.median([ac_shift[q] for q in b])))


def drop_outlier_knots(side, bins, eps, ac_shift, e0, anchor_shift, probes):
    """`bins` without the bins whose knot is an outlier: an inner knot whose
    correction departs from the straight line through its two neighbouring
    knots by more than OUTSIDE_CURVE_OUTLIER_EV, dropped worst first and the
    rest tested again. The anchor's knot, and a knot with a neighbour further
    than OUTSIDE_CURVE_GAP_EV away (an end of a cluster, `OutsideCurve`), are
    not tested. Each probe of a dropped bin is recorded in `probes` as dropped
    for it, which a refreeze loop's later pass carries as it is
    (`OutsideCurve.structure`); flagged 'outside_curve_outlier_dropped'."""
    gap = OUTSIDE_CURVE_GAP_EV / HARTREE_TO_EV
    bar = OUTSIDE_CURVE_OUTLIER_EV / HARTREE_TO_EV
    kept = list(bins)
    while True:
        knots = sorted([(e0, anchor_shift, None)]
                       + [(*bin_knot(b, eps, ac_shift), k)
                          for k, b in enumerate(kept)])
        worst, at = bar, None
        for i in range(1, len(knots) - 1):
            (x0, y0, _), (x, y, k), (x1, y1, _) = knots[i - 1:i + 2]
            if k is None or x - x0 > gap or x1 - x > gap:
                continue
            off = abs(y - (y0 + (y1 - y0) * (x - x0) / (x1 - x0)))
            if off > worst:
                worst, at = off, (k, x, y)
        if at is None:
            return tuple(kept)
        k, x, y = at
        why = (f'an outlier knot: its bin at {x * HARTREE_TO_EV:.3f} eV reads '
               f'{y * HARTREE_TO_EV:.3f} eV, {worst * HARTREE_TO_EV:.3f} eV '
               f'off the line through its neighbouring knots (above '
               f'OUTSIDE_CURVE_OUTLIER_EV = {OUTSIDE_CURVE_OUTLIER_EV} eV)')
        for q in kept[k]:
            probes[int(q)].pop('used', None)
            probes[int(q)]['dropped'] = why
        flag('outside_curve_outlier_dropped',
             f'the {side} outside curve drops probe(s) {list(kept[k])}: '
             f'{why}', RuntimeWarning)
        del kept[k]


def binned(used, eps, e0, width):
    """The probes `used` in bins of `width` (Hartree) stepping outward from
    the anchor's eigenvalue `e0`, nearest first, each in the order of its
    distance (the order its knot's mean is summed in)."""
    used = sorted(used, key=lambda p: abs(float(eps[p]) - e0))
    out, start, members_bin = [], None, []
    for p in used + [None]:
        dist = None if p is None else abs(float(eps[p]) - e0)
        if p is None or (start is not None and dist - start >= width):
            if members_bin:
                out.append(tuple(members_bin))
            start, members_bin = dist, []
        if p is None:
            break
        if start is None:
            start = dist
        members_bin.append(int(p))
    return tuple(out)


#: the reasons a probe is dropped for its own root, which a carried
#: structure cannot keep it as a knot through (`structure_lost`)
OWN_ROOT_DROPS = ('continuation failed', 'Z_AC ', 'a satellite', 'core level')


def structure_lost(layout, probes):
    """Why the carried `layout` (`OutsideCurve.structure`) no longer holds
    for `probes` (this fit's records, each 'used' or 'dropped' as decided
    afresh), or None: the probes must be the ones it was decided on, and no
    probe of a knot may be dropped here for its own root."""
    carried = {q for b in layout['bins'] for q in b} | set(layout['dropped'])
    now = set(probes)
    if carried != now:
        return (f'the probes are not the ones it was decided on (new '
                f'{sorted(now - carried)}, gone {sorted(carried - now)})')
    bad = {q: probes[q]['dropped'] for b in layout['bins'] for q in b
           if str(probes[q].get('dropped', '')).startswith(OWN_ROOT_DROPS)}
    if bad:
        return 'probe(s) of a knot no longer a quasiparticle here: ' + '; '.join(
            f'{q}: {why}' for q, why in sorted(bad.items()))
    return None


def keep_structure(layout, probes):
    """The carried `layout`'s bins, each probe's verdict set to the one it
    carries (`structure_lost` found it holds): a probe of a knot used, a
    dropped probe dropped for its carried reason."""
    inside = {q for b in layout['bins'] for q in b}
    for p, rec in probes.items():
        rec.pop('used', None)
        rec.pop('dropped', None)
        if p in inside:
            rec['used'] = True
        else:
            rec['dropped'] = layout['dropped'][p]
    return tuple(tuple(int(q) for q in b) for b in layout['bins'])


def refuse_gap_crossing(curve, eps, edge_qp):
    """Raise `CurveCrossesGap` if `curve` puts a member's quasiparticle
    energy eps_p + Delta(eps_p) past `edge_qp` (Hartree), the window edge's
    own: below it on the virtual side, above it on the occupied side.

    Members lie beyond the edge, so this needs the curve to fall faster than
    the eigenvalues rise (dDelta/deps < -1 over the stretch from the edge):
    a curve that reorders the levels it continues is wrong by construction,
    and the BSE would read a pair energy across the gap.
    """
    members = np.asarray(curve.members, int)
    if not members.size:
        return
    e = np.asarray(eps, float)[members]
    delta, _ = curve(e)
    qp = e + delta
    sign = 1.0 if curve.side == 'virtual' else -1.0
    past = np.flatnonzero(sign * (qp - float(edge_qp)) < 0.0)
    if past.size:
        k = past[np.argmin(sign * qp[past])]
        p = int(members[k])
        word = 'below' if curve.side == 'virtual' else 'above'
        knots = [(round(x * HARTREE_TO_EV, 3), round(y * HARTREE_TO_EV, 3))
                 for x, y in curve.knots]
        raise CurveCrossesGap(
            f'the {curve.side} outside curve puts {past.size} member(s) '
            f'{word} the window edge orbital {int(curve.anchor)} '
            f'({float(edge_qp) * HARTREE_TO_EV:.3f} eV): orbital {p} at '
            f'eps {float(e[k]) * HARTREE_TO_EV:.3f} eV reads Delta '
            f'{float(delta[k]) * HARTREE_TO_EV:.3f} eV, quasiparticle '
            f'{float(qp[k]) * HARTREE_TO_EV:.3f} eV. A curve that reorders the '
            f'levels it continues is wrong by construction. Knots (eps, '
            f'Delta) eV: {knots}')
