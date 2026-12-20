"""Gates for `outside_scissor='curve'`: the frozen Delta(eps) beyond the window.

The frozen scissor with the default `outside_scissor='tiers'` lends every
orbital beyond the explicit window the correction of the explicit orbital
nearest in energy, a constant. 'curve' gives each of them Delta(eps_p) of a
frozen `OutsideCurve` per side, placed at the reference geometry on
the analytic continuation of every orbital and anchored on the window edge's
root; it reads
the orbital's current eigenvalue, so the force carries dDelta/deps.

Water/cc-pVDZ, the record's RHF, the default window (3-6): the occupied curve
runs from +0.98 eV at the edge to +7.7 eV on O 1s, the virtual one from
-0.32 eV at the edge to -3 eV, where the tiers lend +0.98 and -0.32 eV.

The curve is a natural cubic spline, C2 at every knot and beyond them: at
the reference geometry a one-member bin puts a knot on that member's
eigenvalue, where a C1 interpolant's curvature jump made the surface itself
C1 (a central difference O(h) there, the production walk gate's miss).
"""
import copy
import pathlib
import warnings

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.Base.numerics.constants import (HARTREE_TO_EV, OUTSIDE_CURVE_CORE_HA,
                                         OUTSIDE_CURVE_GAP_EV,
                                         OUTSIDE_CURVE_OVERSHOOT_EV,
                                         OUTSIDE_CURVE_TAIL_EV)
from src.Base.numerical_flags import collecting
from src.SingleReference.GW import qp_states
from src.SingleReference.GW.qp_states import (CurveCrossesGap, CurveOvershoots,
                                              OutsideCurve, curve_sides,
                                              fit_outside_curve)
from src.gradients.gwbse import qp_set
from src.gradients.evaluation import GeometryCache
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.diagnostics import qp_bookkeeping

from test_outside_scissor import (FD_STEP, FD_TOL, RECORD, at_coords,
                                  molecule, scf_factory)
from tests.isdf_test_grid import g1_numerics
from tests.pins import assert_same

#: The record's displaced water, where the force is differenced.
DISPLACED = RECORD['surfaces']['water']['ExcitedStateChain[singlet]'][
    'geometries']['R0+0.05x_atom0']['atom_coords_bohr']


@pytest.fixture(scope='module')
def water():
    """The record's water, with the mean field every chain below reads."""
    mol = molecule('water')
    return mol, scf_factory(mol)


@pytest.fixture(scope='module')
def curved(water):
    """A curve chain evaluated once at the reference geometry."""
    mol, mf = water
    chain = ExcitedStateChain(
        mol, scf_factory, mf=mf,
        numerics=g1_numerics(mol, Numerics(qp={'outside_scissor': 'curve'})))
    shared, solution = chain.follower.forward(mol, mf)
    return chain, solution, shared


# ------------------------------------------------------------- the curve alone
def test_the_curve_starts_on_the_anchor_and_holds_past_its_knots():
    """Delta(eps_edge) is the edge's own correction; beyond the knots the
    curve is the bounded tail y_end + s_end L tanh(u / L): value and slope
    continuous at the outermost knots (the curvature in
    test_the_curve_is_c2_at_every_knot), the slope decaying to zero and the
    value within |s_end| L of the end knot's."""
    eps = np.array([-20.0, -10.0, -5.0, -1.0, 0.5, 2.0, 4.0, 8.0])
    ac = {5: 0.1, 6: 0.3, 7: 0.2}
    z = {5: 0.9, 6: 0.8, 7: 0.95}
    curve = fit_outside_curve(eps, 'virtual', 4, -0.05, (5, 6, 7), ac, z)
    assert curve.knots[0] == (0.5, -0.05)
    assert [k[0] for k in curve.knots] == sorted(k[0] for k in curve.knots)
    delta, slope = curve(np.array([0.5, 8.0]))
    assert delta[0] == -0.05 and delta[1] == pytest.approx(0.2)
    f = lambda e: curve(np.array([e]))[0][0]
    h = 1e-7
    for e in (0.5, 8.0):
        d = curve(np.array([e]))[1][0]
        assert (f(e + h) - f(e - h)) / (2 * h) == pytest.approx(
            d, rel=1e-5, abs=1e-9)
    length = OUTSIDE_CURVE_TAIL_EV / HARTREE_TO_EV
    for end, out in ((0.5, -1.0), (8.0, 1.0)):
        y_end, s_end = f(end), curve(np.array([end]))[1][0]
        far = end + out * np.array([1.0, 10.0, 1000.0])
        delta, slope = curve(far)
        assert np.all(np.abs(delta - y_end) <= abs(s_end) * length * (1 + 1e-12))
        assert delta[-1] == pytest.approx(y_end + out * s_end * length,
                                          rel=1e-12, abs=1e-15)
        assert abs(slope[-1]) < 1e-12 * max(abs(s_end), 1.0)


#: Knots (eps, Delta) eV of the virtual curve that crossed the gap with the
#: linear tail: benzene-TCNE gas, cc-pVTZ, PBE0, DF mean field, G0W0 D,
#: admitted set, SOP, as the run logged them; window edge orbital 53 at quasiparticle
#: energy -3.102 eV. The last pair, one probe each, ends on slope -2.9.
BENZENE_TCNE_KNOTS_EV = (
    (-4.818, 1.716), (-1.108, 1.83), (-0.322, 1.874), (1.396, 1.448),
    (2.839, 1.391), (4.087, 1.166), (5.896, 1.604), (7.046, 1.603),
    (8.744, 1.566), (9.413, 1.515), (10.743, 1.559), (11.993, 1.649),
    (13.279, 1.637), (14.566, 1.646), (15.62, 1.757), (16.581, 1.634),
    (17.984, 1.941), (19.406, 1.896), (20.494, 1.967), (21.598, 1.937),
    (22.771, 1.955), (24.048, 2.08), (25.814, 2.073), (26.935, 2.031),
    (28.107, 1.984), (29.48, 2.082), (30.659, 2.322), (31.902, 2.212),
    (33.143, 2.589), (34.281, 2.233), (35.181, 2.4), (36.902, 2.732),
    (38.206, 2.547), (41.165, 2.527), (42.117, 2.638), (44.777, 2.82),
    (50.424, 2.899), (54.379, 3.663), (56.231, 3.842), (57.839, 3.916),
    (60.021, 3.417), (62.451, 4.226), (64.636, 3.919), (65.501, 4.79),
    (67.91, 4.082), (71.135, 4.967), (73.34, 4.972), (75.004, 4.961),
    (76.68, 4.98), (77.917, 5.274), (79.224, 5.262), (80.283, 5.206),
    (81.493, 4.925), (83.491, 5.266), (85.559, 5.051), (86.953, 4.977),
    (89.924, 5.154), (92.474, 5.191), (97.474, 5.366), (104.098, 5.453),
    (106.708, 5.265), (107.874, 6.175), (111.364, 5.161), (113.721, 5.232),
    (121.033, 5.493), (122.925, 4.035), (123.54, 2.229))


def test_one_noisy_end_pair_does_not_carry_past_the_knots():
    """The benzene-TCNE curve: its members past 123.54 eV read the bounded
    tail, within |s_end| L of the end knot's 2.229 eV (-0.97 eV at 430.583
    eV), and the curve is not refused.

    FAILS on the linear tail it replaces: the end slope -3.2 carried to
    orbital 563 (eps 430.583 eV) read Delta -981.026 eV, quasiparticle
    -550.443 eV, and CurveCrossesGap refused the run."""
    knots = tuple((e / HARTREE_TO_EV, d / HARTREE_TO_EV)
                  for e, d in BENZENE_TCNE_KNOTS_EV)
    past = np.array([124.0, 150.0, 250.0, 350.0, 430.583]) / HARTREE_TO_EV
    eps = np.concatenate([[knots[0][0]], past])
    members = tuple(range(1, len(eps)))
    curve = OutsideCurve('virtual', members, 0, knots)
    x, y, fit = curve._spline()
    s_end = float(fit.derivative()(x[-1]))
    # the end pair's secant is -2.94, the natural spline's end slope -3.20
    assert (y[-1] - y[-2]) / (x[-1] - x[-2]) == pytest.approx(-2.94, abs=0.01)
    assert s_end == pytest.approx(-3.20, abs=0.01)
    # the knots are the run's, rounded to meV as logged: its linear tail
    # reads -981.4 eV here against the logged -981.026 eV
    linear = y[-1] + s_end * (past[-1] - x[-1])
    assert linear * HARTREE_TO_EV == pytest.approx(-981.026, abs=0.5)
    edge_qp = -3.102 / HARTREE_TO_EV
    qp_states.refuse_gap_crossing(curve, eps, edge_qp)
    delta, slope = curve(past)
    length = OUTSIDE_CURVE_TAIL_EV / HARTREE_TO_EV
    assert np.all(np.abs(delta - y[-1]) <= abs(s_end) * length * (1 + 1e-12))
    assert delta[-1] * HARTREE_TO_EV == pytest.approx(
        (y[-1] + s_end * length) * HARTREE_TO_EV, abs=1e-9)
    assert abs(slope[-1]) < 1e-12


def test_the_curve_is_c2_at_every_knot():
    """The one-sided second differences meet at every knot and at both ends,
    where the curve continues as its bounded tail, whose curvature rises from
    zero as -2 s_end u / L^2: h = 1e-6 Ha resolves it (1e-4 reads a jump of
    O(h / L^2)).

    FAILS on the PCHIP interpolant the curve had: its curvature jumps at the
    inner knots by about its own size (-1.87 vs -0.85, 0.90 vs 4.16 here).
    """
    curve = OutsideCurve('virtual', (1, 2, 3), 0,
                         ((0.0, 0.0), (0.1, 0.01), (0.2, 0.012), (0.3, 0.03)))
    h = 1e-6
    f = lambda e: curve(np.array([e]))[0][0]
    scale = 0.0
    jumps = []
    for k, _ in curve.knots:
        left = (f(k) - 2 * f(k - h) + f(k - 2 * h)) / h ** 2
        right = (f(k + 2 * h) - 2 * f(k + h) + f(k)) / h ** 2
        scale = max(scale, abs(left), abs(right))
        jumps.append(abs(right - left))
    assert max(jumps) < 1e-2 * scale, jumps


def test_a_curve_that_overshoots_at_a_member_is_kept_warned_and_recorded(
        monkeypatch):
    """A spline swinging past its two bracketing knots by more than
    OUTSIDE_CURVE_OVERSHOOT_EV at a member's eigenvalue is kept as fitted,
    warned about (CurveOvershoots) and flagged 'outside_curve_overshoot': a
    C2 interpolant gives up the no-overshoot of a shape-preserving one. The
    curve's record says where it peaks: the overshoot, the member, how far
    past the window edge, and the slope there. Orbitals 2 and 6 are members
    between knots, where the spline reads 3.75 and 5.81 Ha past knots of 2
    and 0 Ha; 6 is the peak. The swing is upward: one that took a member
    below the window edge would be refused (`refuse_gap_crossing`). Its knots
    alternate by 2 Ha, which the outlier test would drop: off here."""
    monkeypatch.setattr(qp_states, 'OUTSIDE_CURVE_OUTLIER_EV', np.inf)
    eps = np.array([-1.0, 0.0, 0.5, 1.0, 1.2, 1.4, 2.0, 3.0])
    ac = {3: 2.0, 4: 0.0, 5: 2.0, 7: 0.0}
    z = {p: 0.9 for p in ac}
    members = (2, 3, 4, 5, 6, 7)
    flags = []
    with collecting(flags), pytest.warns(CurveOvershoots,
                                         match='overshoots its knot values'):
        curve = fit_outside_curve(eps, 'virtual', 1, 0.0, members, ac, z,
                                  bin_ev=0.1 * HARTREE_TO_EV)
    assert [f['flag'] for f in flags] == ['outside_curve_overshoot']
    # the curve is the one fitted: its knots and values are unchanged
    plain = OutsideCurve('virtual', members, 1, curve.knots)
    e = np.linspace(-1.0, 4.0, 41)
    assert np.array_equal(curve(e)[0], plain(e)[0])
    over = curve.excursions(eps[list(members)])
    peak = curve.as_record()['overshoot']
    assert peak['orbital'] == 6
    assert peak['overshoot_eV'] == pytest.approx(over.max() * HARTREE_TO_EV)
    assert peak['overshoot_eV'] > 3.0 * HARTREE_TO_EV
    assert peak['beyond_edge_eV'] == pytest.approx(2.0 * HARTREE_TO_EV)
    assert peak['slope'] == pytest.approx(float(curve(eps[[6]])[1][0]))
    assert '6' in flags[0]['message']
    # with no member in the swing the same knots carry no warning
    flags = []
    with collecting(flags):
        curve = fit_outside_curve(eps, 'virtual', 1, 0.0, (3, 4, 5, 7), ac,
                                  z, bin_ev=0.1 * HARTREE_TO_EV)
    assert flags == []
    assert curve.overshoot(eps[[3, 4, 5, 7]]) < 1e-12   # on its knots
    assert curve.as_record()['overshoot']['overshoot_eV'] < 1e-9


def test_an_overshoot_below_the_bar_is_recorded_without_a_warning():
    """An excursion under OUTSIDE_CURVE_OVERSHOOT_EV is in the curve's
    record and raises no flag; a curve with no member between knots
    records none."""
    eps = np.array([-1.0, 0.0, 0.5, 1.0, 1.2, 1.4, 2.0, 3.0])
    ac = {3: 0.0, 4: 0.005, 5: 0.0, 7: 0.005}
    z = {p: 0.9 for p in ac}
    flags = []
    with collecting(flags):
        curve = fit_outside_curve(eps, 'virtual', 1, 0.0,
                                  (2, 3, 4, 5, 6, 7), ac, z,
                                  bin_ev=0.1 * HARTREE_TO_EV)
    assert flags == []
    peak = curve.peak
    assert 0.0 < peak['overshoot_eV'] < OUTSIDE_CURVE_OVERSHOOT_EV
    assert peak['orbital'] in (2, 6)
    lone = fit_outside_curve(eps, 'virtual', 1, 0.0, (2,), {2: 0.3},
                             {2: 0.9}, bin_ev=2.0 * HARTREE_TO_EV)
    assert lone.as_record()['overshoot'] == {}


def test_a_probe_the_continuation_cannot_judge_is_dropped():
    """A failed continuation, a Z outside (0, 1] and a probe in the edge's
    own bin place no knot, and the record says why."""
    eps = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 3.01])
    ac = {2: np.nan, 3: 0.4, 4: 0.5, 5: 0.7}
    z = {2: 0.9, 3: 1.04, 4: 0.9, 5: 0.9}
    curve = fit_outside_curve(eps, 'virtual', 1, 0.0, (2, 3, 4, 5), ac, z)
    assert 'continuation failed' in curve.probes[2]['dropped']
    assert 'outside (0, 1]' in curve.probes[3]['dropped']
    assert curve.probes[4]['used'] and curve.probes[5]['used']
    # 4 and 5 share a bin: one knot at their mean eps, their median shift
    assert curve.knots[0] == (0.0, 0.0) and len(curve.knots) == 2
    assert curve.knots[1] == pytest.approx((3.005, 0.6))
    near = fit_outside_curve(eps, 'virtual', 1, 0.0, (2,), {2: 0.3},
                             {2: 0.9}, bin_ev=2.0 * HARTREE_TO_EV)
    assert near.probes[2]['dropped'] == 'within the window edge bin'
    assert near.knots == ((0.0, 0.0),)
    flat, slope = near(np.array([-3.0, 5.0]))
    assert np.all(flat == 0.0) and np.all(slope == 0.0)


#: The virtual curve's probes of thiophosgene/def2-TZVPP (BHLYP, ISDF, T1
#: walk) at R0 ('r0') and at the T1 minimum where the walk refreezes
#: ('refreeze'): eigenvalues, anchor and its shift, members, every probe's
#: AC correction and Z (NaN for none), and the knots fitted before satellite
#: probes were dropped.
PROBES = pathlib.Path(__file__).resolve().parent / 'data' / \
    'thiophosgene_outside_curve_probes.npz'


def _thiophosgene_curve(tag):
    with np.load(PROBES) as d:
        c = {k[len(tag) + 1:]: d[k] for k in d.files if k.startswith(tag + '_')}
    probes = [int(p) for p in c['probes']]
    ac = {p: (None if np.isnan(a) else float(a))
          for p, a in zip(probes, c['ac'])}
    z = {p: (None if np.isnan(v) else float(v)) for p, v in zip(probes, c['z'])}
    curve = fit_outside_curve(c['eps'], 'virtual', int(c['anchor']),
                              float(c['anchor_shift']),
                              tuple(int(p) for p in c['members']), ac, z,
                              core=OUTSIDE_CURVE_CORE_HA)
    return c, curve


def test_a_satellite_probe_is_no_knot():
    """At the T1 minimum probe 107 (eps 64.4 eV) continues to a root of Z
    0.104 at +36.3 eV: a satellite, alone in its bin. Dropped below
    QP_WINDOW_Z_MIN and counted in the curve's record, the curve stays within
    1 eV of its knots and every member above the window edge. Kept (the
    floor at 0), the spline swings 210 eV below its knots at
    orbital 128 and the curve is refused; unrefused it would reach the BSE as
    min eig(A-B) = -3.48 Ha."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', CurveOvershoots)
        c, curve = _thiophosgene_curve('refreeze')
    assert curve.probes[107]['dropped'].startswith('a satellite')
    assert curve.as_record()['n_satellite_probes'] == 1
    assert curve.peak['overshoot_eV'] < 1.0
    e = c['eps'][c['members']]
    assert np.all(e + curve(e)[0] > c['eps'][int(c['anchor'])]
                  + float(c['anchor_shift']))


def test_a_curve_built_on_a_satellite_is_refused(monkeypatch):
    """The same probes with the satellite kept: its knot is 'an outlier' to
    its neighbours and dropped there; with that test and the gap split off
    as well (one spline through every knot), refused, naming orbital 128."""
    monkeypatch.setattr(qp_states, 'QP_WINDOW_Z_MIN', 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, curve = _thiophosgene_curve('refreeze')
    assert curve.probes[107]['dropped'].startswith('an outlier knot')
    monkeypatch.setattr(qp_states, 'OUTSIDE_CURVE_OUTLIER_EV', np.inf)
    monkeypatch.setattr(qp_states, 'OUTSIDE_CURVE_GAP_EV', np.inf)
    with warnings.catch_warnings(), \
            pytest.raises(CurveCrossesGap, match='orbital 128 at eps 112.45'):
        warnings.simplefilter('ignore', CurveOvershoots)
        _thiophosgene_curve('refreeze')


def test_a_curve_without_satellite_probes_keeps_its_knots():
    """At R0 no used probe is a satellite (the weakest has Z 0.512): the
    knots are the ones fitted before the floor, bit for bit."""
    c, curve = _thiophosgene_curve('r0')
    assert curve.knots == tuple(tuple(float(x) for x in k) for k in c['knots'])
    assert curve.as_record()['n_satellite_probes'] == 0


@pytest.mark.parametrize('side, knots, ok', [
    ('virtual', ((0.0, 0.0), (1.0, -1.2)), ((0.0, 0.0), (1.0, -0.8))),
    ('occupied', ((-1.0, 1.2), (0.0, 0.0)), ((-1.0, 0.8), (0.0, 0.0)))])
def test_a_curve_across_the_window_edge_is_refused(side, knots, ok):
    """A member whose quasiparticle energy the curve puts past the window
    edge's (below it on the virtual side, above it on the occupied side) is
    refused; the same member short of the edge is not."""
    member, anchor = (2, 1) if side == 'virtual' else (0, 1)
    eps = np.array([-1.0, 0.0, 1.0])
    with pytest.raises(CurveCrossesGap, match=f'orbital {member} '):
        qp_states.refuse_gap_crossing(
            OutsideCurve(side, (member,), anchor, knots), eps, 0.0)
    qp_states.refuse_gap_crossing(OutsideCurve(side, (member,), anchor, ok),
                                  eps, 0.0)


def test_the_sides():
    """Members lie beyond the outermost explicit orbital of their side."""
    eps = np.arange(10, dtype=float)
    sides = curve_sides(eps, 4, explicit=(2, 3, 5), outside=(0, 1, 4, 6, 7,
                                                             8, 9))
    assert sides['occupied'] == (2, (0, 1))
    assert sides['virtual'] == (5, (6, 7, 8, 9))


# ------------------------------------------------------------- on the chain
def test_the_curve_carries_the_members_and_meets_the_edge(water, curved):
    """eps^QP = eps + Delta(eps) on every member, the explicit roots as the
    tiers have them, and Delta(eps_edge) equal to the edge's own correction:
    the window boundary has no jump."""
    mol, mf = water
    chain, _, shared = curved
    tiers = ExcitedStateChain(mol, scf_factory, mf=mf, numerics=g1_numerics(mol))
    shared_t = tiers.follower.forward(mol, mf)[0]
    eps, eps_qp, eps_qp_t = shared.eps, shared.eps_qp, shared_t.eps_qp
    explicit = [int(p) for p in chain.resolved.qp_set]
    # two chains solve the explicit roots apart: to a few ulp, not bitwise
    assert_same(eps_qp[explicit], eps_qp_t[explicit], quantity='energy',
                label='explicit roots')
    assert set(chain.resolved.outside_curve) == {'occupied', 'virtual'}
    on_curve = set()
    for curve in chain.resolved.outside_curve.values():
        idx = np.asarray(curve.members, int)
        on_curve |= set(curve.members)
        assert np.array_equal(eps_qp[idx], eps[idx] + curve(eps[idx])[0])
        edge = curve.anchor
        assert curve(eps[[edge]])[0][0] == pytest.approx(
            eps_qp[edge] - eps[edge], rel=0.0, abs=1e-15)
    assert not on_curve & set(chain.resolved.outside_shift)
    assert on_curve | set(chain.resolved.outside_shift) | set(explicit) == set(
        range(len(eps)))


def test_tiers_place_no_curve_and_solve_no_continuation(water, monkeypatch):
    """The default never calls the continuation and keeps every outside
    orbital on a tier: the pinned gates of tests/test_outside_scissor.py
    hold its numbers bitwise."""
    mol, mf = water

    def refuse(*args, **kwargs):
        raise AssertionError('tiers solved a continuation')

    monkeypatch.setattr(qp_set, 'ac_quasiparticle_shifts', refuse)
    chain = ExcitedStateChain(mol, scf_factory, mf=mf, numerics=g1_numerics(mol))
    assert chain.outside_scissor == 'tiers'
    chain.excitation(mol, mf)
    assert chain.resolved.outside_curve == {}
    assert chain.conventions.curve_record() is None
    assert 'outside_scissor' not in chain.conventions.outside_record()


def test_the_curve_is_frozen_and_its_force_follows_the_energy(water, curved):
    """The knots do not move with the geometry, and dE/dR at a displaced
    geometry is the finite difference of E on that frozen curve."""
    mol, _ = water
    chain, _, _ = curved
    knots = {s: c.knots for s, c in chain.resolved.outside_curve.items()}
    moved = at_coords(mol, DISPLACED)
    grad, _, diags = chain.total_gradient(moved)
    assert {s: c.knots for s, c in chain.resolved.outside_curve.items()} == knots
    assert diags['outside_scissor'] == 'curve'
    worst = 0.0
    for ia in range(mol.natm):
        for x in range(3):
            v = []
            for k in (-2, -1, 1, 2):
                step = np.zeros((mol.natm, 3))
                step[ia, x] = k * FD_STEP
                m = moved.copy()
                m.set_geom_(moved.atom_coords() + step, unit='Bohr')
                m.build(False, False)
                v.append(chain.energy(m)[0])
            fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * FD_STEP)
            worst = max(worst, abs(fd - grad[ia, x]))
    assert worst / np.abs(grad).max() < FD_TOL
    assert {s: c.knots for s, c in chain.resolved.outside_curve.items()} == knots


def test_the_slope_term_is_what_the_force_needs(water, curved):
    """Without dDelta/deps on the members' seeds the force misses a term the
    finite difference sees: on water the slope's part is 3.3e-5 of the force,
    against 3.5e-8 for the whole force's finite-difference residual."""
    mol, _ = water
    chain, _, _ = curved
    moved = at_coords(mol, DISPLACED)
    grad = chain.total_gradient(moved)[0]
    flat = copy.copy(chain)
    # another surface: its own evaluations, not the chain's cached force
    flat.evaluations = GeometryCache()
    full = flat.quasiparticles.curve_at
    flat.quasiparticles.curve_at = lambda eps: [(i, d, 0.0 * s) for i, d, s in full(eps)]
    missing = np.abs(grad - flat.total_gradient(moved)[0]).max()
    assert missing / np.abs(grad).max() > 10 * FD_TOL


def test_refreeze_rebuilds_the_curve(water, curved):
    """A refrozen chain places its own curve at the new geometry and records
    the knots it replaced."""
    mol, _ = water
    chain, _, _ = curved
    fresh = chain.refreeze(at_coords(mol, DISPLACED))
    assert fresh.outside_scissor == 'curve'
    assert fresh.resolved.outside_curve == {}
    fresh.excitation()
    for side, curve in fresh.resolved.outside_curve.items():
        assert curve.knots != chain.resolved.outside_curve[side].knots
    record = fresh.conventions.curve_record()
    assert set(record['knots_before_eV']) == set(chain.resolved.outside_curve)


def test_the_record_names_the_mode_and_the_curve(water, curved):
    """qp_bookkeeping carries the mode, the knots and every probe."""
    mol, _ = water
    chain, _, _ = curved
    book = qp_bookkeeping(chain, mol)
    assert book['outside_scissor'] == 'curve'
    curves = book['scissor_curve']['curves']
    assert set(curves) == {'occupied', 'virtual'}
    for side, rec in curves.items():
        assert rec['knots_eV'][0][1] == pytest.approx(
            chain.resolved.outside_curve[side].knots[0][1] * HARTREE_TO_EV)
        assert set(rec['probes']) <= set(rec['members'])


def test_the_orbital_mode_is_retired(water):
    """outside_scissor='orbital' (each member's own continuation correction
    frozen as a number) is retired: the curve and the tiers remain."""
    mol, mf = water
    with pytest.raises(ValueError, match="'orbital' not in"):
        ExcitedStateChain(
            mol, scf_factory, mf=mf,
            numerics=g1_numerics(mol, Numerics(qp={'outside_scissor': 'orbital'})))


def test_an_unknown_curve_mode_is_refused(water):
    """A shape of the frozen scissor that is not one of the modes."""
    mol, mf = water
    with pytest.raises(ValueError, match='not in'):
        ExcitedStateChain(
            mol, scf_factory, mf=mf,
            numerics=g1_numerics(mol, Numerics(qp={'outside_scissor': 'spline'})))


def test_an_unused_curve_class_is_a_constant():
    """A side whose every probe was dropped keeps the edge's shift: tiers."""
    curve = OutsideCurve('occupied', (0,), 1, ((-1.0, 0.25),))
    delta, slope = curve(np.array([-3.0, -2.0]))
    assert np.all(delta == 0.25) and np.all(slope == 0.0)


def test_a_core_level_is_no_knot():
    """A probe below curve_core is dropped as a core level; the core member
    still carries the curve, read on the bounded tail past the valence
    knots."""
    eps = np.array([-10.0, -1.0, -0.8, -0.6, -0.4])
    ac = {0: -0.9, 1: -0.05, 2: -0.04, 3: -0.03}
    z = {p: 0.9 for p in ac}
    curve = fit_outside_curve(eps, 'occupied', 4, -0.02, (0, 1, 2, 3), ac, z,
                              core=-2.0)
    assert curve.probes[0]['dropped'].startswith('core level')
    assert min(k[0] for k in curve.knots) > -2.0
    every = fit_outside_curve(eps, 'occupied', 4, -0.02, (0, 1, 2, 3), ac, z)
    assert min(k[0] for k in every.knots) == pytest.approx(-10.0)


def test_the_curve_takes_the_core_cut_unless_told_otherwise():
    """Omitted, curve_core is OUTSIDE_CURVE_CORE_HA with the curve and None
    with the tiers; None or 'none' keeps every probe; a value is kept."""
    assert Numerics(qp={'outside_scissor': 'curve'}).qp.curve_core == OUTSIDE_CURVE_CORE_HA
    assert Numerics(qp={'outside_scissor': 'tiers'}).qp.curve_core is None
    assert Numerics().qp.curve_core is None
    for none in (None, 'none', 'None'):
        assert Numerics(qp={'outside_scissor': 'curve',
                            'curve_core': none}).qp.curve_core is None
    assert Numerics(qp={'outside_scissor': 'curve',
                        'curve_core': -3.0}).qp.curve_core == -3.0
    with pytest.raises(ValueError, match='curve_core'):
        Numerics(qp={'outside_scissor': 'curve', 'curve_core': 'core'})


#: An occupied curve whose core probes swung it across the gap: (eps, Delta)
#: eV of its probes, the window edge last (its own shift), PNA/water at
#: cc-pVTZ, BSE@G0W0@PBE0. The two C 1s probes 1.1 eV apart read corrections
#: 15.6 eV apart, one of them a continuation's bad root, and the N 1s probe
#: between them and O 1s has Z outside (0, 1], so no knot holds the spline
#: there: it read Delta +638 eV at N 1s, a quasiparticle above the edge.
CORE_SWING = ((-523.906, -25.0), (-391.443, None), (-279.789, -10.828),
              (-278.675, -26.4), (-34.551, -1.477), (-29.813, -1.523),
              (-25.781, -1.352), (-24.41, -1.186), (-21.707, -1.409),
              (-17.68, -2.206), (-16.338, -1.275), (-14.567, -1.616),
              (-12.486, -1.895), (-11.542, -1.572), (-9.94, -2.071))


def test_core_probes_cannot_swing_the_curve_across_the_gap(monkeypatch):
    """With every probe a knot, one spline across the knotless 245 eV
    between the core and the valence puts N 1s above the window edge and is
    refused, and the gap split alone keeps it below; with the core cut (the
    default with the curve) no core level is a knot and every member stays
    below the edge."""
    eps = np.array([e for e, _ in CORE_SWING]) / HARTREE_TO_EV
    anchor = len(eps) - 1
    shift = CORE_SWING[anchor][1] / HARTREE_TO_EV
    members = tuple(range(anchor))
    ac = {p: (0.0 if d is None else d / HARTREE_TO_EV)
          for p, (_, d) in enumerate(CORE_SWING[:anchor])}
    z = {p: (1.5 if d is None else 0.8)
         for p, (_, d) in enumerate(CORE_SWING[:anchor])}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        split = fit_outside_curve(eps, 'occupied', anchor, shift, members,
                                  ac, z)
    assert len(split.clusters()) > 1
    monkeypatch.setattr(qp_states, 'OUTSIDE_CURVE_GAP_EV', np.inf)
    monkeypatch.setattr(qp_states, 'OUTSIDE_CURVE_OUTLIER_EV', np.inf)
    with pytest.raises(CurveCrossesGap):
        fit_outside_curve(eps, 'occupied', anchor, shift, members, ac, z)
    monkeypatch.undo()
    core = Numerics(qp={'outside_scissor': 'curve'}).qp.curve_core
    curve = fit_outside_curve(eps, 'occupied', anchor, shift, members, ac, z,
                              core=core)
    assert min(k[0] for k in curve.knots) > core
    delta, _ = curve(eps[list(members)])
    assert np.all(eps[list(members)] + delta < eps[anchor] + shift)


# ------------------------------------------------- gaps and outlier knots
#: The virtual curve of aniline/def2-TZVPP (LRC-wPBEh, dRPA, ISDF-K, BSE-TDA)
#: refitted at a convention refreeze of its S1 walk, (eps, Delta) eV as the
#: refusal logged them: the anchor first, a one-probe knot at 150.047 eV
#: reading +21.435 eV between 5.220 and 6.229 eV, and no knot between 156.093
#: and 621.379 eV, where orbital 307 sits at 189.163 eV.
ANILINE_KNOTS_EV = ((9.321, 0.056), (10.83, 0.219), (11.842, 0.306),
    (13.021, 0.332), (14.167, 0.327), (15.581, 0.398), (16.67, 0.357),
    (17.404, 0.346), (19.471, 0.413), (20.354, 0.508), (21.539, 0.478),
    (22.696, 0.453), (24.061, 0.564), (25.138, 0.502), (26.35, 0.443),
    (28.114, 0.498), (29.021, 0.447), (30.111, 0.5), (31.735, 0.508),
    (33.533, 0.493), (34.574, 0.482), (36.059, 0.507), (37.746, 0.492),
    (38.942, 0.452), (39.854, 0.553), (41.047, 0.685), (42.499, 0.627),
    (43.848, 0.792), (46.087, 0.852), (47.152, 1.015), (48.609, 1.056),
    (49.93, 1.142), (51.899, 1.222), (53.795, 1.311), (55.219, 1.574),
    (56.562, 1.25), (58.092, 1.416), (59.13, 1.757), (63.138, 2.139),
    (64.914, 2.181), (68.556, 2.66), (74.083, 2.966), (75.964, 3.155),
    (76.603, 3.106), (79.016, 3.134), (81.744, 3.216), (84.654, 3.401),
    (87.848, 3.247), (88.388, 3.244), (91.341, 3.405), (92.631, 3.33),
    (94.614, 3.495), (95.523, 3.709), (97.649, 3.769), (100.674, 3.685),
    (102.049, 3.776), (103.714, 3.841), (104.974, 3.559), (106.29, 3.866),
    (107.394, 3.735), (108.357, 3.831), (109.969, 3.832), (111.326, 3.748),
    (113.416, 3.984), (115.678, 4.1), (116.489, 4.065), (117.731, 3.815),
    (118.944, 4.056), (119.918, 4.088), (122.977, 4.304), (128.09, 4.299),
    (133.924, 4.526), (143.523, 4.295), (145.225, 6.207), (147.188, 6.062),
    (148.421, 5.22), (150.047, 21.435), (156.093, 6.229), (621.379, 24.121),
    (630.483, 24.293), (631.629, 24.322), (632.832, 24.351),
    (655.014, 24.515), (898.113, 29.591))
ORBITAL_307_EV = 189.163


def aniline_knots():
    return tuple((e / HARTREE_TO_EV, d / HARTREE_TO_EV)
                 for e, d in ANILINE_KNOTS_EV)


def aniline_probes():
    """(eps, anchor shift, members, ac, z): one probe on each knot after the
    anchor's, Z 0.9, and orbital 307 as the last member."""
    knots = np.array(aniline_knots())
    eps = np.concatenate([knots[:, 0], [ORBITAL_307_EV / HARTREE_TO_EV]])
    ac = {p: float(knots[p, 1]) for p in range(1, len(knots))}
    return (eps, float(knots[0, 1]), tuple(range(1, len(eps))), ac,
            {p: 0.9 for p in ac})


def test_no_cubic_spans_a_gap_without_knots():
    """The 465 eV gap is spanned by the smoothstep between the bounded tails
    of its two clusters: every value in it lies between them, and orbital
    307 stays above the window edge.

    FAILS on one natural spline through every knot: orbital 307 read Delta
    -244.076 eV (quasiparticle -54.9 eV, below the window edge at 9.38 eV),
    the gap's lowest value -597 eV at 311 eV, and CurveCrossesGap refused the
    walk."""
    knots = aniline_knots()
    curve = OutsideCurve('virtual', (1,), 0, knots)
    x = np.array([k[0] for k in knots])
    # 156 -> 621 eV and 655 -> 898 eV: three clusters
    assert [x[i0] * HARTREE_TO_EV for i0, _ in curve.clusters()] \
        == pytest.approx([9.321, 621.379, 898.113])
    lo, hi = x[x < 160 / HARTREE_TO_EV].max(), x[x > 600 / HARTREE_TO_EV].min()
    assert (hi - lo) * HARTREE_TO_EV > OUTSIDE_CURVE_GAP_EV
    inside = np.linspace(lo, hi, 2001)[1:-1]
    delta = curve(inside)[0] * HARTREE_TO_EV
    # the tails leave 6.229 and 24.121 eV by at most |s_end| L
    _, s_lo = curve(np.array([lo]))
    _, s_hi = curve(np.array([hi]))
    reach = max(abs(s_lo[0]), abs(s_hi[0])) * OUTSIDE_CURVE_TAIL_EV
    assert delta.min() >= 6.229 - reach - 1e-9
    assert delta.max() <= 24.121 + reach + 1e-9
    eps = np.array([x[0], ORBITAL_307_EV / HARTREE_TO_EV])
    qp_states.refuse_gap_crossing(curve, eps, x[0] + knots[0][1])


def test_the_curve_is_c2_and_its_slope_exact_across_a_gap():
    """At both ends of a gap the one-sided second differences meet (h = 1e-6
    Ha, as at the knots), and inside it the returned slope is the central
    difference of the value."""
    curve = OutsideCurve('virtual', (1,), 0, (
        (0.0, 0.0), (0.04, 0.01), (0.08, 0.005), (0.12, 0.02),
        (4.0, 0.5), (4.05, 0.52), (4.1, 0.6)))
    assert len(curve.clusters()) == 2
    f = lambda e: curve(np.array([e]))[0][0]
    h = 1e-6
    for k in (0.12, 4.0):
        left = (f(k) - 2 * f(k - h) + f(k - 2 * h)) / h ** 2
        right = (f(k + 2 * h) - 2 * f(k + h) + f(k)) / h ** 2
        assert abs(right - left) < 1e-2 * max(abs(left), abs(right), 1.0)
    e = np.linspace(0.13, 3.99, 9)
    _, slope = curve(e)
    fd = (curve(e + 1e-6)[0] - curve(e - 1e-6)[0]) / 2e-6
    assert np.abs(slope - fd).max() < 1e-7


def test_a_curve_without_a_gap_is_one_spline_bit_for_bit(monkeypatch):
    """The benzene-TCNE knots lie within OUTSIDE_CURVE_GAP_EV of each other:
    one cluster, read by the one natural spline as before, bit for bit."""
    knots = tuple((e / HARTREE_TO_EV, d / HARTREE_TO_EV)
                  for e, d in BENZENE_TCNE_KNOTS_EV)
    curve = OutsideCurve('virtual', (1,), 0, knots)
    assert len(curve.clusters()) == 1
    monkeypatch.setattr(OutsideCurve, '_across_gaps', None)
    x, _, fit = curve._spline()
    e = np.linspace(x[0], x[-1], 50)
    assert np.array_equal(curve(e)[0], fit(e))


def test_an_outlier_knot_is_dropped_recorded_and_carried():
    """The one-probe knot at 150.047 eV, 16.0 eV off its neighbours' line, is
    dropped, flagged and recorded on its probe; orbital 307 then reads +6.80
    eV, and a refreeze loop's later pass keeps it dropped.

    FAILS on the curve without the outlier test: CurveCrossesGap."""
    eps, shift, members, ac, z = aniline_probes()
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        curve = fit_outside_curve(eps, 'virtual', 0, shift, members, ac, z)
    outlier = int(np.argmin(np.abs(eps - 150.047 / HARTREE_TO_EV)))
    assert curve.probes[outlier]['dropped'].startswith('an outlier knot')
    assert [p for p, r in curve.probes.items()
            if 'dropped' in r and r['dropped'].startswith('an outlier')] \
        == [outlier]
    assert 'outside_curve_outlier_dropped' in [f['flag'] for f in flags]
    delta = curve(eps[-1:])[0][0] * HARTREE_TO_EV
    assert delta == pytest.approx(6.796, abs=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        again = fit_outside_curve(eps, 'virtual', 0, shift, members, ac, z,
                                  layout=curve.structure(), npass=2)
    assert again.knots == curve.knots
    assert again.probes[outlier]['dropped'] == curve.probes[outlier]['dropped']
