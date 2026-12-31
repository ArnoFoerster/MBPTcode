"""The quasiparticle schemes on a self-energy continued from the imaginary
axis (`gradients.gwbse.qp_continued`, `QPNumerics.continued_points`).

Water, cc-pVDZ, PBE0 on a density-fitted mean field, the density-fitted
factor and the G1 separable factors.

  * the continued fraction through the values of a two-pole function returns
    that function, and its adjoint is the derivative on the values and on mu;
  * a weak pole planted beside the energy an element is read at is found and
    flagged, a weaker or a farther one is not; the levels and the elements of
    near-degenerate blocks are read so at every evaluation, of the set as it
    settles, which moves neither energy nor force, and a walk's step names
    the flag;
  * its time grid is sized at its own, tighter accuracy unless a size is
    given, and the sixteen values it fits are those of the largest tabulated
    grid within SAMPLE_BAR;
  * that accuracy is part of the settings' identity on this route and of no
    other route's;
  * the adjoints of the roots and of a mid-gap element (orbital energies and
    factors) are directional finite differences, on both factorizations;
  * 2 and 3 simulated ranks give the same roots as each other, and the roots
    and adjoints of one rank to rounding;
  * space-time GW builds the self-energy once an evaluation: each time point
    once for the energy and once in the reverse pass, for every scheme, the
    explicit set and all orbitals, the reference with the choice of its set
    included;
  * so does the reference that places the frozen curve outside a smaller set:
    its corrections are read off the same build, they are those of a sweep of
    their own at the same accuracy within CURVE_BAR, and the total force on
    that curve is the central difference;
  * the roots of every orbital read off the build are the same on 2 and 3
    simulated ranks, and near the gap those of one rank to rounding;
  * so are the curve they place, its knots the same bits on every rank and
    those of one rank within CURVE_BAR, and the energy on it, with one build
    over all ranks;
  * so are the forces of two excited states at one geometry together;
  * the total force of the three schemes, with the explicit set and with every
    orbital, is the central difference of the total energy;
  * so is the force of S1 in toluene in its own reaction field, for the
    diagonal scheme and the switched pairs; the off-diagonal window is
    refused there, and in a run's declaration, before any quasiparticle is
    solved;
  * a declared set with a member the pole model does not reach is solved,
    and its force is the central difference; two such members close to each
    other are coupled as in the set of every orbital; it keeps every member
    with `beyond_reach` 'outside' too, at the reference, after a refreeze and
    read back from its record, where an admitted set handed on with such a
    member loses it;
  * a surface read back from its record holds its grids and its energy, and
    a solvated surface rebuilt at a refreeze, in its loop or from the loop's
    checkpoint keeps its time points;
  * a single quasiparticle level and the analytic Hessian are refused, and so
    is the setting on `calc_qp_energy`, which does not read it.
"""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerical_flags import collecting
from src.Base.numerics import numerics as settings_module
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM,
                                         CONTINUED_TAU_TARGET,
                                         DEFAULT_TAU_TARGET, QP_SWITCH)
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.reaction_field import ContinuumField
from src.SingleReference.GW import imaginary_time as it
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.SingleReference.GW.sum_over_poles import compressible
from src.gradients.gwbse import (qp_continued, qp_elements, qp_factors,
                                 qp_set)
from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.gwbse.diagnostics import qp_bookkeeping
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_continued import (CONTINUED_Z_MAX,
                                              ContinuedElement, ContinuedGrid,
                                              flag_weak_poles, mid_gap_vector,
                                              weak_pole)
from src.gradients.gwbse.qp_elements import (ElementAdjoint,
                                             element_set_gradient)
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.surface import driven_chain
from src.photophysics.declaration import DeclarationRefused
from src.properties.optimize import walk_evaluate
from tests import test_gwbse_solvation_loop as solvated
from tests.adc_common import FD_STEP_SOLVATION, central
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.photophysics_cases import declaration
from tests.test_df_excited_state import factory
from tests.test_df_factorization import STEP, molecule
from tests.test_qp_zero_frequency import case, four_point, on_factor

POINTS = 16
#: Angstrom: a hydrogen bond along x, the O-O distance 2.9
WATER_DIMER = '''O 0 0 0; H 0.96 0 0; H -0.24 0.93 0;
                 O 2.9 0 0; H 3.2 0.45 0.79; H 3.2 0.45 -0.79'''
#: the dimer off its mirror plane: its near-degenerate pair couples
SKEWED_DIMER = '''O 0 0 0; H 0.96 0 0; H -0.24 0.93 0;
                  O 2.9 0 0; H 3.2 0.46 0.80; H 3.2 0.44 -0.78'''
RULE = Numerics().qp.ks_block
SCHEMES = {
    'diagonal': {'hamiltonian': False, 'switch': None},
    'switched': {'hamiltonian': True, 'switch': QP_SWITCH},
    'full': {'hamiltonian': True, 'switch': None, 'offdiagonal': True}}
SETS = {'explicit': 'admitted', 'every': 'all'}
#: Ha/Bohr: the continuation carries the rounding of its values into the
#: energy, so its differences are noisier than the pole model's
GRADIENT_BAR = 5e-6
#: Ha: the values the fraction goes through, against the largest grid
SAMPLE_BAR = 1e-8
#: Ha: the corrections outside the set, off the tape and from a sweep
CURVE_BAR = 1e-6


def test_the_continued_fraction_and_its_adjoint():
    omega = np.concatenate([[0.0], np.geomspace(0.05, 20.0, 6)])
    mu, w = -0.1, 0.21

    def exact(x):
        return 0.3 / (x - 1.4) + 0.2 / (x + 1.9)
    f = exact(1j * omega)
    element = ContinuedElement(omega, f, mu)
    assert abs(element.value(w) - exact(w - mu)) < 1e-10

    def value(values, at):
        e = ContinuedElement(omega, values, at)
        return 0.7 * e.value(w) + 0.4 * e.slope(w)
    # off the exact function, where no pole pair of the fraction cancels
    rng = np.random.default_rng(5)
    f = f * (1.0 + 1e-2 * rng.normal(size=len(f)))
    element = ContinuedElement(omega, f, mu)
    v = element.adjoint([(w, 0.7, 0.4)])
    n = len(omega)
    for k in range(1, n):
        for part, at in ((1.0, k), (1j, n + k)):
            step = np.zeros(n, complex)
            step[k] = part
            fd = four_point(lambda t: value(f + t * step, mu), 1e-6)
            assert abs(fd - v[at]) < 1e-5 * max(1.0, abs(v[at])), (k, part)
    fd = four_point(lambda t: value(f, mu + t), 1e-5)
    assert abs(fd - v[-1]) < 1e-6 * max(1.0, abs(v[-1]))


@pytest.mark.parametrize('distance,strength,seen', [
    (0.014 + 0.016j, 7e-7, True), (0.014 + 0.016j, 7e-8, False),
    (0.12 + 0.05j, 7e-5, False), (0.03 + 0.03j, 4e-4, False)])
def test_a_weak_pole_beside_the_energy_read(distance, strength, seen):
    """A pole planted beside w is found with its distance and strength; one
    ten times weaker, a stronger one at 0.13 Ha, or one of a satellite's
    strength is not named."""
    omega = np.concatenate([[0.0], np.geomspace(0.05, 20.0, POINTS)])
    mu, w = -0.17, -0.39

    def values(x):
        smooth = sum(a / (x - b) for a, b in (
            (0.02, 0.6), (0.03, 1.1), (0.05, 2.3), (0.02, -0.8), (0.06, -1.9)))
        return smooth + strength / (x - (w - mu + distance))
    element = ContinuedElement(omega, values(1j * omega), mu)
    place, residue = element.poles()
    x = 0.31
    assert abs(np.sum(residue / (x - place)) - element.at(x)[0]) < 1e-9
    found = weak_pole(element, w)
    assert (found is not None) is seen
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        named = flag_weak_poles([(3, 4, w, element)])
    assert [f['flag'] for f in flags] == ['qp_weak_pole'] * seen
    if seen:
        assert abs(found[0] - distance) < 1e-3
        assert abs(found[1] - strength) < 1e-2 * strength
        assert 'orbitals 3 and 4' in named[0]


def open_the_bars(monkeypatch):
    """Every pole of every element read counts as a weak one beside it."""
    monkeypatch.setattr(qp_continued, 'QP_WEAK_POLE_WEAK', np.inf)
    monkeypatch.setattr(qp_continued, 'QP_WEAK_POLE_REACH', np.inf)
    monkeypatch.setattr(qp_continued, 'QP_WEAK_POLE_SLOPE', 0.0)


def near_gap(nocc):
    return np.arange(nocc - 2, nocc + 2)


def solved(x, d, eps, nocc, grid, weights, seed, comm=None, block=None):
    """(value, eps_bar, x_bar, d_bar, roots) of sum w root + seed times the
    mid-gap element of the first two states."""
    states, out = near_gap(nocc), {}
    a, b = (int(p) for p in states[:2])
    pair = ElementAdjoint(a, b)
    pair.add(0, mid_gap_vector(len(grid.omega), seed))
    roots, e, xb, db = element_set_gradient(
        x, d, eps, nocc, states, weights, source=grid, rule=RULE,
        xc_correction=0.0, route_out=out, pairs=[(0, 1, pair)], comm=comm,
        rows_block=block)
    value = float(weights @ roots) + seed * float(out['tape'].middle[a, b])
    return value, e, xb, db, roots


WEIGHTS = np.array([0.3, -0.8, 1.1, 0.4])


def test_the_time_grid_has_its_own_accuracy():
    handle, d, eps, nocc, _ = case(WATER, 'df')
    asked = Numerics().quadrature

    def points(target):
        return it.minimax_points_for_gw(eps, nocc, target=target)[0]
    grid = ContinuedGrid.build(eps, nocc, asked, POINTS)
    assert len(grid.tau) == points(CONTINUED_TAU_TARGET) \
        > points(DEFAULT_TAU_TARGET)
    assert grid.fit_error <= CONTINUED_TAU_TARGET
    finer = 0.01 * CONTINUED_TAU_TARGET
    assert len(ContinuedGrid.build(eps, nocc, replace(
        asked, tau_target=finer), POINTS).tau) == points(finer)
    given = ContinuedGrid.build(eps, nocc, replace(asked, ntau_st=12), POINTS)
    assert len(given.tau) == 12 and given.fit_error is None

    def values(g):
        out = {}
        element_set_gradient(handle, d, eps, nocc, near_gap(nocc), WEIGHTS,
                             source=g, rule=RULE, xc_correction=0.0,
                             route_out=out)
        return out['tape'].block
    largest = values(ContinuedGrid.build(eps, nocc, replace(
        asked, ntau_st=34), POINTS))
    usual = values(ContinuedGrid.build(eps, nocc, replace(
        asked, ntau_st=points(DEFAULT_TAU_TARGET)), POINTS))
    off = np.abs(values(grid) - largest).max()
    print(f'\n{len(grid.tau)} time points: {off:.1e} Ha off the largest grid; '
          f'{points(DEFAULT_TAU_TARGET)}: {np.abs(usual - largest).max():.1e}')
    assert off < SAMPLE_BAR


def test_the_accuracy_is_in_the_identity_of_this_route_alone(monkeypatch):
    settings = [{}, {'qp': SCHEMES['diagonal']}, {'qp': SCHEMES['full']},
                {'quadrature': {'tau_target': 1e-9}}]
    continued = [dict(s, qp=dict(s.get('qp', {}), continued_points=POINTS))
                 for s in settings]

    def identities(cases):
        return [Numerics(**s).identity() for s in cases]
    plain, own = identities(settings), identities(continued)
    monkeypatch.setattr(settings_module, 'CONTINUED_TAU_TARGET', 1e-11)
    assert identities(settings) == plain
    assert not set(identities(continued)) & set(own)


@pytest.mark.parametrize('kind', ['df', 'isdf'])
def test_the_adjoints_are_directional_differences(kind):
    handle, d, eps, nocc, _ = case(WATER, kind)
    grid = ContinuedGrid.build(eps, nocc, Numerics().quadrature, POINTS)
    _, eps_bar, x_bar, d_bar, _ = solved(handle, d, eps, nocc, grid, WEIGHTS,
                                         0.6)

    def value(x, dd, e):
        return solved(x, dd, e, nocc, grid, WEIGHTS, 0.6)[0]
    rng = np.random.default_rng(3)
    de = rng.normal(size=len(eps)) * 0.1
    checks = {'eps': (four_point(lambda t: value(handle, d, eps + t * de),
                                 1e-3), eps_bar @ de)}
    if kind == 'df':
        db = rng.normal(size=handle.B.shape) * np.abs(handle.B)
        db = db + db.transpose(0, 2, 1)
        checks['B'] = (four_point(lambda t: value(
            on_factor(handle, handle.B + t * db), None, eps), 1e-3),
            np.sum(x_bar * db))
    else:
        dx = rng.normal(size=handle.shape) * np.abs(handle)
        dd = rng.normal(size=d.shape) * np.abs(d)
        checks['X'] = (four_point(lambda t: value(handle + t * dx, d, eps),
                                  1e-3), np.sum(x_bar * dx))
        checks['D'] = (four_point(lambda t: value(handle, d + t * dd, eps),
                                  1e-3), np.sum(d_bar * dd))
    for name, (fd, analytic) in checks.items():
        print(f'\n{kind} {name}: {analytic:.10f} against {fd:.10f}')
        assert abs(fd - analytic) < 1e-5 * max(1.0, abs(fd)), name


def test_ranks_agree():
    x, d, eps, nocc, _ = case(WATER, 'isdf')
    grid = ContinuedGrid.build(eps, nocc, Numerics().quadrature, POINTS)

    def run(comm, block):
        _, e, xb, db, roots = solved(x, d, eps, nocc, grid, WEIGHTS, 0.6,
                                     comm, block)
        if block is not None:
            xb, db = xb.gather(), db.gather()
        return [roots, e, xb, db]
    with distributed(None):
        one = run(None, None)
    roots = {}
    for size in (2, 3):
        log = it.counting_sigma_builds()
        try:
            out = run_simulated(run, size, 40)
        finally:
            it.stop_counting_sigma_builds()
        assert sorted(k for _, k in log) == list(range(len(grid.tau)))
        for got in out:
            assert np.array_equal(got[0], out[0][0])
            for a, b in zip(got, one):
                assert np.abs(a - b).max() < 1e-7 * max(1.0, np.abs(b).max())
        roots[size] = out[0][0]
    assert np.array_equal(roots[2], roots[3])


def test_ranks_read_the_same_roots_of_every_orbital():
    x, d, eps, nocc, _ = case(WATER, 'isdf')
    grid = ContinuedGrid.build(eps, nocc, Numerics().quadrature, POINTS)
    every = np.arange(len(eps))

    def run(comm):
        failed = {}
        tape = grid.tape(qp_factors.qp_factors(x, d), eps, nocc, RULE,
                         near_gap(nocc), comm=comm)
        roots, z = tape.diagonal_roots(every, np.zeros(len(eps)), failed)
        assert not failed
        # a held orbital's root here is a root of its own element
        for p in near_gap(nocc):
            assert abs(roots[p] - eps[p]
                       - tape.element(p, p).value(roots[p])) < 1e-7
        return np.array([roots, z])
    with distributed(None):
        one = run(None)
    outs = [run_simulated(run, size) for size in (2, 3)]
    for got in outs[0] + outs[1]:
        assert np.array_equal(got, outs[0][0])
    # a deep or high level's root is less well conditioned
    near = near_gap(nocc)
    assert np.abs(outs[0][0] - one)[:, near].max() < 1e-7


def surface(scheme, states, factorization, points=POINTS, atom=WATER, **qp):
    mol = molecule(atom)
    settings = {'qp': dict(SCHEMES[scheme], continued_points=points, **qp)}
    if factorization == 'isdf':
        settings['isdf'] = {'counts': g1(mol)}
    return mol, potential_energy_surface(
        mol, factory, mf=factory(mol), ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation('singlet', kernel='bse-tda'), chi0='space-time',
        factorization=factorization, residues='sop',
        qp_states=QPStates(SETS.get(states, states)), numerics=Numerics(**settings))


def counted(monkeypatch, run):
    """(run(), the time points built, the reverse passes)."""
    reverse = []
    for c in (qp_factors.SeparableFactors, qp_factors.DensityFittedFactors):
        def once(self, *a, _f=c.self_energy_backward, **kw):
            reverse.append(1)
            return _f(self, *a, **kw)
        monkeypatch.setattr(c, 'self_energy_backward', once)
    log = it.counting_sigma_builds()
    try:
        got = run()
    finally:
        it.stop_counting_sigma_builds()
        monkeypatch.undo()
    return got, [k for _, k in log], len(reverse)


@pytest.mark.parametrize('factorization', ['df', 'isdf'])
@pytest.mark.parametrize('states', SETS)
@pytest.mark.parametrize('scheme', SCHEMES)
def test_one_self_energy_build_an_evaluation(monkeypatch, scheme, states,
                                             factorization):
    mol, s = surface(scheme, states, factorization)
    # the reference, which settles the set, then a displaced geometry
    for at in (mol, molecule(WATER, (0, 2, 0.02))):
        _, built, reverse = counted(monkeypatch,
                                    lambda: s.total_gradient(at))
        print(f'\n{scheme} {states} {factorization}: {len(built)} time '
              f'points, {reverse} reverse')
        assert built and sorted(built) == list(range(len(built)))
        assert reverse == 1


@pytest.mark.parametrize('factorization', ['df', 'isdf'])
def test_the_outside_curve_reads_the_one_build(monkeypatch, factorization):
    """The valence set of water, whose core level and high virtuals are on
    the curve."""
    mol, s = surface('switched', 'valence', factorization,
                     outside_scissor='curve', curve_core=None)
    _, built, reverse = counted(monkeypatch, lambda: s.total_gradient(mol))
    chain = driven_chain(s)
    assert sorted(built) == list(range(len(chain.qp_continued.tau)))
    assert reverse == 1
    curves = chain.resolved.outside_curve
    assert 'virtual' in curves
    mf = chain.mean_field(mol, None)[1]
    x_mo, d = chain.factors_for(mol, mf)[:2]
    quadrature = replace(chain.settings.quadrature,
                         tau_target=CONTINUED_TAU_TARGET)
    monkeypatch.setattr(chain, 'settings',
                        replace(chain.settings, quadrature=quadrature))
    probes = {p: r for c in curves.values() for p, r in c.probes.items()
              if r.get('used')}
    own, _, _ = chain.quasiparticles.continuation_shifts(
        mol, mf, x_mo, d, np.array(sorted(probes)), None, 'own sweep')
    worst = max(abs(own[p] - r['ac']) for p, r in probes.items())
    print(f'\n{factorization}: {len(probes)} probes, off the tape and from a '
          f'sweep {worst:.2e} Ha apart')
    assert worst <= CURVE_BAR
    monkeypatch.undo()
    check_total_gradient(mol, s)
    # in a continuum Eq. (18) is added to each root whole, after its solve
    shared, _ = chain.follower.forward(mol, mf)
    field = np.linspace(-0.02, 0.03, len(shared.eps))
    bare, inside = (chain.quasiparticles.continuation_shifts(
        mol, mf, x_mo, d, np.arange(len(field)), env, 'off the tape',
        shared.qp_tape)[0] for env in (None, field))
    shared.release()
    for p, shift in enumerate(field):
        assert inside[p] - bare[p] == pytest.approx(shift, abs=1e-12)


def test_ranks_place_the_same_curve():
    def run(comm=None):
        mol, s = surface('switched', 'valence', 'isdf',
                         outside_scissor='curve', curve_core=None)
        energy = s.total_energy(mol)
        chain = driven_chain(s)
        return energy, len(chain.qp_continued.tau), {
            side: (c.members, sorted(p for p, q in c.probes.items()
                                     if q.get('used')), np.array(c.knots))
            for side, c in chain.resolved.outside_curve.items()}
    with distributed(None):
        energy, points, one = run()
    assert set(one) == {'occupied', 'virtual'}
    assert all(used for _, used, _ in one.values())
    for size in (2, 3):
        log = it.counting_sigma_builds()
        try:
            out = run_simulated(run, size)
        finally:
            it.stop_counting_sigma_builds()
        assert sorted(k for _, k in log) == list(range(points))
        worst = 0.0
        for e, _, curves in out:
            assert e == out[0][0] and abs(e - energy) < 1e-7
            assert set(curves) == set(one)
            for side, (members, used, knots) in curves.items():
                assert (members, used) == one[side][:2]
                assert np.array_equal(knots, out[0][2][side][2])
                worst = max(worst, np.abs(knots - one[side][2]).max())
        print(f'\n{size} ranks: knots within {worst:.2e} Ha of one rank, '
              f'energy {out[0][0] - energy:+.2e} Ha')
        assert worst <= CURVE_BAR


@pytest.mark.parametrize('states', SETS)
def test_two_forces_at_one_geometry_share_the_build(monkeypatch, states):
    mol, s = surface('switched', states, 'df')
    s.total_energy(mol)
    chain = driven_chain(s)
    mf = chain.mean_field(mol, None)[1]

    def forces(*roots):
        chain.evaluations.clear()       # the energy's forward is held
        shared, solution = chain.follower.forward(mol, mf)
        try:
            return [chain.reverse.root_gradient(
                shared, solution, n, release_tape=False)[0] for n in roots]
        finally:
            shared.release()
    (_, second), built, reverse = counted(monkeypatch, lambda: forces(0, 1))
    assert sorted(built) == list(range(len(chain.qp_continued.tau)))
    assert reverse == 2
    assert np.abs(second - forces(1)[0]).max() < 1e-10


@pytest.mark.parametrize('scheme,states,factorization', [
    (scheme, states, factorization) for scheme in SCHEMES for states in SETS
    for factorization in ('df', 'isdf')
    if factorization == 'df' or scheme != 'diagonal'])
def test_total_gradient_is_its_central_difference(scheme, states,
                                                  factorization):
    check_total_gradient(*surface(scheme, states, factorization))


@pytest.mark.parametrize('scheme', SCHEMES)
def test_a_declared_set_beyond_the_pole_model(scheme):
    """The valence set of water holds O 2s, more than a gap below the HOMO:
    the pole model refuses it, the continued self-energy solves it."""
    with pytest.raises(ValueError, match='does not reach'):
        surface(scheme, 'valence', 'df', points=None)
    mol, s = surface(scheme, 'valence', 'df')
    check_total_gradient(mol, s)
    chain = driven_chain(s)
    assert chain.qp_diagnostics['routes'][1] == 'sop'
    assert 0.5 < chain.qp_diagnostics['z'][1] <= CONTINUED_Z_MAX
    grid = qp_bookkeeping(chain, mol)['continued_grid']
    assert grid['time_points'] == len(chain.qp_continued.tau)
    assert grid['fit_error'] <= CONTINUED_TAU_TARGET


def test_beyond_reach_cuts_an_admitted_set_alone():
    """The pole condition defines the admitted set and no declared one: O 2s
    (orbital 1) stays in the valence set of water and leaves an admitted set
    that was handed it."""
    mol, whole = surface('diagonal', 'valence', 'df')
    _, s = surface('diagonal', 'valence', 'df', beyond_reach='outside')
    energy = s.total_energy(mol)
    chain = driven_chain(s)
    members = [int(p) for p in chain.resolved.qp_set]
    assert energy == whole.total_energy(mol)
    assert members == [int(p) for p in driven_chain(whole).resolved.qp_set]
    assert 1 in members and len(members) > chain.nocc
    moved = molecule(WATER, (0, 2, 0.02))
    rebuilt = s.refreeze(moved)
    rebuilt.total_energy(moved)
    # a walk resumed from its record, then rebuilt: a reference of its own
    back = type(chain).from_record(chain.to_record(), mol, factory)
    resumed = back.refreeze(moved)
    resumed.total_energy(moved)
    for other in (rebuilt, resumed):
        assert [int(p) for p in driven_chain(other).resolved.qp_set] == members
    mf = factory(mol)
    handed = potential_energy_surface(
        mol, factory, mf=mf, ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation('singlet', kernel='bse-tda'), chi0='space-time',
        factorization='df', residues='sop', qp_states=QPStates('admitted'),
        qp_explicit=tuple(members), numerics=Numerics(qp=dict(
            SCHEMES['diagonal'], continued_points=POINTS,
            beyond_reach='outside')))
    with pytest.warns(RuntimeWarning, match='does not admit explicit'):
        handed.total_energy(mol)
    left = [int(p) for p in driven_chain(handed).resolved.qp_set]
    assert 1 not in left and set(left) < set(members)
    assert {chain.nocc - 1, chain.nocc} <= set(left)


def test_a_deep_level_without_a_quasiparticle_keeps_a_frozen_shift(monkeypatch):
    """O 2s of water counted as none, by a bound above its Z."""
    monkeypatch.setattr(
        qp_elements, 'quasiparticle_weight',
        lambda z, z_max=1.0: 0.99 < z <= z_max)
    mol, s = surface('switched', 'valence', 'df')
    check_total_gradient(mol, s)
    chain = driven_chain(s)
    assert chain.qp_diagnostics['routes'][1] == 'scissor'
    assert 1 in chain.resolved.scissor_map


def test_two_close_deep_levels_of_a_declared_set_are_coupled():
    """The O 2s levels of a hydrogen-bonded water dimer, orbitals 2 and 3,
    lie about 1 eV apart and more than a gap below the HOMO."""
    links, elements = {}, {}
    for states in ('valence', 'every'):
        mol, s = surface('switched', states, 'df', atom=WATER_DIMER)
        if states == 'valence':
            check_total_gradient(mol, s, WATER_DIMER, ((0, 2), (3, 0)))
        s.total_energy(mol)
        chain = driven_chain(s)
        eps = chain.mf0.mo_energy
        assert not any(compressible(float(eps[p]), eps, chain.nocc)[0]
                       for p in (2, 3))
        links[states] = {(*a, *b): link['s'] for link in chain.qp_switch_links
                         for a, b in [link['units']]}
        shared, _ = chain.follower.forward(mol, chain.mean_field(mol, None)[1])
        # the sign is the orbitals'
        elements[states] = abs(shared.qp_h.h[2, 3])
        shared.release()
    assert links['valence'][2, 3] > 0.0
    assert abs(links['valence'][2, 3] - links['every'][2, 3]) < 1e-6
    assert elements['valence'] > 1e-5
    assert abs(elements['valence'] - elements['every']) < 1e-7


def test_the_weak_pole_warning_reads_levels_and_blocks(monkeypatch):
    """With the bars open every element read is named once an evaluation: each
    solved level and the elements of a near-degenerate block. The energy and
    the force stay where they are, and the walk's step names the flag."""
    def run():
        mol, s = surface('switched', 'every', 'df', atom=SKEWED_DIMER)
        flags = []
        with collecting(flags), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g, e, d = walk_evaluate(s, mol)
        return g, e, d, [f['message'] for f in flags
                         if f['flag'] == 'qp_weak_pole'], driven_chain(s)
    g, e, d, named, _ = run()
    assert not named and 'step_flags' not in d
    open_the_bars(monkeypatch)
    g_open, e_open, d_open, named, chain = run()
    # two solves of one surface: equal to rounding
    assert abs(e_open - e) < 1e-10 and np.abs(g_open - g).max() < 1e-8
    assert 'qp_weak_pole' in d_open['step_flags']
    pairs = chain.qp_ks_block_pairs
    assert pairs
    assert any(f'orbital {chain.nocc}, read at' in m for m in named)
    assert any('orbitals {} and {}, read at'.format(*r['pair']) in m
               for r in pairs for m in named)


def test_the_weak_pole_warning_names_the_set_as_it_settles(monkeypatch):
    """An orbital that leaves the explicit set at the reference, for its low
    pole strength, is outside and not named; the others are."""
    def named():
        mol, s = surface('switched', 'explicit', 'df')
        flags = []
        with collecting(flags), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            s.total_energy(mol)
        return driven_chain(s), ' '.join(
            f['message'] for f in flags if f['flag'] == 'qp_weak_pole')
    open_the_bars(monkeypatch)
    chain, text = named()
    z = chain.qp_diagnostics['z']
    last = max(z)
    assert last > chain.nocc and f'orbital {last}, read at' in text
    monkeypatch.setattr(qp_set, 'low_weight', lambda v, bar=None:
                        bar is None and abs(v - z[last]) < 1e-6)
    chain, text = named()
    assert last not in chain.qp_diagnostics['z']
    assert f'orbital {last}, read at' not in text
    assert f'orbital {chain.nocc}, read at' in text


def test_a_joined_pair_is_solved_as_no_group():
    """Two switched orbitals a walk joined on another route, or read back from
    a record that holds them so: no group is solved for them here, flagged,
    and the energy is that of the surface without them."""
    mol, s = surface('switched', 'explicit', 'df')
    e0 = s.total_energy(mol)
    nocc = driven_chain(s).nocc
    pair = nocc - 2, nocc - 1
    assert set(pair) <= {int(p) for p in driven_chain(s).resolved.qp_set}
    joined = surface('switched', 'explicit', 'df')[1]
    chain = driven_chain(joined)
    assert chain.conventions.solves_no_group
    chain.absorb_groups([pair], tied=[pair])
    flags = []
    with collecting(flags):
        e1 = joined.total_energy(mol)
        assert not chain.quasiparticles.solves_groups()
    assert 'qp_tied_pair_diagonal' in [f['flag'] for f in flags]
    assert abs(e1 - e0) < 1e-8


def test_the_surface_reads_back_from_its_record():
    mol, s = surface('switched', 'explicit', 'df')
    e0 = s.total_energy(mol)
    back = type(s).from_record(s.to_record(), mol, factory)
    assert np.array_equal(driven_chain(back).qp_continued.tau,
                          driven_chain(s).qp_continued.tau)
    assert abs(back.total_energy(mol) - e0) < 1e-8


def check_total_gradient(mol, s, atom=WATER, along=((0, 2), (1, 1), (1, 2))):
    grad, energy, _ = s.total_gradient(mol)
    worst = 0.0
    for ia, x in along:
        plus = s.total_energy(molecule(atom, (ia, x, STEP)))
        minus = s.total_energy(molecule(atom, (ia, x, -STEP)))
        fd = (plus - minus) / (2.0 * STEP / BOHR_TO_ANGSTROM)
        worst = max(worst, abs(grad[ia, x] - fd))
    print(f'\nE {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= GRADIENT_BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-6


def solvated_surface(scheme):
    """(mol, S1 of water in toluene in its own reaction field, the list that
    holds the model of its first geometry once one was evaluated)."""
    mol, reference = solvated.molecule(), []
    numerics = solvated.with_qp(solvated.numerics(mol), {
        'residue_route': 'sop', **SCHEMES[scheme], 'continued_points': POINTS})

    def make_state(m, field):
        if not reference:
            reference.append(solvated.setup(m, 'singlet', field=field,
                                            num=numerics)[1])
            return reference[0]
        return reference[0].at(m, solvated.make_scf,
                               field.transition_environment())
    return mol, SolvatedSurface(
        mol, lambda m: ContinuumField.from_environment(solvated.screening(m)),
        make_state, label='S1 toluene', numerics=numerics,
        make_ground=lambda m, f: solvated.setup(m, 'ground', field=f,
                                                num=numerics)[1]), reference


@pytest.mark.parametrize('scheme', ['diagonal', 'switched'])
def test_the_solvated_force_is_its_central_difference(scheme):
    """One random direction; every displaced energy is a converged loop on its
    own cavity. The charges reach the continued self-energy through the mean
    field alone, which screens the bare interaction."""
    mol, s, reference = solvated_surface(scheme)
    grad = s.total_gradient(mol)[0]
    assert reference[0].chain.sigma_source is not None
    d = np.random.default_rng(23).standard_normal((mol.natm, 3))
    d /= np.linalg.norm(d)
    fd = central(lambda t: s.total_energy(solvated.molecule(t * d)),
                 FD_STEP_SOLVATION)
    print(f'\n{scheme}: {np.sum(grad * d):.9f} against {fd:.9f}')
    assert abs(fd - np.sum(grad * d)) <= GRADIENT_BAR


def test_a_solvated_surface_keeps_its_time_points(monkeypatch):
    """Rebuilt at a walk's refreeze, inside a loop, and from the checkpoint of
    such a loop, where the spectrum alone would ask for fewer."""
    mol, s, reference = solvated_surface('switched')
    s.total_energy(mol)
    model = reference[0]
    count = len(model.chain.qp_continued.tau)
    # a looser accuracy stands for a spectrum that asks for fewer points
    monkeypatch.setattr(qp_continued, 'continued_tau_target', lambda q: 1e-6)
    asked = ContinuedGrid.build(model.chain.mf0.mo_energy, model.chain.nocc,
                                model.numerics.quadrature, POINTS)
    assert len(asked.tau) < count
    moved = solvated.molecule(solvated._offset(31))
    rebuilt = s.refreeze(moved)
    rebuilt.total_energy(moved)
    chain = rebuilt.last['state'].chain
    assert chain is not model.chain
    assert len(chain.qp_continued.tau) == count
    h, e = model._first
    assert model.refreeze_here(ConventionsLost(
        'planted', conventions=model.chain.conventions))['refrozen']
    model(h, e)
    assert len(model.chain.qp_continued.tau) == count
    field = ContinuumField.from_environment(solvated.screening(mol))
    resumed = solvated.setup(mol, 'singlet', field=field, num=model.numerics)[1]
    resumed.restore(model.checkpoint())
    assert len(resumed.chain.qp_continued.tau) == count


def test_the_solvated_window_is_refused():
    """The chain refuses it at construction, with no quasiparticle solved;
    a run refuses it with its other choices, and takes it in the gas phase
    and on the pole model."""
    mol = molecule(WATER)
    with pytest.raises(NotImplementedError, match='in a continuum'):
        ExcitedStateChain(
            mol, factory, mf=factory(mol),
            environment=solvated.screening(mol), numerics=Numerics(
                qp=dict(SCHEMES['full'], continued_points=POINTS),
                isdf={'counts': g1(mol)}))
    window = ('--qp-offdiagonal', '0.7')
    points = ('--qp-continued-points', str(POINTS))
    toluene = ('--environment', 'toluene', '--solvent-scheme', 'scheme-a')
    with pytest.raises(DeclarationRefused, match='in a continuum'):
        declaration(*toluene, *window, *points)
    looped = ('--qp-states', 'admitted', '--environment', 'toluene',
              '--solvent-scheme')
    with pytest.raises(DeclarationRefused, match='in a continuum'):
        declaration(*looped, 'scheme-b-eq', *window, *points)
    # the bare arms' charges act through the mean field alone
    for allowed in ((*window, *points), (*toluene, *window),
                    (*toluene, *points),
                    (*looped, 'scheme-b-eq-bare', *window, *points),
                    (*looped, 'scheme-b-noneq-bare', '--relaxed-solvation',
                     'nonequilibrium', *window, *points)):
        declaration(*allowed)


def test_a_single_level_is_refused():
    """One charged level and its force know the pole model alone; the poles
    frozen on this route are the unfitted start of a fit."""
    mol, s = surface('diagonal', 'explicit', 'isdf')
    chain = driven_chain(s)
    for call in (chain.quasiparticle, chain.quasiparticle_gradient):
        with pytest.raises(NotImplementedError, match='continued_points'):
            call()


@pytest.mark.parametrize('mode', ['casida', 'imagfrequency', 'space-time'])
def test_calc_qp_energy_refuses_the_setting(mode):
    mf = factory(molecule(WATER))
    with pytest.raises(ValueError, match='continued_points'):
        calc_qp_energy(mf, mode=mode, state='homo', numerics=Numerics(
            qp={'continued_points': POINTS}))


@pytest.mark.parametrize('scheme', ['diagonal', 'switched'])
def test_the_analytic_hessian_is_refused(scheme):
    _, s = surface(scheme, 'explicit', 'df')
    direction = np.zeros((9, 1))
    direction[2, 0] = 1.0
    with pytest.raises(NotImplementedError, match='continued_points'):
        s.hessian_vectors(direction)
