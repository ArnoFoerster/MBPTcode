"""The quasiparticle schemes on a self-energy continued from the imaginary
axis (`gradients.gwbse.qp_continued`, `QPNumerics.continued_points`).

Water, cc-pVDZ, PBE0 on a density-fitted mean field, the density-fitted
factor and the G1 separable factors.

  * the continued fraction through the values of a two-pole function returns
    that function, and its adjoint is the derivative on the values and on mu;
  * the adjoints of the roots and of a mid-gap element (orbital energies and
    factors) are directional finite differences, on both factorizations;
  * 2 and 3 simulated ranks give the same roots as each other, and the roots
    and adjoints of one rank to rounding;
  * space-time GW builds the self-energy once an evaluation: each time point
    once for the energy and once in the reverse pass, for every scheme, the
    explicit set and all orbitals, the reference with the choice of its set
    included;
  * the total force of the three schemes, with the explicit set and with every
    orbital, is the central difference of the total energy;
  * so is the force of S1 in toluene in its own reaction field, for the
    diagonal scheme and the switched pairs; the off-diagonal window is
    refused there, and in a run's declaration, before any quasiparticle is
    solved;
  * a declared set with a member the pole model does not reach is solved,
    and its force is the central difference;
  * a single quasiparticle level and the analytic Hessian are refused, and so
    is the setting on `calc_qp_energy`, which does not read it.
"""
import numpy as np
import pytest

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerics.constants import BOHR_TO_ANGSTROM, QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.reaction_field import ContinuumField
from src.SingleReference.GW import imaginary_time as it
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.gradients.gwbse import qp_factors
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.qp_continued import (CONTINUED_Z_MAX,
                                              ContinuedElement, ContinuedGrid,
                                              ElementAdjoint,
                                              continued_set_gradient)
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.surface import driven_chain
from src.photophysics.declaration import DeclarationRefused
from tests import test_gwbse_solvation_loop as solvated
from tests.adc_common import FD_STEP_SOLVATION, central
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.photophysics_cases import declaration
from tests.test_df_excited_state import factory
from tests.test_df_factorization import STEP, molecule
from tests.test_qp_zero_frequency import case, four_point, on_factor

POINTS = 16
RULE = Numerics().qp.ks_block
SCHEMES = {
    'diagonal': {'hamiltonian': False, 'switch': None},
    'switched': {'hamiltonian': True, 'switch': QP_SWITCH},
    'full': {'hamiltonian': True, 'switch': None, 'offdiagonal': True}}
SETS = {'explicit': 'admitted', 'every': 'all'}
#: Ha/Bohr: the continuation carries the rounding of its values into the
#: energy, so its differences are noisier than the pole model's
GRADIENT_BAR = 5e-6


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


def near_gap(nocc):
    return np.arange(nocc - 2, nocc + 2)


def solved(x, d, eps, nocc, grid, weights, seed, comm=None, block=None):
    """(value, eps_bar, x_bar, d_bar, roots) of sum w root + seed times the
    mid-gap element of the first two states."""
    states, out = near_gap(nocc), {}
    a, b = (int(p) for p in states[:2])
    pair = ElementAdjoint(a, b)
    v = np.zeros(2 * len(grid.omega) + 1)
    v[0] = seed
    pair.add(0, v)
    roots, e, xb, db = continued_set_gradient(
        x, d, eps, nocc, states, weights, grid=grid, rule=RULE,
        xc_correction=0.0, route_out=out, pairs=[(0, 1, pair)], comm=comm,
        rows_block=block)
    value = float(weights @ roots) + seed * float(out['tape'].middle[a, b])
    return value, e, xb, db, roots


WEIGHTS = np.array([0.3, -0.8, 1.1, 0.4])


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


def surface(scheme, states, factorization, points=POINTS):
    mol = molecule(WATER)
    settings = {'qp': dict(SCHEMES[scheme], continued_points=points)}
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
    assert 1 in chain.resolved.qp_set
    assert 0.5 < chain.qp_diagnostics['z'][1] <= CONTINUED_Z_MAX


def check_total_gradient(mol, s):
    grad, energy, _ = s.total_gradient(mol)
    worst = 0.0
    for ia, x in ((0, 2), (1, 1), (1, 2)):
        plus = s.total_energy(molecule(WATER, (ia, x, STEP)))
        minus = s.total_energy(molecule(WATER, (ia, x, -STEP)))
        fd = (plus - minus) / (2.0 * STEP / BOHR_TO_ANGSTROM)
        worst = max(worst, abs(grad[ia, x] - fd))
    print(f'\nE {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= GRADIENT_BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-6


@pytest.mark.parametrize('scheme', ['diagonal', 'switched'])
def test_the_solvated_force_is_its_central_difference(scheme):
    """S1 of water in toluene in its own reaction field (`SolvatedSurface`),
    one random direction; every displaced energy is a converged loop on its
    own cavity. The charges reach the continued self-energy through the mean
    field alone, which screens the bare interaction."""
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
    s = SolvatedSurface(
        mol, lambda m: ContinuumField.from_environment(solvated.screening(m)),
        make_state, label='S1 toluene', numerics=numerics,
        make_ground=lambda m, f: solvated.setup(m, 'ground', field=f,
                                                num=numerics)[1])
    grad = s.total_gradient(mol)[0]
    assert reference[0].chain.qp_continued is not None
    d = np.random.default_rng(23).standard_normal((mol.natm, 3))
    d /= np.linalg.norm(d)
    fd = central(lambda t: s.total_energy(solvated.molecule(t * d)),
                 FD_STEP_SOLVATION)
    print(f'\n{scheme}: {np.sum(grad * d):.9f} against {fd:.9f}')
    assert abs(fd - np.sum(grad * d)) <= GRADIENT_BAR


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
    for allowed in ((*window, *points), (*toluene, *window),
                    (*toluene, *points)):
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
