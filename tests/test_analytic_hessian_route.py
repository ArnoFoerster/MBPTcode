"""The analytic Hessian behind `surface_hessian(route='analytic')` and the
stages that take it (`--hessian analytic`, hess_s1, hess_t1).

  * on a density-fitted dRPA ground state it is the central differences'
    Hessian, symmetrized, with its checks in `info`;
  * a solvated surface out of equilibrium, a STEOM root and a step beside it
    are refused;
  * a declaration refuses what the second derivative does not cover before
    the first SCF: a meta-GGA or VV10 reference, a solvent outside the
    state-specific loop, the explicit residues, the S1 and T1 stages beside
    another S0 route;
  * hess, hess_s1 and hess_t1 on formaldehyde: each stage's Hessian has the
    column its surface's force differences give, and the three reach the
    Duschinsky block as the run's own; the three in a continuum likewise, the
    excited ones on a walked surface taken from the store, each with the
    solvent's slow charges held (the vibrations') and following (the
    minimum's); Hessians of two responses make no rate.
"""
import threading
from collections import Counter
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import gen_grid

from src.Base.geometry.geometry import displaced
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import NUCLEAR_FD_STEP
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import current_comm, mpi_map
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments import solvation_loop as sl
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.steom_adjoint import STEOMSurface
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.factor_chain import (FrozenFactorization,
                                            same_factorization)
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState
from src.gradients.surface import MissingIngredient
from src.photophysics import stages
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.rate_models import RateRefused
from src.photophysics.records import (StageRefused, flag_response,
                                      reference_force, require_one_response)
from src.photophysics.store import StoreRefused
from src.properties import hessian
from src.properties.hessian import (ForeignForceCache, isdf_grid_counts,
                                    require_hessian_grid, solvent_hessians,
                                    surface_hessian)
from src.properties.optimize import cartesian_hessian
from src.properties.vibronic import ground_mode_check, normal_modes
from tests.photophysics_cases import (FORMALDEHYDE_B, SCHEME_B_RUN,
                                      declaration, run_at_r0)
from tests.test_df_drpa_hessian import RI
from tests.test_drpa_hessian import kohn_sham, water

ANALYTIC = ('--hessian', 'analytic', '--reference', 'pbe0')
#: Ha/Bohr^2: the central differences' own h^2 error at NUCLEAR_FD_STEP.
FD_BAR = 2e-5
#: Ha/Bohr^2: two runs of the displaced forces, each converged to 1e-9 in the
#: loop's charges and the orbital gradient, over twice the step.
RANK_BAR = 1e-9 / NUCLEAR_FD_STEP


def test_the_analytic_route_is_the_numerical_one():
    surface = DFRPAGroundStateChain(water(), kohn_sham('pbe0', fitted=True),
                                    numerics=Numerics(
                                        isdf={'auxbasis': RI}))
    info, fd = {}, {}
    analytic = surface_hessian(surface, water(), info=info, route='analytic')
    numerical = surface_hessian(surface, water(), info=fd)
    worst = np.abs(analytic - numerical).max()
    print(f'\nanalytic against central differences: {worst:.2e} Ha/Bohr^2')
    assert worst < FD_BAR
    assert (info['route'], fd['route']) == ('analytic', 'numerical')
    assert info['energy'] == pytest.approx(surface.total_energy(water()),
                                           abs=1e-9)
    assert info['asymmetry'] < 1e-7 and info['translation'] < 1e-6
    assert info['hessian_asymmetric'] is False
    flat = cartesian_hessian(analytic, water().natm)
    assert np.array_equal(flat, flat.T)


def test_what_has_no_analytic_hessian_is_refused():
    with pytest.raises(MissingIngredient, match='no hessian'):
        surface_hessian(object(), water(), route='analytic')
    ground_moves = object.__new__(SolvatedSurface)
    ground_moves.noneq, ground_moves._label = True, 'S1'
    ground_moves.one_shot = False
    with pytest.raises(NotImplementedError, match='G_eq'):
        surface_hessian(ground_moves, water(), route='analytic')
    with pytest.raises(NotImplementedError, match='STEOM'):
        surface_hessian(object.__new__(STEOMSurface), water(),
                        route='analytic')
    surface = object.__new__(DFRPAGroundStateChain)
    with pytest.raises(ValueError, match='central'):
        surface_hessian(surface, water(), step=1e-3, route='analytic')
    with pytest.raises(ValueError, match='one of'):
        surface_hessian(surface, water(), route='exact')


@pytest.mark.parametrize('extra, why', [
    (('--reference', 'wb97m-v'), 'VV10'),
    (('--reference', 'tpss'), 'meta-GGA'),
    (('--environment', 'toluene', '--solvent-scheme', 'scheme-a'),
     'gas phase')])
def test_a_declaration_without_a_second_derivative_is_refused(extra, why):
    with pytest.raises(DeclarationRefused, match=why):
        declaration(*ANALYTIC, *extra)


def test_two_factorizations_are_one_by_their_conventions():
    """What lets a ground and an excited chain that each built their own be
    differentiated together: the same conventions, whatever they took to
    build, and nothing less."""
    mol = gto.M(atom=water().tostring('raw'), basis='cc-pvdz', verbose=0)
    one, two, other = (FrozenFactorization(mol, Numerics(isdf={
        'level': 'G1', 'test_set': 'ao_products', 'pivot_points': m}))
        for m in (300, 300, 320))
    assert one is not two and same_factorization(one, two)
    assert same_factorization(one, one.held_at(mol))
    assert not same_factorization(one, other)
    assert not same_factorization(one, object())


def test_a_range_separated_reference_is_taken():
    d = declaration('--hessian', 'analytic', '--reference', 'lrc-wpbeh')
    assert d.policies.hessian == 'analytic'


def test_the_excited_stages_need_the_route_and_the_pole_model():
    for ground in ('dft', 'rpa'):
        stages.refuse_hessian_stages(declaration(*ANALYTIC, '--ground', ground),
                                     ('hess', 'hess_s1', 'hess_t1'))
    with pytest.raises(StageRefused, match='one route'):
        stages.refuse_hessian_stages(declaration(), ('hess_s1',))
    with pytest.raises(StageRefused, match='pole model'):
        stages.refuse_hessian_stages(
            declaration(*ANALYTIC, '--residues', 'explicit'), ('hess_t1',))


def test_the_state_specific_loop_is_taken_at_equilibrium():
    asked = ('hess', 'hess_s1', 'hess_t1')
    stages.refuse_hessian_stages(declaration(*SCHEME_B_RUN, *ANALYTIC), asked)
    with pytest.raises(StageRefused, match='slow charges'):
        stages.refuse_hessian_stages(declaration(
            *SCHEME_B_RUN, *ANALYTIC, '--solvent-scheme', 'scheme-b-noneq',
            '--relaxed-solvation', 'nonequilibrium'), asked)


def both_columns(surface, at, h=NUCLEAR_FD_STEP):
    """{record field: the bond's column} at `at` of the surface's Hessian with
    the slow charges of `at` held and with every charge following, by central
    differences of its forces."""
    held = surface.held_slow()
    held.total_gradient(at)
    out = {}
    for field, forces in (('hess_equilibrium', surface.untied()),
                          ('hess', held)):
        ends = [np.asarray(forces.total_gradient(
            displaced(at, along_the_bond(at, sign * h)))[0])
            for sign in (1, -1)]
        out[field] = (ends[0] - ends[1]) / (2 * h)
    return out


def against(columns, record, what):
    for field, column in columns.items():
        worst = np.abs(np.asarray(record[field])[1, :, 2, :] - column).max()
        print(f'{what}, {field}: column against central differences '
              f'{worst:.2e} Ha/Bohr^2')
        assert worst < FD_BAR
    assert record['route'] == 'analytic' and record['response'] == 'fast'


def test_the_ground_state_stage_in_a_continuum(tmp_path):
    """hess of S0 in toluene, the slow charges held and following: a column
    of each against differences; R0 is judged on the second and by the loop's
    force. A record whose charges all followed is refused as one of held
    charges."""
    run = run_at_r0(tmp_path, declaration(*SCHEME_B_RUN, *ANALYTIC))
    record = stages.ground_modes(run)
    surface = run.loop_surface('S0', run.mol0, 'test')
    force = surface.total_gradient(run.mol0)[0]
    against(both_columns(surface, run.mol0), record, 'S0')
    check = ground_mode_check(
        record['hess_equilibrium'], run.mol0.atom_coords(),
        *normal_modes(None, run.mol0, hess=record['hess_equilibrium'])[:3],
        force=force)
    assert record['saddle']['lowest_curvature'] == pytest.approx(
        check['lowest_curvature'], rel=1e-9)
    assert record['saddle']['force_max'] == pytest.approx(
        check['force_max'], abs=1e-6)
    assert run.stamp('hess')['solvent_response'] == 'fast'
    old = {k: v for k, v in run.stamp('hess').items()
           if k != 'solvent_response'}
    assert run.store.reusable('hess', run.stamp('hess'))
    run.store.write('hess', record, old)
    with pytest.raises(StoreRefused, match='solvent_response'):
        run.reusable('hess')


def test_a_gas_phase_record_names_no_response(tmp_path):
    gas = run_at_r0(tmp_path, declaration(*ANALYTIC))
    for stage in ('hess', 'hess_s1', 'hess_t1'):
        assert 'solvent_response' not in gas.stamp(stage)


def test_hessians_of_two_responses_make_no_rate():
    fast, follows = {'response': 'fast'}, {'response': 'equilibrium'}
    require_one_response({'S0': fast, 'S1': fast, 'T1': fast})
    require_one_response({'S0': {}, 'S1': {}, 'T1': {}})
    with pytest.raises(StageRefused, match='one response'):
        require_one_response({'S0': follows, 'S1': fast, 'T1': fast})
    with pytest.warns(RuntimeWarning, match='does not say'):
        assert flag_response(None, 'hess').keys() == {'hess_solvent_follows'}


def solvated_water():
    """The surface of Hartree-Fock water in a polar medium, not evaluated."""
    def mean_field(m):
        mf = scf.RHF(m).density_fit('def2-universal-jkfit')
        mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-13, 1e-9, 0
        return mf
    mol = gto.M(atom=water().tostring('raw'), basis='sto-3g', verbose=0)
    return SolvatedSurface(
        mol, lambda m: ContinuumField.from_environment(SolventScreening(
            m, eps=1.78, eps_static=78.36, allow_static_eps=True)),
        lambda m, field: HFState(m, mean_field), numerics=Numerics(
            solvent={'loop_tol_q': 1e-9, 'loop_tol_energy': 1e-11}))


def test_the_displaced_forces_are_spread_over_the_ranks(monkeypatch):
    """Three ranks share the displacements of both Hessians, each force made
    by one of them, and every rank holds the serial numbers."""
    mol, ranks = solvated_water().mol0, 3
    serial = solvent_hessians(solvated_water, mol)
    made, own = [], hessian.evaluate

    def counted(surface, at):
        if current_comm() is None:
            made.append((threading.get_ident(), at.atom_coords().tobytes()))
        return own(surface, at)
    monkeypatch.setattr(hessian, 'evaluate', counted)
    out = run_simulated(lambda comm: solvent_hessians(
        solvated_water, mol, map_fn=partial(mpi_map, comm=comm)), ranks)
    # both Hessians, each displacement once
    assert len(made) == 2 * 6 * mol.natm
    shares = Counter(rank for rank, _ in made)
    assert len(shares) == ranks and len(set(shares.values())) == 1
    for got in out:
        for response, (hess, _) in serial.items():
            assert np.array_equal(got[response][0], out[0][response][0])
            assert np.abs(got[response][0] - hess).max() < RANK_BAR


def test_the_reference_geometry_is_solved_twice(tmp_path, monkeypatch):
    """Both Hessians by differences solve the loop at their geometry once
    each: the held charges' own term reads the second, and the first gives
    the force there. A relaunch reads both references back, says that it has
    no force of its own, and solves for the term again."""
    mol, solved, own = solvated_water().mol0, [], SolvatedSurface._solve

    def counted(surface, at=None, *args, **kw):
        here = surface.mol0 if at is None else at
        if np.array_equal(here.atom_coords(), mol.atom_coords()):
            solved.append(surface)
        return own(surface, at, *args, **kw)
    monkeypatch.setattr(SolvatedSurface, '_solve', counted)
    first = solvent_hessians(solvated_water, mol, cache_dir=tmp_path / 'f')
    assert len(solved) == 2
    force = reference_force(first)
    there = solvated_water().untied().total_gradient(mol)[0]
    assert np.abs(force - there).max() < 1e-9
    solved.clear()
    again = solvent_hessians(solvated_water, mol, cache_dir=tmp_path / 'f')
    assert len(solved) == 3
    assert reference_force(again) is None
    for response, (hess, _) in first.items():
        assert np.array_equal(again[response][0], hess)
    with pytest.raises(ForeignForceCache, match='names no declaration'):
        solvent_hessians(solvated_water, mol, cache_dir=tmp_path / 'f',
                         identity={'stamp': 'a declared one'})


class Captured(Exception):
    """Raised by a stub that keeps what it was handed."""


def displaced_mean_field(run, monkeypatch):
    """The configured mean field of the surface whose forces the hess stage of
    `run` differences, before any SCF."""
    built = []

    def capture(make, *args, **kwargs):
        built.append(make())
        raise Captured
    with monkeypatch.context() as patch:
        patch.setattr(stages, 'solvent_hessians', capture)
        with pytest.raises(Captured):
            stages.ground_modes(run)
    surface = built[0]
    return surface.make_state(run.mol0, surface.make_field(
        run.mol0)).make_scf(run.mol0)


def named_counts(run):
    """{element: shell counts} of the grid the hess record is stamped with."""
    return {el: tuple(counts) for el, counts in
            run.stamp('hess')['hessian_grid']['counts'].items()}


def test_the_forces_of_the_mean_field_stand_on_the_declared_hessian_grid(
        tmp_path, monkeypatch):
    """E_KS in a continuum on an ISDF-K grid coarser than the Hessian's: the
    displaced mean fields take the Hessian's, as in the gas phase, at its SCF
    tolerance, and the record names it."""
    run = run_at_r0(tmp_path, declaration(
        *SCHEME_B_RUN, '--scf', 'isdf', '--scf-grid', 'G1', '--ground', 'dft',
        '--hessian', 'numerical', '--hessian-grid', 'GH'))
    mf = displaced_mean_field(run, monkeypatch)
    require_hessian_grid(mf)
    counts = isdf_grid_counts(mf.with_df)
    assert {el: tuple(c) for el, c in counts.items()} == named_counts(run)
    assert mf.conv_tol_grad == run.declaration.hessian_numerics.scf.conv_tol_grad


@pytest.mark.parametrize('medium', ['loop', 'scheme-a', 'scheme-a dRPA'])
def test_r0_is_judged_on_the_grid_of_the_displaced_forces(tmp_path,
                                                          monkeypatch, medium):
    """The force `ground_force` takes in a continuum stands on the mean field
    the Hessian's displaced forces stand on, not on the coarser one R0 was
    relaxed on, where it is zero by construction."""
    scheme = (() if medium == 'loop' else (
        '--solvent-scheme', 'scheme-a', '--relaxed-solvation',
        'nonequilibrium'))
    run = run_at_r0(tmp_path, declaration(
        *SCHEME_B_RUN, *scheme, '--scf', 'isdf', '--scf-grid', 'G1',
        '--ground', 'rpa' if medium.endswith('dRPA') else 'dft',
        '--hessian', 'numerical', '--hessian-grid', 'GH'))
    built, asked, factory = [], [], run.mean_field_factory

    def capture(surface):
        built.append(surface)
        raise Captured

    def named(numerics, **kw):
        asked.append(numerics.scf.grid_level)
        return factory(numerics, **kw)
    monkeypatch.setattr(stages, 'force_surface', capture)
    monkeypatch.setattr(run, 'mean_field_factory', named)
    with pytest.raises(Captured):
        stages.ground_force(run)
    if medium != 'loop':
        assert asked == ['GH']
        return
    mf = built[0].make_state(run.mol0, built[0].make_field(
        run.mol0)).make_scf(run.mol0)
    counts = isdf_grid_counts(mf.with_df)
    assert {el: tuple(c) for el, c in counts.items()} == named_counts(run)


def test_the_forces_of_another_hessian_grid_are_not_taken_back(
        tmp_path, monkeypatch):
    """A hess stage in the solvent loop that stopped after its forces, started
    again in the same store with another --hessian-grid: the surface's own
    identity names no exchange grid, so the stage's stamp has to refuse the
    forces and the reference kept beside them. The same grid reads them."""
    class Stopped(Exception):
        """Raised after the forces, before the record."""

    def stop(*_, **__):
        raise Stopped
    mol = solvated_water().mol0
    monkeypatch.setattr(stages, 'normal_modes', stop)
    made, own = [], hessian.evaluate

    def counted(surface, at):
        made.append(at)
        return own(surface, at)
    monkeypatch.setattr(hessian, 'evaluate', counted)

    def hess(grid):
        run = run_at_r0(tmp_path, declaration(
            *SCHEME_B_RUN, '--scf', 'isdf', '--scf-grid', 'G1', '--ground',
            'dft', '--hessian', 'numerical', '--hessian-grid', grid))
        run.mol0 = mol
        run.loop_surface = lambda *_, **__: solvated_water()
        made.clear()
        stages.ground_modes(run)
    with pytest.raises(Stopped):
        hess('G1')
    assert len(made) == 2 * (6 * mol.natm + 1)
    with pytest.raises(Stopped):
        hess('G1')
    assert len(made) == 2               # the two references, no force
    with pytest.raises(ForeignForceCache,
                       match='reference.*under another declaration'):
        hess('GH')
    for path in tmp_path.rglob(hessian.REFERENCE_SURFACE):
        path.unlink()
    with pytest.raises(ForeignForceCache, match='force'):
        hess('GH')


def test_the_forces_on_drpa_in_a_solvent_stay_on_the_grid_of_the_walk(
        tmp_path, monkeypatch):
    """E_HF + E_c^dRPA in the loop: the displaced mean fields keep the grid R0
    was relaxed on, another declared Hessian grid is warned about by name, and
    the stamp and the record name the grid used."""
    run = run_at_r0(tmp_path, declaration(
        *SCHEME_B_RUN, '--scf', 'isdf', '--scf-grid', 'G1', '--ground', 'rpa',
        '--hessian', 'numerical', '--hessian-grid', 'GH'))
    with pytest.warns(RuntimeWarning, match='GH is not applied'):
        mf = displaced_mean_field(run, monkeypatch)
    counts = isdf_grid_counts(mf.with_df)
    assert {el: tuple(c) for el, c in counts.items()} == named_counts(run)
    assert run.stamp('hess')['hessian_grid']['level'] == 'G1'

    n = run.mol0.natm
    unit = np.eye(3 * n).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    monkeypatch.setattr(stages, 'solvent_hessians', lambda *_, **__: {
        'fast': (unit, {}), 'equilibrium': (unit, {})})
    monkeypatch.setattr(stages, 'ground_force', lambda _: np.zeros((n, 3)))
    flags = []
    with collecting(flags):
        record = stages.ground_modes(run)
    assert 'hessian_grid_not_applied' in {f['flag'] for f in flags}
    assert record['displaced_grid'] == 'G1'


def test_one_grid_for_the_walk_and_the_hessian_is_no_warning(tmp_path):
    run = run_at_r0(tmp_path, declaration(
        *SCHEME_B_RUN, '--scf', 'isdf', '--scf-grid', 'GH', '--ground', 'rpa',
        '--hessian', 'numerical', '--hessian-grid', 'GH'))
    flags = []
    with collecting(flags):
        stages.flag_unused_hessian_grid(run.declaration)
    assert not flags


def fluoride(bond):
    return gto.M(atom=[('F', (0, 0, 0)), ('H', (0, 0, bond))], unit='Bohr',
                 basis='sto-3g', verbose=0)


def polar_field(mol):
    return ContinuumField.from_environment(SolventScreening(
        mol, eps=1.78, eps_static=78.36, allow_static_eps=True))


def bond_with_a_vanishing_ring(h, left=0.06, near=1.8):
    """(bond, sign): at the bond length a ring of cavity sites of hydrogen
    fluoride still has an area, and a step of sign * h leaves it `left` of
    that step from the edge where its switching function is zero."""
    surf = polar_field(fluoride(near)).continuum('static').surface
    radii = [surf['R_vdw'][p0] for p0, _ in surf['gslice_by_atom']]
    cosines = np.unique(
        gen_grid.MakeAngularGrid(int(surf['ng']))[:, 2].round(12))
    found = []
    for own, other in ((0, 1), (1, 0)):
        R, edge = radii[own], surf['R_in_J'][other]
        for c in cosines:
            # c: the cosine between the site's normal and the bond d; the site
            # lies r from the other nucleus, r^2 = d^2 - 2 d R c + R^2
            root = edge ** 2 - R ** 2 * (1.0 - c ** 2)
            for sign in (1, -1) if root > 0 else ():
                d = R * c + sign * np.sqrt(root)
                if not 1.4 < d < 2.4:
                    continue
                slope = (d - R * c) / edge
                r = edge + left * h * abs(slope)
                end = R * c + sign * np.sqrt(r ** 2 - R ** 2 * (1.0 - c ** 2))
                step = -1 if slope > 0 else 1
                found.append((abs(d - near), end - step * h, step))
    return min(found)[1:]


def test_the_two_routes_agree_where_a_cavity_site_is_about_to_vanish():
    """A held charge on a site whose switching function a displacement takes
    almost to zero: its own energy goes as one over that function, so the
    differences must not contain it. The curvature added in its place is the
    derivative of its force, taken in steps far below the distance to the
    edge."""
    h = NUCLEAR_FD_STEP
    bond, sign = bond_with_a_vanishing_ring(h)
    mol, moved = fluoride(bond), polar_field(fluoride(bond + sign * h))
    here = polar_field(mol)
    smallest = [f.continuum('static').surface['switch_fun'].min()
                for f in (here, moved)]
    assert here.nsites == moved.nsites and smallest[1] < 1e-2 * smallest[0]

    def mean_field(m):
        mf = scf.RHF(m).density_fit('def2-universal-jkfit')
        mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-13, 1e-9, 0
        return mf

    def make():
        return SolvatedSurface(
            mol, polar_field, lambda m, field: HFState(m, mean_field),
            numerics=Numerics(solvent={'loop_tol_q': 1e-9,
                                       'loop_tol_energy': 1e-11}))
    analytic = solvent_hessians(make, mol, route='analytic')
    numerical = solvent_hessians(make, mol)
    for response, (hess, _) in numerical.items():
        worst = np.abs(hess - analytic[response][0]).max()
        print(f'{response}: numerical against analytic {worst:.2e}, smallest '
              f'switching functions {smallest}')
        assert worst < FD_BAR

    surface = make().held_slow()
    surface.total_gradient(mol)
    q_s = sl.slow_charges(surface.last['field'],
                          surface.last['result'].dm_eff)[0]

    def own_force(d):
        field = polar_field(fluoride(d))
        u = sl._slow_potential(field, q_s)
        return 0.5 * (field.response_force(u, u, 'static')
                      - field.response_force(u, u, 'fast'))[:, 2]

    def column(tiny):
        return (own_force(bond + tiny) - own_force(bond - tiny)) / (2 * tiny)
    # two steps of h/50 and h/100, their h^2 error taken out
    fine = (4.0 * column(h / 100) - column(h / 50)) / 3.0
    exact = surface.slow_self_hessian(mol)[:, 1, 2, 2]
    print(f'the charges\' own term: {np.abs(exact - fine).max():.2e} of '
          f'{np.abs(exact).max():.2e}, by steps of h '
          f'{np.abs(column(h) - exact).max():.2e}')
    assert np.abs(exact - fine).max() < FD_BAR
    # the differences would have missed it
    assert np.abs(column(h) - exact).max() > 5.0 * FD_BAR


def test_a_drpa_surface_in_held_charges_is_rebuilt_from_its_record(tmp_path):
    """What a rank does for one displacement on the dRPA ground state: a
    surface built afresh takes in the reference's record, its frozen chain and
    held charges, and has the reference's force there."""
    run = run_at_r0(tmp_path, declaration(*FORMALDEHYDE_B, *ANALYTIC,
                                          '--ground', 'rpa'))

    def build():
        return run.loop_surface('S0', run.mol0, 'test').held_slow()
    reference = build()
    reference.total_gradient(run.mol0)
    record = reference.to_record()
    at = displaced(run.mol0, along_the_bond(run.mol0, NUCLEAR_FD_STEP))
    own = np.asarray(reference.total_gradient(at)[0])
    fresh = build().restore(record)
    off = np.abs(np.asarray(fresh.total_gradient(at)[0]) - own).max()
    print(f'dRPA in held charges, rebuilt from the record: {off:.1e} Ha/Bohr')
    # an error of the force enters the Hessian over the step
    assert off / NUCLEAR_FD_STEP < FD_BAR
    assert fresh.identity() == reference.identity()


def test_the_two_routes_give_both_solvent_hessians(tmp_path):
    """Hartree-Fock water in a polar medium: central differences against the
    analytic pair, and a relaunch that reads every force kept, those in held
    charges on the charges the first run held."""
    make = solvated_water
    mol = make().mol0
    analytic = solvent_hessians(make, mol, route='analytic')
    kept = tmp_path / 'forces'
    first, again = (solvent_hessians(make, mol, cache_dir=kept)
                    for _ in range(2))
    for response, (hess, info) in first.items():
        worst = np.abs(hess - analytic[response][0]).max()
        print(f'{response}: numerical against analytic {worst:.2e}')
        assert worst < FD_BAR
        assert info['forces_reused'] == 0
        assert again[response][1]['forces_reused'] == 6 * mol.natm
        assert np.array_equal(again[response][0], hess)
    assert np.abs(first['fast'][0] - first['equilibrium'][0]).max() > 1e-3


@pytest.mark.parametrize('ground', ['dft', 'rpa'])
def test_the_excited_stages_in_a_continuum(tmp_path, ground):
    """hess_s1 (with the singlet's linear response) and hess_t1 in toluene,
    each by a run that takes the walked surface from the store: the walk froze
    it at R0 and ended elsewhere, and a column at that end is the differences
    of the walked surface's own forces. The rates read the three records."""
    decl = declaration(*FORMALDEHYDE_B, *ANALYTIC, '--ground', ground)
    walker = run_at_r0(tmp_path, decl)
    end = displaced(walker.mol0, along_the_bond(walker.mol0, 0.02))
    columns = {}
    for stage, kind, key in (('s1', 'singlet', walker.s_key),
                             ('t1', 'triplet', walker.t_key)):
        surface = walker.loop_surface(kind, walker.mol0, 'R0')
        surface.total_gradient(walker.mol0)
        energy = surface.total_gradient(end)[1]
        walker.write_walked(stage, end, {'energy': energy}, key[1], surface)
        walker.write(stage, {'props': {'coords_bohr': end.atom_coords()}})
        columns[f'hess_{stage}'] = both_columns(surface, end)
    run = run_at_r0(tmp_path, decl)
    for stage, column in columns.items():
        record = stages.excited_modes(run, stage)
        against(column, record, f'{stage} on {ground}')
        assert np.array_equal(record['coords_bohr'], end.atom_coords())
    own = stages.own_hessians(run, {'hess': stages.ground_modes(run)})
    assert not own.tddft
    s0 = np.asarray(run.read('hess')['hess'])
    read = replace(own, hessians=dict.fromkeys(own.hessians, s0)).read(
        run.mol_in, [])
    for state, at in (('S0', run.mol0), ('S1', end), ('T1', end)):
        assert np.array_equal(read[state].mol.atom_coords(), at.atom_coords())


def test_the_three_stages_and_the_rates_that_read_them(tmp_path):
    """R0 stands in for the walked minima: a Hessian needs no minimum. The
    rates do: planar formaldehyde is a saddle of S1, and they refuse it."""
    run = run_at_r0(tmp_path, declaration(
        *ANALYTIC, '--ground', 'rpa', '--scf', 'df', '--tda',
        qp_states='admitted'))
    manifold, _ = run.reference()
    surfaces = {'S0': run.ground_surface(run.mol0),
                'S1': manifold.surface(run.s_key),
                'T1': manifold.surface(run.t_key)}
    for stage, state, key in (('s1', 'S1', run.s_key), ('t1', 'T1', run.t_key)):
        run.write_walked(stage, run.mol0, {}, key[1], surfaces[state])
        run.write(stage, {'props': {'coords_bohr': run.mol0.atom_coords()}})
    records = {'S0': stages.ground_modes(run),
               'S1': stages.excited_modes(run, 'hess_s1'),
               'T1': stages.excited_modes(run, 'hess_t1')}
    h = NUCLEAR_FD_STEP
    for state, record in records.items():
        ends = [np.asarray(surfaces[state].total_gradient(
            displaced(run.mol0, along_the_bond(run.mol0, sign * h)))[0])
            for sign in (1, -1)]
        column = (ends[0] - ends[1]) / (2 * h)
        worst = np.abs(np.asarray(record['hess'])[1, :, 2, :] - column).max()
        print(f'{state}: column against central differences {worst:.2e} '
              f'Ha/Bohr^2')
        assert worst < FD_BAR
        assert record['route'] == 'analytic'
    own = stages.own_hessians(run, {'hess': records['S0']})
    assert not own.tddft
    with pytest.raises(RateRefused, match='S1: imaginary modes'):
        own.read(run.mol_in, [])
    s0 = np.asarray(records['S0']['hess'])
    read = replace(own, hessians=dict.fromkeys(own.hessians, s0)).read(
        run.mol_in, [])
    for state, record in records.items():
        assert np.array_equal(read[state].mol.atom_coords(),
                              run.mol0.atom_coords())
        assert record['info']['translation'] < 5e-5


def along_the_bond(mol, h):
    """The displacement of atom 1 along z by h."""
    step = np.zeros((mol.natm, 3))
    step[1, 2] = h
    return step
