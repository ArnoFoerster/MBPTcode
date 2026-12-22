"""The analytic Hessian behind `surface_hessian(route='analytic')` and the
stages that take it (`--hessian analytic`, hess_s1, hess_t1).

  * on a density-fitted dRPA ground state it is the central differences'
    Hessian, symmetrized, with its checks in `info`;
  * a solvated surface, a STEOM root and a step beside it are refused;
  * a declaration refuses what the second derivative does not cover before
    the first SCF: a meta-GGA or VV10 reference, a solvent, the
    explicit residues, the S1 and T1 stages beside another S0 route;
  * hess, hess_s1 and hess_t1 on formaldehyde: each stage's Hessian has the
    column its surface's force differences give, and the three reach the
    Duschinsky block as the run's own.
"""
from dataclasses import replace

import numpy as np
import pytest

from src.Base.geometry.geometry import displaced
from src.Base.numerics.constants import NUCLEAR_FD_STEP
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.steom_adjoint import STEOMSurface
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.surface import MissingIngredient
from src.photophysics import stages
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.rate_models import RateRefused
from src.photophysics.records import StageRefused
from src.properties.hessian import surface_hessian
from src.properties.optimize import cartesian_hessian
from tests.photophysics_cases import declaration, run_at_r0
from tests.test_df_drpa_hessian import RI
from tests.test_drpa_hessian import kohn_sham, water

ANALYTIC = ('--hessian', 'analytic', '--reference', 'pbe0')
#: Ha/Bohr^2: the central differences' own h^2 error at NUCLEAR_FD_STEP.
FD_BAR = 2e-5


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
        surface_hessian(object.__new__(SolvatedSurface), water(),
                        route='analytic')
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
