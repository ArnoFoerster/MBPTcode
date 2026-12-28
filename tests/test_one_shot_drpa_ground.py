"""The one-shot state-specific scheme on the dRPA ground state
(`gradients.gwbse.one_shot_solvation`, `one_shot_force`): water/cc-pVDZ on
BHandHLYP (density fitted), G1 factors, Tamm-Dancoff, the charges those of the
Kohn-Sham density.

  * S0, S1 and T1 in toluene and in a strongly polar continuum, on the
    self-energy continued from the imaginary axis and on the pole model: the
    force along a random direction is the five-point difference of the
    surface's energy; S1 of the full BSE and T1 on the density-fitted factor
    too. The excited states' energy holds the cross term of the correction in
    the charges the excitation moves.
  * On the density-fitted factor the correction is that of the density-fitted
    ground chain.
  * The same on the surfaces a photophysics run walks, on the
    interpolated-exchange mean field (`scheme_b_force_gate`).
  * Without a medium the surface is the gas phase's dRPA one.
  * The ground state's own surface is the G_0 of the excited states', the
    reference's free energy and the correction E_0 - E_ref in its charges.
  * The double-counting skeleton without its shared terms is the difference of
    the two mean fields' skeletons, on a global and a range-separated hybrid.

Run: python -m pytest tests/test_one_shot_drpa_ground.py
"""
import numpy as np
import pytest

from src.environments.reaction_field import NoMedium
from src.environments.solvent_vocabulary import ONE_SHOT
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.exchange_double_counting import (
    double_counting_force, exx_double_counting_skeleton)
from tests.one_shot_cases import (continuum, density_fitted, evaluated,
                                  excited)
from tests.scheme_b_force_gate import FORCE_BAR as GATE_BAR
from tests.scheme_b_force_gate import force_gate
from tests.test_gwbse_solvation_loop import molecule
from tests.test_isdf_mean_field_gradient import mean_field
from tests.test_one_shot_force import (CONTINUED, FORCE_BAR, SWITCHED,
                                       against_differences, settings, surface)

XC = 'bhandhlyp'
RPA = ('--ground', 'rpa', '--hessian', 'numerical', '--hessian-grid', 'G3',
       '--reference', XC)


def polar(mol):
    return continuum(mol, 78.4, 1.78)


@pytest.fixture(scope='module')
def mol():
    return molecule()


@pytest.mark.parametrize('spin, tda, qp, medium', [
    (None, True, None, None), (None, True, None, polar),
    ('singlet', True, CONTINUED, None), ('triplet', True, CONTINUED, None),
    ('singlet', True, CONTINUED, polar), ('triplet', True, CONTINUED, polar),
    ('singlet', True, SWITCHED, None), ('singlet', False, SWITCHED, polar)])
def test_the_force_is_the_derivative(mol, spin, tda, qp, medium):
    diag = against_differences(
        mol, surface(mol, spin, tda, settings(mol, qp), medium=medium, xc=XC,
                     ground='rpa'), FORCE_BAR)
    if spin is None:
        assert 'cross' not in diag
        return
    print(f'cross term {diag["cross"]:.3e}, left out '
          f'{diag["ground_polarization"]:.3e} Ha')
    assert abs(diag['cross']) > 1e-6 and diag['ground_polarization'] < 0


def test_a_triplet_on_the_fitted_factor(mol):
    surf = surface(mol, 'triplet', True, xc=XC, ground='rpa',
                   build_chain=density_fitted('frequency'))
    diag = against_differences(mol, surf, FORCE_BAR)
    separable = surface(mol, 'triplet', True, xc=XC, ground='rpa')
    separable.total_energy(mol)
    cross = separable.last['result'].info['cross']
    print(f'cross term {diag["cross"]:.4e}, separable {cross:.4e} Ha')
    assert abs(diag['cross'] - cross) < 0.05 * abs(cross)


def test_the_correction_on_the_fitted_factor_is_its_ground_chains(mol):
    field = continuum(mol)
    state = excited(mol, field, 'triplet', density_fitted('frequency'),
                    ground='rpa')
    parts = evaluated(state, field)['ground']
    chain = DFRPAGroundStateChain(
        mol, None, numerics=state.numerics, mf=state.mf,
        factorization=state.chain.factorization)
    want, e_c = chain.correction(mol, state.mf)
    assert abs(parts['correction'] - want) < 1e-9
    assert abs(parts['e_c'] - e_c) < 1e-9


@pytest.mark.parametrize('kind', ['S0', 'singlet', 'triplet'])
def test_the_force_of_a_run_on_the_interpolated_exchange(tmp_path, kind):
    force_gate(tmp_path, 'water', 'isdf', ONE_SHOT, 'tda', kind, extra=RPA,
               bar=10 * GATE_BAR)


@pytest.mark.parametrize('spin', [None, 'singlet', 'triplet'])
def test_without_a_medium_it_is_the_gas_phase(mol, spin):
    got, want = (surface(mol, spin, True, medium=NoMedium, xc=XC,
                         ground='rpa', one_shot=on).total_gradient(mol)
                 for on in (True, False))
    assert abs(got[1] - want[1]) < 1e-10
    assert np.abs(got[0] - want[0]).max() < 1e-8


def test_the_ground_states_surface_is_the_excited_states_g_0(mol):
    ground, state = (surface(mol, spin, True, xc=XC, ground='rpa')
                     for spin in (None, 'triplet'))
    g_0, g = ground.total_energy(mol), state.total_energy(mol)
    record = state.last['result'].info
    parts = record['ground']
    assert abs(record['G_0'] - g_0) < 1e-10
    assert record['G_0'] == parts['G_ref'] + parts['correction']
    assert parts['G_ref'] == state.last_ground['result'].energy
    # the correlation energy and the exchange the functional left out
    assert parts['e_c'] < 0 and parts['correction'] != parts['e_c']
    assert g == record['equilibrium']['G'] == pytest.approx(
        record['G_0'] + record['omega'] + record['equilibrium']['term']
        + record['cross'], abs=1e-11)
    assert ground.last['result'].info['ground'] == pytest.approx(parts)
    assert not {'ground', 'cross'} & set(_record_on_the_reference(mol))


def _record_on_the_reference(mol):
    surf = surface(mol, 'triplet', True, xc=XC)
    surf.total_energy(mol)
    return surf.last['result'].info


@pytest.mark.parametrize('xc', [XC, 'lrc-wpbeh'])
def test_the_double_counting_skeleton_without_its_shared_terms(xc):
    mf = mean_field(xc)
    got, want = double_counting_force(mf), exx_double_counting_skeleton(mf)
    print(f'\n{xc}: {np.abs(got - want).max():.1e} of {np.abs(want).max():.1e}')
    assert np.abs(got - want).max() < 1e-9
