"""At an equilibrium scheme-B minimum E_0 and the emission stand on the
vertical chain's surface: E_0 is that chain's ground energy whatever the
walk-vs-vertical gap, omega of the walked state is the emission itself, and
the energies the adiabatic numbers read stay on the walk's surface."""
import pytest

from src.photophysics.stages import equilibrium_minimum_props

VERTICAL_G = -100.250
EMISSION = 0.100
#: Ha: the walk's G_eq above the vertical's (69 meV seen at a T1 minimum)
GAP = 2.53e-3
PROPS = {'e0': -1.0, 'omega': {'S1': 0.12, 'T1': 0.10, 'T2': 0.13}}


def props_at(gap):
    return equilibrium_minimum_props(dict(PROPS), 'T1', VERTICAL_G + gap,
                                     VERTICAL_G, EMISSION)


def test_e0_does_not_carry_the_walk_vs_vertical_gap():
    assert props_at(GAP)['e0'] == pytest.approx(VERTICAL_G - EMISSION,
                                                abs=1e-12)
    assert props_at(0.0)['e0'] == pytest.approx(props_at(GAP)['e0'],
                                                abs=1e-12)


def test_the_emission_is_omega_of_the_walked_state_on_any_gap():
    for gap in (0.0, GAP, -GAP):
        assert props_at(gap)['omega']['T1'] == pytest.approx(EMISSION,
                                                             abs=1e-12)


def test_energies_stay_on_the_walk_surface():
    out = props_at(GAP)
    assert out['energy']['T1'] == pytest.approx(VERTICAL_G + GAP, abs=1e-12)
    # the splittings of the property field ride on that anchor
    assert out['energy']['T2'] - out['energy']['T1'] == pytest.approx(
        0.03, abs=1e-12)
    assert out['omega']['T2'] - out['omega']['T1'] == pytest.approx(
        0.03, abs=1e-12)
