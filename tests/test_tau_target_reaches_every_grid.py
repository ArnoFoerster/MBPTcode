"""`quadrature.tau_target` sizes every imaginary-time grid of a GW-BSE surface
that is left to size itself, and the surface factory lets it through.

Water/cc-pVDZ Hartree-Fock on the G1 grid. What is gated:
  * the static screening's grid of an `ExcitedStateChain` and the time grid of
    an `RPAGroundStateChain` hold the minimax count of the target asked for,
    at the default the one they always held, and a count given by name stays;
  * both halves of a dRPA + BSE surface built by `potential_energy_surface`
    follow one target;
  * the sizes of the space-time self-energy's axes (`ntau_st`, `nfreq_st`,
    `w0_gl`) are read, and handed on, by every route that takes a self-energy
    there: the continued one, the one at zero frequency, the conventional
    Pade solve of the set, of the outside curve and of the adaptive selection
    (which alone read `npade`), named by the settings or by the entry point's
    own axes; and refused by name on the pole model and on the exact poles
    with the tiers beyond the set, which take none;
  * the density-fitted rows with chi0 summed in frequency, which have no time
    grid of their own, refuse `tau_target` unless their self-energy has one;
  * the conventional solve of a chain is handed the sizes asked for.

Run: python -m pytest tests/test_tau_target_reaches_every_grid.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerics.constants import (CONTINUATION_ROUTE,
                                         DEFAULT_TAU_TARGET,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.numerics.numerics import Numerics
from src.SingleReference.LinearResponse.space_time import (
    minimax_points_for_bse, static_screening_grid)
from src.gradients.gwbse import qp_set, surface_factory
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.surface_factory import (find_row, numerics_read_by,
                                                 potential_energy_surface,
                                                 refuse_unread_numerics)
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.isdf_test_grid import g1_numerics, g1_numerics_d
from tests.molecules import WATER_ROUNDED
from tests.reference_scf import rhf_tight_default_cycles

LOOSE = 1e-6
AXES = {'ntau_st': 20, 'nfreq_st': 24, 'w0_gl': 0.7}
#: a tabulated time grid no automatic count of this file asks for
GIVEN = 34
ROUTE = 'qp.residue_route'


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    return mol, rhf_tight_default_cycles(mol)


def points(mf, target):
    return minimax_points_for_bse(mf.mo_energy, mf.mol.nelectron // 2,
                                  tau_target=target)[0]


def numerics(mol, **quadrature):
    return g1_numerics(mol, Numerics(quadrature=quadrature))


@pytest.mark.parametrize('cls, count', ((ExcitedStateChain, 'ntau_w'),
                                        (RPAGroundStateChain, 'ntau')))
def test_a_chains_grid_is_sized_at_the_target_asked_for(water, cls, count):
    mol, mf = water

    def held(**quadrature):
        return getattr(cls(mol, rhf_tight_default_cycles, mf=mf,
                           numerics=numerics(mol, **quadrature)), count)
    assert points(mf, LOOSE) < points(mf, DEFAULT_TAU_TARGET)
    assert held() == points(mf, DEFAULT_TAU_TARGET)
    assert held(tau_target=LOOSE) == points(mf, LOOSE)
    assert points(mf, DEFAULT_TAU_TARGET) != GIVEN
    assert held(tau_target=LOOSE, ntau_w=GIVEN) == GIVEN


def test_the_static_screenings_grid_is_the_shared_one(water):
    mol, mf = water
    chain = ExcitedStateChain(mol, rhf_tight_default_cycles, mf=mf,
                              numerics=numerics(mol, tau_target=LOOSE))
    shared = static_screening_grid(mf.mo_energy, chain.nocc, tau_target=LOOSE)
    assert chain.w_grid.ntau == chain.ntau_w == shared.ntau
    np.testing.assert_array_equal(chain.w_grid.tau_points, shared.tau_points)
    np.testing.assert_array_equal(chain.w_grid.cosft_wt, shared.cosft_wt)


def test_both_halves_of_a_surface_follow_one_target(water):
    mol, mf = water
    surface = potential_energy_surface(
        mol, rhf_tight_default_cycles, mf=mf,
        ground_state=GroundState('rpa', 'hf'),
        excitation=Excitation('singlet'),
        numerics=numerics(mol, tau_target=LOOSE))
    want = points(mf, LOOSE)
    assert surface.excited.ntau_w == want and surface.ground.ntau == want


@pytest.fixture(scope='module')
def row():
    return find_row(GroundState('dft', 'hf'), Excitation('singlet'),
                    'space-time', 'isdf')


@pytest.mark.parametrize('qp', ({}, {'exact_poles': True}))
@pytest.mark.parametrize('field', sorted(AXES))
def test_the_pole_routes_refuse_the_imaginary_axis_sizes(row, field, qp):
    """The pole model, and the exact poles of the RPA, which take none."""
    asked = Numerics(qp=qp, quadrature={field: AXES[field]})
    with pytest.raises(TypeError, match=f'quadrature.{field}'):
        refuse_unread_numerics(row, asked, {})
    assert numerics_read_by(row, asked).quadrature == Numerics().quadrature


@pytest.mark.parametrize('qp, route, nodes', (
    [({'continued_points': 16}, {}, False),
     # the curve is read off the continued self-energy
     ({'continued_points': 16, 'outside_scissor': 'curve'}, {}, False),
     ({'continued_points': 16}, {'qp.select': QPStates(kind='adaptive')},
      True)]
    + [({'residue_route': r}, {}, False) for r in ZERO_FREQUENCY_ROUTES]
    + [({}, {ROUTE: r}, False) for r in ZERO_FREQUENCY_ROUTES]
    + [({'residue_route': CONTINUATION_ROUTE}, {}, True),
       ({}, {ROUTE: CONTINUATION_ROUTE}, True),
       ({'outside_scissor': 'curve'}, {}, True),
       ({'outside_scissor': 'curve', 'exact_poles': True}, {}, True),
       ({}, {'qp.select': QPStates(kind='adaptive')}, True)]))
def test_the_imaginary_axis_routes_read_them(row, qp, route, nodes):
    asked = Numerics(qp=qp, quadrature=dict(AXES, tau_target=LOOSE))
    refuse_unread_numerics(row, asked, {}, route)
    kept = numerics_read_by(row, asked, route).quadrature
    assert {k: getattr(kept, k) for k in AXES} == AXES
    assert kept.tau_target == LOOSE
    # the conventional solve's node count, which the others do not take
    fewer = Numerics(qp=qp, quadrature={'npade': 20})
    if nodes:
        refuse_unread_numerics(row, fewer, {}, route)
        assert numerics_read_by(row, fewer, route).quadrature.npade == 20
    else:
        with pytest.raises(TypeError, match='quadrature.npade'):
            refuse_unread_numerics(row, fewer, {}, route)


class Reached(Exception):
    """The self-energy was asked for; what it was handed is recorded."""


@pytest.mark.parametrize('case', ('set', 'curve', 'adaptive'))
def test_the_conventional_solve_is_handed_the_sizes(water, monkeypatch, case):
    mol, mf = water
    handed = []

    def spy(*args, numerics=None, **kwargs):
        handed.append(numerics.quadrature)
        raise Reached
    # the set's own solve, and the shifts of the curve and of the selection
    monkeypatch.setattr(qp_set, 'ac_quasiparticle_roots', spy)
    monkeypatch.setattr(qp_set, 'ac_quasiparticle_shifts', spy)
    sizes = Numerics(quadrature=dict(AXES, npade=20))
    states = {}
    if case == 'set':
        asked = g1_numerics_d(mol, sizes, residue_route=CONTINUATION_ROUTE)
    elif case == 'curve':
        asked = with_setting(g1_numerics(mol, sizes), 'qp.outside_scissor',
                             'curve')
    else:
        asked = g1_numerics(mol, sizes)
        states = {'qp_states': QPStates('adaptive')}
    surface = potential_energy_surface(
        mol, rhf_tight_default_cycles, mf=mf,
        ground_state=GroundState('dft', 'hf'),
        excitation=Excitation('singlet'), numerics=asked, **states)
    with pytest.raises(Reached):
        surface.energy(mol)
    got = handed[0]
    assert {k: getattr(got, k) for k in AXES} == AXES and got.npade == 20


def test_a_ground_state_row_reads_the_target_and_no_axis():
    row = find_row(GroundState('rpa', 'hf'), None, 'space-time', 'isdf')
    asked = Numerics(qp={'continued_points': 16},
                     quadrature=dict(AXES, tau_target=LOOSE))
    kept = numerics_read_by(row, asked).quadrature
    assert kept.tau_target == LOOSE
    assert not {f'quadrature.{k}' for k in AXES} & surface_factory.row_reads(
        row, asked)
    assert kept.ntau_st == Numerics().quadrature.ntau_st


@pytest.mark.parametrize('ground, excitation', (
    ('rpa', None), ('rpa', Excitation('singlet')),
    ('dft', Excitation('singlet'))))
def test_chi0_summed_in_frequency_has_no_time_grid_to_size(ground, excitation):
    asked = Numerics(quadrature={'tau_target': LOOSE})
    on_time, direct = (find_row(GroundState(ground, 'hf'), excitation, chi0,
                                'df') for chi0 in ('space-time',
                                                   'imagfrequency'))
    refuse_unread_numerics(on_time, asked, {})
    with pytest.raises(TypeError, match='quadrature.tau_target'):
        refuse_unread_numerics(direct, asked, {})
    if excitation is not None:
        curve = with_setting(asked, 'qp.outside_scissor', 'curve')
        refuse_unread_numerics(direct, curve, {})
    # the numbers of points of the same grids, whatever the self-energy reads
    for count in (('ntau_rpa',) if excitation is None
                  else ('ntau_w', 'ntau_gw')):
        for qp in ({}, {'outside_scissor': 'curve'}, {'continued_points': 16}):
            asked = Numerics(quadrature={count: 10},
                             qp=qp if excitation is not None else {})
            refuse_unread_numerics(on_time, asked, {})
            with pytest.raises(TypeError, match=f'quadrature.{count}'):
                refuse_unread_numerics(direct, asked, {})
