"""The outside-curve continuation, the switched pairs and the off-diagonal
window of a quasiparticle forward are clocked (`timing.CLOCKED_STAGES`): each
announces its start and end with the wall clock and its seconds, and its sum
is read from `timing.stage_walls()`, so a force timing can subtract it. The
clock changes no number.

Water/cc-pVDZ, the record's RHF, `outside_scissor='curve'` (the curve is
built at the first forward): the energy and force with the clocks equal, bit
for bit, those with the clocks removed.

Run: pytest tests/test_stage_walls.py
"""
import re

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.Base.utils import timing
from src.gradients.gwbse.excited_state import ExcitedStateChain

from test_outside_scissor import molecule, scf_factory
from tests.isdf_test_grid import g1_numerics


def energy_and_force():
    mol = molecule('water')
    chain = ExcitedStateChain(
        mol, scf_factory, mf=scf_factory(mol),
        numerics=g1_numerics(mol, Numerics(qp={'outside_scissor': 'curve'})))
    grad, energy, _ = chain.total_gradient(mol)
    return float(np.ravel(energy)[0]), np.array(grad), chain


@pytest.fixture(scope='module')
def clocked():
    lines = []
    timing.reset_stage_walls()
    timing.announce_stages(lines.append, timing.CLOCKED_STAGES)
    try:
        e, g, chain = energy_and_force()
    finally:
        timing.announce_stages(None, ())
    return e, g, lines, timing.stage_walls()


def test_the_curve_is_announced_with_the_wall_clock_and_summed(clocked):
    _, _, lines, walls = clocked
    start = [x for x in lines if x.startswith('outside_curve started at ')]
    end = [x for x in lines if x.startswith('outside_curve done at ')]
    assert len(start) == len(end) == 1
    assert re.fullmatch(r'outside_curve started at \d{4}-\d\d-\d\d \d\d:\d\d:\d\d',
                        start[0])
    assert re.fullmatch(r'outside_curve done at \d{4}-\d\d-\d\d \d\d:\d\d:\d\d, '
                        r'[\d.]+ s', end[0])
    assert walls['outside_curve'] > 0.0


def test_every_clocked_stage_is_in_the_walls_and_none_is_negative(clocked):
    walls = clocked[3]
    assert set(walls) == set(timing.CLOCKED_STAGES)
    assert all(v >= 0.0 for v in walls.values())


def test_a_stage_that_did_not_run_reads_zero_after_a_reset():
    timing.reset_stage_walls()
    assert timing.stage_walls() == {k: 0.0 for k in timing.CLOCKED_STAGES}


def test_the_clocks_move_no_number(clocked, monkeypatch):
    e, g, _, _ = clocked
    monkeypatch.setattr(timing, 'CLOCKED_STAGES', ())
    e0, g0, _ = energy_and_force()
    assert e == e0
    assert np.array_equal(g, g0)


def test_the_forward_and_its_parts_are_clocked_and_nest(clocked):
    walls = clocked[3]
    for key in ('forward', 't_qp', 't_screening', 't_factors', 't_casida',
                'outside_scissor', 'qp_sigma', 't_qp_backward',
                't_bse_backward', 't_multiplier'):
        assert walls[key] > 0.0, key
    # the walls that are inside another on every route
    for parent, children in (
            ('forward', ('t_factors', 't_screening', 't_qp', 'outside_scissor')),
            ('outside_scissor', ('outside_curve',))):
        for child in children:
            assert walls[child] <= walls[parent] + 1e-3, (child, parent)


def test_nesting_names_only_clocked_stages():
    names = set(timing.NESTING) | {c for v in timing.NESTING.values() for c in v}
    assert names <= set(timing.CLOCKED_STAGES)
    assert len(set(timing.CLOCKED_STAGES)) == len(timing.CLOCKED_STAGES)


def test_a_loop_cycle_sums_its_own_stages():
    timing.reset_stage_walls()

    @timing.loop_cycles
    def loop():
        for cycle in (1, 2):
            timing.set_cycle(cycle)
            with timing.stage(None, 'solvation_state'):
                pass
            if cycle == 2:
                with timing.stage(None, 'loop_calibration_force'):
                    pass
    loop()
    loop()
    with timing.stage(None, 'solvation_force'):
        pass
    entries = timing.cycle_walls()
    assert [(e['loop'], e['cycle']) for e in entries] == [(1, 1), (1, 2),
                                                          (2, 1), (2, 2)]
    assert 'loop_calibration_force' not in entries[0]
    assert 'loop_calibration_force' in entries[1]
    # a stage outside a cycle is in the sums alone
    assert all('solvation_force' not in e for e in entries)
    assert timing.stage_walls()['solvation_force'] > 0.0
    assert timing.stage_walls()['solvation_state'] >= sum(
        e['solvation_state'] for e in entries) - 1e-9
    timing.reset_stage_walls()
    assert timing.cycle_walls() == []
