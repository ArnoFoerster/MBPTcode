"""The clocks of a solvation loop (`timing.set_cycle`, `loop_cycles`): the
S1 loop of water/cc-pVDZ in toluene (GW-BSE, G1 grid, as test_gwbse_solvation_loop)
sums, per loop cycle, the stages that ran in it ('solvation_state',
'solvation_charges', the chain's 'forward' with its quasiparticle, Casida and
SCF parts, and the relaxed density's part of the reverse pass,
'excitation_gradient'), and its force clocks 'solvation_force' with the rest
of the reverse pass inside it, outside any cycle. The clocks change no
number: G, the charges and the force are bit for bit those with the clocks
removed (`timing.CLOCKED_STAGES` emptied).

Run: pytest tests/test_stage_walls_loop.py
"""
import numpy as np

from src.Base.utils import timing
from src.environments import solvation_loop as sl

from test_gwbse_solvation_loop import loop, molecule, setup


def evaluate():
    mol = molecule()
    field, state = setup(mol, 'singlet')
    r = loop(state, field)
    assert r.converged
    return r, sl.force(state, field, r)


def test_the_loop_cycles_are_clocked_and_the_clocks_move_no_number(monkeypatch):
    timing.reset_stage_walls()
    r, F = evaluate()
    walls, cycles = timing.stage_walls(), timing.cycle_walls()
    # S0's loop first (the start of the excited loop), then S1's
    assert {e['loop'] for e in cycles} == {1, 2}
    assert [e['cycle'] for e in cycles if e['loop'] == 2] == list(
        range(1, len(r.history) + 1))
    for e in cycles:
        assert e['solvation_state'] > 0.0 and e['solvation_charges'] > 0.0
    # a stage the cycles hold is the sum over them, up to the stages run
    # outside a cycle (the gas call, the force)
    assert walls['solvation_state'] >= sum(e['solvation_state'] for e in cycles) - 1e-9
    # the force is outside every cycle and holds the reverse pass
    assert walls['solvation_force'] > 0.0
    assert all('solvation_force' not in e for e in cycles)
    assert walls['excitation_gradient'] > 0.0
    # the reverse pass runs in the cycles' relaxed densities and the force
    assert walls['excitation_gradient'] <= (walls['solvation_force']
                                            + walls['solvation_state'] + 1e-3)
    assert all(e.get('excitation_gradient', 0.0) <= e['solvation_state'] + 1e-3
               for e in cycles)
    assert walls['forward'] > 0.0 and walls['t_qp'] > 0.0
    monkeypatch.setattr(timing, 'CLOCKED_STAGES', ())
    r0, F0 = evaluate()
    assert r.energy == r0.energy
    assert np.array_equal(r.q, r0.q)
    assert np.array_equal(F, F0)
