"""A state-specific solvation loop that cycles or stays flat goes on damped,
and stops before its cycle cap where it stalls again
(src.environments.solvation_loop.equilibrate, `loop_stalled`).

A loop stalls when its smallest max|dq| over the last
SOLVATION_LOOP_STALL_CYCLES cycles does not fall, or falls too slowly to reach
tol_q inside its cap; the first time it goes on with damped steps
(SOLVATION_LOOP_DAMPING, in a fresh DIIS), the second time it stops. A synthetic medium of one site (`test_solvation_loop_starts.Field`, q = -k d)
and a model with no self-consistent solution: its density is 1.0 where
q > -0.5 and 0.1 below, so the charges it answers always lie on the other
side, and max|dq| never falls below 0.4.

  * the loop goes on damped after cycle SOLVATION_LOOP_STALL_CYCLES + 1 and
    stops at cycle 2 SOLVATION_LOOP_STALL_CYCLES + 2, before its cap of 30,
    unconverged, its last cycle returned; it warns (SolvationNotConverged)
    and flags 'solvation_loop_damped', 'solvation_loop_cycling' (naming the
    cycles and their max|dq|) and 'solvation_loop_not_converged';
  * the log gets one line per cycle, the switch and the stop;
  * a loop that stalls and then has a fixed point (the flipping model, then
    the two-state one) converges on the damped steps, to one of that
    model's fixed points, flagged
    'solvation_loop_damped' and nothing else;
  * a loop that converges (the two-state model of the starts test, from the
    gas-phase start) is the plain loop, G and charges to the bit, with no
    flag; `loop_stalled` says nothing on a history falling a decade a cycle,
    on one creeping at 0.8 a cycle that reaches tol_q inside its cap, or on
    one below tol_q, and names the window of a flat one and of a creeping one
    whose cap leaves too few cycles.

Run: python -m pytest -q tests/test_solvation_loop_stall.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.numerics.constants import (SOLVATION_LOOP_MAX_CYCLE,
                                         SOLVATION_LOOP_STALL_CYCLES)
from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl
from tests.test_solvation_loop_starts import Field, Model, Result


class Flipping:
    """Density 1.0 where q > -0.5, else 0.1: no fixed point."""

    def __call__(self, h, e):
        q = float(h[0, 0])
        d = 1.0 if q > -0.5 else 0.1
        return Result(q * d + e, np.array([[d]]))


def test_a_cycling_loop_stops_before_its_cap():
    lines = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = sl.equilibrate(Flipping(), Field(), numerics=Numerics(),
                           log=lines.append)
    assert not r.converged and not r.stopped_early
    assert len(r.history) == 2 * SOLVATION_LOOP_STALL_CYCLES + 2
    assert len(r.history) < SOLVATION_LOOP_MAX_CYCLE
    names = [f['flag'] for f in r.flags]
    assert 'solvation_loop_damped' in names
    assert 'solvation_loop_cycling' in names
    assert 'solvation_loop_not_converged' in names
    assert any(issubclass(w.category, sl.SolvationNotConverged)
               for w in caught)
    cycles = [x for x in lines if x.startswith('solvation cycle')]
    assert len(cycles) == len(r.history)
    assert any(x.startswith('solvation loop damped from cycle '
                            f'{SOLVATION_LOOP_STALL_CYCLES + 1}') for x in lines)
    assert any(x.startswith('solvation loop stopped') for x in lines)


class FlippingThenSettling:
    """The flipping model for its first SOLVATION_LOOP_STALL_CYCLES + 1
    calls, the two-state model (fixed point q = -0.01) after them."""

    def __init__(self):
        self.calls, self.flip, self.settle = 0, Flipping(), Model()

    def __call__(self, h, e):
        self.calls += 1
        if self.calls <= SOLVATION_LOOP_STALL_CYCLES + 1:
            return self.flip(h, e)
        return self.settle(h, e)


def test_a_stalled_loop_converges_on_damped_steps():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = sl.equilibrate(FlippingThenSettling(), Field(), numerics=Numerics())
    assert r.converged and not r.stopped_early
    # a fixed point of the two-state model: from where the flipping left the
    # charges, its more polar one
    assert abs(r.energy - (-0.3)) < 1e-12
    assert [f['flag'] for f in r.flags] == ['solvation_loop_damped']
    assert any(issubclass(w.category, sl.SolvationNotConverged) for w in caught)


def test_a_converging_loop_is_untouched():
    with warnings.catch_warnings():
        warnings.simplefilter('error', sl.SolvationNotConverged)
        r = sl.equilibrate(Model(), Field(), numerics=Numerics())
    assert r.converged and abs(r.energy - (-0.005)) < 1e-12
    assert not [f for f in r.flags if f['flag'].startswith('solvation_loop')]


def solvent(tol_q, max_cycle):
    return Numerics(solvent={'loop_tol_q': tol_q,
                             'loop_max_cycle': max_cycle}).solvent


def test_the_stall_rule():
    tol, cap = 1e-9, 30
    falling = [(k, 0.0, 10.0 ** -k) for k in range(1, 9)]
    assert sl.loop_stalled(falling, 0, solvent(tol, cap)) is None
    # flat: it cannot reach tol_q in the cycles its cap leaves
    flat = [(1, 0.0, 1.0)] + [(k, 0.0, 0.5) for k in range(2, 11)]
    why = sl.loop_stalled(flat, 0, solvent(tol, cap))
    assert why is not None and 'cycles 3-10' in why
    level = [(k, 0.0, 0.5) for k in range(1, 11)]
    assert 'did not fall' in sl.loop_stalled(level, 0, solvent(tol, cap))
    # cycles before a rebuilt surface do not count
    assert sl.loop_stalled(flat, 5, solvent(tol, cap)) is None
    # slow but in time (a scheme-B loop near its tolerance, 0.8 a cycle):
    # it goes on; the same rate with too few cycles left is stopped
    creeping = [(k, 0.0, 1e-7 * 0.8 ** k) for k in range(1, 13)]
    assert sl.loop_stalled(creeping, 0, solvent(tol, cap)) is None
    why = sl.loop_stalled(creeping, 0, solvent(tol, 15))
    assert why is not None and 'its cap leaves 3' in why
    # below tol_q already (waiting on G): it goes on
    assert sl.loop_stalled(level, 0, solvent(1.0, cap)) is None


if __name__ == '__main__':
    sys.exit(__import__('pytest').main([__file__, '-q', '-p', 'no:cacheprovider']))
