"""A loop tied to the gradient stops only once its charges stopped moving
(`SolvatedSurface._tied`, LOOP_TIED_Q_FLOOR).

An early stop leaves G dependent on the loop's start charges: a walk's tied
loop stopped at max|dq| 8e-4 e sat 3e-5 Ha above the loop converged from
the same start at every trial of one point, however short the step, and the
walk stalled there. So the tied stop needs both its force estimate at most
the bar and the cycle's largest charge change at most LOOP_TIED_Q_FLOOR.

  * an estimate below the bar with max|dq| above the floor goes on;
  * the same estimate with max|dq| at the floor stops;
  * an estimate above the bar goes on whatever max|dq| is.

Run: python -m pytest -q tests/test_tied_loop_floor.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto

from src.Base.numerics.constants import LOOP_TIED_Q_FLOOR
from src.Base.numerics.numerics import Numerics
from src.gradients import solvated_surface
from src.gradients.solvated_surface import SolvatedSurface


def stop_with(monkeypatch, estimate, bar=1e-3):
    monkeypatch.setattr(solvated_surface.sl, 'residual_force',
                        lambda field, dm, q, q_new: estimate)
    mol = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    surface = SolvatedSurface(mol, lambda m: None, lambda m, f: None,
                              final_grad_max=3e-4, numerics=Numerics())
    surface._kappa = 1.0
    return surface._tied(None, bar, [])


def test_the_tied_stop_waits_for_the_charges(monkeypatch):
    r = types.SimpleNamespace(dm_eff=None)
    q = np.zeros(3)
    stop = stop_with(monkeypatch, 1e-4)
    assert not stop(1, q, q + np.array([0.0, 3 * LOOP_TIED_Q_FLOOR, 0.0]), r)
    assert stop(2, q, q + np.array([0.0, -LOOP_TIED_Q_FLOOR, 0.0]), r)
    stop = stop_with(monkeypatch, 1e-2)
    assert not stop(3, q, q, r)


if __name__ == '__main__':
    sys.exit(__import__('pytest').main([__file__, '-q', '-p', 'no:cacheprovider']))
