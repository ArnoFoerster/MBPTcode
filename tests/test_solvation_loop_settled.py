"""A solvation loop whose energy alone is taken stops once its G has settled
at the state's own noise floor; a loop whose force or density is taken never
does (src.environments.solvation_loop, Convergence; `settled_tolerances`).

A synthetic medium of one site (`test_solvation_loop_starts.Field`, q = -k d)
and a model whose density converges to a fixed point but whose every call
carries the jitter of an SCF converged to conv_tol: its density off by
+-DQ_JITTER and its energy by +-E_JITTER, alternating call by call. The
charges then never change by less than about 2 DQ_JITTER, above loop_tol_q,
however long the loop runs; G changes by about 2 E_JITTER.

  * with settle (|dG| below 3 x the SCF's conv_tol on two consecutive
    cycles, max|dq| below 10 x loop_tol_q) the loop converges within a few
    cycles, G within 1e-9 Ha of the fixed point's;
  * without it, the default, the same loop runs to its tolerances: it never
    converges (it stalls and stops unconverged, flagged), so a loop whose
    force or density is taken never stops at the settled bars;
  * the vertical energies' four loops settle; with settle=False their
    equilibrium loops run to the tolerances and do not converge;
  * no loop under src/gradients (surfaces, walks, the loop response's
    callers) and not the loop response itself asks to settle;
  * a loop that reaches its tolerances cleanly (the two-state model of the
    starts test) ends at the same cycle with the same G and charges, to the
    bit, with or without settle.

Run: python -m pytest -q tests/test_solvation_loop_settled.py
"""
import ast
import inspect
import warnings
from pathlib import Path

import numpy as np

from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl
from tests.test_solvation_loop_starts import Field, Model, Result

#: the state's density and energy jitter, an SCF at conv_tol 1e-10
DQ_JITTER, E_JITTER = 2e-9, 5e-11
#: the fixed point of the noiseless model: d* = 0.4 / (1 + 0.5)
D_STAR = 0.4 / 1.5


class Jittering:
    """E(q) = -0.3 + 0.4 q + 0.25 q^2 with its density dE/dq = 0.4 + 0.5 q,
    so G = E(q) + q^2 / 2 is stationary at the fixed point q* = -D_STAR;
    every call off by +-DQ_JITTER in the density and +-E_JITTER in the
    energy, alternating."""

    def __init__(self):
        self.calls = 0

    def __call__(self, h, e):
        q = float(h[0, 0])
        sign = 1.0 if self.calls % 2 == 0 else -1.0
        self.calls += 1
        d = 0.4 + 0.5 * q + sign * DQ_JITTER
        return Result(-0.3 + 0.4 * q + 0.25 * q * q + e + sign * E_JITTER,
                      np.array([[d]]))


def numerics():
    """The production loop tolerances on an SCF at conv_tol 1e-10."""
    return Numerics(solvent={'loop_tol_q': 1e-9, 'loop_tol_energy': 1e-10},
                    scf={'conv_tol': 1e-10})


def g_star():
    """G at the noiseless fixed point: E(q*) + q*^2 / 2 (k = 1)."""
    q_star = -D_STAR
    return -0.3 + 0.4 * q_star + 0.75 * q_star ** 2


def test_a_loop_at_its_noise_floor_converges_once_g_has_settled():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = sl.equilibrate(Jittering(), Field(), numerics=numerics(), settle=True)
    assert r.converged and not r.stopped_early
    assert len(r.history) <= 8
    assert abs(r.energy - g_star()) < 1e-9


def test_a_loop_whose_force_is_taken_never_settles():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = sl.equilibrate(Jittering(), Field(), numerics=numerics())
    assert not r.converged
    assert 'solvation_loop_not_converged' in [f['flag'] for f in r.flags]


def test_the_vertical_energies_loops_settle():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        on = sl.vertical_energies(Jittering, Jittering, Field(), numerics=numerics())
        off = sl.vertical_energies(Jittering, Jittering, Field(), numerics=numerics(),
                                   settle=False)
    assert all(r.converged for r in on['loops'].values())
    assert abs(on['G']['eq_ground'] - g_star()) < 1e-9
    # the equilibrium loops (static response, k = 1) carry the full jitter;
    # the non-equilibrium ones answer in the fast charges (k = 0.5) only
    assert not off['loops']['eq_ground'].converged
    assert not off['loops']['eq_state'].converged


def _settling_calls(path):
    """Lines of the calls of equilibrate / equilibrate_starts in the file at
    `path` that pass settle other than a literal False."""
    tree = ast.parse(Path(path).read_text())
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, 'attr', getattr(node.func, 'id', None))
        if name not in ('equilibrate', 'equilibrate_starts'):
            continue
        for kw in node.keywords:
            if kw.arg == 'settle' and not (isinstance(kw.value, ast.Constant)
                                           and kw.value.value is False):
                out.append(node.lineno)
    return out


def test_no_force_feeding_loop_asks_to_settle():
    root = Path(__file__).resolve().parents[1]
    found = {str(p.relative_to(root)): _settling_calls(p)
             for p in sorted((root / 'src' / 'gradients').rglob('*.py'))}
    assert not {k: v for k, v in found.items() if v}
    # the loop response (forces of the ground state's loop) runs to its tolerances
    src = inspect.getsource(sl.loop_response_by_difference)
    assert 'settle' not in src


def test_a_clean_loop_is_unchanged():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        new = sl.equilibrate(Model(), Field(), numerics=numerics(), settle=True)
        old = sl.equilibrate(Model(), Field(), numerics=numerics())
    assert new.converged and old.converged
    assert len(new.history) == len(old.history)
    assert new.energy == old.energy
    assert np.array_equal(new.q, old.q)


def test_the_settled_bars_follow_the_scf_and_the_loop():
    num = numerics()
    energy, q = sl.settled_tolerances(num)
    assert energy == max(num.solvent.loop_tol_energy, 3.0 * num.scf.conv_tol)
    assert q == 10.0 * num.solvent.loop_tol_q
