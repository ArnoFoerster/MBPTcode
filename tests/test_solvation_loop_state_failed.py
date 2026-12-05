"""A state that breaks in its own equilibrium loop loses the emission, not
the absorption, and a loop that diverges under DIIS goes on damped
(src.environments.solvation_loop: Vertical energies, `loop_diverging`).

A synthetic medium of one site (`test_solvation_loop_starts.Field`, q = -k d)
and two-state models (`test_solvation_loop_starts.Model`). The excited
state's first model -- the one its equilibrium loop runs on -- raises a
`StepFailed` at its second call, as a GW-BSE state does where its
strengthened field gives the Casida problem an imaginary root
(nitropyridine N-oxide's S2 in water, cc-pVTZ).

  * `vertical_energies` returns: the absorption is the one a state that does
    not break gives, to the bit; the emission and the two loops it needs are
    NaN; both carry 'solvation_loop_state_failed';
  * `state_specific.vertical`, the caller of every scheme-B vertical,
    returns too: before the fix it indexed the ground loop in the state's
    slow charges, which never ran, and raised IndexError (that S2's triplet:
    nothing of the run was stored although its singlet's loops converged);
    its `models['neq_ground']` is None, the absorption stands;
  * `loop_diverging` names a history whose max|dq| rose twice in a row to
    above SOLVATION_LOOP_DIVERGENCE_Q (that S2 loop: 2.8e-4, 4.7e-4,
    9.2e-4), and says nothing on rises at the noise floor (1.1e-9, 1.3e-9,
    1.4e-9) or along a soft direction below it, nor on a falling one.

Run: python -m pytest -q tests/test_solvation_loop_state_failed.py
"""
import warnings

import numpy as np

from src.Base.numerics.numerics import Numerics
from src.Base.step_failed import StepFailed
from src.environments import solvation_loop as sl
from src.photophysics import state_specific
from tests.test_solvation_loop_starts import Field, Model

GROUND = ((0.0, 0.1),)
STATE = ((0.2, 1.0),)


class Breaking(Model):
    """A one-state model that raises a StepFailed at its `at`-th call."""

    def __init__(self, states, at):
        super().__init__(states)
        self.at, self.calls = at, 0

    def __call__(self, h, e):
        self.calls += 1
        if self.calls == self.at:
            raise StepFailed('the Casida problem has an imaginary root')
        return super().__call__(h, e)


def vertical(breaks):
    """vertical_energies with the state's first model breaking at its second
    call when `breaks`."""
    made = []

    def make_state():
        made.append(Breaking(STATE, 2) if breaks and not made else Model(STATE))
        return made[-1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sl.vertical_energies(lambda: Model(GROUND), make_state, Field(),
                                    numerics=Numerics())


def test_a_state_broken_in_its_equilibrium_loop_keeps_its_absorption():
    clean, broken = vertical(False), vertical(True)
    assert np.isfinite(clean['emission'])
    assert broken['absorption'] == clean['absorption']
    assert np.isnan(broken['emission'])
    assert np.isnan(broken['G']['eq_state']) and np.isnan(broken['G']['neq_ground'])
    for loop in ('eq_state', 'neq_ground'):
        assert 'solvation_loop_state_failed' in broken['flags'][loop]
    assert not broken['converged']


def test_a_diverging_loop_is_named_and_noise_is_not():
    def history(dqs):
        return [(k + 1, 0.0, d) for k, d in enumerate(dqs)]
    assert sl.loop_diverging(history([6.6e-4, 2.8e-4, 4.7e-4, 9.2e-4]))
    assert sl.loop_diverging(history([1.7e-9, 1.1e-9, 1.3e-9, 1.4e-9])) is None
    assert sl.loop_diverging(history([1.2e-7, 1.3e-7, 1.4e-6])) is None
    assert sl.loop_diverging(history([1e-3, 1e-4, 1e-5])) is None
    # only the cycles since the surface was rebuilt count
    assert sl.loop_diverging(history([2.8e-4, 4.7e-4, 9.2e-4]), since=1) is None


def test_the_photophysics_vertical_keeps_the_absorption_when_the_state_breaks():
    """`state_specific.vertical` with the state's first model breaking at its
    second call: before the fix IndexError (held['ground'][1])."""
    def make_state(kind):
        made = []

        def build(m, field):
            if kind == 'S0':
                return Model(GROUND)
            made.append(Breaking(STATE, 2) if not made else Model(STATE))
            return made[-1]
        return build
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = state_specific.vertical(lambda m: Field(), make_state, 'singlet',
                                    None, dict(numerics=Numerics()))
    whole = vertical(False)
    assert r['absorption'] == whole['absorption']
    assert np.isnan(r['emission'])
    assert r['models']['neq_ground'] is None
    assert r['models']['eq_ground'] is not None
    assert 'solvation_loop_state_failed' in r['flags']['eq_state']
