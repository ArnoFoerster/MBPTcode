"""A scheme-B vertical whose singlet broke in its equilibrium loop takes its
properties from the non-equilibrium loop's chain, or stores none
(src.photophysics.state_specific.properties_in_s0_charges).

WHAT BREAKS IF THIS FAILS. The vertical evaluates the singlet's properties
on its equilibrium loop's chain in S0's equilibrium mean field and caught
only ConventionsLost there. Where that loop broke (its rebuild raised again,
'solvation_loop_refreeze_failed', or the state raised a StepFailed,
'solvation_loop_state_failed'), the chain is the one the loop failed on:
- read in S0's charges it could raise anything else (an imaginary root, an
  unstable reference) and end the stage with nothing stored, or hold no chain
  at all (a rebuild that raised before building one);
- or read there silently, the properties taken on a chain the state never
  converged on.
Now any broken equilibrium loop routes to the non-equilibrium loop's chain
(frozen in S0's charges), flagged 'vert_properties_on_neq_chain'; where that
raises too, no properties, flagged 'vert_properties_not_evaluated'. An intact
loop is evaluated as before.

Run: python -m pytest -q tests/test_vert_properties_broken_eq.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.Base.numerical_flags import collecting
from src.Base.step_failed import StepFailed
from src.photophysics import state_specific as ss


class Refused(StepFailed):
    """The toy chain cannot be evaluated there."""


def evaluate(chain, mf):
    if chain in ('broken', 'neq broken'):
        raise Refused(f'{chain} refuses')
    return ('manifold', f'{chain} at {mf}')


def result(eq_flags=(), eq_chain='eq', neq_chain='neq'):
    return {'state': SimpleNamespace(chain=eq_chain),
            'ground': SimpleNamespace(mf='S0 mf'),
            'flags': {'eq_state': list(eq_flags)} if eq_flags else {},
            'models': {'neq_state': SimpleNamespace(chain=neq_chain)}}


def run(r):
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags):
            got = ss.properties_in_s0_charges(r, None, evaluate)
    return got, [f['flag'] for f in flags]


def test_an_intact_loop_is_evaluated_on_its_chain_as_before():
    got, flags = run(result())
    assert got == (('manifold', 'eq at S0 mf'), ss.PROPS_ON_EQ_STATE, None)
    assert flags == []


@pytest.mark.parametrize('broke', ['solvation_loop_refreeze_failed',
                                   'solvation_loop_state_failed'])
def test_a_broken_loop_whose_chain_raises_takes_the_neq_chain(broke):
    """The refusal does not leave the properties in S0's charges."""
    (ev, where, event), flags = run(result([broke], eq_chain='broken'))
    assert ev == ('manifold', 'neq at S0 mf')
    assert where == ss.PROPS_ON_NEQ_STATE
    assert event['eq_flags'] == [broke]
    assert flags == ['vert_properties_on_neq_chain']


def test_a_broken_loop_whose_chain_reads_silently_takes_the_neq_chain_too():
    """The properties come from the non-equilibrium chain, not from the chain the loop broke on."""
    (ev, where, _), flags = run(result(['solvation_loop_refreeze_failed']))
    assert ev == ('manifold', 'neq at S0 mf') and where == ss.PROPS_ON_NEQ_STATE
    assert flags == ['vert_properties_on_neq_chain']


def test_a_model_with_no_chain_takes_the_neq_chain():
    """A missing chain raises no AttributeError."""
    (ev, where, _), _ = run(result(eq_chain=None))
    assert ev == ('manifold', 'neq at S0 mf') and where == ss.PROPS_ON_NEQ_STATE


def test_where_the_neq_chain_fails_too_no_properties_are_kept():
    (ev, where, event), flags = run(result(['solvation_loop_state_failed'],
                                           eq_chain='broken',
                                           neq_chain='neq broken'))
    assert ev is None and where == ss.PROPS_NOT_EVALUATED
    assert event['evaluated'] is False and 'neq broken refuses' in event['refused']
    assert flags == ['vert_properties_not_evaluated']
    (ev, where, _), _ = run(result(['solvation_loop_state_failed'],
                                   neq_chain=None))
    assert ev is None and where == ss.PROPS_NOT_EVALUATED
