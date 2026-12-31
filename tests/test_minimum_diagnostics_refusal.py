"""A refusal in one of a minimum's per-state diagnostics stays with that
state: the states above a scheme-B triplet minimum (`stages.triplets_above`,
T2 and T3 at the T1 minimum, each its own loop in the minimum's slow charges).

Each state's loop rebuilds a surface its charges make unreadable once
(`state_specific.in_slow_charges`, `equilibrate`'s refreeze). A refusal that
still escapes (`stages.END_POINT_REFUSALS`), or a loop that ends with no
energy, records that state as not evaluated, warned about and flagged
'triplet_above_not_evaluated'. The next state, and the minimum's own G_eq,
properties and record, go on. Before, the refusal escaped the stage: after a
relaxed walk it ended the run, and after an unrelaxed one the minimum was
stored with no properties at all.

  1. (stubbed loops) a ConventionsLost in T2's loop leaves T3 evaluated and
     T2 recorded with no energy, the refusal named and flagged; a loop that
     ends with no energy is recorded the same way; the loops ask for the
     refreeze;
  2. the t1 record of formaldehyde/cc-pVDZ in
     toluene (the scheme-B stage tests' run, FORMALDEHYDE_B) at R0 on a real
     T1 loop surface, handed to `finish_minimum` as a walk that relaxed and as
     one that did not, with T2's loop forced to raise ConventionsLost: in both
     the record has its G_eq, its properties and emission, T3, and the flag.
  3. a flag that several of a minimum's loops carry names each of them in the
     record's numerical flags.
"""
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from src.Base.numerics.constants import HARTREE_TO_EV
from src.gradients.gwbse.conventions import ConventionsLost
from src.photophysics import stages, state_specific
from tests.photophysics_cases import FORMALDEHYDE_B, declaration, run_at_r0

FORCED = 'shared [0-77] holds 0.669 (forced in the test)'


class Result(SimpleNamespace):
    """A stand-in `LoopResult`."""


def stubbed_run(monkeypatch, loops):
    """A run whose triplets_above reads `loops`: one callable per state, each
    standing in for `state_specific.in_slow_charges`."""
    asked = []

    def in_slow_charges(make_state, kind, mol, field, slow, q0, loop_kw):
        asked.append(kind)
        return loops[len(asked) - 1]()
    monkeypatch.setattr(state_specific, 'in_slow_charges', in_slow_charges)
    monkeypatch.setattr(stages.sl, 'slow_charges', lambda field, dm: 'slow')
    run = SimpleNamespace(
        declaration=SimpleNamespace(triplet=1, singlet=1, scheme_b_noneq=False),
        loop_states=lambda roots: None, loop=(None, None, {}))
    loop = SimpleNamespace(dm_eff=None, q=np.zeros(3))
    r = {'loops': {'eq_state': loop}, 'field': None, 'G': {'eq_state': -1.0}}
    return run, r, asked


def loss():
    raise ConventionsLost(FORCED)


def test_a_refusal_in_one_state_leaves_the_others(monkeypatch):
    t3 = Result(energy=-0.9, converged=True, flags=[], refreezes=[])
    run, r, asked = stubbed_run(monkeypatch, [loss, lambda: t3])
    with pytest.warns(RuntimeWarning, match='T2 at the T1 minimum was not '
                      'evaluated'):
        out = stages.triplets_above(run, None, r, 'T1')
    assert asked == ['triplet', 'triplet']
    assert out['T2']['evaluated'] is False and out['T2']['G_neq'] is None
    assert FORCED in out['T2']['refusal']
    assert out['T2']['flags'] == ['triplet_above_not_evaluated']
    assert out['T3']['evaluated'] is True and out['T3']['converged']
    assert out['T3']['vertical_eV'] == pytest.approx(0.1 * HARTREE_TO_EV, rel=1e-12)


def test_a_loop_with_no_energy_is_not_evaluated(monkeypatch):
    lost = Result(energy=np.nan, converged=False, refreezes=[{'cycle': 1}],
                  flags=[{'flag': 'solvation_loop_refreeze_failed'}])
    t3 = Result(energy=-0.9, converged=True, flags=[], refreezes=[])
    run, r, _ = stubbed_run(monkeypatch, [lambda: lost, lambda: t3])
    with pytest.warns(RuntimeWarning, match='no energy'):
        out = stages.triplets_above(run, None, r, 'T1')
    assert out['T2']['evaluated'] is False
    assert out['T2']['flags'] == ['solvation_loop_refreeze_failed',
                                  'triplet_above_not_evaluated']
    assert out['T2']['refreezes'] == [{'cycle': 1}]
    assert out['T3']['evaluated'] is True


def test_a_flag_of_several_loops_names_each():
    flags = {'eq_state': ['refrozen'], 'neq_state': ['refrozen', 'stopped']}
    assert stages.merged_flags(
        {'refrozen': ['the walk']}, *stages.flagged_loops('vertical', flags)
    ) == {'refrozen': ['the walk', 'vertical eq_state loop',
                       'vertical neq_state loop'],
          'stopped': ['vertical neq_state loop']}


def test_the_states_above_ask_for_the_refreeze(monkeypatch):
    seen = {}

    def equilibrate(state, field, **kw):
        seen.update(kw)
        return 'result'
    monkeypatch.setattr(state_specific.sl, 'equilibrate', equilibrate)
    out = state_specific.in_slow_charges(lambda kind: lambda m, f: 'model',
                                         'triplet', None, None, 'slow', 'q0',
                                         {})
    assert out == 'result' and seen['refreeze'] is True


@pytest.mark.parametrize('relaxed', [True, False], ids=['relaxed',
                                                        'unrelaxed'])
def test_the_t1_record_survives_a_refusal_in_t2(tmp_path, monkeypatch,
                                               relaxed):
    run = run_at_r0(tmp_path, declaration(*FORMALDEHYDE_B))
    mol = run.mol0
    final = run.loop_surface('triplet', mol, 'R0')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        energy = final.total_energy(mol)
    info = {'converged': relaxed, 'cycles': 3,
            'status': 'converged' if relaxed else 'maxiter 3',
            'opt_grad_max': 1e-4 if relaxed else 1e-2, 'energy': energy,
            'history': [], 'refreeze': 'off',
            'numerical_flags': ({} if relaxed
                                else {'walk_not_converged': 'maxiter 3'})}
    real = state_specific.in_slow_charges
    calls = []

    def forced(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            loss()
        return real(*args, **kwargs)
    monkeypatch.setattr(state_specific, 'in_slow_charges', forced)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        record = stages.finish_minimum(run, 't1', (mol, info, 0, final),
                                       time.time(), lambda info: {})
    assert len(calls) == 2
    assert record.get('end_point') != 'not evaluated'
    # the stage runs the loop at the minimum again: two runs of one loop
    assert abs(record['G_eq'] - energy) < 1e-10
    assert record['props']['energy']['T1'] == record['G_eq']
    assert np.isfinite(record['emission_eV'])
    above = record['triplets_above']
    assert above['T2']['evaluated'] is False and FORCED in above['T2']['refusal']
    assert above['T3']['evaluated'] is True
    assert np.isfinite(above['T3']['vertical_eV'])
    assert 'triplet_above_not_evaluated' in record['numerical_flags']
    assert ('walk_not_converged' in record['numerical_flags']) == (not relaxed)
