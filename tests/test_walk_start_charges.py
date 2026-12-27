"""A scheme-B walk starts from the solvent charges its vertical kept, where
the solvation loop from several starts found a lower solution at R0 than S0's
charges lead to (`Run.kept_start`, `stages.walk_start`). Stand-in loops and
surfaces; nothing is evaluated.

  1. vert keeps the charges, their cavity sites and the start's name
     (`start_charges`) for a state whose loop kept another solution alone: not
     for one start, nor for a named start within loop_start_spread of S0's
     (one solution, the kept start picked by the jitter of G), so such a
     record is what it was.
  2. the T1 walk from the S1 minimum, the T1 walk from R0 and the S1 walk from
     R0 hand them to their loop surface; the call is what it was without
     them, on a far start, on the minimum of an S1 walk from a far start,
     under scheme-b-noneq, on a vert record written before the charges were
     kept, and on one of another declaration.
  3. the loop surface hands them on, and its twin takes them too.
  4. the stage's record is flagged 'walk_start_non_default' and names the
     start; the flag follows the surface the walk ended on, so a walk taken
     up from a checkpoint written before is not. That one, and a stored
     minimum whose walk ran before the vertical, are flagged
     'walk_start_upper_solution' where the vertical holds a lower solution.
  5. the charges a checkpointed loop at the minimum starts from are kept with
     the checkpoints, to the bit, and go with them.

Run: python -m pytest -q tests/test_walk_start_charges.py
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.photophysics import stages
from src.photophysics.declaration import FarStart
from tests.photophysics_cases import (FORMALDEHYDE, FORMALDEHYDE_B, Stop,
                                      declaration, run_at_r0)

KEPT = {'start': 'partner', 'q': np.array([0.1, -0.2, 0.3]),
        'site_keys': np.array([4, 7, 9])}
SPREAD = 1e-5


def loop(kept='partner', lower=1e-3, default_converged=True):
    """An equilibrium loop of two starts that kept `kept`, `lower` Ha below
    the default start's."""
    return SimpleNamespace(
        start=kept, converged=True, energy=-1.0, q=KEPT['q'],
        starts=[{'start': 'default', 'G': -1.0 + lower,
                 'converged': default_converged},
                {'start': 'partner', 'G': -1.0, 'converged': True}])


def kept_in_vert(state_loop):
    field = SimpleNamespace(site_keys=lambda: KEPT['site_keys'])
    r = {'triplet': {'loops': {'eq_state': state_loop}, 'field': field}}
    return stages._start_charges(r, (('triplet', 0),), SPREAD)


@pytest.mark.parametrize('state_loop,kept', [
    (loop(), True), (loop(default_converged=False, lower=float('nan')), True),
    (loop(lower=1e-7), False), (loop(kept='default', lower=0.0), False),
    (SimpleNamespace(energy=-1.0, q=KEPT['q'], converged=True), False)])
def test_vert_keeps_the_charges_of_another_solution_alone(state_loop, kept):
    held = kept_in_vert(state_loop)
    if not kept:
        assert held == {}
        return
    got = held['start_charges']['T1']
    assert got['start'] == 'partner'
    assert np.array_equal(got['q'], KEPT['q'])
    assert np.array_equal(got['site_keys'], KEPT['site_keys'])


def run_with(tmp_path, *extra, vert=True, far=False, noneq=False):
    options = FORMALDEHYDE_B + extra
    if noneq:
        options += ('--solvent-scheme', 'scheme-b-noneq', '--relaxed-solvation',
                    'nonequilibrium')
    d = declaration(*options)
    if far:
        from dataclasses import replace
        start = FarStart(FORMALDEHYDE)
        d = replace(d, policies=replace(d.policies, far_start=start,
                                        t1_far_start=start, t1_start='far'))
    run = run_at_r0(tmp_path, d)
    if vert:
        run.write('vert', {'start_charges': {'S1': KEPT, 'T1': KEPT}})
    return run


def asked_of(run, stage, monkeypatch):
    """The keywords the walk of `stage` builds its loop surface with, but for
    check_roots, which says nothing about the charges."""
    asked = {}

    def loop_surface(kind, mol, where, absorbed=(), **more):
        asked.update(more, kind=kind)
        raise Stop
    monkeypatch.setattr(run, 'loop_surface', loop_surface)
    with pytest.raises(Stop):
        {'s1': stages.s1_minimum, 't1': stages.t1_minimum}[stage](run)
    asked.pop('kind')
    asked.pop('check_roots', None)
    return asked


def store_s1(run):
    run.write('s1', {'props': {'coords_bohr': run.mol0.atom_coords() + 0.05},
                     'root_followed': 0})


@pytest.mark.parametrize('stage,extra', [
    ('s1', ()), ('t1', ()), ('t1', ('--t1-start', 'r0'))])
def test_a_walk_takes_the_charges_its_vertical_kept(tmp_path, monkeypatch,
                                                    stage, extra):
    run = run_with(tmp_path, *extra)
    store_s1(run) if stage == 't1' else None
    got = asked_of(run, stage, monkeypatch)
    assert set(got) == {'start_charges'}
    assert got['start_charges']['start'] == 'partner'
    assert np.array_equal(got['start_charges']['q'], KEPT['q'])
    assert np.array_equal(got['start_charges']['site_keys'], KEPT['site_keys'])


@pytest.mark.parametrize('case', [
    dict(vert=False), dict(far=True), dict(noneq=True)])
@pytest.mark.parametrize('stage', ['s1', 't1'])
def test_without_kept_charges_the_surface_is_asked_for_as_before(
        tmp_path, monkeypatch, stage, case):
    run = run_with(tmp_path, **case)
    store_s1(run)
    run.store.drop(['s1.json']) if stage == 's1' else None
    assert asked_of(run, stage, monkeypatch) == {}


def test_an_older_or_another_declarations_vert_gives_none(tmp_path):
    run = run_with(tmp_path / 'older', vert=False)
    run.write('vert', {'loop_starts': {'T1': [{'start': 'partner'}]}})
    assert run.kept_start('t1') is None
    other = run_with(tmp_path / 'other', '--loop-starts', 'single')
    from tests.photophysics_cases import run_in
    here = run_in(tmp_path / 'other', declaration(*FORMALDEHYDE_B))
    assert other.kept_start('t1')['start'] == 'partner'
    assert here.kept_start('t1') is None


@pytest.mark.parametrize('built_at,kept', [('R0', True), ('start', False)])
def test_a_t1_walk_from_a_far_s1_minimum_takes_none(tmp_path, monkeypatch,
                                                    built_at, kept):
    run = run_with(tmp_path)
    run.write('s1', {'props': {'coords_bohr': run.mol0.atom_coords() + 0.05},
                     'root_followed': 0,
                     'chain_reference': {'built_at': built_at}})
    assert bool(asked_of(run, 't1', monkeypatch)) is kept


def test_the_loop_surface_and_its_twin_start_from_them(tmp_path):
    run = run_with(tmp_path)
    given = run.loop_surface('triplet', run.mol0, 'R0', start_charges=KEPT)
    for surface in (given, given.unevaluated_twin()):
        assert surface.kept_start
        assert np.array_equal(surface._q, KEPT['q'])
        assert np.array_equal(surface._q_keys, KEPT['site_keys'])
    plain = run.loop_surface('triplet', run.mol0, 'R0')
    assert not plain.kept_start and plain._q is None


def test_the_start_of_a_checkpointed_loop_is_kept_with_it(tmp_path):
    run = run_with(tmp_path)
    run.loop_checkpoints('t1_vert')
    first = run.loop_start('t1_vert', KEPT['q'])
    again = run.loop_start('t1_vert', KEPT['q'] + 1e-9)
    assert np.array_equal(first, KEPT['q']) and np.array_equal(again, first)
    # a relaunch finds it beside the loops and does not set it aside
    run.loop_checkpoints('t1_vert')
    assert np.array_equal(run.loop_start('t1_vert', KEPT['q'] + 1e-9), first)
    run.drop_loop_checkpoints('t1_vert')
    assert not run.store.has('t1_vert_loop_start')


@pytest.mark.parametrize('vert,fields,flagged', [
    (True, {}, True), (False, {}, False),
    (True, {'start_charges_from': 'partner'}, False),
    (True, {'numerical_flags': {'tda_minimum_single_point': 'x'}}, False)])
def test_a_stored_minimum_above_the_verticals_solution_is_flagged(
        tmp_path, monkeypatch, vert, fields, flagged):
    run = run_with(tmp_path, vert=vert)
    monkeypatch.setattr(run, 'accept', lambda stage: None)
    run.write('t1', dict({'numerical_flags': {}}, **fields))
    if flagged:
        with pytest.warns(stages.WalkStartNonDefault, match='upper branch'):
            record = stages.flag_scfs(run, 't1', stages.t1_minimum)
    else:
        record = stages.flag_scfs(run, 't1', stages.t1_minimum)
    assert ('walk_start_upper_solution' in record['numerical_flags']) is flagged


@pytest.mark.parametrize('kept', [True, False])
def test_the_minimum_names_the_start(tmp_path, monkeypatch, kept):
    run = run_with(tmp_path)
    seen = {}

    def evaluated(run_, stage, walked, t0, extra):
        seen['fields'] = extra(walked[1])
        run_.write(stage, dict(seen['fields'], numerical_flags={}))
        return run_.read(stage)
    monkeypatch.setattr(stages, 'evaluated_minimum', evaluated)
    walked = (run.mol0, {}, None, SimpleNamespace(kept_start=kept))

    def stage(run_):
        return stages.finish_minimum(run_, 't1', walked, 0.0,
                                     lambda info: {'t1_start': 's1'})
    with pytest.warns(stages.WalkStartNonDefault, match='partner'):
        record = stages.flag_scfs(run, 't1', stage)
    assert seen['fields']['t1_start'] == 's1'
    assert set(record['numerical_flags']) == {
        'walk_start_non_default' if kept else 'walk_start_upper_solution'}
    assert record.get('start_charges_from') == ('partner' if kept else None)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
