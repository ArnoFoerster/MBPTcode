"""A relaunch walks a stored walk that did not converge again, as the solvated driver does (`_drop_unconverged`): the stage
whose record, or whose '<stage>_walked', is flagged 'walk_not_converged' is
set aside with every stage built on its minimum (`stages.walk_again`), into
unconverged/<stage>-<time>/, and the stage walks again from its start. A
converged walk, a stage this launch does not ask for and a far start's chain
stay. Records written by hand; no walk runs. The rule is `walk_policy`'s,
which the method stages read too: a plain unconverged walk before a refreeze
loop that did not converge, both before a walk out of steps descending.
"""
import numpy as np

from src.photophysics import stages, walk_policy
from tests.photophysics_cases import run_of

FLAGGED = {'numerical_flags': {'walk_not_converged': 'max cycles'}}


def stored(run, *names, flagged=()):
    """Write a record under each of `names`, the ones in `flagged` with a
    walk that did not converge (a '<stage>_walked' in its info)."""
    for name in names:
        bad = name in flagged
        record = ({'info': FLAGGED if bad else {'numerical_flags': {}}}
                  if name.endswith('_walked') else
                  dict(FLAGGED if bad else {'numerical_flags': {}},
                       coords_bohr=np.zeros((2, 3))))
        run.write(name, record)


EVERY = ('s0', 'hess', 'vert', 's1', 's1_walked', 's1_progress',
         's1_start_chain', 't1', 't1_walked', 'rate')


def test_an_unconverged_s1_is_walked_again_with_what_is_built_on_it(
        tmp_path):
    run = run_of(tmp_path)
    stored(run, *EVERY, flagged=('s1',))
    out = stages.walk_again(run, stages.STAGE_ORDER)
    assert set(out) == {'s1'}
    gone = {n.split('.')[0] for n in out['s1']}
    assert gone == {'s1', 's1_walked', 's1_progress', 't1', 't1_walked',
                    'rate'}
    for name in ('s0', 'hess', 'vert', 's1_start_chain'):
        assert run.store.has(name), name
    for name in gone:
        assert not run.store.has(name), name
    aside = list((run.store.dir / 'unconverged').iterdir())
    assert len(aside) == 1 and aside[0].name.startswith('s1-')
    assert (aside[0] / 's1.json').exists()


def test_a_flagged_walked_record_alone_is_walked_again(tmp_path):
    run = run_of(tmp_path)
    stored(run, 's0', 't1_walked', 'rate', flagged=('t1_walked',))
    out = stages.walk_again(run, ('t1', 'rate'))
    assert set(out) == {'t1'}
    assert not run.store.has('t1_walked') and not run.store.has('rate')
    assert run.store.has('s0')


def test_an_unconverged_ground_walk_takes_every_stage(tmp_path):
    run = run_of(tmp_path)
    stored(run, *EVERY, flagged=('s0',))
    out = stages.walk_again(run, stages.STAGE_ORDER)
    assert set(out) == {'s0'}
    assert [n for n in EVERY if run.store.has(n)] == ['s1_start_chain']


def test_an_escape_walk_of_s0_out_of_steps_is_the_one_resumed(tmp_path):
    """Where the first walk relaxed and the saddle check's escape walk ran out
    of steps on its way down, the escape walk's progress, the first walk and
    the Hessian it left from stay; where the first walk itself ran out, only
    its own progress does."""
    out_of_steps = {'numerical_flags': {
        'walk_budget_exhausted_descending': 'max cycles'}}
    names = ('s0_progress', 's0_escape_progress', 's0_escape_trajectory',
             'hess', 'vert', 's1')
    for first, kept in (({'numerical_flags': {}}, {
            's0_walked', 's0_progress', 's0_escape_progress',
            's0_escape_trajectory', 'hess_s0'}), (out_of_steps, {'s0_progress'})):
        run = run_of(tmp_path / f'{len(kept)}')
        stored(run, *names)
        run.write('s0', dict(out_of_steps, coords_bohr=np.zeros((2, 3))))
        run.write('s0_walked', {'info': first})
        (run.store.workdir('hess_s0') / 'forces.json').write_text('{}')
        assert set(stages.walk_again(run, stages.STAGE_ORDER)) == {'s0'}
        left = {n.split('.')[0] for n in run.store.names()}
        assert left & {*names, 's0', 's0_walked', 'hess_s0'} == kept


def test_an_unconverged_escape_walk_takes_its_hessian_along_once(tmp_path):
    """The saddle check's force directory 'hess_s1' belongs to the s1 stage
    and to hess_s1, both walked again: it is moved once, not looked for
    again where it no longer is."""
    run = run_of(tmp_path)
    stored(run, *EVERY, flagged=('s1',))
    run.store.workdir('hess_s1')
    out = stages.walk_again(run, stages.STAGE_ORDER)
    assert out['s1'].count('hess_s1') == 1
    assert not (run.store.dir / 'hess_s1').exists()


def test_converged_and_unasked_walks_stay(tmp_path):
    run = run_of(tmp_path)
    stored(run, *EVERY, flagged=('t1',))
    assert stages.walk_again(run, ('s0', 's1')) == {}
    assert all(run.store.has(n) for n in EVERY)


def test_run_tadf_walks_again_before_the_stages(tmp_path, monkeypatch):
    run = run_of(tmp_path)
    stored(run, 's0', 's1', flagged=('s1',))
    seen = {}
    monkeypatch.setattr(stages, 'ground_minimum', lambda run_: {})
    monkeypatch.setitem(stages.STAGES, 's1', lambda run_: seen.setdefault(
        's1', run_.store.has('s1')))
    monkeypatch.setattr(stages, 'describe_run', lambda *a: None)
    monkeypatch.setattr(stages.Run, 'refuse_early',
                        lambda self, stages=None: None)
    stages.run_tadf(run.declaration, run.store, max_memory=4000,
                    stages=('s0', 's1'))
    assert seen == {'s1': False}, 'the flagged s1 was reused'


def test_a_refreeze_loop_that_did_not_converge_is_walked_again(tmp_path):
    """A walk that converged on every pass while its refreeze loop ended
    above REFREEZE_TOL_MEV (an oscillating drift, or a pass that raised) is
    set aside as a walk that did not converge: a relaunch walks it again
    instead of reading the stored record back."""
    run = run_of(tmp_path)
    stored(run, 's0', 'vert', 't1', 'rate')
    run.write('s1', {'numerical_flags': {'refreeze_not_converged': -4.14},
                     'coords_bohr': np.zeros((2, 3))})
    run.write('t1_walked', {'info': {'numerical_flags': {
        'refreeze_not_converged': 'pass 2 raised: ConventionsLost: ...'}}})
    assert 'refreeze' in stages.unconverged_walk(run, 's1')
    assert 'pass 2 raised' in stages.unconverged_walk(run, 't1')
    out = stages.walk_again(run, ('s1', 't1', 'rate'))
    # s1 takes t1 and rate along, as it does for a walk that did not converge
    assert set(out) == {'s1'}
    assert not run.store.has('s1') and not run.store.has('t1_walked')
    assert not run.store.has('rate')
    assert run.store.has('s0') and run.store.has('vert')


def test_the_one_rule_orders_the_three_flags():
    verdict = walk_policy.walk_verdict
    out_of_steps = {walk_policy.BUDGET_EXHAUSTED: True}
    refreeze = {walk_policy.REFREEZE_NOT_CONVERGED: 2.5}
    plain = {walk_policy.NOT_CONVERGED: 'max cycles'}
    assert verdict([None, {}]) == (None, None)
    assert verdict([out_of_steps]) == (walk_policy.RESUME, None)
    again, status = verdict([refreeze, out_of_steps])
    assert again == walk_policy.AGAIN and '+2.500 meV' in status
    assert verdict([refreeze, plain]) == (walk_policy.AGAIN, 'max cycles')
    assert 'pass 1 raised' in walk_policy.refreeze_status('pass 1 raised: X')
    assert walk_policy.kept_stems('s1', walk_policy.AGAIN) == ()
    assert 's1_progress' in walk_policy.kept_stems('s1', walk_policy.RESUME)
    assert walk_policy.set_aside_under('t1', 'saddle_check').startswith('saddle_check/t1-')

