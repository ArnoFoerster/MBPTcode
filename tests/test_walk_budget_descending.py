"""A walk that reaches its iteration cap while still on its way down is told
apart from one that stalled (`excitations.still_descending`): every one of
its last WALK_DESCENDING_STEPS evaluations lowered the energy. It is flagged
'walk_budget_exhausted_descending' in place of 'walk_not_converged'
(`relaxation_flags`), and a photophysics relaunch keeps its
'<stage>_progress' (and geomeTRIC's files) while setting the stage and every
stage built on its minimum aside, so the walk resumes from its checkpoint
with a fresh budget (`stages.walk_again`). Records written by hand; no walk
runs.

Run: python -m pytest -q tests/test_walk_budget_descending.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.numerics.constants import WALK_DESCENDING_STEPS
from src.photophysics import stages
from src.properties.excitations import relaxation_flags, still_descending
from tests.photophysics_cases import run_of

CAP = 'maxiter (50) reached without convergence'


def walk(energies, status=CAP, converged=False):
    return {'converged': converged, 'status': status,
            'history': [{'e': e, 'grad_max': 1e-3} for e in energies]}


def down(n):
    return list(-100.0 - 1e-5 * np.arange(n))


def test_a_walk_out_of_steps_on_its_way_down_is_descending():
    assert still_descending(walk(down(WALK_DESCENDING_STEPS + 1)))
    assert still_descending(walk([-90.0] + down(WALK_DESCENDING_STEPS + 1)))


def test_a_rise_among_the_last_steps_a_short_walk_or_another_status_is_not():
    e = down(WALK_DESCENDING_STEPS + 3)
    e[-2] = e[-3] + 1e-6           # one rejected step among the last ones
    assert not still_descending(walk(e))
    assert not still_descending(walk(down(WALK_DESCENDING_STEPS)))
    assert not still_descending(walk(down(10), status='trust radius collapsed'))
    assert not still_descending(walk(down(10), converged=True, status='converged'))


def test_the_flag_replaces_walk_not_converged_only_for_a_descending_walk():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        flags = relaxation_flags('s1', walk(down(10)))
        stalled = walk(down(10))
        stalled['history'][-1]['e'] = stalled['history'][-2]['e'] + 3e-5
        plain = relaxation_flags('s1', stalled)
    assert set(flags) == {'walk_budget_exhausted_descending'}
    assert 'resume it from its checkpoint' in flags['walk_budget_exhausted_descending']
    assert set(plain) == {'walk_not_converged'}


def test_a_relaunch_keeps_the_checkpoint_of_a_descending_walk(tmp_path):
    run = run_of(tmp_path)
    descending = {'numerical_flags': {
        'walk_budget_exhausted_descending': CAP + ', still descending'}}
    run.write('s0', {'numerical_flags': {}, 'coords_bohr': np.zeros((2, 3))})
    run.write('s1', dict(descending, coords_bohr=np.zeros((2, 3))))
    run.write('s1_walked', {'info': descending})
    run.write('s1_progress', {'start_bohr': np.zeros((2, 3)), 'state': {}})
    run.write('t1', {'numerical_flags': {}, 'coords_bohr': np.zeros((2, 3))})
    out = stages.walk_again(run, stages.STAGE_ORDER)
    assert set(out) == {'s1'}
    gone = {n.split('.')[0] for n in out['s1']}
    assert gone == {'s1', 's1_walked', 't1'}
    assert run.store.has('s1_progress') and run.store.has('s0')
    assert not run.store.has('s1') and not run.store.has('t1')


if __name__ == '__main__':
    import pytest
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
