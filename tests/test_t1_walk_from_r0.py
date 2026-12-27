"""A T1 walk from R0 (`Policies.t1_start` 'r0', --t1-start r0): the triplet
relaxed from the ground-state structure with no S1 walk.

The t1 stage walks T1 from the S1 minimum on the S1 walk's Hessian and is
refused without s1. A benchmark of 0-0 energies relaxes each state from the
ground-state structure instead; under t1_start 'r0' the t1 stage takes R0
as its start, as the s1 stage does.

  * --t1-start r0 declares it; 's1' is the default, and the stamps of a run
    that does not declare it are those of before (no 't1_start' key); with
    'r0' the stamps of t1 and of every stage that reads it carry it;
  * the t1 stage then walks the declared triplet (--triplet N) from R0, on
    the surface of the reference evaluation at R0, with no prior Hessian,
    and runs without an s1 record; the walk from S1 is still refused
    without one.

Run: python -m pytest -q tests/test_t1_walk_from_r0.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.photophysics import stages
from src.photophysics.stages import StageRefused
from tests.photophysics_cases import Stop, declaration, run_at_r0


def test_the_policy_and_its_stamps():
    plain, r0 = declaration(), declaration('--t1-start', 'r0', '--triplet', '2')
    assert plain.policies.t1_start == 's1' and r0.policies.t1_start == 'r0'
    assert r0.triplet == 2
    with pytest.raises(SystemExit):
        declaration('--t1-start', 'vert')


def test_t1_walks_the_declared_triplet_from_r0(tmp_path, monkeypatch):
    run = run_at_r0(tmp_path / 'r0', declaration('--t1-start', 'r0',
                                                 '--triplet', '2'))
    plain = run_at_r0(tmp_path / 's1', declaration('--triplet', '2'))
    assert 't1_start' not in plain.stamp('t1') and 't1_start' not in plain.stamp('vib')
    assert run.stamp('t1')['t1_start'] == 'r0' and run.stamp('rate')['t1_start'] == 'r0'
    assert run.stamp('s1') == plain.stamp('s1')
    asked = {}

    class Surface:
        def label(self):
            return 'the stand-in surface'

    surface = Surface()

    class Manifold:
        def surface(self, key, first_point=None):
            asked['surface'] = key
            return surface

    monkeypatch.setattr(run, 'reference',
                        lambda gradients=(), check_roots=False: (
                            asked.update(gradients=gradients,
                                         checked=check_roots)
                            or (Manifold(), 'ev')))

    def walked(run_, stage, surface, start, resume, hess_init=None):
        asked.update(stage=stage, surface_walked=surface, resume=resume,
                     hess_init=hess_init,
                     start=np.asarray(start.atom_coords()).copy())
        raise Stop
    monkeypatch.setattr(stages, 'walked_minimum', walked)
    monkeypatch.setattr(stages, 'label', lambda key: str(key))
    monkeypatch.setattr(type(run), 'reusable', lambda self, name: False)
    assert not run.store.has('s1')
    with pytest.raises(Stop):
        stages.t1_minimum(run)
    assert asked['stage'] == 't1' and asked['surface'] == ('triplet', 1)   # T2, zero-based
    assert asked['surface_walked'] is surface and asked['resume'] is None
    assert asked['hess_init'] is None
    assert asked['checked']   # T2 is picked by its number at R0
    assert np.array_equal(asked['start'], run.mol0.atom_coords())
    # the walk from S1 is still refused without the S1 minimum
    monkeypatch.setattr(type(plain), 'reusable', lambda self, name: False)
    with pytest.raises(StageRefused, match='run s1 first'):
        stages.t1_minimum(plain)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
