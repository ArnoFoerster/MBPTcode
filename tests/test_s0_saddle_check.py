"""The saddle check of the ground-state minimum (`Policies.s0_saddle_check`,
--s0-saddle-check): the s0 stage takes the Hessian of the ground state where
its walk converged, and leaves a saddle along its negative mode before any
stage is built on it.

  1. off by default: the stamps and the identity of a declaration without it
     are what they were, with it every stage's stamp names it, and with r0
     'input', where s0 walks nothing, it is refused.
  2. planar ammonia, cc-pVDZ, gas phase, the DF mean field: the walk keeps
     the plane and stops at the inversion saddle. Without the option the
     record is that point; with it the walk leaves along the inversion mode
     and R0 is the pyramid, lower by the barrier, its second Hessian a
     minimum's.
  3. a launch stopped inside the check goes on there: the first walk is not
     walked again and its minimum is the same to the bit, so its displaced
     forces are read back; one stopped in the escape walk goes on from its last
     step, on the side of the plane it had taken, and reaches the pyramid the
     uninterrupted run reaches, within WALK_ENERGY_TOL; one stopped in the
     second Hessian takes the stored escape walk's minimum and reads the forces
     it had. With the SCFs warm-started, as in production, so two launches
     differ in their last digits.
  4. water in toluene under scheme B: S0 on its solvated surface is a
     minimum, the walk's own record otherwise, and the s0 of a relaunch
     stopped before the check stands on the surface its walk ended on.

Run: python -m pytest -q tests/test_s0_saddle_check.py
"""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.photophysics import stages
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.records import StageRefused
from src.properties.hessian import ForceCache
from tests.photophysics_cases import (SCHEME_B_RUN, WATER_AUG, Stop,
                                      declaration, run_in)

#: Ammonia, Angstrom: planar (D3h), the inversion saddle's shape.
PLANAR = 'N 0 0 0; H 1.0 0 0; H -0.5 0.8660254 0; H -0.5 -0.8660254 0'
AMMONIA = ('--system', 'ammonia', '--atom', PLANAR, '--scf', 'df',
           '--engine', 'auto')
CHECK = ('--s0-saddle-check',)
#: Hartree: two walks to one minimum by other steps (a resumed geomeTRIC walk
#: starts on another trust radius), each converged to GEOM_OPT_CONV.
WALK_ENERGY_TOL = 5e-6


def height(record):
    """The nitrogen's distance from the plane of the hydrogens, Bohr."""
    x = np.asarray(record['coords_bohr'])
    normal = np.cross(x[2] - x[1], x[3] - x[1])
    return abs(float((x[0] - x[1]) @ normal / np.linalg.norm(normal)))


def test_the_option_is_stamped_only_where_it_is_on(tmp_path):
    off, on = declaration(*AMMONIA), declaration(*AMMONIA, *CHECK)
    assert not off.policies.s0_saddle_check and on.policies.s0_saddle_check
    assert off.identity() != on.identity()
    plain, checked = run_in(tmp_path / 'off', off), run_in(tmp_path / 'on', on)
    for name in ('s0', 's0_walked', 'vert', 's1', 't1', 'rate'):
        assert 's0_saddle_check' not in plain.stamp(name)
        assert checked.stamp(name)['s0_saddle_check'] is True
    with pytest.raises(DeclarationRefused, match='r0'):
        replace(on, policies=replace(on.policies, r0='input'))


@pytest.fixture(scope='module')
def checked(tmp_path_factory):
    """(the run, its s0 record) of planar ammonia with the check on."""
    d = declaration(*AMMONIA, *CHECK)
    d = replace(d, policies=replace(d.policies, scf_warm_start=True))
    run = run_in(tmp_path_factory.mktemp('on'), d)
    return run, stages.ground_minimum(run)


def test_a_ground_state_saddle_is_left(tmp_path, checked):
    plain = stages.ground_minimum(run_in(tmp_path, declaration(*AMMONIA)))
    assert plain['converged'] and 'saddle_check' not in plain
    assert height(plain) < 1e-6
    run, record = checked
    check = record['saddle_check']
    print(f'planar E {plain["e0_walk"]:.8f}, checked {record["e0_walk"]:.8f} Ha, '
          f'height {height(record):.3f} Bohr, first curvature '
          f'{check["first"]["lowest_curvature"]:.2e}')
    assert check['status'] == 'escaped' and check['first']['saddle']
    assert not check['second']['saddle']
    assert record['converged'] and record['numerical_flags'] == {}
    assert height(record) > 0.5
    assert record['e0_walk'] < plain['e0_walk'] - 1e-3
    assert record['e0_walk'] == pytest.approx(
        plain['e0_walk'] - check['energy_drop'], abs=1e-7)
    # every later stage stands on the new minimum
    assert np.array_equal(run.mol0.atom_coords(), record['coords_bohr'])


def test_an_escape_walk_whose_start_did_not_evaluate_is_no_r0(
        tmp_path, monkeypatch, checked):
    """The saddle is known and nothing beyond it: the stage stops with the
    cause, where it stored the displaced start as R0. The first walk stays, and
    a relaunch leaves its saddle."""
    d, whole = checked[0].declaration, checked[1]
    real, walks = stages.relax, []

    def singular(*_, **__):
        raise np.linalg.LinAlgError('singular')

    def relax(surface, start, *args, **kw):
        walks.append(start)
        if len(walks) == 2:
            with monkeypatch.context() as m:
                m.setattr(surface, 'total_gradient', singular)
                return real(surface, start, *args, **kw)
        return real(surface, start, *args, **kw)
    monkeypatch.setattr(stages, 'relax', relax)
    run = run_in(tmp_path, d)
    with pytest.raises(StageRefused, match='off the saddle'):
        stages.ground_minimum(run)
    assert run.store.has('s0_walked') and not run.store.has('s0')
    record = stages.ground_minimum(run_in(tmp_path, d))
    assert len(walks) == 3 and record['saddle_check']['status'] == 'escaped'
    assert record['e0_walk'] == pytest.approx(whole['e0_walk'],
                                              abs=WALK_ENERGY_TOL)


def test_a_stop_inside_the_check_goes_on_there(tmp_path, monkeypatch, checked):
    d, whole = checked[0].declaration, checked[1]
    real, walks = stages.relax, []

    def relax(surface, start, *args, resume=None, **kw):
        walks.append('fresh' if resume is None else len(resume['history']))
        return real(surface, start, *args, resume=resume, **kw)
    monkeypatch.setattr(stages, 'relax', relax)

    def stopping(name, after):
        write, count = stages.Run.write, []

        def stop(self, name_, record):
            write(self, name_, record)
            count.append(name_ == name)
            if sum(count) == after:
                raise Stop
        return stop
    with monkeypatch.context() as m:
        # right after the first walk was stored
        m.setattr(stages.Run, 'write', stopping('s0_walked', 1))
        with pytest.raises(Stop):
            stages.ground_minimum(run_in(tmp_path, d))
    with monkeypatch.context() as m:
        # two accepted steps into the escape walk
        m.setattr(stages.Run, 'write', stopping('s0_escape_progress', 2))
        with pytest.raises(Stop):
            stages.ground_minimum(run_in(tmp_path, d))
    begun = run_in(tmp_path, d).read('s0_escape_progress')['start_bohr']
    with monkeypatch.context() as m:
        # five forces into the Hessian at the new minimum
        put, kept = ForceCache.put, []

        def stop(self, *args, **kw):
            put(self, *args, **kw)
            kept.append(self.dir.name == 'second')
            if sum(kept) == 5:
                raise Stop
        m.setattr(ForceCache, 'put', stop)
        with pytest.raises(Stop):
            stages.ground_minimum(run_in(tmp_path, d))
    again = stages.ground_minimum(run_in(tmp_path, d))
    # the first walk once, the escape walk begun once and then resumed
    assert walks[0] == walks[1] == 'fresh' and len(walks) == 3
    assert walks[2] >= 2
    check = again['saddle_check']
    assert check['forces_reused'] == {'first': 24, 'second': 5}
    saddle = np.asarray(run_in(tmp_path, d).read('s0_walked')['coords_bohr'])
    assert np.allclose(begun - saddle, check['direction'] * check['step_bohr']
                       * np.asarray(check['first']['mode']), atol=1e-12)
    assert again['saddle_check']['status'] == 'escaped'
    assert abs(again['e0_walk'] - whole['e0_walk']) < WALK_ENERGY_TOL
    # two runs with warm-started SCFs agree to the SCF's threshold
    assert check['first']['lowest_curvature'] == pytest.approx(
        whole['saddle_check']['first']['lowest_curvature'], rel=1e-6)


def test_the_solvated_ground_state_is_checked_on_its_own_surface(
        tmp_path, monkeypatch):
    d = declaration(*SCHEME_B_RUN, *WATER_AUG, '--basis', 'cc-pvdz', *CHECK)
    with monkeypatch.context() as m:
        def stop(*args, **kw):
            raise Stop
        m.setattr(stages, 'checked_minimum', stop)
        with pytest.raises(Stop):
            stages.ground_minimum(run_in(tmp_path, d))
    monkeypatch.setattr(stages, 'relax', lambda *a, **k: pytest.fail(
        'the stored walk was walked again'))
    run = run_in(tmp_path, d)
    record = stages.ground_minimum(run)
    assert record['saddle_check']['status'] == 'minimum'
    walked = run.read('s0_walked')
    assert walked['surface'] is not None
    assert np.array_equal(record['coords_bohr'], walked['coords_bohr'])
    assert record['e0_walk'] == walked['info']['energy']


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
