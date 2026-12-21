"""The S0 walk keeps a checkpoint and resumes from it, and any walk can
restart from another store's progress record (--restart-from;
src.photophysics.stages ground_minimum, Run.restart_start, walked_minimum;
walks.read_restart).

WHAT BREAKS IF THIS FAILS. The S0 walk kept no checkpoint: a walk that hit
its walltime started again from the input geometry. A relaunch of an excited
walk on a new commit or surface could only start a fresh walk from the last
geometry, nudged by 0.02 Bohr, which alone puts |g|max at ~1.6e-2 Ha/Bohr at
a minimum (water) and costs 18-30 steps to undo (relaunches began at
1.2-2.2e-2). Now:

1. the S0 walk writes 's0_progress' after every accepted step; a relaunch on
   the same store resumes and reaches the uninterrupted walk's minimum. A gas
   S0 surface keeps no record but froze its ISDF-K frames and pivots at its
   first SCF, so the rebuilt surface is evaluated at the walk's start first;
2. --restart-from <another store's '<stage>_progress.json'> starts that walk
   at the record's last accepted geometry, on its optimizer Hessian, not
   nudged, on a surface built there; the record is named in
   `restarted_from` and its digest in the stage's stamp;
3. the run's own progress of that walk wins over the restart record;
4. the declaration refuses a restart that cannot start its leg;
5. every accepted step is kept in '<stage>_trajectory' (step, pass,
   geometry_hash, coords, E, |g|max), appended across relaunches, each step
   once; --restart-from <record>@<hash prefix> restarts from that recorded step
   (no optimizer Hessian unless it is the record's latest), and an unknown
   or ambiguous hash is refused.

Formaldehyde cc-pVDZ in the gas phase on the tests' ISDF-K mean field, the
Cartesian trust-region engine (a resumed walk replays its steps to the bit).

Run: python -m pytest -q tests/test_walk_restart_from.py
"""
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.Base.utils.record_io import read_record, write_record
from src.gradients.evaluation import geometry_hash
from src.photophysics import stages
from src.photophysics.cli import restart_record_of
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.walks import read_restart, trajectory_step
from tests.photophysics_cases import declaration, run_in


class Stop(Exception):
    """Ends a launch after k accepted steps."""


def s0_run(root, decl=None):
    return run_in(root, decl or declaration('--r0', 'walk'))


def interrupted(monkeypatch, root, k):
    """An S0 walk stopped right after its k-th accepted step's checkpoint."""
    write, count = stages.Run.write, [0]

    def kept(self, name, record):
        write(self, name, record)
        if name == 's0_progress':
            count[0] += 1
            if count[0] == k:
                raise Stop
    monkeypatch.setattr(stages.Run, 'write', kept)
    with pytest.raises(Stop), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        stages.ground_minimum(s0_run(root))
    monkeypatch.setattr(stages.Run, 'write', write)


def walked(root, decl=None):
    run = s0_run(root, decl)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        record = stages.ground_minimum(run)
    return run, record


@pytest.fixture(scope='module')
def uninterrupted(tmp_path_factory):
    return walked(tmp_path_factory.mktemp('whole'))[1]


def test_an_s0_walk_resumes_from_its_own_checkpoint(monkeypatch, tmp_path,
                                                    uninterrupted):
    """Before: no 's0_progress', the relaunch walked again from the input."""
    interrupted(monkeypatch, tmp_path, 2)
    run = s0_run(tmp_path)
    assert run.store.has('s0_progress')
    before = run.read('s0_trajectory')['steps']
    assert [e['step'] for e in before] == [0, 1]
    for e in before:
        assert e['geometry_hash'] == geometry_hash(run.molecule_at(
            np.asarray(e['coords_bohr'], float)))
        assert np.isfinite(e['energy']) and e['gmax'] > 0
    _, record = walked(tmp_path)
    assert np.allclose(record['coords_bohr'], uninterrupted['coords_bohr'],
                       atol=1e-9)
    assert abs(record['e0_walk'] - uninterrupted['e0_walk']) < 1e-10
    # appended across the relaunch, every step once, the first ones kept
    after = s0_run(tmp_path).read('s0_trajectory')['steps']
    keys = [(e['pass'], e['evaluations']) for e in after]
    assert [(e['pass'], e['step']) for e in after] == sorted(
        {(e['pass'], e['step']) for e in after})
    assert len(keys) == len(set(keys)) > len(before)
    for a, b in zip(before, after):
        assert a['geometry_hash'] == b['geometry_hash']


def progress_file(tmp_path, coords, hessian, stage='s1'):
    path = tmp_path / 'other' / f'{stage}_progress.json'
    path.parent.mkdir(parents=True)
    write_record(path, {'stamp': {'other': 'commit'}, 'record': {
        'start_bohr': coords, 'state': {
            'coords': coords, 'hessian': hessian, 'pass': 0,
            'history': [1, 2, 3], 'energy': -114.0, 'surface': None}}})
    return path


def test_the_restart_record_is_read_without_its_stamp(tmp_path):
    coords = np.arange(12.0).reshape(4, 3) / 10
    hessian = np.eye(12) * 0.3
    path = progress_file(tmp_path, coords, hessian)
    stage, state, digest = read_restart(path)
    assert stage == 's1' and np.array_equal(state['coords'], coords)
    rec = restart_record_of(str(path))
    assert rec.stage == 's1' and rec.sha256() == digest
    with pytest.raises(ValueError, match='progress'):
        read_restart(tmp_path / 'other' / 'nothing.json')


def test_an_excited_walk_restarts_at_the_record_unnudged(tmp_path):
    """Before: a fresh walk from that geometry took the declaration's 0.02
    Bohr nudge and the guess Hessian."""
    base = declaration('--r0', 'walk')
    coords = s0_run(tmp_path / 'probe').mol_in.atom_coords() + 0.01
    hessian = np.eye(coords.size) * 0.4
    path = progress_file(tmp_path, coords, hessian)
    d = replace(base, policies=replace(base.policies,
                                       restart_from=restart_record_of(str(path))))
    run = run_in(tmp_path / 'store', d)
    restart = run.restart_start('s1')
    assert np.allclose(restart[0].atom_coords(), coords)
    assert np.array_equal(restart[1], hessian)
    assert restart[2]['record'] == str(path.resolve())
    # its provenance, stated in the walk's record
    assert restart[2]['store'] == str(path.resolve().parent)
    assert restart[2]['stage'] == 's1' and restart[2]['accepted_steps'] == 3
    assert 'commit' in restart[2] and 'atoms' not in restart[2]
    assert run.restart_start('t1') is None and run.restart_start('s0') is None
    seen = {}

    def walk(surface, start, stage, hess_init=None, resume=None, nudge=None):
        seen.update(start=start, hess_init=hess_init, nudge=nudge)
        return start, {}, 0, surface
    fake = SimpleNamespace(walk=walk, flag_unrelaxed=lambda *a: None,
                           write_walked=lambda *a: None)
    _, info, _, _ = stages.walked_minimum(fake, 's1', 'surface', restart[0],
                                          None, restart=restart)
    assert seen['nudge'] == 0.0 and np.array_equal(seen['hess_init'], hessian)
    assert info['restarted_from']['sha256'] == d.policies.restart_from.digest
    # the run's own progress wins: a resumed walk is not restarted
    seen.clear()
    _, info, _, _ = stages.walked_minimum(fake, 's1', 'surface', restart[0],
                                          {'own': 'state'}, restart=restart)
    assert seen['nudge'] is None and seen['hess_init'] is None   # not passed
    assert 'restarted_from' not in info
    # the walk's stamp carries the record's digest
    assert run.stamp('s1_progress')['restart_from'] == d.policies.restart_from.digest
    assert 'restart_from' not in run.stamp('s0')


def test_an_s0_walk_restarts_from_another_stores_record(monkeypatch, tmp_path):
    interrupted(monkeypatch, tmp_path / 'a', 2)
    path = next((tmp_path / 'a').rglob('s0_progress.json'))
    _, state, _ = read_restart(path)
    base = declaration('--r0', 'walk')
    d = replace(base, policies=replace(base.policies,
                                       restart_from=restart_record_of(str(path))))
    real, seen = stages.relax, {}

    def relax(surface, mol, **kw):
        seen.setdefault('start', np.array(mol.atom_coords(), float))
        seen.setdefault('kw', kw)
        return real(surface, mol, **kw)
    monkeypatch.setattr(stages, 'relax', relax)
    run, record = walked(tmp_path / 'b', d)
    assert record['restarted_from']['record'] == str(path.resolve())
    assert run.stamp('s0')['restart_from'] == d.policies.restart_from.digest
    # it started at the record's geometry, on its Hessian, not nudged
    assert np.allclose(seen['start'], np.asarray(state['coords'], float))
    assert seen['kw']['nudge'] == 0.0 and seen['kw']['resume'] is None
    if state.get('hessian') is not None:
        assert np.array_equal(seen['kw']['hess_init'], state['hessian'])


def test_the_declaration_refuses_a_restart_that_cannot_start_its_leg(tmp_path):
    base = declaration('--r0', 'input')
    rec = restart_record_of(str(progress_file(
        tmp_path, np.zeros((4, 3)), None, stage='s0')))
    with pytest.raises(DeclarationRefused, match="r0 'input'"):
        replace(base, policies=replace(base.policies, restart_from=rec))
    assert replace(base, policies=replace(base.policies,
                                          restart_from=None)).identity() \
        == base.identity()


def test_a_record_of_another_molecule_is_refused(tmp_path):
    """Three atoms against formaldehyde's four, and an element order other
    than the run's."""
    base = declaration('--r0', 'walk')
    wrong = restart_record_of(str(progress_file(
        tmp_path / 'n', np.zeros((3, 3)), None)))
    with pytest.raises(DeclarationRefused, match='3 atoms'):
        replace(base, policies=replace(base.policies, restart_from=wrong))
    path = tmp_path / 'e' / 'other' / 's1_progress.json'
    path.parent.mkdir(parents=True)
    write_record(path, {'stamp': {'system': ('x', 'H 0 0 0; O 0 0 1; C 0 0 2; H 0 0 3',
                                             'cc-pvdz')},
                        'record': {'start_bohr': np.zeros((4, 3)), 'state': {
                            'coords': np.zeros((4, 3)), 'hessian': None,
                            'pass': 0, 'history': [], 'energy': 0.0,
                            'surface': None}}})
    with pytest.raises(DeclarationRefused, match='order'):
        replace(base, policies=replace(base.policies,
                                       restart_from=restart_record_of(str(path))))


def test_a_restart_starts_from_any_recorded_step(monkeypatch, tmp_path):
    """Before: --restart-from took the record's last step alone."""
    interrupted(monkeypatch, tmp_path / 'a', 3)
    path = next((tmp_path / 'a').rglob('s0_progress.json'))
    held = read_record(next((tmp_path / 'a').rglob('s0_trajectory.json')))
    steps = held.get('record', held)['steps']
    first, last = steps[1], steps[-1]
    _, latest, digest = read_restart(path)
    # an earlier step: its coordinates, step and pass, no optimizer Hessian
    _, state, d1 = read_restart(path, first['geometry_hash'][:12])
    assert np.array_equal(state['coords'], first['coords_bohr'])
    assert state['hessian'] is None
    assert len(state['history']) == first['evaluations'] > 0
    assert d1 != digest
    # the latest step by its hash keeps the record's Hessian
    _, state, d2 = read_restart(path, last['geometry_hash'])
    assert d2 == digest
    if latest.get('hessian') is not None:
        assert np.array_equal(state['hessian'], latest['hessian'])
    # the declaration's restart, its provenance naming the step
    base = declaration('--r0', 'walk')
    rec = restart_record_of(f"{path}@{first['geometry_hash'][:16]}")
    assert rec.geometry_hash == first['geometry_hash'][:16]
    assert rec.digest == d1
    assert rec.path == str(path.resolve())
    d = replace(base, policies=replace(base.policies, restart_from=rec))
    run = run_in(tmp_path / 'b', d)
    mol, hessian, restarted = run.restart_start('s0')
    assert np.allclose(mol.atom_coords(), first['coords_bohr'])
    assert hessian is None
    assert restarted['geometry_hash'] == first['geometry_hash']
    assert restarted['accepted_steps'] == first['evaluations']
    assert restarted['sha256'] == d1
    assert run.stamp('s0')['restart_from'] == d1
    # refused: an unknown hash, one too short
    with pytest.raises(ValueError, match='0 steps'):
        trajectory_step(path, 'f' * 16)
    with pytest.raises(ValueError, match='12 characters'):
        read_restart(path, first['geometry_hash'][:6])
    # a record kept before walks kept a trajectory
    with pytest.raises(ValueError, match='no trajectory'):
        read_restart(progress_file(tmp_path, np.zeros((4, 3)), None),
                     first['geometry_hash'])
