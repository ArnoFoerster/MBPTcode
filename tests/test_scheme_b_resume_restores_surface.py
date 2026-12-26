"""A scheme-B walk resumes on the surface it stood on (formaldehyde cc-pVDZ in
toluene, scheme-b-eq, TDA, ISDF-K mean field on the AO-product fit's 900
points, the walk's refreeze pass on).

The walk's checkpoint keeps the scheme-B surface's record
(`SolvatedSurface.to_record`: its frozen chain, the orbitals of the mean
field that chain was built on, its SCF fit frames, the loop's carried start
charges and gradient tie) and the run's SCF guess; a relaunch restores both
before its first evaluation (`stages.Run.scheme_b_restored`), so its
conventions are those the walk froze, never decided again where it resumes.

  * one walk is run to its end and its store copied at three states on the way,
    each copy a walk stopped there. Another launch is no reference for it: two
    launches part in the last bits of their SCFs, stop at slightly different
    points, and the surfaces rebuilt there differ by some 0.1 meV;
  * stopped in its first pass at a step away from the start, where its surface
    was frozen: the surface the relaunch restores gives, at the walk's next
    geometry, the energy and force the walk took there within the resume bar
    (RESUME_DG, RESUME_DGRAD: a restore across processes, not the 8 ulp of one
    process on its recording machine). One frozen afresh where the walk
    resumes would be another;
  * stopped at the start of its refreeze pass, on the rebuilt surface: the
    same, and the relaunch reaches the walk's minimum (a resumed walk is a new
    geomeTRIC run from the stored point, so its later steps are its own);
  * stopped at the state between the two passes (which holds the surface of
    the pass before), the relaunch restores that surface and its refreeze pass
    rebuilds at the minimum, reaching the same minimum;
  * a checkpoint or a stored walk written without a surface record is
    refused by name; a launch that asks for conventions frozen afresh
    (`fresh_conventions`, --fresh-conventions-on-resume) goes on and is
    flagged 'walk_resumed_on_fresh_conventions'.

Run: python -m pytest -q tests/test_scheme_b_resume_restores_surface.py
"""
import os
import shutil
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.geometry.geometry import molecule_at
from src.photophysics import stages
from src.properties import optimize
from src.photophysics.stages import Run, StageRefused, run_tadf
from src.photophysics.store import Store
from tests.photophysics_cases import FORMALDEHYDE_B, declaration, scf_route

#: Ha and Ha/Bohr: a surface restored from its record (in another process,
#: on other ranks) gives the energy and force the walk took to these; the
#: 8 ulp pin bar holds for one process on its recording machine only
RESUME_DG, RESUME_DGRAD = 1e-10, 1e-8
WALK = ('s0', 'vert', 's1')
#: Ha: two walks that converged to GEOM_OPT_CONV on one surface reach one
#: minimum to this (|Delta-E| < 1e-6 is the walk's own energy criterion)
MINIMUM_TOL = 2e-6
#: Bohr: a step this far off the start is away from the frozen surface's
#: reference
AWAY = 1e-2


def walk_declaration():
    return declaration(*FORMALDEHYDE_B, *scf_route('isdf', 900))


def followed(monkeypatch, root, copies):
    """(states, evals) of the run whose store is at `root`: the 's1_progress'
    states its store was copied at, each with the count of evaluations made
    before it, and every evaluation of its walks as (coords, energy,
    gradient). The copies, in `copies` by name: 'walking', the first pass's
    first state away from its start; 'between', the state between the two
    passes; 'refrozen', the first state of the refreeze pass."""
    states, evals, start = {}, [], []
    write, evaluate = stages.Run.write, optimize.walk_evaluate

    def kept(self, name, record):
        write(self, name, record)
        if name != 's1_progress':
            return
        state = record['state']
        coords = np.asarray(state['coords'], float)
        start.append(coords)
        at = ('between' if state.get('rebuild') else
              'refrozen' if int(state['pass']) else 'walking')
        if at in states or (at == 'walking' and
                            np.abs(coords - start[0]).max() < AWAY):
            return
        states[at] = dict(state, evaluations=len(evals))
        shutil.copytree(root, copies / at)

    def seen(surface, mol, trial=True, stood=None):
        # walk_evaluate's signature, `stood` included (the refreeze's own
        # evaluation, `optimize.refreeze_walk`)
        g, e, d = evaluate(surface, mol, trial=trial, stood=stood)
        evals.append((np.array(mol.atom_coords(), float), float(e),
                      np.array(g, float)))
        return g, e, d
    monkeypatch.setattr(stages.Run, 'write', kept)
    monkeypatch.setattr(optimize, 'walk_evaluate', seen)
    return states, evals


def quiet(call, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call(*a, **k)


def test_a_walk_stopped_after_its_refreeze_resumes_on_its_surface(
        tmp_path, monkeypatch):
    """The surface a relaunch restores is the surface the walk stood on: at
    the walk's next geometry it gives the energy and force the walk took
    there, within the resume bar; and the relaunch reaches the walk's
    minimum (module docstring)."""
    d = walk_declaration()
    root = tmp_path / 'whole'
    states, evals = followed(monkeypatch, root, tmp_path)
    s1_whole = quiet(run_tadf, d, Store(root, d), max_memory=4000,
                     stages=WALK)['s1']
    monkeypatch.undo()
    assert sorted(states) == ['between', 'refrozen', 'walking']
    assert all(state['surface'] is not None for state in states.values())
    for name in ('walking', 'refrozen'):
        held = states[name]
        # the run's SCF guess rides with the state (None where the run keeps none)
        assert 'scf_warm_start' in held
        assert (held['scf_warm_start'] is not None) == bool(
            d.policies.scf_warm_start)
        assert held['evaluations'] < len(evals), 'nothing evaluated after it'
        coords, e_next, g_next = evals[held['evaluations']]
        # the relaunch's surface, as `s1_minimum` takes it, at the walk's next
        # point
        run = Run(d, Store(tmp_path / name, d), 4000)
        start = run.molecule_at(run.read('s1_progress')['start_bohr'])
        surface, _ = quiet(run.resumable, 's1', start)
        g, e, _ = quiet(optimize.walk_evaluate, surface,
                        molecule_at(start, coords), trial=True)
        assert abs(e - e_next) <= RESUME_DG, (name, e, e_next)
        dg = float(np.abs(np.asarray(g) - g_next).max())
        assert dg <= RESUME_DGRAD, (name, dg)
    # and the relaunches themselves reach the walk's minimum: from the start of
    # the refreeze pass, and from the state between the passes, whose refreeze
    # pass rebuilds at the first pass's minimum
    for name in ('refrozen', 'between'):
        store = Store(tmp_path / name, d)
        s1 = quiet(run_tadf, d, store, max_memory=4000, stages=('s1',))['s1']
        assert s1['converged']
        walked = Run(d, store, 4000).read('s1_walked')['info']
        assert walked.get('resume') is not None, name
        assert s1.get('restarted_from') is None
        assert abs(s1['G_eq'] - s1_whole['G_eq']) < MINIMUM_TOL, name


def old_format(run, start):
    """A progress state and a stored walk as a scheme-B walk wrote them
    before its surface kept a record: 'surface' None."""
    coords = np.array(start.atom_coords(), float)
    run.write('s1_progress', {'start_bohr': coords, 'state': {
        'pass': 0, 'engine': 'geometric', 'coords': coords,
        'energy': -114.0, 'gradient': np.zeros(coords.size), 'omega': 0.15,
        'hessian': None, 'history': [{'e': -114.0, 'omega': 0.15,
                                      'grad_max': 1e-3, 'rejected': 0}],
        'surface': None, 'identity': None, 'trust': None, 'rejected': 0}})


def test_a_checkpoint_without_a_surface_record_is_refused(tmp_path):
    d = walk_declaration()
    run = Run(d, Store(tmp_path, d), 4000)
    start = run.mol_in
    old_format(run, start)
    with pytest.raises(StageRefused, match='fresh-conventions-on-resume'):
        run.resumable('s1', start)
    run.write('s1_walked', {'coords_bohr': np.array(start.atom_coords(), float),
                            'info': {}, 'root': 0, 'surface': None})
    with pytest.raises(StageRefused, match='keeps no surface record'):
        run.walked('s1')


def test_fresh_conventions_on_resume_goes_on_flagged(tmp_path):
    d = walk_declaration()
    run = Run(d, Store(tmp_path, d), 4000, fresh_conventions=True)
    start = run.mol_in
    old_format(run, start)
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags):
            surface, state = run.resumable('s1', start)
    assert state['surface'] is None and surface is not None
    assert 'walk_resumed_on_fresh_conventions' in [f['flag'] for f in flags]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
