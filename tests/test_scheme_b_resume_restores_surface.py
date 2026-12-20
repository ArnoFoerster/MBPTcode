"""A scheme-B walk resumes on the surface it stood on (formaldehyde cc-pVDZ in
toluene, scheme-b-eq, TDA, ISDF-K mean field on the AO-product fit's 900
points, the walk's refreeze pass on).

The walk's checkpoint keeps the scheme-B surface's record
(`SolvatedSurface.to_record`: its frozen chain, the orbitals of the mean
field that chain was built on, its SCF fit frames, the loop's carried start
charges and gradient tie) and the run's SCF guess; a relaunch restores both
before its first evaluation (`stages.Run.scheme_b_restored`), so its
conventions are those the walk froze, never decided again where it resumes.

  * a walk stopped after its refreeze pass's first accepted step: the
    surface the relaunch restores gives, at the stopped walk's next
    geometry, the energy and force that walk took there within the resume
    bar (RESUME_DG, RESUME_DGRAD: a restore across processes, not the 8 ulp
    of one process on its recording machine); at the stop the stopped walk
    agrees with the uninterrupted one to the bar of two runs (RUN_DG: two
    launches of one walk in one process part in the last bits of their SCFs,
    1.1e-9 Ha at the stop on an AMD Genoa node), and
    the relaunch reaches the same minimum (a resumed walk is a new geomeTRIC
    run from the stored point, so its later steps are its own);
  * stopped at the state between the two passes instead (which holds the
    surface of the pass before), the relaunch restores that surface and its
    refreeze pass rebuilds at the minimum, reaching the same minimum;
  * a checkpoint or a stored walk written without a surface record is
    refused by name; a launch that asks for conventions frozen afresh
    (`fresh_conventions`, --fresh-conventions-on-resume) goes on and is
    flagged 'walk_resumed_on_fresh_conventions'.

Run: python -m pytest -q tests/test_scheme_b_resume_restores_surface.py
"""
import os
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
from tests.photophysics_cases import FORMALDEHYDE_B, Stop, declaration, scf_route

#: Ha and Ha/Bohr: a surface restored from its record (in another process,
#: on other ranks) gives the energy and force the walk took to these; the
#: 8 ulp pin bar holds for one process on its recording machine only
RESUME_DG, RESUME_DGRAD = 1e-10, 1e-8
#: Ha: two launches of one walk in one process agree to this at the same
#: accepted step (their SCFs part in the last bits: 1.1e-9 Ha at the stop on
#: an AMD Genoa node)
RUN_DG = 1e-8
WALK = ('s0', 'vert', 's1')
#: Ha: two walks that converged to GEOM_OPT_CONV on one surface reach one
#: minimum to this (|Delta-E| < 1e-6 is the walk's own energy criterion)
MINIMUM_TOL = 2e-6


def walk_declaration():
    return declaration(*FORMALDEHYDE_B, *scf_route('isdf', 900))


def recorded(monkeypatch, stop_at=None, after=False):
    """(the 's1_progress' states the run writes, every evaluation of its
    walks as (coords, energy, gradient)), each state with the count of
    evaluations made before it was written; with `stop_at` (pass, accepted
    steps) the launch stops right after writing that state, or with `after`
    right after the walk's next evaluation (the checkpoint on disk is still
    that state's)."""
    states, evals = [], []
    armed = []
    write, evaluate = stages.Run.write, optimize.walk_evaluate

    def kept(self, name, record):
        write(self, name, record)
        if name == 's1_progress':
            state = dict(record['state'], evaluations=len(evals))
            states.append(state)
            if stop_at is not None and key(state) == stop_at:
                if not after:
                    raise Stop
                armed.append(True)

    def seen(surface, mol, trial=True, stood=None):
        # walk_evaluate's signature, `stood` included (the refreeze's own
        # evaluation, `optimize.refreeze_walk`)
        g, e, d = evaluate(surface, mol, trial=trial, stood=stood)
        evals.append((np.array(mol.atom_coords(), float), float(e),
                      np.array(g, float)))
        if armed:
            raise Stop
        return g, e, d
    monkeypatch.setattr(stages.Run, 'write', kept)
    monkeypatch.setattr(optimize, 'walk_evaluate', seen)
    return states, evals


def key(state):
    return int(state['pass']), len(state['history'])


def quiet(call, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call(*a, **k)


def test_a_walk_stopped_after_its_refreeze_resumes_on_its_surface(
        tmp_path, monkeypatch):
    """The surface a relaunch restores is the surface the walk stood on: at
    the walk's next geometry it gives the energy and force the stopped walk
    took there, within the resume bar; and the relaunch reaches the minimum
    of the walk never stopped. A resumed walk is a new geomeTRIC run from the stored point
    (`optimize.optimize_geometric`), so its own later steps are not the
    uninterrupted walk's and are not compared."""
    d = walk_declaration()
    whole, evals = recorded(monkeypatch)
    s1_whole = quiet(run_tadf, d, Store(tmp_path / 'whole', d), max_memory=4000,
                     stages=WALK)['s1']
    # the refrozen walk's own accepted steps, not the state between the passes
    refrozen = [s for s in whole if int(s['pass']) == 1 and not s.get('rebuild')]
    assert refrozen, 'the walk ran no refreeze pass'
    stop = refrozen[0]
    assert stop['evaluations'] < len(evals), 'nothing evaluated after the stop'
    monkeypatch.undo()
    # the stopped launch: its checkpoint at the stop, and the evaluation its
    # walk took next on the live surface
    stopped, part_evals = recorded(monkeypatch, stop_at=key(stop), after=True)
    part = tmp_path / 'part'
    with pytest.raises(Stop):
        quiet(run_tadf, d, Store(part, d), max_memory=4000, stages=WALK)
    held = stopped[-1]
    assert key(held) == key(stop) and held['surface'] is not None
    # the run's SCF guess rides with the state (None where the run keeps none)
    assert 'scf_warm_start' in held
    assert (held['scf_warm_start'] is not None) == bool(d.policies.scf_warm_start)
    assert len(part_evals) == held['evaluations'] + 1
    coords, e_next, g_next = part_evals[-1]
    # the two launches walked one walk, to the bar of two runs, up to the
    # stop; their next steps are geomeTRIC's from gradients that differ in
    # the last bits, ~1e-5 Bohr apart (gate 30211335), and are not compared
    assert abs(held['energy'] - stop['energy']) <= RUN_DG
    monkeypatch.undo()
    # the relaunch's surface, as `s1_minimum` takes it, at the walk's next point
    run = Run(d, Store(part, d), 4000)
    start = run.molecule_at(run.read('s1_progress')['start_bohr'])
    surface, state = quiet(run.resumable, 's1', start)
    g, e, _ = quiet(optimize.walk_evaluate, surface,
                    molecule_at(start, coords), trial=True)
    assert abs(e - e_next) <= RESUME_DG, (e, e_next)
    dg = float(np.abs(np.asarray(g) - g_next).max())
    assert dg <= RESUME_DGRAD, dg
    # and the relaunch itself reaches the minimum of the walk never stopped
    s1_part = quiet(run_tadf, d, Store(tmp_path / 'part', d), max_memory=4000,
                    stages=('s1',))['s1']
    assert s1_part['converged']
    assert s1_part.get('restarted_from') is None
    assert abs(s1_part['G_eq'] - s1_whole['G_eq']) < MINIMUM_TOL
    # stopped at the state between the passes: the relaunch restores the
    # surface of the first pass and its refreeze pass rebuilds at the minimum
    between = [s for s in whole if s.get('rebuild')]
    assert between, 'no state was written between the passes'
    recorded(monkeypatch, stop_at=key(between[0]))
    there = tmp_path / 'between'
    with pytest.raises(Stop):
        quiet(run_tadf, d, Store(there, d), max_memory=4000, stages=WALK)
    monkeypatch.undo()
    s1_between = quiet(run_tadf, d, Store(there, d), max_memory=4000,
                       stages=('s1',))['s1']
    assert s1_between['converged']
    assert abs(s1_between['G_eq'] - s1_whole['G_eq']) < MINIMUM_TOL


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
