"""The vertical's scheme-B loops resume after a stop (src.photophysics.stages,
"Loop checkpoints"; src.environments.solvation_loop, "Checkpoint").

WHAT BREAKS IF THIS FAILS. The vert stage runs eight solvation loops at R0
(S0's, and each state's equilibrium and non-equilibrium loops, for the
singlet and the triplet), and kept nothing until all of them had finished:
a job stopped at its walltime in the triplet's equilibrium loop ran S0's and
the singlet's loops again from their first cycle on the relaunch (a
GW-BSE-in-water vertical redid about 11 hours). Now every loop keeps a
checkpoint after each cycle, under the vertical's stamp, and a relaunch:

1. stopped in the triplet's equilibrium loop: solves each loop that had
   finished (the singlet's four, the triplet's S0 loop) once in its last
   charges, resumes the triplet's equilibrium loop at the cycle it stopped
   in (cycle 2, the loop running at least two cycles), and writes the uninterrupted run's record;
2. stopped after the singlet's equilibrium loop rebuilt its surface
   (`GWBSEState.refreeze_here`, forced here by a refusal raised once):
   resumes on the rebuilt surface, the rebuild recorded once, and writes the
   uninterrupted run's record;
3. the checkpoints are removed once 'vert' is written.

Formaldehyde cc-pVDZ in toluene, scheme B on the DF mean field (the tests'
scheme-B run), R0 the input geometry, properties 'energies'.

Run: python -m pytest -q tests/test_vert_loops_resume.py
"""
import os
import warnings

import numpy as np
import pytest

from src.environments import solvation_loop as sl
from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.gwbse.state_model import GWBSEState
from src.photophysics import stages
from tests.photophysics_cases import FORMALDEHYDE_B, Stop, declaration, run_at_r0

VERT = (*FORMALDEHYDE_B, '--r0', 'input', '--properties', 'energies')


def watched(monkeypatch, stop=None, force=None):
    """[(loop, cycles logged)] of every `equilibrate` call from here on,
    the loop named by its checkpoint's file; stop = (loop, cycle): Stop
    raised as that cycle is logged (before its checkpoint is written);
    force = (loop, cycle): the GW-BSE model's next call after that cycle
    refuses once (a refusal naming no orbital: the surface is rebuilt in
    that cycle's charges, nothing absorbed)."""
    seen, armed = [], []
    real = sl.equilibrate

    def equilibrate(state, field, *a, **kw):
        path = kw.get('checkpoint')
        name = None if path is None else os.path.basename(path).split('.')[0]
        cycles = []
        seen.append((name, cycles))
        log = kw.get('log')

        def watching(text):
            if text.startswith('solvation cycle '):
                cycle = int(text.split()[2].rstrip(':'))
                cycles.append(cycle)
                if force is not None and (name, cycle) == force:
                    armed.append(1)
                if stop is not None and (name, cycle) == stop:
                    raise Stop
            if log is not None:
                log(text)
        kw['log'] = watching
        return real(state, field, *a, **kw)
    monkeypatch.setattr(sl, 'equilibrate', equilibrate)
    evaluate = GWBSEState._evaluate

    def refusing_once(self, h, e):
        if armed and self.chain is not None:
            armed.clear()
            raise ConventionsLost('forced in the test', mixing=(),
                                  conventions=self.chain.conventions)
        return evaluate(self, h, e)
    monkeypatch.setattr(GWBSEState, '_evaluate', refusing_once)
    return seen


def vert(root, monkeypatch, **kw):
    """The vert record of a run on the store in `root` (a fresh `Run`, as a
    relaunch builds one), and the loops it ran."""
    run = run_at_r0(root, declaration(*VERT))
    seen = watched(monkeypatch, **kw)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return stages.scheme_b_vertical(run), seen, run
    finally:
        monkeypatch.undo()


RUN_DG = 1e-10   # Ha (eV below: 1e-10 Ha in eV, rounded up)


def same_vertical(got, want):
    """The two records' energies, by state and loop, within the run bar of
    the resume tests (1e-10 Ha): a resumed loop solves its SCF again, and two
    solves of one problem do not agree bitwise (1.4e-12 Ha was seen here on
    the S0 loop's ground energy)."""
    for state, loops in want['absorption_G'].items():
        for loop, g in loops.items():
            assert got['absorption_G'][state][loop] == pytest.approx(
                g, abs=RUN_DG), (state, loop)
    for state, ev in want['absorption_eV'].items():
        assert got['absorption_eV'][state] == pytest.approx(
            ev, abs=RUN_DG * 27.2114 * 1.01), state
    # the resumed run alone carries the stamp of a resume on nearby slow
    # charges (module docstring of solvation_loop); the other flags agree
    nearby = 'solvation_loop_resumed_on_nearby_slow_charges'
    stripped = {s: {l: [f for f in fl if f != nearby] for l, fl in loops.items()}
                for s, loops in got['absorption_flags'].items()}
    stripped = {s: {l: fl for l, fl in loops.items() if fl}
                for s, loops in stripped.items()}
    wanted = {s: {l: fl for l, fl in loops.items() if fl}
              for s, loops in want['absorption_flags'].items()}
    assert stripped == wanted
    assert got.get('loop_refreezes') == want.get('loop_refreezes')


def loop_files(run):
    return [n for n in run.store.names() if n.startswith('vert_loop')]


def test_a_vertical_stopped_in_the_triplets_loop_resumes_there(tmp_path,
                                                               monkeypatch):
    whole, whole_seen, _ = vert(tmp_path / 'whole', monkeypatch)
    # the triplet's equilibrium loop runs once per start (S0's charges: 'default')
    stopped = 'vert_loop_triplet_eq_state_default'
    assert stopped in dict(whole_seen), [n for n, _ in whole_seen]
    cycles = dict(whole_seen)[stopped]
    # the loop must run past its first cycle for a stop to leave something
    assert len(cycles) >= 2, cycles
    stop_at = 2
    with pytest.raises(Stop):    # a stop that never fires fails here
        vert(tmp_path / 'part', monkeypatch, stop=(stopped, stop_at))
    apart, compare = [], sl._slow_apart

    def compared(saved, now):
        apart.append(compare(saved, now))
        return apart[-1]
    monkeypatch.setattr(sl, '_slow_apart', compared)
    again, seen, run = vert(tmp_path / 'part', monkeypatch)
    # 1. every loop that had finished solved once, the stopped one resumed
    by_loop = dict(seen)
    order = [n for n, _ in whole_seen]
    finished = order[:order.index(stopped)]
    assert len(finished) >= 5, order
    for name in finished:
        assert len(by_loop[name]) == 1, (name, by_loop[name])
    assert by_loop[stopped][0] == stop_at
    same_vertical(again, whole)
    # the non-equilibrium loops stood on S0's charges solved once more: the
    # resume says so where those are not the checkpoint's to the bit (with one
    # BLAS thread they can be)
    assert apart
    assert any(a is not None for a in apart) == any(
        'solvation_loop_resumed_on_nearby_slow_charges' in fl
        for loops in again['absorption_flags'].values()
        for fl in loops.values())
    # 3. the checkpoints are gone with the record written
    assert loop_files(run) == [] and not run.store.has('vert_loops')


def test_a_vertical_stopped_after_a_rebuild_resumes_on_it(tmp_path,
                                                          monkeypatch):
    rebuilt = 'vert_loop_singlet_eq_state'
    # the singlet's equilibrium loop rebuilds its surface in cycle 3
    whole, _, _ = vert(tmp_path / 'whole', monkeypatch, force=(rebuilt, 2))
    events = whole['loop_refreezes']['S1']['eq_state']
    assert len(events) == 1 and events[0]['cycle'] == 3
    with pytest.raises(Stop):
        vert(tmp_path / 'part', monkeypatch, force=(rebuilt, 2),
             stop=(rebuilt, 4))
    # 2. nothing forced on the relaunch: the loop stands on the rebuilt
    # surface its checkpoint holds, the rebuild recorded once
    again, seen, _ = vert(tmp_path / 'part', monkeypatch)
    assert dict(seen)[rebuilt][0] == 4
    same_vertical(again, whole)
    assert np.isfinite(again['absorption_eV']['S1'])
