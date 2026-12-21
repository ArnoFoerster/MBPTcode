"""A scheme-B force taken directly on a loop surface resumes after a stop
(`stages.Run.loop_surface(..., checkpoint=)`, `SolvatedSurface`, "A loop
checkpoint").

WHAT BREAKS IF THIS FAILS. A force timing calls `run.loop_surface('singlet',
mol, 'R0').total_gradient(mol)`: one solvation loop, which at production size
runs 8 to 14 hours a cycle, and kept nothing, so a run that reached its wall
clock lost the whole loop. The surface's first evaluation now keeps a
checkpoint after every cycle, under the stamp of the declaration
(`Run.loop_checkpoints('force')`), and a relaunch:

1. stopped in the state's loop: solves the S0 loop that seeds it once in its
   converged charges, resumes the state's loop at the cycle it stopped in, and
   returns the energy and force of the uninterrupted run; the files stay
   until the caller removes them (`drop_loop_checkpoints`);
2. refuses a checkpoint of another declaration, of another geometry, and of
   a loop tied to the gradient, never resumes it.

Water cc-pVDZ in toluene, scheme B on the DF mean field, the Tamm-Dancoff
singlet, the AO-product fit on 600 points.

Run: python -m pytest -q tests/test_force_loop_checkpoint.py
"""
import os
import warnings

import numpy as np
import pytest

from src.Base.geometry.geometry import molecule_at
from src.environments import solvation_loop as sl
from src.photophysics.store import StoreRefused
from tests.photophysics_cases import (SCHEME_B_RUN, WATER_AUG, Stop,
                                      declaration, run_at_r0)

#: water in cc-pVDZ (WATER_AUG follows SCHEME_B_RUN on the command line)
WATER = (*WATER_AUG[:4], '--basis', 'cc-pvdz', *WATER_AUG[6:])
OPTIONS = (*SCHEME_B_RUN, *WATER, '--r0', 'input', '--properties', 'energies')
STATE_LOOP = 'force_loop_singlet_eq_state'


def watched(monkeypatch, stop=None):
    """[(loop, cycles logged)] of every `equilibrate` call from here on, a
    loop named by its checkpoint's file (None without one); stop = (loop,
    cycle): Stop raised as that cycle is logged (before its checkpoint is
    written)."""
    seen = []
    real = sl.equilibrate

    def equilibrate(state, field, *a, **kw):
        path = kw.get('checkpoint')
        name = None if path is None else os.path.basename(path).split('.')[0]
        cycles = []
        seen.append((name, cycles))
        log = kw.get('log')

        def watching(text):
            if text.startswith('solvation cycle '):
                cycles.append(int(text.split()[2].rstrip(':')))
                if stop is not None and (name, cycles[-1]) == stop:
                    raise Stop
            if log is not None:
                log(text)
        kw['log'] = watching
        return real(state, field, *a, **kw)
    monkeypatch.setattr(sl, 'equilibrate', equilibrate)
    return seen


def force(root, monkeypatch, *extra, keep=True, **kw):
    """(energy, gradient, the loops it ran, the run) of the singlet's force
    at R0 on a fresh `Run` on the store in `root` (as a relaunch builds one),
    its first loop kept in the store when `keep`."""
    run = run_at_r0(root, declaration(*OPTIONS, *extra))
    seen = watched(monkeypatch, **kw)
    try:
        kept = run.loop_checkpoints('force')('singlet.eq_state') if keep else None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            surface = run.loop_surface('singlet', run.mol0, 'R0',
                                       checkpoint=kept)
            gradient, energy, _ = surface.total_gradient(run.mol0)
        return energy, gradient, seen, run
    finally:
        monkeypatch.undo()


def loop_files(run):
    return [n for n in run.store.names() if n.startswith('force_loop')]


def test_a_force_stopped_in_its_loop_resumes_there(tmp_path, monkeypatch):
    energy, gradient, whole_seen, _ = force(tmp_path / 'whole', monkeypatch,
                                            keep=False)
    # a loop with no checkpoint is the loop as it was
    assert all(name is None for name, _ in whole_seen)
    cycles = [c for _, c in whole_seen][-1]
    assert len(cycles) >= 2, cycles
    with pytest.raises(Stop):    # a stop that never fires fails here
        force(tmp_path / 'part', monkeypatch, stop=(STATE_LOOP, 2))
    again_e, again_g, seen, run = force(tmp_path / 'part', monkeypatch)
    by_loop = dict(seen)
    # the seed loop solved once more in its converged charges, the state's
    # loop resumed at the cycle it stopped in
    assert len(by_loop[STATE_LOOP + '_ground']) == 1
    assert by_loop[STATE_LOOP][0] == 2
    assert again_e == energy
    assert np.array_equal(again_g, gradient)
    # the files stay for the caller, who removes them
    assert STATE_LOOP + '.json' in loop_files(run)
    run.drop_loop_checkpoints('force')
    assert loop_files(run) == [] and not run.store.has('force_loops')


def test_a_checkpoint_of_another_declaration_is_refused(tmp_path, monkeypatch):
    with pytest.raises(Stop):
        force(tmp_path / 'a', monkeypatch, stop=(STATE_LOOP, 2))
    with pytest.raises(StoreRefused, match='another declaration'):
        force(tmp_path / 'a', monkeypatch, '--loop-tol-q', '1e-6')


def test_a_loop_tied_to_the_gradient_keeps_no_checkpoint(tmp_path,
                                                         monkeypatch):
    with pytest.raises(ValueError, match='tied to the gradient'):
        force(tmp_path / 'a', monkeypatch, '--loop-tolerance',
              'gradient-tied')


def test_a_checkpoint_of_another_geometry_is_refused(tmp_path, monkeypatch):
    with pytest.raises(Stop):
        force(tmp_path / 'a', monkeypatch, stop=(STATE_LOOP, 2))
    run = run_at_r0(tmp_path / 'a', declaration(*OPTIONS))
    path = run.loop_checkpoints('force')('singlet.eq_state')
    moved = molecule_at(run.mol0, run.mol0.atom_coords() + 1e-3)
    surface = run.loop_surface('singlet', moved, 'moved', checkpoint=path)
    with pytest.raises(ValueError, match='another loop'):
        surface.total_gradient(moved)
