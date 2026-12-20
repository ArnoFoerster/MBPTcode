"""A refreeze loop that carries the outside curve's structure from its
second pass (`Base.curve_layout`) resumes bitwise between two passes.

On the walk gate's gas-phase production surface (formaldehyde/cc-pVDZ, the
photophysics run's factory and declaration with its outside curve, the
Cartesian engine; `test_walk_checkpoint`'s thresholds), the loop is held
to three passes by a tolerance no drift meets (negative: with the
structure carried, pass 2's rebuild at its minimum reads the energy of the
surface it was rebuilt from to the bit, a drift of exactly 0). The uninterrupted loop
writes every state. Its curves at the end record the pass that decided
their structure (`OutsideCurve.decided_at`): pass 1's, carried through
passes 2 and 3. A relaunch handed the state written before pass 3's rebuild
(`minimum_state`) rebuilds from the curves it restores, carries the same
structure, and lands on the uninterrupted loop's minimum and energy to the
bit (one BLAS thread: `test_walk_checkpoint.one_thread`).
"""
import dataclasses
import warnings

import pytest

import src.properties.optimize as optimize_module
from src.Base.utils.record_io import read_record
from src.properties.optimize import RefreezeNotConverged
from src.SingleReference.GW.qp_states import OutsideCurve

from test_walk_checkpoint import (kept, one_thread, production,  # noqa: F401
                                  same_walk, walk)

#: passes the loop is held to, and a tolerance no drift meets
PASSES = 3
NEVER_MEV = -1.0


def curves_of(record):
    """{side: decided_at} of the outside curves in a surface record read
    back (`read_record`)."""
    found, seen = {}, set()

    def look(o):
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, OutsideCurve):
            found[o.side] = o.decided_at
        elif isinstance(o, dict):
            for v in o.values():
                look(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                look(v)
        elif dataclasses.is_dataclass(o):
            for f in dataclasses.fields(o):
                look(getattr(o, f.name))
    look(record)
    return found


def test_a_loop_resumed_between_passes_carries_the_same_curves(tmp_path,
                                                               monkeypatch):
    monkeypatch.setattr(optimize_module, 'REFREEZE_TOL_MEV', NEVER_MEV)
    monkeypatch.setattr(optimize_module, 'REFREEZE_MAX_PASSES', PASSES)
    run, fresh = production(tmp_path)
    every, states = kept(tmp_path / 'whole')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RefreezeNotConverged)
        mol_ref, info_ref = walk(fresh(), run.mol_in, checkpoint=every)
    drifts = [p['drift_meV'] for p in info_ref['refreeze_passes']]
    print('drifts (meV):', drifts)
    assert len(drifts) == PASSES
    between = [p for p in states if read_record(p).get('rebuild')
               and read_record(p)['pass'] == PASSES]
    assert len(between) == 1
    state = read_record(between[0])
    # the surface the last pass rebuilds from carries pass 1's structure
    assert curves_of(state['surface']) and set(
        curves_of(state['surface']).values()) == {1}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RefreezeNotConverged)
        mol, info = walk(fresh(), run.mol_in, resume=state)
    assert info['resume']['pass'] == PASSES
    same_walk(mol, info, mol_ref, info_ref)
    assert info['refreeze_passes'][-1]['drift_meV'] == drifts[-1]
