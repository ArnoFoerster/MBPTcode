"""What a GW-BSE walk on a SolvatedSurface still holds after a resume, after a
refreeze and from one cycle of its solvation loops to the next (water C1
cc-pVDZ, G1 factors, dense Casida, scheme D).

A resumed walk rebuilds its frozen chain on the recorded orbitals and checks
them with one Fock matrix; a refreeze builds a second surface beside the first;
every cycle of a loop has a mean field, a forward pass and factors of its own.
None may leave arrays behind that nothing reads again: they stood on every
rank until the walk's end and nearly doubled its memory.

  1. resume on two simulated ranks (PBE0 on ISDF-K, 250 points, gas, S1): no
     rank builds the restored reference's fit whole or pivots its points
     again, its tiles are gone after the first evaluation, the check of its orbitals is made, and the energy
     and the force at the next geometry are those of the surface never stopped.
  2. refreeze (Hartree-Fock on density fitting, toluene, S1): the old surface,
     which a walk keeps, has dropped its forward pass and its factors, and its
     medium holds no cavity integrals even before; its last result, record and
     identity are untouched.
  3. evaluated again after its refreeze, the old surface gives the energy and
     the force of one that was never refrozen.
  4. once the rebuilt surface has built its own model, it holds neither the old
     surface's model nor its chain.
  5. a convention event answered by a walk no longer holds the arrays of the
     evaluation that raised it, nor do the errors behind it.
  6. on two simulated ranks (S1 in toluene) every cycle's mean field is
     converged beside no forward pass, no unfinished reverse pass and no
     factor rows of a cycle before, and beside no other mean field than the
     chain's reference and the last cycle's; the loop's energy and the force
     after it are those of one rank.
  7. a walk's next geometry builds its model beside no forward pass of the
     last one, also where that one was refused after its forward pass.

Run: python -m pytest -q tests/test_walk_memory_release.py
"""
import gc
import os
import sys
import threading
import warnings
import weakref
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.factorization import isdf_jk
from src.Base.step_failed import StepFailed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.pcm_factorization import _TILES
from src.environments.reaction_field import ContinuumField, NoMedium
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.solvated_surface import SolvatedSurface
from src.properties import optimize
from tests import test_gwbse_solvation_loop as loops
from tests.test_hf_state_ranks import make_isdf

#: Ha and Ha/Bohr: a surface restored from its record against the one never
#: stopped, and a surface evaluated twice from other start charges
DG, DGRAD = 1e-9, 1e-7
#: Ha: max |F_ia| the restored orbitals may show on the divided fit
RESIDUAL = 1e-6
#: Bohr: the step to the next geometry
STEP = 0.02


def next_geometry():
    return loops.molecule(
        STEP * np.random.default_rng(5).standard_normal((3, 3)))


def surface_of(mol, medium, make_scf, ground=True):
    """S1 of water in `medium`, one model built at the first geometry and
    moved to every later one, as a walk's surface does."""
    first, numerics = [], loops.numerics(mol)

    def make_state(m, field):
        if not first:
            first.append(loops.setup(m, 'singlet', field=field, num=numerics,
                                     scf_factory=make_scf)[1])
            return first[0]
        return first[0].at(m, make_scf, field.transition_environment())
    grounds = {} if not ground else {'make_ground': lambda m, f: loops.setup(
        m, 'ground', field=f, num=numerics, scf_factory=make_scf)[1]}
    return SolvatedSurface(mol, medium, make_state, label='S1',
                           numerics=numerics, **grounds)


def toluene(mol):
    return ContinuumField.from_environment(loops.screening(mol))


def in_toluene():
    mol = loops.molecule()
    return mol, surface_of(mol, toluene, loops.make_scf)


def tiles(field):
    return [pcm for pcm in field._pcm.values() if vars(pcm).get(_TILES)]


def resumed(_comm, pivoted):
    """On one rank: (whole fit built, tiles left, max |F_ia|, the energy and
    force at the next geometry, restored and never stopped, and how often the
    walk and the restored surface pivoted). pivoted: the thread of every
    pivot run so far."""
    me = threading.get_ident()
    warnings.simplefilter('ignore')
    mol, near = loops.molecule(), next_geometry()
    walk = surface_of(mol, NoMedium, make_isdf, ground=False)
    walk.total_gradient(mol)
    record = walk.to_record()
    g, e, _ = walk.total_gradient(near)
    first = pivoted.count(me)
    back = surface_of(near, NoMedium, make_isdf, ground=False).restore(record)
    g_back, e_back, _ = back.total_gradient(near)
    chain = back._surface_key
    return (chain.mf0.with_df.built,
            getattr(chain.mf0, '_distributed', None) is not None,
            chain.scf_residual, (e, np.array(g)), (e_back, np.array(g_back)),
            (first, pivoted.count(me) - first))


def test_a_resumed_walk_fits_its_reference_over_the_ranks(monkeypatch):
    pivoted, pivot = [], isdf_jk.pivoted_points

    def counted(*args, **kwargs):
        pivoted.append(threading.get_ident())
        return pivot(*args, **kwargs)
    monkeypatch.setattr(isdf_jk, 'pivoted_points', counted)
    for whole, left, residual, walked, back, runs in run_simulated(
            resumed, 2, pivoted):
        assert runs == (1, 0), 'pivot runs of the walk, and after its resume'
        assert not whole, 'a rank built the whole fit of the reference'
        assert not left, 'the reference kept its tiles'
        assert residual <= RESIDUAL
        assert abs(back[0] - walked[0]) <= DG
        assert np.abs(back[1] - walked[1]).max() <= DGRAD


def test_a_refrozen_surface_drops_its_working_arrays():
    mol, surface = in_toluene()
    surface.total_gradient(mol)
    last, identity = surface.last, surface.identity()
    chain = last['state'].chain
    forward = weakref.ref(chain.evaluations.get(mol).shared)
    assert not tiles(last['field']), 'the medium keeps its cavity integrals'
    energy = last['result'].energy
    rebuilt = surface.refreeze(mol)
    assert rebuilt is not surface
    gc.collect()
    assert forward() is None, 'the forward pass is still held'
    assert surface.last is last and last['result'].energy == energy
    assert surface.identity() == identity
    assert surface.to_record()['chain'] is not None
    # what a walk's commit and record read of that geometry
    assert chain.evaluations.get(mol).solution is not None


def test_the_old_surface_still_evaluates():
    """The pass that rebuilt it may give no minimum: the walk then returns
    to it."""
    results = []
    for refrozen in (True, False):
        mol, surface = in_toluene()
        surface.total_gradient(mol)
        if refrozen:
            surface.refreeze(mol)
        g, e, _ = surface.total_gradient(mol)
        results.append((e, np.array(g)))
    (e_a, g_a), (e_b, g_b) = results
    assert abs(e_a - e_b) <= DG
    assert np.abs(g_a - g_b).max() <= DGRAD


def test_a_rebuilt_surface_holds_no_old_model():
    mol, surface = in_toluene()
    surface.total_energy(mol)
    state = weakref.ref(surface.last['state'])
    chain = weakref.ref(surface._surface_key)
    rebuilt = surface.refreeze(mol)
    rebuilt.total_energy(mol)
    del surface
    gc.collect()
    assert state() is None, 'the old model is still held'
    assert chain() is None, 'the old chain is still held'
    # and the rebuilt surface moves on without it
    assert np.isfinite(rebuilt.total_energy(next_geometry()))


def looped(_comm):
    """On one rank: [(forward passes, unfinished reverse passes, factor rows,
    mean fields besides the chain's reference and the last call's) held as
    each later cycle's SCF starts], the same after the loop, whether the loop
    converged, and its (energy, force)."""
    warnings.simplefilter('ignore')
    mol = loops.molecule()
    # each rank holds its own rows of the factors, as a production run does
    field, state = loops.setup(mol, 'singlet', num=with_setting(
        loops.numerics(mol), 'layout.sliced', True))

    def held():
        kept = state.chain.evaluations.values()
        return (sum(v.shared is not None for v in kept),
                sum(len(v.reverse) for v in kept),
                len(state.chain.factorization._rows_cache),
                sum(mf() is not None and mf() is not state.chain.mf0
                    and mf() is not state.mf for mf in made))
    seen, made, solve = [], [], state._scf

    def watched(h, e):
        if state.chain is not None:
            seen.append(held())
        result = solve(h, e)
        made.append(weakref.ref(state.mf))
        return result
    state._scf = watched
    result = loops.loop(state, field)
    gc.collect()
    after = held()
    return (seen, after, result.converged,
            (result.energy, np.array(loops.sl.force(state, field, result))))


def test_a_loop_cycle_starts_beside_nothing_of_the_last():
    *_, (energy, force) = run_simulated(looped, 1)[0]
    for seen, after, converged, (e, g) in run_simulated(looped, 2):
        assert abs(e - energy) <= DG
        assert np.abs(g - force).max() <= DGRAD
        # the mean field of the second call is the first that can stay behind
        # it, seen from the fourth on
        assert converged and len(seen) >= 3
        # what a cycle holds when it ends: the count below is of these
        assert after == (1, 1, 1, 0)
        assert set(seen) == {(0, 0, 0, 0)}


def test_a_new_geometry_starts_beside_nothing_of_the_last():
    mol, surface = in_toluene()
    surface.total_gradient(mol)
    chain = surface.last['state'].chain
    forward = weakref.ref(chain.evaluations.get(mol).shared)
    assert forward() is not None
    held, make_state = [], surface.make_state

    def watched(m, field):
        held.append(forward() is not None)
        return make_state(m, field)
    surface.make_state = watched
    surface.total_energy(next_geometry())
    assert held == [False]


def test_a_refused_geometry_leaves_nothing_beside_the_next():
    mol, surface = in_toluene()
    surface.total_gradient(mol)
    chain = surface._surface_key

    def forwards():
        return sum(v.shared is not None for v in chain.evaluations.values())

    def refused(*args, **kwargs):
        raise StepFailed('refused')
    # after the forward pass, where a root is lost
    chain.excitation_density = refused
    with pytest.raises(StepFailed):
        surface.total_energy(next_geometry())
    del chain.excitation_density
    assert surface.last is None and forwards() == 1
    held, make_state = [], surface.make_state

    def watched(m, field):
        held.append(forwards())
        return make_state(m, field)
    surface.make_state = watched
    surface.total_energy(loops.molecule(0.5 * STEP * np.ones((3, 3))))
    assert held == [0]


class Arrays:
    """Stands for the arrays of a failed evaluation."""


def test_an_answered_event_holds_no_arrays():
    held = []

    def solve():
        arrays = Arrays()
        held.append(weakref.ref(arrays))
        raise np.linalg.LinAlgError('singular')

    def evaluate():
        arrays = Arrays()
        held.append(weakref.ref(arrays))
        try:
            solve()
        except np.linalg.LinAlgError as cause:
            raise StepFailed('refused') from cause

    try:
        evaluate()
    except StepFailed as exc:
        event = exc
    gc.collect()
    assert [ref() is not None for ref in held] == [True, True]
    # an event no rebuild answers
    assert optimize.convention_refreeze(SimpleNamespace(), None, event) is None
    gc.collect()
    assert [ref() is not None for ref in held] == [False, False]
    assert str(event) == 'refused'
