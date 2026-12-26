"""The geomeTRIC walk reports a walk that did not converge instead of dying.

geomeTRIC raises `GeomOptNotConvergedError` when its iteration cap is reached.
Uncaught, that killed every caller -- inside the refreeze a refrozen walk
that ran out of iterations threw away the walk that had converged before it
-- and a walk that did finish was stamped `converged: True` whatever happened.
These tests stand in for geomeTRIC's driver (`run_optimizer`) with a stub that
calls the walk's engine at chosen geometries and then returns or raises, so no
real optimization runs:

  - a walk that hits the cap returns its last geometry and trace with
    `converged` False and a status naming the cap; an evaluation that
    raises `StepFailed` is reported the same way, with its message, and
    every other exception of the driver or an evaluation propagates;
  - the refreeze stops cleanly on such a walk, the converged minimum before
    it standing; so it does where the rebuilt surface fails at its first
    evaluation, by a refused step, a numerical event or a state below the
    reference, in the Cartesian walk as well;
  - the refrozen walk starts from the Hessian the walk before it ENDED with
    (not the first walk's starting guess) and writes under its own prefix;
  - an evaluation whose force was taken on a solvation loop that did not
    converge is kept, and its step's history entry names the flag, in the
    Cartesian walk as well.
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerical_flags import flag
from src.Base.numerics.numerics import Numerics
from src.Base.step_failed import StepFailed
from src.SingleReference.GW.qp_states import CurveCrossesGap
from src.SingleReference.GW.real_screening import ResidueRefused
import src.properties.optimize as optimize_module
from src.properties.optimize import (ReferenceCrossed, RefreezeNotConverged,
                                     optimize, optimize_geometric)

geometric_optimize = pytest.importorskip('geometric.optimize')
from geometric.errors import GeomOptNotConvergedError  # noqa: E402
from tests.molecules import WATER_AT_ORIGIN_COARSE

#: Bohr: where the stub's last evaluation stands, off the start.
STEP = 0.01
#: The Hessian, Ha/Bohr^2 on the diagonal, the stub's converged walk ends with.
H_END = 0.7
#: Bohr: where the stub's converged walk ends, off its start. Not a rigid
#: motion -- a refreeze shift is measured on superposed geometries, so a
#: walk that only translated would not have moved.
MOVE = 0.05 + np.array([[0.0, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, -0.02]])


class Harmonic:
    """E = |R - R*|^2 / 2 about a point 0.05 Bohr from the start; refreezing
    returns a new surface with the same minimum."""

    def __init__(self, mol):
        self.mol0 = mol
        self.minimum = mol.atom_coords() + 0.05

    def total_gradient(self, mol=None, mf=None):
        d = (self.mol0 if mol is None else mol).atom_coords() - self.minimum
        return d, 0.5 * float((d ** 2).sum()), {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def refreeze(self, mol):
        out = Harmonic(mol)
        out.minimum = self.minimum
        return out


@pytest.fixture
def water():
    return gto.M(atom=WATER_AT_ORIGIN_COARSE,
                 basis='sto-3g', verbose=0)


def stub(monkeypatch, outcomes):
    """Replace geomeTRIC's driver by one that plays `outcomes` in order.

    Each outcome is 'converge' (evaluate the start and the minimum, write
    H_END where the Cartesian Hessian is asked for, return the minimum),
    'cap' (evaluate the start and a point STEP off it, then raise the
    iteration-cap error) or an exception instance raised after one
    evaluation. Returns the list of keyword dicts each call received."""
    calls = []

    def run_optimizer(**kw):
        calls.append(kw)
        outcome = outcomes[len(calls) - 1]
        engine = kw['customengine']
        start = np.asarray(engine.M.xyzs[0]) / BOHR_TO_ANGSTROM
        engine.calc_new(start.ravel(), None)
        if outcome == 'converge':
            minimum = start + MOVE
            engine.calc_new(minimum.ravel(), None)
            n3 = start.size
            np.savetxt(kw['write_cart_hess'], H_END * np.eye(n3))
            return SimpleNamespace(xyzs=[minimum * BOHR_TO_ANGSTROM])
        if outcome == 'cap':
            engine.calc_new((start + STEP).ravel(), None)
            raise GeomOptNotConvergedError(
                'Optimizer.optimizeGeometry() failed to converge.')
        raise outcome

    monkeypatch.setattr(optimize_module, 'run_optimizer', run_optimizer)
    return calls


def test_the_iteration_cap_is_a_status_not_an_exception(monkeypatch, water):
    stub(monkeypatch, ['cap'])
    mol_opt, info = optimize_geometric(
        Harmonic(water), water, numerics=Numerics(walk={'max_cycle': 7}),
        verbose=False)
    assert info['converged'] is False
    assert info['status'] == 'maxiter (7) reached without convergence'
    assert info['cycles'] == 2 and len(info['history']) == 2
    assert np.allclose(mol_opt.atom_coords(), water.atom_coords() + STEP,
                       atol=1e-10)
    assert info['energy'] == info['history'][-1]['e']
    assert info['refreeze_shift'] is None
    assert info['refreeze'] == 'not measured'


def test_a_failed_step_is_reported(monkeypatch, water):
    stub(monkeypatch, [StepFailed('the followed state left the roots')])
    mol_opt, info = optimize_geometric(Harmonic(water), water, verbose=False)
    assert info['converged'] is False
    assert info['status'] == 'StepFailed: the followed state left the roots'
    assert np.allclose(mol_opt.atom_coords(), water.atom_coords(), atol=1e-10)


@pytest.mark.parametrize('error', [ResidueRefused('no residue here'),
                                   CurveCrossesGap('curve crosses')])
def test_a_numerical_event_ends_the_walk_flagged(monkeypatch, water, error):
    stub(monkeypatch, [error])
    with pytest.warns(RuntimeWarning, match='numerical event'):
        _, info = optimize_geometric(Harmonic(water), water, verbose=False)
    assert info['converged'] is False
    assert info['status'].startswith(type(error).__name__)


def test_any_other_driver_failure_propagates(monkeypatch, water):
    stub(monkeypatch, [RuntimeError('Gradient contains nan')])
    with pytest.raises(RuntimeError, match='Gradient contains nan'):
        optimize_geometric(Harmonic(water), water, verbose=False)


def test_refreeze_not_attempted_after_an_unconverged_first_walk(monkeypatch,
                                                                water):
    calls = stub(monkeypatch, ['cap'])
    _, info = optimize_geometric(Harmonic(water), water, refreeze=1,
                                 verbose=False)
    assert len(calls) == 1
    assert info['refreeze'] == 'not measured: the first pass did not converge'


def test_refreeze_stops_cleanly_on_a_pass_that_hits_the_cap(monkeypatch,
                                                            water):
    calls = stub(monkeypatch, ['converge', 'cap'])
    mol_opt, info = optimize_geometric(Harmonic(water), water, refreeze=1,
                                       verbose=False)
    assert len(calls) == 2
    assert info['refreeze'] == 'measured'
    # the rebuilt surface is the same one: no drift at the minimum
    assert info['refreeze_drift'] == 0.0
    assert info['refreeze_converged'] is True
    assert info['refreeze_info']['converged'] is False
    assert 'without convergence' in info['refreeze_info']['status']
    # the first walk's minimum stands, with its own convergence: the failed
    # pass is named, not returned
    assert np.allclose(mol_opt.atom_coords(), water.atom_coords() + MOVE,
                       atol=1e-10)
    assert info['converged'] is True
    assert info['refreeze_failed']['pass'] == 1
    assert 'refreeze_pass_failed' in [f['flag'] for f in info['walk_flags']]


def test_the_refrozen_walk_starts_from_the_last_hessian_under_its_own_prefix(
        monkeypatch, water):
    calls = stub(monkeypatch, ['converge', 'converge'])
    n3 = 3 * water.natm
    optimize_geometric(Harmonic(water), water, refreeze=1, verbose=False,
                       hess_init=0.3 * np.eye(n3))
    assert len(calls) == 2
    assert np.allclose(calls[0]['hess_data'], 0.3 * np.eye(n3))
    for call in calls[1:]:
        assert np.allclose(call['hess_data'], H_END * np.eye(n3))
    prefixes = [call['prefix'] for call in calls]
    hessians = [call['write_cart_hess'] for call in calls]
    assert len(set(prefixes)) == 2 and len(set(hessians)) == 2
    assert len({os.path.dirname(p) for p in prefixes}) == 1


class FailsOnceRebuilt(Harmonic):
    """Harmonic, but the surface rebuilt at the minimum does not evaluate."""

    def __init__(self, mol, error, broken=False):
        super().__init__(mol)
        self.error, self.broken = error, broken

    def total_gradient(self, mol=None, mf=None):
        if self.broken:
            raise self.error
        return super().total_gradient(mol, mf)

    def refreeze(self, mol):
        out = FailsOnceRebuilt(mol, self.error, broken=True)
        out.minimum = self.minimum
        return out


@pytest.mark.parametrize('error', [
    StepFailed('no root'), CurveCrossesGap('curve crosses'),
    ResidueRefused('no residue here'), np.linalg.LinAlgError('singular'),
    ArithmeticError('diverged')], ids=lambda e: type(e).__name__)
def test_the_first_minimum_survives_a_rebuilt_surface_that_fails(
        monkeypatch, water, error):
    """The walk on the rebuilt surface raises at its start, so the refreeze
    loop is told of the error itself: a walk that ended there with a status
    instead would be warned about as one that gave no evaluation."""
    stub(monkeypatch, ['converge', 'converge'])
    with pytest.warns(RefreezeNotConverged,
                      match='pass 1 of the refreeze loop raised'):
        mol_opt, info = optimize_geometric(
            FailsOnceRebuilt(water, error), water, refreeze=1, verbose=False)
    assert np.allclose(mol_opt.atom_coords(), water.atom_coords() + MOVE,
                       atol=1e-10)
    assert info['converged'] is True
    assert info['refreeze_failed']['pass'] == 1
    assert info['refreeze_failed']['reason'] == (
        f'{type(error).__name__}: {error}')
    assert info['refreeze_info'] == {
        'converged': False, 'status': f'{type(error).__name__}: {error}'}
    assert 'refreeze_not_converged' in [f['flag'] for f in info['walk_flags']]


@pytest.mark.parametrize('walker', [optimize, optimize_geometric])
def test_the_first_minimum_survives_a_rebuilt_state_below_the_reference(
        monkeypatch, water, walker):
    """`ReferenceCrossed` ends a walk with a record in place of an exception,
    here an empty one: no drift can be read from it."""
    stub(monkeypatch, ['converge', 'converge'])
    surface = FailsOnceRebuilt(water, ReferenceCrossed(water, -0.01))
    # not a rigid motion, which the Cartesian walk projects out
    surface.minimum = water.atom_coords() + MOVE
    kw = ({} if walker is optimize_geometric else
          {'hess_init': np.eye(3 * water.natm)})
    with pytest.warns(RuntimeWarning):
        mol_opt, info = walker(surface, water, refreeze=1, verbose=False, **kw)
    assert info['converged'] is True
    assert len(info['history']) > 0
    # the first walk moved, and its minimum is what is returned
    assert np.abs(mol_opt.atom_coords() - water.atom_coords()).max() > 1e-3
    assert np.isclose(info['energy'], surface.total_energy(mol_opt))
    assert info['refreeze_failed']['pass'] == 1
    assert 'ReferenceCrossed' in info['refreeze_failed']['reason']
    assert info['refreeze_info']['reference_crossed']['omega'] == -0.01
    assert info['refreeze_drift'] is None
    assert info['refreeze_converged'] is False
    assert info['final_surface'] is surface
    assert 'refreeze_not_converged' in [f['flag'] for f in info['walk_flags']]


class LoopStops(Harmonic):
    """`Harmonic` whose second evaluation raises the flag of a force on an
    unconverged solvation loop, and another that no step entry names; its
    minimum is no rigid motion away, which a walk projects out."""
    evaluations = 0

    def __init__(self, mol):
        super().__init__(mol)
        self.minimum = mol.atom_coords() + MOVE

    def identity(self):
        return None

    def total_gradient(self, mol=None, mf=None):
        self.evaluations += 1
        if self.evaluations == 2:
            flag('solvation_force_on_unconverged_loop', 'planted', RuntimeWarning)
            flag('isdf_fit_failed', 'planted', RuntimeWarning)
        return super().total_gradient(mol, mf)


@pytest.mark.filterwarnings('ignore:planted')
def test_a_step_on_an_unconverged_loop_names_it(monkeypatch, water):
    named = {'flags': ['solvation_force_on_unconverged_loop']}
    stub(monkeypatch, ['cap'])
    _, geometric = optimize_geometric(
        LoopStops(water), water, numerics=Numerics(walk={'max_cycle': 7}),
        verbose=False)
    states = []
    _, cartesian = optimize(LoopStops(water), water, verbose=False,
                            hess_init=np.eye(3 * water.natm),
                            checkpoint=states.append)
    # stopped at the step it stands on, before that step has its entry
    stopped = next(s for s in states if s.get('step_flags'))
    assert 'flags' not in stopped['history'][-1]
    again = LoopStops(water)
    again.evaluations = 2           # the resumed walk raises no flag itself
    _, resumed = optimize(again, water, verbose=False, resume=stopped)
    for info in (geometric, cartesian, resumed):
        entries = info['history']
        assert len(entries) > 1
        assert 'flags' not in entries[0]
        assert {k: v for k, v in entries[1].items() if k == 'flags'} == named
        assert all('flags' not in h for h in entries[2:])
