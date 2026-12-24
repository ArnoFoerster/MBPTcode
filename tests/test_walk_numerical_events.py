"""A numerical event raised by a step of an ordinary walk ends the walk as not
converged, flagged, with its record, as in the refreeze loop (`REBUILD_FAILURES`);
so does one raised by the convention refreeze that answers a refused step, in the
rebuild or in the first evaluation of the rebuilt surface, and one raised at the
start; a refused input still propagates."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_states import CurveCrossesGap
from src.SingleReference.GW.real_screening import ResidueRefused
from src.Base.step_failed import QuasiparticleModelLost, StepFailed
from src.properties.optimize import (HAVE_GEOMETRIC, optimize,
                                     optimize_geometric)
from tests.molecules import WATER_AT_ORIGIN_COARSE


class Harmonic:
    """E = |R - R*|^2 / 2 about a point off the start; a geometry off the start
    raises `error`."""

    def __init__(self, mol, error):
        self.start = mol.atom_coords().copy()
        # one atom moved: a change of shape, which the walk's projection of
        # translations and rotations keeps
        self.minimum = self.start.copy()
        self.minimum[1] += 0.1
        self.error = error

    def total_gradient(self, mol=None, mf=None):
        if np.abs(mol.atom_coords() - self.start).max() > 1e-9:
            raise self.error                    # every trial geometry
        d = mol.atom_coords() - self.minimum
        return d, 0.5 * float((d ** 2).sum()), {}

    def total_energy(self, mol=None, mf=None):
        return 0.0

    def scf_factory(self, mol):
        return None

    def mean_field(self, mol=None, mf=None):
        return mol, mf

    def refreeze(self, mol):
        return self


@pytest.fixture
def water():
    return gto.M(atom=WATER_AT_ORIGIN_COARSE, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('error', [ResidueRefused('no residue here'),
                                   CurveCrossesGap('curve crosses'),
                                   np.linalg.LinAlgError('singular')])
def test_numerical_event_ends_the_walk_flagged(water, error):
    surface = Harmonic(water, error)
    with pytest.warns(RuntimeWarning, match='numerical event'):
        mol, info = optimize(surface, water, verbose=False, nudge=0.0)
    assert info['converged'] is False
    assert type(error).__name__ in info['status']
    assert info['history']


class FailsAtItsStart(Harmonic):
    """The start itself raises `error`, and the rebuild that answers a lost
    model there raises `late`."""

    def __init__(self, mol, error, late=None):
        super().__init__(mol, error)
        self.mol0, self.late = mol, late

    def total_gradient(self, mol=None, mf=None):
        raise self.error

    def refreeze(self, mol):
        raise self.late


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
@pytest.mark.parametrize('error, late', [
    (np.linalg.LinAlgError('singular'), None),
    (QuasiparticleModelLost('planted'), np.linalg.LinAlgError('singular'))])
def test_an_event_at_the_start_ends_the_walk_with_a_record(
        water, walker, error, late, tmp_path):
    """The first evaluation, and the rebuild at the start, as every later
    one: no step was taken, and the record says why."""
    if walker == 'geometric' and not HAVE_GEOMETRIC:
        pytest.skip('geomeTRIC is not installed')
    surface = FailsAtItsStart(water, error, late)
    kw = {} if walker == 'cartesian' else {'workdir': str(tmp_path)}
    walk = optimize if walker == 'cartesian' else optimize_geometric
    with pytest.warns(RuntimeWarning, match='numerical event'):
        mol, info = walk(surface, water, verbose=False, nudge=0.0, **kw)
    assert info['converged'] is False and info['history'] == []
    assert type(error).__name__ in info['status']
    if late is not None:
        event = info['convention_refreezes'][-1]
        assert event['refrozen'] is False
        assert 'LinAlgError' in event['failed']


def test_refused_input_propagates(water):
    with pytest.raises(ValueError, match='symmetry'):
        optimize(Harmonic(water, ValueError('symmetry not held')), water,
                 verbose=False, nudge=0.0)


class LosesItsModel(Harmonic):
    """Every trial geometry loses the quasiparticle model, which a walk
    answers by a refreeze at its last accepted geometry; `error` comes up in
    that rebuild (`where` 'rebuild') or when the rebuilt surface is evaluated
    there ('evaluation')."""

    def __init__(self, mol, error, where):
        super().__init__(mol, QuasiparticleModelLost('planted'))
        self.mol0, self.late, self.where = mol, error, where
        self.rebuilt = False

    def total_gradient(self, mol=None, mf=None):
        if self.rebuilt:
            raise self.late
        return super().total_gradient(mol, mf)

    def refreeze(self, mol):
        if self.where == 'rebuild':
            raise self.late
        out = LosesItsModel(mol, self.late, self.where)
        out.rebuilt = True
        return out


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
@pytest.mark.parametrize('where', ['rebuild', 'evaluation'])
@pytest.mark.parametrize('error', [ResidueRefused('no residue here'),
                                   CurveCrossesGap('curve crosses'),
                                   np.linalg.LinAlgError('singular'),
                                   ZeroDivisionError('zero'),
                                   StepFailed('lost')])
def test_an_event_in_a_refreeze_ends_the_walk_with_its_record(
        water, walker, where, error, tmp_path):
    """The walk ends on the old surface at its last accepted geometry, the
    event in its record; all but a `StepFailed` are flagged."""
    if walker == 'geometric' and not HAVE_GEOMETRIC:
        pytest.skip('geomeTRIC is not installed')
    surface = LosesItsModel(water, error, where)
    kw = {} if walker == 'cartesian' else {'workdir': str(tmp_path)}
    walk = optimize if walker == 'cartesian' else optimize_geometric
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        mol, info = walk(surface, water, verbose=False, nudge=0.0, **kw)
    assert info['converged'] is False
    assert info['status'].startswith('convention refreeze failed')
    assert type(error).__name__ in info['status']
    assert info['final_surface'] is surface
    assert np.abs(mol.atom_coords() - surface.start).max() < 1e-9
    assert len(info['history']) == 1
    event = info['convention_refreezes'][-1]
    assert event['refrozen'] is False
    assert event['failed'] == f'{type(error).__name__}: {error}'
    flagged = any('numerical event' in str(w.message) for w in seen)
    assert flagged is not isinstance(error, StepFailed)


def test_a_refused_input_in_a_refreeze_propagates(water):
    with pytest.raises(ValueError, match='symmetry'):
        optimize(LosesItsModel(water, ValueError('symmetry not held'),
                               'rebuild'), water, verbose=False, nudge=0.0)
