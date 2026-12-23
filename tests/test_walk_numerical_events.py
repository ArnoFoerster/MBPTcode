"""A numerical event raised by a step of an ordinary walk ends the walk as not
converged, flagged, with its record, as in the refreeze loop (`REBUILD_FAILURES`);
a refused input still propagates."""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_states import CurveCrossesGap
from src.SingleReference.GW.real_screening import ResidueRefused
from src.properties.optimize import optimize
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


def test_refused_input_propagates(water):
    with pytest.raises(ValueError, match='symmetry'):
        optimize(Harmonic(water, ValueError('symmetry not held')), water,
                 verbose=False, nudge=0.0)
