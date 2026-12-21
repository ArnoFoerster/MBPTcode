"""A refrozen relaxation's record describes the walk whose geometry it returns.

The refreeze (`refreeze_pass`) updates the energy, Omega, Hessian, geometry,
`converged`, `status`, `cycles` and `opt_grad_max` all to the LAST walk's
where that walk converged. A refrozen pass whose walk did NOT converge (it ran
out of cycles, or every step was refused) does not replace a converged
minimum with a geometry that is none: the minimum of the walk before stands,
on its own surface, with its own convergence. These tests pin:

  - a converged first walk followed by a refrozen pass that hits its cycle
    cap returns the first minimum, `converged` True and the first walk's
    status, the failed pass in `refreeze_info`, `refreeze_failed` naming it
    and the flag 'refreeze_pass_failed'; `history` stays the first walk's;
  - `refreeze_converged` stays the refreeze's own verdict, on its drift
    alone: the capped walk below drifts 0.54 meV, within REFREEZE_TOL_MEV
    (3 meV; a drift above it is flagged refreeze_not_converged too);
  - a refrozen pass that converges hands its flags to the record, the first
    walk's kept under `first_walk_*`;
  - `relaxation_fields` reports the walk whose geometry is returned, and
    `relaxation_flags` names the failed pass, not the stood minimum as a walk
    that did not converge (aniline_sapp S1: the refreeze pass's walk was
    refused at every step, and the stage said S1 did not relax).
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import REFREEZE_TOL_MEV
import warnings

from src.properties.excitations import relaxation_fields, relaxation_flags
from src.properties.optimize import refreeze_pass
from tests.molecules import WATER_AT_ORIGIN_COARSE

class Rebuilt:
    """A surface whose refreeze hands back another one; nothing is evaluated."""

    def refreeze(self, mol):
        return Rebuilt()


def walk_record(converged, status, cycles, residual, energy, n3,
                start=None):
    """A walk's record; `start` is the energy of its first evaluation."""
    return {'converged': converged, 'status': status, 'cycles': cycles,
            'history': ([{'e': energy if start is None else start}]
                        + [{'e': energy}] * (cycles - 1)), 'energy': energy,
            'omega': 0.2, 'grad_max': residual, 'opt_grad_max': residual,
            'optimizer': 'internal', 'hessian': np.eye(n3)}


@pytest.fixture
def water():
    return gto.M(atom=WATER_AT_ORIGIN_COARSE,
                 basis='sto-3g', verbose=0)


def refrozen(water, converged=False):
    """A converged first walk and a refrozen pass that hits its cycle cap
    (or, `converged`, one that converges)."""
    n3 = 3 * water.natm
    first = walk_record(True, 'ok', 7, 1e-4, -76.0, n3)
    # the rebuilt surface at the first minimum: 0.54 meV above the old one,
    # within REFREEZE_TOL_MEV
    second = (walk_record(True, 'ok', 5, 2e-4, -76.002, n3,
                          start=-76.0 + 2e-5) if converged else
              walk_record(False, 'max_cycle (50) reached without convergence',
                          50, 3e-3, -76.002, n3, start=-76.0 + 2e-5))
    moved = water.copy()
    moved.set_geom_(water.atom_coords() + 0.02, unit='Bohr')

    def walk(surface, mol, hessian):
        return moved, dict(second)

    old = Rebuilt()
    mol, info = refreeze_pass(walk, old, water, dict(first), verbose=False)
    return mol, info, first, second, moved, old


def test_a_failed_pass_keeps_the_first_minimum(water):
    with pytest.warns(Warning, match='did not converge'):
        mol, info, first, capped, moved, old = refrozen(water)
    assert mol is water
    for key in ('converged', 'status', 'cycles', 'opt_grad_max'):
        assert info[key] == first[key], key
    assert info['energy'] == first['energy']
    assert info['history'] == first['history']
    assert info['final_surface'] is old
    assert info['refreeze_info']['status'] == capped['status']
    assert info['refreeze_failed']['pass'] == 1
    assert 'refreeze_pass_failed' in [f['flag'] for f in info['walk_flags']]
    assert abs(info['refreeze_drift_meV']) < REFREEZE_TOL_MEV
    assert info['refreeze_converged'] is True
    assert info['refreeze_drift'] == pytest.approx(2e-5, abs=1e-12)


def test_a_converged_pass_carries_its_flags(water):
    mol, info, first, second, moved, _ = refrozen(water, converged=True)
    assert mol is moved
    for key in ('converged', 'status', 'cycles', 'opt_grad_max'):
        assert info[key] == second[key], key
        assert info['first_walk_' + key] == first[key], key
    assert info['energy'] == second['energy']
    assert 'refreeze_failed' not in info


def test_relaxation_fields_report_the_returned_walk(water):
    with pytest.warns(Warning):
        _, info, first, _, _, _ = refrozen(water)
    fields = relaxation_fields(info)
    assert fields['converged'] is True
    assert fields['status'] == first['status']
    assert fields['cycles'] == first['cycles']
    assert fields['refreeze_converged'] is True


def test_relaxation_flags_name_the_failed_pass_not_the_minimum(water):
    with pytest.warns(Warning):
        _, info, _, _, _, _ = refrozen(water)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        flags = relaxation_flags('s1', info)
    assert 'walk_not_converged' not in flags
    assert set(flags) == {'refreeze_pass_failed'}
    assert flags['refreeze_pass_failed'].startswith('pass 1: ')
