"""A far start of the S1 walk under scheme B (`Policies.far_start`,
--far-start XYZ with --solvent-scheme scheme-b-eq): the walk starts on a
loop surface built at the start, as the T1 walk's far start does.

  * the declaration is accepted under scheme B, and the s1 stamp carries the
    start's sha256 as in the gas phase;
  * the s1 stage builds the loop surface at the start, with none of the
    orbital groups the vertical absorbed at R0, never R0's chain, and walks
    from the start; the record names the start ('far_start', and the chain
    reference built at the start with no chain record);
  * slow (MBPT_SLOW_GATES=1): formaldehyde/cc-pVDZ in toluene, the scheme-B
    stage tests' run (DF SCF, TDA, G1 factors, the AO-product fit on 900
    points, the admitted set), both walks held in the point group of their
    start (C2v) on the Cartesian engine. The S1 walk from a planar start with a stretched CO bond and
    an opened HCH angle reaches the S1 walk from R0's stationary point:
    every atom within WALK_GEOMETRY_TOL Bohr after placing, G_eq within
    WALK_ENERGY_TOL Ha. The held walks compare one stationary point: the S1
    minimum of formaldehyde is pyramidal, and an unheld walk from planar R0
    without the saddle check stops at the planar saddle, which the nudge does
    not leave. The Cartesian engine, because a geomeTRIC walk held in C2v
    under scheme B leaves its group (by 0.08 Bohr here, unflagged), which this
    test does not measure.

WALK_GEOMETRY_TOL: two walks converged to GEOM_OPT_CONV stop within a few
of its steps of the stationary point, 3 step_max. WALK_ENERGY_TOL: the two
walks end on surfaces refrozen at their own end points, which agree to the
refreeze tolerance (REFREEZE_TOL_MEV).

Run: python -m pytest -q tests/test_s1_far_start_scheme_b.py
"""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import (GEOM_OPT_CONV, HARTREE_TO_EV,
                                         REFREEZE_TOL_MEV)
from src.photophysics import stages
from src.photophysics.declaration import FarStart
from tests.photophysics_cases import (FORMALDEHYDE_B, Stop, declaration,
                                      refusing, run_at_r0)

#: Formaldehyde, Angstrom: the S1 walk's supplied start, planar (C2v) with a
#: stretched CO bond and an opened HCH angle.
GIVEN = [('C', (0.0, 0.0, -0.5296)), ('O', (0.0, 0.0, 0.7504)),
         ('H', (0.0, 1.0029, -1.0723)), ('H', (0.0, -1.0029, -1.0723))]
WALK_GEOMETRY_TOL = 3 * GEOM_OPT_CONV['step_max']
WALK_ENERGY_TOL = REFREEZE_TOL_MEV * 1e-3 / HARTREE_TO_EV
SLOW = pytest.mark.skipif(
    not os.environ.get('MBPT_SLOW_GATES'),
    reason='two scheme-B S1 walks of formaldehyde in toluene; '
           'MBPT_SLOW_GATES=1 runs them')


def far_declaration(*extra):
    """The scheme-B declaration of FORMALDEHYDE_B with the S1 walk's far
    start at GIVEN (the command line's --far-start, set on the policies)."""
    d = declaration(*FORMALDEHYDE_B, *extra)
    start = FarStart('; '.join(f'{a} {x} {y} {z}' for a, (x, y, z) in GIVEN))
    return replace(d, policies=replace(d.policies, far_start=start))


def test_scheme_b_takes_a_far_start_and_stamps_it(tmp_path):
    d = far_declaration()
    assert d.scheme_b and d.policies.far_start is not None
    run = run_at_r0(tmp_path / 'far', d)
    plain = run_at_r0(tmp_path / 'r0', declaration(*FORMALDEHYDE_B))
    assert run.stamp('s1')['far_start'] == d.policies.far_start.sha256()
    assert plain.stamp('s1')['far_start'] is None


def test_the_s1_stage_walks_from_a_loop_surface_at_the_start(tmp_path,
                                                             monkeypatch):
    run = run_at_r0(tmp_path, far_declaration())
    for name in ('reference', 'rebuilt_at', 'started_at'):
        monkeypatch.setattr(run, name, refusing(
            f'{name} was called for a scheme-B walk from its far start'))
    asked = {}

    class Surface:
        def label(self):
            return 'the stand-in loop surface'

    surface = Surface()

    def loop_surface(kind, mol, where, absorbed=()):
        asked.update(kind=kind, built_at=np.array(mol.atom_coords()),
                     where=where, absorbed=absorbed)
        return surface
    monkeypatch.setattr(run, 'loop_surface', loop_surface)

    def walked(run_, stage, surface_, start, resume, hess_init=None):
        asked.update(stage=stage, walked=surface_,
                     start=np.array(start.atom_coords()))
        raise Stop
    monkeypatch.setattr(stages, 'walked_minimum', walked)
    with pytest.raises(Stop):
        stages.s1_minimum(run)
    start = run.start_molecule()
    assert asked['kind'] == 'singlet' and asked['absorbed'] == ()
    assert np.array_equal(asked['built_at'], start.atom_coords())
    assert 'far start' in asked['where']
    assert asked['stage'] == 's1' and asked['walked'] is surface
    assert np.array_equal(asked['start'], start.atom_coords())
    assert np.abs(start.atom_coords() - run.mol0.atom_coords()).max() > 0.1


def placed(x, y):
    """(x placed on y by the rotation, or rotation and mirror image, that
    fits it best; the largest atom deviation), Bohr."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ yc)
    moved = xc @ (vt.T @ u.T).T + y.mean(0)
    return moved, float(np.max(np.linalg.norm(moved - y, axis=1)))


@SLOW
def test_a_far_start_reaches_the_stationary_point_of_the_walk_from_r0(
        tmp_path):
    held = ('--hold-point-group', '--engine', 'cartesian')
    r0_run = run_at_r0(tmp_path / 'r0', declaration(*FORMALDEHYDE_B, *held))
    far_run = run_at_r0(tmp_path / 'far', far_declaration(*held))
    r0 = stages.s1_minimum(r0_run)
    far = stages.s1_minimum(far_run)
    sha = far_run.declaration.policies.far_start.sha256()
    assert far['far_start']['sha256'] == sha
    assert far['chain_reference'] == {'built_at': 'start', 'sha256': sha,
                                      'record': None}
    assert r0['far_start'] is None
    assert r0['converged'] and far['converged']
    _, dr = placed(np.asarray(r0['props']['coords_bohr']),
                   np.asarray(far['props']['coords_bohr']))
    de = abs(r0['G_eq'] - far['G_eq'])
    print(f'scheme-B S1 stationary point from R0 ({r0["cycles"]} cycles) and '
          f'from the far start ({far["cycles"]}): max atom deviation '
          f'{dr:.1e} Bohr, |dG_eq| {de:.1e} Ha')
    assert dr < WALK_GEOMETRY_TOL, dr
    assert de < WALK_ENERGY_TOL, de


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
