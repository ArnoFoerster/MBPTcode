"""A T1 walk from a supplied geometry (`Policies.t1_far_start`,
--t1-far-start XYZ): the triplet walked from that geometry on a chain built
there, its own reference as the S1 walk's far start is, with no S1 walk.

  * --t1-far-start declares it (t1_start 'far'); with --t1-start s1 or r0
    it is refused, naming the conflict, and a declaration whose t1_start and
    t1_far_start disagree is refused; the stamps of t1 and of every stage
    that reads it carry the start's sha256, and a run that does not declare
    it keeps the stamps of before;
  * the t1 stage builds the chain at the start ('t1_start_chain'), never
    R0's, walks from the start with no prior Hessian and no s1 record, and
    the record names the start ('t1_start': its geometry and sha256);
  * slow (MBPT_SLOW_GATES=1): formaldehyde/cc-pVDZ in the gas phase, the tests' production
    surface (G3, the admitted set, the Cartesian engine, one refreeze), with
    the saddle check: the T1 walk from a pyramidalized start with a
    stretched CO bond reaches the minimum of the T1 walk from R0. (Without
    the saddle check the walk from R0 stops at the planar inversion saddle,
    6.3 mHa above the pyramidal minimum, which the nudge does not leave.) Placed on each other (rotation, and the
    mirror image the nudge may pick), every atom within WALK_GEOMETRY_TOL
    Bohr, and the two minima's T1 energies within WALK_ENERGY_TOL Ha.

WALK_GEOMETRY_TOL: two walks converged to GEOM_OPT_CONV stop within a few
of its steps of the minimum, 3 step_max. WALK_ENERGY_TOL: the two walks end
on surfaces whose conventions were refrozen at their own minima, which
agree to the refreeze tolerance (REFREEZE_TOL_MEV).

Run: python -m pytest -q tests/test_t1_far_start.py
"""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, GEOM_OPT_CONV,
                                         HARTREE_TO_EV, REFREEZE_TOL_MEV)
from src.photophysics import stages
from src.photophysics.declaration import DeclarationRefused, FarStart
from src.photophysics.records import label
from tests.photophysics_cases import (Stop, declaration, refusing, run_at_r0)

#: Formaldehyde, Angstrom: the T1 walk's supplied start, pyramidalized with
#: a stretched CO bond (a stand-in for another method's T1 minimum).
GIVEN = [('C', (0.0, 0.0, -0.5296)), ('O', (0.0, 0.0, 0.7804)),
         ('H', (0.35, 0.9429, -1.0623)), ('H', (0.35, -0.9429, -1.0623))]
WALK_GEOMETRY_TOL = 3 * GEOM_OPT_CONV['step_max']
SLOW = pytest.mark.skipif(
    not os.environ.get('MBPT_SLOW_GATES'),
    reason='two T1 walks of formaldehyde; MBPT_SLOW_GATES=1 runs them')
WALK_ENERGY_TOL = REFREEZE_TOL_MEV * 1e-3 / HARTREE_TO_EV


def written(path, atoms=GIVEN):
    path.write_text(f'{len(atoms)}\n\n' + '\n'.join(
        f'{a} {x} {y} {z}' for a, (x, y, z) in atoms) + '\n')
    return str(path)


def test_the_option_its_refusals_and_its_stamps(tmp_path):
    path = written(tmp_path / 't1_start.xyz')
    far = declaration('--t1-far-start', path)
    assert far.policies.t1_start == 'far'
    assert isinstance(far.policies.t1_far_start, FarStart)
    for named in ('s1', 'r0'):
        with pytest.raises(SystemExit, match='--t1-far-start .* --t1-start '
                           f'{named}'):
            declaration('--t1-far-start', path, '--t1-start', named)
    plain = declaration()
    assert plain.policies.t1_start == 's1'
    assert plain.policies.t1_far_start is None
    for t1_start, t1_far in (('far', None), ('s1', far.policies.t1_far_start),
                             ('r0', far.policies.t1_far_start)):
        with pytest.raises(DeclarationRefused, match='t1_far_start'):
            declaration(policies=replace(plain.policies, t1_start=t1_start,
                                         t1_far_start=t1_far))
    run = run_at_r0(tmp_path / 'far', far)
    before = run_at_r0(tmp_path / 's1', plain)
    sha = far.policies.t1_far_start.sha256()
    for stage in ('t1', 'vib', 'rate'):
        assert run.stamp(stage)['t1_start'] == 'far'
        assert run.stamp(stage)['t1_far_start'] == sha
        assert 't1_far_start' not in before.stamp(stage)
    assert run.stamp('s1') == before.stamp('s1')


def test_the_t1_stage_walks_from_the_start_on_its_own_chain(tmp_path,
                                                            monkeypatch):
    run = run_at_r0(tmp_path, declaration(
        '--t1-far-start', written(tmp_path / 't1_start.xyz')))
    monkeypatch.setattr(run, 'reference', refusing('R0 was evaluated for a '
                                                   'T1 walk from its start'))
    monkeypatch.setattr(run, 'rebuilt_at', refusing('R0\'s chain was rebuilt '
                                                    'for a T1 walk from its '
                                                    'start'))
    asked = {}

    class Surface:
        def label(self):
            return 'the stand-in surface'

    surface = Surface()

    class Manifold:
        def surface(self, key, first_point=None):
            asked['surface'] = key
            return surface

    def started_at(mol, record='s1_start_chain'):
        asked.update(built_at=np.array(mol.atom_coords()), record=record)
        return Manifold()
    monkeypatch.setattr(run, 'started_at', started_at)

    def walked(run_, stage, surface_, start, resume, hess_init=None):
        asked.update(stage=stage, walked=surface_, hess_init=hess_init,
                     start=np.array(start.atom_coords()))
        raise Stop
    monkeypatch.setattr(stages, 'walked_minimum', walked)
    monkeypatch.setattr(type(run), 'reusable', lambda self, name: False)
    assert not run.store.has('s1')
    with pytest.raises(Stop):
        stages.t1_minimum(run)
    start = run.start_molecule(run.declaration.policies.t1_far_start)
    assert np.array_equal(asked['built_at'], start.atom_coords())
    assert asked['record'] == 't1_start_chain'
    assert asked['surface'] == run.t_key and asked['walked'] is surface
    assert asked['stage'] == 't1' and asked['hess_init'] is None
    assert np.array_equal(asked['start'], start.atom_coords())
    # the start is not R0
    assert np.abs(start.atom_coords() - run.mol0.atom_coords()).max() > 0.1


def placed(x, y):
    """(x placed on y by the rotation, or rotation and mirror image, that
    fits it best; the largest atom deviation), Bohr."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ yc)
    moved = xc @ (vt.T @ u.T).T + y.mean(0)
    return moved, float(np.max(np.linalg.norm(moved - y, axis=1)))


@SLOW
def test_a_supplied_start_reaches_the_minimum_of_the_walk_from_r0(tmp_path):
    out = {}
    for name, extra in (('r0', ('--saddle-check', '1', '--t1-start', 'r0')),
                        ('far', ('--saddle-check', '1', '--t1-far-start',
                                 written(tmp_path / 't1_start.xyz')))):
        run = run_at_r0(tmp_path / name, declaration(*extra,
                                                     qp_states='admitted'))
        record = stages.t1_minimum(run)
        out[name] = (record, label(run.t_key))
    (r0, key), (far, _) = out['r0'], out['far']
    assert r0['t1_start'] == {'from': 'r0'}
    assert far['t1_start']['from'] == 'far'
    assert far['t1_start']['record'] == 't1_start_chain'
    x = np.asarray(r0['props']['coords_bohr'])
    y = np.asarray(far['props']['coords_bohr'])
    _, dr = placed(x, y)
    de = abs(r0['props']['energy'][key] - far['props']['energy'][key])
    start = np.array([c for _, c in GIVEN]) / BOHR_TO_ANGSTROM
    _, from_start = placed(start, y)
    print(f'T1 minimum from R0 and from the supplied start: max atom '
          f'deviation {dr:.1e} Bohr (start {from_start:.2f} Bohr from it), '
          f'|dE| {de:.1e} Ha')
    assert dr < WALK_GEOMETRY_TOL, dr
    assert de < WALK_ENERGY_TOL, de


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
