"""A walk held in the point group of its start (`Base.geometry.point_group`).

On the toy double well of `test_walk_nudge` (planar saddle, pyramidal minima),
a planar start held in its group (the molecular plane, Cs) keeps the plane:
its nudge and its force are the totally symmetric parts, so the walk ends at
the planar stationary point, where the unheld nudged walk breaks the symmetry
and reaches the pyramidal minimum. Without a hold nothing changes: the
default walk is the walk it was, to the bit.

The declaration carries the hold as a policy, stamped only where it is on,
and refuses it with the saddle check, whose escape leaves the group.

Every check asserts: pytest discards a returned verdict and passes on False.
"""
import numpy as np
import pytest

from src.Base.numerics.constants import START_NUDGE_BOHR
from src.photophysics.declaration import DeclarationRefused, refuse_choices
from src.properties.optimize import (derived_walk, optimize,
                                     optimize_geometric, start_nudge)
from src.Base.geometry.point_group import (PointGroupNotHeld, held,
                                        held_point_group, holding)
from tests.photophysics_cases import (PLANAR, DoubleWell, declaration,
                                      molecule, pyramidalization, run_of)


@pytest.fixture
def planar_start():
    """Planar, the in-plane springs stretched (the group is the plane)."""
    x = PLANAR.copy()
    x[1, 0] += 0.15
    x[2, 1] -= 0.1
    return molecule(x)


def test_the_group_is_detected_and_its_projector_is_one():
    mol = molecule(PLANAR)
    hold = held_point_group(mol)
    assert hold.group == 'C2v', 'D3h is held in its largest abelian subgroup'
    rng = np.random.default_rng(3)
    field = rng.standard_normal((mol.natm, 3))
    once = hold.project(field)
    assert np.abs(hold.project(once) - once).max() < 1e-14, 'a projector'
    assert hold.asymmetry(PLANAR + 0.1 * once) < 1e-14
    assert hold.asymmetry(PLANAR + 0.1 * field) > 1e-3
    # a start within the tolerance is found in its group and symmetrized
    near = PLANAR + 1e-6 * field
    assert held_point_group(molecule(near)).group == 'C2v'
    assert hold.asymmetry(hold.symmetrize(near)) < 1e-14
    with pytest.raises(PointGroupNotHeld):
        held_point_group(molecule(PLANAR + 0.1 * field))


@pytest.mark.parametrize('atoms, group', [
    # trans-bent acetylene (C2h), the S1 shape of its 1Delta_u state
    ('C 0 0.66 0; C 0 -0.66 0; H 1.0 1.3 0; H -1.0 -1.3 0', 'C2h'),
    # ethylene (D2h)
    ('C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.237; H 0 -0.923 1.237; '
     'H 0 0.923 -1.237; H 0 -0.923 -1.237', 'D2h'),
])
def test_a_centrosymmetric_group_is_held(atoms, group):
    """pyscf's inversion is the scalar -1: the hold carries it as -1 (3x3)."""
    from pyscf import gto
    mol = gto.M(atom=atoms, basis='sto-3g', verbose=0)
    hold = held_point_group(mol)
    assert hold.group == group
    assert hold.rotations.shape == (len(hold.rotations), 3, 3)
    for r in hold.rotations:
        assert np.abs(r @ r.T - np.eye(3)).max() < 1e-14, 'orthogonal'
    assert any(np.abs(r + np.eye(3)).max() < 1e-14 for r in hold.rotations), \
        'the inversion is held'
    x = np.asarray(mol.atom_coords(), float)
    assert hold.asymmetry(x) < 1e-10, 'the start keeps its group'
    rng = np.random.default_rng(5)
    field = rng.standard_normal(x.shape)
    assert hold.asymmetry(x + 0.1 * hold.project(field)) < 1e-12
    assert hold.asymmetry(hold.symmetrize(x + 1e-6 * field)) < 1e-12


@pytest.mark.parametrize('n, group, subgroup', [(3, 'S6', 'C3'), (4, 'S8', 'C4')])
def test_a_group_without_a_held_subgroup_is_refused_by_name(n, group, subgroup):
    """pyscf labels S6 in C3 and S8 in C4, whose operations it does not have."""
    from pyscf import gto
    atoms = []
    for symbol, radius, height, degrees in (('He', 3.0, 1.5, 0.0), ('Ne', 5.0, 2.5, 20.0)):
        for k in range(2 * n):
            t = np.radians(degrees) + k * np.pi / n
            atoms.append((symbol, (radius * np.cos(t), radius * np.sin(t), height * (-1) ** k)))
    mol = gto.M(atom=atoms, unit='Bohr', basis='sto-3g', verbose=0)
    with pytest.raises(PointGroupNotHeld, match=f'{group}, which pyscf labels in its subgroup {subgroup}'):
        held_point_group(mol)


def test_the_hold_is_scoped_to_its_walk():
    hold = held_point_group(molecule(PLANAR))
    assert held() is None
    with holding(hold):
        assert held() is hold
    assert held() is None


def test_a_held_nudge_keeps_the_group(planar_start):
    hold = held_point_group(planar_start)
    assert hold.group == 'Cs'
    start, record = start_nudge(DoubleWell(planar_start), planar_start,
                                hold=hold)
    d = record['displacement_bohr']
    assert np.linalg.norm(d, axis=1).max() == pytest.approx(START_NUDGE_BOHR,
                                                            rel=1e-12)
    assert hold.asymmetry(start.atom_coords()) < 1e-14
    assert abs(pyramidalization(start.atom_coords())) < 1e-14
    assert record['held_point_group']['group'] == 'Cs'
    plain, _ = start_nudge(DoubleWell(planar_start), planar_start)
    assert abs(pyramidalization(plain.atom_coords())) > 1e-4


@pytest.mark.parametrize('walk', [
    lambda s, m, **kw: optimize(s, m,
                                numerics=derived_walk(s, 'a capped test walk', max_cycle=200),
                                verbose=False, **kw),
    lambda s, m, **kw: optimize_geometric(s, m, verbose=False, **kw)],
    ids=['cartesian', 'geometric'])
def test_a_held_walk_keeps_the_plane(planar_start, walk):
    surface = DoubleWell(planar_start)
    hold = held_point_group(planar_start)
    kept, info = walk(surface, planar_start, hold=hold)
    assert info['converged']
    assert abs(pyramidalization(kept.atom_coords())) < 1e-10, \
        'held in the plane, the walk ends at the planar stationary point'
    assert info['held_point_group']['group'] == 'Cs'
    assert info['held_point_group']['asymmetry_bohr'] < 1e-10
    assert held() is None, 'the hold ends with the walk'
    moved, plain = walk(DoubleWell(planar_start), planar_start)
    assert plain['converged']
    assert abs(pyramidalization(moved.atom_coords())) > 0.1, \
        'unheld, the nudged walk breaks the symmetry'
    assert 'held_point_group' not in plain
    assert plain['energy'] < info['energy'] - 1e-3


def test_the_policy_is_declared_stamped_and_refused_with_the_saddle_check(tmp_path):
    off = run_of(tmp_path / 'off', '--engine', 'auto')
    assert not off.declaration.policies.hold_point_group
    assert 'hold_point_group' not in off.stamp('s1')
    assert 'hold_point_group' not in off.stamp('t1')
    on = run_of(tmp_path / 'on', '--engine', 'auto', '--hold-point-group')
    assert on.declaration.policies.hold_point_group
    assert on.stamp('s1')['hold_point_group'] is True
    assert on.stamp('t1')['hold_point_group'] is True
    assert on.declaration.identity() != off.declaration.identity()
    assert off.declaration.to_record()['policies']['hold_point_group'] is False
    with pytest.raises(DeclarationRefused, match='saddle check'):
        refuse_choices(declaration('--hold-point-group', '--saddle-check', '1'))
