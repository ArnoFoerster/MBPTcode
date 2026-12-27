"""k-mesh symmetry (`pbc_symmetry`).

* Every operation carries a one-body operator at k onto the one at Sk: the
  overlap is checked when the group is built, so the kinetic energy, with d
  shells (gth-dzvp), is the independent check (time-reversed operations
  included; Si has no inversion among pyscf's symmorphic operations).
* The stars partition the mesh; the group average of a covariant field is the
  field; unfolding from the irreducible points rebuilds it.
* The group of a 2x2x1 mesh is only the part of the crystal's group that maps
  that mesh onto itself.
* A body-centred cell has its 48 operations whatever the rounding; where pyscf's
  own search cannot fail, the operations and their order are the same.
* The average over a group of ranks, split by tau and gathered (or whole on
  each rank for a field without tau), is the serial one bit for bit.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto
from pyscf.pbc.lib.kpts import KPoints
from scipy.spatial.transform import Rotation

import src.SingleReference.Periodic.pbc_symmetry as pbc_symmetry
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import KMESH_SYMMETRY_TOL
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.Periodic.pbc_symmetry import (KMeshSymmetry, KMeshSymmetryReduced, OrbitalStars, closed_group,
                                                       crystal_operations, kmesh_symmetry)

SI_LATTICE = np.array([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715],
                       [2.715, 2.715, 0.0]])


@pytest.fixture(scope='module')
def si_dzvp():
    cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    kpts = cell.make_kpts([3, 3, 3])
    return cell, kpts, KMeshSymmetry(cell, kpts)


def test_operations_carry_the_kinetic_energy(si_dzvp):
    cell, kpts, sym = si_dzvp
    T = np.asarray(cell.pbc_intor('int1e_kin', hermi=1, kpts=kpts))
    assert sym.nop == 48 and sym.time_reversal.sum() == 24
    worst = max(np.abs(sym.rotate(s, k, T[k]) - T[sym.image[s, k]]).max()
                for s in range(sym.nop) for k in range(sym.nk))
    assert worst < KMESH_SYMMETRY_TOL


def test_stars_partition_the_mesh(si_dzvp):
    cell, kpts, sym = si_dzvp
    assert list(sym.irreducible) == sorted(set(sym.rep))
    assert sym.star_size[sym.irreducible].sum() == sym.nk == 27
    assert len(sym.irreducible) == 4
    assert all(sym.rep[sym.image[s, k]] == sym.rep[k]
               for s in range(sym.nop) for k in range(sym.nk))


def test_average_and_unfold_keep_a_covariant_field(si_dzvp):
    cell, kpts, sym = si_dzvp
    T = np.asarray(cell.pbc_intor('int1e_kin', hermi=1, kpts=kpts))
    assert np.abs(sym.symmetrize(T) - T).max() < KMESH_SYMMETRY_TOL
    assert np.abs(sym.unfold(T) - T).max() < KMESH_SYMMETRY_TOL


def test_a_lower_mesh_keeps_only_its_own_operations():
    cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    sym = KMeshSymmetry(cell, cell.make_kpts([2, 2, 1]))
    assert sym.nop == 8
    assert sym.star_size[sym.irreducible].sum() == 4


def test_a_body_centred_cell_has_all_its_operations():
    """Lattice vectors of squared length 48 bohr^2: sqrt(48)^2 is below 48 in double precision on every machine, so a search
    that compares angles meets one that is not a number and takes matrices without an inverse. The 2x2x2 mesh is Gamma, the
    corner of the zone (the last point) and the six centres of its faces. The p shell of the basis tests the rotations."""
    assert np.sqrt(48.0) * np.sqrt(48.0) < 48.0
    cell = gto.M(a=4.0 * (np.ones((3, 3)) - 2.0 * np.eye(3)), unit='B', atom='He 0 0 0', basis='gth-dzvp',
                 pseudo='gth-pade', verbose=0)
    kpts = cell.make_kpts([2, 2, 2])
    sym = KMeshSymmetry(cell, kpts)
    assert sym.nop == 48 and not sym.time_reversal.any()
    assert sym.rep.tolist() == [0, 1, 1, 1, 1, 1, 1, 7]
    T = np.asarray(cell.pbc_intor('int1e_kin', hermi=1, kpts=kpts))
    assert np.abs(sym.symmetrize(T) - T).max() < KMESH_SYMMETRY_TOL


def assert_the_kinetic_energy_is_carried(sym):
    """Every operation carries T^k onto T^{Sk}. The class keeps an operation for what it does to the overlap, to
    KMESH_SYMMETRY_TOL, so the overlap itself shows nothing. For two Gaussians of reduced exponent mu at a distance R,
    S = exp(-mu R^2) and T = mu (3 - 2 mu R^2) S, whose slope in R is at most 5 mu times that of S, and (5 + 2 L) mu for shells
    whose angular momenta add up to L. The largest mu is half the largest exponent."""
    cell = sym.cell
    T = np.asarray(cell.pbc_intor('int1e_kin', hermi=1, kpts=sym.kpts))
    exponent, l = max(cell.bas_exp(i).max() for i in range(cell.nbas)), max(cell.bas_angular(i) for i in range(cell.nbas))
    bar = (5 + 4 * l) * exponent / 2 * KMESH_SYMMETRY_TOL
    miss = np.max([np.abs(sym.rotate(s, k, T[k]) - T[sym.image[s, k]]).max() for s in range(sym.nop) for k in range(sym.nk)])
    print(f'the kinetic energy is missed by {miss:.1e} (bar {bar:.1e})')
    assert miss < bar


def closed(R):
    held = {tuple(r) for r in R.reshape(-1, 9)}
    return {tuple(p) for p in (R[:, None] @ R[None]).reshape(-1, 9)} == held


@pytest.mark.parametrize('a, unit, atom, mesh, found, used', [
    pytest.param(8.0 * np.eye(3), 'B', [('He', [8.0 * x] * 3) for x in (0.12345648, 0.87654348)], [2, 2, 2], 12, 6, id='rounding'),
    pytest.param([[2.5, 0, 0], [0, 2.5, 0], [2e-6, 0, 20.0]], 'A', 'He 0 0 0', [2, 2, 1], 4, 4, id='tilt')])
def test_an_operation_pyscf_cannot_carry_out_is_left_out(a, unit, atom, mesh, found, used):
    """rounding: the inversion takes one atom onto the other to 3e-7 bohr, but their coordinates round to different sixth
    decimals, and pyscf finds no image. Without it six of twelve operations are left. tilt: a third vector off the normal by
    1e-7 leaves a square lattice the mirror along the tilt, the half turn about its normal and the inversion."""
    cell = gto.M(a=a, unit=unit, atom=atom, basis='gth-szv', pseudo='gth-pade', verbose=0)
    kpts = cell.make_kpts(mesh)
    sym = KMeshSymmetry(cell, kpts)
    operations = np.array([op.rot for op in sym._ops])[~sym.time_reversal]
    assert len(crystal_operations(cell)) == found and len(operations) == used
    assert closed(operations)
    assert_the_kinetic_energy_is_carried(sym)
    assert sym.star_size[sym.irreducible].sum() == sym.nk


@pytest.mark.parametrize('atom, mesh, used, message', [
    pytest.param([[0.12345648] * 3, [0.87654348] * 3], [2, 2, 1], 2, '2 of the 4 ', id='inversion'),
    pytest.param([[0.12345648, 0.12345652, 0.0]], [2, 2, 1], 2, '2 of the 4 ', id='diagonal'),
    pytest.param([[0.12345648, 0.12345652, 0.0]], [2, 1, 1], 2, None, id='diagonal, not of the mesh')])
def test_the_flag_counts_the_operations_of_the_mesh(atom, mesh, used, message):
    """Operations that pyscf cannot carry out, since coordinates equal to 3e-7 bohr round to different sixth decimals.
    inversion: of the twelve operations about the diagonal of the cube, the mesh has the identity, the inversion, the exchange of
    x and y and their product, and the two with the inversion are lost. diagonal: the exchange of x and y and its product with
    the mirror along z are lost; a mesh with other divisions along x than along y does not have them, and nothing is missing."""
    cell = gto.M(a=8.0 * np.eye(3), unit='B', atom=[('He', 8.0 * np.array(x)) for x in atom], basis='gth-szv',
                 pseudo='gth-pade', verbose=0)
    flags = []
    with collecting(flags):
        sym = KMeshSymmetry(cell, cell.make_kpts(mesh))
    assert (~sym.time_reversal).sum() == used
    assert [f['flag'] for f in flags] == ([] if message is None else ['pbc_kmesh_symmetry_reduced'])
    assert message is None or message in flags[0]['message']


FCC = 2.715 * (np.ones((3, 3)) - np.eye(3))


def group_of(a, unit, atom, basis='gth-szv'):
    """(symmetry, flags) on 2x2x2, in a basis with p shells whose neighbours overlap."""
    cell = gto.M(a=a, unit=unit, atom=atom, basis=basis, pseudo='gth-pade', verbose=0)
    flags = []
    with collecting(flags):
        sym = KMeshSymmetry(cell, cell.make_kpts([2, 2, 2]))
    return sym, [f['flag'] for f in flags]


def test_a_nearly_cubic_cell_has_the_rotations_of_the_cube():
    """An edge longer by 1e-8 bohr gives elements above 1 in the Cartesian matrices of eight operations, whose arccos is not a
    number, and a shorter one angles wrong by the root of the difference."""
    cube, flags = group_of(8.0 * np.eye(3), 'B', 'C 0 0 0')
    assert cube.nop == 48 and flags == []
    for s in range(48):                                             # signed permutations of the p shell, to rounding
        assert np.array_equal(np.abs(cube.rotation(s, 0)) > 0.5, np.abs(cube.rotation(s, 0)) > 1e-14)
    for edge in (8.00000001, 7.99999999, 8.0000000001):
        sym, flags = group_of(np.diag([edge, 8.0, 8.0]), 'B', 'C 0 0 0')
        worst = max(np.abs(sym.rotation(s, k) - cube.rotation(s, k)).max() for s in range(48) for k in range(8))
        print(f'edge {edge}: {sym.nop} operations, rotations off by {worst:.1e}, flags {flags}')
        assert sym.nop == 48 and flags == [] and np.array_equal(sym.image, cube.image)
        assert worst < 1e-12
        assert_the_kinetic_energy_is_carried(sym)


def test_an_operation_that_misses_the_overlap_is_left_out():
    """The second atom of silicon moved by 5e-7 Angstrom along z. The identity, the half turn about z and the two mirrors that
    hold z are exact and stay, with time reversal, though a threefold axis comes earlier in the search."""
    sym, flags = group_of(FCC, 'A', 'Si 0 0 0; Si 1.3575 1.3575 1.3575005')
    assert sym.nop == 8 and sym.time_reversal.sum() == 4
    assert closed(np.array([op.rot for op in sym._ops[:4]]))
    assert flags == ['pbc_kmesh_symmetry_reduced']
    assert_the_kinetic_energy_is_carried(sym)
    with pytest.warns(KMeshSymmetryReduced, match='of the .* symmetry operations'):
        group_of(FCC, 'A', 'Si 0 0 0; Si 1.3575 1.3575 1.3575005')


@pytest.mark.parametrize('decimals', [6, 7])
def test_a_hexagonal_crystal_typed_with_a_few_decimals(decimals):
    """Hexagonal boron nitride with its lattice vectors and atoms (Angstrom) rounded, as in an input file. The threefold axis
    then holds only nearly. The half turn that keeps the first lattice vector, two mirrors and the identity are exact and stay,
    with time reversal."""
    a = np.array([[2.504, 0.0, 0.0], [-1.252, 1.252 * np.sqrt(3.0), 0.0], [0.0, 0.0, 8.0]])
    atoms = np.array([[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]]) @ a
    cell = gto.M(a=a.round(decimals), atom=list(zip('BN', atoms.round(decimals))), basis='gth-szv', pseudo='gth-pade', verbose=0)
    flags = []
    with collecting(flags):
        sym = KMeshSymmetry(cell, cell.make_kpts([3, 3, 1]))
    assert sym.nop == 8 and sym.time_reversal.sum() == 4 and len(sym.irreducible) == 4
    assert closed(np.array([op.rot for op in sym._ops[:4]]))
    assert [f['flag'] for f in flags] == ['pbc_kmesh_symmetry_reduced']
    assert_the_kinetic_energy_is_carried(sym)


@pytest.mark.parametrize('angle', [3e-8, 1e-7, 1e-6])
def test_a_crystal_turned_by_a_little_keeps_its_operations(angle):
    """A cube of carbon atoms with d shells, turned as a whole: it has every operation exactly. pyscf's angles take a cosine
    within 1e-12 of 1 as 1 there, and the shells would be turned wrongly by the angle."""
    T = Rotation.from_rotvec(angle * np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)).as_matrix()
    sym, flags = group_of(8.0 * T.T, 'B', 'C 0 0 0', basis='gth-dzvp')
    assert sym.nop == 48 and flags == []
    assert_the_kinetic_energy_is_carried(sym)
    cube = group_of(8.0 * np.eye(3), 'B', 'C 0 0 0', basis='gth-dzvp')[0]
    assert np.array_equal(sym.image, cube.image)
    p = [pbc_symmetry.shell_rotations(sym.cell, op)[1] for op in sym._ops]
    want = [T @ pbc_symmetry.shell_rotations(cube.cell, op)[1] @ T.T for op in cube._ops]
    off = np.abs(np.array(p) - want).max()
    print(f'turned by {angle:.0e}: the p shell is off by {off:.1e}')
    assert off < 2e-9                                               # pyscf sets Cartesian elements below 1e-9 to zero


@pytest.mark.parametrize('where', ['held exactly', 'nearly held'])
@pytest.mark.parametrize('fault', ['order of p', 'not a number'])
def test_a_wrong_rotation_of_the_orbitals_is_refused(monkeypatch, where, fault):
    """Another order of the p functions than that of the integrals, or no number, planted in the operations that silicon holds
    exactly, or with one atom moved by 5e-7 Angstrom only in those that it holds nearly: such an operation may be left out for
    what the crystal misses, and not for more."""
    shells = pbc_symmetry.shell_rotations
    nearly, planted = where == 'nearly held', []

    def wrong(cell, op):
        D = list(shells(cell, op))
        if op.rot_is_eye or (pbc_symmetry.misfit(cell, op) > 1e-8) != nearly:
            return D
        planted.append(op)
        D[1] = np.full((3, 3), np.nan) if fault == 'not a number' else D[1][np.ix_([1, 2, 0], [1, 2, 0])]
        return D

    monkeypatch.setattr(pbc_symmetry, 'shell_rotations', wrong)
    with pytest.raises(RuntimeError, match='convention'):
        group_of(FCC, 'A', f'Si 0 0 0; Si 1.3575 1.3575 {"1.3575005" if nearly else "1.3575"}')
    assert planted


def test_orbitals_that_are_not_numbers_are_refused():
    cell = gto.M(a=4.0 * np.eye(3), atom='He 0 0 0', basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    kpts, n = cell.make_kpts([1, 1, 2]), cell.nao_nr()
    S = np.asarray(cell.pbc_intor('int1e_ovlp', hermi=1, kpts=kpts))
    with pytest.raises(ValueError, match='breaks the symmetry'):
        OrbitalStars(KMeshSymmetry.time_reversal_only(cell, kpts), np.full((2, n, n), np.nan), np.zeros((2, n)), [1, 1], S, np.inf)


def test_the_operations_make_a_group():
    """A quarter turn without its square is left out. The tilt of 5e-8 is inside the tolerance once and outside it twice, so
    the search meets that case: a quarter turn changes the angle to the third vector by it and a half turn by twice as much.
    The class uses a group too: it takes a k-point to every point of its star equally often, so that a sum over the irreducible
    points weighted by their stars is the full one."""
    one, turn = np.eye(3, dtype=int), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.array_equal(closed_group(np.array([one, turn, turn.T, -one])), [one, -one])
    whole = np.array([one, turn, turn @ turn, turn.T])
    assert np.array_equal(closed_group(whole), whole)
    cell = gto.M(a=[[2.5, 0, 0], [0, 2.5, 0], [1e-6, 0, 20.0]], atom='He 0 0 0', basis='gth-szv', pseudo='gth-pade', verbose=0)
    R = crystal_operations(cell)
    assert closed(R) and 4 <= len(R) < 16
    sym = KMeshSymmetry(cell, cell.make_kpts([3, 3, 1]))
    assert closed(np.array([op.rot for op in sym._ops])[~sym.time_reversal])
    for k in sym.irreducible:
        times = np.bincount(sym.image[:, k], minlength=sym.nk)
        assert np.array_equal(times, np.where(sym.rep == k, sym.nop / sym.star_size[k], 0))


FACES = [(0, 0, 0), (4, 4, 0), (4, 0, 4), (0, 4, 4)]


@pytest.mark.parametrize('sides, atom, settings, mesh, count', [
    pytest.param((8, 8, 8), [('C', np.add(r, s)) for r in FACES for s in ((0, 0, 0), (2, 2, 2))], {}, [3, 3, 3], 24, id='diamond'),
    pytest.param((8, 8, 8), [('He', r) for r in FACES], {'magmom': [1, 1, -1, -1]}, [3, 3, 3], 16, id='opposite-moments'),
    pytest.param((8, 8, 6), [('H', (0, 0, 0)), ('Li', (0, 0, 3.5))], {}, [3, 3, 2], 8, id='polar'),
    pytest.param((8, 8, 20), [('He', (0, 0, 0))], {'dimension': 2}, [3, 3, 1], 8, id='layer')])
def test_the_operations_are_those_of_pyscf_where_its_search_is_safe(sides, atom, settings, mesh, count):
    """Orthogonal vectors of whole length: the roots of their squares are exact and no cosine exceeds 1. The operations, their
    order and the image of every k-point are then pyscf's."""
    cell = gto.M(a=np.diag(np.array(sides, dtype=float)), unit='B', atom=atom, basis='gth-szv', pseudo='gth-pade', verbose=0,
                 **settings)
    kpts = cell.make_kpts(mesh)
    want = KPoints(cell, kpts).build(space_group_symmetry=True, time_reversal_symmetry=True)
    sym = KMeshSymmetry(cell, kpts)
    assert len(want.ops) == count
    assert np.array_equal(crystal_operations(cell), [op.rot for op in want.ops])
    assert np.array_equal(sym.image, want.k2opk.T)
    assert np.array_equal(sym.time_reversal, np.arange(sym.nop) >= count)


def test_trivial_group_changes_nothing():
    sym = kmesh_symmetry(None, np.zeros((5, 3)), False)
    field = np.random.default_rng(0).normal(size=(5, 2, 3, 3))
    assert sym.symmetrize(field) is field
    assert list(sym.irreducible) == list(range(5)) and (sym.star_size == 1).all()


def test_a_shifted_mesh_is_refused():
    cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    with pytest.raises(ValueError, match='Gamma-centred'):
        KMeshSymmetry(cell, cell.make_kpts([2, 2, 2], scaled_center=[0.25, 0.25, 0.25]))


def test_time_reversal_of_a_mesh_without_gamma():
    """k = -3/8, -1/8, 1/8, 3/8 and the transfers 0, 1/4, 1/2, 3/4."""
    cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    sym = KMeshSymmetry.time_reversal_only(cell, cell.make_kpts([1, 1, 4], with_gamma_point=False))
    assert sym.image[1].tolist() == [3, 2, 1, 0]
    assert sym.transfer_image[1].tolist() == [0, 3, 2, 1]
    assert sym.irreducible.tolist() == [0, 1] and sym.transfer_irreducible.tolist() == [0, 1, 2]


@pytest.mark.parametrize('inner', [(5,), (2,), ()], ids=['tau5', 'tau2', 'no-tau'])
def test_average_over_ranks_is_the_serial_one(si_dzvp, inner):
    """Split over 3 ranks by tau (tau2 leaves one rank empty) and gathered, or
    whole on each rank without tau: the serial average bit for bit."""
    cell, kpts, sym = si_dzvp
    rng = np.random.default_rng(1)
    shape = (sym.nk,) + inner + (cell.nao_nr(),) * 2
    field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    serial = sym.symmetrize(field)
    for out in run_simulated(lambda comm: sym.symmetrize(field), 3):
        assert out.shape == serial.shape and out.flags.c_contiguous
        assert np.array_equal(out, serial)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
