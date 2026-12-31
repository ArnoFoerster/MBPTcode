"""The q -> 0 head from the small transfers of a mesh (`pbc_head_limit`): lattice sums only, no electronic structure.

The model is the small-q form itself, eps^-1_00(q) = 1 / (n.eps.n) for a given dielectric tensor, whose head is the Madelung
constant of 4 pi / (q.eps.q). That constant is checked first, where the tensor turns the supercell into a cube. A crystal is one
helium atom on the lattice, except where the atoms lower its symmetry."""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV, PBC_SCGW_HEAD_SHELLS
from src.SingleReference.Periodic import pbc_head_limit
from src.SingleReference.Periodic.pbc_head_limit import (HeadOfAStack, anisotropic_madelung, crystal_rotations, head_limit, in_range,
                                                         invariant_tensors, inverse_dielectric, warn_of_vacuum)
from src.SingleReference.Periodic.pbc_scgw_sigma import KPointDFScreening
from src.SingleReference.Periodic.pbc_symmetry import KMeshSymmetry

CUBE = 2.8372974795           # Madelung constant of a simple cubic lattice times its edge


def hexagonal(a, c):
    return [[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]]


def centred(a, c):
    return 0.5 * np.array([[-a, a, c], [a, -a, c], [a, a, -c]])


def crystal(vectors, atom='He 0 0 0', **settings):
    return gto.M(a=np.array(vectors), atom=atom, basis='gth-szv', pseudo='gth-pade', verbose=0, **settings)


def model(limit, eps):
    """eps^-1_00(q) - 1 at the transfers of the limit, 0 at q = 0."""
    q2 = limit.qnorm ** 2
    return np.divide(q2, np.einsum('qi,ij,qj->q', limit.qvec, eps, limit.qvec), out=np.ones(len(q2)), where=q2 > 1e-12) - 1.0


def test_the_constant_of_an_isotropic_and_of_a_stretched_medium():
    cell = crystal(np.diag([4.0, 5.0, 6.0]))
    kpts = cell.make_kpts([3, 2, 2])
    chi = anisotropic_madelung(cell, kpts, np.eye(3))
    assert abs(anisotropic_madelung(cell, kpts, 7.0 * np.eye(3)) - chi / 7.0) < 1e-7
    eps = np.array([2.0, 3.0, 5.0])                    # supercell edges sqrt(eps) L: the medium makes them L, a cube
    cube = crystal(np.diag(np.sqrt(eps)) * 10.0, unit='B')
    assert abs(anisotropic_madelung(cube, cube.make_kpts([1, 1, 1]), np.diag(eps)) - CUBE / 10.0 / np.sqrt(30.0)) < 1e-7
    slab = crystal(np.diag([5.0, 5.0, 10.0]) * np.sqrt(eps), unit='B')
    assert abs(anisotropic_madelung(slab, slab.make_kpts([2, 2, 1]), np.diag(eps)) - CUBE / 10.0 / np.sqrt(30.0)) < 1e-7


@pytest.mark.parametrize('vectors, atom, count', [
    (np.eye(3) * 4.0, 'He 0 0 0', 0),
    (2.0 * (np.ones((3, 3)) - np.eye(3)), 'He 0 0 0', 0),
    (2.715 * (np.ones((3, 3)) - np.eye(3)), 'Si 0 0 0; Si 1.3575 1.3575 1.3575', 0),
    (np.eye(3) * 4.0, 'H 0 0 0; H 0 0 0.8', 1),                        # a cubic cell and a crystal that is not
    (hexagonal(3.2, 5.2), 'He 0 0 0', 1),
    (centred(3.8, 9.5), 'He 0 0 0', 1),
    (np.eye(3) * 4.0, 'He 0.49382592 0.49382592 0.49382592; He 3.50617392 3.50617392 3.50617392', 1),
    ([[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [2e-6, 0.0, 20.0]], 'He 0 0 0', 3),               # tilted: no longer tetragonal
    (np.diag([4.0, 4.5, 5.0]), 'He 0 0 0', 2),
    (np.diag([4.0, 4.5, 5.0]), 'He 0 0 0; He 1.1 1.7 0.0', 3),
    (np.diag([4.0, 4.5, 5.0]), 'He 0 0 0; H 1.1 1.7 0.6; Li 2.1 0.3 2.2', 5)])
def test_the_tensors_a_crystal_allows(vectors, atom, count):
    R = crystal_rotations(crystal(vectors, atom, spin=None))
    E = invariant_tensors(R)
    assert len(E) == count
    assert np.abs(np.einsum('mij,nij->mn', E, E) - np.eye(count)).max(initial=0.0) < 1e-12
    assert np.abs(np.einsum('sik,mkl,sjl->msij', R, E, R) - E[:, None]).max(initial=0.0) < 1e-6


def test_the_rotations_of_a_crystal_do_not_depend_on_rounding():
    """Body-centred, with vectors of squared length 48 bohr^2. In double precision sqrt(48)^2 is below 48 on every machine, so
    the cosine between two equal images of lattice vectors is above 1 and their angle not a number. A search that compares
    angles lets matrices without an inverse pass there. The cube has 48 rotations, the signed permutations of its axes."""
    assert np.sqrt(48.0) * np.sqrt(48.0) < 48.0
    R = crystal_rotations(crystal(centred(8.0, 8.0), unit='B'))
    assert len(R) == len(np.unique(np.round(R), axis=0)) == 48
    assert np.abs(R - np.round(R)).max() < 1e-12
    assert np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() < 1e-12


def test_the_rotations_of_a_slab_do_not_depend_on_rounding():
    """The same in two dimensions: a centred rectangle with vectors of squared length 52 bohr^2. It has the identity, the half
    turn and two mirrors, and each leaves the normal alone."""
    assert np.sqrt(52.0) * np.sqrt(52.0) < 52.0
    R = crystal_rotations(crystal([[4.0, 6.0, 0.0], [4.0, -6.0, 0.0], [0.0, 0.0, 20.0]], unit='B', dimension=2))
    want = [np.diag([x, y, 1.0]) for x in (-1.0, 1.0) for y in (-1.0, 1.0)]
    assert len(R) == 4
    assert all(np.abs(R - w).max(axis=(1, 2)).min() < 1e-12 for w in want)


FACES = 'He 0 0 0; He 2 2 0; He 2 0 2; He 0 2 2'


@pytest.mark.parametrize('vectors, atom, settings, count', [
    pytest.param(2.715 * (np.ones((3, 3)) - np.eye(3)), 'Si 0 0 0; Si 1.3575 1.3575 1.3575', {}, 48, id='diamond-with-glides'),
    pytest.param(hexagonal(3.2, 5.2), 'He 0.3 0.2 0.1', {}, 24, id='hexagonal-off-the-origin'),
    pytest.param(np.eye(3) * 4.0, FACES, {}, 48, id='four-cells-in-one'),
    pytest.param(np.eye(3) * 4.0, FACES, {'magmom': [1, 1, -1, -1]}, 16, id='layers-of-opposite-moment'),
    pytest.param(np.diag([4.0, 4.0, 12.0]), 'He 0 0 0', {'dimension': 2}, 8, id='square-layer'),
    pytest.param(hexagonal(3.2, 12.0), 'He 0 0 0', {'dimension': 2}, 12, id='hexagonal-layer'),
    pytest.param(hexagonal(3.2, 12.0), f'He 0 0 0; He 0 {3.2 / np.sqrt(3.0)} 0.5', {'dimension': 2}, 6, id='buckled-layer')])
def test_the_number_of_rotations_of_a_crystal(vectors, atom, settings, count):
    R = crystal_rotations(crystal(vectors, atom, **settings))
    assert len(R) == len(np.unique(np.round(R, 8), axis=0)) == count


@pytest.mark.parametrize('vectors, eps, mesh', [
    pytest.param(hexagonal(3.189, 5.185), [5.2, 5.2, 5.4], [2, 2, 2], id='wurtzite-222'),
    pytest.param(hexagonal(3.189, 5.185), [5.2, 5.2, 5.4], [3, 3, 3], id='wurtzite-333'),
    pytest.param(hexagonal(3.189, 5.185), [5.2, 5.2, 5.4], [4, 4, 2], id='wurtzite-442'),
    pytest.param(np.diag([3.992, 3.992, 4.036]), [5.2, 5.2, 5.1], [2, 2, 2], id='nearly-cubic-222'),
    pytest.param(np.diag([3.992, 3.992, 4.036]), [5.2, 5.2, 5.1], [3, 3, 3], id='nearly-cubic-333'),
    pytest.param(centred(3.784, 9.515), [5.8, 5.8, 5.4], [3, 3, 3], id='anatase-333'),
    pytest.param(np.diag([4.0, 4.5, 5.0]), [5.0, 5.2, 5.4], [3, 3, 3], id='orthorhombic-333')])
def test_the_head_of_a_crystal_that_is_not_cubic(vectors, eps, mesh):
    cell = crystal(vectors)
    kpts, eps = cell.make_kpts(mesh), np.diag(eps)
    limit = head_limit(cell, kpts, PBC_SCGW_HEAD_SHELLS)
    want = anisotropic_madelung(cell, kpts, eps)
    error = HARTREE_TO_EV * (limit.madelung + limit.shift @ model(limit, eps) - want)
    print(f'chi {limit.madelung:.5f}, head {want:.5f} Ha, error {1e3 * error:.3f} meV')
    assert abs(error) < 5e-3


LOW = {   # atoms of lower symmetry than their orthogonal lattice, and a dielectric tensor they allow
    'monoclinic': ('He 0 0 0; He 1.1 1.7 0', [[2.5, 0.15, 0.0], [0.15, 2.6, 0.0], [0.0, 0.0, 2.4]]),
    'triclinic': ('He 0 0 0; H 1.1 1.7 0.6; Li 2.1 0.3 2.2', [[2.5, 0.12, 0.1], [0.12, 2.6, -0.08], [0.1, -0.08, 2.4]])}


@pytest.mark.parametrize('kind, mesh', [('monoclinic', [3, 2, 2]), ('monoclinic', [3, 3, 3]), ('triclinic', [3, 3, 3])])
def test_one_value_stands_for_a_star(kind, mesh):
    """On 3x2x2 a transfer in the middle of a zone face has two shortest images, which the lattice joins and the crystal does
    not. The images of a star have to belong together: one value for all of it is then what the model has at each."""
    atom, eps = LOW[kind]
    cell, eps = crystal(np.diag([4.0, 4.5, 5.0]), atom, spin=None, precision=1e-10), np.array(eps)
    kpts = cell.make_kpts(mesh)
    limit = head_limit(cell, kpts, PBC_SCGW_HEAD_SHELLS)
    data, want = model(limit, eps), anisotropic_madelung(cell, kpts, eps)
    groups = [KMeshSymmetry(cell, kpts), KMeshSymmetry.time_reversal_only(cell, kpts)]
    for rep in [np.arange(len(kpts))] + [group.transfer_rep for group in groups]:
        error = HARTREE_TO_EV * (limit.madelung + limit.shift @ data[rep] - want)
        print(f'{len(np.unique(rep))} of {len(rep)} transfers: error {1e3 * error:.3f} meV, '
              f'data over the stars {np.abs(data[rep] - data).max():.1e}')
        assert np.abs(data[rep] - data).max() < 1e-10 and abs(error) < 5e-3


def test_the_images_are_shortest_images_of_the_transfers():
    cell = crystal(np.diag([4.0, 4.5, 5.0]), LOW['monoclinic'][0])
    kpts = cell.make_kpts([3, 2, 2])
    limit = head_limit(cell, kpts, PBC_SCGW_HEAD_SHELLS)
    shift = cell.get_scaled_kpts(limit.qvec - kpts)
    assert np.abs(shift - np.round(shift)).max() < 1e-10
    near = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)]) @ cell.reciprocal_vectors()
    assert np.abs(limit.qnorm - np.linalg.norm(kpts[:, None] + near, axis=2).min(axis=1)).max() < 1e-10


@pytest.mark.parametrize('kind', ['simple', 'face-centred', 'body-centred'])
@pytest.mark.parametrize('mesh', [[2, 2, 2], [3, 3, 3], [2, 2, 1], [3, 1, 1], [2, 1, 1]])
def test_a_cubic_crystal_keeps_the_line_in_the_square_of_q(kind, mesh):
    """The line through the means of the two smallest shells, or the mean of the only one, on every mesh."""
    a = 4.0
    cell = crystal({'simple': np.eye(3) * a, 'face-centred': 0.5 * a * (np.ones((3, 3)) - np.eye(3)),
                    'body-centred': centred(a, a)}[kind])
    limit = head_limit(cell, cell.make_kpts(mesh), 2)
    data = np.random.default_rng(3).normal(size=len(limit.qnorm))
    shell = np.round(limit.qnorm, 8)
    radii = np.unique(shell)[1:3]
    mean = [data[shell == r].mean() for r in radii]
    want = mean[0] if len(radii) == 1 else (mean[0] * radii[1] ** 2 - mean[1] * radii[0] ** 2) / (radii[1] ** 2 - radii[0] ** 2)
    assert abs(limit.average @ data - want) < 1e-6
    assert np.abs(limit.shift - limit.madelung * limit.average).max() < 1e-14


@pytest.mark.parametrize('change', [1e-9, 1e-8, 1e-7, 5e-7, 1e-6, 1e-5])
def test_a_nearly_cubic_crystal_has_the_weights_of_the_cubic_one(change):
    """One edge of a cube of 8 bohr longer by a little: the star of a transfer splits in length and stays one shell. Beyond the
    tolerance of the symmetry search the crystal is tetragonal, and over whole shells of the cube its fit has the same mean."""
    cube, near = (crystal(np.diag([8.0 + d, 8.0, 8.0]), unit='B') for d in (0.0, change))
    want, got = (head_limit(cell, cell.make_kpts([2, 2, 2]), PBC_SCGW_HEAD_SHELLS) for cell in (cube, near))
    off = np.abs(got.average - want.average).max(), np.abs(got.shift - want.shift).max()
    print(f'edge +{change:.0e}: largest weight {np.abs(got.average).max():.4f}, off by {off[0]:.1e}, in the head {off[1]:.1e} Ha')
    assert off[0] < 2.0 * change + 1e-10 and off[1] < 2.0 * change + 5e-6


def test_the_line_in_the_square_of_q_is_bounded():
    """Two shells half a percent apart would multiply the data by two hundred: a third one is taken, or the mesh refused."""
    q, none = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.005, 0.0], [0.0, 0.0, 2.0]]), np.zeros((0, 3, 3))
    weights = pbc_head_limit.fit_weights(q, 2, none)[0]
    assert abs(weights.sum() - 1.0) < 1e-12 and abs(weights @ (q ** 2).sum(axis=1)) < 1e-12
    assert weights[3] != 0.0 and np.abs(weights).sum() < 8.0
    with pytest.raises(ValueError, match='too close'):
        pbc_head_limit.fit_weights(q[:3], 2, none)


@pytest.mark.parametrize('vectors, mesh', [(hexagonal(3.189, 5.185), [3, 3, 1]), (hexagonal(3.189, 5.185), [1, 1, 3]),
                                           (hexagonal(2.504, 6.661), [2, 2, 2])])
def test_a_mesh_that_does_not_fix_the_directions_is_refused(vectors, mesh):
    """No transfer out of the plane or in it, and a layered crystal on the coarsest mesh, whose three shells nearly leave one
    coefficient open."""
    cell = crystal(vectors)
    with pytest.raises(ValueError, match='along every direction'):
        head_limit(cell, cell.make_kpts(mesh), PBC_SCGW_HEAD_SHELLS)


@pytest.mark.parametrize('settings', [dict(dimension=2), dict(dimension=2, low_dim_ft_type='inf_vacuum'),
                                      dict(dimension=1, low_dim_ft_type='inf_vacuum')])
def test_the_screening_of_a_slab_or_a_wire_has_no_head(settings):
    cell = crystal(np.diag([4.0, 4.0, 14.0]), **settings)

    def factors(*args):
        raise AssertionError('the cell is refused before any factor is read')

    with pytest.raises(NotImplementedError, match='three-dimensional'):
        KPointDFScreening(SimpleNamespace(cell=cell, kpts=cell.make_kpts([2, 1, 1])), head=True, factors=factors)


@pytest.mark.parametrize('edges, found', [((4.0, 4.0, 5.0), []), ((4.0, 4.0, 14.0), ['pbc_head_vacuum']),
                                          ((4.0, 14.0, 14.0), ['pbc_head_vacuum']), ((14.0, 14.0, 14.0), [])])
def test_a_slab_or_a_wire_with_vacuum_is_told(edges, found):
    """A helium atom along edges that leave more than 5 Angstrom beside its sphere, or less: a slab, a wire, a molecule."""
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore', HeadOfAStack)
        warn_of_vacuum(crystal(np.diag(edges)))
    assert [entry['flag'] for entry in flags] == found


def test_the_plane_wave_row_is_screened_by_the_other_factors():
    """For factors that do not span the plane wave, v_q (Pi_00 + Pi_0P W_PQ Pi_Q0) is the Schur complement: one minus the
    inverse of the plane wave's own element of (1 - Pi)^-1 over all of them."""
    rng = np.random.default_rng(1)
    b = rng.normal(size=(2, 5, 9)) + 1j * rng.normal(size=(2, 5, 9))
    Pi, v = -0.01 * b @ b.conj().transpose(0, 2, 1), 0.7
    root = np.diag([1.0, 1.0, 1.0, 1.0, np.sqrt(v)])
    whole = np.array([np.linalg.inv(np.eye(5) - root @ p @ root)[4, 4] for p in Pi])
    got = inverse_dielectric(v, Pi, lambda m, x: np.linalg.solve(np.eye(4) - Pi[m][:-1, :-1], x))
    assert np.abs(got - (1.0 - 1.0 / whole)).max() < 1e-13


def test_a_mesh_too_coarse_for_the_fit_is_refused():
    assert in_range(0.08) == 0.08
    for value in (-0.05, 0.0, 1.0, 1.2, np.nan):
        with pytest.raises(RuntimeError, match='too coarse'):
            in_range(value)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
