"""The interaction of a slab at zero momentum transfer (`pbc_slab_limit`), without any
electronic structure: lattice sums in real space against the kernel on plane waves.

* Two charges at different heights: the constant of the k-mesh, less 2 pi|z - z'|, less
  the change of their images; the same at two cell heights.
* A charge beside a conductor or a dielectric, in the middle of the cavity and off it.
* The kernel is positive on coarse meshes in tall cells, also for graphene.
* The exchange of an exciton takes the limit of the kernel; that of the mesh would be off by 1/sqrt(N).
* Refused: a slab thicker than half its cell, other cells, k-points along the normal,
  a mesh whose supercell is very elongated, a kernel made for another mesh or cell height,
  atoms outside the cavity; atoms across the border of the cell are found in it.

Run: python tests/test_pbc_slab_limit.py, or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, tools

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.SingleReference.Periodic.pbc_slab_limit import (SlabInteraction, make_coulG_slab,
                                                         refuse_other_cell)
from src.SingleReference.Periodic.pbc_smallq import inplane_cell_area
from src.SingleReference.Periodic.pbc_solvent_screening import SlabDielectricEnvironment

ALPHA = 8.0                                   # exponent of the Gaussian charges


def _slab(height, side=8.0, atom='He 0 0 0', hexagonal=False, dimension=2):
    a = np.diag([side, side, height])
    if hexagonal:
        a[1] = -0.5 * side, 0.5 * np.sqrt(3.0) * side, 0.0
    return gto.M(atom=atom, a=a, unit='B', basis={'default': [[0, [1.0, 1.0]]]},
                 dimension=dimension, mesh=[11, 11, 61], spin=0, verbose=0)


def _images(cell, kmesh, s):
    """N A sum'_R (1/R - 1/sqrt(R^2 + s^2)) over the lattice of the N cells."""
    a = cell.lattice_vectors()[:2, :2] * np.asarray(kmesh[:2])[:, None]
    n = np.arange(-300, 301)
    R = np.linalg.norm(n[:, None, None] * a[0] + n[None, :, None] * a[1], axis=2)
    far = 200.0 * np.linalg.norm(a[0])
    R = R[(R > 0) & (R < far)]
    size = abs(np.linalg.det(a))
    return size * np.sum(1.0 / R - 1.0 / np.sqrt(R ** 2 + s ** 2)) + np.pi * s ** 2 / far


@pytest.mark.parametrize('hexagonal', [False, True])
def test_two_charges_see_the_mesh_without_their_images(hexagonal):
    kmesh, s, seen = [2, 2, 1], 4.0, []
    for height in (30.0, 44.0):
        cell = _slab(height, hexagonal=hexagonal)
        slab = SlabInteraction(cell, kmesh)
        size = 4 * inplane_cell_area(cell)
        gz = 2.0 * np.pi / height * np.arange(-120, 121)
        shape = np.exp(-gz ** 2 / (2.0 * ALPHA)) * np.cos(gz * s)
        seen.append(slab.bare_line(gz) @ shape / height)
        want = size * tools.madelung(cell, cell.make_kpts(kmesh)) - 2.0 * np.pi * s + _images(cell, kmesh, s)
        # the width of the charges adds the second derivative times 1/(2 ALPHA)
        assert seen[-1] == pytest.approx(want, abs=0.1), (height, want)
        assert _images(cell, kmesh, s) > 1.0             # what a constant alone leaves out
        assert slab.constant * size == pytest.approx(want + 2.0 * np.pi * s - _images(cell, kmesh, s))
    assert seen[0] == pytest.approx(seen[1], abs=1e-3)


@pytest.mark.parametrize('eps', [2.0, np.inf])
@pytest.mark.parametrize('z', [0.0, 2.0, -1.5])
def test_a_charge_beside_a_dielectric_sees_one_image(eps, z):
    """The mesh sum of -(2 pi/k) b e^{-k s}, s = 2 d twice the distance from the interface, plus the
    kernel at zero momentum is the energy of one image charge, -b/s, on every mesh.

    The charges are Gaussians along z, which e^{kz} averages to e^{k^2/4 ALPHA} each. So s has the
    variance v = 1/ALPHA, and 1/s becomes 1/s + v/s^3 + 3 v^2/s^5 + 15 v^3/s^7, the next term being below 3e-9.
    What the end of the rule takes is 4.5 b N A sum'_R R^-5 / cut^4 = 9.5e-7 b/sqrt(N A) at most, 1.2e-7 Ha here."""
    z0 = 5.0
    cell = _slab(40.0)
    env = SlabDielectricEnvironment(cell, eps_top=eps, eps_bot=1.0, z_center=0.0,
                                    z_half_width=z0, allow_static_eps=True)
    b, s, v = env.beta[0], 2.0 * (z0 - z), 1.0 / ALPHA
    image = -b * (1.0 / s + v / s ** 3 + 3.0 * v ** 2 / s ** 5 + 15.0 * v ** 3 / s ** 7)
    gz = 2.0 * np.pi / 60.0 * np.arange(-200, 201)
    charge = np.exp(-gz ** 2 / (4.0 * ALPHA) - 1j * gz * z) / 60.0
    for n in (1, 2, 3):
        kmesh = [n, n, 1]
        size = n * n * inplane_cell_area(cell)
        at_zero = (charge.conj() @ SlabInteraction(cell, kmesh, env).reaction_line(gz) @ charge).real
        b1 = np.linalg.norm(cell.reciprocal_vectors()[0]) / n
        m = np.arange(-60, 61)
        k = b1 * np.hypot(m[:, None], m[None, :]).ravel()
        k = k[k > 0]
        others = -np.sum(2.0 * np.pi * b / k * np.exp(0.5 * v * k ** 2 - k * s))
        print(f'  eps {eps} z {z} {n}x{n}: {(at_zero + others) / size:.8f} against {image:.8f} Ha, '
              f'without zero momentum {others / size:.6f}')
        assert (at_zero + others) / size == pytest.approx(image, abs=1e-6)


def test_the_kernel_is_positive_on_coarse_meshes_in_tall_cells():
    graphene = _slab(24.0 / BOHR_TO_ANGSTROM, side=2.46 / BOHR_TO_ANGSTROM, hexagonal=True,
                     atom=[('C', (0.0, 0.0, 0.0)), ('C', (0.0, 1.42 / BOHR_TO_ANGSTROM, 0.0))])
    cases = [(graphene, [4, 4, 1])] + [(_slab(h), [n, n, 1]) for h in (30.0, 60.0, 120.0) for n in (1, 2, 6)]
    for cell, kmesh in cases:
        kernel, Gv = make_coulG_slab(cell, kmesh), cell.get_Gv(cell.mesh)
        v, plain = kernel(cell, np.zeros(3), Gv), tools.get_coulG(cell, k=np.zeros(3), Gv=Gv)
        assert plain.min() < 0 < v.min()
        off_line = np.linalg.norm(Gv[:, :2], axis=1) > 1e-8
        assert np.array_equal(v[off_line], plain[off_line])
        q = cell.reciprocal_vectors()[0] / 7.0
        assert np.array_equal(kernel(cell, q, Gv), tools.get_coulG(cell, k=q, Gv=Gv))


def test_the_exchange_of_an_exciton_takes_the_limit_of_the_kernel():
    """Two opposite charges at +-1 bohr, the transition density of an exciton that is spread
    over all k-points: -2 pi|z - z'|, per area of one cell. The kernel for sums over the
    mesh is lower by 9.03 |z - z'|^2/(2 A sqrt(N A)) for each pair, which falls as 1/sqrt(N) only."""
    cell = _slab(40.0)
    gz = 2.0 * np.pi / 40.0 * np.arange(-120, 121)
    line = np.array([[0.0, 0.0, g] for g in gz])
    dipole = np.exp(-gz ** 2 / (4.0 * ALPHA)) * 2.0 * np.sin(gz)
    change = []
    for n in (2, 4, 8):
        kernel = make_coulG_slab(cell, [n, n, 1])
        limit, mesh = (v(cell, np.zeros(3), line) @ dipole ** 2 / 40.0 / inplane_cell_area(cell) for v in (kernel.exchange, kernel))
        # Gaussian charges: 8 pi in 2 (|z - z'| - |0|), less the smearing of the kink at zero distance
        assert limit * inplane_cell_area(cell) == pytest.approx(8.0 * np.pi - 4.0 * np.pi * np.sqrt(2.0 / (np.pi * ALPHA)), abs=1e-3)
        change.append(mesh - limit)
    print('  change (Ha):', change)
    size = 64.0 * inplane_cell_area(cell)
    assert change[2] == pytest.approx(-9.03 * 4.0 / (inplane_cell_area(cell) * np.sqrt(size)), rel=0.02)
    assert change[1] / change[2] == pytest.approx(2.0, rel=0.05)


def test_an_elongated_supercell_is_refused():
    cell = _slab(40.0)
    make_coulG_slab(cell, [1, 3, 1])
    for kmesh in ([1, 8, 1], [10, 1, 1]):
        with pytest.raises(ValueError, match='so elongated'):
            make_coulG_slab(cell, kmesh)


def test_a_kernel_of_another_mesh_is_refused():
    cell = _slab(40.0)
    kernel = make_coulG_slab(cell, [2, 2, 1])
    refuse_other_cell(kernel, cell, cell.make_kpts([2, 2, 1]))
    refuse_other_cell(tools.get_coulG, cell, cell.make_kpts([4, 4, 1]))
    with pytest.raises(ValueError, match='made for a 2x2x1 k-mesh'):
        refuse_other_cell(kernel, cell, cell.make_kpts([4, 4, 1]))
    with pytest.raises(ValueError, match='made for a 2x2x1 k-mesh'):
        refuse_other_cell(kernel, _slab(40.0, side=9.0), cell.make_kpts([2, 2, 1]))
    # the constant in the plane is the same in a lower cell, and the kernel is not
    lower = _slab(30.0)
    assert make_coulG_slab(lower, [2, 2, 1]).slab_constant == pytest.approx(kernel.slab_constant, rel=1e-10)
    with pytest.raises(ValueError, match='its height included'):
        refuse_other_cell(kernel, lower, lower.make_kpts([2, 2, 1]))
    with pytest.raises(ValueError, match='more than half of the cell height'):
        refuse_other_cell(kernel, _slab(40.0, atom='He 0 0 -10; He 0 0 10'), cell.make_kpts([2, 2, 1]))


def test_the_atoms_are_found_across_the_border_of_the_cell():
    """The cavity is around z = 0; atoms at 39 and 1 of a cell of 40 bohr are at -1 and 1 in it."""
    cell = _slab(40.0, atom='He 0 0 39; He 0 0 1; He 0 0 41.5')
    env = SlabDielectricEnvironment(cell, eps=2.0, z_center=0.0, z_half_width=5.0, allow_static_eps=True)
    assert SlabInteraction(cell, [2, 2, 1], env).atoms == pytest.approx(0.5)
    for z in (6.0, 34.0, 20.0):
        cell = _slab(40.0, atom=f'He 0 0 {z}')
        with pytest.raises(ValueError, match='outside it'):
            SlabInteraction(cell, [2, 2, 1], env)


def test_vacuum_has_no_reaction_field():
    cell = _slab(40.0)
    env = SlabDielectricEnvironment(cell, eps=1.0, z_center=0.0, z_half_width=5.0)
    gz = 2.0 * np.pi / 40.0 * np.arange(-10, 11)
    assert not np.any(SlabInteraction(cell, [2, 2, 1], env).reaction_line(gz))


def test_other_cells_are_refused():
    thick = _slab(24.0, atom='He 0 0 -5; He 0 0 5')
    with pytest.raises(ValueError, match='more than half of the cell height'):
        make_coulG_slab(thick, [2, 2, 1])
    make_coulG_slab(_slab(40.0, atom='He 0 0 -5; He 0 0 5'), [2, 2, 1])
    with pytest.raises(ValueError, match='one k-point along its normal'):
        make_coulG_slab(_slab(40.0), [2, 2, 2])
    with pytest.raises(ValueError, match='dimension=2'):
        make_coulG_slab(_slab(40.0, dimension=3), [2, 2, 1])


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v', '-s']))
