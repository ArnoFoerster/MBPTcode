"""Nuclear derivatives of exchange-correlation grid functionals on the moving
Becke grid (`gradients.xc_grid_derivatives`), each against an independent route:
first derivatives against the gradient code's own moving-grid skeletons,
second derivatives against central differences of those skeletons with the
grid rebuilt at the displaced geometry, the kernel's density response against
a central difference of pyscf's `nr_rks_fxc` in the density; and all of them,
on a molecule of four atoms and three elements, against jets carried point by
point (`xc_grid_jet_reference`).
"""
import numpy as np
import pytest
from pyscf import dft, gto

from src.gradients import xc_grid_derivatives as grid_xc
from src.gradients.skeleton_tiles import (xc_energy_grid_skeleton,
                                          xc_grid_skeleton)
from tests import xc_grid_jet_reference as reference

LEVEL = 2
STEP = 1e-4


def water():
    return gto.M(atom='O 0 0 0.12; H 0 1.43 -0.95; H 0.1 -1.40 -0.97',
                 unit='Bohr', basis='6-31g', verbose=0)


def grids_at(mol):
    g = dft.gen_grid.Grids(mol)
    g.level = LEVEL
    g.build()
    return g


def displaced(mol, iatm, x, s):
    coords = mol.atom_coords().copy()
    coords[iatm, x] += s
    return mol.set_geom_(coords, unit='Bohr', inplace=False)


@pytest.fixture(scope='module')
def setup():
    mol = water()
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.level = LEVEL
    mf.verbose = 0
    mf.kernel()
    rng = np.random.default_rng(1)

    def sym():
        a = rng.standard_normal((mol.nao, mol.nao))
        return 0.05 * (a + a.T)
    return mol, mf._numint, mf.make_rdm1(), sym(), sym()


def central(f, mol):
    """(natm, natm, 3, 3) central difference of a (natm, 3) function of mol."""
    out = np.zeros((mol.natm, mol.natm, 3, 3))
    for a in range(mol.natm):
        for x in range(3):
            fp = f(displaced(mol, a, x, STEP))
            fm = f(displaced(mol, a, x, -STEP))
            out[a, :, x, :] = (fp - fm) / (2 * STEP)
    return out


@pytest.mark.parametrize('xc', ['lda,vwn', 'pbe0'])
def test_energy_and_potential(setup, xc):
    mol, ni, D, g, _ = setup
    grids = grids_at(mol)
    ge, he = grid_xc.energy(mol, grids, ni, xc, D)
    gp, hp = grid_xc.potential(mol, grids, ni, xc, g, D)
    assert np.abs(ge - xc_energy_grid_skeleton(mol, grids, ni, xc, D)).max() < 1e-12
    assert np.abs(gp - xc_grid_skeleton(mol, grids, ni, xc, g, D)).max() < 1e-12
    fe = central(lambda m: xc_energy_grid_skeleton(m, grids_at(m), ni, xc, D),
                 mol)
    fp = central(lambda m: xc_grid_skeleton(m, grids_at(m), ni, xc, g, D), mol)
    assert np.abs(he - fe).max() < 2e-8
    assert np.abs(hp - fp).max() < 2e-8


@pytest.mark.parametrize('xc', ['lda,vwn', 'pbe0'])
def test_matrix_and_kernel_derivatives(setup, xc):
    mol, ni, D, g, h = setup
    grids = grids_at(mol)
    V = grid_xc.potential_matrix_derivative(mol, grids, ni, xc, D)
    assert np.abs(np.einsum('axmn,mn->ax', V, g)
                  - xc_grid_skeleton(mol, grids, ni, xc, g, D)).max() < 1e-12
    K = grid_xc.kernel_matrix_derivative(mol, grids, ni, xc, g, D)
    kg = np.einsum('axmn,mn->ax', K, h)

    def value(m):
        return np.sum(g * ni.nr_rks_fxc(m, grids_at(m), xc, D, h))
    fd = np.zeros((mol.natm, 3))
    for a in range(mol.natm):
        for x in range(3):
            fd[a, x] = (value(displaced(mol, a, x, STEP))
                        - value(displaced(mol, a, x, -STEP))) / (2 * STEP)
    assert np.abs(kg - fd).max() < 1e-10
    kd = grid_xc.KernelCurvature(mol, grids, ni, xc, g, D)(h)
    e = 1e-4
    fdk = (ni.nr_rks_fxc(mol, grids, xc, D + e * h, g)
           - ni.nr_rks_fxc(mol, grids, xc, D - e * h, g)) / (2 * e)
    assert np.abs(kd - fdk).max() < 1e-9


@pytest.mark.parametrize('xc', ['lda,vwn', 'pbe0'])
def test_against_point_by_point_jets(xc):
    mol = gto.M(atom='C 0 0 -1.0; O 0.1 0 1.27; H 0 1.78 -2.1; F 0 -2.3 -2.2',
                unit='Bohr', basis='3-21g', verbose=0)
    rng = np.random.default_rng(2)
    mf = dft.RKS(mol, xc=xc)
    ni, D = mf._numint, mf.get_init_guess(key='minao')
    g, h = (0.05 * (a + a.T) for a in rng.standard_normal((2, mol.nao,
                                                           mol.nao)))
    grids = grids_at(mol)
    args = (mol, grids, ni, xc)
    for moving in (True, False):
        pairs = [(grid_xc.energy(*args, D, moving=moving),
                  reference.energy(*args, D, moving=moving)),
                 ((grid_xc.potential_matrix_derivative(*args, D,
                                                       moving=moving),),
                  (reference.potential_matrix_derivative(*args, D,
                                                         moving=moving),))]
        if moving:
            pairs += [(grid_xc.potential(*args, g, D),
                       reference.potential(*args, g, D)),
                      ((grid_xc.kernel_matrix_derivative(*args, g, D),),
                       (reference.kernel_matrix_derivative(*args, g, D),)),
                      ((grid_xc.KernelCurvature(*args, g, D)(h),),
                       (reference.kernel_density_matrix(*args, g, h, D),))]
        for ours, theirs in pairs:
            for a, b in zip(ours, theirs):
                print(f'{xc} moving {moving}: {np.abs(a - b).max():.1e} of '
                      f'{np.abs(b).max():.1e}')
                assert np.abs(a - b).max() < 1e-9 * max(1.0, np.abs(b).max())
