"""Nuclear derivatives of exchange-correlation grid functionals on the moving
Becke grid (`gradients.xc_grid_jets`), each against an independent route:
first derivatives against the gradient code's own moving-grid skeletons,
second derivatives against central differences of those skeletons with the
grid rebuilt at the displaced geometry, the kernel's density response against
a central difference of pyscf's `nr_rks_fxc` in the density.
"""
import numpy as np
import pytest
from pyscf import dft, gto

from src.gradients import xc_grid_jets as jets
from src.gradients.skeleton_tiles import (xc_energy_grid_skeleton,
                                          xc_grid_skeleton)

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
def test_energy_and_potential_jets(setup, xc):
    mol, ni, D, g, _ = setup
    grids = grids_at(mol)
    ge, he = jets.energy(mol, grids, ni, xc, D)
    gp, hp = jets.potential(mol, grids, ni, xc, g, D)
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
    V = jets.potential_matrix_derivative(mol, grids, ni, xc, D)
    assert np.abs(np.einsum('axmn,mn->ax', V, g)
                  - xc_grid_skeleton(mol, grids, ni, xc, g, D)).max() < 1e-12
    K = jets.kernel_matrix_derivative(mol, grids, ni, xc, g, D)
    kg = jets.kernel_gradient(mol, grids, ni, xc, g, h, D)
    assert np.abs(np.einsum('axmn,mn->ax', K, h) - kg).max() < 1e-12

    def value(m):
        return np.sum(g * ni.nr_rks_fxc(m, grids_at(m), xc, D, h))
    fd = np.zeros((mol.natm, 3))
    for a in range(mol.natm):
        for x in range(3):
            fd[a, x] = (value(displaced(mol, a, x, STEP))
                        - value(displaced(mol, a, x, -STEP))) / (2 * STEP)
    assert np.abs(kg - fd).max() < 1e-10
    kd = jets.kernel_density_matrix(mol, grids, ni, xc, g, h, D)
    e = 1e-4
    fdk = (ni.nr_rks_fxc(mol, grids, xc, D + e * h, g)
           - ni.nr_rks_fxc(mol, grids, xc, D - e * h, g)) / (2 * e)
    assert np.abs(kd - fdk).max() < 1e-9
