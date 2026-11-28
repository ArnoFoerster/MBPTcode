"""The Dyson equation on the fermionic IR grid (`GW.dyson`).

`build_G_from_F` with no self-energy and F the diagonal of the Hartree-Fock
energies of water (cc-pVDZ) is G0, and `density_matrix_ir` reads its density
-G0(beta^-) on the grid of `ir_grid_rule`: one on every occupied level and
zero elsewhere, to 1e-5. A static matrix with an off-diagonal element
gives the density of its eigenvectors' occupied levels, to the same bar.

Run: python tests/test_dyson_ir.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.GW.dyson import build_G_from_F, density_matrix_ir, ir_grid_rule
from tests.molecules import WATER_AT_ORIGIN


@pytest.fixture(scope='module')
def setup():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)
    hf = scf.RHF(mol).run()
    eps, nocc = hf.mo_energy, mol.nelectron // 2
    beta, omega_max, factor = ir_grid_rule(eps, nocc)
    grid = TimeFrequencyGrid.ir(beta, omega_max, statistics='fermion',
                                n_matsubara_factor=factor)
    return eps, nocc, grid


def _density(F, nocc, grid):
    mu = 0.5 * (np.sort(np.linalg.eigvalsh(F))[nocc - 1]
                + np.sort(np.linalg.eigvalsh(F))[nocc])
    w = grid.omega_points
    G = build_G_from_F(mu, w, np.zeros((len(w),) + F.shape, dtype=complex), F)
    return density_matrix_ir(G, grid).real


def test_bare_density(setup):
    eps, nocc, grid = setup
    D = _density(np.diag(eps), nocc, grid)
    exact = np.diag((np.arange(len(eps)) < nocc).astype(float))
    assert np.abs(D - exact).max() < 1e-5


def test_density_of_a_static_matrix(setup):
    eps, nocc, grid = setup
    F = np.diag(eps)
    F[nocc - 1, nocc] = F[nocc, nocc - 1] = 0.05
    vals, vecs = np.linalg.eigh(F)
    exact = vecs[:, :nocc] @ vecs[:, :nocc].T
    assert np.abs(_density(F, nocc, grid) - exact).max() < 1e-5


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
