"""solve_symmetric's certificate that its converged set is the lowest: a lower root of another symmetry block, which
no diagonal entry shows, has to be found or the set refused.

The made-up matrices have two uncoupled blocks. The first carries the configurations with the lowest diagonal entries,
where the solve starts and converges. The second is one collective root far below its own diagonal, placed just below
the top root of the set asked for: neither the start nor the unit vectors of the lowest entries reach it. The reference
is the dense spectrum throughout.

  1. the visible configurations are uncoupled, so their unit vectors are eigenvectors. A check that starts from them
     converges on one before its random vectors have come down, and certified a set without the lower root;
  2. the visible block is nearly diagonal (couplings of 0.002): no unit vector is an eigenvector, and the same check
     converges past the hidden root on some of these matrices;
  3. couplings of 0.02: a random start whose correction is aimed at its own Ritz value, in the middle of the spectrum
     at first, converges to a level there on some of these matrices;
  4. a molecule: the charged ADC(3) matrix of N2 in STO-3G (776 rows), whose lowest roots are core-hole satellites in
     near-degenerate levels 7e-5 and 3.5e-5 Ha apart. Asked for one root the check certified the second level, asked
     for eight it certified a set with three copies of the next level in place of three of the lower one;
  5. three rows, two roots close together above the one asked for: a right set is certified, not refused, where the
     subspace restarts at every second step.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, scf

from src.SingleReference.ADC.base import ADCSolverUnrestricted
from src.Solvers.davidson import solve_symmetric


def hidden_block(rng, size, centre, root):
    """(size, size): diagonal entries at centre to centre + 0.2 and one collective root near `root`, far below them."""
    d = centre + 0.2 * np.sort(rng.random(size))
    u = np.abs(rng.standard_normal(size)) + 0.3
    u /= np.linalg.norm(u)
    return np.diag(d) - (d.mean() - root) * np.outer(u, u)


def coupled_block(rng, size, coupling):
    """(size, size): diagonal entries from -1 to 3, random couplings of the given size."""
    a = coupling * rng.standard_normal((size, size))
    a = 0.5 * (a + a.T)
    a[np.diag_indices(size)] = np.sort(rng.uniform(-1.0, 3.0, size))
    return a


def assert_lowest(a, nroots, tol=1e-6):
    e, x, conv = solve_symmetric(lambda v: a @ v, np.diag(a).copy(), nroots=nroots, tol_residual=tol)
    assert conv.all() and e.size == nroots
    exact = np.linalg.eigvalsh(a)[:nroots]
    assert np.abs(e - exact).max() < 10 * tol, (e, exact)
    assert np.linalg.norm(a @ x - x * e, axis=0).max() < 10 * tol


@pytest.mark.parametrize('nroots', [1, 3, 5])
def test_a_root_hidden_beside_uncoupled_configurations_is_found(nroots):
    levels = -1.0 + 0.1 * np.arange(2 * nroots + 10)         # more than the solver's 2 nroots + 4 start vectors
    hidden = hidden_block(np.random.default_rng(0), 120, 2.0, levels[nroots - 1] - 0.05)
    assert_lowest(scipy.linalg.block_diag(np.diag(levels), hidden), nroots)


@pytest.mark.parametrize('coupling', [0.002, 0.02])
def test_a_root_hidden_beside_a_coupled_block_is_found(coupling):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        nroots = 1 + seed % 5
        visible = coupled_block(rng, 150, coupling)
        root = np.linalg.eigvalsh(visible)[nroots - 1] - 0.02
        assert_lowest(scipy.linalg.block_diag(visible, hidden_block(rng, 120, 3.5, root)), nroots)


@pytest.mark.parametrize('nroots', [1, 8])
def test_the_lowest_charged_adc3_roots_of_n2_are_found(nroots):
    mol = gto.M(atom='N 0 0 0; N 0 0 1.1', basis='sto-3g', verbose=0)
    solver = ADCSolverUnrestricted(scf.RHF(mol).run(conv_tol=1e-12), level='adc3', matrix_free=False)
    a = solver.build_supermatrix(solver.nocc)
    a = 0.5 * (a + a.T)
    levels = np.linalg.eigvalsh(a)[:12]
    assert levels[2] - levels[1] > 5e-5 and levels[8] - levels[7] > 2e-5       # what a wrong set would show
    assert_lowest(a, nroots)


def test_a_right_root_of_three_rows_is_certified():
    assert_lowest(np.array([[1.0, 0.3, 0.0], [0.3, 2.0, 0.0], [0.0, 0.0, 2.05]]), 1)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
