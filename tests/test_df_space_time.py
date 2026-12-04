"""The density-fitted polarizability on the imaginary-time grid
(`LinearResponse.df_space_time`) and its reverse mode
(`gradients.rpa.df_space_time_adjoint`).

Gates, PBE0 on a density-fitted mean field (cc-pVDZ, cc-pVDZ-JKFIT for J and
K, cc-pVDZ-RI for the factors, XC grid 4):
  * the dRPA correlation energy on the time grid, its nuclear gradient
    through `df_nuclear_gradient` within 2e-6 of the central difference
    (1e-3 Angstrom, SCF at 1e-12), water and formaldehyde, the grid frozen
    at the reference as a chain freezes it;
  * a functional of the static screening, Tr[S (1 - chi0(0))^-1] on the
    one-point grid of the BSE kernel, the same way (water);
  * the ISDF chain's E_c on the same time grid is this one to the ISDF fit's
    own floor: |E_c(G1) - E_c^DF| and |E_c(GH) - E_c^DF| both below 2e-6 Ha
    (1.2e-6 and 1.3e-6 here: the AO-product fit does not close further on
    the larger grid);
  * the exact frequency sum (`imaginary_frequency`) beside the time grid's:
    the quadrature's own error, printed.
"""
import numpy as np
import pytest

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.GW.space_time import separable_factors
from src.SingleReference.LinearResponse.df_space_time import (
    df_chi0_frequency, df_rpa_correlation_energy)
from src.SingleReference.LinearResponse.space_time import (
    rpa_correlation_energy_space_time, static_screening_grid)
from src.gradients.rpa.df_factorization import (df_auxbasis, df_factors,
                                                df_nuclear_gradient)
from src.gradients.rpa.df_space_time_adjoint import (df_chi0_backward,
                                                     df_rpa_energy_and_adjoint)
from tests.isdf_test_grid import counts_at
from tests.molecules import WATER
from tests.test_df_factorization import (FORMALDEHYDE, STEP, mean_field,
                                         molecule)

NTAU = 12
BAR = 2e-6


def rpa_grid(eps, nocc):
    gap = eps[nocc] - eps[nocc - 1]
    return TimeFrequencyGrid.minimax(NTAU, gap, eps[-1] - eps[0])


def factors_at(atom, shift=None):
    mol = molecule(atom, shift)
    mf = mean_field(mol)
    return mol, mf, df_factors(mol, mf, df_auxbasis(mol, Numerics()))


def fd_gradient(value_at, mol, step=STEP):
    out = np.zeros((mol.natm, 3))
    for ia in range(mol.natm):
        for x in range(3):
            out[ia, x] = (value_at((ia, x, step)) - value_at((ia, x, -step))) / (
                2.0 * step / BOHR_TO_ANGSTROM)
    return out


@pytest.mark.parametrize('atom', [WATER, FORMALDEHYDE],
                         ids=['water', 'formaldehyde'])
def test_rpa_energy_force_is_its_central_difference(atom):
    numerics = Numerics()
    mol, mf, f = factors_at(atom)
    nocc = mol.nelectron // 2
    grid = rpa_grid(f.eps, nocc)
    _, eps_bar, B_bar = df_rpa_energy_and_adjoint(f.B, f.eps, nocc, grid)
    grad, diags = df_nuclear_gradient(mol, mf, f, eps_bar, B_bar,
                                      numerics=numerics)

    def e_c(shift):
        _, _, g = factors_at(atom, shift)
        return df_rpa_correlation_energy(g.B, g.eps, nocc, grid)
    fd = fd_gradient(e_c, mol)
    worst = np.abs(grad - fd).max()
    print(f'\nE_c force: max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= BAR
    assert diags['translation_residual'] <= 1e-8


def test_static_screening_functional_is_its_central_difference():
    numerics = Numerics()
    mol, mf, f = factors_at(WATER)
    nocc = mol.nelectron // 2
    grid = static_screening_grid(f.eps, nocc)
    naux = f.naux
    S = np.random.default_rng(3).uniform(-1.0, 1.0, (naux, naux))
    S = 0.5 * (S + S.T)
    eye = np.eye(naux)

    def value(g):
        chi0 = df_chi0_frequency(g.B, g.eps, nocc, grid)[0]
        return float(np.sum(S * np.linalg.inv(eye - chi0)))
    W = np.linalg.inv(eye - df_chi0_frequency(f.B, f.eps, nocc, grid)[0])
    # d Tr[S W] = Tr[S W dchi0 W]: chi0_bar = W^T S W^T
    chi0_bar = (W.T @ S @ W.T)[None]
    eps_bar, B_bar = df_chi0_backward(chi0_bar, f.B, f.eps, nocc, grid)
    grad, _ = df_nuclear_gradient(mol, mf, f, eps_bar, B_bar,
                                  numerics=numerics)
    fd = fd_gradient(lambda s: value(factors_at(WATER, s)[2]), mol)
    worst = np.abs(grad - fd).max()
    print(f'\nstatic screening functional: max |analytic - FD| {worst:.2e}')
    assert worst <= BAR


def test_isdf_tends_to_the_df_limit_on_the_same_time_grid():
    mol, mf, f = factors_at(WATER)
    nocc = mol.nelectron // 2
    grid = rpa_grid(f.eps, nocc)
    e_df = df_rpa_correlation_energy(f.B, f.eps, nocc, grid)
    auxbasis = df_auxbasis(mol, Numerics())
    gaps = {}
    for level in ('G1', 'GH'):
        X, D = separable_factors(mf, mol, auxbasis=auxbasis,
                                 counts=counts_at(mol, level))[:2]
        e_isdf = rpa_correlation_energy_space_time(X, D, f.eps, nocc, grid)
        gaps[level] = abs(float(e_isdf) - e_df)
    e_exact = df_rpa_correlation_energy(f.B, f.eps, nocc, grid, direct=True)
    print(f'\nE_c^DF {e_df:.10f}; |ISDF - DF| G1 {gaps["G1"]:.2e}, '
          f'GH {gaps["GH"]:.2e}; time-grid quadrature |tau - exact| '
          f'{abs(e_df - e_exact):.2e} Ha')
    assert max(gaps.values()) <= 2e-6
