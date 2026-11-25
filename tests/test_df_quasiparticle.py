"""The quasiparticle-set pass on the density-fitted factor
(`qp_factors.DensityFittedFactors` in `qp_space_time.qp_set_gradient`).

The target is sum_p w_p eps^QP_p over the HOMO and the LUMO, solved on
w = eps_p + Sigma^c_pp(w) (the static Sigma_x - v_xc term is the chain's,
not the pass's) by contour deformation on the time grid's chi0, with the
reference's roots and pole positions frozen as a walk freezes them.

Gates, PBE0 on a density-fitted mean field (cc-pVDZ, cc-pVDZ-JKFIT for J and
K, cc-pVDZ-RI for the factors, XC grid 4):
  * the force of the target through `df_nuclear_gradient` within 2e-6 of
    the central difference (1e-3 Angstrom, SCF at 1e-12): water on the pole
    model ('sop') and on the explicit residues, formaldehyde on the pole
    model;
  * the ISDF chain's eps^QP on the same grids is this one to the ISDF fit's
    own floor: G1 and GH both within 2e-6 Ha (6.7e-7 and 1.2e-6 here).
"""
import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.grids import gauss_legendre_grid
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.GW.space_time import separable_factors
from src.gradients.gwbse.qp_factors import DensityFittedFactors
from src.gradients.gwbse.qp_space_time import qp_set_gradient
from src.gradients.rpa.df_factorization import df_auxbasis, df_nuclear_gradient
from tests.isdf_test_grid import counts_at
from tests.molecules import WATER
from tests.test_df_factorization import FORMALDEHYDE
from tests.test_df_space_time import BAR, factors_at, fd_gradient

NTAU, NFREQ = 12, 24


def grids(eps, nocc):
    gap = eps[nocc] - eps[nocc - 1]
    nu, wt = gauss_legendre_grid(NFREQ, w0=gap)
    grid = TimeFrequencyGrid.minimax_split(NTAU, 0.5 * gap, eps[-1] - eps[0],
                                           nu, wt, with_sine=False,
                                           with_inverse=False)
    return grid, nu, wt


def solve(X, D, eps, nocc, frozen, route, want):
    grid, nu, wt = frozen['grids']
    states = np.array([nocc - 1, nocc])
    weights = np.array([1.0, 0.7]) if want else np.zeros(2)
    out = {}
    roots, eps_bar, B_bar, _ = qp_set_gradient(
        X, D, eps, nocc, grid, nu, wt, states, weights, residue_route=route,
        mu=frozen['mu'], w0=frozen.get('w0'), sop_poles=frozen.get('poles'),
        route_out=out, keep_tape=False)
    return roots, eps_bar, B_bar, out


def reference(atom, route):
    mol, mf, f = factors_at(atom)
    nocc = mol.nelectron // 2
    frozen = {'grids': grids(f.eps, nocc),
              'mu': 0.5 * (f.eps[nocc - 1] + f.eps[nocc])}
    _, _, _, out = solve(DensityFittedFactors(f), None, f.eps, nocc, frozen,
                         route, want=False)
    frozen['w0'] = dict(out['roots'])
    if route == 'sop':
        frozen['poles'] = dict(out['sop_poles'])
    return mol, mf, f, nocc, frozen


@pytest.mark.parametrize('atom,route', [(WATER, 'sop'), (WATER, 'explicit'),
                                        (FORMALDEHYDE, 'sop')],
                         ids=['water-sop', 'water-explicit',
                              'formaldehyde-sop'])
def test_quasiparticle_force_is_its_central_difference(atom, route):
    numerics = Numerics()
    mol, mf, f, nocc, frozen = reference(atom, route)
    roots, eps_bar, B_bar, out = solve(DensityFittedFactors(f), None, f.eps,
                                       nocc, frozen, route, want=True)
    assert set(out['routes'].values()) == {route}
    grad, diags = df_nuclear_gradient(mol, mf, f, eps_bar, B_bar,
                                      numerics=numerics)
    w = np.array([1.0, 0.7])

    def target(shift):
        _, _, g = factors_at(atom, shift)
        r = solve(DensityFittedFactors(g), None, g.eps, nocc, frozen, route,
                  want=False)[0]
        return float(w @ np.asarray(r))
    fd = fd_gradient(target, mol)
    worst = np.abs(grad - fd).max()
    print(f'\n{route}: eps^QP {np.asarray(roots)} Ha; max |analytic - FD| '
          f'{worst:.2e}, max |force| {np.abs(grad).max():.2e}')
    assert worst <= BAR
    assert diags['translation_residual'] <= 1e-8


def test_isdf_quasiparticles_tend_to_the_df_limit():
    mol, mf, f, nocc, frozen = reference(WATER, 'sop')
    df_roots = np.asarray(solve(DensityFittedFactors(f), None, f.eps, nocc,
                                frozen, 'sop', want=False)[0])
    auxbasis = df_auxbasis(mol, Numerics())
    gaps = {}
    for level in ('G1', 'GH'):
        X, D = separable_factors(mf, mol, auxbasis=auxbasis,
                                 counts=counts_at(mol, level))[:2]
        r = np.asarray(solve(X, D, f.eps, nocc, frozen, 'sop',
                             want=False)[0])
        gaps[level] = float(np.abs(r - df_roots).max())
    print(f'\neps^QP DF {df_roots} Ha; max |ISDF - DF| G1 {gaps["G1"]:.2e}, '
          f'GH {gaps["GH"]:.2e} Ha')
    assert max(gaps.values()) <= 2e-6
