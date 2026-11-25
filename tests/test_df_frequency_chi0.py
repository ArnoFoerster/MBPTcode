"""chi0 summed directly in imaginary frequency on the density-fitted factor:
the density-fitted route's production mode (no time grid), beside the time
grid the ISDF benchmark shares with the separable chain.

Gates, PBE0 on a density-fitted mean field (cc-pVDZ, cc-pVDZ-JKFIT for J and
K, cc-pVDZ-RI for the factors, XC grid 4), water:
  * the dRPA correlation energy on chi0 summed at the grid's frequencies, its
    force within 2e-6 of the central difference (1e-3 Angstrom, SCF at
    1e-12);
  * sum_p w_p eps^QP_p (HOMO, LUMO; pole model) on chi0 summed at the
    contour-deformation frequencies (`qp_factors.direct_frequency_grid`), its
    force the same way;
  * the time grid's quadrature error, direct minus time grid, printed for
    E_c and for eps^QP: the difference the benchmark's df_tau mode carries
    and the production df mode does not.
"""
import numpy as np

from src.Base.numerics.numerics import Numerics
from src.SingleReference.LinearResponse.df_space_time import (
    df_rpa_correlation_energy)
from src.gradients.gwbse.qp_factors import (DensityFittedFactors,
                                            direct_frequency_grid)
from src.gradients.gwbse.qp_space_time import qp_set_gradient
from src.gradients.rpa.df_factorization import df_nuclear_gradient
from src.gradients.rpa.df_space_time_adjoint import (
    df_rpa_energy_and_adjoint_direct)
from tests.molecules import WATER
from tests.test_df_quasiparticle import grids
from tests.test_df_space_time import BAR, factors_at, fd_gradient, rpa_grid


def test_direct_rpa_energy_force_is_its_central_difference():
    numerics = Numerics()
    mol, mf, f = factors_at(WATER)
    nocc = mol.nelectron // 2
    grid = rpa_grid(f.eps, nocc)
    e_c, eps_bar, B_bar = df_rpa_energy_and_adjoint_direct(f.B, f.eps, nocc,
                                                           grid)
    grad, _ = df_nuclear_gradient(mol, mf, f, eps_bar, B_bar,
                                  numerics=numerics)

    def value(shift):
        _, _, g = factors_at(WATER, shift)
        return df_rpa_correlation_energy(g.B, g.eps, nocc, grid, direct=True)
    worst = np.abs(grad - fd_gradient(value, mol)).max()
    e_tau = df_rpa_correlation_energy(f.B, f.eps, nocc, grid)
    print(f'\nE_c direct {e_c:.10f}, time grid {e_tau:.10f}: quadrature '
          f'error {e_c - e_tau:+.2e} Ha; max |analytic - FD| {worst:.2e}')
    assert worst <= BAR


def qp(f, nocc, frozen, direct, weights):
    grid, nu, wt = frozen['grids']
    if direct:
        grid = direct_frequency_grid(nu, wt)
    out = {}
    r, eps_bar, B_bar, _ = qp_set_gradient(
        DensityFittedFactors(f, direct=direct), None, f.eps, nocc, grid, nu,
        wt, np.array([nocc - 1, nocc]), weights, residue_route='sop',
        mu=frozen['mu'], w0=frozen.get('w0'), sop_poles=frozen.get('poles'),
        route_out=out, keep_tape=False)
    return np.asarray(r), eps_bar, B_bar, out


def test_direct_quasiparticle_force_is_its_central_difference():
    numerics = Numerics()
    mol, mf, f = factors_at(WATER)
    nocc = mol.nelectron // 2
    frozen = {'grids': grids(f.eps, nocc),
              'mu': 0.5 * (f.eps[nocc - 1] + f.eps[nocc])}
    _, _, _, out = qp(f, nocc, frozen, True, np.zeros(2))
    frozen['w0'], frozen['poles'] = dict(out['roots']), dict(out['sop_poles'])
    w = np.array([1.0, 0.7])
    roots, eps_bar, B_bar, _ = qp(f, nocc, frozen, True, w)
    grad, _ = df_nuclear_gradient(mol, mf, f, eps_bar, B_bar,
                                  numerics=numerics)

    def value(shift):
        _, _, g = factors_at(WATER, shift)
        return float(w @ qp(g, nocc, frozen, True, np.zeros(2))[0])
    worst = np.abs(grad - fd_gradient(value, mol)).max()
    tau = {'grids': frozen['grids'], 'mu': frozen['mu']}
    _, _, _, out_t = qp(f, nocc, tau, False, np.zeros(2))
    tau['w0'], tau['poles'] = dict(out_t['roots']), dict(out_t['sop_poles'])
    roots_tau = qp(f, nocc, tau, False, np.zeros(2))[0]
    print(f'\neps^QP direct {roots}, time grid {roots_tau}: quadrature error '
          f'{np.abs(roots - roots_tau).max():.2e} Ha; max |analytic - FD| '
          f'{worst:.2e}')
    assert worst <= BAR
