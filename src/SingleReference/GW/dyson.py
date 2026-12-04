"""The Dyson equation of a static matrix and Sigma_c on the fermionic IR grid,
shared by the self-consistent GW cycle (`GW.scgw`) and the one-shot static
update of the window problem (`GW.fov_mode`): the grid's parameters for a
spectrum (`ir_grid_rule`), G(i omega) = [(i omega + mu) - F - Sigma(i omega)]^-1
(`build_G_from_F`) and the density -G(beta^-) (`density_matrix_ir`).
"""
import numpy as np

from src.Base.numerics.constants import (IR_BETA_GAP_FACTOR, IR_MATSUBARA_REACH,
                                         IR_OMEGA_MAX_FACTOR, IR_SIZE_GUESS)
from src.Base.orbital_spaces import get_occ_virt_indices


def ir_grid_rule(eps, nocc, beta=None, omega_max=None):
    """(beta, omega_max, n_matsubara_factor) of the IR grids for the spectrum
    eps with nocc occupied levels, mu at mid-gap; beta and omega_max given
    are kept.

    omega_max must cover G, W and Sigma = G*W at once, so it is the sum of
    the largest orbital energy (from mu) and the largest transition, padded
    by IR_OMEGA_MAX_FACTOR. beta must be large enough that the gap is
    effectively at T = 0, but not larger: Lambda = beta * omega_max also sets
    how well conditioned the omega -> tau transform is. Measured on
    Ne/cc-pVDZ, with the default Matsubara sampling: 100/dG.min() diverged
    within ~5 iterations of the self-consistent cycle, IR_BETA_GAP_FACTOR
    (25)/dG.min() was stable.

    The default Matsubara sampling only reaches 1.1 - 1.4 x omega_max,
    which leaves the transform ill-conditioned near tau = 0 and beta, where
    the density is read off. n_matsubara_factor is chosen so the sampling
    reaches about IR_MATSUBARA_REACH x omega_max, from
        omega_top / omega_max ~ 1 + factor * size * 2 pi / Lambda.
    IR_SIZE_GUESS overestimates the IR size, so the true reach is a bit lower.
    Measured on Ne/cc-pVDZ at Lambda = 1.7e4: reach 1.12 diverges, 5.4 is
    stable.
    """
    eps = np.asarray(eps, float)
    occ, virt = get_occ_virt_indices(eps, nocc)
    mu = 0.5 * (eps[nocc - 1] + eps[nocc])
    dG = np.abs(eps - mu)
    e_max = eps[virt].max() - eps[occ].min()
    omega_max = omega_max or IR_OMEGA_MAX_FACTOR * (dG.max() + e_max)
    beta = beta or IR_BETA_GAP_FACTOR / dG.min()
    n_matsubara_factor = int(np.ceil(
        (IR_MATSUBARA_REACH - 1.0) * beta * omega_max / (2 * np.pi * IR_SIZE_GUESS)))
    return beta, omega_max, n_matsubara_factor


def build_G_from_F(mu, freq_points, sigma_mo, F, return_G_hf=False):
    """Dyson equation on the imaginary axis:
    G(i.omega) = [(i.omega + mu) I - F - Sigma(i.omega)]^-1.

    sigma_mo: (nfreq, nmo, nmo) complex, on freq_points.
    return_G_hf: also return G_hf, the same expression without Sigma.
    """

    G = np.empty_like(sigma_mo)
    nmo = G.shape[-1]
    eye = np.eye(nmo)

    if not return_G_hf:
        for k, w in enumerate(freq_points):
            G[k] = np.linalg.inv((1j* w + mu)*eye - F - sigma_mo[k])
        return G
    
    else:
        G_hf = np.empty_like(sigma_mo)
        for k, w in enumerate(freq_points):
            G_hf_inv = (1j* w + mu)*eye - F 
            G[k] = np.linalg.inv(G_hf_inv - sigma_mo[k])
            G_hf[k] = np.linalg.inv((G_hf_inv))
        return G, G_hf


def density_matrix_ir(G, grid_f):
    """Density matrix from G: gamma = -G(tau = beta).

    Follows from G(0-) = gamma and fermion antiperiodicity,
    G(tau - beta) = -G(tau). G is transformed to imaginary time and the IR
    basis is evaluated at tau = beta, so no frequency quadrature is involved.

    Checked for the bare G0 on H2/cc-pVDZ: matches the exact density to ~4e-6.

    G: (nfreq, nmo, nmo) complex, on grid_f.omega_points.
    Returns gamma, (nmo, nmo), in the MO basis.
    """
    G_even = np.einsum('tk,kpq->tpq', grid_f.cosft_tw, G.real)
    G_odd = np.einsum('tk,kpq->tpq', grid_f.sinft_tw, G.imag)

    ntau, nmo = G_even.shape[0], G_even.shape[1]
    G_even_flat = G_even.reshape(ntau, nmo * nmo).T
    G_odd_flat = G_odd.reshape(ntau, nmo * nmo).T

    beta = grid_f.meta['beta']
    tau_beta = np.array([beta])
    G_even_beta = grid_f.project_tau(G_even_flat, tau_beta, parity='even').reshape(nmo, nmo)
    G_odd_beta = grid_f.project_tau(G_odd_flat, tau_beta, parity='odd').reshape(nmo, nmo)

    G_greater_beta = G_even_beta + G_odd_beta
    return -G_greater_beta
