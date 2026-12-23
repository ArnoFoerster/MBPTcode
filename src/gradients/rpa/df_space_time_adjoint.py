"""Reverse mode of the density-fitted polarizability on the imaginary-time
grid (`SingleReference.LinearResponse.df_space_time`).

Per tau point, with b_ia = B[:, i, a], d_ia = e_a - e_i and f = e^{-d tau},

    proj(tau) = -2 sum_ia f_ia b_ia b_ia^T

so for an adjoint pb (symmetrized) on proj(tau)

    B_bar[:, i, a] += -4 f_ia (pb b_ia)
    d_bar_ia       +=  2 tau f_ia (b_ia^T pb b_ia)

and d_bar lands on eps as +d_bar on e_a and -d_bar on e_i. chi0(i.w) is the
fixed transform cosft_wt of proj(tau), so its adjoint transposes that map
(as `space_time_adjoint.chi0_backward` does on the separable factors). The
adjoints come back as (eps_bar, B_bar), B_bar of B's whole shape with the
occupied-virtual block filled, for `df_factorization.df_nuclear_gradient`.
"""
import numpy as np

from src.SingleReference.LinearResponse.df_space_time import (
    df_rpa_correlation_energy, pair_energies, particle_hole_factor)
from src.SingleReference.LinearResponse.imaginary_frequency import \
    frequency_factor


def df_polarizability_backward(proj_bar, B, eps, nocc, grid):
    """(eps_bar, B_bar) for an adjoint proj_bar, (ntau, naux, naux), on
    proj(tau); proj_bar is symmetrized per tau here."""
    return df_polarizability_backward_slabs(
        ((k, proj_bar[k]) for k in range(len(grid.tau_points))), B, eps,
        nocc, grid.tau_points)


def df_polarizability_backward_slabs(slabs, B, eps, nocc, tau_points):
    """`df_polarizability_backward` over the (k, proj_bar slice k) pairs
    `slabs` yields, one tau slice at a time (a `ProjRows`' slices among
    them), so the (ntau, naux, naux) adjoint is never handed over."""
    Bov = particle_hole_factor(B, nocc)
    d = pair_energies(eps, nocc)
    nmo = B.shape[1]
    nvirt = nmo - nocc
    bov_bar = np.zeros_like(Bov)
    d_bar = np.zeros_like(d)
    for k, slab in slabs:
        tau = tau_points[k]
        pb = 0.5 * (slab + slab.T)
        f = np.exp(-d * tau)
        Q = pb @ Bov
        bov_bar += -4.0 * Q * f[None, :]
        d_bar += 2.0 * tau * f * np.einsum('Pn,Pn->n', Bov, Q)
    return pair_adjoints_to_orbitals(bov_bar, d_bar, B.shape, nocc, nvirt,
                                     len(eps))


def df_self_energy_backward(B, Wt_tau, eps, nocc, tau_points, mu, seeds):
    """(eps_bar, B_bar, Wt_bar) of sum_k <A_l(k), Sigma^<(tau_k)> +
    <A_g(k), Sigma^>(tau_k)>, the reverse of the density-fitted self-energy
    (`GW.imaginary_time.density_fitted_tau_points`).

    seeds(k): (A_l, A_g), symmetric (nmo, nmo). Per branch of orbitals m with
    factor f_m (e^{(e_i - mu) tau}, or -e^{-(e_a - mu) tau}), Q_qm = sum_p
    A_pq b_pm and b_pm = B[:, p, m]:

        Wt_bar      = sum_qm f_m Q_qm b_qm^T
        B_bar[:,q,m] = 2 f_m Wt Q_qm
        eps_bar_m   = tau |f_m| sum_q Q_qm^T Wt b_qm."""
    naux, nmo = B.shape[0], B.shape[1]
    eps = np.asarray(eps, float)
    eps_bar, B_bar = np.zeros(nmo), np.zeros(B.shape)
    Wt_bar = np.zeros((len(tau_points), naux, naux))
    for k, tau in enumerate(tau_points):
        for m, sign, a in zip((slice(0, nocc), slice(nocc, nmo)), (1.0, -1.0),
                              seeds(k)):
            f = sign * np.exp(sign * (eps[m] - mu) * tau)
            Bm = np.ascontiguousarray(B[:, :, m])               # (P, q, m)
            Q = np.matmul(a, Bm)
            WQ = (Wt_tau[k] @ Q.reshape(naux, -1)).reshape(Q.shape)
            eps_bar[m] += tau * np.abs(f) * np.einsum('Pqm,Pqm->m', WQ, Bm,
                                                      optimize=True)
            WQ *= f
            B_bar[:, :, m] += 2.0 * WQ
            Q *= f
            Wt_bar[k] += Q.reshape(naux, -1) @ Bm.reshape(naux, -1).T
    return eps_bar, B_bar, Wt_bar


def pair_adjoints_to_orbitals(bov_bar, d_bar, shape, nocc, nvirt, nmo):
    """(eps_bar, B_bar) from adjoints on the pair-major factor and on the
    pair energies e_a - e_i."""
    B_bar = np.zeros(shape)
    B_bar[:, :nocc, nocc:] = bov_bar.reshape(shape[0], nocc, nvirt)
    dm = d_bar.reshape(nocc, nvirt)
    eps_bar = np.zeros(nmo)
    eps_bar[nocc:] += dm.sum(axis=0)
    eps_bar[:nocc] -= dm.sum(axis=1)
    return eps_bar, B_bar


def df_chi0_backward(chi0_bar, B, eps, nocc, grid):
    """(eps_bar, B_bar) for an adjoint chi0_bar, (nfreq, naux, naux), on
    chi0(i.w) = sum_tau cosft_wt[w, tau] proj(tau): projbar = cosft_wt^T
    chi0_bar."""
    proj_bar = np.tensordot(np.asarray(grid.cosft_wt), chi0_bar,
                            axes=(0, 0))
    return df_polarizability_backward(proj_bar, B, eps, nocc, grid)


def df_rpa_energy_and_adjoint(B, eps, nocc, grid):
    """(E_c^dRPA, eps_bar, B_bar) on the time grid's chi0: chi0_bar_w =
    (W_w / 2pi) [I - (1 - chi0_w)^-T]."""
    e_c, chi0 = df_rpa_correlation_energy(B, eps, nocc, grid, want_tape=True)
    eye = np.eye(chi0.shape[-1])
    chi0_bar = np.empty_like(chi0)
    for k in range(chi0.shape[0]):
        scale = grid.omega_weights[k] / (2.0 * np.pi)
        chi0_bar[k] = scale * (eye - np.linalg.inv(eye - chi0[k]).T)
    eps_bar, B_bar = df_chi0_backward(chi0_bar, B, eps, nocc, grid)
    return e_c, eps_bar, B_bar


def df_chi0_direct_backward(chi0_bar, B, eps, nocc, omega_points):
    """(eps_bar, B_bar) for an adjoint chi0_bar, (nfreq, naux, naux), on chi0
    summed directly (`df_space_time.df_chi0_direct`): chi0(w) =
    2 sum_ia f_ia(w) b_ia b_ia^T, so per frequency

        B_bar[:, i, a] += 4 f_ia (cb b_ia),   d_bar_ia += 2 f'_ia (b_ia^T cb b_ia)

    with f = -2 d / (d^2 + w^2) and f' its slope in d
    (`imaginary_frequency.frequency_factor(slopes=True)`)."""
    Bov = particle_hole_factor(B, nocc)
    d = pair_energies(eps, nocc)
    nvirt = B.shape[1] - nocc
    bov_bar = np.zeros_like(Bov)
    d_bar = np.zeros_like(d)
    for k, w in enumerate(omega_points):
        cb = 0.5 * (chi0_bar[k] + chi0_bar[k].T)
        f, fd, _ = frequency_factor(d, w, True, slopes=True)
        Q = cb @ Bov
        bov_bar += 4.0 * Q * f[None, :]
        d_bar += 2.0 * fd * np.einsum('Pn,Pn->n', Bov, Q)
    return pair_adjoints_to_orbitals(bov_bar, d_bar, B.shape, nocc, nvirt,
                                     len(eps))


def df_rpa_energy_and_adjoint_direct(B, eps, nocc, grid):
    """`df_rpa_energy_and_adjoint` on chi0 summed directly at the grid's
    frequencies (`df_space_time.df_chi0_direct`), no time grid."""
    e_c, chi0 = df_rpa_correlation_energy(B, eps, nocc, grid, want_tape=True,
                                          direct=True)
    eye = np.eye(chi0.shape[-1])
    chi0_bar = np.empty_like(chi0)
    for k in range(chi0.shape[0]):
        scale = grid.omega_weights[k] / (2.0 * np.pi)
        chi0_bar[k] = scale * (eye - np.linalg.inv(eye - chi0[k]).T)
    eps_bar, B_bar = df_chi0_direct_backward(chi0_bar, B, eps, nocc,
                                             grid.omega_points)
    return e_c, eps_bar, B_bar
