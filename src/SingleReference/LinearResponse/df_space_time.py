"""The polarizability on the imaginary-time grid from density-fitted factors.

The space-time route (`space_time.py`) builds, per imaginary-time point,

    proj(tau) = -2 D^T [G^o(tau) o G^v(tau)] D,    chi0(i.w) = sum_tau cosft_wt[w,tau] proj(tau)

on a separable (ISDF) factorization. With the density-fitted factor
B[P,p,q] = sum_Q [V^(-1/2)]_PQ (Q|pq) in place of D^T (X_p o X_q) the same
object is

    proj(tau) = -2 sum_ia B[:,i,a] B[:,i,a]^T e^{-(e_a - e_i) tau}

the particle-hole sum the separable product factorizes, at O(naux^2 nocc nvirt)
per tau point. It is taken on the SAME time grid and folded to frequency by the
SAME transform, so a chi0 here differs from the ISDF chain's by the
factorization alone: the minimax time quadrature is the same on both.
(`imaginary_frequency.py` sums chi0(i.w) directly, without the time grid: that
is the exact sum, the quadrature's own reference.)

Nothing here depends on mu: e^{(e_i - mu) tau} e^{-(e_a - mu) tau} is
e^{-(e_a - e_i) tau}.
"""
import numpy as np

from src.SingleReference.LinearResponse.imaginary_frequency import \
    frequency_factor
from src.SingleReference.LinearResponse.space_time import \
    dielectric_log_determinant


def particle_hole_factor(B, nocc):
    """(naux, nocc * nvirt): the occupied-virtual block of B, pair-major."""
    naux, nmo = B.shape[0], B.shape[1]
    return np.ascontiguousarray(B[:, :nocc, nocc:]).reshape(
        naux, nocc * (nmo - nocc))


def pair_energies(eps, nocc):
    """(nocc * nvirt,) of e_a - e_i, pair-major as `particle_hole_factor`."""
    eps = np.asarray(eps, float)
    return (eps[None, nocc:] - eps[:nocc, None]).ravel()


def df_polarizability_tau(B, eps, nocc, tau_points):
    """proj(tau), (ntau, naux, naux), on every point of `tau_points`."""
    Bov = particle_hole_factor(B, nocc)
    d = pair_energies(eps, nocc)
    out = np.empty((len(tau_points), Bov.shape[0], Bov.shape[0]))
    for k, tau in enumerate(tau_points):
        out[k] = -2.0 * (Bov * np.exp(-d * tau)[None, :]) @ Bov.T
    return out


def df_chi0_frequency(B, eps, nocc, grid):
    """chi0(i.w), (nfreq, naux, naux): `grid.cosft_wt` applied to proj(tau)."""
    proj = df_polarizability_tau(B, eps, nocc, grid.tau_points)
    return np.tensordot(np.asarray(grid.cosft_wt), proj, axes=(1, 0))


def df_chi0_direct(B, eps, nocc, omega_points):
    """chi0(i.w), (nfreq, naux, naux), summed directly over the particle-hole
    pairs at each frequency: 2 B_ov f(w) B_ov^T with f = -2 d / (d^2 + w^2)
    (`imaginary_frequency.frequency_factor`), no time grid. The frequency-space
    route of a density-fitted chain, and the time grid's exact reference."""
    Bov = particle_hole_factor(B, nocc)
    d = pair_energies(eps, nocc)
    out = np.empty((len(omega_points), Bov.shape[0], Bov.shape[0]))
    for k, w in enumerate(omega_points):
        out[k] = 2.0 * (Bov * frequency_factor(d, w, True)[None, :]) @ Bov.T
    return out


def df_rpa_correlation_energy(B, eps, nocc, grid, want_tape=False,
                              direct=False):
    """E_c^dRPA = (1/2pi) sum_w W_w [log det(1 - chi0_w) + tr chi0_w] on the
    time grid's chi0 (`space_time.rpa_correlation_energy_space_time`'s
    quadrature), or with `direct` on chi0 summed at the grid's frequencies
    (`df_chi0_direct`); with want_tape the chi0 it was taken on. A
    determinant that is not positive is warned about and flagged
    (`dielectric_log_determinant`), as on the separable factors."""
    chi0 = (df_chi0_direct(B, eps, nocc, grid.omega_points) if direct
            else df_chi0_frequency(B, eps, nocc, grid))
    e_c = 0.0
    eye = np.eye(chi0.shape[-1])
    for k in range(chi0.shape[0]):
        logdet = dielectric_log_determinant(eye - chi0[k], k)
        e_c += grid.omega_weights[k] / (2.0 * np.pi) * (logdet
                                                        + np.trace(chi0[k]))
    return (e_c, chi0) if want_tape else e_c
