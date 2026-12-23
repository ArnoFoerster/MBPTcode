"""The quasiparticle Hamiltonian from the self-energy at zero imaginary
frequency (`QPNumerics.residue_route` 'static' or 'linearized').

Every other route takes each quasiparticle energy at its own root on the real
axis, which needs a continuation, a contour or a pole model, and a choice of
the root. Here the self-energy never leaves the imaginary axis. One build of
Sigma_c(i.tau) on a time grid gives two whole matrices in the orbital basis,

    Sigma_c(0) = Sigma_c(i.omega) at omega = 0,
    M          = 1 - dSigma_c / d(i.omega) at omega = 0,

omega measured from the chemical potential mu in the gap
(`GW.imaginary_time.self_energy_at_zero`). With

    F = eps + Sigma_x - v_xc + Sigma_c(0) - mu

the Hamiltonian is

    'static'      H = mu + F
    'linearized'  H = mu + M^(-1/2) F M^(-1/2).

The second is the one-shot form of the linearized quasiparticle
self-consistent GW of Kutepov, Oudovenko and Kotliar, Comput. Phys. Commun.
219, 407 (2017), Eqs. (15)-(20): to first order in the frequency it is the
Dyson equation itself, M^-1 being the matrix of pole strengths. The first
drops the slope, so a level at a distance d from mu is placed near d / Z.
Levels far from mu leave the range where either expansion holds.

The BSE reads H's occupied and virtual blocks; the block between them is
dropped, as on the other routes. Every orbital is treated alike: there is no
explicit set, no root to follow and no orbital to match between two
geometries, and H does not depend on how a degenerate pair of orbitals is
rotated into itself.

mu is the mid-gap energy of the mean field with the Kohn-Sham switch
(`qp_window.mid_gap`), smooth where two orbitals cross at the edge of the gap.
It enters the adjoint like any other quantity. The two grids are taken once,
at the reference geometry (`ZeroFrequencyGrid`), and kept with the frozen
conventions.

The reverse pass: the BSE's adjoint on H goes to F and M in closed form (the
square root by its divided differences, `qp_ks_block.sqrt_backward`), from
there onto Sigma_c at each tau point, through the self-energy build onto the
factors and W(tau), and through the inversion of [1 - chi0] onto chi0, whose
reverse pass is the one of the other routes.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (QP_INVERSE_Z_BELOW_ONE_TOL,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.utils.grids.grids import minimax_time_grid
from src.Base.utils.grids.time_frequency import (COSINE_WT,
                                                 minimax_transform_weights)
from src.Base.utils.parallel.mpi_grid import current_comm, partition
from src.SingleReference.GW.imaginary_time import (screened_interaction_rows,
                                                   self_energy_at_zero)
from src.SingleReference.GW.space_time import space_time_grids
from src.SingleReference.LinearResponse.space_time import (dyson_screening,
                                                           layout_tile_gb)
from src.gradients.gwbse.qp_factors import SeparableFactors, qp_factors
from src.gradients.gwbse.qp_ks_block import sqrt_and_kernel, sqrt_backward
from src.gradients.gwbse.qp_set import QPHamiltonian
from src.gradients.gwbse.qp_window import mid_gap, mid_gap_weights


@dataclass(eq=False)
class ZeroFrequencyGrid:
    """The quadratures of one surface, fixed at its reference spectrum.

    chi0: the time grid of the polarizability with its transform to the
    frequencies W is inverted at. tau, weights: the Laplace quadrature
    sum_k w_k exp(-x tau_k) = 1/x of the self-energy, on the range `span` of
    its decay rates x = |eps_m - mu| + Omega, which reaches beyond the
    polarizability's. to_tau: (ntau, nfreq), W's transform from the
    frequencies to those points."""

    chi0: object
    tau: np.ndarray
    weights: np.ndarray
    to_tau: np.ndarray
    span: tuple

    @classmethod
    def build(cls, eps, nocc, quadrature, ntau_floor=None):
        """The grids on the spectrum `eps`, sized as the space-time GW sizes
        its own (`space_time_grids`: `quadrature`'s ntau_st, nfreq_st and
        tau_target). ntau_floor: a point count taken at least, a refrozen
        surface's from the one before."""
        eps = np.asarray(eps, float)

        def sized(count):
            return space_time_grids(
                [eps], [nocc], [eps],
                {'ntau': count, 'nfreq': quadrature.nfreq_st, 'pade_freq': None,
                 'tau_target': quadrature.tau_target}, quadrature.w0_gl, None)
        axes = sized(quadrature.ntau_st)
        if ntau_floor is not None and axes['ntau'] < ntau_floor:
            axes = sized(int(ntau_floor))
        r_w, r_s = axes['ranges']
        tau, weights = minimax_time_grid(axes['ntau'], *r_s)
        to_tau, _ = minimax_transform_weights(COSINE_WT, tau,
                                              axes['freq_points'], *r_w,
                                              warn=False)
        return cls(axes['grid'], tau, weights, to_tau,
                   tuple(float(x) for x in r_s))

    def laplace_errors(self, n=2001):
        """(largest |x sum_k w_k exp(-x tau_k) - 1|, largest
        |x^2 sum_k w_k tau_k exp(-x tau_k) - 1|) over the range: the relative
        errors of the two quadratures."""
        x = np.geomspace(*self.span, n)
        decay = np.exp(-np.outer(x, self.tau))
        return (float(np.abs(x * (decay @ self.weights) - 1.0).max()),
                float(np.abs(x ** 2 * (decay @ (self.weights * self.tau))
                             - 1.0).max()))


@dataclass(eq=False)
class ZeroFrequencyHamiltonian(QPHamiltonian):
    """H of this module as the BSE and its adjoint read a quasiparticle
    Hamiltonian: `h` its off-diagonal elements within the occupied and within
    the virtual orbitals, its diagonal the quasiparticle energies. Every pair
    of one side is coupled."""

    nocc: int = 0

    def coupled_pairs(self):
        side = np.arange(len(self.h)) < self.nocc
        out = side[:, None] == side[None, :]
        np.fill_diagonal(out, False)
        return out

    def level(self, orb, eps_qp, nocc):
        """(members, eigenvalue, eigenvector) as `QPHamiltonian.level` gives
        them, on the whole side of `orb`: the level that holds the largest
        weight of `orb`. The order of the diagonal elements does not name it
        here, since every pair is coupled and the eigenvalues of two irreps
        can stand in the other order than their diagonal elements."""
        side = (np.arange(len(self.h)) < nocc) == (orb < nocc)
        members = np.flatnonzero(side)
        w, u = np.linalg.eigh(np.diag(np.asarray(eps_qp, float)[members])
                              + self.h[np.ix_(members, members)])
        k = int(np.searchsorted(members, orb))
        root = int(np.argmax(u[k] ** 2))
        v = u[:, root]
        return members, float(w[root]), -v if v[k] < 0.0 else v


@dataclass(eq=False)
class ZeroFrequencyTape:
    """What the reverse pass reads of one forward: the factors, the spectrum
    and mu with d mu / d eps, W - 1 at this rank's frequencies, W(tau) by
    rows, F, and M^(-1/2) with the eigenvectors and the kernel of M's square
    root (None for 'static')."""

    factors: object
    eps: np.ndarray
    nocc: int
    mu: float
    mu_slope: np.ndarray
    grid: ZeroFrequencyGrid
    screened: dict
    w_tau: object
    f: np.ndarray
    root: tuple
    comm: object = None

    def release(self):
        """Drop the arrays of W, the large ones; a later reverse pass at this
        geometry builds them again (`backward`)."""
        self.screened, self.w_tau = None, None

    def backward(self, h_bar, rows_block=None):
        """((eps_bar, x_bar, d_bar), f_bar) of an adjoint `h_bar`, symmetric
        (norb, norb), on H: d_bar None on the density-fitted factor, x_bar
        and d_bar in tiles of `rows_block` grid points over ranks. eps_bar
        holds everything that depends on the orbital energies, F's diagonal
        among it; f_bar is also the weight matrix of Sigma_x - v_xc."""
        eps, nocc, grid, comm = self.eps, self.nocc, self.grid, self.comm
        if self.w_tau is None:
            self.screened, self.w_tau = _screening(self.factors, eps, nocc,
                                                   grid, comm)
        h_bar = 0.5 * (h_bar + h_bar.T)
        if self.root is None:
            f_bar, m_bar = h_bar, np.zeros_like(h_bar)
        else:
            f_bar, m_bar = linearized_backward(h_bar, self.f, self.root)

        def seeds(k):
            w = grid.weights[k]
            even, odd = -w * f_bar, w * grid.tau[k] * m_bar
            return even - odd, even + odd
        naux = self.w_tau.naux
        bars = self.factors.zero_adjoints(naux, rows_block, eps, nocc, comm)
        e_sigma, w_bar = self.factors.self_energy_backward(
            bars, self.w_tau, eps, nocc, grid.tau, self.mu, seeds, rows_block,
            comm)
        # W(tau) = sum_nu c [W(nu) - 1]: back to each frequency's whole
        # adjoint on its owner, and through the inversion, W W_bar W
        rank, size = ((0, 1) if comm is None
                      else (comm.Get_rank(), comm.Get_size()))
        w_nu = screened_interaction_rows(
            dict((k, a.copy()) for k, a in w_bar.gather_slices(
                partition(len(grid.tau), rank, size))),
            grid.to_tau.T, naux, comm)
        chi0_bar = {}
        for k, a in w_nu.gather_slices(
                partition(grid.to_tau.shape[1], rank, size)):
            w = self.screened[k] + np.eye(naux)
            a = w @ (0.5 * (a + a.T)) @ w
            chi0_bar[k] = 0.5 * (a + a.T)
        del w_nu, w_bar
        eps_bar = e_sigma + self.factors.chi0_backward(
            bars, chi0_bar, eps, nocc, grid.chi0, rows_block, comm)
        # mu: H's constant, F's, and the origin of the orbital energies in
        # the self-energy's propagators
        mu_bar = np.trace(h_bar) - np.trace(f_bar) - e_sigma.sum()
        eps_bar = eps_bar + np.diag(f_bar) + mu_bar * self.mu_slope
        return (eps_bar, *self.factors.result(bars)), f_bar


def zero_frequency_hamiltonian(x_mo, d, eps, nocc, static, scheme, grid,
                               rule=None, numerics=None, comm=None):
    """(eps_qp, `ZeroFrequencyHamiltonian`, `ZeroFrequencyTape`) of one
    geometry (module docstring).

    x_mo, d: the factors (the density-fitted handle with d None); static:
    <p|Sigma_x - v_xc|q> of every orbital pair; scheme: one of
    ZERO_FREQUENCY_ROUTES; grid: `ZeroFrequencyGrid`; rule: the switch of
    the mid-gap energy; numerics: the run's `Numerics`, whose layout sets the
    grid tiles. comm: None is `current_comm()`."""
    if scheme not in ZERO_FREQUENCY_ROUTES:
        raise ValueError(f'scheme {scheme!r} not in {ZERO_FREQUENCY_ROUTES}')
    comm = current_comm() if comm is None else comm
    if comm is not None and comm.Get_size() < 2:
        comm = None
    eps = np.array(eps, float)
    norb = len(eps)
    factors = qp_factors(x_mo, d)
    if isinstance(factors, SeparableFactors):
        factors.tile_gb = layout_tile_gb(numerics)
        factors.on_tiles = True
    mu = mid_gap(eps, nocc, rule)
    screened, w_tau = _screening(factors, eps, nocc, grid, comm)
    sigma0, m = self_energy_at_zero(
        factors.self_energy_points(w_tau, eps, nocc, grid.tau, mu, comm),
        grid.weights, grid.tau, norb, comm)
    f = np.diag(eps - mu) + 0.5 * (static + static.T) + sigma0
    root, h = None, f
    if scheme == 'linearized':
        h, root = linearized_matrix(f, m)
    eps_qp = mu + np.diag(h)
    off = np.array(h)
    off[:nocc, nocc:] = 0.0
    off[nocc:, :nocc] = 0.0
    np.fill_diagonal(off, 0.0)
    tape = ZeroFrequencyTape(factors, eps, nocc, mu,
                             mid_gap_weights(eps, nocc, rule), grid, screened,
                             w_tau, f, root, comm)
    return eps_qp, ZeroFrequencyHamiltonian(off, [], [], nocc=nocc), tape


def _screening(factors, eps, nocc, grid, comm=None):
    """(W - 1 at this rank's frequencies, W(tau) by rows)."""
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    chi0 = factors.chi0_rows(eps, nocc, grid.chi0, comm)
    naux = chi0.naux
    screened = {k: dyson_screening(c, None, correlation=True)
                for k, c in chi0.gather_slices(
                    partition(chi0.shape[0], rank, size))}
    del chi0
    return screened, screened_interaction_rows(screened, grid.to_tau, naux,
                                               comm)


def linearized_matrix(f, m):
    """(M^(-1/2) F M^(-1/2), root) of two real symmetric matrices, whatever
    self-energy they come from; root is what `linearized_backward` reads."""
    root = _inverse_root(m)
    h = root[0] @ f @ root[0]
    return 0.5 * (h + h.T), root


def linearized_backward(h_bar, f, root):
    """(f_bar, m_bar), the adjoints on F and M of a symmetric adjoint
    `h_bar` on `linearized_matrix`'s first result."""
    y, vectors, kernel = root
    f_bar = y @ h_bar @ y
    f_bar = 0.5 * (f_bar + f_bar.T)
    # Y F Y with Y = R^-1, R = M^(1/2)
    y_bar = h_bar @ y @ f
    y_bar = y_bar + y_bar.T
    return f_bar, sqrt_backward(-(y @ y_bar @ y), vectors, kernel)


def _inverse_root(m):
    """(M^(-1/2), V, L), V and L what `sqrt_backward` reads of M^(1/2). An
    eigenvalue of M below 1 is a quadrature error: warned about and flagged.
    One at or below zero has no root, and the matrix no pole strengths."""
    lowest = float(np.linalg.eigvalsh(m)[0])
    if lowest <= 0.0:
        raise FloatingPointError(
            f'1 - dSigma_c/d(i.omega) at zero frequency has the eigenvalue '
            f'{lowest:.6g}, where the exact matrix has none below 1: the '
            f'imaginary-time quadrature does not represent this spectrum')
    if lowest < 1.0 - QP_INVERSE_Z_BELOW_ONE_TOL:
        flag('qp_inverse_z_below_one',
             f'1 - dSigma_c/d(i.omega) at zero frequency has the eigenvalue '
             f'{lowest:.6f}, where the exact matrix has none below 1: a '
             f'quadrature error of the imaginary-time grid', RuntimeWarning,
             stacklevel=3)
    root, vectors, kernel = sqrt_and_kernel(m)
    inverse = np.linalg.inv(root)
    return 0.5 * (inverse + inverse.T), vectors, kernel
