"""THC-GW self-energy with k-point sampling.

The k-point generalization of `GW/imaginary_time.py`, consuming the
factorization from `pbc_isdf.build_isdf_kpts` and the polarizability from
`pbc_isdf_rpa`. Structure follows Yeh & Morales, JCTC 2024, 20, 3184, eqs
20-27:

    Sigma^k(i.tau) = -(1/Nq) sum_q  G^{k+q}(i.tau) * Wt^q(i.tau)

elementwise in the interpolation index, exactly as the polarizability was a
product there. Two things carry over from the polarizability and one is new:

  * the q-sum has the form of the polarizability's k-sum, a product of one
    factor at q and one at k+q, so the same FFT routine does both. The sign
    follows from the interpolation basis: under a lattice translation R of
    r_mu, G^k and Sigma^k take the phase e^{+ik.R} and Wt^q takes e^{-iq.R},
    so G^{k+q} * Wt^q is the product that carries momentum k.
  * G^< and G^> are the occupied and virtual branches, and Sigma is built from
    both: cosine on their SUM, sine on their DIFFERENCE.
  * The RANGE TRAP, and it is the live one here. The tau grid must be resolved
    over the SELF-ENERGY's range, not the polarizability's. Sigma = -G Wt is a
    PRODUCT, so its decay rates are SUMS |eps_m - mu| + Omega_S and reach far
    beyond either factor's range. The molecular `DEFAULT_NTAU = 'auto'` is a
    SENTINEL, not an int, and is NOT forwarded: this module owns both halves
    of the question -- `self_energy_fit_ranges_k` for the ranges and
    `minimax_points_for_gw_k` for the point count -- because the periodic case
    needs MORE points than the molecular tolerance suggests (rS is 1.6x wider,
    measured on diamond), so a molecular ntau does not carry across.
    `qp_energy_thc` defaults to resolving it and CHECKS the accuracy it got.

TWO ROUTES, and the difference is the GRID, not the algebra:

  * `sigma_c_diag_thc`, `sigma_c_minimax_levels` -- T = 0, minimax half-line tau.
    Correct for a gap and guarded against anything else.
  * `sigma_c_matsubara_thc` -- finite temperature on a FERMIONIC IR grid, for
    metals. The Green's functions are occupation-weighted in both.

Either returns the matrix between the bands beside the levels when asked
(`BandMatrix`): S^k(tau) at the points is there for every k, and X^+ S X costs one
product more than its diagonal.

CALL `qp_energy_thc` (bottom of this file) rather than either directly. Both
take a tau grid and a polarizability that the CALLER must have built on the
right ranges and the right frequencies, and those conventions are not
guessable -- fitting the tau grid on the screening range instead of the
self-energy range is a silent accuracy loss, not an error. The driver owns
them, and dispatches between the two routes on `beta`.
"""
import contextvars
import warnings
from functools import partial
from typing import NamedTuple

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (DEFAULT_TAU_TARGET, HARTREE_TO_EV, IR_EPS, PBC_QP_Z_MAX,
                                         PBC_QP_CONTINUATION_SPREAD, PBC_QP_SECOND_ROOT_MARGIN,
                                         PBC_QP_SECOND_ROOT_NAMED, QP_SCAN_ROOT_SAME)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.kpoint_mean_field import only_levels, refuse_no_orbital, without_placeholders
from src.Base.utils.grids.analytic_continuation import PadeFit
from src.Base.utils.grids.grids import gap_scaled_w0, gauss_legendre_grid, minimax_time_grid
from src.Base.utils.grids.matsubara import (IRBasis, matsubara_frequencies,
                                            self_energy_range)
from src.Base.utils.grids.time_frequency import (COSINE_TW, COSINE_WT, SINE_TW,
                                                 minimax_points_for_ranges,
                                                 minimax_transform_weights,
                                                 self_energy_fit_ranges_from_window)
from src.SingleReference.GW.qp_solve import solve_qp_from_imaginary_axis
from src.SingleReference.Periodic.pbc_casida import warn_of_missing_head
from src.SingleReference.Periodic.pbc_head import (is_slab, polarizability_head, refuse_head,
                                                   refuse_slab_head)
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_isdf_rpa import (
    chemical_potential, chemical_potential_from_mf, green_function_tau_matsubara,
    green_functions_tau, polarizability_q_frequency, polarizability_tau_all_q_fft,
    require_fermi_occupation, require_integer_occupation)
from src.SingleReference.Periodic.pbc_occupations import (frontier_states, is_metal, levels_of_orbitals, split_transition_window,
                                                          static_screening_pairs, transition_pairs,
                                                          transition_window)
from src.SingleReference.Periodic.pbc_rpa import (check_reference_filling,
                                                 warn_if_grid_misses_window)
from src.SingleReference.Periodic.pbc_rpa_damping import kmesh_from_kpts
from src.SingleReference.Periodic.pbc_self_energy import (GW_WITHOUT_HEAD, as_exchange_correction,
                                                          get_exchange_minus_vxc,
                                                          refuse_two_heads)
from src.Solvers.qp_equation import SampledEquation, find_qp_root, select_qp_root


def self_energy_fit_ranges_k(mo_energy, mo_occ, mu=None):
    """((w_lo, w_hi), (sig_lo, sig_hi)) over the whole k-mesh.

    Periodic form of `time_frequency.sigma_fit_ranges`, and the
    reason the range trap needs its own code rather than a forwarded
    sentinel: the self-energy range is the SUM of the Green's function and
    screening ranges, so it is wider than either, and it must be taken over all
    k-points rather than one.
    """
    e = np.asarray(mo_energy)
    f = np.asarray(mo_occ, dtype=float)
    mu = chemical_potential(e, f) if mu is None else mu
    e_min, e_max = split_transition_window(e, f > 1.0)
    return self_energy_fit_ranges_from_window(only_levels(e), mu, float(e_min), float(e_max))


def screened_interaction_tilde_q(Vq, Pi_q):
    """Wt^q(i.omega) = [1 - V^q Pi^q]^-1 V^q - V^q for ONE transfer.

    The bare V is a delta function at tau = 0 and belongs to the static
    exchange, which the QP solve adds separately as Sigma_x - v_xc. Leaving it
    in would double count it and is not visible in Sigma_c alone.

    PER TRANSFER, deliberately. An all-q form would be a third resident
    (nq, nfreq, M, M) tensor alongside the caller's Pi and Wt(tau), each of
    which outgrows memory on a triple- or quadruple-zeta slab. Both
    self-energy routes build it one q at a time and drop the frequency
    representation as soon as it has been transformed.
    """
    eye = np.eye(Vq.shape[0])
    return np.array([np.linalg.solve(eye - Vq @ P, Vq) - Vq for P in Pi_q])


def _pi_at(Pi, q):
    """Pi^q from either a materialized sequence or a per-q callable.

    Accepting a callable is what lets a caller avoid materializing Pi for
    every transfer at once; `qp_energy_thc` passes a closure over
    `polarizability_q_frequency`.
    """
    return Pi(q) if callable(Pi) else Pi[q]


def _screened_and_head(Vq, Pi_q, q, head):
    """(Wt^q, the `share` of transfer q in the q -> 0 head) at every frequency, the share
    None without one or for a transfer it does not use. With one Pi_q has the plane
    wave as its last function."""
    if head is None or head.plane_wave(q) is None:
        return screened_interaction_tilde_q(Vq, Pi_q), None
    Wt = screened_interaction_tilde_q(Vq, Pi_q[:, :-1, :-1])
    return Wt, head.share(q, Pi_q, Vq, Wt)


def self_energy_tau_direct(G, Wt, kplus, k):
    """sum_q G^{k+q} * Wt^q at one k, by the direct q-sum. Reference only."""
    return sum(G[kplus[q, k]] * Wt[q] for q in range(len(Wt)))


class BandMatrix(NamedTuple):
    """Sigma_c between the bands of a k-point, from the same build as the levels it is returned beside.

    at_mu: (4, nk, nmo, nmo), over all bands of all k-points. Row 0 is the Hermitian part 1/2 [Sigma_c(mu) + Sigma_c(mu)^+],
    rows 1 and 2 are the same from two other rules for the step to mu, whose difference from row 0 says how well it is
    known (`fermi_level_rules` for a temperature, `gap_rules` for T = 0), and row 3 is the Hermitian matrix
    d Sigma_c / d omega at mu.
    pairs: (npairs, nfreq), <k n|Sigma_c|k m> of the (k, n, m) asked for, at the frequencies of the levels.
    In `at_mu` a place without an orbital holds zeros over interpolation points and NaN from the poles."""
    at_mu: np.ndarray
    pairs: np.ndarray


def fermi_level_rules(omega):
    """Weights (4, 4) that take the values at mu + i omega_j, omega the four lowest positive Matsubara frequencies, to the rows of
    `BandMatrix.at_mu`: rows 0 to 2 act on the Hermitian parts, row 3 on (Sigma_c - Sigma_c^+) / (2 i).

    Sigma_c(mu - i omega) = Sigma_c(mu + i omega)^+, so the Hermitian part is even in omega. Its value at omega = 0 is that of the
    polynomial in omega^2 through the lowest three frequencies, with 225/192, -25/128 and 9/384, and through two and four for
    comparison. The same weights for every element keep the matrix covariant under any mixing of the bands, which a Pade fit
    for each element does not. On a finite mesh a metal has poles of Sigma_c within pi T of mu, where the value on
    the real axis means nothing; this rule does not resolve them."""
    square, out = np.asarray(omega, dtype=float) ** 2, np.zeros((4, 4))
    for row, m in enumerate((3, 2, 4)):
        for j in range(m):
            others = np.delete(square[:m], j)
            out[row, j] = np.prod(others / (others - square[j]))
    out[3] = out[0] / omega
    return out


def gap_rules(tau_points, lowest, highest):
    """Weights (2, 4, ntau) that take Sigma^<(tau) and Sigma^>(tau) of a system with a gap to the rows of `BandMatrix.at_mu`.

    No pole of Sigma_c lies within `lowest` of mu, so omega = 0 is a point of the cosine transform like any other: row 0. Rows 1 and 2
    come from the polynomials in omega^2 through two and three small frequencies, which differ from it by the errors of the
    transform. With weights that give sum_t w_t exp(-x tau_t) = 2/x, w_t tau_t give 2/x^2: row 3."""
    step = 0.1 * lowest * np.arange(1.0, 4.0)
    C, _ = minimax_transform_weights(COSINE_TW, tau_points, np.concatenate([[0.0], step]), lowest, highest, warn=False)
    square = step ** 2
    rows = [C[0]]
    for m in (2, 3):
        w = [np.prod([square[i] / (square[i] - square[j]) for i in range(m) if i != j]) for j in range(m)]
        rows.append(np.dot(w, C[1:m + 1]))
    even, odd = -0.5 * np.array(rows), 0.5 * C[0] * np.asarray(tau_points)
    return np.array([[*even, odd], [*even, -odd]])


class _BandMatrixSum:
    """Collects a `BandMatrix` point by point in tau. weights (nbranch, 4, ntau): see `BandMatrix.at_mu`."""

    def __init__(self, X, pairs, weights):
        self.X, self.weights = X, weights
        self.k, self.n, self.m = np.asarray(pairs, dtype=int).reshape(-1, 3).T
        self.at_mu = np.zeros((4, len(X), X[0].shape[1], X[0].shape[1]), dtype=np.complex128)
        self.tau = np.zeros((len(weights), weights.shape[2], len(self.k)), dtype=np.complex128)

    def add(self, branch, t, k, SX, own=None):
        """SX: S^k(tau) times all bands at the points; own: what the q -> 0 head adds between each band and itself."""
        M = self.X[k].conj().T @ SX
        if own is not None:
            M[np.diag_indices(len(M))] += own
        self.at_mu[:, k] += self.weights[branch, :, t, None, None] * M
        here = self.k == k
        self.tau[branch, t, here] = M[self.n[here], self.m[here]]


def _by_k(levels):
    """{k: (places in `levels`, states)} of a list of (k, n)."""
    at_k = {}
    for i, (k, n) in enumerate(levels):
        places, states = at_k.setdefault(int(k), ([], []))
        places.append(i)
        states.append(int(n))
    return at_k


def _refuse_no_orbitals(mo_energy, levels, pairs):
    """`refuse_no_orbital` for a list of (k, n) and one of (k, n, m) or None."""
    for k, *states in [*levels, *(pairs or [])]:
        refuse_no_orbital(mo_energy, k, states)


def _times_bands(S, X, Xk, SX):
    """S times all bands X; Xk, SX: some of them and S times those, reused where they are all."""
    return SX if Xk is not None and Xk.shape == X.shape and np.array_equal(Xk, X) else S @ X


def sigma_c_diag_thc(X, V, Pi, mo_energy, mo_occ, kmesh, kn, states,
                     omega_in, omega_out, tau_points, **kw):
    """`sigma_c_minimax_levels` for `states` of the one k-point kn, shape (nstates, nfreq)."""
    return sigma_c_minimax_levels(X, V, Pi, mo_energy, mo_occ, kmesh, [(kn, n) for n in np.atleast_1d(states)],
                                  omega_in, omega_out, tau_points, **kw)


def sigma_c_minimax_levels(X, V, Pi, mo_energy, mo_occ, kmesh, levels,
                           omega_in, omega_out, tau_points, mu=None, ranges=None,
                           kplus=None, use_fft=True, head=None, pairs=None):
    """Sigma_c^{n,k}(i.omega) of `levels`, a list of (k, n), shape (len(levels), nfreq).

    The periodic form of the molecular tau route
    (`GW.imaginary_time.self_energy_matrix_imaginary_time`):

        Wt^q(i.omega) --cos--> Wt^q(i.tau)                      fitted on rW
        Sigma^{<,>}_k(tau)   = (1/Nq) sum_q G^{k+q}(tau) * Wt^q(tau)
        Sigma(i.omega)       = -1/2 [ cos(S^> + S^<) + i sin(S^> - S^<) ]   on rS

    THE TWO RANGES ARE DIFFERENT AND BOTH ARE USED. rW is the
    screening range, which starts BELOW the smallest independent-particle
    transition because collective excitations sit under the gap. rS is the
    self-energy range, and it is much wider because Sigma = -G Wt is a PRODUCT
    whose decay rates are SUMS. Fitting either transform on the other's range
    is a silent accuracy loss, not an error.

    Many levels cost essentially what one costs: the expensive
    object per tau is the (M, M) sum over q, which does not depend on the
    level at all.

    T = 0 ONLY -- a fractional or k-ragged occupation is refused. Use
    `sigma_c_matsubara_thc` for a metal; the half-line grid there is wrong for
    the same three reasons it is wrong for the polarizability.

    head: a `pbc_head.PolarizabilityHead`, whose h(i.omega) is added to Wt between
    each level and itself, G_nn(tau) h(tau); its transfers' Pi then have the plane wave
    as their last function.

    pairs: a list of (k, n, m), which may be empty, asks for the `BandMatrix` as well, from the same build, and
    (sigma, matrix) is returned. The head has no element between two bands: a plane wave of q -> 0 couples each only to itself.
    """
    mo_energy, mo_occ = levels_of_orbitals(X, mo_energy, mo_occ)
    require_integer_occupation(mo_occ, who='sigma_c_minimax_levels')
    _refuse_no_orbitals(mo_energy, levels, pairs)
    mu = chemical_potential(mo_energy, mo_occ) if mu is None else mu
    rW, rS = ranges or self_energy_fit_ranges_k(mo_energy, mo_occ, mu)

    # Wt is built and transformed ONE TRANSFER AT A TIME. Materializing the
    # screened interaction twice over -- Wt(omega) for every q AND Wt(tau) for
    # every q, both alive alongside the caller's Pi -- would be three all-q
    # tensors where the algebra needs one. Per q, the omega
    # representation is consumed by the transform and dropped immediately, so
    # only Wt(tau) survives the loop.
    #
    # ONE all-q tensor is IRREDUCIBLE here, unlike in the RPA: the self-energy
    # is a sum over transfers of products, sum_q G^{k+q} Wt^q, so every tau needs
    # every q at once. A q-outer loop of the kind rpa_ecorr_thc_streaming uses
    # does not exist for this object; the choice is only WHICH representation
    # to keep, and tau is the smaller one when ntau < nfreq.
    Ctw, _ = minimax_transform_weights(COSINE_WT, tau_points, omega_in, *rW,
                                       warn=False)
    Wt_tau = np.empty((len(V), len(tau_points), V[0].shape[0], V[0].shape[0]),
                      dtype=np.complex128)
    h = 0.0
    for q in range(len(V)):
        Wq, part = _screened_and_head(V[q], _pi_at(Pi, q), q, head)   # (nfreq, M, M)
        Wt_tau[q] = np.tensordot(Ctw, Wq, axes=(1, 0))
        if part is not None:
            h += part
        del Wq
    if head is not None:
        h_tau = Ctw @ head.total(h)

    ntau, nq, at_k = len(tau_points), len(V), _by_k(levels)
    sig_l = np.zeros((ntau, len(levels)), dtype=np.complex128)
    sig_g = np.zeros((ntau, len(levels)), dtype=np.complex128)
    Xk = {k: np.ascontiguousarray(X[k][:, states]) for k, (_, states) in at_k.items()}   # (M, nstates)
    matrix = None if pairs is None else _BandMatrixSum(X, pairs, gap_rules(tau_points, *rS))

    for t, tau in enumerate(tau_points):
        # G^< = Go / 2 and G^> = -conj(Gv) / 2: `green_functions_tau` weights
        # its hole and particle sums by f and 2 - f, these by f/2 and 1 - f/2
        Go, Gv = green_functions_tau(X, mo_energy, mo_occ, tau, mu)
        G_l, G_g = 0.5 * Go, -0.5 * Gv.conj()
        Wt_t = np.ascontiguousarray(Wt_tau[:, t])
        own = {}
        if head is not None:
            for k in range(nq) if pairs is not None else at_k:       # the same G of the levels themselves
                go, gv = green_functions_tau([np.eye(len(mo_occ[k]))], mo_energy[k:k + 1], mo_occ[k:k + 1], tau, mu)
                own[k] = 0.5 * np.diag(go[0]) * h_tau[t], -0.5 * np.diag(gv[0]) * h_tau[t]
        for branch, (G, sig) in enumerate(((G_l, sig_l), (G_g, sig_g))):
            S_all = polarizability_tau_all_q_fft(Wt_t, G, kmesh) if use_fft else None
            for k in range(nq) if pairs is not None else at_k:
                S = (S_all[k] if use_fft else self_energy_tau_direct(G, Wt_t, kplus, k)) / nq
                SX = None
                if k in at_k:
                    places, states = at_k[k]
                    SX = S @ Xk[k]
                    sig[t, places] = np.einsum('mp,mp->p', Xk[k].conj(), SX, optimize=True)
                    if head is not None:
                        sig[t, places] += own[k][branch][states]
                if matrix is not None:
                    matrix.add(branch, t, k, _times_bands(S, X[k], Xk.get(k), SX), own[k][branch] if head is not None else None)

    C, _ = minimax_transform_weights(COSINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    S, _ = minimax_transform_weights(SINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    def to_frequency(lesser, greater):
        return -0.5 * ((greater + lesser).T @ C.T + 1j * ((greater - lesser).T @ S.T))

    if matrix is None:
        return to_frequency(sig_l, sig_g)
    return to_frequency(sig_l, sig_g), BandMatrix(matrix.at_mu, to_frequency(*matrix.tau))


# There is no frequency-route reference for Sigma_c here: the imaginary-time
# Sigma_c has an INDEPENDENT oracle in `pbc_self_energy.qp_energy_g0w0`, which
# reaches the same quasiparticle energies by a real-frequency spectral sum over GDF
# integrals (agreement <= 0.8 meV, test_pbc_isdf_gw.py rung 3). A second
# reference sharing this module's conventions would be weaker than that one.


# ---------------------------------------------------------------------------
# Metallic self-energy: fermionic IR (Matsubara) grid
# ---------------------------------------------------------------------------
#
# The T = 0 route above is exact for a gap and guarded for a metal. What a
# metal additionally needs is NOT a change of algebra -- the Green's functions
# are already occupation-weighted -- but a change of grid, and specifically a
# FERMIONIC one, since Sigma and G are fermionic while Pi and Wt are bosonic.
#
# THE OBSTACLE, and the reason this is not a two-line substitution: the two IR
# bases do NOT share tau sampling points, yet Sigma(tau) = -G(tau) Wt(tau) is a
# POINTWISE product. Resolution: take the FERMIONIC tau sampling as the common
# grid and evaluate the BOSONIC basis there via IRBasis.u_at. G is analytic in
# tau so it is simply evaluated at those points; only Wt needs transporting.
#
# ONE DIFFERENCE FROM THE MOLECULAR TEMPLATE, and it matters. There Wt(tau) is
# REAL, so the bosonic fit uses real IR coefficients (IRBasis.fit_matsubara's
# default, which stacks real and imaginary parts to dodge a rank deficiency).
# Periodically Wt^q is complex Hermitian at every q != 0, so its tau-dependence
# is genuinely complex and the fit needs COMPLEX coefficients (real=False) over
# a two-sided sampling set. Using the real path here would silently discard the
# imaginary part.
#
# No cosine/sine parity split appears here: unlike the minimax route, the
# fermionic IR basis represents a complex Sigma(i.omega_n) directly through its
# own uhat.


def self_energy_range_k(mo_energy, mo_occ, screening_max, mu=None):
    """Periodic adapter for `matsubara.self_energy_range`.

    The identity -- max|eps - mu| + screening_max, because Sigma = -G Wt is a
    PRODUCT whose poles sit at eps_m +/- omega_s -- lives there and only there.
    All this adds is deriving mu from the OCCUPATIONS rather than an integer
    split, which is what makes it usable for a metal.

    Used UNPADDED for the IR Lambda = beta * omega_max. That is deliberately
    different from `self_energy_fit_ranges_k`, whose 0.3x/3.0x are padding for
    a Remez least-squares fit: sizing a continuation and sizing a fit range are
    different questions that happen to share this core.
    """
    mu = chemical_potential(mo_energy, mo_occ) if mu is None else mu
    return self_energy_range(only_levels(mo_energy), mu, screening_max)


def sigma_c_matsubara_thc(X, V, Pi_bosonic, mo_energy, mo_occ, kmesh, beta,
                          omega_max, kn, states, **kw):
    """`sigma_c_matsubara_levels` for `states` of the one k-point kn."""
    return sigma_c_matsubara_levels(X, V, Pi_bosonic, mo_energy, mo_occ, kmesh, beta, omega_max,
                                    [(kn, n) for n in np.atleast_1d(states)], **kw)


def bosonic_to_tau(basis, n, u, W, beta):
    """(W(tau), relative residual of the fit) of W (len(n), M, M) at the bosonic frequencies n of an `IRBasis`, u (ntau, L) its functions at the
    times.

    (2/beta) is the INVERSE dtau/dx Jacobian, and fit_matsubara does not
    carry it: uhat_l integrates over the dimensionless x in [-1, 1], not
    over tau in [0, beta]. Omitting it makes Wt(tau) -- and so Sigma --
    too large by exactly beta/2, which is a clean constant and therefore
    looks like a convention rather than a bug: measured ratio 199.97
    against the T = 0 route at beta = 400. It is the same Jacobian
    TimeFrequencyGrid.ir applies as `cosft_tw / jac`, and the mirror of
    the (0.5 * beta) in `tau_to_fermionic`."""
    flat = W.reshape(len(n), -1)
    c = (2.0 / beta) * basis.fit_matsubara(n, flat, real=False)
    back = (0.5 * beta) * basis.evaluate_matsubara(c.T, n).T
    off = float(np.abs(back - flat).max() / max(np.abs(flat).max(), 1e-300))
    return (u @ c).reshape((len(u),) + W.shape[1:]), off


def tau_to_fermionic(basis, x, n, values, beta):
    """(m, len(n)) at the fermionic frequencies n from `values` (ntau, m) at the times x of an `IRBasis`. No parity split: uhat carries a
    complex self-energy."""
    return (0.5 * beta) * (values.T @ np.linalg.pinv(basis.u_at(x)) @ basis.uhat(n))


def sigma_c_matsubara_levels(X, V, Pi_bosonic, mo_energy, mo_occ, kmesh, beta,
                             omega_max, levels, mu=None, eps_ir=IR_EPS,
                             use_fft=True, kplus=None, return_diagnostics=False,
                             head=None, pairs=None, zero=None):
    """Sigma_c^{n,k}(i.omega_n) of `levels`, a list of (k, n), on a FERMIONIC
    Matsubara grid. Metals included.

    The lattice transform gives Sigma at every k-point at once, so levels at many
    k-points cost little more than at one: projecting on all levels of all k-points
    takes as many operations per time as building G, nk npts^2 nmo.

    `Pi_bosonic[q]` must already be evaluated at the BOSONIC sampling
    frequencies this routine derives -- use `bosonic_sampling(beta, omega_max)`
    to get them, so the two cannot drift apart.

    The occupations must be the Fermi function of `beta` and `mu`
    (`require_fermi_occupation`).

    head: that of `sigma_c_minimax_levels`, for an insulator.

    zero: a `pbc_slab_metal.ZeroTransfer`, for a metal slab. The screened less the bare interaction at q = 0 is then its
    `correction`, a matrix between the points like that of any other transfer, so the elements between two bands have it as well. It needs
    the response at some of the other transfers, whose Pi then have the plane wave as their last function, and comes last.

    Returns (sigma, omega_fermionic) with sigma of shape (len(levels), nfreq) and
    omega SIGNED. pairs: a list of (k, n, m), which may be empty, asks for the
    `BandMatrix` as well, from the same build, as the third.
    """
    mo_energy, mo_occ = levels_of_orbitals(X, mo_energy, mo_occ)
    mu = chemical_potential(mo_energy, mo_occ) if mu is None else mu
    require_fermi_occupation(mo_energy, mo_occ, beta, mu)
    _refuse_no_orbitals(mo_energy, levels, pairs)
    bF = IRBasis(beta * omega_max, eps=eps_ir, statistics='fermion')
    bB = IRBasis(beta * omega_max, eps=eps_ir, statistics='boson')
    xF = bF.default_tau_sampling()
    tau = 0.5 * beta * (xF + 1.0)                       # the COMMON tau grid
    nB = bB.default_matsubara_sampling(positive_only=False)
    nF = bF.default_matsubara_sampling(positive_only=False)
    # SIGNED, deliberately: Sigma(-i w) = Sigma(i w)^* so the two branches are
    # different data, and the QP solve samples the branch its state sits on
    # (occupied below the gap, virtual above). Returning |w| would collapse
    # them into duplicated points and quietly fit Pade to the wrong half.
    wF = matsubara_frequencies(nF, beta, 'fermion')

    # Wt: bosonic Matsubara -> IR coefficients -> the FERMIONIC tau points.
    # real=False because Wt^q is complex Hermitian for q != 0 (see module note).
    U_bos = bB.u_at(xF).T                                # (ntau, L_B)
    nq, M = len(V), V[0].shape[0]
    Wt_tau = np.empty((nq, len(tau), M, M), dtype=np.complex128)
    resid, h, small = 0.0, 0.0, {}
    for q in range(nq) if zero is None else (*range(1, nq), 0):
        # ONE transfer at a time, and Pi_bosonic may be a callable so the
        # caller need not hold it for every q either. Building Wt(i.omega) for
        # all q first would put a third (nq, nfreq, M, M) tensor alongside Pi
        # and Wt(tau).
        Pi_q, part = _pi_at(Pi_bosonic, q), None
        if zero is None:
            Wq, part = _screened_and_head(V[q], Pi_q, q, head)
        elif q == 0:
            Wq = zero.correction(Pi_q, np.abs(matsubara_frequencies(nB, beta, 'boson')), small)
        else:
            Wq, change = _screened_and_head(V[q], Pi_q, q, zero)
            if change is not None:
                small[q] = change
        if part is not None:
            h += part
        Wt_tau[q], off = bosonic_to_tau(bB, nB, U_bos, Wq, beta)
        resid = max(resid, off)
    if head is not None:
        h_tau = (U_bos @ ((2.0 / beta) * bB.fit_matsubara(nB, head.total(h)[:, None].astype(complex), real=False)))[:, 0]

    at_k = _by_k(levels)
    Xk = {k: np.ascontiguousarray(X[k][:, states]) for k, (_, states) in at_k.items()}
    sig_tau = np.empty((len(tau), len(levels)), dtype=np.complex128)
    matrix = None
    if pairs is not None:
        lowest = np.arange(4)
        to_iw = 0.5 * beta * (bF.uhat(lowest).T @ np.linalg.pinv(bF.u_at(xF)).T)          # (4, ntau)
        rules = fermi_level_rules(matsubara_frequencies(lowest, beta, 'fermion'))
        # Sigma(tau) = -G Wt is Hermitian: the Hermitian part of its transform is that with the real part of the weights
        matrix = _BandMatrixSum(X, pairs, -np.concatenate([rules[:3] @ to_iw.real, rules[3:] @ to_iw.imag])[None])
    for t, tt in enumerate(tau):
        G = green_function_tau_matsubara(X, mo_energy, mo_occ, tt, beta, mu)
        Wt_t = np.ascontiguousarray(Wt_tau[:, t])
        S_all = polarizability_tau_all_q_fft(Wt_t, G, kmesh) if use_fft else None
        for k in range(nq) if pairs is not None else at_k:
            S = (S_all[k] if use_fft else self_energy_tau_direct(G, Wt_t, kplus, k)) / nq
            SX = own = None
            if head is not None:
                own = np.diag(green_function_tau_matsubara([np.eye(len(mo_occ[k]))], mo_energy[k:k + 1], mo_occ[k:k + 1], tt,
                                                           beta, mu)[0]) * h_tau[t]
            if k in at_k:
                places, states = at_k[k]
                SX = S @ Xk[k]
                sig_tau[t, places] = np.einsum('mp,mp->p', Xk[k].conj(), SX, optimize=True)
                if head is not None:
                    sig_tau[t, places] += own[states]
            if matrix is not None:
                matrix.add(0, t, k, _times_bands(S, X[k], Xk.get(k), SX), own)
    sig_tau = -sig_tau                                   # Sigma(tau) = -G Wt

    def to_frequency(values):
        return tau_to_fermionic(bF, xF, nF, values, beta)

    out = (to_frequency(sig_tau), wF)
    if matrix is not None:
        out += (BandMatrix(matrix.at_mu, -to_frequency(matrix.tau[0])),)
    if return_diagnostics:
        return *out, {'ntau': len(tau), 'L_bos': bB.size, 'L_ferm': bF.size,
                           'wt_fit_residual': resid,
                           'cond_bos': bB.condition_number(nB, real=False)}
    return out


def fermi_surface_polarizability_q(X, mo_energy, mo_occ, kplus, q, beta, plane_wave=None, **kw):
    """What `polarizability_q_frequency` lacks at zero frequency for the screened interaction of
    a metal at the temperature 1/beta, shape (npts, npts): `pbc_occupations.static_screening_pairs`.
    plane_wave: as there, one function more."""
    mo_energy, mo_occ = levels_of_orbitals(X, mo_energy, mo_occ)
    transitions = partial(transition_pairs, mo_energy, mo_occ, **kw)
    out = np.zeros((X[0].shape[0] + (plane_wave is not None),) * 2, dtype=np.complex128)
    for k in range(len(X)):
        m, n, change = static_screening_pairs(mo_energy, mo_occ, k, kplus[q, k], 1.0 / beta, transitions)
        B = X[k][:, m].conj() * X[kplus[q, k]][:, n]
        if plane_wave is not None:
            B = np.vstack([B, plane_wave[k][m, n]])
        out -= B.conj() @ (change * B).T / len(X)
    return out


def matsubara_polarizability(X, mo_energy, mo_occ, kplus, beta, omega_max, plane_wave=None, metal=None, **kw):
    """Pi(q), the function that `sigma_c_matsubara_levels` takes: Pi^q at the bosonic
    frequencies of beta and omega_max, with the static term of a metal's equally
    filled pairs; with `plane_wave`, a function of q, the row of the q -> 0 head, of an
    insulator unless `metal`, which has no such pairs.

    A function, not a list: Pi of every transfer is nq * nfreq * M^2, the single
    largest object in the route. Each q is visited once, so nothing is computed
    twice."""
    nu = bosonic_sampling(beta, omega_max)
    metal = plane_wave is None if metal is None else metal

    def Pi(q):
        row = None if plane_wave is None else plane_wave(q)
        out = polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, nu, plane_wave=row, **kw)
        if metal:
            out[nu == 0.0] += fermi_surface_polarizability_q(X, mo_energy, mo_occ, kplus, q, beta, plane_wave=row, **kw)
        return out

    return Pi


def bosonic_sampling(beta, omega_max, eps_ir=IR_EPS):
    """The bosonic Matsubara frequencies `sigma_c_matsubara_thc` will expect.

    Exposed so Pi is built on exactly these points; deriving them twice from
    the same beta/omega_max is how the two silently drift apart.
    """
    bB = IRBasis(beta * omega_max, eps=eps_ir, statistics='boson')
    nB = bB.default_matsubara_sampling(positive_only=False)
    return np.abs(matsubara_frequencies(nB, beta, 'boson'))


def minimax_points_for_gw_k(mo_energy, mo_occ, mu=None,
                            target=DEFAULT_TAU_TARGET, npoints_max=34,
                            threshold=None):
    """Smallest minimax tau grid that resolves every range this route integrates.

    The periodic counterpart of `GW.imaginary_time.minimax_points_for_gw`, and
    the same argument: ONE ntau serves three fits over three ranges and the
    WIDEST binds --

        Pi(i.tau)    -> Pi(i.omega)     [e_min, e_max]   the bare transition window
        Wt(i.omega)  -> Wt(i.tau)       rW               widened below the gap
        Sigma(i.tau) -> Sigma(i.omega)  rS               widest: Sigma = -G Wt is a
                                                         PRODUCT, so its decay
                                                         rates are SUMS

    -- so a fixed ntau is wrong at one end of any size series, and the
    periodic case is the one that can least afford it: it needs MORE points than the molecular tolerance
    suggests, because rS is wider (measured 1.6x on diamond). Do not carry a
    molecular ntau across.

    The transition window is taken over the OCCUPATION-WEIGHTED pair set, so
    this is defined for a metal in the same terms as everything else here.

    Returns (npoints, worst_error). `target` is not guaranteed: if nothing
    tabulated reaches it the best available is returned with the accuracy
    actually obtained, and the caller is expected to look.
    """
    # No mean field in scope here, so no sigma to invert: this takes mu as
    # given, and `qp_energy_thc` passes the root-found one down.
    mu = chemical_potential(mo_energy, mo_occ) if mu is None else mu
    rW, rS = self_energy_fit_ranges_k(mo_energy, mo_occ, mu)
    kw = {} if threshold is None else {'threshold': threshold}
    e_min, e_max = transition_window(mo_energy, mo_occ, **kw)
    ratios = (e_max / e_min, rW[1] / rW[0], rS[1] / rS[0])

    return minimax_points_for_ranges(ratios, target=target,
                                     npoints_max=npoints_max)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


class MinimaxGridShort(RuntimeWarning):
    """No tabulated minimax grid reaches the asked tau-fit accuracy."""


class ContinuationUncertain(RuntimeWarning):
    """Quasiparticle energies that depend on which imaginary frequencies are continued to the real axis."""


def continuation_spread(z, sigma, level, energy):
    """How far a quasiparticle energy hangs on the continuation (Ha): the largest difference between `energy`, the root of
    the fit through all points (z, sigma), and the roots of two more fits, on the even and on the odd frequencies.
    level(z, sigma): the root for a set of points. Infinite where a half has no points, cannot be fitted, or its fit has
    no root: then there is nothing to compare with.

    All three are compared, since the two halves can agree with each other and not with the whole. A sign of the
    error and no bound on it: an error of sigma itself that all points share is not seen, and close to the Fermi level
    of a metal the energy can be off by some times the spread."""
    order = np.argsort(np.abs(np.imag(z)))
    found = [energy]

    def halves():
        for half in (order[::2], order[1::2]):
            try:
                found.append(level(z[half], sigma[half]) if len(half) else np.nan)
            except FloatingPointError:                   # `greedy_pade_order`: no further node can be added
                found.append(np.nan)

    with warnings.catch_warnings():                      # what is said of a half is dropped, and in a context of
        warnings.simplefilter('ignore')                  # its own it reaches no list of flags
        contextvars.Context().run(halves)
    return float(np.ptp(found)) if np.isfinite(found).all() else np.inf


def warn_of_continuation(levels, spreads, stacklevel=2):
    """{(k, n): spread} of the levels whose `continuation_spread` exceeds PBC_QP_CONTINUATION_SPREAD, named with it in
    one flag 'pbc_qp_continuation'."""
    open_ = {level: spread for level, spread in zip(levels, spreads) if spread > PBC_QP_CONTINUATION_SPREAD}
    if open_:
        named = '; '.join(f'level {n} at k-point {k}: ' + (f'{spread * HARTREE_TO_EV:.2f} eV' if np.isfinite(spread) else
                                                           'no root from a fit on half of the frequencies') for (k, n), spread in open_.items())
        flag('pbc_qp_continuation',
             'the self-energy is continued from the imaginary axis, and fits on all frequencies, on the even and on the odd '
             f'ones give quasiparticle energies that differ by more than {PBC_QP_CONTINUATION_SPREAD * HARTREE_TO_EV:.2f} eV, '
             f'or could not be compared. {named}. The energies returned are those of all frequencies; the poles of `pbc_self_energy.qp_energy_g0w0` '
             'need no continuation.', ContinuationUncertain, stacklevel=stacklevel + 1)
    return open_


class SecondRoot(RuntimeWarning):
    """Quasiparticle equations with a second solution that nearly was the one taken."""


def _strength(z):
    """How well a pole strength fits a quasiparticle: Z itself up to 1, 1/Z above, and 0 for a negative one. On a continuation the
    root of a quasiparticle can come out above 1, where the search refuses it or takes it last (`SampledEquation.z_max`)."""
    return min(z, 1.0 / z) if z > 0.0 else 0.0


def _nearly_taken(z, other, z_max):
    """Whether a small change of one pole strength makes the search take the root of `other` in place of that of z.

    `select_qp_root` is asked, the rule of the search itself: with both as they are, and with either of them larger or smaller by
    PBC_QP_SECOND_ROOT_MARGIN. So the changes at Z = 0.5, at 1 and at the bound z_max count as well as two weights that cross. Asked
    again without a bound, for a root that was refused for its Z. For a self-energy of positive weights the Z of all roots add up to 1,
    and beside one that close to 1 none is left above the margin."""
    d = PBC_QP_SECOND_ROOT_MARGIN
    pairs = [(z, other), (z + d, other), (z - d, other), (z, other + d), (z, other - d)]
    return any(select_qp_root((0, 1), pair, z_max=bound) == 1 for pair in pairs for bound in (z_max, np.inf))


def second_roots(source, bare, taken, halves):
    """[(root, Z)], the strongest first, of the other roots of the equation `source` about the level `bare` that a small change of
    the self-energy can put in the place of `taken` (`QPRoot`). Nothing is chosen here.

    A root is one of them for either of two reasons.
    The search takes it, by its own rule, once one of the two pole strengths changes a little (`_nearly_taken`), or would take it as they
    are: one refused for a Z above the bound, or one in a window that the search did not reach.
    Or a fit on half of the frequencies takes it. halves: the roots that these fits take (`continuation_spread`). This finds what
    the pole strengths do not show: a root of Z = 0.87 beside one of 0.35 that is taken as soon as the first comes out above the bound.
    The root of such a fit is taken for the root of `source` nearest to it, if it lies closer to that one than half
    the way from there to `taken`. One farther off is no root of `source` and names none: the spread of the continuation shows it.

    All windows of the search are scanned, since it ends in the narrowest one that holds a quasiparticle. Roots closer to
    the one taken than PBC_QP_CONTINUATION_SPREAD are left out, and those no stronger than the margin. Not seen: two roots
    between neighbouring points of the scan, and a root that only another self-energy has."""
    if not np.isfinite(taken.w):
        return []
    others = []
    for window in source.windows(bare):
        for bracket in source.brackets(*window)[0]:
            others += [(x, z) for x, z in source.solve(bracket)
                       if _strength(z) > PBC_QP_SECOND_ROOT_MARGIN and abs(x - taken.w) > PBC_QP_CONTINUATION_SPREAD
                       and all(abs(x - y) > QP_SCAN_ROOT_SAME * source.tol for y, _ in others)]
    by_a_half = set()
    for half in halves:
        if np.isfinite(half) and others:
            x = min((x for x, _ in others), key=lambda x: abs(x - half))
            by_a_half |= {x} if abs(x - half) < 0.5 * abs(x - taken.w) else set()
    z_max = getattr(source, 'z_max', 1.0)
    return sorted(((x, z) for x, z in others if x in by_a_half or _nearly_taken(taken.z, z, z_max)),
                  key=lambda root: -_strength(root[1]))


def warn_of_second_roots(levels, energies, weights, seconds, distance, stacklevel=2):
    """{(k, n): [(E - mu, Z), ...]} of the levels that have `second_roots`, named in one flag 'pbc_qp_second_root', those nearest to the
    Fermi level first and at most PBC_QP_SECOND_ROOT_NAMED of them. energies: E - mu of the roots taken; weights: their Z;
    seconds: the other roots on the same scale; distance: that of the levels of the mean field from its Fermi level (Ha)."""
    order = [int(i) for i in np.argsort(np.round(np.abs(distance), 6), kind='stable') if seconds[i]]
    if order:
        named = '; '.join(f'level {levels[i][1]} at k-point {levels[i][0]}: {energies[i] * HARTREE_TO_EV:.2f} eV (Z {weights[i]:.2f}) is taken, beside '
                          + ' and '.join(f'{x * HARTREE_TO_EV:.2f} eV (Z {z:.2f})' for x, z in seconds[i])
                          for i in order[:PBC_QP_SECOND_ROOT_NAMED])
        more = len(order) - PBC_QP_SECOND_ROOT_NAMED
        flag('pbc_qp_second_root',
             f'the quasiparticle equation of {len(order)} of {len(levels)} levels has a second solution that a small change of the self-energy '
             f'can put in the place of the one taken. Energies from the Fermi level, the nearest levels first: {named}'
             f'{f"; and {more} more, all in `second_roots` of the result" if more > 0 else ""}. Such a level can move by the '
             'whole distance with the mesh, the basis, the geometry or rounding; its spread of the continuation is no bound on that.',
             SecondRoot, stacklevel=stacklevel + 1)
    return {levels[i]: seconds[i] for i in order}


def check_head_of_g0w0(mf, head, exxdiv, coulG_fn):
    """Refuses the q -> 0 head beside an exchange of the convention `exxdiv` or a kernel it does not go with, and says what is
    missing without it."""
    kpts = np.asarray(mf.kpts)
    if not head:
        warn_of_missing_head('pbc_gw_no_head', mf.cell, kpts, coulG_fn, GW_WITHOUT_HEAD)
    elif is_slab(mf.cell):
        refuse_slab_head(mf.cell, kpts, mf, coulG_fn, exxdiv)
    else:
        refuse_head(mf, exxdiv, own_kernel=coulG_fn is not None)


class MinimaxSettings(NamedTuple):
    """The grids of the T = 0 route, as `qp_energy_thc` takes them: points in time, imaginary frequencies of the screening and of the
    self-energy, and the accuracy asked of an automatic number of points in time."""
    ntau: int | str = 'auto'
    nw_screening: int = 64
    nw_sigma: int = 16
    tau_target: float = DEFAULT_TAU_TARGET

    @classmethod
    def taken_from(cls, options):
        """(the settings among the dict `options`, the other options)."""
        own = {key: options[key] for key in cls._fields if key in options}
        return cls(**own), {key: value for key, value in options.items() if key not in own}


def zero_temperature_sigma(X, V, mo_energy, mo_occ, kmesh, kplus, levels, mu, flags, grid, term=None, pairs=None, **kw):
    """(Sigma_c, w, info): Sigma_c of `levels`, a list of (k, n), at mu + i w on the minimax grid, w of both signs, from one
    build for all of them; with `pairs` the `BandMatrix` of the same build comes third, before info, the settings used.

    grid: a `MinimaxSettings`. term: the q -> 0 head (`PolarizabilityHead`). flags: the dict that takes what is flagged; kw: the threshold of the pairs of
    levels. 'auto' takes ntau from the three ranges this route integrates, and the accuracy it reaches is checked."""
    ntau, nw_screening, nw_sigma, tau_target = grid
    rW, rS = self_energy_fit_ranges_k(mo_energy, mo_occ, mu)
    tau_err = None
    if isinstance(ntau, str) and ntau.lower() == 'auto':
        ntau, tau_err = minimax_points_for_gw_k(mo_energy, mo_occ, mu=mu, target=tau_target, **kw)
        if not np.isfinite(tau_err) or tau_err > tau_target:
            # a numerical shortfall of the tabulated grids, not an input:
            # the largest grid runs, warned and flagged
            flag('minimax_tau_target_missed',
                 f"no tabulated minimax grid up to {ntau} points resolves "
                 f"this system's ranges to {tau_target:g} (best "
                 f"{tau_err:g}); the {ntau}-point grid is used. The binding "
                 f"ratio is the SELF-ENERGY's rS = {rS[0]:.4g}..{rS[1]:.4g} "
                 f"(R = {rS[1] / rS[0]:.1f}), not the screening range; "
                 f"narrow the window to reach the target.",
                 MinimaxGridShort, stacklevel=3)
            flags['minimax_tau_target_missed'] = float(tau_err)
    omega_in, weights = gauss_legendre_grid(nw_screening, w0=gap_scaled_w0(gap=rW[0]))
    warn_if_grid_misses_window(omega_in, weights, *transition_window(mo_energy, mo_occ, **kw), flags)

    def Pi(q):
        """Pi^q on demand, for the reason `matsubara_polarizability` gives."""
        return polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, omega_in,
                                          plane_wave=None if term is None else term.plane_wave(q), **kw)

    nodes = gauss_legendre_grid(nw_sigma, w0=gap_scaled_w0(gap=rW[0]))[0]
    w = np.concatenate([-nodes, nodes])
    out = sigma_c_minimax_levels(X, V, Pi, mo_energy, mo_occ, kmesh, levels, omega_in, w, 0.5 * minimax_time_grid(ntau, *rS)[0],
                                 mu=mu, ranges=(rW, rS), head=term, pairs=pairs)
    out = (out, w) if pairs is None else (out[0], w, out[1])
    return *out, dict(ntau=ntau, nw_screening=nw_screening, tau_fit_error=tau_err)


def _level_with_signed_weights(eps, n, static, z_fit, sigma):
    """`solve_qp_from_imaginary_axis` for a metal and for a self-energy with the q -> 0 head, whose
    poles of negative residue can lift the weight of a quasiparticle above 1: such a
    root is kept before any satellite, up to PBC_QP_Z_MAX."""
    fit = PadeFit(z_fit, sigma)

    def residual(w):
        return w - eps[n] - static - fit(np.array([w], dtype=complex))[0].real

    return find_qp_root(SampledEquation(residual, z_max=PBC_QP_Z_MAX), eps[n], label=f'level {n}').w


def qp_energy_thc(cell, mf, npoints=None, states=None, kn=0, ntau='auto',
                  nw_screening=64, nw_sigma=16, mesh=None, coulG_fn=None,
                  beta=None, mu=None, exchange_minus_vxc=None, exxdiv=None,
                  threshold=None, ke_cutoff=None,
                  alpha=None, tau_target=DEFAULT_TAU_TARGET,
                  return_diagnostics=False, head=False, numerics=None):
    """G0W0 quasiparticle energies through THC, from a converged KRHF/KRKS.

    The one entry point for the whole chain -- factorization, polarizability,
    screened interaction, self-energy, continuation. It exists because the
    conventions between those steps are NOT obvious and would otherwise be
    written out by hand at every call site:

      * the tau grid is `0.5 * minimax_time_grid(ntau, *rS)`, and it is rS --
        the SELF-ENERGY range -- not rW. Fitting on rW is a silent
        accuracy loss rather than an error;
      * the screening transform is fitted on rW while the self-energy
        transform is fitted on rS, and `sigma_c_diag_thc` needs both;
      * Pi must be evaluated at exactly the frequencies the Sigma build will
        assume -- on the T = 0 route a Gauss-Legendre set seeded from rW, on
        the metallic route the BOSONIC sampling of `bosonic_sampling`;
      * the metallic continuation samples only the Matsubara branch its state
        sits on (occupied below mu, virtual above); feeding it both halves
        fits Pade across a discontinuity.

    TWO ROUTES, dispatched on `beta`, because they are different GRIDS and not
    different algebra:

      beta=None -- T = 0 minimax. Refuses fractional or k-ragged occupations.
      beta set  -- fermionic IR Matsubara. Metals. Get beta from
                   `matsubara.beta_from_mf` for a Fermi-smeared mean field.

    `states` defaults to `frontier_states` at k-point `kn`: HOMO and LUMO of that
    k-point with a gap. For a metal they are the levels below and above mu at
    `kn`, or one state where all levels lie on one side, and their
    difference is no gap: name the states wanted. diagnostics['states'] lists the
    states solved for. Returns quasiparticle energies in HARTREE, shape
    (nstates,), or (energies, diagnostics) when `return_diagnostics`.

    NOTE the QP equation is solved for its root (the largest pole strength,
    `Solvers.qp_equation.solve_qp_equation_pole_strength`), never linearised,
    and must stay that way for a metal: a linearised solver returned Z = 0.45
    and Z = -0.18 on bulk Al. For a metal (`pbc_occupations.is_metal`) and with head=True a
    root of pole strength up to PBC_QP_Z_MAX is kept before any satellite, as in
    `pbc_quasiparticle_mu.quasiparticle_levels`; with a gap and no head the bound is 1.

    head=True adds the q -> 0 term of the screened interaction
    (`pbc_head.PolarizabilityHead`), for a three-dimensional insulator on a mesh of
    more than one k-point, by either route, or a slab (below). The exchange then needs exxdiv='ewald', and
    so does a mean field with exact exchange (`pbc_head.refuse_head`). The fit of the
    head takes pbc_scgw.head_shells of `numerics`; its static eps^-1(q -> 0), averaged
    over the directions, is diagnostics['eps_inverse'], and a mesh so coarse that it
    leaves (0, 1) is refused. Without it the correlation has no
    q -> 0 term in three dimensions, and with exxdiv=None neither has the exchange;
    the flag 'pbc_gw_no_head' says what that does to the levels.

    For a slab with a gap head=True goes with coulG_fn=pbc_slab_limit.make_coulG_slab(cell,
    kmesh), which holds the head of the bare interaction in both exchange and correlation,
    in the place of exxdiv. The term is then the screening of that head
    (`pbc_slab_limit.SlabHeadLimit`), and 'eps_inverse' the screened over the bare one.
    Without head=True the correlation of a slab lacks it, and 'pbc_gw_no_head' says so.

    The filling of the mean field and, without `beta`, the reach of the frequency
    grid are checked as in the RPA drivers (`pbc_rpa.check_reference_filling`,
    `warn_if_grid_misses_window`); what they flag is in
    diagnostics['numerical_flags'].

    Every energy hangs on a continuation from the imaginary axis. diagnostics[
    'continuation_spread'] says by how much, one number per state (Ha,
    `continuation_spread`), and the flag 'pbc_qp_continuation' names the states
    where it exceeds PBC_QP_CONTINUATION_SPREAD.

    `coulG_fn` is the Coulomb kernel of the exchange and of the correlation, its
    value at q + G = 0 included; it does not go with `exxdiv`. A slab needs one.
    `exxdiv` is the convention of the Sigma_x made here; `exchange_minus_vxc`
    replaces it: x[kn, states] of `get_exchange_minus_vxc`, plus any other static
    term. Where the levels of `mf` hold exact exchange in another convention, the
    quasiparticle equation is solved in that of the levels, on which the poles of
    Sigma_c sit, and the root moves by the difference
    (`pbc_self_energy.ExchangeCorrection`).
    """
    refuse_two_heads(coulG_fn, exxdiv)
    mf = without_placeholders(mf)
    if exchange_minus_vxc is not None:
        if exxdiv is not None:
            raise ValueError(f'exxdiv={exxdiv!r} is for the exchange that this function makes; exchange_minus_vxc has its own '
                             'already.')
        exchange_minus_vxc = as_exchange_correction(exchange_minus_vxc, mf)
    kpts = np.asarray(mf.kpts)
    held = exxdiv if exchange_minus_vxc is None else exchange_minus_vxc.exxdiv
    check_head_of_g0w0(mf, head, 'slab' if exchange_minus_vxc is None and is_slab(cell) else held, coulG_fn)
    mo = [np.asarray(c) for c in mf.mo_coeff]
    mo_energy = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    flags = {}
    check_reference_filling(mo_energy, mo_occ, cell, kpts, flags)
    # the occupied count AT kn, by half filling: it differs between the k-points
    # of a metal, and a tail of the smearing in the LUMO does not count
    nocc = int((mo_occ[kn] > 1.0).sum())
    kmesh = kmesh_from_kpts(cell, kpts)
    kplus = get_momentum_transfer_map(cell, kpts)
    kw = {} if threshold is None else {'threshold': threshold}
    term = None
    if head:
        term = polarizability_head(cell, kpts, mo, mo_occ, kplus, numerics_or_default(numerics).pbc_scgw.head_shells)

    if states is None:
        states = frontier_states(only_levels(mo_energy[kn], mo_occ[kn])[1])
    states = [int(n) for n in np.atleast_1d(states)]
    refuse_no_orbital(mo_energy, kn, states)

    if mu is None:
        # A smeared mean field carries what is needed to SOLVE for mu, and
        # chemical_potential's heuristic drifts ~100 meV once states are
        # genuinely partially occupied -- which propagates, since mu sets the
        # self-energy range and the range selects ntau. See
        # pbc_occupations.fermi_level for the measurements, including why
        # mf.get_fermi() is not this quantity. Occupations that do not belong to
        # beta are refused here, before the factorization.
        mu = chemical_potential_from_mf(mf, beta)
    elif beta is not None:
        require_fermi_occupation(mo_energy, mo_occ, beta, mu)
    signed = head or beta is not None and is_metal(mo_energy, mo_occ, mu, 1.0 / beta)
    solve = _level_with_signed_weights if signed else solve_qp_from_imaginary_axis

    X, V, info = build_isdf_kpts(cell, mo, kpts, npoints, mesh=mesh,
                                 coulG_fn=coulG_fn, ke_cutoff=ke_cutoff,
                                 alpha=alpha)
    eps_inverse = None
    if head:
        eps_inverse = term.inverse_at_zero(lambda q: polarizability_q_frequency(
            X, mo_energy, mo_occ, kplus, q, [0.0], plane_wave=term.plane_wave(q), **kw), V)
    rW, rS = self_energy_fit_ranges_k(mo_energy, mo_occ, mu)

    if exchange_minus_vxc is None:
        exchange_minus_vxc = get_exchange_minus_vxc(mf, exxdiv=exxdiv, coulG_fn=coulG_fn, mesh=info['mesh'], kn=kn,
                                                    states=states)[kn, states]
    xmv, shift = (np.atleast_1d(x).astype(float) for x in (exchange_minus_vxc.value, exchange_minus_vxc.shift))
    if len(xmv) != len(states) or len(shift) != len(states):
        raise ValueError(f"exchange_minus_vxc has {len(xmv)} entries for "
                         f"{len(states)} states.")

    diag = {'npoints': len(info['points']), 'alpha': info['alpha'], 'states': states,
            'mu': mu, 'rW': rW, 'rS': rS, 'eps_inverse': eps_inverse,
            'kmesh': kmesh, 'route': 'matsubara' if beta is not None else 'minimax'}
    qp, spreads = [], []

    def continued(n, x, move, z, sigma):
        def level(z, sigma):
            return solve(mo_energy[kn], n, x - move, z, sigma)

        energy = level(z, sigma)
        spreads.append(continuation_spread(z, sigma, level, energy))
        qp.append(energy + move)

    if beta is None:
        sigma, w, grid = zero_temperature_sigma(X, V, mo_energy, mo_occ, kmesh, kplus, [(kn, n) for n in states], mu, flags,
                                                MinimaxSettings(ntau, nw_screening, nw_sigma, tau_target), term=term, **kw)
        diag.update(grid)
        for n, x, move, values in zip(states, xmv, shift, sigma):
            side = (w < 0.0) if n < nocc else (w > 0.0)
            continued(n, x, move, mu + 1j * w[side], values[side])
    else:
        omega_max = self_energy_range_k(mo_energy, mo_occ, rW[1], mu)
        Pi = matsubara_polarizability(X, mo_energy, mo_occ, kplus, beta, omega_max,
                                      plane_wave=None if term is None else term.plane_wave, **kw)
        sig, wF, sdiag = sigma_c_matsubara_thc(X, V, Pi, mo_energy, mo_occ,
                                               kmesh, beta, omega_max, kn,
                                               states, mu=mu,
                                               return_diagnostics=True, head=term)
        diag.update(beta=beta, omega_max=omega_max, **sdiag)
        for i, (n, x, move) in enumerate(zip(states, xmv, shift)):
            # One branch only -- see the docstring. Sigma(-i w) = Sigma(i w)^*,
            # so the two halves are different data, not redundant samples. The
            # branch is the side of mu the level sits on: a count of occupied
            # states puts a smeared level above mu on the occupied side.
            sign = -1.0 if mo_energy[kn][n] < mu else 1.0
            keep = np.where(np.sign(wF) == sign)[0]
            continued(n, x, move, mu + 1j * wF[keep], sig[i][keep])

    qp = np.asarray(qp, dtype=float)
    diag['continuation_spread'] = np.array(spreads)
    named = warn_of_continuation([(kn, n) for n in states], spreads)
    if named:
        flags['pbc_qp_continuation'] = named
    if flags:
        diag.setdefault('numerical_flags', {}).update(flags)
    return (qp, diag) if return_diagnostics else qp
