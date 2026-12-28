"""Periodic GW self-energy assembly + QP solve -- the k-point generalization of
GW.self_energy.SelfEnergySolver's diagonal correlation self-energy.

Plain-GW correlation self-energy (spectral form), for target orbital n @ kn on
a gap:

    Sigma_c^{n,kn}(omega) = 2 sum_q w_q (1/nkpts) sum_S sum_{m}
        |chi_a^{S,q}[n @ kn, m @ km]|^2 * (omega - eps_{m,km} + s_m Omega_S^q)
                                        / ((omega - eps_{m,km} + s_m Omega_S^q)^2 + eta^2)

with km = kn - q, s_m = +1 for m occupied at km else -1, and the sum over S
running over the transfer-q RPA excitons (Omega_S^q, X, Y). This is the
periodic form of SelfEnergySolver.calculate_self_energy(vertex_mode='GW'):
the molecular prefactor 2 (restricted) times the BZ q-average and the response
normalization. Reduces to the molecular Sigma_c at nkpts=1. `sigma_c_diag`
builds it on the occupation-weighted transition space, where s_m becomes the
weights f_m/2 and 1 - f_m/2 and the 2 moves into the amplitudes.

THERE ARE TWO DISTINCT 1/nkpts FACTORS and they are easy to conflate:
  - w_q  is the BZ average over momentum transfers, 1/nkpts (via `q_grid`);
  - the explicit 1/nkpts is the normalization of the response/W that chi_a is
    built from. build_W_aux_spectral carries c = 2/nkpts for exactly this reason;
    since Sigma_c is assembled from |chi_a|^2 rather than from W directly, that
    factor has to be reinstated here.
With only the first, every finite-k Sigma is too large by exactly nkpts. That
is INVISIBLE to an nk=1 oracle (the factor is 1), which is what all the
molecular-reduction tests are -- tests/test_pbc_sigma_folding.py is the
supercell-folding check that catches it (ratio exactly 2.000000 at nk=2,
3.000000 at nk=3), and the missing factor is also the difference between
36.7 meV and 0.65 meV in the krgw_ac finite-q comparison.

The exciton set feeding chi_a is RPA (plain GW) or BSE-screened (vertex); this
module builds Sigma_c generically from whatever (Omega, X, Y) per q are passed.
"""

import contextlib
import copy
import tempfile
from dataclasses import dataclass
from functools import partial

import numpy as np
from pyscf import lib
from pyscf.pbc import scf as pbcscf
from pyscf.pbc import tools
from pyscf.pbc.df import GDF
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (DEFAULT_BROADENING_ETA,
                                         PBC_HEAD_Z_MAX, PBC_OCCUPATION_THRESHOLD,
                                         PBC_QP_ROOT_TOL, PBC_QP_Z_MIN,
                                         PBC_THERMAL_BOSON_RATIO)
from src.Base.pyscf.kpoint_mean_field import refuse_no_orbital, without_placeholders
from src.Solvers.qp_equation import SampledEquation, find_qp_root
from src.SingleReference.Periodic.pbc_occupations import (
    fermi_width, has_fermi_surface, levels_of, smearing_width,
    stacked_Lw, transition_pairs)
from src.SingleReference.Periodic.pbc_casida import (
    BSE_WITHOUT_HEAD, FermiSurfaceTermMissing, build_bse_matrices,
    build_rpa_matrices, build_W_aux_spectral, solve_pairs, slab_or_own_kernel, warn_of_missing_head,
    with_fermi_surface)
from src.SingleReference.Periodic.pbc_head import (exact_exchange_share, one_shot_head,
                                                   refuse_spectral_slab)
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map, warn_of_small_fit
from src.SingleReference.Periodic.pbc_isdf import collocation_kpts, uniform_grid
from src.SingleReference.Periodic.pbc_amplitudes import (
    project_XpY, get_chi_a, get_chi_b_vertex)
from src.SingleReference.Periodic.pbc_slab_limit import refuse_other_cell
from src.SingleReference.LinearResponse.casida import CasidaInstability


class ThermalBosonsMissing(RuntimeWarning):
    """The self-energy of partly filled levels that are no Fermi function leaves out
    the thermal population of its excitations, for want of a temperature."""


GW_WITHOUT_HEAD = (
    "G0W0 without the q -> 0 term of the screened interaction, which head=True adds for an insulator beside exxdiv='ewald' in "
    "the exchange. Without it the errors are, to first order and for a quasiparticle weight of 1: with exxdiv=None in the "
    "exchange occupied levels are too high by (xi/2)(1 + 1/eps), empty ones by (xi/2)(1 - 1/eps), and the gap is too small by "
    "xi/eps; with exxdiv='ewald' occupied levels are too low and empty ones too high by (xi/2)(1 - 1/eps), and the gap is too "
    "large by xi (1 - 1/eps).")


def q_grid(dfints):
    """(nq, q_weights) for the momentum-transfer sum: the k-points, uniformly.

    The transfers ARE the k-points and each carries the BZ weight 1/nkpts, so
    the weighted sum reduces exactly to `1/nk sum_q`. Kept as a helper rather
    than inlined because every consumer of the q-sum should get its weights
    from one place.
    """
    return dfints.nkpts, np.full(dfints.nkpts, 1.0 / dfints.nkpts)


def solve_rpa_all_q(dfints, mo_energy=None, mo_occ=None,
                    threshold=PBC_OCCUPATION_THRESHOLD):
    """RPA eigenpairs (Omega, X, Y) for every momentum transfer q (plain GW).

    The eigenvectors live on the occupation-weighted transition space of
    `pbc_occupations.stacked_Lw`, so they belong with `sigma_c_diag`.
    """
    out = []
    for q in range(q_grid(dfints)[0]):
        A, B = build_rpa_matrices(dfints, dfints.kconserv_pair[q],
                                  mo_energy=mo_energy, mo_occ=mo_occ,
                                  threshold=threshold)
        out.append(solve_pairs(A, B))
    return out


def solve_bse_all_q(dfints, W_all, mo_energy=None, mo_occ=None, tda=False):
    """BSE-screened Casida eigenpairs (Omega, X, Y) for every q (vertex path).
    These are the excitons feeding both chi_a and chi_b for GWGammaInf/PSD1.

    build_bse_matrices' B block pulls its antiresonant partner from the
    CONJUGATE k-points (Kresse Eq. 58, via kpts_helper.conj_mapping), which
    assumes the transfers are k-mesh points -- as they are.

    An unstable reference raises `CasidaInstability` with the transfer it
    happens at; tda=True solves A alone (Tamm-Dancoff, Y = 0) instead. Its
    energies are negative where the reference is unstable enough, and a
    self-energy refuses those (`spectral_sigma`).

    The q -> 0 head of W: hand in what `pbc_head.with_static_head` makes of dfints and
    W_all, with levels that hold the Madelung constant. Without it the flag
    'pbc_bse_no_head' says what is missing.
    """
    if mo_energy is None:
        mo_energy = dfints.mo_energy
    mo_energy = np.asarray(mo_energy)
    if not hasattr(dfints, 'static_head'):
        warn_of_missing_head('pbc_bse_no_head', dfints.cell, dfints.kpts, slab_or_own_kernel(dfints), BSE_WITHOUT_HEAD)
    out = []
    for q in range(dfints.nkpts):
        A, B = build_bse_matrices(dfints, q, W_all, mo_energy=mo_energy, mo_occ=mo_occ)
        try:
            Omega, X, Y = solve_pairs(A, B, tda=tda)
        except CasidaInstability as err:
            raise CasidaInstability(f'BSE at transfer {q}: {err}') from err
        out.append((Omega, X, Y))
    return out


def _pole_levels(dfints, mo_energy, k):
    """The levels of k-point k as the positions of poles. A place without an orbital (NaN in the integrals) has no
    residue, and any finite number does; this one lies away from every frequency."""
    return np.where(np.isnan(dfints.mo_energy[k]), 1e10, mo_energy[k].real)


def _frequencies(freq):
    """freq as a 1D array, of floats unless it is complex."""
    freq = np.atleast_1d(freq)
    return freq.astype(complex if np.iscomplexobj(freq) else float)


def refuse_unstable(q, Omega):
    """An excitation energy at or below zero puts the hole pole of the self-energy above e_m and the particle pole below."""
    if len(Omega) and not Omega.real.min() > 0.0:
        raise CasidaInstability(
            f'self-energy: the lowest excitation at transfer {q} has {Omega.real.min():.3e} Ha, not above zero. '
            'The reference is unstable there and the poles of the self-energy have no meaning.')


def _branch_weights(occupations, Omega, width):
    """(f/2 + n_S, 1 - f/2 + n_S), the weights of the two poles of `spectral_sigma`, n_S the Bose function at `width`."""
    hole = occupations / 2.0
    part = 1.0 - hole
    if width > 0.0:
        bosons = 1.0 / np.expm1(np.minimum(Omega.real / width, 700.0))[:, None]
        hole, part = hole + bosons, part + bosons
    return hole, part


def spectral_sigma(dfints, eig_all_q, kn, freq, numerator, scale=2.0,
                   mo_energy=None, mo_occ=None, eta=DEFAULT_BROADENING_ETA):
    """The spectral sum every diagonal Sigma_c here is, for a target at kn:

        Sigma(w) = sum_q scale w_q/nk sum_{S,m}
                   [ (f_m/2 + n_S) hole_q[S, m] D(w - e_m + Omega_S)
                     + (1 - f_m/2 + n_S) particle_q[S, m] D(w - e_m - Omega_S) ]

    with D(x) = x/(x^2 + eta^2) and n_S = 1/(exp(Omega_S/T) - 1) the Bose function
    at the temperature T of the occupations (`fermi_width`), zero for a gap and
    left out where they have none; m runs over the internal orbitals at
    km = kn - q, and (hole_q, particle_q) = numerator(q, X, Y), each of shape
    (nstates, nmo), one array twice where the branches share it. freq may be a
    scalar or 1D array; returns matching shape (real part). Complex frequencies,
    with eta = 0, give the complex Sigma there, D(x) being 1/x.

    An Omega_S <= 0 raises `CasidaInstability`: it would put the hole pole above
    e_m and the particle pole below.
    """
    for q, (Omega, _, _) in enumerate(eig_all_q):
        refuse_unstable(q, Omega)
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    mo_occ = np.asarray(mo_occ, dtype=float)
    width = fermi_width(dfints.mo_energy, mo_occ, dfints.mf)
    nq, q_weights = q_grid(dfints)
    freq_grid = _frequencies(freq)
    sigma = np.zeros(len(freq_grid), dtype=freq_grid.dtype)

    for q in range(nq):
        Omega, X, Y = eig_all_q[q]
        num_h, num_p = numerator(q, X, Y)              # (nstates, nmo), m@km
        km = dfints.kpoint_minus_q(q, kn)             # km = kn - q
        eps_m = _pole_levels(dfints, mo_energy, km)
        hole, part = _branch_weights(mo_occ[km], Omega, width)
        for iw, w in enumerate(freq_grid):
            e_h = w - eps_m[None, :] + Omega[:, None].real
            e_p = w - eps_m[None, :] - Omega[:, None].real
            dh = e_h / (e_h ** 2 + eta ** 2)
            dp = e_p / (e_p ** 2 + eta ** 2)
            if num_h is num_p:
                term = num_h * (hole * dh + part * dp)
            else:
                term = num_h * (hole * dh) + num_p * (part * dp)
            sigma[iw] += scale * q_weights[q] / dfints.nkpts * np.sum(term)

    return sigma if not np.isscalar(freq) else sigma[0]


def sigma_c_diag(dfints, eig_all_q, kn, n, freq, mo_energy=None, mo_occ=None,
                 eta=DEFAULT_BROADENING_ETA, threshold=PBC_OCCUPATION_THRESHOLD, head=None):
    """Diagonal correlation self-energy Sigma_c^{n,kn}(freq), spectral form.

    eig_all_q[q] = (Omega, X, Y) at transfer q from `solve_rpa_all_q`. An
    orbital of occupation f_m contributes to the hole branch with weight f_m/2
    and to the particle branch with 1 - f_m/2, either with the Bose function n_S
    of the excitation added where the occupations have a temperature,

        Sigma_c = sum_q w_q/nk sum_S sum_m |chi_a|^2
                  [ (f_m/2 + n_S) D(w - e_m + Omega_S)
                    + (1 - f_m/2 + n_S) D(w - e_m - Omega_S) ] ,

    with D(x) = x/(x^2 + eta^2); for a gap the first term survives alone at
    f_m = 2 and the second at f_m = 0. The prefactor is 1/nk where `sigma_vertex_diag`
    has 2/nk because the amplitudes here are built from Mtilde, which carries
    sqrt(f_m - f_n) = sqrt(2) on a gap. freq may be a scalar or 1D array;
    returns matching shape (real part). Complex frequencies, with eta = 0, give the
    complex Sigma_c there.

    Pairs of equally filled levels, and the fillings a metal has in its static screening
    (`pbc_occupations.screening_occupation`), change the screened interaction by dW at zero
    frequency alone (`fermi_surface_change`), which adds poles at the levels:

        -(T/nk) sum_q sum_m <n m| dW^q |m n> D(w - e_m) .

    head: a `pbc_head.DielectricHead` of `dfints`, whose q -> 0 term of the screened
    interaction is added (`DielectricHead.level_self_energy`).
    """
    refuse_no_orbital(dfints.mo_energy, kn, n)
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    _warn_of_thermal_bosons(dfints, eig_all_q, mo_occ)
    rho_all_q = [stacked_Lw(dfints, kconserv, None, mo_occ, threshold)[0] @ (X + Y)
                 for kconserv, (_, X, Y) in zip(dfints.kconserv_pair, eig_all_q)]
    change = fermi_surface_change(dfints, eig_all_q, rho_all_q, mo_occ,
                                  partial(transition_pairs, dfints.mo_energy, mo_occ, threshold=threshold))
    if head is not None:
        head.inverse_at_zero(eig_all_q)               # refuses a mesh too coarse for the fit
    return sigma_c_from_parts(dfints, eig_all_q, rho_all_q, kn, n, freq, mo_energy, mo_occ, eta, change,
                              None if head is None else (head, head.poles(eig_all_q)))


def fermi_surface_change(dfints, eig_all_q, rho_all_q, mo_occ, transitions):
    """(T, [dW^q]): what the pairs of equally filled levels change the static W of the
    states `eig_all_q` of `solve_rpa_all_q` by, at every transfer. None without such
    pairs, as for a gap, or without a temperature. rho_all_q[q] is `stacked_Lw` (X + Y),
    the states in the auxiliary basis; transitions(k1, k2) lists the pairs they are
    made of (`pbc_occupations.static_screening_pairs`)."""
    width = fermi_width(dfints.mo_energy, mo_occ, dfints.mf)
    if not width > 0.0:
        return None
    out = []
    for q, (Omega, _, _) in enumerate(eig_all_q):
        W = build_W_aux_spectral(dfints, Omega, rho_all_q[q])
        out.append(with_fermi_surface(dfints, dfints.kconserv_pair[q], W, dfints.mo_energy, mo_occ, width,
                                      transitions) - W)
    return width, out


def sigma_c_from_parts(dfints, eig_all_q, rho_all_q, kn, n, freq, mo_energy, mo_occ, eta, change, head=None):
    """`sigma_c_diag` with rho_all_q, the `fermi_surface_change` made of it and
    (head, its poles) in hand and without its warning, for many frequencies or levels."""
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    mo_occ = np.asarray(mo_occ, dtype=float)

    def amp2(q, X, Y):
        chi_a = get_chi_a(dfints, q, rho_all_q[q], kn)  # (nstates, nmo, nmo)
        num = np.abs(chi_a[:, n, :]) ** 2              # (nstates, nmo)
        return num, num

    sigma = spectral_sigma(dfints, eig_all_q, kn, freq, amp2, scale=1.0,
                           mo_energy=mo_energy, mo_occ=mo_occ, eta=eta)
    if head is not None:
        at_level = head[0].level_self_energy(head[1], mo_energy[kn][n].real, mo_occ[kn][n], np.atleast_1d(freq), eta)
        sigma = sigma + (at_level if not np.isscalar(freq) else at_level[0])
    if change is None:
        return sigma
    width, dW = change
    x = _frequencies(freq)
    poles = np.zeros(len(x), dtype=x.dtype)
    for q in range(dfints.nkpts):
        km = dfints.kpoint_minus_q(q, kn)
        L = dfints.Lblock(kn, km)[:, n, :]
        size = -width / dfints.nkpts * np.einsum('Pm,Pm->m', L, dW[q] @ L.conj()).real
        far = x[:, None] - _pole_levels(dfints, mo_energy, km)[None, :]
        poles += (far / (far ** 2 + eta ** 2)) @ size
    return sigma + (poles if not np.isscalar(freq) else poles[0])


def sigma_c_matrix(dfints, eig_all_q, kn, freq, bands=None, mo_energy=None, mo_occ=None, eta=DEFAULT_BROADENING_ETA,
                   head=None):
    """Sigma_c between the `bands` (all if None) of the k-point kn, (nfreq, n, n), `sigma_c_diag` being its diagonal:

        Sigma_pr(w) = sum_q w_q/nk sum_S sum_m chi_a[S,p,m] chi_a[S,r,m]^*
                      [ (f_m/2 + n_S) D(w - e_m + Omega_S) + (1 - f_m/2 + n_S) D(w - e_m - Omega_S) ]
                      - (T/nk) sum_q sum_m <p m| dW^q |m r> D(w - e_m) .

    freq, 1D: real ones give a Hermitian matrix; complex ones, with eta = 0, the analytic function, with
    Sigma_c(w^*) = Sigma_c(w)^+. head: that of `sigma_c_diag`. A plane wave of q -> 0 couples a band only to itself, so it is on
    the diagonal alone. One evaluation serves all bands; n^2 numbers for every exciton and frequency, so for small cells.
    Rows and columns of places without an orbital are NaN; one named in `bands` is refused."""
    if bands is not None:
        refuse_no_orbital(dfints.mo_energy, kn, bands)
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    e, f = np.asarray(mo_energy).real, np.asarray(mo_occ, dtype=float)
    for q, (Omega, _, _) in enumerate(eig_all_q):
        refuse_unstable(q, Omega)
    _warn_of_thermal_bosons(dfints, eig_all_q, f)
    bands = np.arange(dfints.nmo) if bands is None else np.atleast_1d(bands)
    width, x = fermi_width(dfints.mo_energy, f, dfints.mf), _frequencies(freq)
    rho = [stacked_Lw(dfints, kconserv, None, f)[0] @ (X + Y)
           for kconserv, (_, X, Y) in zip(dfints.kconserv_pair, eig_all_q)]
    change = fermi_surface_change(dfints, eig_all_q, rho, f,
                                  partial(transition_pairs, dfints.mo_energy, f))
    nq, q_weights = q_grid(dfints)
    out = np.zeros((len(x), len(bands), len(bands)), dtype=np.complex128)

    def D(far):
        return far / (far ** 2 + eta ** 2)

    for q in range(nq):
        km, Omega = dfints.kpoint_minus_q(q, kn), eig_all_q[q][0].real
        chi = get_chi_a(dfints, q, rho[q], kn)[:, bands].transpose(1, 0, 2)               # (p, S, m)
        ket = chi.reshape(len(bands), -1).conj().T
        hole, part = _branch_weights(f[km], Omega, width)
        if change is not None:
            L = dfints.Lblock(kn, km)[:, bands]
            size = -width / nq * np.einsum('Ppm,Prm->prm', L, np.tensordot(change[1][q], L.conj(), axes=1), optimize=True)
        for i, w in enumerate(x):
            far = w - _pole_levels(dfints, e, km)[None]
            weight = hole * D(far + Omega[:, None]) + part * D(far - Omega[:, None])
            out[i] += q_weights[q] / nq * (chi * weight).reshape(len(bands), -1) @ ket
            if change is not None:
                out[i] += size @ D(far[0])
    if head is not None:
        head.inverse_at_zero(eig_all_q)               # refuses a mesh too coarse for the fit
        poles = head.poles(eig_all_q)
        for i, n in enumerate(bands):
            out[:, i, i] += head.level_self_energy(poles, e[kn][n], f[kn][n], x, eta)
    none = np.isnan(e[kn][bands])
    out[:, none, :] = out[:, :, none] = np.nan
    return out


def _warn_of_thermal_bosons(dfints, eig_all_q, mo_occ):
    """Flags partly filled levels that are no Fermi function (`fermi_width`), so that
    their excitations get no Bose function, where it would count: for pairs of equal
    filling, excitations of no energy that eig_all_q does not list
    (`has_fermi_surface`), or a lowest excitation not far above the width."""
    if not np.isnan(fermi_width(dfints.mo_energy, mo_occ, dfints.mf)):
        return
    if has_fermi_surface(mo_occ):
        lowest = 'pairs of equally filled levels are excitations of zero energy'
    else:
        energies = [float(Omega.real.min()) for Omega, _, _ in eig_all_q if len(Omega)]
        ratio = min(energies) / smearing_width(dfints.mo_energy, mo_occ) if energies else np.inf
        if ratio > PBC_THERMAL_BOSON_RATIO:
            return
        lowest = (f'the lowest excitation, {min(energies):.4g} Ha, is {ratio:.3g} smearing widths, not above '
                  f'{PBC_THERMAL_BOSON_RATIO:g}')
    flag('pbc_thermal_bosons_missing',
         f'self-energy with partly filled levels that are no Fermi function of the levels: {lowest}. The Bose function '
         'that belongs beside the weights f/2 and 1 - f/2 of the poles is left out, for want of a temperature, and is not '
         'small there; so is the static Fermi-surface term. Use Fermi smearing.', ThermalBosonsMissing, stacklevel=3)


def sigma_vertex_diag(dfints, eig_all_q, W_all, kn, n, freq, vertex_mode='GWGammaInf',
                      mo_energy=None, mo_occ=None, eta=DEFAULT_BROADENING_ETA):
    """Diagonal vertex-corrected self-energy (GWGammaInf or PSD1) for (n, kn).
    No driver calls it yet, its tests do.

    Periodic generalization of SelfEnergySolver.calculate_self_energy's vertex
    branches, spectral form. The excitons eig_all_q must be the BSE-screened
    Casida states (solve_bse_all_q); chi_b is W-dressed with the same static
    W_all. Per exciton S and internal m @ km = kn - q:
        GWGammaInf:  (2/nk) Re[ conj(chi_a) * (chi_a - 0.5 chi_b) ] * pole
        PSD1:        (2/nk) * 0.25 |2 chi_a - chi_b|^2 * pole
    chi_a is indexed [target@kn, internal@km] (target first), chi_b is indexed
    [internal@km, target@kn] (target last) -- extracted consistently below.
    Reduces to the molecular vertex self-energy at nkpts=1.

    The pole at e_m - Omega_S has the weight f_m/2 and the chi_b of the hole
    branch, the one at e_m + Omega_S the weight 1 - f_m/2 and the chi_b of the
    particle branch; a partly filled m has both. Either weight has the Bose
    function of the excitation added, as in `sigma_c_diag`, and with it a full or
    an empty m has both branches too. Left out are the pairs
    of equally filled levels, which respond at zero frequency only: their static
    Fermi-surface term, of which `FermiSurfaceTermMissing` warns. mo_occ: the
    occupations eig_all_q was solved with.
    """
    if vertex_mode not in ('GWGammaInf', 'PSD1'):
        raise ValueError(f"unknown vertex_mode '{vertex_mode}'")
    refuse_no_orbital(dfints.mo_energy, kn, n)
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    _warn_of_thermal_bosons(dfints, eig_all_q, mo_occ)
    if has_fermi_surface(mo_occ):
        flag('pbc_vertex_fermi_surface_term_missing',
             'vertex self-energy with partly filled levels: the static Fermi-surface term is left out, the response of pairs of '
             'equally filled levels at zero frequency.', FermiSurfaceTermMissing)

    def product(a, b):
        if vertex_mode == 'GWGammaInf':
            return np.real(np.conj(a) * (a - 0.5 * b))
        return 0.25 * np.abs(2.0 * a - b) ** 2

    thermal = fermi_width(dfints.mo_energy, mo_occ, dfints.mf) > 0.0

    def vertex_numerator(q, X, Y):
        rho = project_XpY(dfints, dfints.kconserv_pair[q], X, Y, mo_occ)
        a = get_chi_a(dfints, q, rho, kn)[:, n, :]            # (S, m) target n, internal m
        # chi_b is [S, internal@km, target@kn], one for each branch
        return tuple(product(a, b[:, :, n]) for b in
                     get_chi_b_vertex(dfints, q, W_all, X, Y, kn, mo_occ, thermal))

    return spectral_sigma(dfints, eig_all_q, kn, freq, vertex_numerator,
                          mo_energy=mo_energy, mo_occ=mo_occ, eta=eta)


@dataclass(frozen=True)
class ExchangeCorrection:
    """Sigma_x - v_xc of a one-shot G0W0 (Ha) and the part of it that moves a level
    together with the poles of Sigma_c, numbers or arrays of one shape.

    value: <n| Sigma_x - v_xc |n>. shift: what Sigma_x has over the exact exchange
    that the mean field's level holds, times the share of exact exchange in the
    functional: all of `value` for Hartree-Fock, where the two differ by the
    treatment of q + G = 0 or by the Coulomb kernel, nothing for a functional
    without exact exchange. Sigma_c has its poles at the mean field's levels
    +- Omega, so the quasiparticle equation is solved for w - shift, at the distance
    from them that the mean field has, and the root moves by the shift.

    exxdiv: the treatment of q + G = 0 in Sigma_x, None also where a kernel of the
    caller's holds a value there or where nobody said, 'slab' for that of
    `pbc_slab_limit.make_coulG_slab`. The q -> 0 head of the correlation asks for
    'ewald', in a slab for 'slab' (`pbc_head.refuse_head`, `refuse_slab_head`).

    x[k, n] takes one level or some. x + y adds a static term y that is no such
    treatment, as the reaction field of a solvent: to the value alone."""
    value: np.ndarray
    shift: np.ndarray
    exxdiv: str = None

    __array_ufunc__ = None              # so that array + x comes here

    def __getitem__(self, at):
        return ExchangeCorrection(self.value[at], self.shift[at], self.exxdiv)

    def __add__(self, static):
        return ExchangeCorrection(self.value + static, self.shift, self.exxdiv)

    __radd__ = __add__

    def aligned(self, fermi_shift):
        """With all levels of G, and so the poles of Sigma_c, moved by `fermi_shift`, the
        quasiparticle shift of the Fermi surface of a metal
        (`pbc_quasiparticle_mu.quasiparticle_levels`)."""
        return ExchangeCorrection(self.value, self.shift + fermi_shift, self.exxdiv)


def as_exchange_correction(x, mf):
    """`x` where it is an `ExchangeCorrection`, or a list of them as one, else the
    plain numbers `x` without a shift, which only a mean field without exact exchange
    allows."""
    if isinstance(x, ExchangeCorrection):
        return x
    if isinstance(x, (list, tuple)) and any(isinstance(y, ExchangeCorrection) for y in x):
        x = [as_exchange_correction(y, mf) for y in x]
        said = {y.exxdiv for y in x}
        return ExchangeCorrection(*(np.array([getattr(y, part) for y in x], dtype=float) for part in ('value', 'shift')),
                                  exxdiv=said.pop() if len(said) == 1 else None)
    if mf is not None and exact_exchange_share(mf) != 0.0:
        raise ValueError('the levels of this mean field hold exact exchange: a plain number for Sigma_x - v_xc does not say how '
                         'far it moves them against the poles of Sigma_c. Hand in what get_exchange_minus_vxc returns, '
                         'x[k, n], with any further static term added to it, or ExchangeCorrection(value, shift).')
    x = np.asarray(x, dtype=float)
    return ExchangeCorrection(x, np.zeros_like(x))


def fresh_rsjk(mf):
    """A block for one call to `mf` for J, K or both, in which `mf.rsjk`, pyscf's range-separated builder, if it has one,
    is a copy with the same settings that has made nothing yet; afterwards `mf` has its own again."""
    rsjk = getattr(mf, 'rsjk', None)
    # it adds its last short-range matrices, `_last_vs`, to the next ones, whichever of J and K either are
    return lib.temporary_env(mf, rsjk=copy.copy(rsjk)) if rsjk else contextlib.nullcontext()


def _own_exchange(mf, dm, exxdiv):
    """-K/2 of the density matrices `dm` in the atomic orbitals with the integrals of
    `mf`, whose integral object and file stay as they are: a density fit without the
    pairs k != k', which pyscf makes for a functional without exact exchange, is
    built again in a file of its own. One that lacks functions is flagged,
    unless `mf.rsjk` makes the exchange without it."""
    if not getattr(mf, 'rsjk', None):
        warn_of_small_fit(mf.with_df)
    fit = copy.copy(mf.with_df)
    if isinstance(fit, GDF) and (fit._cderi is None or (fit._j_only and len(mf.kpts) > 1)):
        fit._cderi, fit._rsh_df = None, {}
        fit._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
        fit.build(j_only=False)
    rhf = pbcscf.KRHF(mf.cell, mf.kpts, exxdiv=exxdiv)
    rhf.with_df, rhf.rsjk = fit, getattr(mf, 'rsjk', None)
    with fresh_rsjk(rhf):
        return -0.5 * np.asarray(rhf.get_k(mf.cell, dm))


def _kernel_exchange(mf, coulG_fn, mesh, kn, states):
    """What the exchange self-energy of `states` at k-point kn gains when the Coulomb
    kernel goes from pyscf's to coulG_fn(cell, q, Gv):

        -(1/(N V)) sum_k' sum_m (f_m/2) sum_G [v(q+G) - v_bare(q+G)] |rho_nm(q+G)|^2

    with q = k' - kn and rho_nm the Fourier transform of psi_n^* psi_m on the grid
    `mesh`. The values at q + G = 0 are those of the two kernels. The difference of a
    damped, averaged or truncated kernel is smooth in space, so the grid is no limit."""
    cell, kpts, f = mf.cell, np.asarray(mf.kpts), np.asarray(mf.mo_occ, dtype=float)
    mesh = cell.mesh if mesh is None else mesh
    coords, weight = uniform_grid(cell, mesh)
    phi, Gv = collocation_kpts(cell, coords, mf.mo_coeff, kpts), cell.get_Gv(mesh)
    out = np.zeros(len(states))
    for q, k in enumerate(get_momentum_transfer_map(cell, kpts)[:, kn]):
        transfer = kpts[q] - kpts[0]
        change = np.asarray(coulG_fn(cell, transfer, Gv)) - tools.get_coulG(cell, k=transfer, mesh=mesh, Gv=Gv)
        filled = np.flatnonzero(f[k] > 0)
        ket = phi[k][:, filled].T * np.exp(-1j * (coords @ transfer))
        for i, n in enumerate(states):
            rho = weight * tools.fft(phi[kn][:, n].conj() * ket, mesh)
            out[i] -= 0.5 * f[k, filled] @ (np.abs(rho) ** 2 @ change.real) / (len(kpts) * cell.vol)
    return out


def _kernel_exchange_matrix(mf, coulG_fn, mesh, kn, block=64):
    """`_kernel_exchange` between all bands of the k-point kn, (nmo, nmo). The change of the kernel acts on `block` bands at a
    time on the grid, and the bands meet the result once: two transforms for each filled level and band."""
    cell, kpts, f = mf.cell, np.asarray(mf.kpts), np.asarray(mf.mo_occ, dtype=float)
    mesh = cell.mesh if mesh is None else mesh
    coords, weight = uniform_grid(cell, mesh)
    phi, Gv = collocation_kpts(cell, coords, mf.mo_coeff, kpts), cell.get_Gv(mesh)
    bands = phi[kn]                                                                       # (ngrid, nmo)
    out = np.zeros((bands.shape[1],) * 2, dtype=np.complex128)
    changes = []
    for q, k in enumerate(get_momentum_transfer_map(cell, kpts)[:, kn]):
        transfer = kpts[q] - kpts[0]
        change = np.asarray(coulG_fn(cell, transfer, Gv)) - tools.get_coulG(cell, k=transfer, mesh=mesh, Gv=Gv)
        changes.append((k, np.exp(-1j * (coords @ transfer)), change.real))
    for first in range(0, len(out), block):
        mine = bands[:, first:first + block].T
        acted = np.zeros(mine.shape, dtype=np.complex128)
        for k, phase, change in changes:
            for m in np.flatnonzero(f[k] > 0):
                ket = phi[k][:, m] * phase
                # rho_rm(G) of the bands r; <p| K |r> = sum_G rho_pm(G) v(G) rho_rm(G)^* / V
                rho = tools.fft(mine.conj() * ket, mesh)
                acted -= 0.5 * f[k, m] * ket * tools.ifft(rho * change, mesh).conj()
        out[:, first:first + block] = bands.conj().T @ acted.T
    return out * weight * weight * len(coords) / (len(kpts) * cell.vol)


def refuse_two_heads(coulG_fn, exxdiv):
    """A Coulomb kernel of the caller's holds its own value at q + G = 0."""
    if coulG_fn is not None and exxdiv is not None:
        raise ValueError(f'exxdiv={exxdiv!r} together with coulG_fn would count the exchange at q + G = 0 twice: the kernel has '
                         'its own value there. Leave exxdiv at None.')


def get_exchange_minus_vxc(mf, exxdiv=None, coulG_fn=None, mesh=None, kn=None, states=None):
    """Diagonal <p| Sigma_x - v_xc |p> per k-point, computed from PySCF.

    Sigma_x is the exact (Fock) exchange with the integrals of `mf`
    (`_own_exchange`), and v_xc is the mean-field xc potential of `mf`
    (get_veff - get_j, which is the HF exchange for KRHF or the DFT xc potential
    for KRKS). This is the general G0W0 starting-point correction, the periodic
    krgw_ac `vk - v_mf` term: zero for a HF start, up to the exxdiv convention,
    and genuinely nonzero for a DFT (e.g. PBE) start, where Sigma_x differs
    from v_xc^PBE. Returns an `ExchangeCorrection` of (nkpts, nmo) arrays, whose
    x[k, n] goes to `qp_energy_g0w0` and x[k, states] to `qp_energy_thc`.

    exxdiv controls the exact-exchange divergence treatment of Sigma_x (krgw_ac
    uses None); the mean-field v_xc keeps whatever convention `mf` was run with.
    coulG_fn: the kernel of the correlation, where that is another than pyscf's, as
    for a slab; its value at q + G = 0 enters Sigma_x as it enters the screened
    interaction, and exxdiv stays None. The bare part still comes from the
    integrals of `mf`, the difference of the kernels from the FFT grid `mesh`
    (default: the cell's), for `states` at the k-point `kn` where they are named
    (others are then nan). So is a place without an orbital, at a k-point where `mf`
    kept fewer than at another; named in `states` at `kn` it is refused.
    """
    mf = without_placeholders(mf)
    if kn is not None and states is not None:
        refuse_no_orbital(mf.mo_energy, kn, states)
    operator, moved = _exchange_operators(mf, exxdiv, coulG_fn)
    mo = np.asarray(mf.mo_coeff)
    nk, nmo = mo.shape[0], mo.shape[2]

    def diagonal(v):
        return np.array([np.diag(x).real for x in _between_bands(mo, v)])

    out, share = diagonal(operator), exact_exchange_share(mf)
    out[np.isnan(mf.mo_energy)] = np.nan
    if getattr(mf, 'xc', None) is None:
        shift = out
    else:
        shift = np.zeros_like(out) if moved is None else share * diagonal(moved)
        if moved is not None:
            shift[np.isnan(mf.mo_energy)] = np.nan
    if coulG_fn is None:
        return ExchangeCorrection(out, shift, exxdiv)
    states = list(range(nmo) if states is None else states)
    gained = np.full_like(out, np.nan)
    for k in range(nk) if kn is None else [kn]:
        gained[k, states] = _kernel_exchange(mf, coulG_fn, mesh, k, states)
    return ExchangeCorrection(out + gained, shift + share * gained, _held_by(coulG_fn))


def exchange_minus_vxc_matrix(mf, exxdiv=None, coulG_fn=None, mesh=None):
    """<p| Sigma_x - v_xc |r> between all bands of every k-point: `get_exchange_minus_vxc`, whose arrays are the diagonals, as an
    `ExchangeCorrection` of Hermitian matrices (nk, nmo, nmo). What exxdiv adds is on the diagonal alone, the filling of each band
    times a constant. Rows and columns of places without an orbital are NaN."""
    mf = without_placeholders(mf)
    operator, moved = _exchange_operators(mf, exxdiv, coulG_fn)
    mo = np.asarray(mf.mo_coeff)
    out, share = _between_bands(mo, operator), exact_exchange_share(mf)
    if getattr(mf, 'xc', None) is None:
        shift = out
    else:
        shift = np.zeros_like(out) if moved is None else share * _between_bands(mo, moved)
    for k, none in enumerate(np.isnan(mf.mo_energy)):
        for x in (out[k], shift[k]):
            x[none, :] = x[:, none] = np.nan
    if coulG_fn is None:
        return ExchangeCorrection(out, shift, exxdiv)
    gained = np.array([_kernel_exchange_matrix(mf, coulG_fn, mesh, k) for k in range(len(mo))])
    return ExchangeCorrection(out + gained, shift + share * gained, _held_by(coulG_fn))


def _exchange_operators(mf, exxdiv, coulG_fn):
    """(Sigma_x - v_xc, Sigma_x minus the exchange that the levels of `mf` hold) in the atomic orbitals, Sigma_x with the integrals
    of `mf` and `exxdiv`; the second None without exact exchange in the functional, and for Hartree-Fock, where it is the first."""
    refuse_two_heads(coulG_fn, exxdiv)
    refuse_other_cell(coulG_fn, mf.cell, mf.kpts)
    dm = mf.make_rdm1()
    with fresh_rsjk(mf):
        v_mf = np.asarray(mf.get_veff())
    with fresh_rsjk(mf):
        v_mf = v_mf - np.asarray(mf.get_j(dm_kpts=dm))
    vk = _own_exchange(mf, dm, exxdiv)
    if getattr(mf, 'xc', None) is None or exact_exchange_share(mf) == 0.0:
        return vk - v_mf, None
    return vk - v_mf, vk - (vk if exxdiv == mf.exxdiv else _own_exchange(mf, dm, mf.exxdiv))


def _between_bands(mo, v):
    """C^+ v C at every k-point."""
    return np.array([c.conj().T @ x @ c for c, x in zip(mo, v)])


def _held_by(coulG_fn):
    """The exxdiv of an `ExchangeCorrection` made with the caller's Coulomb kernel."""
    return None if getattr(coulG_fn, 'slab_constant', None) is None else 'slab'


def qp_energy_g0w0(dfints, eig_all_q, kn, n, mo_energy=None, mo_occ=None,
                   eta=DEFAULT_BROADENING_ETA, exchange_minus_vxc=None, half_width=0.5,
                   npts=81, z_min=PBC_QP_Z_MIN,
                   threshold=PBC_OCCUPATION_THRESHOLD, head=False, numerics=None):
    """G0W0 quasiparticle energy of orbital (n, kn): the QP equation
    w = eps + Sigma_c(w) + (Sigma_x - v_xc)_nn solved by the one root finder
    (`Solvers.qp_equation.find_qp_root`) on `sigma_c_diag`: a scan of
    eps +/- half_width on `npts` points, every sign change bisected and weighed.

    `exchange_minus_vxc` is <n,kn| Sigma_x - v_xc |n,kn>, x[kn, n] of what
    get_exchange_minus_vxc returns, plus any other static term. None is right for a
    HF start alone: its own exchange stays, with its own exxdiv. For a DFT start it
    MUST be supplied (Sigma_x != v_xc). A plain number is refused where the levels
    hold exact exchange (`as_exchange_correction`); integrals without their mean
    field do not say, and the number is taken as it is.

    Sigma_c has its poles at the mean field's levels +- Omega. Where Sigma_x
    treats q + G = 0 otherwise than the exact exchange in those levels, the
    equation is solved in the convention of the levels, and the root moves by the
    difference (`ExchangeCorrection`).

    The equation is not linearized about eps: that presumes one well-separated
    pole there, and on a metal it fails visibly -- measured Z = -0.18 for a
    virtual band of bulk Al at 2x2x2, meaning dSigma_c/domega > 1. No amount of
    k-refinement repairs that, because it is a property of the spectral
    function.

    Returns a dict rather than a scalar, because on a metal the useful output
    is not only where the root is but HOW MANY there are. The keys are the
    same on every path:

        qp            `find_qp_root`'s root: the largest weight Z in (0, 1]
                      (the rule of every quasiparticle equation in the code
                      base), the root nearest eps if no Z is in (0, 1], NaN if
                      the window holds no root
        Z             1/(1 - dSigma_c/domega) evaluated AT that root, not at eps
        quasiparticle False when Z <= z_min (or Z outside (0, 1]): the root is
                      kept and flagged, with a RuntimeWarning
        bracketed     False if the window caught no sign change at all
        nroots        roots with |Z| >= z_min
        n_small_z     roots with |Z| < z_min (pole artifacts, Z ~ 0)
        roots         the roots with |Z| >= z_min, ascending
        all_roots     every (root, Z) found, ascending
        eps_inverse   with head=True the static eps^-1_00(q -> 0) of its fit, averaged
                      over the directions; None without

    `nroots > 1` means the spectral weight is split and there is no single
    quasiparticle to converge -- report it rather than silently taking one
    root and calling it converged. `bracketed=False` means the root is
    outside eps +/- half_width, which is itself information: widen the window
    deliberately rather than trusting an extrapolation.

    A root sitting ON a pole of Sigma_c has dSigma/domega -> -inf and so
    Z -> 0: it solves the equation and carries no spectral weight -- measured
    Z = -3.2e-06 for bulk Al at 6x6x6, on a case that reported a single
    bracketed root and looked clean in every other column. PBC_QP_Z_MIN is
    this scan's own artifact floor, not the molecular QP_WINDOW_Z_MIN, and it
    is what `quasiparticle` is judged by.

    The scan costs `npts` self-energy evaluations, but `sigma_c_diag`
    accepts a frequency ARRAY, so it is one call, not npts of them.

    head=True adds the q -> 0 term of the screened interaction (`pbc_head`), for a
    three-dimensional insulator on a mesh of more than one k-point; that of a slab only
    `pbc_isdf_gw.qp_energy_thc` has (`refuse_spectral_slab`). The exchange then needs exxdiv='ewald', and so does a mean field with exact exchange
    (`refuse_head`). Sigma_c can have poles of negative residue with it, and a
    quasiparticle a weight slightly above 1: such a root is kept before any
    satellite, up to Z = PBC_HEAD_Z_MAX, and flagged 'z_outside'. The fit of the head
    takes pbc_scgw.head_shells of `numerics`; a mesh so coarse that it gives an
    eps^-1(q -> 0) outside (0, 1) is refused. Without the head neither the correlation
    nor, with exxdiv=None, the exchange has its q -> 0 term; the flag
    'pbc_gw_no_head' says what that does to the levels.
    """
    refuse_no_orbital(dfints.mo_energy, kn, n)
    if head:
        refuse_spectral_slab(dfints.cell)
    else:
        warn_of_missing_head('pbc_gw_no_head', dfints.cell, dfints.kpts, slab_or_own_kernel(dfints), GW_WITHOUT_HEAD)
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    ep = mo_energy[kn][n].real
    _warn_of_thermal_bosons(dfints, eig_all_q, mo_occ)
    rho_all_q = [stacked_Lw(dfints, kconserv, None, mo_occ, threshold)[0] @ (X + Y)
                 for kconserv, (_, X, Y) in zip(dfints.kconserv_pair, eig_all_q)]
    change = fermi_surface_change(dfints, eig_all_q, rho_all_q, mo_occ,
                                  partial(transition_pairs, dfints.mo_energy, mo_occ, threshold=threshold))
    static, shift = 0.0, 0.0
    if exchange_minus_vxc is not None:
        x = as_exchange_correction(exchange_minus_vxc, dfints.mf)
        static, shift = float(x.value - x.shift), float(x.shift)
    term = eps_inverse = None
    if head:
        if exchange_minus_vxc is not None:
            exxdiv = x.exxdiv
        elif dfints.mf is None or exact_exchange_share(dfints.mf) == 1.0:
            exxdiv = getattr(dfints.mf, 'exxdiv', None)
        else:
            raise ValueError('without exchange_minus_vxc the exchange stays that of the mean field, which is right for '
                             'Hartree-Fock alone')
        term = one_shot_head(dfints, exxdiv, numerics)
        eps_inverse = term.inverse_at_zero(eig_all_q)
        term = term, term.poles(eig_all_q)

    def residual(w):
        sig = np.real(np.asarray(sigma_c_from_parts(dfints, eig_all_q, rho_all_q, kn, n, w, mo_energy, mo_occ, eta,
                                                       change, term)))
        return w - ep - sig - static

    # the one root finder on this window: every sign change bisected, a pole
    # of Sigma_c told from a root, every root weighed, the largest weight kept
    # and judged against z_min
    source = SampledEquation(residual, vectorized=True, n_omega=npts,
                             tol=PBC_QP_ROOT_TOL, z_max=PBC_HEAD_Z_MAX if head else 1.0,
                             windows=[(ep - half_width, ep + half_width)])
    got = find_qp_root(source, ep, z_min=z_min,
                       label=f'the QP equation of state {n} at k-point {kn}')
    found = sorted((float(r) + shift, float(z)) for r, z in got.found)
    keep = [r for r, z in found if abs(z) >= z_min]
    if found and not got.quasiparticle:
        flag('z_outside',
            f"state {n} at k-point {kn}: the QP root kept, {got.w + shift:.6f} Ha, has "
            f"Z = {got.z:.4g}, not in ({z_min}, 1]: no quasiparticle in the "
            f"window ({len(found)} root(s)). The root is returned and flagged "
            f"(quasiparticle=False); widen eta or refine the grid.",
            RuntimeWarning, stacklevel=2)
    return dict(qp=float(got.w) + shift, Z=float(got.z),
                quasiparticle=bool(got.quasiparticle), bracketed=bool(found),
                nroots=len(keep), n_small_z=len(found) - len(keep),
                roots=keep, all_roots=found, eps_inverse=eps_inverse)
