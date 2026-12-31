"""The Fermi level of the quasiparticles of a metal in one-shot G0W0, and levels relative to it.

`qp_energy_thc` and `qp_energy_g0w0` give energies on an absolute scale. Their distance from the Fermi level mu0 of the mean
field is no physical quantity: the Fermi surface has a quasiparticle shift of its own, Delta, of some eV on usual k-meshes
(bulk Al, PBE, exchange without the Madelung constant: 4.3 eV on 2x2x2, 2.0 eV on 5x5x5), most of it the missing q -> 0 term
of exchange and screening.

Delta belongs into G. With all its levels moved by Delta, W stays as it is, Sigma_c(w) becomes Sigma_c(w - Delta), and a level
e with the static part s = Sigma_x - v_xc has the energy

    E = x + Delta,    x = e + s - Delta + Sigma_c(x).

Delta is the shift for which the levels x hold the electrons of the mean field at mu0 and at its temperature. Then

    mu = mu0 + Delta,    E - mu = x - mu0,

and a constant in s or Sigma_c drops out of E - mu. Subtracting Delta from the energies of a run without it leaves
(Z - Z_F) Delta, 0.1 to 0.2 eV in Al, because each root carries the constant times its own pole strength Z.

To first order Delta is the mean of the on-shell shift D = s + Re Sigma_c(e) over the Fermi surface. The spread of D over it
says how well Delta is known on a mesh.

WHAT STAYS WITHOUT THE q -> 0 TERM OF A METAL. Its largest part is one constant for every filling and cancels in E - mu. What
does not cancel grows with x - e. That is small in a bulk metal: 0.02 eV within 3 eV of mu in Al, against a model of the term.
For a level of an ADSORBATE it is not, since x - e is several eV there: on small slab cells such a level stays off by some
tenths of an eV, besides the image term. mu itself, and with it a work function, is no converged number on one mesh.

A SLAB HAS THE TERM with head=True: at q = 0 the screened interaction is its average over the momenta around it
(`pbc_slab_metal`), a matrix like that of any other transfer, and Sigma_x holds the average of the bare one. The levels are taken as
flat over the cell around q = 0. Those of an adsorbate are; for those of the metal, and so for mu, the error of this is not known.

A metal slab without it has no usable levels. The levels at the Fermi surface then screen the constant part xi of the interaction at
q = 0 at zero frequency and at no other, which adds up to T xi/(x - e) to the self-energy of each level: a pole at the energy where Delta
is read. For two layers of Al(111) on a 6x6 mesh, T = 0.01 Ha, it moved mu by -26 eV.
"""
import copy
import warnings
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from pyscf.pbc.tools import madelung
from scipy.optimize import brentq
from scipy.special import expit

from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import (HARTREE_TO_EV, PBC_DLIN_SAME_LEVEL_TOL, PBC_QP_Z_MAX,
                                         PBC_OCCUPATION_THRESHOLD, PBC_QP_MU_SPREAD, PBC_QP_MU_WINDOW)
from src.Base.pyscf.kpoint_mean_field import only_levels, refuse_no_orbital, without_placeholders
from src.Base.utils.grids.analytic_continuation import PadeFit
from src.Base.utils.grids.matsubara import IRBasis, beta_from_mf, matsubara_frequencies, self_energy_range
from src.SingleReference.Periodic.pbc_casida import warn_of_missing_head
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic.pbc_head import exact_exchange_share
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, get_momentum_transfer_map, zero_transfer
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts, isdf_prepare, isdf_vq
from src.SingleReference.Periodic.pbc_isdf_gw import (BandMatrix, bosonic_to_tau, continuation_spread, fermi_level_rules, matsubara_polarizability,
                                                      self_energy_fit_ranges_k, self_energy_range_k,
                                                      second_roots, sigma_c_matsubara_levels, tau_to_fermionic, warn_of_continuation, warn_of_second_roots)
from src.SingleReference.Periodic.pbc_isdf_rpa import chemical_potential_from_mf, green_function_tau_matsubara
from src.SingleReference.Periodic.pbc_occupations import has_fermi_surface, is_metal, stacked_Lw, transition_pairs
from src.SingleReference.Periodic.pbc_rpa import check_reference_filling
from src.SingleReference.Periodic.pbc_rpa_damping import kmesh_from_kpts
from src.SingleReference.Periodic.pbc_self_energy import (GW_WITHOUT_HEAD, as_exchange_correction, fermi_surface_change,
                                                          get_exchange_minus_vxc, sigma_c_from_parts, sigma_c_matrix,
                                                          solve_rpa_all_q)
from src.SingleReference.Periodic.pbc_slab_metal import SlabScreeningReport, metal_slab
from src.Solvers.qp_equation import SampledEquation, find_qp_root


class FermiLevelUncertain(RuntimeWarning):
    """The Fermi surface of this mean field, mesh and smearing does not determine the Fermi level of the quasiparticles
    well; the message says why."""


class FermiLevelInGap(RuntimeWarning):
    """The system has no Fermi surface; the midgap of the quasiparticles stands for their Fermi level."""


@dataclass(frozen=True)
class QuasiparticleLevels:
    """Energies in Ha. `energies` (E - mu) and `weights` (pole strengths) belong to `levels`, the list of (k, n) asked for,
    and so does `continuation`, how far each energy hangs on the continuation from the imaginary axis at the shift found
    (`pbc_isdf_gw.continuation_spread`).

    mu: Fermi level of the quasiparticles, on the scale of `qp_energy_thc`. mu_mean_field: that of the mean field.
    shift: Delta, what the poles of G moved by; `ExchangeCorrection.aligned(shift)` hands it to the other functions.
    temperature: the smearing width of the mean field.
    spread: standard deviation of the on-shell shift over the Fermi surface; stars: the number of different energies that
    make it up, each counted by its weight -df/de. Both nan without a Fermi surface.
    surface: the levels (k, n) whose electrons were counted to find Delta, empty for a gap or where the nearest
    levels gave it. numerical_flags: what was flagged on the way. screening: the `SlabScreeningReport` of a slab with head=True, the Drude weight
    that this mesh has beside the true one among it. second_roots: {(k, n): [(E - mu, Z), ...]}, the other solutions of the levels whose
    choice hangs on little (`pbc_isdf_gw.second_roots`).

    With a gap, a level without a quasiparticle, no root of pole strength in (0.5, 1], has two energies. `energies` holds the root found
    for it, a satellite or one of pole strength above 1. mu, where such a level is an edge of the gap, is made with its energy with Sigma_c
    at its level of the mean field. So it can stand on the wrong side of mu, a filled one above it or an empty one below.
    `pbc_qp_hamiltonian.quasiparticle_hamiltonian` has the second energy in both places."""
    levels: list
    energies: np.ndarray
    weights: np.ndarray
    continuation: np.ndarray
    mu: float
    shift: float
    mu_mean_field: float
    temperature: float
    spread: float
    stars: float
    surface: list
    numerical_flags: list
    screening: SlabScreeningReport | None = None
    second_roots: dict = field(default_factory=dict)


def _equation(e, static, sigma, z_max=1.0):
    """x = e + static + sigma(x), sigma a real function of an array of energies."""
    return SampledEquation(lambda x: x - e - static - sigma(x), vectorized=True, z_max=z_max)


def _root(e, static, sigma, label='', z_max=1.0):
    """The quasiparticle root of x = e + static + sigma(x), sigma a real function of an array of energies."""
    return find_qp_root(_equation(e, static, sigma, z_max), e, label=label)


def fermi_surface_shift(levels, occupations, width, mu, static, sigma, z_max=1.0):
    """(Delta, D, off): the shift for which the roots of x = e + static - Delta + sigma(x) hold the electrons `occupations` at
    the Fermi level mu and the temperature `width`, the on-shell shifts D = static + sigma(e), and the electrons that are
    too many at Delta, zero unless a root jumps there.

    levels, occupations, static: arrays over the levels near mu, all others keeping their filling; sigma: one real function
    of an array of energies for each; z_max: that of `SampledEquation`. A root lies below its level for a Delta above its D and above it for one below, so
    Delta lies between the smallest and the largest D."""
    e, f = np.asarray(levels, dtype=float), np.asarray(occupations, dtype=float)
    D = np.array([s + g(np.array([x]))[0] for x, s, g in zip(e, static, sigma)])

    def excess(shift):
        x = np.array([_root(a, s - shift, g, z_max=z_max).w for a, s, g in zip(e, static, sigma)])
        x = np.where(np.isfinite(x), x, e)              # no root, which `find_qp_root` flags: the filling is kept
        return float(2.0 * expit(-(x - mu) / width).sum() - f.sum())

    low, high = float(D.min()), float(D.max())
    if excess(low) < 0.0 < excess(high):
        shift = float(brentq(excess, low, high, xtol=1e-10))
    else:                                               # one shift for all levels, to rounding, or roots that jump
        shift = float(np.average(D, weights=f * (2.0 - f) + np.finfo(float).tiny))
    return shift, D, excess(shift)


@dataclass(frozen=True)
class Alignment:
    """What `align` found. shift: Delta. D: the on-shell shifts of all levels. counted: mask of the levels whose electrons were
    counted at their quasiparticle energy, the others keeping their filling. filling: the electrons of all levels at their
    quasiparticle energies. off: electrons too many at Delta. sampled: whether the mean field has levels at its Fermi level.
    unresolved: mask of levels whose filling would change, but whose root is no quasiparticle."""
    shift: float
    D: np.ndarray
    counted: np.ndarray
    filling: np.ndarray
    off: float
    sampled: bool
    unresolved: np.ndarray


def align(levels, occupations, width, mu, static, sigma, z_max=1.0):
    """`Alignment` of all levels of a metal (1D arrays; sigma: one function each).

    The levels within PBC_QP_MU_WINDOW widths of mu are counted (`fermi_surface_shift`). Then all levels are solved with that
    shift: one from farther away whose electrons change, because its self-energy differs from that of the Fermi surface, is
    counted as well, and the shift found again, until no filling changes. Where the mean field has no level at mu, thermal
    tails are no count: the shift is read at mu from a line through D of the nearest levels on both sides, unless a level
    crosses mu with it."""
    e, f = np.asarray(levels, dtype=float), np.asarray(occupations, dtype=float)
    static = np.asarray(static, dtype=float)
    D = np.array([s + g(np.array([x]))[0] for x, s, g in zip(e, static, sigma)])
    window, sampled = np.abs(e - mu) < PBC_QP_MU_WINDOW * width, has_fermi_surface(f)
    counted = window & sampled
    while True:
        if counted.any():
            at = np.flatnonzero(counted)
            shift, _, off = fermi_surface_shift(e[at], f[at], width, mu, static[at], [sigma[i] for i in at], z_max)
        else:
            shift, off = _between_neighbours(e, f, D, mu), 0.0
        roots = [_root(a, s - shift, g, z_max=z_max) for a, s, g in zip(e, static, sigma)]
        x = np.array([r.w for r in roots])
        filling = np.where(np.isfinite(x), 2.0 * expit(-(np.where(np.isfinite(x), x, mu) - mu) / width), f)
        changed = ~counted & (np.abs(filling - f) > (PBC_OCCUPATION_THRESHOLD if counted.any() else 1.0))
        found = changed & np.array([r.quasiparticle for r in roots])
        if not found.any():
            return Alignment(shift, D, counted, np.where(changed, f, filling), off, sampled, changed)
        counted = counted | found | window


def _between_neighbours(e, f, D, mu):
    """D at mu on the line through the highest filled and the lowest empty level, each the mean over its equivalents."""
    full = f > 1.0
    low, high = e[full].max(), e[~full].min()
    below = D[full & (e > low - PBC_DLIN_SAME_LEVEL_TOL)].mean()
    above = D[~full & (e < high + PBC_DLIN_SAME_LEVEL_TOL)].mean()
    return float(below + (above - below) * np.clip((mu - low) / (high - low), 0.0, 1.0))


def _sigma_thc(mf, levels, beta, mu, coulG_fn, points, pairs=None, slab=None):
    """(Sigma_c, w): Sigma_c of the levels at mu + i w, w of both signs, over interpolation points. With `pairs`, a list of
    (k, n, m), the `BandMatrix` of the same build as the third. slab: the `MetalSlab` whose average W is at q = 0."""
    cell, kpts, e, f = mf.cell, np.asarray(mf.kpts), np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    mo = [np.asarray(c) for c in mf.mo_coeff]
    kplus, zero = get_momentum_transfer_map(cell, kpts), None
    if slab is None:
        X, V, _ = build_isdf_kpts(cell, mo, kpts, coulG_fn=coulG_fn, **points)
    else:
        fit = isdf_prepare(cell, mo, kpts, coulG_fn=coulG_fn, **points)
        X, V = fit['X'], [isdf_vq(fit, q, coulG_fn=coulG_fn) for q in range(len(kpts))]
        zero = slab.on_points(fit, V[0])
        del fit
    reach = self_energy_range_k(e, f, self_energy_fit_ranges_k(e, f, mu)[0][1], mu)
    Pi = matsubara_polarizability(X, e, f, kplus, beta, reach, plane_wave=None if slab is None else zero.plane_wave, metal=True)
    return sigma_c_matsubara_levels(X, V, Pi, e, f, kmesh_from_kpts(cell, kpts), beta, reach, levels, mu=mu, pairs=pairs, zero=zero)


def _sigma_gdf(mf, levels, beta, mu, coulG_fn, points, pairs=None, slab=None):
    """The same from the poles of the random-phase approximation over density-fitted integrals. One sum over all transfers
    for each level, or for each k-point with `pairs`, so slow: the reference for `_sigma_thc`. With `slab` the transfer zero is taken out of
    the sum and made on the imaginary axis (`_sigma_at_zero`): the average of W is no sum over the poles of one mesh."""
    if points:
        raise ValueError(f"{sorted(points)} belong to the interpolation points of route='thc'")
    d = PBCDFIntegrals.from_scf(mf.cell, mf) if coulG_fn is None else build_dfintegrals_coulG(mf, coulG_fn)
    whole_d, zero = d, 0.0
    if slab is not None:                                # integrals without the transfer zero, which then adds nothing
        d = copy.copy(d)
        d.L = [np.zeros_like(L) if q == zero_transfer(d) else L for q, L in enumerate(d.L)]
    states = solve_rpa_all_q(d)
    top = max(float(Omega.real.max()) for Omega, _, _ in states if len(Omega))
    reach = self_energy_range(only_levels(mf.mo_energy), mu, top)
    n_w = IRBasis(beta * reach, statistics='fermion').default_matsubara_sampling(positive_only=False)
    w = matsubara_frequencies(n_w, beta, 'fermion')
    if slab is not None:
        zero = _sigma_at_zero(whole_d, slab.on_integrals(whole_d), beta, mu, reach, np.concatenate([np.arange(4), n_w]))
    if pairs is not None:
        lowest = matsubara_frequencies(np.arange(4), beta, 'fermion')
        whole = np.array([sigma_c_matrix(d, states, k, mu + 1j * np.concatenate([lowest, w]), eta=0.0)
                          for k in range(d.nkpts)]) + zero
        low, adjoint = whole[:, :4], whole[:, :4].conj().swapaxes(-1, -2)
        rules = fermi_level_rules(lowest)
        at_mu = np.concatenate([np.einsum('rw,kwnm->rknm', rules[:3], 0.5 * (low + adjoint)),
                                np.einsum('rw,kwnm->rknm', rules[3:], (low - adjoint) / 2j)])
        k, n = np.array(levels).T
        return whole[k, 4:, n, n], w, BandMatrix(at_mu, np.array([whole[k, 4:, n, m] for k, n, m in pairs]))
    rho = [stacked_Lw(d, kconserv)[0] @ (X + Y) for kconserv, (_, X, Y) in zip(d.kconserv_pair, states)]
    change = fermi_surface_change(d, states, rho, d.mo_occ, partial(transition_pairs, d.mo_energy, d.mo_occ))
    out = np.array([sigma_c_from_parts(d, states, rho, k, n, mu + 1j * w, None, None, 0.0, change)
                    for k, n in levels])
    if slab is not None:
        k, n = np.array(levels).T
        out = out + zero[k, 4:, n, n]
    return out, w


def _sigma_at_zero(dfints, fitted, beta, mu, reach, n_w):
    """(nk, len(n_w), nmo, nmo), what the transfer zero adds to Sigma_c between all bands at mu + i omega_n, n in n_w, omega_n fermionic:

        Sigma_pr(tau) = -(1/nk) sum_m G_m(tau) sum_PQ L_P,pm ({W}_0(tau) - 1)_PQ L_Q,rm^* ,

    with the `pbc_slab_metal.FittedZeroTransfer` `fitted`, the transforms and the Green's function of `sigma_c_matsubara_levels`. reach: the
    largest energy (Ha) of the basis in time and frequency."""
    fermion, boson = (IRBasis(beta * reach, statistics=x) for x in ('fermion', 'boson'))
    x = fermion.default_tau_sampling()
    n_b = boson.default_matsubara_sampling(positive_only=False)
    W = bosonic_to_tau(boson, n_b, boson.u_at(x).T, fitted.correction(np.abs(matsubara_frequencies(n_b, beta, 'boson'))), beta)[0]
    e, f, nmo, out = dfints.mo_energy, dfints.mo_occ, dfints.nmo, []
    for k, L in enumerate(dfints.L[zero_transfer(dfints)]):
        sigma = np.empty((len(x), nmo, nmo), dtype=np.complex128)
        for t, tau in enumerate(0.5 * beta * (x + 1.0)):
            G = np.diag(green_function_tau_matsubara([np.eye(nmo)], e[k:k + 1], f[k:k + 1], tau, beta, mu)[0])
            sigma[t] = -np.einsum('Ppm,Prm->pr', L * G, np.tensordot(W[t], L.conj(), axes=1), optimize=True) / dfints.nkpts
        out.append(tau_to_fermionic(fermion, x, n_w, sigma.reshape(len(x), -1), beta).T.reshape(-1, nmo, nmo))
    return np.array(out)


ROUTES = {'thc': _sigma_thc, 'gdf': _sigma_gdf}


def quasiparticle_levels(mf, states=None, route='thc', exchange_minus_vxc=None, coulG_fn=None, head=False, **points):
    """`QuasiparticleLevels` of the Fermi-smeared mean field `mf`: the Fermi level mu of its G0W0 quasiparticles, and E - mu
    and the pole strength of the levels asked for.

    states: {k: [n, ...]}; None asks for mu alone.
    route: 'thc', interpolation points, for which `points` takes npoints or alpha, mesh or ke_cutoff as `qp_energy_thc` does;
    'gdf', density fitting, the slower reference.
    exchange_minus_vxc: what `get_exchange_minus_vxc(mf)` returns, whole, plus any further static term; made here if None,
    with exxdiv=None, the treatment that goes with a screened interaction without its q -> 0 term.
    coulG_fn: the Coulomb kernel of exchange and correlation; a slab needs one.
    head: for a metal slab with coulG_fn=pbc_slab_limit.make_coulG_slab(cell, kmesh) and a functional without exact exchange: the
    screened interaction at q = 0 is its average over the momenta around it (`pbc_slab_metal`). `QuasiparticleLevels.screening` says how well the
    mesh knows it. For a slab with a gap `pbc_isdf_gw.qp_energy_thc` has the term, for a bulk metal there is none.

    All levels of all k-points are solved (`align`), those of an adsorbate among them, and those whose electrons change are
    counted to find mu. The flag 'pbc_qp_mu_uncertain' says what leaves mu open by more than PBC_QP_MU_SPREAD: a mean field
    with exact exchange and an exxdiv, which puts part of the Madelung constant into its levels by their filling; a mesh and
    a smearing that leave no level at the Fermi surface; a shift that differs too much over it.

    The flag 'pbc_qp_continuation' names the levels asked for whose energy hangs on the continuation by more than
    PBC_QP_CONTINUATION_SPREAD, and what mu takes from it is not in it. The flag 'pbc_qp_second_root' names those whose equation has a
    second solution that a small change can put in the place of the one taken; `second_roots` of the result has them all.

    A system is a metal by `is_metal`, whatever the smearing. For one with a gap mu is the midgap of the quasiparticles,
    flagged 'pbc_qp_mu_in_gap', and the levels are those of `qp_energy_thc`. An edge of the gap without a quasiparticle is flagged
    'pbc_qp_mu_uncertain': its energy can lie on the wrong side of mu (`QuasiparticleLevels`).

    Read the module docstring for what the missing q -> 0 term of a metal leaves in E - mu: adsorbate levels on small slab
    cells are not usable without head=True."""
    inverse_temperature(mf, route)                      # first: a mean field that was never run has no levels to read
    asked = [(int(k), int(n)) for k, ns in (states or {}).items() for n in np.atleast_1d(ns)]
    flags = []
    with collecting(flags):
        mf = without_placeholders(mf)
        e = np.asarray(mf.mo_energy)
        for k, n in asked:
            if not (0 <= k < len(e) and 0 <= n < e.shape[1]):
                raise ValueError(f'states: there is no level {n} at k-point {k}: the k-points count from 0 to {len(e) - 1}, and the '
                                 f'levels from 0 to {e.shape[1] - 1}')
            refuse_no_orbital(e, k, n)
        held = 'slab' if exchange_minus_vxc is None else as_exchange_correction(exchange_minus_vxc, mf).exxdiv
        beta, mu0, slab = start_from_metal(mf, route, coulG_fn, head, held)
        if exchange_minus_vxc is None:
            exchange_minus_vxc = get_exchange_minus_vxc(mf, coulG_fn=coulG_fn, mesh=points.get('mesh'))
        x = as_exchange_correction(exchange_minus_vxc, mf)
        if np.shape(x.value) != e.shape or np.shape(x.shift) != e.shape:
            raise ValueError(f'exchange_minus_vxc has the shape {np.shape(x.value)} and the levels {e.shape}: hand in what '
                             'get_exchange_minus_vxc(mf) returns, one number for each level')
        sigma, w = ROUTES[route](mf, levels_there(e), beta, mu0, coulG_fn, points, slab=slab)
        return levels_from_sigma(mf, asked, beta, mu0, x, sigma, w, flags, slab)[0]


def levels_there(mo_energy):
    """[(k, n)] of all levels that are there, k-point after k-point."""
    return [(k, n) for k, level in enumerate(mo_energy) for n in np.flatnonzero(~np.isnan(level)).tolist()]


def inverse_temperature(mf, route):
    """beta of a mean field with Fermi smearing; refuses one without, run or not, and an unknown route."""
    if route not in ROUTES:
        raise ValueError(f'route={route!r}: one of {sorted(ROUTES)}')
    beta = beta_from_mf(mf)
    if beta is None:
        raise ValueError('the Fermi level of quasiparticles needs a mean field with Fermi smearing '
                         '(pyscf.pbc.scf.addons.smearing_). In an insulator any energy in the gap is one: use qp_energy_thc.')
    return beta


def start_from_metal(mf, route, coulG_fn, head=False, exxdiv=None):
    """(beta, Fermi level of the mean field, `MetalSlab` or None without `head`) of a Fermi-smeared mean field, checked. exxdiv: the convention of the
    exchange that goes with it."""
    beta = inverse_temperature(mf, route)
    if head:                                            # both ways check the filling before the Fermi level is read
        slab = metal_slab(mf, coulG_fn, exxdiv)
        return beta, chemical_potential_from_mf(mf, beta), slab
    check_reference_filling(np.asarray(mf.mo_energy, dtype=float), np.asarray(mf.mo_occ, dtype=float), mf.cell, np.asarray(mf.kpts))
    warn_of_missing_head('pbc_gw_no_head', mf.cell, np.asarray(mf.kpts), coulG_fn, GW_WITHOUT_HEAD)
    return beta, chemical_potential_from_mf(mf, beta), None


def energies_of_all(roots, real, bare, static):
    """(energies, whether each is a quasiparticle's) of the levels, without the shift of their exchange: the root of a level that has a
    quasiparticle, and for one that has none its energy with Sigma_c at the energy of the mean field. The root kept for such a level is
    a satellite, which can lie on the other side of a gap."""
    own = np.array([bool(r.quasiparticle) for r in roots])
    return np.array([r.w if r.quasiparticle else a + s + float(g(np.array([a]))[0])
                     for r, g, a, s in zip(roots, real, bare, static)]), own


def middle_of_the_gap(energies, own, filling, names):
    """(mu, bottom - top, reasons): the middle of the gap between the filled and the empty levels, and what makes it uncertain: an edge
    that is no quasiparticle, or no gap at all. own: that of `energies_of_all`; names: the (k, n) of the levels."""
    full, reasons = np.asarray(filling) > 1.0, []
    top, bottom = (int(np.flatnonzero(at)[pick(energies[at])]) for at, pick in ((full, np.argmax), (~full, np.argmin)))
    for i, what in ((top, 'highest filled'), (bottom, 'lowest empty')):
        if not own[i]:
            reasons.append(f'the {what} level, level {names[i][1]} at k-point {names[i][0]}, has no quasiparticle, and its energy is that '
                           'with the self-energy at its energy in the mean field')
    gap = float(energies[bottom] - energies[top])
    if not gap > 0.0:
        reasons.append(f'the mean field has a gap and its quasiparticles have none, they overlap by {-gap * HARTREE_TO_EV:.3f} eV: the '
                       'filling of the mean field is not theirs')
    return 0.5 * float(energies[top] + energies[bottom]), gap, reasons


def flag_uncertain(reasons):
    """The flag for a Fermi level that is not well determined, where there is a reason."""
    if reasons:
        flag('pbc_qp_mu_uncertain', 'the Fermi level of the quasiparticles is not determined to '
             f'{PBC_QP_MU_SPREAD * HARTREE_TO_EV:.2f} eV: {"; ".join(reasons)}.', FermiLevelUncertain, stacklevel=3)


def levels_from_sigma(mf, asked, beta, mu0, x, sigma, w, flags, slab=None):
    """(`QuasiparticleLevels` of the levels `asked`, [(root, Re Sigma_c on the real axis) of each]) from sigma, Sigma_c of `levels_there` at mu0 + i w, one row for each, and the `ExchangeCorrection` x (nk, nmo).
    flags: the list that `collecting` fills around this call. slab: the `MetalSlab` in sigma.

    A root of a metal is accepted with a pole strength up to PBC_QP_Z_MAX: the continuation, and for a slab the rule behind the average
    around q = 0, have weights of both signs, which can lift the Z of a quasiparticle above 1. One up to 1 goes first, a satellite last.
    For a system with a gap the bound is 1."""
    e, f = np.asarray(mf.mo_energy, dtype=float), np.asarray(mf.mo_occ, dtype=float)
    metal = is_metal(e, f, mu0, 1.0 / beta)
    z_max = PBC_QP_Z_MAX if metal or slab is not None else 1.0
    levels = levels_there(e)
    place = {level: i for i, level in enumerate(levels)}
    bare, *others = only_levels(e, x.value - x.shift, x.shift, f)
    static, c, filling = (y.ravel() for y in others)
    bare = bare.ravel()

    fits = []
    for level, values in zip(bare, sigma):              # the half of the axis on the side of mu0 where the level lies
        keep = (w < 0.0) if level < mu0 else (w > 0.0)
        fits.append(PadeFit(mu0 + 1j * w[keep], values[keep]))
    real = [lambda energy, fit=fit: fit(np.asarray(energy, dtype=complex)).real for fit in fits]

    shift, spread, stars, surface = 0.0, np.nan, np.nan, []
    before = len(flags)
    with warnings.catch_warnings():                     # what is said of levels nobody asked for is dropped
        warnings.simplefilter('ignore')
        if metal:
            got = align(bare, filling, 1.0 / beta, mu0, static, real, z_max)
        else:
            roots = [_root(a, s, g) for a, s, g in zip(bare, static, real)]
    del flags[before:]
    if metal:
        shift, surface = got.shift, [levels[i] for i in np.flatnonzero(got.counted)]
        weight = got.filling * (2.0 - got.filling)
        if not surface or weight.max() < PBC_OCCUPATION_THRESHOLD:  # no quasiparticle at mu: the nearest levels
            full = filling > 1.0
            weight = ((full & (bare > bare[full].max() - PBC_DLIN_SAME_LEVEL_TOL))
                      | (~full & (bare < bare[~full].min() + PBC_DLIN_SAME_LEVEL_TOL))).astype(float)
        spread, stars = _over_the_surface(got.D, bare, weight)
        mu = mu0 + shift + float(np.average(c, weights=weight))
        reasons = _what_leaves_it_open(
            mf, got, spread, stars, _over_the_surface(c, bare, weight)[0],
            # electrons over the density of levels, -df/de = f (2 - f)/(2 T), are an energy
            2.0 * abs(got.off) / (beta * weight.sum()))
    else:
        energies, own = energies_of_all(roots, real, bare, static)
        mu, gap, reasons = middle_of_the_gap(energies + c, own, filling, levels)
        if gap > 0.0:
            flag('pbc_qp_mu_in_gap', 'the same number of levels is filled at every k-point and none lies near the Fermi '
                 'level: the system has a gap on this mesh. Any energy in it is a Fermi level of the quasiparticles, and the '
                 'middle of the gap is returned.', FermiLevelInGap)
    flag_uncertain(reasons)
    roots = {}                                          # once more, so that what is flagged names the level
    for i in sorted({place[level] for level in asked + surface}):
        roots[i] = _root(bare[i], static[i] - shift, real[i], label=f'level {levels[i][1]} at k-point {levels[i][0]}', z_max=z_max)
    wanted = [place[level] for level in asked]
    spreads, seconds = [], []
    for i in wanted:
        halves = []

        def level(z, values, i=i, halves=halves):
            fit = PadeFit(z, values)
            halves.append(_root(bare[i], static[i] - shift, lambda energy: fit(np.asarray(energy, dtype=complex)).real, z_max=z_max).w)
            return halves[-1]

        spreads.append(continuation_spread(fits[i].z, fits[i].f, level, roots[i].w))
        seconds.append([(x + shift + c[i] - mu, z) for x, z in
                        second_roots(_equation(bare[i], static[i] - shift, real[i], z_max), bare[i], roots[i], halves)])
    warn_of_continuation(asked, spreads)
    energies = np.array([roots[i].w + shift + c[i] for i in wanted], dtype=float) - mu
    weights = np.array([roots[i].z for i in wanted], dtype=float)
    seconds = warn_of_second_roots(asked, energies, weights, seconds, bare[wanted] - mu0)
    found = [(roots[i], real[i]) for i in wanted]
    return QuasiparticleLevels(
        levels=asked, energies=energies, weights=weights, continuation=np.array(spreads), mu=mu, shift=shift,
        mu_mean_field=float(mu0), temperature=1.0 / beta, spread=spread, stars=stars, surface=surface,
        numerical_flags=list({(entry['flag'], entry['message']): entry for entry in flags}.values()),
        screening=None if slab is None else slab.report, second_roots=seconds), found


def _over_the_surface(values, levels, weight):
    """(standard deviation of `values` with the weights `weight`, effective number of different `levels`): equivalent
    k-points have one energy and count as one sample."""
    mean = np.average(values, weights=weight)
    order = np.argsort(levels)
    new = np.flatnonzero(np.diff(levels[order]) > PBC_DLIN_SAME_LEVEL_TOL) + 1
    share = np.array([part.sum() for part in np.split(weight[order], new)])
    return (float(np.sqrt(np.average((values - mean) ** 2, weights=weight))), float(share.sum() ** 2 / (share ** 2).sum()))


def _what_leaves_it_open(mf, got, spread, stars, mixed, missed):
    """The reasons, in words, why the Fermi surface leaves the `Alignment` open by more than PBC_QP_MU_SPREAD: `spread` and
    `stars` of `_over_the_surface`, the spread `mixed` of the shift that the exchange itself brings, the energy `missed` that
    stands for electrons not met, and what the mean field and the alignment say of themselves."""
    reasons, share, exxdiv = [], exact_exchange_share(mf), getattr(mf, 'exxdiv', None)
    if share != 0.0 and exxdiv is not None:
        reasons.append(f'the mean field holds exact exchange with exxdiv={exxdiv!r}, which lowers its levels by their filling, up to '
                       f'{abs(share) * madelung(mf.cell, mf.kpts) * HARTREE_TO_EV:.2f} eV, so that no single shift moves its Fermi '
                       'surface; use a functional without exact exchange, or exxdiv=None')
    elif mixed > PBC_QP_MU_SPREAD:
        reasons.append(f'the exchange moves the levels at the Fermi surface by amounts that differ by {mixed * HARTREE_TO_EV:.3f} eV')
    if not got.sampled:
        reasons.append('k-mesh and smearing leave no level at the Fermi surface, and the shift comes from the nearest levels, '
                       f'with a standard deviation of {spread * HARTREE_TO_EV:.3f} eV; use a finer k-mesh or a wider smearing')
    elif stars < 1.5:
        reasons.append('a single energy makes up the Fermi surface, so that the spread of the shift is unknown; use a finer k-mesh')
    elif spread / np.sqrt(stars) > PBC_QP_MU_SPREAD:
        reasons.append(f'the quasiparticle shift has a standard deviation of {spread * HARTREE_TO_EV:.3f} eV over {stars:.1f} '
                       'energies; use a finer k-mesh')
    if missed > PBC_QP_MU_SPREAD:
        reasons.append(f'the electron number is met to {missed * HARTREE_TO_EV:.3f} eV only, since a root jumps')
    if got.unresolved.any():
        reasons.append(f'{int(got.unresolved.sum())} levels have their strongest root on the other side of the Fermi level, but no '
                       'quasiparticle there; they were counted with the filling of the mean field')
    return reasons
