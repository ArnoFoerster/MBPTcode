"""Occupations and the occupation-weighted transition space: (f_m - f_n) and
smearing.

An INTEGER occupied count -- `PBCDFIntegrals.nocc` is
`(mo_occ > 1e-8).sum(axis=1)` -- gives the rectangle nocc[ki] x nvirt[ki] of
transitions. For a metal that is
the wrong object, and not by a little: on a Li monolayer with 0.5 eV Fermi
smearing the collapsed count comes out as 8, 9, 10 or 12 depending on the
k-point, so the rectangle is not even the same shape at every k, and every
transition INSIDE the partially filled band -- which is where a metal's
low-energy response lives -- is either counted with weight one or dropped
entirely.

The decision this module rests on, settled by measurement
--------------------------------------------------------
A metal forces a choice between a Hermitian formulation with an explicit
regularization and a non-Hermitian Casida: with fractional occupations the
sqrt(f_i - f_a) factor approaches zero and can change sign within the
partially filled band.

The sign change is real, and it is a property of keeping a FIXED occ/virt
partition rather than of fractional occupations as such. Take each transition
instead as an ORDERED PAIR (m, n) with f_m > f_n and the weight is positive by
construction. What then decides the formulation is whether the ENERGY
difference is positive on that same set, because the Casida squaring trick
needs A - B = diag(e_n - e_m) positive definite. It is, provided

    f is a monotone non-increasing function of e ,

which Fermi-Dirac occupations at a single chemical potential satisfy
identically. Measured on a Li monolayer (gth-dzvp, 28 orbitals, dimension=2)
at 3x3 and 4x4 with sigma = 0.02 and 0.005 Ha: **zero** monotonicity
violations out of 447 steps, and **zero** of 67028 ordered pairs across all
k-pairs with e_n <= e_m. So the Hermitian route survives, the squaring trick
survives with it, and the regularization needed is a threshold on the
OCCUPATION difference rather than on the energy.

That threshold is close to free. Discarding pairs with f_m - f_n below 1e-4
removes about 45% of the pairs and 0.0008% of the total weight, so it is a
sparsity mechanism as much as a safeguard: the occupation-weighted transition
space, which is nmo^2 rather than nocc*nvirt before pruning, comes out no
larger than the integer one after it.

`check_occupation_monotonic` verifies the assumption rather than trusting it,
because everything else here depends on it and a violation would silently
produce a negative A - B, which the solver would then clip into nonsense.

Conventions
-----------
pyscf's `mo_occ` runs 0..2 for a restricted calculation, i.e. it already
carries the spin factor, so no separate factor of two appears below. With
occupations of 0 or 2 every pair is an occupied-virtual one with weight 2, so a
gapped system needs no separate integer route.

This module holds the occupations and the transition space; the response built
on it is in pbc_casida (Pi0, the Casida blocks, W) and the self-energy in
pbc_self_energy.

A level that is NaN is a place without an orbital, at a k-point where the mean field
kept fewer than at another (`Base.pyscf.kpoint_mean_field`). It is in no pair, no
range and no count here.
"""
import numpy as np

from src.Base.numerics.constants import (INTEGER_OCCUPATION_TOL,
                                         PBC_OCCUPATION_THRESHOLD,
                                         PBC_QP_MU_WINDOW,
                                         PBC_STATIC_FILLING_CUT,
                                         PBC_THERMAL_BOSON_RATIO)
from src.Base.pyscf.kpoint_mean_field import only_levels, without_placeholders


def fermi_level(mo_energy, sigma, nelectron, nkpts=None, method='fermi'):
    """The chemical potential that puts `nelectron` in the cell, by root-find.

        (1/N_k) sum_k sum_m f((eps_m^k - mu)/sigma) = nelectron

    THE ONLY DEFENSIBLE mu FOR A METAL, and worth having because the two
    obvious shortcuts are both wrong, measured on a Li monolayer against this:

      * `mf.get_fermi()` is off by **0.1 to 1.5 eV** at every point tested. It
        is not the smearing chemical potential and must not be used as one.
      * `chemical_potential`'s heuristic -- the mean of the partially
        occupied eigenvalues, falling back to midgap -- is excellent while
        NOTHING is partially occupied (<= 7 meV, since a Fermi-Dirac mu does
        sit in the gap there) and degrades precisely in the regime it exists
        for: **+97 meV** on a 4x4 mesh with 8 partial states, **+1360 meV** at
        sigma = 0.05.

    So the heuristic is not a cheap version of this; it is a different quantity
    that happens to agree when the system is not really metallic. Verified the
    other way round too: Fermi-Dirac at the mu returned here reproduces pyscf's
    own `mo_occ` to 8.7e-13.

    In a gap that is wide against sigma the count does not depend on mu to
    rounding, and the root search stops anywhere on the flat stretch. The
    midgap is returned there.
    """
    from scipy.optimize import brentq

    e = np.asarray(mo_energy, dtype=float)
    nk = e.shape[0] if (nkpts is None and e.ndim > 1) else (nkpts or 1)
    e = only_levels(e)
    if method != 'fermi':
        raise NotImplementedError(
            f"smearing method {method!r}: only Fermi-Dirac is inverted here. A "
            f"Gaussian or Methfessel-Paxton occupation is not a temperature "
            f"and its 'mu' is a different object -- see matsubara.beta_from_mf, "
            f"which refuses the same case.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    def excess(mu):
        return (2.0 / (1.0 + np.exp((e - mu) / sigma))).sum() / nk - nelectron

    lo, hi = float(e.min()) - 50.0 * sigma, float(e.max()) + 50.0 * sigma
    if excess(lo) > 0 or excess(hi) < 0:
        raise ValueError(
            f"no chemical potential in [{lo:.4f}, {hi:.4f}] gives "
            f"{nelectron} electrons (range spans {excess(lo) + nelectron:.3f} "
            f"to {excess(hi) + nelectron:.3f}) -- the orbital set cannot hold "
            f"the requested count.")
    mu = float(brentq(excess, lo, hi, xtol=1e-14, rtol=1e-15))
    below = e < mu
    if below.any() and not below.all():
        midgap = 0.5 * (float(e[below].max()) + float(e[~below].min()))
        if abs(excess(midgap)) <= 4.0 * np.finfo(float).eps * nelectron:
            return midgap
    return mu


def frontier_states(mo_occ_k):
    """The states next to half filling at one k-point: the highest one filled
    with more than one electron and the lowest one with at most one.

    With a gap these are HOMO and LUMO there, whatever tail a smearing leaves in
    them. In a metal they are the levels below and above mu at this k-point,
    which are no band edges. Where all levels lie on one side the list has one entry.
    A level at exactly half filling may fall on either side by rounding: name the
    states then.
    """
    f = np.asarray(mo_occ_k, dtype=float)
    n = int((f > 1.0).sum())
    return [m for m in (n - 1, n) if 0 <= m < len(f)]


def is_fermi_smearing(mf):
    """True when the smearing of `mf` is Fermi-Dirac or it names none. The name is
    compared without case, as pyscf does; pyscf fills any other name as Gaussian."""
    return str(getattr(mf, 'smearing_method', 'fermi')).lower() == 'fermi'


def fermi_level_from_mf(mf):
    """`fermi_level` for a Fermi-smeared mean field, or None if not smeared.

    The electron number is the one `mf.mo_occ` holds. `cell.nelectron` is
    another number in three cases: pyscf fills (N + 1) // 2 orbitals of each
    spin when the count N of the whole mesh is odd, it takes the charge of a
    cell off once per mesh, and with `mu0` it fixes mu and lets the count go.

    Refuses a Gaussian width for the same reason `matsubara.beta_from_mf`
    does: a broadening parameter is not a temperature, so inverting it as one
    would return a number with no thermodynamic meaning.
    """
    sigma = getattr(mf, 'sigma', None)
    if not sigma:
        return None
    if not is_fermi_smearing(mf):
        raise NotImplementedError(
            f"mf carries smearing_method={mf.smearing_method!r}; only "
            f"Fermi-Dirac defines the chemical potential this inverts.")
    mf = without_placeholders(mf)
    e = np.asarray(mf.mo_energy)
    nelectron = float(np.asarray(mf.mo_occ).sum()) / e.shape[0]
    return fermi_level(e, sigma, nelectron, nkpts=e.shape[0])


def is_integer_occupation(mo_occ, tol=INTEGER_OCCUPATION_TOL):
    """True when every occupation is (numerically) 0 or 2."""
    f = np.asarray(mo_occ, dtype=float)
    return bool(np.all((np.abs(f) < tol) | (np.abs(f - 2.0) < tol)))


def has_fermi_surface(mo_occ):
    """Whether a level is partly filled by more than a smearing tail.

    Such a level makes pairs of equal filling and no energy, with itself at zero
    transfer and with a degenerate one at others, which `transition_pairs` leaves
    out. A pair m -> n of excitation energy Omega has n_B(Omega) (f_m - f_n)/2 of
    thermal weight, and that is (f_n/2)(1 - f_m/2) also where the two factors are
    infinity and zero. The bar is what a full pair has at PBC_THERMAL_BOSON_RATIO
    widths, n_B there."""
    f = 0.5 * np.asarray(mo_occ, dtype=float)
    return bool((f * (1.0 - f)).max() * np.expm1(PBC_THERMAL_BOSON_RATIO) > 1.0)


def is_metal(levels, occupations, mu, width):
    """Whether the levels (nk, nmo) are those of a metal: the number filled with more than one electron changes with k, or a
    level lies within PBC_QP_MU_WINDOW smearing widths of mu. A narrow smearing on a coarse mesh leaves a metal without
    any level at its Fermi surface; the changing number still tells it from an insulator."""
    filled = (np.asarray(occupations) > 1.0).sum(axis=1)
    return bool(np.ptp(filled) > 0 or np.abs(only_levels(levels) - mu).min() < PBC_QP_MU_WINDOW * width)


def smearing_width(mo_energy, mo_occ):
    """The width (Ha) of the Fermi function that `mo_occ` takes at `mo_energy`, from
    ln(2/f - 1) = (e - mu)/width at the lowest and the highest partly filled level.
    nan where fewer than two different levels are partly filled."""
    e, f = (np.asarray(x, dtype=float).ravel() for x in (mo_energy, mo_occ))
    partly = (f > INTEGER_OCCUPATION_TOL) & (f < 2.0 - INTEGER_OCCUPATION_TOL)
    if not partly.any():
        return float('nan')
    e, x = e[partly], np.log(2.0 / f[partly] - 1.0)
    low, high = np.argmin(e), np.argmax(e)
    if x[high] <= x[low]:
        return float('nan')
    return float((e[high] - e[low]) / (x[high] - x[low]))


def fermi_width(mo_energy, mo_occ, mf=None):
    """The temperature (Ha) whose Fermi function of `mo_energy` the occupations are: 0
    for occupations of 2 and 0, nan where they are no Fermi function, to within
    PBC_OCCUPATION_THRESHOLD. A mean field `mf` that names its smearing is believed:
    a Fermi width is the temperature, any other smearing has none, however well a
    Fermi function fits the few levels it leaves partly filled. Without such a mean
    field the width is read from the occupations (`smearing_width`)."""
    if is_integer_occupation(mo_occ):
        return 0.0
    e, f = (np.asarray(x, dtype=float).ravel() for x in only_levels(mo_energy, mo_occ))
    named = getattr(mf, 'sigma', None)
    if named and not is_fermi_smearing(mf):
        return float('nan')
    width = float(named) if named else smearing_width(e, f)
    if not width > 0.0:
        return float('nan')
    middle = np.argmin(np.abs(f - 1.0))
    x = np.log(2.0 / f[middle] - 1.0) + (e - e[middle]) / width
    off = np.abs(f - 2.0 / (1.0 + np.exp(np.clip(x, -700.0, 700.0)))).max()
    return width if off <= PBC_OCCUPATION_THRESHOLD else float('nan')


def occupied_counts(mo_occ):
    """Occupied count per k of a closed-shell insulator whose occupied orbitals come first."""
    mo_occ = np.asarray(mo_occ)
    nocc = (mo_occ > 1.0).sum(axis=1)
    if any(np.abs(occ - 2.0 * (np.arange(len(occ)) < n)).max() > 0 for occ, n in zip(mo_occ, nocc)):
        raise ValueError('occupations must be 2 then 0 at every k-point (closed-shell insulator)')
    return nocc


def check_occupation_monotonic(mo_energy, mo_occ, tol=1e-9, raise_on_fail=True):
    """Verify f is a non-increasing function of e over the whole k-set.

    This is the assumption that lets the Hermitian formulation work: ordering a
    transition so its occupation difference is positive must also make its
    energy difference positive, and that is exactly monotonicity. Fermi-Dirac
    occupations at one chemical potential satisfy it by construction, so a
    violation means the occupations did not come from one -- a hand-set
    configuration, a constrained or excited-state occupation, or two k-points
    converged to different chemical potentials.

    Returns the list of violating (energy, energy, occ, occ) tuples; raises by
    default, because the consequence downstream is a negative entry in
    A - B that the Casida solver would clip rather than reject.
    """
    e, f = (np.asarray(x, dtype=float).ravel() for x in only_levels(mo_energy, mo_occ))
    order = np.argsort(e, kind='stable')
    es, fs = e[order], f[order]
    rises = np.where(np.diff(fs) > tol)[0]
    bad = [(float(es[i]), float(es[i + 1]), float(fs[i]), float(fs[i + 1]))
           for i in rises]
    if bad and raise_on_fail:
        e0, e1, f0, f1 = bad[int(np.argmax([b[3] - b[2] for b in bad]))]
        raise ValueError(
            f"occupations are not a monotone function of orbital energy: "
            f"{len(bad)} rising step(s), the worst at e = {e0:.6f} -> {e1:.6f} "
            f"with f = {f0:.6f} -> {f1:.6f}. The occupation-weighted Casida "
            f"construction here orders each transition so that f_m > f_n and "
            f"relies on that implying e_n > e_m, which is what keeps A - B "
            f"positive definite and the squaring trick valid. Occupations from "
            f"Fermi-Dirac smearing at a single chemical potential always "
            f"satisfy it; these do not, so they need the non-Hermitian "
            f"formulation instead.")
    return bad


def transition_pairs(mo_energy, mo_occ, ki, ka,
                     threshold=PBC_OCCUPATION_THRESHOLD):
    """Ordered transitions (m @ ki -> n @ ka) with f_m > f_n, above threshold.

    Returns (m_idx, n_idx, weight, gap) with weight = f_m - f_n > 0 and
    gap = e_n - e_m. Every pair of orbitals appears at most once: the ordering
    is what makes the weight positive, and the reversed pair carries the same
    physics with both signs flipped. A place without an orbital (NaN) is in none.
    """
    e = np.asarray(mo_energy, dtype=float)
    f = np.asarray(mo_occ, dtype=float)
    w = f[ki][:, None] - f[ka][None, :]
    gap = e[ka][None, :] - e[ki][:, None]
    keep = (w > threshold) & ~np.isnan(gap)
    m_idx, n_idx = np.nonzero(keep)
    return m_idx, n_idx, w[keep], gap[keep]


def fermi_surface_pairs(mo_energy, mo_occ, ki, ka, width, transitions):
    """The ordered pairs (m @ ki, n @ ka) that are a transition in neither direction,
    equally filled to within the threshold of `transition_pairs`, with their static
    response.

    transitions(k1, k2) lists the pairs that the response at hand counts from k1 to k2,
    as `transition_pairs` does. What it lists is left out here, so that no pair is
    counted twice or missed, whatever threshold the lists were made with.

    Returns (m_idx, n_idx, g), g = (f_m - f_n)/(e_n - e_m), which is -df/de =
    f (2 - f)/(2 T) for equal energies; T = `width` is that of the Fermi function that
    the occupations are (`fermi_width`). At a frequency nu != 0 such a pair has
    g D^2/(nu^2 + D^2), D its energy, and is left out for good; at nu = 0 it has g.
    A level pairs with itself at zero transfer. Every pair stands in both orders, at
    ki and at another k-point, so a sum over all ki counts each once per order. Two
    full or two empty levels have g = 0 and are not listed.

    With h = f/2 and x = |D|/T the difference is h(lower) (1 - h(upper)) (1 - e^-x),
    which loses no digits."""
    e, h = np.asarray(mo_energy, dtype=float), 0.5 * np.asarray(mo_occ, dtype=float)
    equal = np.ones((h.shape[1], h.shape[1]), dtype=bool)
    m_idx, n_idx = transitions(ki, ka)[:2]
    equal[m_idx, n_idx] = False
    n_idx, m_idx = transitions(ka, ki)[:2]
    equal[m_idx, n_idx] = False
    D = e[ka][None, :] - e[ki][:, None]
    room = np.where(D >= 0.0, h[ki][:, None] * (1.0 - h[ka][None, :]), h[ka][None, :] * (1.0 - h[ki][:, None]))
    m_idx, n_idx = np.nonzero(equal & (room > np.finfo(float).eps) & ~np.isnan(D))
    x = np.abs(D[m_idx, n_idx]) / width
    small = x < 1e-12
    slope = np.where(small, 1.0, -np.expm1(-x) / np.where(small, 1.0, x))
    return m_idx, n_idx, 2.0 * room[m_idx, n_idx] * slope / width


def screening_occupation(half):
    """F of the filling h = f/2, both from 0 to 1: the filling that levels have in the static screened interaction of a metal.

    A Fermi function never ends. A level of a molecule beside a metal, six widths above the chemical potential and empty for every
    purpose, is flat, so all of its k-points add their -df/de, and at zero frequency it screens its own charge. F is 0 below the filling
    c = PBC_STATIC_FILLING_CUT, 5.3 widths away, and 1 above 1 - c, linear between 3 c and 1 - 3 c. In between its slope rises as
    3 t^2 - 2 t^3, t = (h - c)/(2 c), so that its second derivative is continuous, and the response of a level, which holds the first, has no corner
    where a level comes in as the atoms move. F(1 - h) = 1 - F(h), so electrons and holes are treated alike, and F runs from 0 to 1, so that a constant density of
    levels keeps its response. For any other density the change falls as the square of the width."""
    c, h = PBC_STATIC_FILLING_CUT, np.asarray(half, dtype=float)
    low, slope = np.minimum(h, 1.0 - h), 1.0 / (1.0 - 4.0 * c)
    t = np.clip(0.5 * (low - c) / c, 0.0, 1.0)
    F = np.where(low < 3.0 * c, 2.0 * c * slope * t ** 3 * (1.0 - 0.5 * t), 0.5 - slope * (0.5 - low))
    return np.where(h > 0.5, 1.0 - F, F)


def _screening_slope(half):
    """dF/dh of `screening_occupation`."""
    c, low = PBC_STATIC_FILLING_CUT, np.minimum(half, 1.0 - half)
    t = np.clip(0.5 * (low - c) / c, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t) / (1.0 - 4.0 * c)


def static_level_response(half, width):
    """-2 dF/de of a level of filling h = f/2, F of `screening_occupation`: its response with itself at zero frequency in W."""
    half = np.asarray(half, dtype=float)
    return 2.0 * _screening_slope(half) * half * (1.0 - half) / width


def static_screening_pairs(mo_energy, mo_occ, ki, ka, width, transitions):
    """The ordered pairs (m @ ki, n @ ka) whose response at zero frequency in the screened interaction of a metal is another than
    `transitions` gives it, and by how much: (m_idx, n_idx, change), of either sign.

    The response of a pair is 2 (F_m - F_n)/(e_n - e_m), F of `screening_occupation`, and its limit -2 dF/de for equal energies.
    transitions(k1, k2) lists the pairs that the response at hand counts, each with (f_m - f_n)/(e_n - e_m), as in `fermi_surface_pairs`,
    where the arguments are explained. The sum over all ki counts each pair once per order.

    This is for W alone. The Green's function keeps its Fermi function, and so does the grand potential of the RPA, whose static
    term is part of a sum over frequencies (`fermi_surface_pairs`)."""
    e, h = np.asarray(mo_energy, dtype=float), 0.5 * np.asarray(mo_occ, dtype=float)
    F, D = screening_occupation(h), e[ka][None, :] - e[ki][:, None]
    counted = np.zeros(D.shape)
    m_idx, n_idx, weight, gap = transitions(ki, ka)
    counted[m_idx, n_idx] = weight / gap
    n_idx, m_idx, weight, gap = transitions(ka, ki)
    counted[m_idx, n_idx] = weight / gap
    # between levels closer than 1e-5 widths the slope at their mean filling, which is off by the square of that
    near, middle = np.abs(D) < 1e-5 * width, 0.5 * (h[ki][:, None] + h[ka][None, :])
    change = np.where(near, static_level_response(middle, width), 2.0 * (F[ki][:, None] - F[ka][None, :]) / np.where(near, 1.0, D)) - counted
    m_idx, n_idx = np.nonzero(np.abs(change) > 1e-13 * (1.0 / width + counted))
    return m_idx, n_idx, change[m_idx, n_idx]


def static_screening_change(dfints, kconserv, mo_energy, mo_occ, width, transitions):
    """(naux, naux) what the pairs of `static_screening_pairs` of all ki add to the static polarizability of a transfer."""
    naux = dfints.Lblock(0, kconserv[0]).shape[0]
    out = np.zeros((naux, naux), dtype=np.complex128)
    for ki in range(dfints.nkpts):
        m, n, change = static_screening_pairs(mo_energy, mo_occ, ki, kconserv[ki], width, transitions)
        L = dfints.Lblock(ki, kconserv[ki])[:, m, n]
        out -= (L * change) @ L.conj().T / dfints.nkpts
    return out


def stacked_fermi_surface(dfints, kconserv, mo_energy, mo_occ, width, transitions):
    """S[L, t] = sqrt(g_t) L^{ki,ka}[L, m, n] over the `fermi_surface_pairs` of all
    ki; the static response of the pairs is -S S^H / nk. None without such pairs, as
    for occupations of 2 and 0, or without a temperature. Levels and occupations are those
    of `levels_of`, which the caller asks."""
    if not width > 0.0:
        return None
    out = []
    for ki in range(dfints.nkpts):
        m, n, g = fermi_surface_pairs(mo_energy, mo_occ, ki, kconserv[ki], width, transitions)
        if len(m):
            out.append(dfints.Lblock(ki, kconserv[ki])[:, m, n] * np.sqrt(g))
    return np.concatenate(out, axis=1) if out else None


def _of_orbitals(none, values, of_none, what):
    """`values` with one number for each place of the mask `none`, and `of_none` at the places without an orbital."""
    values = np.asarray(values)
    if values.shape != none.shape:
        raise ValueError(f'levels and occupations need one number for each orbital of each k-point: the shape is '
                         f'{values.shape}, that of the orbitals {none.shape}')
    if np.any(np.isnan(values) & ~none):
        raise ValueError(f'{what} that has an orbital is no number (NaN)')
    return np.where(none, of_none, values) if none.any() else values


def levels_of(dfints, mo_energy=None, mo_occ=None):
    """(levels, occupations) for the orbitals of the integrals, by default their own. At a place without an orbital they are
    NaN and 0, whatever stands there. A level that has an orbital and is no number is refused, and so is another shape."""
    none = np.isnan(dfints.mo_energy)
    return (dfints.mo_energy if mo_energy is None else _of_orbitals(none, mo_energy, np.nan, 'a level'),
            dfints.mo_occ if mo_occ is None else _of_orbitals(none, mo_occ, 0.0, 'the occupation of a level'))


def levels_of_orbitals(orbitals, mo_energy, mo_occ):
    """`levels_of` for orbitals[k], one column for each level: coefficients, or values at points. A column of zeros is a
    place without an orbital. Functions that take such arrays call it once, before they read a level."""
    none = np.array([~np.any(c, axis=0) for c in orbitals])
    return _of_orbitals(none, mo_energy, np.nan, 'a level'), _of_orbitals(none, mo_occ, 0.0, 'the occupation of a level')


def transition_layout(dfints, kconserv, mo_energy=None, mo_occ=None,
                      threshold=PBC_OCCUPATION_THRESHOLD):
    """Per-k transition lists and flat offsets for one momentum transfer.

    The space is ragged -- a different number of transitions survives at each k --
    which is the point: with a metal the integer nocc is not even the same at
    every k-point. `mo_energy` and `mo_occ` are read by `levels_of`.
    """
    mo_energy, mo_occ = (np.asarray(x, dtype=float) for x in levels_of(dfints, mo_energy, mo_occ))

    pairs, sizes = [], []
    for ki in range(dfints.nkpts):
        p = transition_pairs(mo_energy, mo_occ, ki, kconserv[ki],
                             threshold=threshold)
        pairs.append(p)
        sizes.append(len(p[0]))
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    return pairs, offsets, int(offsets[-1])


def stacked_Lw(dfints, kconserv, mo_energy=None, mo_occ=None,
               threshold=PBC_OCCUPATION_THRESHOLD, weight_unit=1.0):
    """Mtilde[L, t] = sqrt((f_m - f_n) / weight_unit) L^{ki,ka}[L, m, n],
    stacked over k.

    Folding the root of the weight into the three-center factor makes the
    occupation weighting invisible downstream: Mtilde^H Mtilde is the
    weight-scaled coupling of the Casida blocks. weight_unit 1 is the RPA's,
    whose prefactor is then 1/nk. weight_unit 2 is the BSE's, with 2/nk: the
    root is exactly 1 for a pair 2 -> 0, so a gap keeps its numbers.

    Returns (Mtilde, pairs, offsets, N, weight, gap) with `weight` and `gap`
    flattened over the same layout.
    """
    pairs, offsets, N = transition_layout(dfints, kconserv, mo_energy, mo_occ,
                                          threshold)
    naux = dfints.Lblock(0, kconserv[0]).shape[0]
    M = np.zeros((naux, N), dtype=np.complex128)
    weight = np.zeros(N)
    gap = np.zeros(N)
    for ki in range(dfints.nkpts):
        m_idx, n_idx, w, g = pairs[ki]
        if not len(m_idx):
            continue
        L = dfints.Lblock(ki, kconserv[ki])           # (naux, nmo, nmo)
        scale = np.sqrt(w / weight_unit)
        M[:, offsets[ki]:offsets[ki + 1]] = L[:, m_idx, n_idx] * scale[None, :]
        weight[offsets[ki]:offsets[ki + 1]] = w
        gap[offsets[ki]:offsets[ki + 1]] = g
    return M, pairs, offsets, N, weight, gap


class PairBlock:
    """The pairs (m, n) of one k-point inside the smallest rectangle of levels
    that holds them all: the slices `holes` and `electrons`, the position
    `index` of each pair in the rectangle flattened with n fastest, and
    `scale` = sqrt((f_m - f_n) / 2). With occupations of 2 and 0 the rectangle
    is occupied x virtual, `index` counts it through and `scale` is 1."""

    def __init__(self, m_idx, n_idx, weight):
        self.holes = slice(int(m_idx.min()), int(m_idx.max()) + 1)
        self.electrons = slice(int(n_idx.min()), int(n_idx.max()) + 1)
        self.shape = (self.holes.stop - self.holes.start,
                      self.electrons.stop - self.electrons.start)
        self.index = ((m_idx - self.holes.start) * self.shape[1]
                      + n_idx - self.electrons.start)
        self.scale = np.sqrt(weight / 2.0)

    def amplitudes(self, V):
        """scale V on the rectangle, (holes, electrons, state), zero off the pairs,
        for the rows V (pair, state) of this k-point."""
        out = np.zeros_like(V, shape=(self.shape[0] * self.shape[1], V.shape[1]))
        out[self.index] = self.scale[:, None] * V
        return out.reshape(self.shape + (V.shape[1],))


def pair_blocks(pairs):
    """The `PairBlock` of every k-point of a `transition_layout`, None where no
    pair starts."""
    return [PairBlock(m, n, w) if len(m) else None for m, n, w, _ in pairs]


def split_transition_window(mo_energy, occupied):
    """(e_min, e_max) of the transitions across a FIXED occupied/virtual split,
    over all k-points: smallest virtual minus largest occupied (the
    fundamental, possibly indirect, gap) and largest virtual minus smallest
    occupied. `occupied` is a boolean mask shaped like mo_energy, or an
    integer count applied at every k-point. Defined for a gap; for a metal
    use `transition_window`.
    """
    e = np.asarray(mo_energy)
    if np.ndim(occupied) == 0:
        occupied = np.arange(e.shape[-1]) < occupied
    occ = np.broadcast_to(occupied, e.shape)
    e_occ, e_vir = only_levels(e[occ]), only_levels(e[~occ])
    return e_vir.min() - e_occ.max(), e_vir.max() - e_occ.min()


def transition_window(mo_energy, mo_occ, threshold=PBC_OCCUPATION_THRESHOLD):
    """(e_min, e_max) over the OCCUPATION-WEIGHTED transition set, all k-pairs.

    The window an imaginary-frequency grid should be scaled by. Every grid in
    `Base/utils/grids/grids.py` is keyed on e_min, and without `mo_occ` that comes
    from `split_transition_window`, which applies ONE integer occupied count
    at every k-point. For a metal that boundary is an artifact, and it fails in
    two different ways depending on how ragged the collapse happens to be.
    Measured on a Li monolayer at 3x3 with sigma = 0.02 Ha:

      gth-dzvp: per-k nocc is [8, 9, 11], so one global count gives
        e_min = -0.0418 Ha -- NEGATIVE, and grids.py raises. This is the loud
        case: the run stops until a beta is supplied.
      gth-szv:  per-k nocc is [3, 4], and the same construction gives
        e_min = +0.0888 Ha -- positive, plausible, and fictitious, against an
        honest 0.0673. Nothing raises. The grid is simply mis-scaled, silently.

    So the guard is necessary and not sufficient, and which failure a given
    system shows is an accident of its basis. This function returns the honest
    window instead, over the occupation-weighted transition set. At finite
    temperature `matsubara.thermal_e_min` then floors it at pi/beta, which for
    the dzvp case is what actually sets the scale: the honest 0.0019 Ha lies
    well below pi/beta = 0.0628 Ha.
    """
    e = np.asarray(mo_energy, dtype=float)
    f = np.asarray(mo_occ, dtype=float)
    nk = e.shape[0]
    lo, hi = np.inf, 0.0
    for k1 in range(nk):
        for k2 in range(nk):
            _, _, _, gap = transition_pairs(e, f, k1, k2, threshold=threshold)
            if gap.size:
                lo = min(lo, float(gap.min()))
                hi = max(hi, float(gap.max()))
    if not np.isfinite(lo):
        raise ValueError(
            "no transition carries occupation weight above the threshold, so "
            "there is no window to scale a frequency grid by. Either the "
            "system has no partially occupied states and every band is full, "
            "or the threshold is too large.")
    return lo, hi
