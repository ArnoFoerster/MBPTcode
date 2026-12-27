"""The fold of the pairs into the diabats as a function of energy
(`src.fragments.spectral_fold`), on model matrices.

* A level coupled to the end of a long chain has the closed A(z) of the
  half-infinite one: sign, factor pi and broadening of J, and its total.
* The integral and the first moment of J are those of the matrix, and the near
  and the far part divide them by the window: no pair is lost or counted twice.
* The full BSE has J negative at negative energies.
* With the window below all pairs the fold is the static one of
  `src.fragments.partition`: A_eff, slope and Z.
* A(z) with Omega inside the pairs is that of the dense resolvent
  P^+ S (z S - K)^-1 S P, which knows no projector, for real symmetric and
  complex Hermitian matrices and for the full BSE.
* The propagator does not depend on the window but for the second-order rest of
  the far part, which is known in closed form and falls as the window grows.
* The two checks in the place of the static fold's guard, every flag, every
  refusal, and ranks whose diabats differ by rounding.

Run: python tests/test_spectral_fold.py, or under pytest.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from scipy.linalg import eigh, null_space

from src.Base.utils.parallel.mpi_grid import distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.fragments import spectral_fold as module
from src.fragments.localization import FragmentOrbitals
from src.fragments.partition import FragmentPartition
from src.fragments.spectral_fold import (PoleSum, coupling_spectrum,
                                         spectral_fold, split, window)

KINDS = ('real', 'complex', 'full')
OMEGA0 = 0.16


def dagger(x):
    return np.swapaxes(np.conj(x), -1, -2)


def largest(x):
    return float(np.abs(x).max())


def as_operator(k, metric=None, tda=True):
    return SimpleNamespace(dim=len(k), tda=tda, omega=None, dense=k,
                           metric=np.ones(len(k)) if metric is None else metric,
                           apply=lambda x: k @ x)


def model(kind, rows, seed=3):
    """(operator, p): two diabats at 0.15 and 0.17 Ha among pairs spread over
    0.05 to 0.8 Ha and three strongly coupled ones above, in a random basis.
    'full': that matrix as A, a small B, and diabats with a Y part."""
    rng = np.random.default_rng(seed)
    n = rows // 2 if kind == 'full' else rows

    def draw(*shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if kind == 'complex' else x
    phase = np.exp(0.7j) if kind == 'complex' else 1.0
    steps = np.arange(n - 5) + rng.uniform(0.2, 0.8, n - 5)
    pairs = np.concatenate([0.05 + 0.75 * steps / (n - 5), [1.5, 1.7, 2.0]])
    coupling = draw(n - 2, 2) * 0.03 / np.sqrt(n)
    coupling[-3:] = 0.03 * draw(3, 2)
    a = np.diag(np.concatenate([[0.15, 0.17], pairs])).astype(coupling.dtype)
    a[0, 1], a[1, 0] = 0.01 * phase, 0.01 * np.conj(phase)
    a[2:, :2], a[:2, 2:] = coupling, dagger(coupling)
    u = np.linalg.qr(draw(n, n))[0]
    a = u @ a @ dagger(u)
    a = 0.5 * (a + dagger(a))
    if kind != 'full':
        return as_operator(a), u[:, :2]
    b = draw(n, n)
    b = b + b.T
    b *= 0.02 / np.linalg.norm(b, 2)
    metric = np.concatenate([np.ones(n), -np.ones(n)])
    p = np.vstack([np.cosh(0.1) * u[:, :2], np.sinh(0.1) * u[:, 2:4]])
    return as_operator(np.block([[a, b], [b, a]]), metric, tda=False), p


def dense_poles(operator, p):
    """(K_PP, poles, signed weights (m, n_p, n_p)) by diagonalizing the pencil
    on an explicit basis of Q."""
    k, sp = operator.dense, operator.metric[:, None] * p
    q = null_space(dagger(sp))
    k_qq, s_qq = dagger(q) @ k @ q, dagger(q) @ (operator.metric[:, None] * q)
    mu, v = eigh(0.5 * (s_qq + dagger(s_qq)), 0.5 * (k_qq + dagger(k_qq)))
    c = dagger(v) @ dagger(q) @ k @ p
    return (dagger(p) @ k @ p, 1.0 / mu,
            np.einsum('k,ka,kb->kab', 1.0 / mu, c.conj(), c))


def exact_propagator(operator, p, z):
    """(len(z), n_p, n_p) P^+ S (z S - K)^-1 S P."""
    sp = operator.metric[:, None] * p
    return np.array([dagger(sp) @ np.linalg.solve(
        x * np.diag(operator.metric) - operator.dense, sp) for x in z])


def exact_effective(operator, p, z):
    return (np.asarray(z)[:, None, None] * np.eye(p.shape[1])
            - np.linalg.inv(exact_propagator(operator, p, z)))


def falling(w, cutoff, edge):
    """The window, one pole at a time."""
    if w <= 0.0 or w >= cutoff + edge:
        return 0.0
    if w <= cutoff:
        return 1.0
    x = (w - cutoff) / edge
    up, down = np.exp(-1.0 / x), np.exp(-1.0 / (1.0 - x))
    return down / (up + down)


# --- the closed form --------------------------------------------------------

HOP, CENTRE, V, SITES, ETA = 0.05, 0.1, 0.01, 1500, 0.002


@pytest.fixture(scope='module')
def chain():
    """A level at 0.12 Ha coupled by V to the end of a chain so long that
    nothing returns from its other end within 1 / ETA."""
    on_site = np.full(SITES + 1, CENTRE)
    on_site[0] = 0.12
    hop = np.full(SITES, HOP)
    hop[0] = V

    def apply(x):
        y = on_site[:, None] * x
        y[1:] += hop[:, None] * x[:-1]
        y[:-1] += hop[:, None] * x[1:]
        return y
    operator = SimpleNamespace(dim=SITES + 1, tda=True, omega=None, dense=None,
                               metric=np.ones(SITES + 1), apply=apply)
    energies = CENTRE + HOP * np.linspace(-2.5, 2.5, 41)
    return energies, coupling_spectrum(operator, np.eye(SITES + 1, 1), energies,
                                       ETA)


def test_a_level_on_a_half_infinite_chain(chain):
    energies, spectrum = chain
    assert not spectrum.complete and not spectrum.flags
    x = energies - CENTRE + 1j * ETA
    end = (x - np.sqrt(x - 2 * HOP) * np.sqrt(x + 2 * HOP)) / (2 * HOP ** 2)
    a = spectrum.effective(energies + 1j * ETA)[:, 0, 0]
    assert largest(a - 0.12 - V ** 2 * end) < 2e-9
    j = spectrum.coupling.density(energies, ETA)[:, 0, 0]
    assert largest(j + V ** 2 * end.imag / np.pi) < 2e-9
    assert spectrum.coupling.moment(0)[0, 0] == pytest.approx(V ** 2, rel=1e-10)


def test_the_density_of_the_chain_without_broadening(chain):
    energies, spectrum = chain
    x = energies - CENTRE
    inside = np.abs(x) <= 1.5 * HOP
    j = spectrum.coupling.density(energies, ETA)[inside, 0, 0]
    exact = (V ** 2 * np.sqrt(4 * HOP ** 2 - x[inside] ** 2)
             / (2 * np.pi * HOP ** 2))
    # inside the band the broadening takes the same off everywhere, to first order
    first = V ** 2 * ETA / (2 * np.pi * HOP ** 2)
    assert exact.min() > 100 * 1e-6 and first > 10 * 1e-6
    assert largest(j - exact + first) < 1e-6


# --- moments and the window -------------------------------------------------

@pytest.mark.parametrize('kind', KINDS)
def test_the_moments_are_those_of_the_matrix(kind):
    operator, p = model(kind, 40)
    k, s = operator.dense, operator.metric[:, None]
    spectrum = coupling_spectrum(operator, p, [OMEGA0], 0.005)
    assert spectrum.complete and spectrum.vectors <= operator.dim - 2
    # the diabats themselves, at zero energy in K_QQ, are no pairs
    lowest = np.abs(dense_poles(operator, p)[1]).min()
    assert np.abs(spectrum.coupling.poles).min() > 0.9 * lowest
    k_pp = dagger(p) @ k @ p
    total = dagger(k @ p) @ (s * (k @ p)) - k_pp @ k_pp
    assert largest(total) > 1e-4
    assert largest(spectrum.k_pp - k_pp) < 1e-12
    assert largest(spectrum.coupling.moment(0) - total) < 1e-11
    # S^-1 K p without its part in P, which is K p seen from Q
    out = s * (k @ p) - p @ (dagger(p) @ k @ p)
    first = dagger(out) @ k @ out
    assert largest(spectrum.coupling.moment(1) - first) < 1e-11


@pytest.mark.parametrize('kind', KINDS)
def test_near_and_far_pairs_are_all_pairs(kind):
    operator, p = model(kind, 40)
    cutoff, edge = 0.35, 0.15
    k_pp, poles, weights = dense_poles(operator, p)
    f = np.array([falling(w, cutoff, edge) for w in poles])
    assert ((f > 0.01) & (f < 0.99)).any()        # pairs on the edge itself
    np.testing.assert_allclose(window(poles, cutoff, edge), f, atol=1e-12)
    fold = spectral_fold(operator, p, OMEGA0, cutoff, edge, [OMEGA0], 0.005,
                         progress=None)
    far = [np.einsum('k,kab->ab', g, weights) for g in
           ((1 - f) / (OMEGA0 - poles + (f == 1)),
            -(1 - f) / (OMEGA0 - poles + (f == 1)) ** 2)]
    assert largest(fold.far - k_pp - far[0]) < 1e-9
    assert largest(fold.slope - far[1]) < 1e-9
    z = np.linalg.inv(np.eye(2) - far[1])
    assert largest(fold.z - z) < 1e-9
    back = np.linalg.inv(fold.z_half)
    for n in (0, 1):
        near = np.einsum('k,kab->ab', f * poles ** n, weights)
        assert largest(near) > 1e-6
        assert largest(back @ fold.model.moment(n) @ back - near) < 1e-10


# --- sign -------------------------------------------------------------------

def test_the_density_of_the_full_bse_changes_sign_at_zero():
    """In the Tamm-Dancoff approximation it is a sum of squares; here the poles
    at negative energy carry a minus sign."""
    operator, p = model('full', 200)
    spectrum = coupling_spectrum(operator, p, np.linspace(0.02, 0.9, 45), 0.02)
    poles, eta = spectrum.coupling.poles, 1e-4
    above = spectrum.coupling.density(poles[poles > 0.0], eta)
    below = spectrum.coupling.density(poles[poles < 0.0], eta)
    assert len(above) and len(below)
    assert np.linalg.eigvalsh(above).min() > -1e-3 * largest(above)
    assert np.trace(below, axis1=1, axis2=2).min() < 0.0


# --- the static fold --------------------------------------------------------

def fragment_model(tda):
    """(operator, orbitals) of two fragments, 4 occupied and 6 virtual
    orbitals, with real symmetric blocks."""
    rng = np.random.default_rng(11)
    nocc, nvir = 4, 6
    eps = np.concatenate([np.sort(rng.uniform(-0.6, -0.4, nocc)),
                          np.sort(rng.uniform(0.0, 0.3, nvir))])

    def turn(n):
        return np.linalg.qr(rng.standard_normal((n, n)))[0]

    def symmetric(size):
        b = rng.standard_normal((nocc * nvir, nocc * nvir))
        b = b + b.T
        return size * b / np.linalg.norm(b, 2)
    orbitals = FragmentOrbitals(
        mol=None, fragments=[[0], [1]], scheme='lowdin',
        mo_coeff=turn(nocc + nvir), nocc=nocc, u_occ=turn(nocc),
        u_vir=turn(nvir), occ_labels=np.repeat([0, 1], nocc // 2),
        vir_labels=np.repeat([0, 1], nvir // 2), occ_weights=None,
        vir_weights=None)
    k = np.diag((eps[None, nocc:] - eps[:nocc, None]).ravel()) + symmetric(0.1)
    metric = np.ones(len(k))
    if not tda:
        b = symmetric(0.05)
        k = np.block([[k, b], [b, k]])
        metric = np.concatenate([metric, -metric])
    operator = as_operator(k, metric, tda)
    operator.nocc, operator.n_ov, operator.eps = nocc, nocc * nvir, eps
    operator.spin = 'singlet'
    return operator, orbitals


@pytest.mark.parametrize('tda', [True, False], ids=['tda', 'full'])
def test_a_window_below_all_pairs_is_the_static_fold(tda):
    operator, orbitals = fragment_model(tda)
    lowest = 1.0 / eigh(np.diag(operator.metric), operator.dense,
                        eigvals_only=True).max()
    omega0 = float(lowest) - 0.03
    part = FragmentPartition.build(operator, orbitals, {0: 1, 1: 1},
                                   omega0=omega0)
    room = part.q_lowest - omega0
    fold = spectral_fold(operator, part.p_canonical(), omega0,
                         omega0 + 0.5 * room, 0.4 * room, [omega0, 0.5], 1e-4,
                         progress=None)
    assert fold.spectrum.complete
    assert fold.broadening_change == [None, None]
    assert not len(fold.model.poles)
    # the static fold does not ask how far above Omega_0 the diabats lie; this one says so
    assert set(fold.flags) <= {'diabat_outside_window', 'window_close_to_diabats'}
    assert (('diabat_outside_window' in fold.flags)
            == (fold.levels.max() >= fold.cutoff))
    assert largest(part.sigma) > 1e-4 and largest(part.dsigma) > 1e-3
    assert largest(fold.spectrum.k_pp - part.a_pp) < 1e-9
    assert largest(fold.far - part.a_eff) < 1e-9
    assert largest(fold.slope - part.dsigma) < 1e-9
    z = np.linalg.inv(np.eye(2) - part.dsigma)
    assert largest(fold.z - z) < 1e-9
    # Z^1/2 M Z^1/2 and Z M have the same eigenvalues
    want = np.linalg.eigvals(z @ (part.a_eff - omega0 * part.dsigma))
    np.testing.assert_allclose(np.linalg.eigvalsh(fold.h), np.sort(want.real),
                               atol=1e-9)


# --- inside the pairs -------------------------------------------------------

@pytest.mark.parametrize('rows', [40, 800])
@pytest.mark.parametrize('kind', KINDS)
def test_inside_the_pairs_it_is_the_dense_resolvent(kind, rows):
    operator, p = model(kind, rows)
    energies, eta = np.linspace(0.08, 0.4, 7), 0.02
    spectrum = coupling_spectrum(operator, p, energies, eta)
    assert not spectrum.flags
    if rows == 40:
        assert spectrum.complete
    elif kind != 'full':                          # it stopped before all of Q
        assert not spectrum.complete and spectrum.vectors < rows - 2
    want = exact_effective(operator, p, energies + 1j * eta)
    assert largest(want - spectrum.k_pp) > 1e-3
    if kind == 'complex':                         # a transposed one would show
        folded = want - spectrum.k_pp
        assert largest(folded - np.swapaxes(folded, 1, 2)) > 1e-5
    assert largest(spectrum.effective(energies + 1j * eta) - want) < 3e-9
    j = -(want - dagger(want)) / (2j * np.pi)
    assert largest(spectrum.coupling.density(energies, eta) - j) < 3e-9


def test_a_full_bse_run_that_stops_early_is_the_dense_resolvent():
    """A broadening wide enough that less than two thirds of the vectors do."""
    operator, p = model('full', 800)
    energies, eta = np.linspace(0.08, 0.4, 7), 0.06
    spectrum = coupling_spectrum(operator, p, energies, eta)
    assert not spectrum.complete and not spectrum.flags
    assert spectrum.vectors < 2 * (operator.dim - 2) // 3
    assert (spectrum.coupling.signs < 0).any()
    want = exact_effective(operator, p, energies + 1j * eta)
    assert largest(want - spectrum.k_pp) > 1e-3
    assert largest(spectrum.effective(energies + 1j * eta) - want) < 3e-9


# --- the window drops out ---------------------------------------------------

@pytest.mark.parametrize('kind', KINDS)
def test_the_propagator_does_not_depend_on_the_window(kind):
    operator, p = model(kind, 400)
    energies, eta, edge = OMEGA0 + np.linspace(-0.03, 0.03, 13), 0.01, 0.05
    z = energies + 1j * eta
    exact = exact_propagator(operator, p, z)
    _, poles, weights = dense_poles(operator, p)
    errors = []
    for cutoff in (0.3, 0.5):
        fold = spectral_fold(operator, p, OMEGA0, cutoff, edge, energies, eta,
                             progress=None)
        far = 1.0 - np.array([falling(w, cutoff, edge) for w in poles])
        at = far > 0.0
        # what the far part has beyond its value and slope at Omega_0
        rest = np.einsum('zk,kab->zab', (z[:, None] - OMEGA0) ** 2 * far[at]
                         / ((OMEGA0 - poles[at]) ** 2 * (z[:, None] - poles[at])),
                         weights[at])
        got = fold.propagator(z)
        want = np.linalg.inv(np.linalg.inv(exact) + rest)
        assert largest(got - want) < 1e-6 * largest(exact)
        errors.append(largest(got - exact) / largest(exact))
    assert errors[1] < 1e-2
    if kind != 'full':                            # poles below zero stay far
        assert 1e-6 < errors[1] < 0.5 * errors[0]


# --- checks, flags and refusals ---------------------------------------------

MESH = np.linspace(0.05, 0.45, 201)          # pairs every 0.002 Ha


def pairs_model(diabats, w, coupling):
    """(operator, p): uncoupled diabats at the energies `diabats` and pairs at
    `w`, `coupling` (pairs, diabats) or one number."""
    n = len(diabats)
    k = np.diag(np.concatenate([diabats, w]))
    k[n:, :n] = coupling
    k[:n, n:] = k[n:, :n].T
    return as_operator(k), np.eye(len(k), n)


def even_pairs(energy=0.25):
    return pairs_model([energy], MESH, 7e-4)


def resolved(operator, p):
    """The spectrum with every pair in it: no change is small enough to stop at."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'SPECTRAL_FOLD_CONV_TOL', -1.0)
        spectrum = coupling_spectrum(operator, p, [0.25], 1e-4)
    assert spectrum.complete
    return spectrum


def test_the_two_checks_in_the_place_of_the_guard(capsys):
    spectrum = resolved(*even_pairs())
    fold = split(spectrum, 0.25, 0.35, 0.05, 0.01)
    assert not fold.flags
    assert fold.levels == pytest.approx([0.25], abs=1e-3)
    # what the ends of the band and of the window take off a flat J, eta / pi over
    # the distance to each: 0.04 between eta and 2 eta
    assert 0.02 < fold.broadening_change[0] < 0.08
    said = capsys.readouterr().out
    assert 'W_c - Omega_0 = 0.100000' in said and 'eta = 0.010000' in said
    with pytest.warns(RuntimeWarning, match='not converged in the broadening'):
        fold = split(spectrum, 0.25, 0.35, 0.05, 5e-4, progress=None)
    assert list(fold.flags) == ['broadening_not_converged']
    with pytest.warns(RuntimeWarning, match='less than its edge'):
        fold = split(spectrum, 0.25, 0.27, 0.05, 0.004, progress=None)
    assert list(fold.flags) == ['window_close_to_diabats']


@pytest.mark.parametrize('eta', [0.002, 0.004])
def test_no_pairs_at_a_diabat_is_said_and_no_flag(eta, capsys):
    """A diabat 0.02 Ha below the first pair: J there is the tail of the
    broadening and doubles with it."""
    fold = split(resolved(*even_pairs(0.03)), 0.03, 0.2, 0.05, eta)
    assert len(fold.model.poles) > 50
    assert not fold.flags and fold.broadening_change == [None]
    assert 'no pairs at this energy' in capsys.readouterr().out


def flagged(spectrum, omega0, eta, cutoff=0.35):
    """The changes of J, with 'broadening_not_converged' the only flag."""
    with pytest.warns(RuntimeWarning, match='not converged in the broadening'):
        fold = split(spectrum, omega0, cutoff, 0.05, eta, progress=None)
    assert list(fold.flags) == ['broadening_not_converged']
    assert fold.flags['broadening_not_converged']['change'] == max(
        x for x in fold.broadening_change if x is not None)
    return fold.broadening_change


def quiet(spectrum, omega0, eta, cutoff=0.35):
    """The changes of J, without any flag."""
    fold = split(spectrum, omega0, cutoff, 0.05, eta, progress=None)
    assert not fold.flags
    return fold.broadening_change


def test_an_onset_narrower_than_the_broadening_is_flagged():
    """The mesh is fine enough here (eta twice the spacing): it is the step of J
    at the first pair, less than eta above the diabat, that eta washes out."""
    assert flagged(resolved(*even_pairs(0.0495)), 0.0495, 0.004, 0.2)[0] > 0.2


@pytest.mark.parametrize('eta', [0.003, 0.01])
def test_a_gap_of_the_mesh_at_a_diabat_is_flagged(eta):
    """The pairs between 0.24 and 0.26 Ha are missing."""
    w = MESH[np.abs(MESH - 0.25) > 0.009]
    assert flagged(resolved(*pairs_model([0.25], w, 7e-4)), 0.25, eta)[0] > 0.2


def test_a_single_pair_is_no_continuum():
    spectrum = resolved(*pairs_model([0.25], np.array([0.24]), 1e-3))
    assert flagged(spectrum, 0.25, 0.05)[0] > 0.4


def test_weak_pairs_at_a_diabat_below_a_strong_onset_count():
    """The diabat sits between weak pairs seven eta apart; those from 0.3 Ha on
    couple ten times as strongly."""
    weak, strong = 0.05 + 0.01 * np.arange(15), 0.3 + 0.002 * np.arange(76)
    spectrum = resolved(*pairs_model(
        [0.105], np.concatenate([weak, strong]),
        np.repeat([1e-4, 1e-3], [15, 76])[:, None]))
    assert flagged(spectrum, 0.105, 0.01 / 7)[0] > 0.5


def test_one_heavy_pair_far_from_the_diabat_flags_nothing():
    coupling = np.full((len(MESH), 1), 7e-4)
    coupling[140] = 5e-3                          # at 0.33 Ha
    assert quiet(resolved(*pairs_model([0.2], MESH, coupling)), 0.2, 0.01)[0] < 0.1


def test_clusters_of_pairs_do_not_hide_the_gaps_between_them():
    """Five pairs within 0.0004 Ha, every 0.01 Ha."""
    w = (0.05 + 0.01 * np.arange(40)[:, None] + 1e-4 * np.arange(5)).ravel()
    spectrum = resolved(*pairs_model([0.255], w, 7e-4))
    assert flagged(spectrum, 0.255, 0.002)[0] > 0.2
    assert quiet(spectrum, 0.255, 0.015)[0] < 0.1


def couplings(case, n):
    """(energies, (pairs, 2) couplings, spacing seen by each of two diabats) on
    `n` levels 0.01 Ha apart."""
    w, rng = 0.05 + 0.01 * np.arange(n), np.random.default_rng(5)
    if case == 'k and -k':         # two pairs per level, mixed at random, split a little
        angle = rng.uniform(0.0, np.pi, n)
        turn = np.array([[np.cos(angle), np.sin(angle)],
                         [-np.sin(angle), np.cos(angle)]])
        return (np.concatenate([w, w + 1e-7]),
                1e-3 * np.concatenate([turn[0].T, turn[1].T]), 0.01)
    even = np.arange(n) % 2 == 0
    if case == 'alternating':      # each diabat sees every second level
        return w, 1e-3 * np.stack([even, ~even], axis=1), 0.02
    assert case == 'weak'          # every second level hardly couples
    return w, 1e-3 * np.where(even, 1.0, 0.03)[:, None] * np.ones(2), 0.02


@pytest.mark.parametrize('case', ['k and -k', 'alternating', 'weak'])
def test_eta_is_measured_by_the_levels_a_diabat_sees(case):
    w, coupling, spacing = couplings(case, 81)
    spectrum = resolved(*pairs_model([0.343, 0.367], w, coupling))
    assert max(quiet(spectrum, 0.355, 1.5 * spacing, 0.65)) < 0.1
    assert min(flagged(spectrum, 0.355, 0.3 * spacing, 0.65)) > 0.1


def test_a_coupling_of_two_diabats_that_changes_sign_is_flagged():
    """Levels that couple to the second diabat with random signs. J of each
    diabat is settled; J between the two is a sum of random signs, whose size
    falls only with the square root of the spacing over eta."""
    w, coupling, spacing = couplings('weak', 81)
    coupling[:, 1] *= np.random.default_rng(5).choice([-1.0, 1.0], 81)
    diabats, eta = [0.343, 0.367], 1.5 * spacing
    for i, energy in enumerate(diabats):
        alone = resolved(*pairs_model([energy], w, coupling[:, [i]]))
        assert quiet(alone, 0.355, eta, 0.65)[0] < 0.1
    both = resolved(*pairs_model(diabats, w, coupling))
    assert max(flagged(both, 0.355, eta, 0.65)) > 0.15


def test_a_strongly_coupled_diabat_does_not_hide_a_weak_one():
    """The first diabat sees pairs every 0.02 Ha, coupled a tenth as strongly as
    the dense ones of the second: of the whole matrix J they are a thousandth."""
    sparse = 0.05 + 0.02 * np.arange(15)
    coupling = np.zeros((len(MESH) + 15, 2))
    coupling[:len(MESH), 1], coupling[len(MESH):, 0] = 1e-3, 1e-4
    spectrum = resolved(*pairs_model([0.2, 0.25], np.concatenate([MESH, sparse]),
                                     coupling))
    weak, strong = flagged(spectrum, 0.22, 0.006)
    assert weak > 0.15 and strong < 0.1


def test_degenerate_diabats_are_judged_together():
    """Two diabats of one energy, each coupled to every second level: any two
    combinations of them are as good."""
    w = 0.05 + 0.01 * np.arange(31)
    even = np.arange(31) % 2 == 0
    operator, p = pairs_model([0.25, 0.25], w,
                              1e-3 * np.stack([even, ~even], axis=1))
    found = []
    for angle in (0.0, 0.3, 1.1):
        turn = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
        found.append(flagged(resolved(operator, p @ turn), 0.25, 0.006, 0.4))
    for first, second in found:
        assert first == second == pytest.approx(found[0][0], rel=1e-6)


@pytest.mark.parametrize('upper, couples_to, flags', [
    (0.22, 1.0, []), (0.26, 1.0, ['window_close_to_diabats']),
    (0.40, 1.0, ['diabat_outside_window']), (0.26, 0.299, []),
    (0.40, 0.299, [])])
def test_a_diabat_that_couples_above_the_window_has_to_lie_in_it(
        upper, couples_to, flags):
    """Omega_0 and the lower diabat are well inside in all of them; the upper one
    couples to the pairs up to `couples_to`."""
    coupling = 7e-4 * np.stack([MESH < 1.0, MESH < couples_to], axis=1)
    spectrum = resolved(*pairs_model([0.15, upper], MESH, coupling))
    if flags:
        with pytest.warns(RuntimeWarning, match='diabat'):
            fold = split(spectrum, 0.15, 0.30, 0.05, 0.006, progress=None)
    else:
        fold = split(spectrum, 0.15, 0.30, 0.05, 0.006, progress=None)
    assert list(fold.flags) == flags
    assert fold.levels == pytest.approx([0.15, upper], abs=5e-3)


def dense_band():
    """(operator, p, exact J(energies, eta)): a diabat at 0.23 Ha in a band of 801
    pairs from 0.05 to 0.45 Ha."""
    w, v = np.linspace(0.05, 0.45, 801), 3.5e-4

    def exact(energies, eta):
        return np.sum(v ** 2 * eta / np.pi
                      / (np.subtract.outer(energies, w) ** 2 + eta ** 2), axis=1)
    return *pairs_model([0.23], w, v), exact


def test_the_run_settles_j_at_the_diabats_it_finds():
    """Omega_0, the only energy named, lies below the first pair, where a short
    run does; the diabat lies inside the band."""
    operator, p, exact = dense_band()
    fold = spectral_fold(operator, p, 0.03, 0.5, 0.05, [0.03], 0.01, progress=None)
    assert not fold.flags and not fold.spectrum.complete
    at = fold.levels[0] + 0.01 * np.array([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(fold.spectrum.settled, [0.03, *at], atol=1e-7)
    want = exact(at, 0.01)
    assert want.min() > 1e-4
    assert largest(fold.model.density(at, 0.01)[:, 0, 0] - want) < 1e-8


def test_an_unfinished_run_is_not_taken_for_a_coarse_mesh():
    """The same band, its run settled at Omega_0 alone and split afterwards."""
    operator, p, exact = dense_band()
    spectrum = coupling_spectrum(operator, p, [0.03], 0.01)
    assert not spectrum.flags and not spectrum.complete
    with pytest.warns(RuntimeWarning, match='settled at other energies'):
        fold = split(spectrum, 0.03, 0.5, 0.05, 0.01, progress=None)
    assert list(fold.flags) == ['density_not_settled']
    assert fold.broadening_change[0] > 0.1        # what would blame the mesh
    off = fold.model.density(fold.levels, 0.01)[:, 0, 0] - exact(fold.levels, 0.01)
    assert largest(off) > 1e-6


@pytest.mark.parametrize('first, omega0, diabat, flags', [
    (-50, 0.15, 0.15, []), (-50, 0.15, 0.03, ['window_close_to_diabats']),
    (-50, 0.03, 0.15, ['window_close_to_diabats']), (5, 0.03, 0.03, [])])
def test_pairs_below_zero_near_a_diabat_or_omega0(first, omega0, diabat, flags):
    """Pairs every 0.002 Ha from 0.002 * `first` on: those at or below zero are
    far pairs for every window."""
    operator, p = pairs_model([diabat], 0.002 * np.arange(first, 226), 7e-4)
    spectrum = resolved(operator, p)
    if flags:
        with pytest.warns(RuntimeWarning, match='an end of the window'):
            fold = split(spectrum, omega0, 0.35, 0.05, 0.003, progress=None)
    else:
        fold = split(spectrum, omega0, 0.35, 0.05, 0.003, progress=None)
    assert list(fold.flags) == flags
    assert fold.levels == pytest.approx([diabat], abs=5e-3)


def test_a_broadening_below_that_of_the_run_is_flagged():
    operator, p = even_pairs()
    name = 'broadening_below_krylov_run'
    spectrum = coupling_spectrum(operator, p, [0.25], 0.05)
    assert spectrum.eta == 0.05 and not spectrum.complete
    assert name not in split(spectrum, 0.25, 0.35, 0.05, 0.05, progress=None).flags
    with pytest.warns(RuntimeWarning, match='Krylov run was converged'):
        fold = split(spectrum, 0.25, 0.35, 0.05, 0.02, progress=None)
    assert fold.flags[name] == dict(eta=0.02, converged=0.05)
    # with every pair in it, a run serves any broadening
    assert name not in split(resolved(operator, p), 0.25, 0.35, 0.05, 5e-5,
                             progress=None).flags


def test_a_short_run_is_flagged(monkeypatch):
    operator, p = even_pairs()
    spectrum = coupling_spectrum(operator, p, [0.25], 0.2)
    assert not spectrum.complete and not spectrum.flags
    with pytest.warns(RuntimeWarning):
        fold = split(spectrum, 0.25, 0.3, 0.001, 0.2, progress=None)
    assert 'far_part_not_converged' in fold.flags
    monkeypatch.setattr(module, 'SPECTRAL_FOLD_MAX_BLOCKS', 12)
    with pytest.warns(RuntimeWarning, match='after 12 Krylov'):
        spectrum = coupling_spectrum(operator, p, [0.25], 1e-4)
    assert list(spectrum.flags) == ['coupling_spectrum_not_converged']


def test_diabats_that_couple_to_nothing():
    k = np.diag([0.1, 0.2, 0.3, 0.4])
    fold = spectral_fold(as_operator(k), np.eye(4, 2), 0.15, 0.2, 0.05, [0.15],
                         0.01, progress=None)
    assert not fold.flags and not len(fold.spectrum.coupling.poles)
    assert fold.broadening_change == [None, None]
    np.testing.assert_allclose(fold.h, k[:2, :2], atol=1e-15)
    np.testing.assert_allclose(fold.propagator(0.15 + 0.01j),
                               np.diag(1 / (0.15 + 0.01j - np.diag(k)[:2])))


def test_refusals():
    operator, p = model('real', 40)
    with pytest.raises(ValueError, match='broadening must be positive'):
        coupling_spectrum(operator, p, [OMEGA0], 0.0)
    with pytest.raises(ValueError, match='not orthonormal in the metric'):
        coupling_spectrum(operator, 1.001 * p, [OMEGA0], 0.01)
    with pytest.raises(ValueError, match='rows'):
        coupling_spectrum(operator, p[:-1], [OMEGA0], 0.01)
    with pytest.raises(ValueError, match='not above Omega_0'):
        spectral_fold(operator, p, OMEGA0, OMEGA0, 0.05, [OMEGA0], 0.01)
    with pytest.raises(ValueError, match='must be positive'):
        spectral_fold(operator, p, 0.0, 0.3, 0.05, [OMEGA0], 0.01)
    operator.omega = OMEGA0
    with pytest.raises(ValueError, match='taken at one energy'):
        coupling_spectrum(operator, p, [OMEGA0], 0.01)
    operator, p = model('full', 40)
    unstable = as_operator(-operator.dense, operator.metric, tda=False)
    with pytest.raises(ValueError, match='not positive definite'):
        coupling_spectrum(unstable, p, [OMEGA0], 0.01)


def _on_a_rank(comm):
    """The fold on this rank, from diabats a rounding error apart."""
    operator, p = model('complex', 60)
    if comm is not None:
        p = p * (1.0 + 1e-13 * comm.Get_rank())
    with distributed(comm):
        fold = spectral_fold(operator, p, OMEGA0, 0.35, 0.1, [OMEGA0], 0.01,
                             progress=None)
    return [np.asarray(x).tobytes() for x in
            (fold.h, fold.z_half, fold.model.poles, fold.model.amplitudes)]


def test_every_rank_has_the_fold_of_rank_0():
    first, second = run_simulated(_on_a_rank, 2)
    assert first == second


def test_a_pole_sum_of_one_pole():
    a = np.array([[0.1, 0.2j]])
    one = PoleSum(np.array([0.3]), a, np.ones(1))
    weight = np.array([[0.01, 0.02j], [-0.02j, 0.04]])
    np.testing.assert_allclose(one.moment(1), 0.3 * weight, atol=1e-16)
    np.testing.assert_allclose(one.transform(0.5), weight / 0.2, atol=1e-15)
    np.testing.assert_allclose(one.density(0.3, 0.01), weight / (0.01 * np.pi),
                               atol=1e-13)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
