"""The off-diagonal window's elements and their adjoint (`qp_window`), on
model data: no molecule, so every derivative is checked against central
differences at the bits a double carries.

- a lone orbital's element is Sigma^c_pq(E_p + i eta) of the pole model,
  taken here in complex arithmetic: H_pq = st_pq + 1/2 Re[Sigma_pq(E_p + i eta)
  + Sigma_pq(E_q + i eta)];
- a group's resolvent rotates with its orbitals: rotating the group's H, its
  amplitudes and its rows of the elements together leaves them unchanged;
- the adjoint on the contractions, the eigenvalues (through the poles'
  positions), each unit's H and the static term is the derivative of
  sum_pq h_bar_pq H_pq, also where a group's two eigenvalues coincide
  (Daleckii-Krein with the derivative on the diagonal).
"""
import numpy as np
import pytest

from src.SingleReference.GW.sum_over_poles import (pole_denominators,
                                                   pole_pseudoinverse)
from src.gradients.gwbse.qp_window import (WindowCoupling, attach_amplitudes,
                                           broadened, broadened_divided,
                                           broadened_slope, build_units,
                                           cross_pairs, window_members)
from src.gradients.gwbse.qp_space_time import gather_rows

NORB, NOCC, NFREQ, NPOLES = 9, 3, 10, 4
ETA = 0.01
#: a group of two (orbitals 4, 5) and lone orbitals 3, 6, 7 on the virtual
#: side; 1 and 2 alone on the occupied side
GROUP = (4, 5)
LONE = (1, 2, 3, 6, 7)
#: step of the central differences, and their agreement with the adjoint
#: relative to max(1, |adjoint|): the narrow broadening makes the model's
#: curvature large, so a step of 1e-6 carries errors near 1e-7
STEP = 1e-6
FD_TOL = 1e-6


def close(fd, adjoint):
    return abs(fd - adjoint) < FD_TOL * max(1.0, abs(adjoint))


class Group:
    def __init__(self, orbitals, h, poles):
        self.orbitals, self.h, self.poles = orbitals, h, poles


def model(degenerate=False, seed=7):
    rng = np.random.default_rng(seed)
    eps = np.sort(rng.uniform(-1.0, 1.0, NORB))
    eps[NOCC:] += 0.3
    nu = np.linspace(0.05, 3.0, NFREQ)
    poles_of = {p: np.sort(rng.uniform(0.3, 2.0, NPOLES)) for p in LONE}
    roots = {p: float(eps[p] + rng.uniform(-0.1, 0.1)) for p in LONE}
    e = np.array([0.4, 0.4]) if degenerate else np.array([0.35, 0.55])
    q, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    group = Group(GROUP, q @ np.diag(e) @ q.T, np.sort(rng.uniform(0.3, 2.0,
                                                                   NPOLES)))
    units = build_units(set(LONE) | set(GROUP), [group], poles_of, roots,
                        eps, NOCC, nu)
    pairs = cross_pairs([u.orbitals for u in units], NOCC)
    wc = {ab: rng.normal(size=(NFREQ, NORB)) * 0.1 for ab in pairs}
    attach_amplitudes(units, wc, NOCC)
    static = rng.normal(size=(NORB, NORB)) * 0.01
    static = static + static.T
    return eps, nu, poles_of, roots, group, units, pairs, wc, static


def coupling_of(eps, nu, poles_of, roots, group, wc, static):
    units = build_units(set(LONE) | set(GROUP), [group], poles_of, roots,
                        eps, NOCC, nu)
    pairs = cross_pairs([u.orbitals for u in units], NOCC)
    attach_amplitudes(units, wc, NOCC)
    c = WindowCoupling(tuple(sorted(set(LONE) | set(GROUP))), units,
                       [(a, b, a, b) for a, b in pairs], ETA)
    return c, c.elements(static)


def test_broadening_closed_forms():
    t = np.linspace(-0.3, 0.3, 61)
    h = 1e-7
    fd = (broadened(t + h, ETA) - broadened(t - h, ETA)) / (2 * h)
    assert np.allclose(broadened_slope(t, ETA), fd, rtol=1e-6, atol=1e-4)
    assert np.allclose(broadened_divided(t, t, ETA), broadened_slope(t, ETA),
                       rtol=1e-14, atol=0)
    t2 = t + 0.05
    div = (broadened(t, ETA) - broadened(t2, ETA)) / (t - t2)
    assert np.allclose(broadened_divided(t, t2, ETA), div, rtol=1e-10)
    assert np.allclose(broadened(t, ETA), np.real(1.0 / (t + 1j * ETA)),
                       rtol=1e-14)


def test_window_members_are_an_energy_window():
    eps = np.array([-20.0, -1.5, -0.4, 0.1, 1.0, 3.0])
    assert window_members(eps, 3, 2.0) == (1, 2, 3, 4)


def test_lone_orbitals_are_ndroot_on_their_own_poles():
    eps, nu, poles_of, roots, group, units, pairs, wc, static = model()
    _, elements = coupling_of(eps, nu, poles_of, roots, group, wc, static)
    lone = [(a, b) for a, b in pairs if a in LONE and b in LONE]
    assert lone
    for a, b in lone:
        def sigma(p, w):
            amp = (pole_pseudoinverse(nu, poles_of[p]) @ w).T.ravel()
            d = pole_denominators(poles_of[p], eps, NOCC).ravel()
            return float(np.real(np.sum(amp / (roots[p] + 1j * ETA - d))))
        want = static[a, b] + 0.5 * (sigma(a, wc[(a, b)]) + sigma(b, wc[(a, b)]))
        assert abs(elements[(a, b)] - want) < 1e-12


def test_a_group_rotates_with_its_orbitals():
    eps, nu, poles_of, roots, group, units, pairs, wc, static = model()
    _, base = coupling_of(eps, nu, poles_of, roots, group, wc, static)
    th = 0.3
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    turned = Group(GROUP, rot.T @ group.h @ rot, group.poles)
    a, b = GROUP
    wc2 = dict(wc)
    for q in set(p for pair in pairs for p in pair) - set(GROUP):
        if (q < NOCC) != (a < NOCC):
            continue
        row = [wc[tuple(sorted((p, q)))] for p in GROUP]
        for i, p in enumerate(GROUP):
            wc2[tuple(sorted((p, q)))] = rot[0, i] * row[0] + rot[1, i] * row[1]
    st2 = static.copy()
    idx = list(GROUP)
    st2[idx, :] = rot.T @ static[idx, :]
    st2[:, idx] = st2[:, idx] @ rot
    _, out = coupling_of(eps, nu, poles_of, roots, turned, wc2, st2)
    for q in (3, 6, 7):
        old = np.array([base[tuple(sorted((p, q)))] for p in GROUP])
        new = np.array([out[tuple(sorted((p, q)))] for p in GROUP])
        assert np.allclose(rot.T @ old, new, atol=1e-13, rtol=0)


@pytest.mark.parametrize('degenerate', [False, True])
def test_the_adjoint_is_the_derivative(degenerate):
    eps, nu, poles_of, roots, group, units, pairs, wc, static = model(
        degenerate)
    rng = np.random.default_rng(3)
    h_bar = rng.normal(size=(NORB, NORB))
    h_bar = h_bar + h_bar.T

    def value(eps=eps, roots=roots, group=group, wc=wc, static=static):
        _, el = coupling_of(eps, nu, poles_of, roots, group, wc, static)
        return sum(2.0 * h_bar[a, b] * v for (a, b), v in el.items())

    c, _ = coupling_of(eps, nu, poles_of, roots, group, wc, static)
    wc_bar, eps_bar, seeds, lam = c.backward(h_bar, eps, NOCC)
    # the adjoints come by column blocks; every frequency's row on one rank
    gather_rows(list(wc_bar.values()), range(NFREQ), None)
    wc_bar = {ab: np.array([w[k] for k in range(NFREQ)])
              for ab, w in wc_bar.items()}

    def central(shift):
        return (shift(STEP) - shift(-STEP)) / (2 * STEP)

    # contractions
    for ab in pairs[:6]:
        k, s = 3, 5

        def shifted(h, ab=ab, k=k, s=s):
            w = dict(wc)
            w[ab] = wc[ab].copy()
            w[ab][k, s] += h
            return value(wc=w)
        assert close(central(shifted), wc_bar[ab][k, s])
    # eigenvalues, through the poles' positions
    for s in (0, 4, 8):
        def shifted(h, s=s):
            e = eps.copy()
            e[s] += h
            return value(eps=e)
        assert close(central(shifted), eps_bar[s])
    # each unit's H
    for u, seed in zip(c.units, seeds):
        if u.group is None:
            p = u.orbitals[0]

            def shifted(h, p=p):
                r = dict(roots)
                r[p] += h
                return value(roots=r)
            assert close(central(shifted), seed[0, 0])
        else:
            for i, j in ((0, 0), (0, 1), (1, 1)):
                def shifted(h, i=i, j=j):
                    m = group.h.copy()
                    m[i, j] += h
                    if i != j:
                        m[j, i] += h
                    return value(group=Group(GROUP, m, group.poles))
                want = seed[i, j] + (seed[j, i] if i != j else 0.0)
                assert close(central(shifted), want)
    # the static term
    a, b = pairs[0]

    def shifted(h):
        st = static.copy()
        st[a, b] += h
        st[b, a] += h
        return value(static=st)
    assert close(central(shifted), (lam[a, b] + lam[b, a]))
