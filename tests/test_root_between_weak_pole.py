"""The bracketed root of a pole sum is a root, also beside a weak pole.

`qp_equation.root_between` solves f(w) = w - a - sum num_i/(w - pol_i) = 0 in
the interval between two neighbouring poles. A Newton step below the root
tolerance ended the search; beside a pole of tiny weight f' is huge, so the
step is tiny at a point where f is far from zero, and the interval's
neighbourhood of that pole was returned for the root. Acetylene trans-bent
3 degrees (exact C2h, BHandHLYP/def2-TZVPP, DF), orbital 18: the pole of
weight 1e-16 that symmetry breaking switches on at 0.487185 Ha beside the
quasiparticle at 0.4845 Ha (Z 0.91) made the followed root jump 2.7 mHa for
every displacement from 3e-5 to 2.5e-4 bohr, and the force of every QB arm
miss its finite difference by up to 6e-5 Ha/bohr.

A synthetic family of the same shape, against a bisection of f itself: a
pole of weight 4e-8 far below, regular poles above the root, and a pole of
weight 1e-18 to 1e-14 between the root and them. The real orbital has 51556
poles and no shorter model of it fails (the Newton path decides), so the
acetylene case itself is the `qb_jump` diagnostic of the force audit.
"""
import numpy as np
import pytest

from src.Solvers.qp_equation import (PoleSum, _bracketed_newton, find_qp_root,
                                     root_between, secular,
                                     solve_qp_equation_poles)

#: Ha: the root of a bisection in floating point is good to a few ulp; this is
#: the bar the solver's own tolerance (QB_QP_ROOT_TOL = 1e-12) sets
ROOT_BAR = 1e-10
#: a member of the family on which the step below the tolerance, taken beside
#: the weak pole at 0.449463 Ha, returned that pole for the root at 0.43807
WEAK = 0.449463
WEAK_WEIGHT = 1.29e-18
ROOT = 0.4380737637037334


def bisected(num, pol, a, m):
    """The root of f in interval m by bisection on the sign of f, f rising."""
    lo, hi = pol[m], pol[m + 1]
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        if secular(num, pol, a, mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def family(weak, weight):
    num = np.array([4e-8, weight, 1e-2, 1.9e-5])
    pol = np.array([-0.77, weak, 0.6, 0.55])
    order = np.argsort(pol)
    num, pol = num[order], pol[order]
    return num, pol, int(np.flatnonzero(pol == weak)[0]) - 1


def test_a_weak_pole_at_the_end_of_the_interval_does_not_end_the_search():
    num, pol, m = family(WEAK, WEAK_WEIGHT)
    w, z = root_between(num, pol, 0.5, m, 1e-12)
    assert abs(w - ROOT) < ROOT_BAR
    assert abs(secular(num, pol, 0.5, w)[0]) < 1e-9
    assert 0.0 < z <= 1.0


@pytest.mark.parametrize('seed', range(4))
def test_the_root_of_a_family_with_a_weak_pole_is_a_root(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        weak = rng.uniform(0.40, 0.49)
        num, pol, m = family(weak, 10.0 ** rng.uniform(-18, -14))
        w, _ = root_between(num, pol, 0.5, m, 1e-12)
        assert abs(w - bisected(num, pol, 0.5, m)) < ROOT_BAR, (weak, w)


def test_the_pole_sum_solves_the_same_interval():
    """Through `PoleSum` as the QB route reaches it."""
    num, pol, m = family(WEAK, WEAK_WEIGHT)
    poles = PoleSum(num, pol, 0.5)
    (w, z), = poles.solve(int(np.searchsorted(poles.pol, ROOT)) - 1)
    assert abs(w - ROOT) < ROOT_BAR


@pytest.mark.parametrize('weight', [-1e-34, 1e-34, -1e-30, 1e-25])
def test_a_pole_of_no_weight_has_no_quasiparticle(weight):
    """With weights of both signs: symmetry leaves poles whose weight is zero
    but for rounding, and next to each a root of no weight, closer to it than
    a double resolves. Its Z came out as 0.9988, where f is -5.1 Ha."""
    num, pol = [0.05, -0.03, weight], [-0.5, 0.4, -5.1]
    w, z = solve_qp_equation_poles(num, pol, 0.0)
    assert (w, z) == solve_qp_equation_poles(num[:2], pol[:2], 0.0)
    assert abs(secular(np.array(num), np.array(pol), 0.0, w)[0]) < 1e-12


@pytest.mark.parametrize('pole', [0.25, 0.7, -0.4])
def test_a_pole_of_no_weight_beside_a_strong_one(pole):
    """The two an ulp apart: no number lies between them, and the strong pole
    is no root."""
    a = pole - 0.02
    w, z = solve_qp_equation_poles(
        [0.05, -1e-35], [pole, np.nextafter(pole, 1.0)], a)
    r = np.roots([1.0, -(a + pole), a * pole - 0.05])
    assert np.abs(r - w).min() < 1e-10
    assert abs(z - 1.0 / (1.0 + 0.05 / (w - pole) ** 2)) < 1e-10


def test_a_followed_root_does_not_end_on_a_pole_of_no_weight():
    """The pole passes the root between two geometries."""
    num, a = [0.05, 0.05, -0.002, 1e-34], 0.0
    first = find_qp_root(PoleSum(num, [-0.2, 0.2, 1.5, 9.0], a), a)
    for side in (0.003, -0.003):
        pol = [-0.2, 0.2, 1.5, first.w + side]
        there = find_qp_root(PoleSum(num, pol, a), a)
        got = find_qp_root(PoleSum(num, [*pol[:3], first.w - side], a), a,
                           follow=(there.w, there.labels))
        assert abs(got.w - first.w) < 1e-10 and abs(got.z - first.z) < 1e-10


def test_poles_of_no_weight_change_no_quasiparticle():
    """300 random sums with weights of both signs, three such poles added to
    each: the same root in every bit wherever the sum has one with Z in
    (0, 1]."""
    rng = np.random.default_rng(3)
    compared = 0
    for _ in range(300):
        n = rng.integers(3, 9)
        num = rng.uniform(0.002, 0.06, n) * rng.choice([1, 1, -1], n)
        num[0] = -abs(num[0])
        pol, a = np.sort(rng.uniform(-3, 3, n)), rng.uniform(-1, 1)
        w0, z0 = solve_qp_equation_poles(num, pol, a)
        weak = 10.0 ** rng.uniform(-36, -30, 3) * rng.choice([1, -1], 3)
        got = solve_qp_equation_poles(
            np.concatenate([num, weak]),
            np.concatenate([pol, rng.uniform(-6, 6, 3)]), a)
        if 0.0 < z0 <= 1.0:
            compared += 1
            assert got == (w0, z0)
    assert compared > 200


STEEP = 1e-15


def steep_rise(w):
    """f(w) = (w - 0.8) + 1e-3 tanh((w - 0.5)/1e-15) and f': one root at 0.8,
    and a rise of 2e-3 across 1e-15 at 0.5, where a Newton step is 3e-13 with
    f = -0.3."""
    t = np.tanh((w - 0.5) / STEEP)
    return (w - 0.8) + 1e-3 * t, 1.0 + 1e-3 * (1.0 - t * t) / STEEP


@pytest.mark.parametrize('to_last_bit', [False, True])
def test_the_bracketed_newton_loop_does_not_stop_on_a_steep_rise(to_last_bit):
    """`_bracketed_newton` took the same small step for a root: its first
    iterate is the midpoint of (0, 1), inside the rise."""
    w = _bracketed_newton(steep_rise, 0.0, 1.0, -1.0, 1e-12, 200,
                          to_last_bit=to_last_bit)
    assert abs(w - 0.8) < 2e-3
    assert abs(steep_rise(w)[0]) < 1e-9 or abs(w - 0.5) < 1e-12
