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

from src.Solvers.qp_equation import (PoleSum, _bracketed_newton, root_between,
                                     secular)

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
