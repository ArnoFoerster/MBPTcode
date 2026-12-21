"""A followed quasi-boson root is bracketed by poles of real weight.

A coupling zero by symmetry leaves a pole of machine-noise weight in the pole sum, and which such poles survive the
prune moves with the BLAS and the machine. A bracket named by one (`bracket_labels`) followed noise: on linear
cyanogen the walk's energy moved by up to 3.5e-6 Ha between two machines and with the prune threshold. Now the labels
name only poles of weight at least QB_LABEL_WEIGHT_FLOOR of the orbital's largest, and inside a span the satellites
weak poles split off are no candidates (QB_FOLLOW_Z_RATIO). The pole sum and its roots are unchanged: a pole that
crosses the floor changes which poles name the bracket, not the root.

Model pole sums: two strong poles at -1 and +1 (weight 0.01) and a weak one between them.
"""
import numpy as np
import pytest

from src.Base.numerics.constants import QB_LABEL_WEIGHT_FLOOR
from src.Solvers.qp_equation import PoleSum, bracket_labels, bracketed_root, largest_weight_root

POL = np.array([-1.0, 0.1, 1.0])


def sums(weak):
    # weak: relative to the largest weight
    return np.array([0.01, 0.01 * weak, 0.01]), POL, 0.0


@pytest.mark.parametrize('weak', [1e-20, 1e-14, 1e-11])
def test_a_weak_pole_names_no_bracket(weak):
    num, pol, a = sums(weak)
    w, _ = largest_weight_root(num, pol, a)
    assert bracket_labels(num, pol, a, w) == (0, 2)


def test_a_real_pole_still_names_the_bracket():
    num, pol, a = sums(1e-4)
    w, _ = largest_weight_root(num, pol, a)
    lo, hi = bracket_labels(num, pol, a, w)
    assert 1 in (lo, hi)


@pytest.mark.parametrize('weak', [1e-20, 1e-14, 1e-11])
def test_the_satellite_beside_a_weak_pole_is_not_followed(weak):
    num, pol, a = sums(weak)
    w, z = largest_weight_root(num, pol, a)
    # started right at the weak pole, nearest would be its satellite
    got, zg = bracketed_root(num, pol, a, 0.1, labels=(0, 2))
    assert got == w and zg == z


def test_the_root_is_continuous_where_a_pole_crosses_the_floor():
    """Below and above the floor the followed root is the pole sum's own root of largest weight: the labels change,
    the root does not."""
    below, above = QB_LABEL_WEIGHT_FLOOR * (1 - 1e-6), QB_LABEL_WEIGHT_FLOOR * (1 + 1e-6)
    roots = []
    for weak in (below, above):
        num, pol, a = sums(weak)
        w, _ = largest_weight_root(num, pol, a)
        labels = bracket_labels(num, pol, a, w)
        roots.append((bracketed_root(num, pol, a, w, labels=labels)[0], w, labels))
    (r0, w0, l0), (r1, w1, l1) = roots
    assert l0 == (0, 2) and 1 in l1
    assert r0 == w0 and r1 == w1
    assert abs(r1 - r0) < 1e-10


def test_signed_sums_keep_every_label():
    num, pol, a = np.array([0.01, -1e-14, 0.01]), POL, 0.0
    poles = PoleSum(num, pol, a)
    m = int(np.searchsorted(poles.pol, 0.05)) - 1
    assert poles.strong_labels_of(m) == poles.labels_of(m)


# A labelled pole is found by position among all poles, pruned or not. At a symmetric reference the coupling of
# a degenerate pair sits on one member; once the symmetry breaks it can pass to the partner, leaving the labelled pole
# at noise weight, which the prune keeps on one machine and drops on another (cyanogen: 21652 at 3e-3 at the linear
# reference, 2e-25 on the zig-zag). Model: strong poles at -1 and +1, the labelled pole at 0.1 and its partner 1e-6
# above, the bare level at 0.5 (its quasiparticle root, Z ~ 0.9, lies between 0.1 and 1).
PAIR = np.array([-1.0, 0.1, 0.1 + 1e-6, 1.0])


def pair_sums(labelled):
    # the labelled pole's weight at the displaced geometry; the partner now carries the coupling
    return np.array([0.01, labelled, 1e-3, 0.01]), PAIR, 0.5


@pytest.mark.parametrize('labelled', [1e-30, 1e-26, 1e-20, 1e-12])
def test_a_labelled_pole_left_at_noise_weight_keeps_the_bracket(labelled):
    """Pruned (1e-30, 1e-26) or kept (1e-20, 1e-12), the labelled pole bounds the same bracket: the root followed is
    the same to the prune's Weyl bound, and it is followed, not re-picked by weight."""
    ref = np.array([0.01, 1e-20, 1e-3, 0.01])
    w_ref, _ = bracketed_root(ref, PAIR, 0.5, 0.5, labels=(1, 3))
    seen = {}
    w, z = bracketed_root(*pair_sums(labelled), 0.5, labels=(1, 3), out=seen)
    assert seen['followed'] is True
    assert 0.1 < w < 1.0
    assert abs(w - w_ref) < 1e-9


def test_the_prune_threshold_does_not_move_the_followed_root():
    num, pol, a = pair_sums(1e-26)
    got = {tol: bracketed_root(num, pol, a, 0.5, labels=(1, 3), tol=tol)[0] for tol in (1e-15, 1e-12, 1e-9)}
    assert max(got.values()) - min(got.values()) < 1e-9


def test_a_root_outside_the_labelled_positions_is_not_followed():
    """Where the labelled pole is pruned, the pruned equation's interval (-1, 0.1 + 1e-6) reaches below the labelled
    position 0.1; its root there is outside the bracket and is not taken even when the seed sits below 0.1."""
    seen = {}
    w, _ = bracketed_root(*pair_sums(1e-30), 0.0, labels=(1, 3), out=seen)
    assert seen['followed'] is True and seen['switched'] is None and w > 0.1


def test_a_lost_bracket_takes_the_largest_weight_and_is_flagged():
    from src.Base.numerical_flags import collecting
    from src.SingleReference.GW.quasi_boson import QPqb
    num, pol, a = pair_sums(1e-30)
    qb = QPqb.__new__(QPqb)
    qb.branch_log = []
    qb._all_poles = lambda p: (num, pol, a)
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='is gone here'):
        # the two labelled positions out of order: 1.0 below 0.1
        w, z = qb.solve_diag(7, w0=0.5, labels=(3, 1))
    assert (w, z) == largest_weight_root(num, pol, a)
    assert [f['flag'] for f in flags] == ['qp_branch_lost']
    assert qb.branch_log[-1]['orbital'] == 7 and qb.branch_log[-1]['lost'] == (3, 1)
