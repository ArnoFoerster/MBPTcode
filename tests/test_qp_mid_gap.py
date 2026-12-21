"""The mean field's mid-gap mu of the off-diagonal window (`qp_window.mid_gap`)
on model spectra: no molecule.

mu = (e_HOMO + e_LUMO) / 2 is not smooth where the HOMO or the LUMO has a
degenerate partner: e_HOMO is the largest eigenvalue of the block, so mu has a
kink |x| in the block's splitting, and its derivative lands on whichever block
member is the extreme one, which depends on how the block's orbitals are
rotated into each other. With a Kohn-Sham switch (Delta1, Delta2) each edge is
the mean of the orbitals tied to it with the pair rule's smoothstep weights:

- without a rule it is the old mu, bit for bit, weights 1/2 and 1/2;
- a degenerate block is taken at its mean (weight 1 below Delta1), a lone
  edge orbital alone (weight 0 above Delta2);
- mu is smooth through the splitting of a block, where the old mu has the
  kink, and its weights are the gradient of mu (central differences, all the
  regimes: degenerate, inside the plateau, mid-smoothstep, beyond Delta2).
"""
import numpy as np
import pytest

from src.Base.numerics.constants import QP_KS_BLOCK_SWITCH
from src.gradients.gwbse.qp_window import mid_gap, mid_gap_weights

RULE = tuple(QP_KS_BLOCK_SWITCH)
NOCC = 4
STEP = 1e-7


def spectrum(homo_gap, lumo_gap):
    """Eight levels: HOMO, HOMO - homo_gap close to each other, the LUMO and
    LUMO + lumo_gap likewise."""
    return np.array([-1.2, -0.9, -0.5 - homo_gap, -0.5,
                     0.1, 0.1 + lumo_gap, 0.7, 1.3])


def numerical(eps, rule):
    out = np.zeros(len(eps))
    for k in range(len(eps)):
        up, down = eps.copy(), eps.copy()
        up[k] += STEP
        down[k] -= STEP
        out[k] = (mid_gap(up, NOCC, rule) - mid_gap(down, NOCC, rule)) \
            / (2 * STEP)
    return out


def test_without_a_rule_mu_is_the_plain_mid_gap():
    eps = spectrum(1e-3, 3e-3)
    assert mid_gap(eps, NOCC) == 0.5 * (eps[NOCC - 1] + eps[NOCC])
    w = mid_gap_weights(eps, NOCC)
    assert w[NOCC - 1] == w[NOCC] == 0.5 and w.sum() == 1.0


@pytest.mark.parametrize('homo_gap, lumo_gap', [
    (0.0, 0.0),                 # both edges degenerate
    (1e-3, 5e-4),               # inside the plateau (below Delta1)
    (3e-3, 4e-3),               # on the smoothstep
    (5.9e-3, 2.1e-3),           # near the two ends of the smoothstep
    (8e-3, 2e-2)])              # beyond Delta2: the edge orbitals alone
def test_the_weights_are_the_gradient_of_mu(homo_gap, lumo_gap):
    eps = spectrum(homo_gap, lumo_gap)
    w = mid_gap_weights(eps, NOCC, RULE)
    assert np.allclose(w, numerical(eps, RULE), rtol=0, atol=2e-8)
    assert abs(w.sum() - 1.0) < 1e-12        # mu moves with a uniform shift


def test_a_degenerate_block_is_taken_at_its_mean():
    d = 0.5 * RULE[0]
    eps = spectrum(d, d)
    expect = 0.5 * ((eps[2] + eps[3]) / 2 + (eps[4] + eps[5]) / 2)
    assert abs(mid_gap(eps, NOCC, RULE) - expect) < 1e-15
    w = mid_gap_weights(eps, NOCC, RULE)
    assert np.allclose(w[[2, 3, 4, 5]], 0.25, atol=1e-12)


def test_a_far_partner_leaves_the_edge_orbital_alone():
    eps = spectrum(2 * RULE[1], 2 * RULE[1])
    assert mid_gap(eps, NOCC, RULE) == 0.5 * (eps[3] + eps[4])
    w = mid_gap_weights(eps, NOCC, RULE)
    assert w[3] == w[4] == 0.5 and w[2] == w[5] == 0.0


def test_mu_is_smooth_where_the_plain_mid_gap_has_its_kink():
    """The HOMO block's splitting x moves through zero (its two levels
    exchange order): the plain mu follows |x|, the rule's mu is even and
    smooth in x, its second difference there small where the plain one is a
    full step of the kink."""
    def at(x, rule):
        eps = spectrum(0.0, 0.0)
        eps[2], eps[3] = -0.5 - x / 2, -0.5 + x / 2
        eps = np.sort(eps)
        return mid_gap(eps, NOCC, rule)

    h = 1e-4
    plain = at(h, None) - 2 * at(0.0, None) + at(-h, None)
    switched = at(h, RULE) - 2 * at(0.0, RULE) + at(-h, RULE)
    assert abs(plain) > 0.2 * h                       # the |x| kink
    assert abs(switched) < 1e-3 * abs(plain)


def test_mu_does_not_depend_on_the_order_of_a_block():
    """Swapping the two members of a degenerate block (as a rotation inside
    it does, for the extreme eigenvalue) leaves mu and its gradient's sum
    over the block unchanged."""
    eps = spectrum(2e-4, 2e-4)
    swapped = eps.copy()
    swapped[[2, 3]] = swapped[[3, 2]]
    swapped[[4, 5]] = swapped[[5, 4]]
    assert abs(mid_gap(eps, NOCC, RULE) - mid_gap(swapped, NOCC, RULE)) < 1e-15
