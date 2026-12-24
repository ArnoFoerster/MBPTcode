"""A quasiparticle root of pole strength slightly above 1.

A continued self-energy has weights of both signs, so its slope at a clean
quasiparticle can be slightly positive and Z = 1/(1 - dSigma/dw) slightly above
1. With the bound of a positive-weight self-energy (Z <= 1) such a root is
passed over for whatever satellite the scan window holds. `SampledEquation`
takes the bound as `z_max`, which only the continued route raises.

The model: Sigma = -0.05/(w + 2) + c/(w - 0.3). The first term gives the root
near w = 0 its positive slope (Z about 1.01), the second one satellite of small
weight beside the pole at 0.3.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Solvers.qp_equation import (SampledEquation, _rank, find_qp_root,
                                     quasiparticle_weight, select_qp_root)
from src.gradients.gwbse.qp_continued import CONTINUED_Z_MAX, ContinuedGrid
from src.gradients.gwbse.qp_set import QuasiparticleSet

A = 0.0


def equation(num, pol, **kw):
    num, pol = np.asarray(num, float), np.asarray(pol, float)
    return SampledEquation(
        lambda w: w - A - float(np.sum(num / (w - pol))),
        lambda w: 1.0 + float(np.sum(num / (w - pol) ** 2)), tol=1e-12, **kw)


def signed(**kw):
    return equation([-0.05, 1e-4], [-2.0, 0.3], **kw)


@pytest.mark.parametrize('follow', [None, -0.02])
def test_the_strict_bound_finds_no_quasiparticle(follow):
    got = find_qp_root(signed(), A, follow=follow)
    assert got.z < 0.05 or got.z > 1.0
    assert not got.quasiparticle


@pytest.mark.parametrize('follow', [None, -0.02])
def test_the_wider_bound_takes_the_quasiparticle(follow):
    got = find_qp_root(signed(z_max=CONTINUED_Z_MAX), A, follow=follow)
    assert abs(got.w + 0.025) < 2e-3
    assert 1.0 < got.z < 1.05
    assert got.quasiparticle


def test_a_satellite_is_left_for_the_quasiparticle_above_one():
    got = find_qp_root(signed(z_max=CONTINUED_Z_MAX), A, follow=0.3)
    assert got.switched is not None
    assert abs(got.w + 0.025) < 2e-3


@pytest.mark.parametrize('follow', [None, -0.02])
def test_positive_weights_give_the_same_bits(follow):
    num, pol = [0.05, 1e-3], [-2.0, 0.1]
    a = find_qp_root(equation(num, pol), A, follow=follow)
    b = find_qp_root(equation(num, pol, z_max=CONTINUED_Z_MAX), A,
                     follow=follow)
    assert (a.w, a.z, a.quasiparticle) == (b.w, b.z, b.quasiparticle)


@pytest.mark.parametrize('estimate', [0.97, 1.10])
def test_a_root_up_to_one_goes_before_one_above(estimate):
    """The rescan holds a root of Z 1.05 and meets a bracket whose root has
    Z 0.97: taken whatever the estimate from one slope says."""
    eq = signed(z_max=CONTINUED_Z_MAX)
    eq._weight = lambda x: estimate
    eq.solve = lambda bracket: [(0.1, 0.97)]
    first, other = (-0.1, 0.0, -1.0, 1.0), (0.05, 0.15, -1.0, 1.0)
    top = eq._largest_beside([[first, other]], {first: [(-0.05, 1.05)]},
                             (0.3, 0.02))
    assert top == (0.1, 0.97)


def test_the_order_of_the_weights():
    z = [0.02, 1.01, 0.8, 1.15, 2.3]
    roots = np.arange(5.0)
    assert select_qp_root(roots, z) == 2
    assert select_qp_root(roots, z, z_max=CONTINUED_Z_MAX) == 2
    assert select_qp_root(roots[[0, 1, 3, 4]], [z[i] for i in (0, 1, 3, 4)],
                          z_max=CONTINUED_Z_MAX) == 1
    # with the strict bound the order is that of the weights alone
    assert sorted(z, key=_rank) == sorted(z)
    assert not quasiparticle_weight(2.3, z_max=CONTINUED_Z_MAX)
    assert not quasiparticle_weight(1.01)


#: a source of the self-energy as the set reads its bound
CONTINUED = SimpleNamespace(z_max=ContinuedGrid.z_max)


@pytest.mark.parametrize('every, source, bound, apart', [
    (True, CONTINUED, CONTINUED_Z_MAX, {4}), (True, None, 1.0, {3, 4}),
    (False, CONTINUED, CONTINUED_Z_MAX, set()), (False, None, 1.0, set())])
def test_only_the_continued_self_energy_raises_the_bound(
        every, source, bound, apart):
    qp_set = QuasiparticleSet.__new__(QuasiparticleSet)
    qp_set.chain = SimpleNamespace(
        sigma_source=source, conventions=SimpleNamespace(
            qp_every=every, qp_z_outside={3: {'z': 1.02}, 4: {'z': 2.5}}))
    assert qp_set.z_max() == bound
    assert qp_set.uncoupled() == apart
