"""The exponential sum fitted to 1/x and 1/x^2 on one range
(`Base.utils.grids.laplace_fit`), and the node count of the grid subspace's
linearized density (`IsdfSubspaceNumerics.laplace_nodes`).

- On dodecane cc-pVDZ's pole range the fit is deterministic (ranges that
  differ by roundoff, 1e-8, give the same nodes in units of the lowest pole;
  unrounded, every such change gave another fit with cancellation from 1 to
  4e4) and well conditioned (cancellation at most LAPLACE_CANCEL_MAX), and
  meets 1e-6 relative in 1/x and 1/x^2 with 12 nodes;
- on a short range it drops nodes rather than accept cancellation;
- the range is rounded UP to three digits, also just above a digit boundary;
- the node count defaults to 12, enters the identity away from it, and is
  refused below 4 or when not an integer.

Run: python tests/test_exponential_sum_fit.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import LAPLACE_CANCEL_MAX
from src.Base.numerics.numerics import IsdfSubspaceNumerics, Numerics
from src.Base.utils.grids.laplace_fit import exponential_sum_fit, rounded_range


#: (x_min, x_max) of dodecane cc-pVDZ's pole range, Ha
DODECANE_RANGE = (0.975, 28.1)


def test_laplace_fit_is_deterministic_and_well_conditioned():
    """Pole ranges that differ by roundoff give the same nodes in units of
    x_min. Unrounded, every 1e-8 change gave another fit with cancellation
    from 1 to 4e4."""
    x_min, x_max = DODECANE_RANGE
    fits = [exponential_sum_fit(x_min * (1 + 1e-8 * k), x_max, 12) for k in range(4)]
    s0 = fits[0][0] * x_min
    for k, (s, w, error, cancel) in enumerate(fits):
        assert len(s) == 12
        assert np.allclose(s * x_min * (1 + 1e-8 * k), s0, rtol=1e-12, atol=0)
        assert cancel <= LAPLACE_CANCEL_MAX and error < 1e-6
    s, w, _, _ = fits[0]
    x = np.geomspace(x_min, x_max, 500)
    E = np.exp(-np.outer(x, s))
    assert np.abs(x * (E @ w) - 1).max() < 1e-6
    assert np.abs(x * x * (E @ (w * s)) - 1).max() < 1e-6
    # a short range (too many nodes cancel) drops nodes instead
    s, w, error, cancel = exponential_sum_fit(1.0, 10.0, 12)
    assert cancel <= LAPLACE_CANCEL_MAX and len(s) < 12


def test_the_range_is_rounded_up():
    for ratio, want in ((28.16, 28.2), (100.04, 101.0), (10.004, 10.1), (1000.4, 1010.0),
                        (99.99, 100.0), (123.0, 123.0), (1.5, 2.0)):
        assert rounded_range(1.0, ratio) == want
        assert rounded_range(0.7, 0.7 * ratio) >= max(ratio, 2.0) * (1 - 1e-15)


def test_the_node_setting():
    assert IsdfSubspaceNumerics().laplace_nodes == 12
    assert Numerics(isdf={'level': 'G2'}).identity() == Numerics(
        isdf={'level': 'G2', 'subspace': {'laplace_nodes': 12}}).identity()
    assert Numerics(isdf={'level': 'G2'}).identity() != Numerics(
        isdf={'level': 'G2', 'subspace': {'laplace_nodes': 10}}).identity()
    for bad in (3, 4.5, True):
        with pytest.raises(ValueError, match='laplace_nodes'):
            IsdfSubspaceNumerics(laplace_nodes=bad)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
