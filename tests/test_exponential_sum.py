"""The exponential sum for 1/x and 1/x^2 on one range
(`Base.utils.grids.exponential_sum`), and the node count of the grid
subspace's linearized density (`IsdfSubspaceNumerics.laplace_nodes`).

- On dodecane cc-pVDZ's pole range (0.975 to 28.1 Ha) 12 nodes are the
  tabulated minimax grid itself (no optimizer: the same bits on every
  machine), meet LAPLACE_SUM_TOL in 1/x and 1/x^2 (7.8e-8), have positive
  weights (cancellation 1), and ranges that differ by roundoff (1e-8) give the
  same nodes in units of x_min. The nonlinear fit this replaces stopped at
  node sets that depended on the platform's floating-point path (on [1, 10]
  one machine kept 12 nodes, another 10) and cancelled by up to 4e4.
- The size is the smallest tabulated one of at least the size asked that
  meets the bar: 12 on a short range when 12 are asked, 12 on dodecane's when
  8 are asked (10 reach only 2.6e-6), 18 on a range 500 wide; a size is taken
  only where its table is tabulated past the range ratio, and a range no table
  covers is refused, naming it (never served by the widest row);
- every tabulated node and weight is positive (the loader refuses a table
  that is not, so the sum cancels nothing).
- The node count defaults to 12, enters the identity away from it, and is
  refused below 4 or when not an integer.

Run: python tests/test_exponential_sum.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import LAPLACE_SUM_TOL
from src.Base.numerics.numerics import IsdfSubspaceNumerics, Numerics
from src.Base.utils.grids.exponential_sum import (exponential_sum,
                                                  exponential_sum_error)
from src.Base.utils.grids.grids import (load_minimax_tau_data, minimax_time_grid,
                                       require_positive_tau_tables)

#: (x_min, x_max) of dodecane cc-pVDZ's pole range, Ha
DODECANE_RANGE = (0.975, 28.1)


def test_the_sum_is_the_table_and_meets_the_bar():
    x_min, x_max = DODECANE_RANGE
    s, w, error, cancel = exponential_sum(x_min, x_max, 12)
    table = minimax_time_grid(12, x_min, x_max)
    assert np.array_equal(s, table[0]) and np.array_equal(w, table[1])
    assert error <= LAPLACE_SUM_TOL and error < 1e-7
    assert cancel == 1.0 and (w > 0).all()
    x = np.geomspace(x_min, x_max, 777)
    E = np.exp(-np.outer(x, s))
    assert np.abs(x * (E @ w) - 1).max() < LAPLACE_SUM_TOL
    assert np.abs(x * x * (E @ (w * s)) - 1).max() < LAPLACE_SUM_TOL
    for k in range(1, 4):
        jittered = exponential_sum(x_min * (1 + 1e-8 * k), x_max, 12)[0]
        assert np.allclose(jittered * x_min * (1 + 1e-8 * k), s * x_min, rtol=1e-13, atol=0)


@pytest.mark.parametrize('x_min,x_max,asked,size', [
    (1.0, 10.0, 12, 12), (0.975, 28.1, 8, 12), (0.3, 150.0, 12, 18)])
def test_the_size_rule(x_min, x_max, asked, size):
    s, w, error, cancel = exponential_sum(x_min, x_max, asked)
    assert len(s) == size and error <= LAPLACE_SUM_TOL and cancel == 1.0
    smaller = [n for n in (6, 8, 10, 12, 14, 16) if asked <= n < size]
    for n in smaller:
        assert exponential_sum_error(*minimax_time_grid(n, x_min, x_max), x_min, x_max) \
            > LAPLACE_SUM_TOL


def test_a_range_no_table_covers_is_refused():
    """A range ratio past every table's widest row is refused, naming it,
    rather than served by that row; past the asked size's widest, the next
    size that is tabulated there is taken."""
    with pytest.raises(ValueError, match=r'range ratio 1e\+08.*sizes tabulated past that ratio none'):
        exponential_sum(1e-4, 1e4, 12)
    s, _, error, _ = exponential_sum(1.0, 3e4, 12)        # the 12-point table stops at 2.5e4
    assert len(s) > 12 and error <= LAPLACE_SUM_TOL


def test_the_tau_tables_are_positive_and_a_bad_one_is_refused():
    """The sum cancels nothing because every tabulated node and weight is
    positive: the loader checks it, and refuses a table that breaks it."""
    tables = load_minimax_tau_data()
    assert all(min(row) > 0.0 for t in tables.values() for row in t['aw_erange_matrix'])
    planted = copy.deepcopy(tables)
    planted['12']['aw_erange_matrix'][3][15] = -1e-3
    with pytest.raises(ValueError, match='12-point tau table, range row 3'):
        require_positive_tau_tables(planted, 'planted')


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
