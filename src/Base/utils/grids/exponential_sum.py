"""An exponential sum for 1/x and 1/x^2 on one range, from the tabulated
minimax grids.

    1/x   ~ sum_k w_k e^{-x s_k},        1/x^2 ~ sum_k w_k s_k e^{-x s_k}

on [x_min, x_max], with the same nodes and weights for both (the second is
the first differentiated in x): a Laplace-factorized density needs 1/x for
its single poles and 1/x^2 for the divided differences of its double poles.
The nodes are those of `minimax_time_grid`: the minimax imaginary-time grids
of Kaltak, Klimes and Kresse, J. Chem. Theory Comput. 10, 2498 (2014), as
tabulated by the GreenX library (Azizi et al., J. Open Source Softw. 8, 5570
(2023); Apache-2.0, see NOTICE next to the tables and at the repository root):
a table row chosen by x_max / x_min and rescaled, no optimizer, so the same
range gives the same nodes on every machine. The loader refuses a table whose
nodes and weights are not all positive (`require_positive_tau_tables`), so
the sum cancels nothing (`exponential_sum_cancellation` is 1). The 1/x^2 use
is not what the tables are fitted to, so the size is the smallest tabulated
one of at least the size asked, tabulated for the range ratio, that meets
LAPLACE_SUM_TOL in both; a range no table covers to that bar is refused,
never served by the widest row.
"""
import numpy as np

from src.Base.numerics.constants import LAPLACE_SUM_TOL
from src.Base.utils.grids.grids import (load_minimax_tau_data, minimax_tau_supported_sizes,
                                       minimax_time_grid)

#: sample points of the error and the cancellation, geometric on the range
_SAMPLES = 2000


def exponential_sum_cancellation(s, w, x_min, x_max):
    """max over x in [x_min, x_max] of sum_k |w_k e^{-x s_k}| / |sum_k w_k e^{-x s_k}|:
    the factor by which the sum amplifies the roundoff of its terms."""
    x = np.geomspace(x_min, x_max, _SAMPLES)
    terms = np.asarray(w)[None, :] * np.exp(-np.outer(x, s))
    return float((np.abs(terms).sum(1) / np.abs(terms.sum(1))).max())


def exponential_sum_error(s, w, x_min, x_max):
    """The largest relative error of the sum on [x_min, x_max] as 1/x and as 1/x^2."""
    x = np.geomspace(x_min, x_max, _SAMPLES)
    E = np.exp(-np.outer(x, s))
    return float(max(np.abs(x * (E @ w) - 1.0).max(),
                     np.abs(x * x * (E @ (w * s)) - 1.0).max()))


def exponential_sum(x_min, x_max, at_least):
    """(s, w, error, cancellation): the minimax time grid of the smallest
    tabulated size of at least `at_least` nodes whose table covers the range
    ratio x_max / x_min (below its widest tabulated range) and whose relative
    error on [x_min, x_max] as 1/x and as 1/x^2 (`exponential_sum_error`) is at
    most LAPLACE_SUM_TOL. Refused, naming the range, where no such size
    exists."""
    ratio = x_max / x_min
    tables = load_minimax_tau_data()
    sizes = [n for n in minimax_tau_supported_sizes()
             if n >= at_least and ratio < tables[str(n)]['energy_range'][-1]]
    errors = {}
    for n in sizes:
        s, w = minimax_time_grid(n, x_min, x_max)
        errors[n] = exponential_sum_error(s, w, x_min, x_max)
        if errors[n] <= LAPLACE_SUM_TOL:
            return s, w, errors[n], exponential_sum_cancellation(s, w, x_min, x_max)
    raise ValueError(
        f'no tabulated minimax time grid of at least {at_least} nodes represents 1/x '
        f'and 1/x^2 on [{x_min}, {x_max}] (range ratio {ratio:.4g}) to '
        f'LAPLACE_SUM_TOL ({LAPLACE_SUM_TOL}): sizes tabulated past that ratio '
        f'{sorted(errors) or "none"}, their errors '
        f'{[float(f"{e:.2g}") for e in errors.values()] or "none"}')
