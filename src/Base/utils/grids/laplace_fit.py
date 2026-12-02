"""An exponential sum fitted to 1/x and 1/x^2 on one range, deterministic and
well conditioned.

    1/x   ~ sum_k w_k e^{-x s_k},        1/x^2 ~ sum_k w_k s_k e^{-x s_k}

on [x_min, x_max], with the same nodes and weights for both (the second is
the first differentiated in x): a Laplace-factorized density needs 1/x for
its single poles and 1/x^2 for the divided differences of its double poles.
`minimax_time_grid` is tabulated for 1/x alone; this fits both at once.

Node positions are optimized by variable projection (weights by linear least
squares, both in the relative error), which has many local minima. So that
inputs differing by roundoff give the same nodes and no set amplifies the
roundoff of what it sums (`exponential_sum_cancellation`), the fit

  - runs on the ratio R = x_max / x_min rounded UP to three significant
    digits, in units of x_min (one input for every run whose poles differ by
    roundoff);
  - starts from LAPLACE_FIT_STARTS fixed node sets and keeps the one of
    smallest error among those whose cancellation is at most
    LAPLACE_CANCEL_MAX;
  - takes one node fewer where none is (too many nodes on a short range
    cancel), down to four.
"""
import numpy as np
from scipy.optimize import least_squares

from src.Base.numerics.constants import LAPLACE_CANCEL_MAX, LAPLACE_FIT_STARTS

#: sample points of the fit on [1, R], geometric
_FIT_POINTS = 600
#: sample points of the cancellation, geometric
_CANCEL_POINTS = 200
#: function evaluations of one start
_FIT_EVALUATIONS = 3000
#: the fewest nodes the fit drops to
_FEWEST_NODES = 4


def exponential_sum_cancellation(s, w, x_min, x_max):
    """max over x in [x_min, x_max] of sum_k |w_k e^{-x s_k}| / |sum_k w_k e^{-x s_k}|:
    the factor by which the sum amplifies the roundoff of its terms."""
    x = np.geomspace(x_min, x_max, _CANCEL_POINTS)
    terms = np.asarray(w)[None, :] * np.exp(-np.outer(x, s))
    return float((np.abs(terms).sum(1) / np.abs(terms.sum(1))).max())


def rounded_range(x_min, x_max):
    """x_max / x_min (at least 2) rounded up to three significant digits."""
    ratio = max(x_max / x_min, 2.0)
    unit = 10.0 ** (int(np.floor(np.log10(ratio))) - 2)
    rounded = float(f'{np.ceil(ratio / unit) * unit:.3g}')
    while rounded < ratio:                  # roundoff of ratio / unit at a digit boundary
        rounded = float(f'{rounded + unit:.3g}')
    return rounded


def exponential_sum_fit(x_min, x_max, nodes):
    """(s, w, error, cancellation): the exponential sum of at most `nodes`
    nodes on [x_min, x_max] (module docstring), error the largest relative
    error of 1/x and 1/x^2 on the rounded range and cancellation
    `exponential_sum_cancellation` there. Refused where no set of four or
    more nodes is well conditioned."""
    R = rounded_range(x_min, x_max)
    x = np.geomspace(1.0, R, _FIT_POINTS)

    def design(log_s):
        s = np.exp(log_s)
        E = np.exp(-np.outer(x, s))
        return np.vstack([E * x[:, None], (E * s[None, :]) * x[:, None] ** 2])

    def weights(log_s):
        A = design(log_s)
        w, *_ = np.linalg.lstsq(A, np.ones(A.shape[0]), rcond=None)
        return A, w

    def residual(log_s):
        A, w = weights(log_s)
        return A @ w - 1.0

    bounds = (np.log(1e-4 / R), np.log(60.0))
    for m in range(int(nodes), _FEWEST_NODES - 1, -1):
        best = None
        for k in range(LAPLACE_FIT_STARTS):
            start = np.log(np.geomspace(0.05 * (1 + k % 4) / R, 20.0 / (1 + k // 4), m))
            fit = least_squares(residual, start, method='trf', bounds=bounds,
                                max_nfev=_FIT_EVALUATIONS)
            A, w = weights(fit.x)
            error = float(np.abs(A @ w - 1.0).max())
            cancel = exponential_sum_cancellation(np.exp(fit.x), w, 1.0, R)
            if cancel <= LAPLACE_CANCEL_MAX and (best is None or error < best[2]):
                best = (np.exp(fit.x), w, error, cancel)
        if best is not None:
            s, w, error, cancel = best
            return s / x_min, w / x_min, error, cancel
    raise ValueError(f'no exponential sum of {_FEWEST_NODES} to {nodes} nodes on '
                     f'[1, {R}] has cancellation <= LAPLACE_CANCEL_MAX '
                     f'({LAPLACE_CANCEL_MAX})')
