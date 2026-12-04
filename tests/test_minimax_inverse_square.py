"""The minimax imaginary-time grid also represents 1/x^2 over the ranges a
Laplace-factorized GW density spans.

A Laplace form of the linearized GW density (the Sigma_c poles between two
Green's functions) needs 1/x for its single poles and, through the divided
differences of the occupied-occupied and virtual-virtual double poles,
1/x^2 = int tau exp(-x tau) dtau from the same nodes:

    1/x^2 ~= sum_k w_k tau_k exp(-x tau_k)      for x in [e_min, e_max].

`minimax_time_grid` is fitted to 1/x alone, so this checks the second use:
over water's range (x from 1.05 to 48.8 Ha, Omega_1 + gap to the widest
transition, cc-pVDZ) and two wider ones (spans 150 and 500 times the lowest
denominator), the relative error of 1/x^2 at the smallest tabulated size that
reaches BAR, and at the largest tabulated size.

Run: python tests/test_minimax_inverse_square.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.utils.grids.grids import minimax_tau_supported_sizes, minimax_time_grid

#: relative error of 1/x^2 a Laplace density needs: below the 1e-6 eV level
#: of the quasiparticle energies it feeds (an exponential sum of 4e-6 moved
#: water's one-shot IPs by less than 1e-6 eV)
BAR = 1e-6
#: (e_min, e_max, the size at which BAR must be reached), Hartree
RANGES = ((1.05, 48.8, 14), (0.4, 60.0, 18), (0.3, 150.0, 20))


def inverse_square_error(ntau, e_min, e_max, npts=4000):
    """max over x in [e_min, e_max] of |x^2 sum_k w_k tau_k exp(-x tau_k) - 1|."""
    tau, w = minimax_time_grid(ntau, e_min, e_max)
    x = np.geomspace(e_min, e_max, npts)
    return float(np.max(np.abs(np.exp(-np.outer(x, tau)) @ (w * tau) * x * x - 1.0)))


@pytest.mark.parametrize('e_min,e_max,ntau', RANGES)
def test_inverse_square_reaches_the_bar(e_min, e_max, ntau):
    assert inverse_square_error(ntau, e_min, e_max) < BAR


@pytest.mark.parametrize('e_min,e_max,ntau', RANGES)
def test_largest_grid_is_converged(e_min, e_max, ntau):
    largest = max(minimax_tau_supported_sizes())
    assert inverse_square_error(largest, e_min, e_max) < 1e-8


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
