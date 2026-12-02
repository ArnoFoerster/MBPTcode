"""`lapack_safe_eigh` one past the 32-bit LAPACK workspace boundary.

`numpy.linalg.eigh`'s divide-and-conquer workspace 1 + 6n + 2n^2 overflows a
32-bit LAPACK integer above n = 32766 (`test_lapack_safe_eigh`), and
`lapack_safe_eigh` takes scipy's RRR driver there. Here n = 32768, one past
the boundary, on the second-difference matrix 4 - 2 (shifts), whose spectrum
is known in closed form (4 - 2 cos(k pi / (n + 1))): every eigenvalue to
1e-12 and three eigenvectors' residuals to 1e-10.

About 30 GB and 11 minutes on one 128-core node at 32 MKL threads, more than
two hours at 2 threads, so the file is in the heavy tier.

Run: python -m pytest tests/test_lapack_safe_eigh_past_the_boundary.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.utils.linear_algebra.diagonalization import evd_fits, lapack_safe_eigh

#: one past the first order whose divide-and-conquer workspace overflows int32
ORDER = 32768


def test_one_past_the_boundary_is_solved():
    n = ORDER
    assert not evd_fits(n)
    m = np.zeros((n, n))
    idx = np.arange(n)
    m[idx, idx] = 4.0
    m[idx[:-1], idx[1:]] = m[idx[1:], idx[:-1]] = -1.0
    w, v = lapack_safe_eigh(m)
    exact = np.sort(4.0 - 2.0 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1)))
    assert np.abs(w - exact).max() < 1e-12
    for k in (0, n // 2, n - 1):
        assert np.linalg.norm(m @ v[:, k] - w[k] * v[:, k]) < 1e-10


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
