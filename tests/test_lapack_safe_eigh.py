"""The eigensolve of an auxiliary metric of any size (`lapack_safe_eigh`).

`numpy.linalg.eigh` calls LAPACK's divide-and-conquer driver, whose workspace
1 + 6n + 2n^2 overflows a 32-bit LAPACK integer above n = 32766: a 676-atom
aug-cc-pVDZ film cluster (naux 35883) stopped after its 26 h SCF with
"DSTEDC parameter number 8 had an illegal value" and a LinAlgError.
`lapack_safe_eigh` keeps that call, and its bits,
where the workspace fits (`evd_fits`), and takes scipy's RRR driver ('evr',
26n words) above it.

  * the boundary is n = 32766 (1 + 6n + 2n^2 <= 2^31 - 1);
  * below it the call is `numpy.linalg.eigh`, bitwise, on water's cc-pVDZ-RI
    metric, and `metric_eigensystem` returns it;
  * the RRR driver, forced on that metric, agrees with it to the metric's
    own round-off (eigenvalues to 1e2 eps of the largest, the reconstructed
    metric to 1e2 eps of its norm);
  * with MBPT_SLOW_GATES=1: n = 32768, one past the boundary, on the
    second-difference matrix 4 - 2 (shifts), whose spectrum is known in closed
    form (4 - 2 cos(k pi / (n + 1))): every eigenvalue to 1e-12 and three
    eigenvectors' residuals to 1e-10. ~30 GB; about 11 min on one 128-core
    cluster node at 32 MKL threads; at 2 threads beside other tests it did
    not finish in 2 h.

Run: python -m pytest tests/test_lapack_safe_eigh.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import df, gto

from src.Base.factorization import separable_ri
from src.Base.utils.linear_algebra import diagonalization
from src.Base.utils.linear_algebra.diagonalization import evd_fits, lapack_safe_eigh
from tests.molecules import WATER_ROUNDED

EPS = np.finfo(float).eps
#: the first order whose divide-and-conquer workspace overflows int32
BEYOND = 32767

SLOW = pytest.mark.skipif(
    not os.environ.get('MBPT_SLOW_GATES'),
    reason='an n = 32768 eigensolve takes ~30 GB and 11 min on 32 threads; '
           'MBPT_SLOW_GATES=1 runs it')


@pytest.fixture(scope='module')
def metric():
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    auxmol = df.addons.make_auxmol(mol, 'cc-pvdz-ri')
    return np.ascontiguousarray(auxmol.intor('int2c2e', aosym='s1'))


def test_the_boundary_is_where_the_workspace_overflows():
    assert evd_fits(BEYOND - 1) and not evd_fits(BEYOND)
    assert 1 + 6 * (BEYOND - 1) + 2 * (BEYOND - 1) ** 2 <= 2 ** 31 - 1
    assert 1 + 6 * BEYOND + 2 * BEYOND ** 2 > 2 ** 31 - 1


def test_below_the_boundary_it_is_numpys_call_bitwise(metric):
    w, v = lapack_safe_eigh(metric)
    w0, v0 = np.linalg.eigh(metric)
    assert np.array_equal(w, w0) and np.array_equal(v, v0)
    separable_ri._METRIC_ROOTS.clear()
    entry = separable_ri.metric_eigensystem(metric)
    assert np.array_equal(entry['w'], w0) and np.array_equal(entry['v'], v0)


def test_the_rrr_driver_agrees_to_the_metrics_round_off(metric, monkeypatch):
    monkeypatch.setattr(diagonalization, 'evd_fits', lambda n: False)
    w, v = lapack_safe_eigh(metric)
    w0, _ = np.linalg.eigh(metric)
    assert np.abs(w - w0).max() < 1e2 * EPS * np.abs(w0).max()
    rebuilt = (v * w) @ v.T
    assert np.abs(rebuilt - metric).max() < 1e2 * EPS * np.abs(metric).max()
    assert np.abs(v.T @ v - np.eye(len(w))).max() < 1e2 * EPS * len(w)


@SLOW
def test_one_past_the_boundary_is_solved():
    n = BEYOND + 1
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
