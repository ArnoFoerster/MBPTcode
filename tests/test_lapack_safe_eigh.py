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
    metric to 1e2 eps of its norm).

The order one past the boundary is solved in
`test_lapack_safe_eigh_past_the_boundary` (heavy tier).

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


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
