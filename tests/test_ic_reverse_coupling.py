"""Internal conversion with the two orderings of a non-Hermitian coupling
(rates.internal_conversion_rate d_reverse, StateMinimum.d_ground_reverse).

Checks:

  1. A Hermitian method's reverse ordering, F_n0 = -F_0n exactly, gives the
     same bits as no reverse ordering at all (k_ic and every mode).
  2. A non-Hermitian pair takes |d_k|^2 = -F_0n,k F_n0,k: equal to the rate
     of the coupling sqrt(-F_0n F_n0) to 1e-14, and quadratic in it.
  3. A mode whose product is negative contributes nothing, warned about and
     flagged 'ic_coupling_product_negative'; a reverse of another shape is
     refused.
  4. The readers: an ADC(2) minimum (`from_adc2`) and a GW-BSE record
     (`from_gw_bse_record`) fill F_n0 = -F_0n; a minimum without the field
     (an old store's record) reads as Hermitian (None).

Run: python -m pytest tests/test_ic_reverse_coupling.py
"""
import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.photophysics import rates
from src.photophysics.minimum import StateMinimum, from_adc2, from_gw_bse_record
from src.properties import franck_condon

OMEGA = np.array([0.004, 0.009, 0.015])
S_K = np.array([0.3, 0.2, 0.05])
D_K = np.array([1e-3, -2e-3, 4e-4])


def rho(de):
    return franck_condon.fc_weighted_dos(de, S_K, OMEGA, 300.0, lambda_classical=0.002)


def rate(d, r=None):
    return rates.internal_conversion_rate(0.05, d, OMEGA, rho, 300.0, d_reverse=r)


def test_hermitian_reverse_is_bitwise():
    k0, p0 = rate(D_K)
    k1, p1 = rate(D_K, -D_K)
    assert k0 == k1 and np.array_equal(p0, p1)


def test_non_hermitian_product():
    r = -D_K * np.array([1.3, 0.7, 2.0])
    k, per = rate(D_K, r)
    ref_k, ref_per = rate(np.sqrt(-D_K * r))
    assert k == pytest.approx(ref_k, rel=1e-14)
    assert np.allclose(per, ref_per, rtol=1e-14, atol=0.0)
    k2, _ = rate(2.0 * D_K, r)
    assert k2 == pytest.approx(2.0 * k, rel=1e-12)


def test_negative_product_and_shape():
    r = -D_K.copy()
    r[1] = D_K[1]                       # the two orderings disagree in sign
    got = []
    with collecting(got), pytest.warns(RuntimeWarning, match='disagree in sign'):
        k, per = rate(D_K, r)
    assert [f['flag'] for f in got] == ['ic_coupling_product_negative']
    assert per[1] == 0.0
    ref = rate(np.where(np.arange(3) == 1, 0.0, D_K))[1]
    assert np.allclose(per, ref, rtol=1e-14, atol=0.0)
    with pytest.raises(ValueError, match='reverse'):
        rate(D_K, D_K[:2])


def test_readers_fill_the_hermitian_reverse():
    d = np.arange(9.0).reshape(3, 3) - 4.0
    m = from_adc2('S1', np.zeros((3, 3)), -1.0, [0.2, 0.3], [0.1, 0.25], d_ground=d)
    assert np.array_equal(m.d_ground_reverse, -d)
    assert from_adc2('S1', np.zeros((3, 3)), -1.0, [0.2], [0.1]).d_ground_reverse is None
    props = {'coords_bohr': np.zeros((3, 3)), 'e0': -1.0,
             'energy': {'S1': -0.8, 'T1': -0.85}, 'omega': {'S1': 0.2, 'T1': 0.15},
             'emitter': 'S1', 'reservoir': 'T1', 'f_osc': np.ones(2),
             'dipole': np.ones((2, 3)), 'socme': np.ones((3, 2)), 'd_ground': d,
             'soc_dv_cart': np.zeros((3, 3)), 'soc_dv_paths': {}}
    g = from_gw_bse_record({'props': props, 'solvation': 'gas'}, 'S1')
    assert np.array_equal(g.d_ground_reverse, -d)
    old = {k: v for k, v in m.to_record().items() if k != 'd_ground_reverse'}
    assert StateMinimum(**old).d_ground_reverse is None
