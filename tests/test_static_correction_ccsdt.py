"""The CCSDT static correction correlates every electron and says so.

- ncore != 0 with kind='ccsdt' is refused (the CCSDT density has no
  frozen-core path, so the frozen-core count is not dropped silently);
- the DF factor B_aa is used for the final contraction, and an exact factor
  gives the dense answer.
H2/sto-3g; the CCSDT solve is a fraction of a second.
"""
import numpy as np
import pytest
from pyscf import ao2mo, gto, scf

from src.SingleReference.ADC.static_correction import build_static_correction


def _h2():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    return mol, scf.RHF(mol).run()


def _exact_factor(mol, mf):
    n = mf.mo_coeff.shape[1]
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n).reshape(n * n, n * n)
    w, v = np.linalg.eigh(eri)
    keep = w > 1e-12
    return (v[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)


def test_ccsdt_static_refuses_a_frozen_core_count():
    mol, mf = _h2()
    with pytest.raises(NotImplementedError, match='frozen-core'):
        build_static_correction(mf, mol, kind='ccsdt', ncore=1)
    with pytest.raises(NotImplementedError, match='frozen-core'):
        build_static_correction(mf, mol, kind='ccsdt', ncore=1, spin='spinorbital')


def test_ccsdt_static_contracts_with_the_df_factor():
    mol, mf = _h2()
    dense = build_static_correction(mf, mol, kind='ccsdt')
    exact_df = build_static_correction(mf, mol, kind='ccsdt', B_aa=_exact_factor(mol, mf))
    assert np.max(np.abs(dense - exact_df)) < 1e-9
    halved = build_static_correction(mf, mol, kind='ccsdt', B_aa=0.5 * _exact_factor(mol, mf))
    assert np.max(np.abs(dense - halved)) > 1e-3
