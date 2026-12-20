"""The spin-orbital CCSDT integrals of a UHF reference take the one-electron
operator from the mean field (`mf.get_hcore()`), so an ECP or point charges the
mean field carries are in `soei` as they are on the restricted path.

The mean field's core Hamiltonian is replaced here by one with a term that
kinetic + nuclear attraction alone cannot give.
"""
import numpy as np
from pyscf import gto, scf

from src.Base.pyscf.pyscf_interface import uhf_blockstacked_order
from src.SingleReference.CC.ccsdt.integrals import build_spinorbital_integrals_from_mf


def test_uhf_one_electron_integrals_follow_the_mean_field_hcore():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', spin=2, verbose=0)
    mf = scf.UHF(mol).run()
    hcore = mf.get_hcore() + 0.3 * mol.intor('int1e_r')[0] + 0.2 * mol.intor('int1e_ovlp')
    mf.get_hcore = lambda *args, **kwargs: hcore
    ints = build_spinorbital_integrals_from_mf(mf)

    mo_a, mo_b = mf.mo_coeff
    na, nb = mo_a.shape[1], mo_b.shape[1]
    stacked = np.zeros((na + nb, na + nb))
    stacked[:na, :na] = mo_a.T @ hcore @ mo_a
    stacked[na:, na:] = mo_b.T @ hcore @ mo_b
    order = uhf_blockstacked_order(*mf.nelec, na, nb)
    assert np.max(np.abs(ints['soei'] - stacked[np.ix_(order, order)])) < 1e-12
