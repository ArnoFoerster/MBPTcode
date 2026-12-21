"""Integration tests for the CCSDT AO density matrix (src/SingleReference/CC/):

1. Exactness check: for a 2-electron system (H2) CCSD is already FCI, so the
   CCSDT AO 1-RDM must match pyscf's own CCSD 1-RDM essentially exactly --
   this exercises the whole new mf-based chain (integrals-from-mf, T, Lambda,
   1-RDM assembly, spin-summing, AO backtransform) against a trusted oracle.
2. compute_ccsd_density_matrix must reproduce the inline construction the
   test sweeps have always used (mo @ make_rdm1 @ mo.T).
3. Structural-zero check: HF/sto-3g has only 2 virtual spin-orbitals, so T3
   (antisymmetric in 3 virtual indices) is identically zero and the CCSDT
   density must agree with the CCSD one to solver tolerance.
4. The CCSDT density plugs into calc_qp_energy(dm_correction=...) exactly
   like the CCSD and GW densities do; on LiH/sto-3g (8 virtual spin-orbitals,
   |t3| ~ 1e-2) the CCSDT and CCSD corrections must be close but genuinely
   distinct.
"""
import numpy as np
from pyscf import gto, scf, cc

from src.SingleReference.CC.ccsdt import compute_ccsdt_density_matrix, compute_ccsd_density_matrix
from src.SingleReference.GW.qp_energy import calc_qp_energy


def tight_ccsd_ao_density(mf):
    """pyscf CCSD AO density with tightened convergence (the defaults,
    conv_tol_normt=1e-6, leave ~5e-7 noise in the density)."""
    mycc = cc.CCSD(mf)
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-10
    mycc.run()
    dm = mf.mo_coeff @ mycc.make_rdm1() @ mf.mo_coeff.T
    return 0.5 * (dm + dm.T)


def _hf_sto3g():
    return scf.RHF(gto.M(atom='H 0 0 0; F 0 0 0.9', basis='sto-3g')).run()


def test_h2_density_equals_pyscf_ccsd_and_integrates_to_n_electrons():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g')
    mf = scf.RHF(mol).run()

    dm_ccsdt = compute_ccsdt_density_matrix(mf, verbose=False)
    dm_ccsd_ref = tight_ccsd_ao_density(mf)

    diff = np.max(np.abs(dm_ccsdt - dm_ccsd_ref))
    assert diff < 1e-7, f"H2/6-31g CCSDT vs pyscf CCSD (=FCI) density: max diff {diff:.2e}"

    nelec = np.trace(dm_ccsdt @ mf.get_ovlp())
    assert abs(nelec - mol.nelectron) < 1e-8, f"integrates to {nelec:.10f}, not {mol.nelectron}"


def test_ccsd_wrapper_equals_inline_construction():
    mf_hf = _hf_sto3g()
    dm_ccsd_hf = compute_ccsd_density_matrix(mf_hf)
    mycc_hf = cc.CCSD(mf_hf).run()
    dm_inline = mf_hf.mo_coeff @ mycc_hf.make_rdm1() @ mf_hf.mo_coeff.T
    diff = np.max(np.abs(dm_ccsd_hf - dm_inline))
    assert diff < 1e-12, f"max diff {diff:.2e}"


def test_ccsdt_equals_ccsd_density_when_t3_is_structurally_zero():
    """HF/sto-3g has only 2 virtual spin-orbitals, so T3 vanishes identically."""
    mf_hf = _hf_sto3g()
    dm_ccsd_hf = compute_ccsd_density_matrix(mf_hf)
    dm_ccsdt_hf = compute_ccsdt_density_matrix(mf_hf, verbose=False)
    diff = np.max(np.abs(dm_ccsdt_hf - 0.5 * (dm_ccsd_hf + dm_ccsd_hf.T)))
    assert diff < 1e-6, f"max diff {diff:.2e}"


def test_lih_ccsdt_density_correction_is_close_to_ccsd_but_distinct():
    mol_lih = gto.M(atom='Li 0 0 0; H 0 0 1.5957', basis='sto-3g')
    mf_lih = scf.RHF(mol_lih).run()
    dm_ccsdt_lih = compute_ccsdt_density_matrix(mf_lih, verbose=False)
    dm_ccsd_lih = tight_ccsd_ao_density(mf_lih)

    qp_ccsdt = calc_qp_energy(mf_lih, selfenergy='GW', polarizability='BSE',
                              df=False, state='homo', dm_correction=dm_ccsdt_lih)
    qp_ccsd = calc_qp_energy(mf_lih, selfenergy='GW', polarizability='BSE',
                             df=False, state='homo', dm_correction=dm_ccsd_lih)
    qp_plain = calc_qp_energy(mf_lih, selfenergy='GW', polarizability='BSE',
                              df=False, state='homo')

    assert np.isfinite(qp_ccsdt) and qp_ccsdt != qp_plain, (qp_plain, qp_ccsdt)
    assert 1e-9 < abs(qp_ccsdt - qp_ccsd) < 0.1, f"|CCSDT - CCSD| = {abs(qp_ccsdt - qp_ccsd):.3e} eV"
