"""E_HF of a Kohn-Sham density (`rpa_energy.reference_energy`, the E_0^HF of
E_HF + E_c^dRPA) in a one-electron field: the Hartree-Fock mirror takes the
mean field's own core Hamiltonian and nuclear energy, so the field's Tr[h D]
and its pull on the nuclei stay in E_HF as they are in E_KS.

Water (bent), cc-pVDZ, PBE0 density fitted on cc-pvdz-jkfit.

  1. a field in the core Hamiltonian (a solvation loop's held charges,
     `state_models.HFState`): E_HF = E_KS + (E_x^exact - E_xc) to 1e-10 Ha
     (the gas-hcore mirror missed it by 0.12 Ha here).
  2. point charges (pyscf's QM/MM wrap, `PointCharges.mean_field`): the same
     (the gas-hcore mirror missed it by 2.7e-2 Ha).
  3. the gas phase and a PCM mean field: the gas-hcore mirror's energy (with
     the continuum's term) to a few ulp.
"""
import numpy as np
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.environments.environment import PointCharges
from src.environments.solvent_screening import SolventScreening
from src.SingleReference.LinearResponse.rpa_energy import (exx_double_counting,
                                                           reference_energy)
from tests.pins import assert_same

ATOMS = [('O', (0.02, -0.01, 0.1173)), ('H', (0.0, 0.7672, -0.4592)),
         ('H', (0.01, -0.7472, -0.4792))]


def molecule():
    return gto.M(atom=ATOMS, basis='cc-pvdz', verbose=0)


def pbe0(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit('cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-12, 1e-8, 0
    return mf


def gas_mirror(mf, mol):
    """E_HF as the mirror on the gas phase's core Hamiltonian took it."""
    dm = mf.make_rdm1()
    hf = scf.RHF(mol).density_fit(auxbasis=mf.with_df.auxbasis)
    e = float(hf.energy_tot(dm=dm))
    if hasattr(mf, 'with_solvent'):
        e += float(mf.e_tot) - float(mf.undo_solvent().energy_tot(dm=dm))
    return e


def test_a_field_in_the_core_hamiltonian():
    mol = molecule()
    mf = pbe0(mol)
    h0 = mf.get_hcore()
    a = np.random.default_rng(0).standard_normal((mol.nao, mol.nao))
    mf.get_hcore = lambda *args, **kwargs: h0 + 0.01 * (a + a.T)
    mf.kernel()
    got = reference_energy(mf, mol)
    assert abs(got - (mf.e_tot + exx_double_counting(mf, mol))) < 1e-10
    assert abs(got - gas_mirror(mf, mol)) > 1e-2


def test_point_charges():
    mol = molecule()
    mf = PointCharges([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]], [0.5, -0.5]).mean_field(
        mol, lambda m: pbe0(m).run(), Numerics())
    got = reference_energy(mf, mol)
    assert abs(got - (mf.e_tot + exx_double_counting(mf, mol))) < 1e-10
    assert abs(got - gas_mirror(mf, mol)) > 1e-2


def test_the_gas_phase_and_a_continuum_are_unchanged():
    mol = molecule()
    gas = pbe0(mol).run()
    assert_same(reference_energy(gas, mol), gas_mirror(gas, mol))
    pcm = SolventScreening(mol, solvent='toluene').mean_field(
        mol, lambda m: pbe0(m).run(), Numerics())
    assert_same(reference_energy(pcm, mol), gas_mirror(pcm, mol))
