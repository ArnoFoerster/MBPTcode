"""E_0^HF of the dRPA ground state on a Kohn-Sham ISDF-K mean field converged
over ranks (`rpa_energy.reference_energy`).

The Hartree-Fock mirror stands on the SCF's own ISDF fit. Under ranks that
fit is divided over the ranks by the distributed SCF and is never built
whole, so the mirror's J and K come from the distributed SCF's handles
(`distributed_fock`).

Water (distorted), cc-pVDZ, ISDF-K on G1, converged by `converged_factory`
through `distributed_mean_field` over 2 and 3 simulated ranks, on PBE0 and
on the range-separated LRC-wPBEh:
  1. every rank's E_0^HF equals the serial one taken on the same orbitals
     within REFERENCE_BAR, and every rank holds rank 0's bits;
  2. E_0^HF is not the Kohn-Sham energy: the check can fail.

REFERENCE_BAR: the two values differ in how J and K are summed (the ranks'
reduced slices against the whole fit), 1e-10 Ha.
"""
import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.reference_mean_field import converged_factory
from src.SingleReference.LinearResponse.rpa_energy import reference_energy
from tests.molecules import WATER_DISTORTED

REFERENCE_BAR = 1e-10


def water_isdf(xc):
    def build(mol):
        counts, n_start = resolve_isdf_grid('G1', 'cc-pvdz', ['H', 'O'],
                                            auxbasis='cc-pvdz-ri')
        mf = isdf_jk_with_force(dft.RKS(mol, xc=xc), auxbasis='cc-pvdz-ri',
                                counts=counts, n_start=n_start)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-8, 100
        return mf
    return build


def molecule():
    return gto.M(atom=WATER_DISTORTED, basis='cc-pvdz', verbose=0)


@pytest.mark.parametrize('size', [2, 3])
@pytest.mark.parametrize('xc', ['pbe0', 'lrc-wpbeh'])
def test_the_reference_energy_over_ranks_is_the_serial_one(xc, size):
    def one_rank(comm):
        mf = converged_factory(water_isdf(xc), Numerics())(molecule())
        return (reference_energy(mf), float(mf.e_tot),
                np.array(mf.mo_coeff), np.array(mf.mo_occ),
                np.array(mf.mo_energy))

    out = run_simulated(one_rank, size)
    e_ranks = [o[0] for o in out]
    assert len({e.hex() for e in e_ranks}) == 1, e_ranks
    # the serial value on rank 0's orbitals, the fit built whole
    _, e_ks, C, occ, eps = out[0]
    serial = water_isdf(xc)(molecule())
    serial.mo_coeff, serial.mo_occ, serial.mo_energy = C, occ, eps
    serial.e_tot, serial.converged = e_ks, True
    e_serial = reference_energy(serial)
    gap = abs(e_ranks[0] - e_serial)
    assert gap < REFERENCE_BAR, (xc, size, gap)
    # E_HF at a Kohn-Sham density is not E_KS: a check that can fail
    assert abs(e_serial - e_ks) > 1e-3
