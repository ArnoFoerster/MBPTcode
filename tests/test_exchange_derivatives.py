"""The four-centre exchange derivatives an analytic Hessian takes for the
long-range channel (`exchange_derivatives.FourCentreExchange`), against the
same contractions of whole four-index derivative integrals, and the mean field
handed to pyscf beside them.
"""
import numpy as np
import pytest
from pyscf import dft, gto

from src.gradients.exchange_derivatives import (FourCentreExchange,
                                                long_range_exchange,
                                                pyscf_reference)
from src.gradients.hessian_engine import exchange_density
from src.gradients.orbital_tangents import eri_derivative
from src.gradients.second_derivative_skeleton import two_electron_second

WATER = 'O 0 0 0.1; H 0 1.43 1.1; H 0.2 -1.4 1.2'


@pytest.fixture(scope='module')
def densities():
    mol = gto.M(atom=WATER, unit='Bohr', basis='6-31g', verbose=0)
    rng = np.random.default_rng(4)
    pair = rng.normal(size=(2, mol.nao, mol.nao))
    return mol, 0.5 * (pair + pair.transpose(0, 2, 1))


@pytest.mark.parametrize('omega', [0.0, 0.2])
def test_against_whole_four_index_derivatives(densities, omega):
    mol, (A, B) = densities
    exchange = FourCentreExchange(mol, omega)
    with mol.with_range_coulomb(omega):
        d_eri = np.array([eri_derivative(mol, a) for a in range(mol.natm)])
        second = two_electron_second(mol, exchange_density(A, B))
    first = np.einsum('nxacbd,cd->nxab', d_eri, B, optimize=True)
    assert np.abs(exchange.matrices(B) - first).max() < 1e-10
    trace = np.einsum('nxab,ab->nx', first, A)
    # either density held, or neither
    assert np.abs(exchange.first(A, B) - trace).max() < 1e-10
    assert np.abs(FourCentreExchange(mol, omega).first(A, B)
                  - trace).max() < 1e-10
    assert np.abs(exchange.fixed_second(A, B) - second).max() < 1e-9


def test_the_mean_field_handed_to_pyscf():
    mol = gto.M(atom=WATER, unit='Bohr', basis='6-31g', verbose=0)
    exact = dft.RKS(mol, xc='camb3lyp')
    assert pyscf_reference(exact) is exact
    fitted = exact.density_fit()
    fitted.mo_coeff = fitted.mo_energy = fitted.mo_occ = np.zeros(1)
    ref = pyscf_reference(fitted)
    omega, alpha, hyb = ref._numint.rsh_and_hybrid_coeff(ref.xc)
    assert (omega, alpha, hyb) == pytest.approx((0.0, 0.19, 0.19))
    weight, exchange = long_range_exchange(fitted)
    assert (weight, exchange.omega) == pytest.approx((0.46, 0.33))
    pbe0 = dft.RKS(mol, xc='pbe0').density_fit()
    assert pyscf_reference(pbe0) is pbe0 and long_range_exchange(pbe0) is None
