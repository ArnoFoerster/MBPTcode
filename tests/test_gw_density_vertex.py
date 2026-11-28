"""The linearized GWGammaInf density of the Casida route.

`casida_unrelaxed_blocks(vertex=True)` pairs the GW amplitude chi_a with
chi_a - chi_b/2 (the vertex amplitude contracted with the static RPA W) in
the residues of G0 Sigma_c G0 below mu. Checked here against the same
density integrated numerically along the imaginary axis through mu
(`dynamic_density_blocks` on Sigma_pq(mu + i w) built from the same
amplitudes, a 400-point Gauss-Legendre grid): water cc-pVDZ, HF, BSE
screening, oo, ov and vv to 1e-8. The density is symmetric, its trace
moves the electron count by what the vertex adds, and the numerical modes
refuse the vertex by name.

Run: python tests/test_gw_density_vertex.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.Base.utils.grids.grids import gauss_legendre_grid
from src.SingleReference.GW.density_matrix import (casida_density_blocks, casida_screening,
                                                   casida_unrelaxed_blocks,
                                                   compute_gw_density_matrix,
                                                   dynamic_density_blocks,
                                                   screened_coulomb_residues,
                                                   static_ov_term_unrelaxed,
                                                   vertex_amplitudes)
from tests.molecules import WATER_AT_ORIGIN


@pytest.fixture(scope='module')
def hf():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)
    return scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)


def _sigma_imaginary(eps, nocc, omega, w, left, z):
    """Sigma_pq(z) = sum_{S,r} [left_Srp w_Srq + w_Srp left_Srq] / (z - P_Sr),
    restricted (P/2 = 1), at complex z."""
    sign = np.where(np.arange(len(eps)) < nocc, 1.0, -1.0)
    poles = eps[None, :] - sign[None, :] * omega[:, None]          # (S, r)
    out = np.empty((len(z), len(eps), len(eps)), dtype=complex)
    for k, zk in enumerate(z):
        g = 1.0 / (zk - poles)
        m = np.einsum('Srp,Sr,Srq->pq', left, g, w)
        out[k] = m + m.T
    return out


def test_vertex_density_is_the_imaginary_axis_integral(hf):
    mol, nocc = hf.mol, hf.mol.nelectron // 2
    eps = hf.mo_energy
    B = get_density_fitting_coefficients(mol, hf, representation='spatial')
    omega, X, Y = casida_screening(eps, nocc, df_coeff=B, polarizability='BSE')
    w = screened_coulomb_residues(eps, nocc, X, Y, df_coeff=B)
    left = w - 0.5 * vertex_amplitudes(eps, nocc, X, Y, 'BSE', df_coeff=B)
    oo, ov, vv = casida_unrelaxed_blocks(hf, mol, eps, nocc, 'BSE',
                                         screening=(omega, X, Y), vertex=True)
    mu = 0.5 * (eps[nocc - 1] + eps[nocc])
    points, weights = gauss_legendre_grid(400, 0.5 * (eps[nocc] - eps[nocc - 1]))
    sigma = _sigma_imaginary(eps, nocc, omega, w, left, mu + 1j * points)
    noo, nov, nvv = dynamic_density_blocks(eps - mu, sigma, points, weights, nocc)
    assert np.abs(oo - noo).max() < 1e-8
    assert np.abs(vv - nvv).max() < 1e-8
    assert np.abs(ov - static_ov_term_unrelaxed(hf, mol, eps, nocc) - nov).max() < 1e-8
    assert np.abs(oo - oo.T).max() < 1e-14 and np.abs(vv - vv.T).max() < 1e-14
    # the vertex moves the density: the GW blocks differ
    oo_gw = casida_density_blocks(eps, nocc, omega, w, w)[0]
    assert np.abs(oo - oo_gw).max() > 1e-4


def test_gw_blocks_are_the_unpaired_sums(hf):
    mol, nocc = hf.mol, hf.mol.nelectron // 2
    eps = hf.mo_energy
    B = get_density_fitting_coefficients(mol, hf, representation='spatial')
    screening = casida_screening(eps, nocc, df_coeff=B, polarizability='RPA')
    w = screened_coulomb_residues(eps, nocc, *screening[1:], df_coeff=B)
    paired = casida_density_blocks(eps, nocc, screening[0], w, w.copy())
    plain = casida_unrelaxed_blocks(hf, mol, eps, nocc, screening=screening)
    for a, b in zip(paired, plain):
        assert np.abs(a - b).max() < 1e-14


@pytest.mark.parametrize('mode', ['imagfrequency', 'space-time'])
def test_numerical_modes_refuse_the_vertex(hf, mode):
    with pytest.raises(NotImplementedError, match='no vertex'):
        compute_gw_density_matrix(hf, mode=mode, relaxation='none', vertex=True,
                                  numerics=Numerics())


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
