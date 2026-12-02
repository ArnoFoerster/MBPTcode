"""The orbitals' and MO integrals' tangents along every nuclear coordinate
(`gradients.orbital_tangents`), the forward half of the analytic Hessian.

Gate: contracted with the dRPA boson densities, the tangents of (A, B) give
the correlation gradient the Lagrangian route already computes -- two routes,
one derivative. And the Fock tangent keeps the occupied-virtual block at zero,
which is the mean field staying converged.
"""
import numpy as np
import pytest
from pyscf import gto, scf, ao2mo

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.grad_engine import correlation_gradient
from src.gradients.gwbse.quasi_boson_adjoint import RPAAdjoint
from src.gradients.gwbse.targets import rpa_ab, rpa_partials
from src.gradients.orbital_tangents import MOTangents


def fock_fold(h_mo, eri_mo, nocc):
    """The Hartree-Fock Fock of (h, eri), F_pq = h_pq + sum_k [2 (pq|kk) -
    (pk|qk)]; linear, so it folds tangents too."""
    o = slice(0, nocc)
    return (h_mo + 2.0 * np.einsum('pqkk->pq', eri_mo[:, :, o, o])
            - np.einsum('pkqk->pq', eri_mo[:, o, :, o]))


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0.12; H 0 1.43 -0.95; H 0.1 -1.40 -0.97',
                unit='Bohr', basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.kernel()
    norb = mol.nao
    eri = ao2mo.general(mol, (mf.mo_coeff,) * 4,
                        compact=False).reshape((norb,) * 4)
    return mol, mf, eri


def test_the_fock_tangent_is_the_fold_of_the_integral_tangents(water):
    # two routes to dF on a Hartree-Fock reference: pyscf's skeleton Fock
    # derivative with the mean field's response, and the fold of (dh, deri)
    mol, mf, eri = water
    tan = MOTangents(mf, eri, Numerics())
    assert np.abs(fock_fold(tan.h_mo, eri, tan.nocc)
                  - np.diag(mf.mo_energy)).max() < 1e-9
    for iatm in range(mol.natm):
        for _, dh, de, dF in tan.along(iatm):
            assert np.abs(fock_fold(dh, de, tan.nocc) - dF).max() < 1e-10


def test_tangents_reproduce_the_correlation_gradient(water):
    mol, mf, eri = water
    nocc, norb = mol.nelectron // 2, mol.nao
    A, B = rpa_ab(np.diag(mf.mo_energy), eri, nocc)
    qb = RPAAdjoint(A, B)
    gammaF, Gamma4 = rpa_partials(qb, nocc, norb)
    g_ref, _ = correlation_gradient(mol, mf, gammaF, Gamma4, eri_mo=eri,
                                    numerics=Numerics())
    tan = MOTangents(mf, eri, Numerics())
    g = np.zeros((mol.natm, 3))
    worst_vo = 0.0
    for iatm in range(mol.natm):
        for x, (_, _, de, dF) in enumerate(tan.along(iatm)):
            worst_vo = max(worst_vo, np.abs(dF[nocc:, :nocc]).max())
            dA, dB = rpa_ab(dF, de, nocc)
            g[iatm, x] = np.sum(qb.gamma_A() * dA) + np.sum(qb.gamma_B() * dB)
    assert worst_vo < 1e-10
    assert np.abs(g - g_ref).max() < 1e-8
