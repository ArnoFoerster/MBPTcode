"""The second derivative of E_c^dRPA with respect to (A, B): the kernel of the
analytic dRPA Hessian (`RPAAdjoint.boson_density_tangent`).

Three checks, each able to fail on its own: the plasmon-frame boson densities
equal the t-route ones (two formulas, one quantity); the tangent equals a
central difference of those densities; the bilinear form it defines is
symmetric, as a second derivative has to be.
"""
import numpy as np
import pytest
from pyscf import gto, scf, ao2mo

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.SingleReference.LinearResponse.quasi_boson_rpa import build_rpa_AB
from src.gradients.gwbse.quasi_boson_adjoint import RPAAdjoint


@pytest.fixture(scope='module')
def water_ab():
    mol = gto.M(atom='O 0 0 0.12; H 0 1.43 -0.95; H 0 -1.43 -0.95',
                unit='Bohr', basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.kernel()
    norb, nocc = mol.nao, mol.nelectron // 2
    eri = ao2mo.general(mol, (mf.mo_coeff,) * 4,
                        compact=False).reshape((norb,) * 4)
    A, B, _ = build_rpa_AB(mf.mo_energy, eri, nocc)
    return A, B


def symmetric_direction(rng, n):
    d = rng.standard_normal((n, n))
    d = 0.5 * (d + d.T)
    return d / np.linalg.norm(d)


def test_plasmon_frame_densities_are_the_t_route_densities(water_ab):
    A, B = water_ab
    qb = RPAAdjoint(A, B)
    ga, gb = qb.boson_densities_plasmon()
    assert np.abs(ga - qb.gamma_A()).max() < 1e-12
    assert np.abs(gb - qb.gamma_B()).max() < 1e-12


def test_tangent_matches_central_difference(water_ab):
    A, B = water_ab
    rng = np.random.default_rng(5)
    n = A.shape[0]
    dA, dB = symmetric_direction(rng, n), symmetric_direction(rng, n)
    ta, tb = RPAAdjoint(A, B).boson_density_tangent(dA, dB)

    def densities(s):
        return RPAAdjoint(A + s * dA, B + s * dB).boson_densities_plasmon()

    h = 1e-4
    (pa, pb), (ma, mb) = densities(h), densities(-h)
    # central difference error is O(h^2) times the third derivative
    assert np.abs(ta - (pa - ma) / (2 * h)).max() < 1e-7
    assert np.abs(tb - (pb - mb) / (2 * h)).max() < 1e-7


def test_second_derivative_is_symmetric(water_ab):
    A, B = water_ab
    rng = np.random.default_rng(8)
    n = A.shape[0]
    qb = RPAAdjoint(A, B)
    d1 = (symmetric_direction(rng, n), symmetric_direction(rng, n))
    d2 = (symmetric_direction(rng, n), symmetric_direction(rng, n))
    t1, t2 = qb.boson_density_tangent(*d1), qb.boson_density_tangent(*d2)
    h12 = np.sum(t1[0] * d2[0]) + np.sum(t1[1] * d2[1])
    h21 = np.sum(t2[0] * d1[0]) + np.sum(t2[1] * d1[1])
    assert abs(h12 - h21) < 1e-12 * max(1.0, abs(h12))
