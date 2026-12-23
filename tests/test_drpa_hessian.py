"""The analytic dRPA Hessian on the dense route (`DenseRPASurface.hessian`)
against a Richardson-extrapolated central difference of its own analytic
gradient, plus the two identities a nuclear Hessian obeys: symmetry and
translational invariance.

Also the fixed-density half (`second_derivative_skeleton`) against pyscf's own
partial RHF Hessian, where the densities are the Hartree-Fock ones: the same
contraction written twice.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.hessian import rhf as rhf_hessian

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseRPASurface, tight_rhf
from src.gradients.second_derivative_skeleton import (one_electron_second,
                                                      two_electron_second)

STEP = 2e-3          # Bohr; Richardson over STEP and STEP / 2
AUX = 'cc-pvdz-jkfit'  # a well-conditioned metric: a central difference of
                       # a fitted energy loses digits to cond(V)


def df_rhf(mol):
    """A mean field fitted in AUX, the basis the post-SCF integrals use."""
    mf = scf.RHF(mol).density_fit(auxbasis=AUX)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.verbose = 0
    mf.kernel()
    return mf


def water():
    return gto.M(atom='O 0 0 0.12; H 0 1.43 -0.95; H 0.1 -1.40 -0.97',
                 unit='Bohr', basis='6-31g', verbose=0)


def displaced(mol, iatm, x, s):
    coords = mol.atom_coords().copy()
    coords[iatm, x] += s
    return mol.set_geom_(coords, unit='Bohr', inplace=False)


def central(surface, mol, iatm, x, h):
    gp = surface.total_gradient(displaced(mol, iatm, x, h))[0]
    gm = surface.total_gradient(displaced(mol, iatm, x, -h))[0]
    return (gp - gm) / (2 * h)


def test_fixed_density_half_is_pyscfs_on_hartree_fock_densities():
    mol = water()
    mf = tight_rhf(mol)
    nocc = mol.nelectron // 2
    Co = mf.mo_coeff[:, :nocc]
    D = 2.0 * Co @ Co.T
    W = 2.0 * np.einsum('pi,qi,i->pq', Co, Co, mf.mo_energy[:nocc])
    G = (0.5 * np.einsum('ab,cd->abcd', D, D)
         - 0.25 * np.einsum('ac,bd->abcd', D, D))
    mine = one_electron_second(mol, mf, D, -W) + two_electron_second(mol, G)
    ref = rhf_hessian.partial_hess_elec(mf.Hessian())
    assert np.abs(mine - ref).max() < 1e-10


def kohn_sham(xc, fitted=False):
    """A Kohn-Sham factory on a small grid (the Hessian is the derivative of
    the gradient on whatever grid the energy uses, moving with the atoms)."""
    def make(mol):
        mf = dft.RKS(mol, xc=xc)
        if fitted:
            mf = mf.density_fit(auxbasis=AUX)
        mf.grids.level = 2
        mf.conv_tol = SCF_TIGHT_CONV_TOL
        mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
        mf.max_cycle = 200
        mf.verbose = 0
        mf.kernel()
        return mf
    return make


CASES = {
    'hf-exact': dict(scf_factory=tight_rhf),
    'hf-fitted': dict(scf_factory=df_rhf, auxbasis=AUX),
    'lda-exact': dict(scf_factory=kohn_sham('lda,vwn')),
    'pbe0-exact': dict(scf_factory=kohn_sham('pbe0')),
    'camb3lyp-exact': dict(scf_factory=kohn_sham('camb3lyp')),
    'pbe0-fitted': dict(scf_factory=kohn_sham('pbe0', fitted=True),
                        auxbasis=AUX),
}


@pytest.fixture(scope='module', params=sorted(CASES))
def drpa_water(request):
    mol = water()
    surface = DenseRPASurface(mol, numerics=Numerics(), **CASES[request.param])
    hess, e0, _ = surface.hessian()
    return mol, surface, hess


def test_hessian_is_symmetric_and_translation_invariant(drpa_water):
    mol, _, hess = drpa_water
    n = 3 * mol.natm
    flat = hess.transpose(0, 2, 1, 3).reshape(n, n)
    assert np.abs(flat - flat.T).max() < 1e-10
    # moving every atom by the same vector changes nothing (on a Kohn-Sham
    # reference only because the grid moves with the atoms)
    assert np.abs(hess.sum(axis=1)).max() < 1e-9


def test_hessian_is_the_derivative_of_the_gradient(drpa_water):
    mol, surface, hess = drpa_water
    worst = 0.0
    for iatm in range(mol.natm):
        for x in range(3):
            d1 = central(surface, mol, iatm, x, STEP)
            d2 = central(surface, mol, iatm, x, STEP / 2)
            fd = (4.0 * d2 - d1) / 3.0           # column (iatm, x)
            worst = max(worst, np.abs(hess[iatm, :, x, :] - fd).max())
    # the floor of a central difference of forces converged to 1e-10
    assert worst < 3e-8


def test_the_hessian_reports_its_flags(drpa_water):
    _, surface, _ = drpa_water
    _, _, diagnostics = surface.hessian()
    # the flags of every solve reach the diagnostics; here none was raised
    assert 'numerical_flags' in diagnostics
    assert not diagnostics['numerical_flags']


def test_point_charges_and_open_shells_are_refused():
    from pyscf import qmmm
    mol = water()

    def charged(m):
        mf = qmmm.mm_charge(scf.RHF(m), [[0.0, 0.0, 6.0]], [0.5])
        mf.verbose = 0
        mf.kernel()
        return mf
    surface = DenseRPASurface(mol, charged, numerics=Numerics())
    with pytest.raises(NotImplementedError, match='point charges'):
        surface.hessian()
    cation = gto.M(atom=mol.atom, unit='Bohr', basis='6-31g', charge=1,
                   spin=1, verbose=0)
    with pytest.raises(NotImplementedError, match='restricted|closed-shell'):
        DenseRPASurface(cation, tight_rhf, numerics=Numerics()).hessian()


def test_a_meta_gga_reference_is_refused():
    mol = water()
    surface = DenseRPASurface(mol, kohn_sham('tpss'), numerics=Numerics())
    with pytest.raises(NotImplementedError, match='not LDA or GGA'):
        surface.hessian()
