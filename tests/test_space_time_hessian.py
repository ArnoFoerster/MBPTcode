"""`RPAGroundStateChain.hessian()`: the analytic nuclear Hessian of
E_HF[D] + E_c^dRPA on the space-time/ISDF route, on the analytic factor
derivatives (`factor_tangents`).

C1 water, cc-pVDZ, density-fitted references in cc-pVDZ-JKFIT (SCF converged
to SCF_TIGHT_CONV_TOL / SCF_DIFFERENTIABLE_GRAD_TOL; Kohn-Sham on a level-2
Becke grid that moves with the atoms), ISDF with the cc-pVDZ-RI fit
(AO-product test set), minimax tau and Gauss-Legendre frequencies frozen at
the reference. Cases: Hartree-Fock on G1 (600 pivoted points); LDA (VWN) and
PBE0 on 150 of its points (the time of the Kohn-Sham forces):

  - the Hessian is the Richardson difference of the chain's own force
    (`total_gradient`, central differences at 2e-3 and 1e-3 Bohr): HF 8.0e-10,
    LDA 8.2e-10, PBE0 5.2e-10 Ha/Bohr^2 on entries to 0.72 (bar 3e-8, the
    floor of forces converged to 1e-10);
  - it is symmetric (below 4e-12) and sums to zero over the atoms (below
    1e-10);
  - E_0 is the chain's total energy.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import dft, gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.isdf_test_grid import g1
from tests.molecules import WATER_C1

#: Richardson steps, Bohr.
STEP = 2e-3
#: Analytic - FD, Ha/Bohr^2: the floor of forces converged to 1e-10.
FD_BAR = 3e-8
SYMMETRY_BAR = 1e-10
TRANSLATION_BAR = 1e-9


def tight(mf):
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


def reference(xc):
    def build(mol):
        if xc == 'hf':
            mf = scf.RHF(mol)
        else:
            mf = dft.RKS(mol, xc=xc)
            mf.grids.level = 2
        return tight(mf.density_fit(auxbasis='cc-pvdz-jkfit'))
    return build


def displaced(mol, atom, x, s):
    c = mol.atom_coords().copy()
    c[atom, x] += s
    return mol.set_geom_(c, unit='Bohr', inplace=False)


#: (reference, pivot points; None: all of G1)
CASES = [('hf', None), ('lda,vwn', 150), ('pbe0', 150)]


@pytest.fixture(scope='module', params=CASES, ids=lambda c: c[0])
def water(request):
    warnings.simplefilter('ignore')
    xc, points = request.param
    mol = gto.M(atom=WATER_C1, basis='cc-pvdz', verbose=0)
    isdf = {'counts': g1(mol)}
    if points is not None:
        isdf['pivot_points'] = points
    chain = RPAGroundStateChain(mol, reference(xc),
                                numerics=Numerics(isdf=isdf))
    return mol, chain, chain.hessian(mol)


def test_hessian_is_the_derivative_of_the_force(water):
    mol, chain, (H, _, _) = water

    def central(h):
        out = np.zeros_like(H)
        for b in range(mol.natm):
            for y in range(3):
                out[:, b, :, y] = (
                    chain.total_gradient(displaced(mol, b, y, h))[0]
                    - chain.total_gradient(displaced(mol, b, y, -h))[0]
                ) / (2 * h)
        return out
    fd = (4 * central(STEP / 2) - central(STEP)) / 3
    assert np.abs(H - fd).max() < FD_BAR


def test_symmetry_translation_energy(water):
    mol, chain, (H, e0, diags) = water
    assert np.abs(H - H.transpose(1, 0, 3, 2)).max() < SYMMETRY_BAR
    assert np.abs(H.sum(axis=0)).max() < TRANSLATION_BAR
    assert abs(e0 - chain.total_energy(mol)) < 1e-10
    assert 'numerical_flags' in diags and 'e_c' in diags
