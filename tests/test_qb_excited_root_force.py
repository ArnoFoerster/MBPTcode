"""The dense quasi-boson BSE force on roots above the lowest
(`DenseBSESurface`, `BSEqbAdjoint.partials_with_shift`).

On a C1 water, cc-pVDZ, BHandHLYP fitted as the density-fitted chain fits,
ground 'dft', TDA singlets: the analytic force of the followed root is the
central difference of the total energy for states 0, 1 and 2 in each quasi-
particle mode ('diagonal', 'A_sw', 'full'). The three lowest roots are at
least 20 mHa apart here, so no two of them swap order within the step and the
difference is one root's derivative.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from tests.molecules import WATER_C1

BASIS = 'cc-pvdz'
STEP = 1e-4
#: Ha/Bohr; the difference's own error here is below 1e-7
FD_TOL = 1e-5
#: Ha: the smallest gap between a followed root and its neighbours
MIN_GAP = 1e-2
#: (atom, axis): one Cartesian per atom, every axis once
COORDS = ((0, 2), (1, 0), (2, 1))


def ks(mol):
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=BASIS + '-jkfit')
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


@pytest.mark.parametrize('mode', ['diagonal', 'A_sw', 'full'])
@pytest.mark.parametrize('state', [0, 1, 2])
def test_the_force_of_a_higher_root_is_the_derivative_of_its_energy(state,
                                                                     mode):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER_C1, basis=BASIS, verbose=0)
    s = DenseBSESurface(mol, 'BSEtda@GW', state, qp_orbs=range(mol.nao),
                        scf=ks, numerics=Numerics(), qp_mode=mode,
                        auxbasis=BASIS + '-ri', ground='dft')
    grad, energy, diag = s.total_gradient()
    assert diag['qp_mode'] == mode
    omega = s.excited_states()[0]
    assert diag['omega'] == omega[state]
    gaps = np.abs(omega[:state + 2] - omega[state])
    assert np.sort(gaps)[1] > MIN_GAP
    for atom, axis in COORDS:
        e = []
        for sign in (1, -1):
            c = mol.atom_coords().copy()
            c[atom, axis] += sign * STEP
            e.append(s.total_energy(mol.set_geom_(c, unit='Bohr',
                                                  inplace=False)))
        fd = (e[0] - e[1]) / (2 * STEP)
        assert abs(grad[atom, axis] - fd) < FD_TOL, (state, mode, atom, axis,
                                                     grad[atom, axis], fd)
