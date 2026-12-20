"""The coupled quasiparticle modes of the dense quasi-boson BSE on aug-cc-pVDZ
(`gradients.gwbse.quasi_boson_hamiltonian`), BHHLYP fitted as the
density-fitted chain fits (-jkfit mean field, -ri post-SCF), TDA singlets.

  - Formaldehyde (a distorted C1 frame), every orbital solved, 'A_sw': every
    orbital, the continuum included, takes its couplings (on the exact poles
    each root's pole strength lies in (0, 1]), and S1 is pinned.
  - The same molecule with the 20 eV window's members solved: nothing is
    dropped and the window's near-degenerate pairs are coupled.
  - The force is the derivative of the energy in 'A_sw' and 'full' on water
    and formaldehyde, at 1e-4 and at 2e-5 Bohr: the couplings at mu are as
    smooth as the poles, so both steps agree within the xc grid's own
    residual.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerics.constants import HARTREE_TO_EV, QP_OFFDIAGONAL_CUT
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.gradients.gwbse.qp_window import window_members

BASIS = 'aug-cc-pvdz'
FORMALDEHYDE = ('C 0.0 0.02 -0.53; O 0.03 0.0 0.67; H 0.0 0.94 -1.12; '
                'H 0.01 -0.93 -1.11')
WATER = 'O 0 0.05 0.117; H 0.1 0.757 -0.468; H 0 -0.757 -0.468'
#: Bohr, the two difference steps
STEPS = (1e-4, 2e-5)
#: Ha/Bohr, the Kohn-Sham grid's residual on the diagonal mode as well
FD_TOL = 3e-6
#: eV
OMEGA_TOL = 1e-4
#: eV, S1 of the distorted formaldehyde in 'A_sw', every orbital solved
S1_A_SW = 3.83282


def ks(mol):
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=BASIS + '-jkfit')
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def surface(atom, mode, qp_orbs=None):
    mol = gto.M(atom=atom, basis=BASIS, verbose=0)
    orbs = range(mol.nao) if qp_orbs is None else qp_orbs(mol)
    return mol, DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=orbs,
                                numerics=Numerics(), qp_mode=mode, scf=ks,
                                auxbasis=BASIS + '-ri', ground='dft')


def test_every_orbital_takes_its_couplings_and_s1_stays_put():
    warnings.simplefilter('ignore')
    mol, s = surface(FORMALDEHYDE, 'A_sw')
    assert s.qp_dropped == []
    assert s.qp_coupled == tuple(range(mol.nao))
    omega = s.excitation() * HARTREE_TO_EV
    assert omega == pytest.approx(S1_A_SW, abs=OMEGA_TOL)


def test_the_twenty_ev_window_drops_nothing():
    warnings.simplefilter('ignore')

    def window(mol):
        mf = ks(mol)
        return window_members(mf.mo_energy, mol.nelectron // 2,
                              QP_OFFDIAGONAL_CUT)

    _, s = surface(FORMALDEHYDE, 'A_sw', window)
    assert s.qp_dropped == []
    assert np.isfinite(s.excitation())
    assert s.qp_hamiltonian_record['links']


@pytest.mark.parametrize('name,atom,mode,component', [
    (name, atom, mode, component)
    for name, atom, component in (('water', WATER, (1, 1)),
                                  ('formaldehyde', FORMALDEHYDE, (0, 2)))
    for mode in ('A_sw', 'full')])
def test_force_is_the_energy_derivative_at_both_steps(name, atom, mode,
                                                      component):
    warnings.simplefilter('ignore')
    mol, s = surface(atom, mode)
    g, _, _ = s.total_gradient()
    a, x = component
    for step in STEPS:
        e = []
        for sign in (1, -1):
            c = mol.atom_coords().copy()
            c[a, x] += sign * step
            e.append(s.total_energy(mol.set_geom_(c, unit='Bohr',
                                                  inplace=False)))
        assert g[a, x] == pytest.approx((e[0] - e[1]) / (2 * step),
                                        abs=FD_TOL), step
