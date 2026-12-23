"""The D3 and D4 second derivative in the analytic Hessian of a
dispersion-corrected mean field.

The correction depends on the nuclei alone and is part of the energy and of
the force, so it has to be part of the Hessian on every realization of the
exchange. Water with a neon atom in van der Waals contact, where the
correction's own second derivative stands far above the bar:
  * density-fitted and ISDF-K mean fields: the Hessian against the
    extrapolated difference of the same surface's force;
  * E_KS + Omega on the density-fitted chain: the corrected functional's
    Hessian minus the plain one's is the correction's;
  * a dRPA ground state refuses the correction in its Hessian, as in its
    force.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.dispersion import (dispersion_gradient,
                                       dispersion_hessian,
                                       dispersion_version)
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.gradients.gwbse.df_excited_state import DFExcitedStateChain
from src.gradients.mean_field_surface import MeanFieldSurface
from tests.test_drpa_hessian import (AUX, STEP, central, displaced, kohn_sham,
                                     water)
from tests.test_isdf_hessian import isdf_k, isdf_section

pytest.importorskip('pyscf.dispersion',
                    reason='pip install pyscf-dispersion')

BAR = 1e-7           # Ha/Bohr^2


def contact(basis='cc-pvdz'):
    """Water and a neon atom about 6 Bohr from its oxygen, no symmetry."""
    return gto.M(atom=water().atom + '; Ne 0.5 0.7 6.0', unit='Bohr',
                 basis=basis, verbose=0)


CASES = {'df-d4': lambda: kohn_sham('pbe0-d4', fitted=True),
         'isdfk-d3bj': lambda: isdf_k('pbe0-d3bj')}


@pytest.mark.parametrize('name', list(CASES))
def test_hessian_of_a_corrected_mean_field(name):
    mol = contact()
    s = MeanFieldSurface(mol, CASES[name](),
                         numerics=Numerics(isdf=isdf_section()))
    hess = s.hessian()[0]
    block = dispersion_hessian(s.mean_field(None, None)[1])
    worst, left_out = 0.0, np.inf
    for iatm, x in ((3, 2), (0, 2)):
        d = [central(s, mol, iatm, x, h) for h in (STEP, STEP / 2)]
        fd = (4.0 * d[1] - d[0]) / 3.0
        got = hess[iatm, :, x, :]
        worst = max(worst, np.abs(got - fd).max())
        left_out = min(left_out, np.abs(got - block[iatm, :, x, :]
                                        - fd).max())
    print(f'\n{name}: max |H - FD| {worst:.2e}, without the correction '
          f'{left_out:.2e} Ha/Bohr^2')
    assert left_out > 10 * BAR       # the check sees a missing correction
    assert worst < BAR


def test_the_block_is_the_derivative_of_its_force():
    mf = kohn_sham('pbe0-d4', fitted=True)(contact('6-31g'))
    block, h = dispersion_hessian(mf), 1e-3

    def force(iatm, x, s):
        # the correction reads the molecule and the functional alone
        moved = mf.copy()
        moved.mol = displaced(mf.mol, iatm, x, s)
        return dispersion_gradient(moved)
    for iatm, x in ((3, 2), (1, 1)):
        fd = (force(iatm, x, h) - force(iatm, x, -h)) / (2 * h)
        assert np.abs(block[iatm, :, x, :] - fd).max() < 1e-8
    assert np.abs(block.sum(axis=1)).max() < 1e-9
    plain = kohn_sham('pbe0', fitted=True)(contact('6-31g'))
    assert not np.any(dispersion_hessian(plain))


def test_a_correction_asked_for_by_attribute():
    """pyscf also takes the correction from `mf.disp`, the only way for
    Hartree-Fock: energy, force and Hessian hold the same one."""
    mol = contact('6-31g')
    plain, asked = (scf.RHF(mol).density_fit(), scf.RHF(mol).density_fit())
    asked.disp = 'd3bj'
    assert dispersion_version(plain) is None
    assert dispersion_version(asked) == 'd3bj'
    assert np.abs(dispersion_hessian(asked)).max() > 10 * BAR
    named = dft.RKS(mol, xc='pbe0-d4')
    named.disp = False
    assert not np.any(dispersion_hessian(named))
    assert not np.any(dispersion_gradient(named))


def excited(xc):
    numerics = Numerics(isdf={'auxbasis': 'cc-pvdz-ri'},
                        qp={'hamiltonian': False, 'switch': None,
                            'residue_route': 'sop'},
                        bse={'solver': 'dense'})
    return DFExcitedStateChain(contact('6-31g'), kohn_sham(xc, fitted=True),
                               bse_tda=True, numerics=numerics)


def test_dispersion_enters_the_excited_state_hessian():
    corrected = excited('pbe0-d4')
    want = dispersion_hessian(corrected.mf0)
    got = corrected.hessian()[0] - excited('pbe0').hessian()[0]
    print(f'\nmax |H(d4) - H(plain) - d2E_disp| {np.abs(got - want).max():.2e}'
          f' of {np.abs(want).max():.2e} Ha/Bohr^2')
    assert np.abs(want).max() > 10 * BAR
    assert np.abs(got - want).max() < BAR


def test_a_drpa_ground_state_refuses_the_correction():
    s = DenseBSESurface(water(), 'BSEtda@GW', 0, qp_orbs=[4, 5],
                        scf=kohn_sham('pbe0-d4', fitted=True), auxbasis=AUX,
                        ground='rpa', numerics=Numerics(
                            bse={'solver': 'dense'}))
    with pytest.raises(ValueError, match='already contains dispersion'):
        s.hessian()
