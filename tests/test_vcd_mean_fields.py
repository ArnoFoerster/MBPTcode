"""Mean fields the vibrational tensors (`properties.vcd`) follow whole; the ones
they refuse are in `test_vcd`.

  * the direct-RPA tensors on an interpolated exchange whose fit has no analytic
    derivative: a field moves no nucleus, and the tensors are the density-fitted
    mean field's to the interpolation;
  * an unrestricted density-fitted PBE: its polar tensor is the difference of
    its own dipole, to what a grid held still costs.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.isdf_second_derivative import InterpolatedExchange
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.properties import vcd
from tests.molecules import BENT_HCN
from tests.test_isdf_hessian import AO, RI, isdf_k, molecule

WATER = 'O 0 0 0.12; H 0 1.43 -0.95; H 0.1 -1.40 -0.97'
STEP = 2e-3


def fitted(mol):
    mf = scf.RHF(mol).density_fit(auxbasis=RI)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    return mf


DIFFERENCED = {
    'duchemin-blase': (molecule, dict(test_set='duchemin_blase')),
    'nearly linear': (
        lambda: gto.M(atom=BENT_HCN, basis='cc-pvdz', verbose=0), AO),
}


@pytest.mark.parametrize('name', list(DIFFERENCED))
def test_direct_rpa_tensors_on_a_differenced_exchange_fit(name):
    make, isdf = DIFFERENCED[name]
    mol = make()
    numerics = Numerics(isdf={'auxbasis': RI})
    chain = DFRPAGroundStateChain(mol, isdf_k('hf', **isdf), numerics=numerics)
    mol, mf = chain.mean_field(None, None)
    exchange = InterpolatedExchange(mf)
    assert exchange.analytic is None        # the premise
    # nothing is displaced along a zero direction
    assert not np.any(exchange.matrix(np.zeros((mol.natm, 3)),
                                      mf.make_rdm1()))
    got = vcd.direct_rpa_tensors(chain, mol, mf)
    ref = vcd.direct_rpa_tensors(
        DFRPAGroundStateChain(mol, fitted, numerics=numerics))
    assert np.abs(got.polar.sum(axis=0)).max() < 1e-4
    assert np.abs(got.polar - ref.polar).max() < 1e-2
    assert np.abs(got.axial - ref.axial).max() < 1e-2


def unrestricted_pbe(mol):
    mf = dft.UKS(mol, xc='pbe').density_fit(auxbasis=RI)
    mf.grids.level = 5
    return mf


def solved(make, mol):
    mf = make(mol)
    mf.verbose = 0
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
    mf.kernel()
    assert mf.converged
    return mf


def test_unrestricted_polar_tensor_is_the_dipole_derivative():
    mol = gto.M(atom=WATER, unit='Bohr', basis='cc-pvdz', verbose=0)
    polar = vcd.nuclear_response(solved(unrestricted_pbe, mol),
                                 Numerics()).polar
    worst = 0.0
    for atom, x in ((0, 2), (1, 1), (1, 2)):
        ends = []
        for s in (STEP, -STEP):
            coords = mol.atom_coords().copy()
            coords[atom, x] += s
            moved = mol.set_geom_(coords, unit='Bohr', inplace=False)
            ends.append(solved(unrestricted_pbe, moved).dip_moment(
                unit='AU', verbose=0))
        fd = (ends[0] - ends[1]) / (2.0 * STEP)
        worst = max(worst, np.abs(polar[atom, x] - fd).max())
    print(f'\nUKS PBE: max |P - FD| {worst:.2e} e')
    assert worst < 1e-3
