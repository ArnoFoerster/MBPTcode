"""Mean fields the vibrational tensors (`properties.vcd`) either follow whole or
refuse.

  * the direct-RPA tensors on an interpolated exchange whose fit has no analytic
    derivative: a field moves no nucleus, and the tensors are the density-fitted
    mean field's to the interpolation;
  * an unrestricted mean field: its polar tensor is the difference of its own
    dipole, or a reference whose Fock derivative is formed in part is refused by
    name. Plain PBE on the same grids bounds what a grid held still costs.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.isdf_second_derivative import InterpolatedExchange
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.properties import vcd
from tests.isdf_test_grid import g1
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


def kohn_sham(xc, nlc=0):
    def make(mol):
        mf = dft.UKS(mol, xc=xc).density_fit(auxbasis=RI)
        mf.nlc = nlc
        mf.grids.level, mf.nlcgrids.level = 5, 3
        return mf
    return make


def interpolated(mol):
    return isdf_jk_with_force(
        scf.UHF(mol), auxbasis=RI, counts=g1(mol),
        numerics=Numerics(isdf={'auxbasis': RI,
                                'test_set': 'duchemin_blase'}))


#: name: (mean field, bar on |analytic - difference|, may be refused)
UNRESTRICTED = {
    'pbe': (kohn_sham('pbe'), 1e-3, False),
    'vv10': (kohn_sham('pbe', 'vv10'), 1e-3, True),
    'interpolated exchange': (interpolated, 1e-5, True),
    'range-separated on a fit': (kohn_sham('lrc-wpbeh'), 1e-3, True),
}


def solved(make, mol):
    mf = make(mol)
    mf.verbose = 0
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('name', list(UNRESTRICTED))
def test_unrestricted_polar_tensor_is_the_dipole_derivative_or_refused(name):
    make, bar, refusable = UNRESTRICTED[name]
    mol = gto.M(atom=WATER, unit='Bohr', basis='cc-pvdz', verbose=0)
    mf = solved(make, mol)
    try:
        polar = vcd.nuclear_response(mf, Numerics()).polar
    except NotImplementedError:
        assert refusable
        return
    worst = 0.0
    for atom, x in ((0, 2), (1, 1), (1, 2)):
        ends = []
        for s in (STEP, -STEP):
            coords = mol.atom_coords().copy()
            coords[atom, x] += s
            moved = mol.set_geom_(coords, unit='Bohr', inplace=False)
            ends.append(solved(make, moved).dip_moment(unit='AU', verbose=0))
        fd = (ends[0] - ends[1]) / (2.0 * STEP)
        worst = max(worst, np.abs(polar[atom, x] - fd).max())
    print(f'\n{name}: max |P - FD| {worst:.2e} e')
    assert worst < bar
