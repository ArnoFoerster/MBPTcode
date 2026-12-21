"""The dense quasi-boson BSE surface on the Kohn-Sham ground state, on
density-fitted integrals split as the density-fitted chain splits them.

E_0 = E_KS, the mean field's own energy, and the force is the mean field's
own beside the excitation's. The mean field fits its J and K in -jkfit and
the post-SCF step (pq|rs) in -ri: on a Kohn-Sham reference the Fock partial
and its multipliers are taken on the mean field's operators, so the pair is a
force. Pinned on a C1 water, cc-pVDZ, BHHLYP, TDA, every orbital solved:
  - E - Omega is E_KS;
  - the analytic force matches a central difference of the energy;
  - the dispatch row puts E_KS under the state and fits in the chain's set;
  - a Hartree-Fock pair of two auxiliary sets is still refused.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.properties.excitations import SurfaceSpec, surface_of
from tests.molecules import WATER_C1

BASIS = 'cc-pvdz'
JK = BASIS + '-jkfit'
RI = BASIS + '-ri'
#: central-difference step (Bohr) and the force's bar against it: the
#: residual is the difference's truncation and the xc grid, the same on the
#: dRPA ground state
STEP = 1e-3
FD_TOL = 3e-6


def ks(mol):
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=JK)
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def water():
    return gto.M(atom=WATER_C1, basis=BASIS, verbose=0)


def surface(mol, ground='dft'):
    return DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao),
                           scf=ks, auxbasis=RI, numerics=Numerics(),
                           ground=ground)


def test_the_ground_state_is_the_mean_field_energy():
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol)
    mf = ks(mol)
    assert s.total_energy(mol, mf) - s.excitation(mol, mf) \
        == pytest.approx(mf.e_tot, abs=1e-10)
    assert s.physics.ground_state == GroundState('dft', 'bhandhlyp')


def test_the_force_is_the_derivative_of_the_energy():
    warnings.simplefilter('ignore')
    mol = water()
    s = surface(mol)
    grad, energy, _ = s.total_gradient()
    for atom, axis in ((0, 2), (1, 1), (2, 0)):
        e = []
        for sign in (1, -1):
            c = mol.atom_coords().copy()
            c[atom, axis] += sign * STEP
            e.append(s.total_energy(mol.set_geom_(c, unit='Bohr',
                                                  inplace=False)))
        fd = (e[0] - e[1]) / (2 * STEP)
        assert abs(grad[atom, axis] - fd) < FD_TOL, (atom, axis,
                                                     grad[atom, axis], fd)


def test_the_dispatch_row_stands_on_the_chains_integrals():
    warnings.simplefilter('ignore')
    mol = water()
    spec = SurfaceSpec(GroundState('dft', 'bhandhlyp'), chi0='dense-qb',
                       factorization='df', qp_states=QPStates('all'),
                       numerics=Numerics())
    s = surface_of(spec, Excitation('singlet', kernel='bse-tda'), mol, ks)
    assert isinstance(s, DenseBSESurface)
    assert (s.ground, s.auxbasis) == ('dft', RI)
    s.force_integrals()


def test_a_hartree_fock_pair_of_two_fits_is_refused():
    warnings.simplefilter('ignore')

    def df_rhf(mol):
        mf = scf.RHF(mol).density_fit(auxbasis=JK)
        mf.kernel()
        return mf
    mol = water()
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, scf=df_rhf, auxbasis=RI,
                        numerics=Numerics(), ground='dft')
    with pytest.raises(ValueError, match='post-SCF integrals'):
        s.force_integrals()


@pytest.mark.parametrize('mode', ['diagonal', 'A_sw', 'full'])
def test_the_fitted_force_never_forms_the_four_index_tensor(monkeypatch, mode):
    """On fitted integrals and a Kohn-Sham reference the force contracts its
    four-index partial, held as its blocks, through the fit's three-index
    factors: neither the (norb,)^4 integrals nor a (norb,)^4 partial is made,
    and the force is the one the full tensor gives, to round-off."""
    import src.gradients.gwbse.dense_surfaces as ds
    import src.SingleReference.common.eri_blocks as eb
    warnings.simplefilter('ignore')
    mol = water()
    mf = ks(mol)
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao), scf=ks,
                        auxbasis=RI, numerics=Numerics(), ground='dft',
                        qp_mode=mode)
    norb = mol.nao
    real_zeros = np.zeros

    def zeros(shape, *args, **kwargs):
        assert tuple(np.atleast_1d(shape)) != (norb,) * 4, 'a norb^4 array'
        return real_zeros(shape, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(eb.MOEriBlocks, 'require_dense',
                      lambda self, what: pytest.fail(f'{what}: full tensor'))
        patch.setattr(ds, 'df_eri_mo', lambda *a: pytest.fail('df_eri_mo'))
        patch.setattr(np, 'zeros', zeros)
        thin, e_thin, _ = s.total_gradient(mol, mf)
    with monkeypatch.context() as patch:
        patch.setattr(ds.DenseBSESurface, '_eri',
                      lambda self, mol, mf: eb.df_eri_mo(
                          mol, self._auxmol(mol), mf.mo_coeff))
        full, e_full, _ = s.total_gradient(mol, mf)
    assert e_thin == pytest.approx(e_full, abs=1e-12)
    assert np.abs(thin - full).max() < 1e-10
