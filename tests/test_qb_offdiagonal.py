"""The quasiparticle Hamiltonian of the dense quasi-boson BSE: off-diagonal
G0W0 on the exact poles in the modes 'A_sw' and 'full', the couplings at
the mean-field mid-gap mu (Kotani's mode B)
(`gradients.gwbse.quasi_boson_hamiltonian`).

Pinned on a C1 water, cc-pVDZ, TDA, every orbital solved:
  - a coupling is <a|Sigma_x - v_xc|b> + Sigma^c_ab(mu), by a separate sum
    over the poles, symmetric, and nothing couples across the gap; the
    diagonal is each orbital's own root;
  - with no pair inside the switch, 'A_sw' is the diagonal mode bit for
    bit, and with the switch at 1 everywhere it is 'full';
  - the force is the derivative of the energy in both modes, on
    Hartree-Fock and on a Kohn-Sham reference fitted as the density-fitted
    chain fits (the static block enters there);
  - an unknown mode is refused, and so is a choice of where the couplings
    are taken.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.gradients.gwbse.quasi_boson_adjoint import BSEqbAdjoint
from src.gradients.gwbse.quasi_boson_hamiltonian import QBHamiltonian
from src.SingleReference.common.eri_blocks import mo_eri
from tests.molecules import WATER_C1

BASIS = 'cc-pvdz'
STEP = 2e-5
#: Ha/Bohr: the difference's noise on Hartree-Fock; on the Kohn-Sham
#: reference the xc grid's own residual (8e-7, the same on the diagonal mode)
FD_TOL = {'hf': 1e-6, 'ks': 3e-6}


def rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def ks(mol):
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=BASIS + '-jkfit')
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def water():
    return gto.M(atom=WATER_C1, basis=BASIS, verbose=0)


def bse(mol, mf, coupling):
    return BSEqbAdjoint(mf, mo_eri(mf, mol), mol.nelectron // 2,
                        screening='rpa', bse_tda=True, pinned=True,
                        qp_coupling=coupling)


def test_a_coupling_is_the_self_energy_at_mid_gap():
    warnings.simplefilter('ignore')
    mol = water()
    mf = ks(mol)
    static = DenseBSESurface._static(mf)
    b = bse(mol, mf, QBHamiltonian('full', static=static))
    qp, nocc = b.qp, b.nocc
    mu = 0.5 * (qp.eps[nocc - 1] + qp.eps[nocc])
    d = np.concatenate([(qp.eps[:nocc, None] - qp.omega[None, :]).ravel(),
                        (qp.eps[nocc:, None] + qp.omega[None, :]).ravel()])
    h = b.qp_coupling.h
    for a, c in ((nocc - 2, nocc - 1), (nocc, nocc + 3), (nocc + 1, 20)):
        num = qp.Wnu[a].reshape(-1) * qp.Wnu[c].reshape(-1)
        want = static[a, c] + float(np.sum(num / (mu - d)))
        assert h[a, c] == pytest.approx(want, abs=1e-12)
        assert h[c, a] == h[a, c]
    assert not h[:nocc, nocc:].any()
    for p in range(mol.nao):
        assert h[p, p] == b.qp_roots[p] == b.eps_qp[p]


def test_a_switch_that_links_nothing_is_the_diagonal_mode():
    warnings.simplefilter('ignore')
    mol = water()
    mf = rhf(mol)
    diagonal = bse(mol, mf, None)
    switched = bse(mol, mf, QBHamiltonian('A_sw', switch=(1e-9, 2e-9)))
    assert switched.qp_coupling.links == []
    assert np.array_equal(diagonal.Omega, switched.Omega)


def test_a_switch_at_one_everywhere_is_the_full_mode():
    warnings.simplefilter('ignore')
    mol = water()
    mf = rhf(mol)
    full = bse(mol, mf, QBHamiltonian('full'))
    everywhere = bse(mol, mf, QBHamiltonian('A_sw', switch=(1e3, 2e3)))
    assert all(s == 1.0 for _, _, s, _, _ in everywhere.qp_coupling.links)
    assert np.array_equal(full.qp_coupling.h, everywhere.qp_coupling.h)
    assert np.array_equal(full.Omega, everywhere.Omega)


@pytest.mark.parametrize('mode,factory', [('A_sw', rhf), ('full', rhf),
                                          ('A_sw', ks), ('full', ks)],
                         ids=['A_sw-hf', 'full-hf', 'A_sw-ks', 'full-ks'])
def test_the_force_is_the_derivative_of_the_energy(mode, factory):
    warnings.simplefilter('ignore')
    mol = water()
    kw = ({} if factory is rhf else
          dict(auxbasis=BASIS + '-ri', ground='dft'))
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao),
                        scf=factory, numerics=Numerics(), qp_mode=mode, **kw)
    grad, _, diag = s.total_gradient()
    assert diag['qp_mode'] == mode and diag['qp_offdiagonal_at'] == 'mu'
    for atom, axis in ((0, 2), (1, 1)):
        e = []
        for sign in (1, -1):
            c = mol.atom_coords().copy()
            c[atom, axis] += sign * STEP
            e.append(s.total_energy(mol.set_geom_(c, unit='Bohr',
                                                  inplace=False)))
        fd = (e[0] - e[1]) / (2 * STEP)
        bar = FD_TOL['hf' if factory is rhf else 'ks']
        assert abs(grad[atom, axis] - fd) < bar, (atom, axis,
                                                     grad[atom, axis], fd)


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match='qp_mode'):
        DenseBSESurface(water(), qp_mode='window', numerics=Numerics())
    with pytest.raises(TypeError):
        DenseBSESurface(water(), qp_mode='full', qp_offdiagonal='A',
                        numerics=Numerics())
