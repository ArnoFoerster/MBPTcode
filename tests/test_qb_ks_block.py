"""The Kohn-Sham pair rule on the dense quasi-boson route
(`gradients.gwbse.quasi_boson_hamiltonian`, `qp_ks_block`): in 'A_sw' and
'full' a coupled pair whose Kohn-Sham gap lies below the rule's Delta2 is
taken at one energy on the exact poles; 'diagonal' flags such a pair.

Water C1, cc-pVDZ, BSE in the Tamm-Dancoff approximation, every orbital
solved:
  - rotation invariance: a pair made degenerate in the mean field (both
    eigenvalues at their mean) and its two orbitals rotated into each other
    by theta; Omega 1-4 spread over theta by up to 7e-3 Ha in mode B alone
    and by below 1e-6 Ha with the rule, in both coupled modes;
  - with no pair inside the rule's range (water's smallest same-side
    Kohn-Sham gap is far above 6 mHa) the rule changes nothing, bit for bit;
  - the force is the derivative of the energy with the rule widened to WIDE,
    where several pairs lie on the blend and an orbital sits in two of them,
    on Hartree-Fock and on a Kohn-Sham reference;
  - the diagonal mode flags a degenerate pair of its set and records it; the
    coupled modes record their pairs and the rule;
  - a rule that is not 0 <= Delta1 < Delta2 is refused.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.constants import (QP_KS_BLOCK_POLE_GATE,
                                         QP_KS_BLOCK_SWITCH)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.gradients.gwbse.quasi_boson_adjoint import BSEqbAdjoint
from src.gradients.gwbse.quasi_boson_hamiltonian import QBHamiltonian
from src.SingleReference.common.eri_blocks import mo_eri
from tests.molecules import WATER_C1

BASIS = 'cc-pvdz'
#: Ha: the rule's (Delta1, Delta2), wide enough to take pairs of water
WIDE = (0.02, 0.12)
STEP = 2e-5
#: Ha/Bohr: the difference's noise on Hartree-Fock; on the Kohn-Sham
#: reference the xc grid's own residual
FD_TOL = {'hf': 1e-6, 'ks': 3e-6}
#: rad, the rotations of a degenerate pair
THETAS = (0.0, 0.3, 0.7, 1.2)
#: Ha: Omega 1-4's spread over the rotations with the rule
INVARIANT_TOL = 1e-6
#: Ha: and in mode B alone, which follows the mixing
VARIANT_MIN = 1e-4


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


def degenerate(mf, p, q, theta=0.0):
    """mf with orbitals p and q at their mean eigenvalue and rotated into
    each other by theta."""
    mf.mo_energy = mf.mo_energy.copy()
    mf.mo_energy[[p, q]] = 0.5 * (mf.mo_energy[p] + mf.mo_energy[q])
    c = mf.mo_coeff.copy()
    cs, sn = np.cos(theta), np.sin(theta)
    c[:, p], c[:, q] = (cs * mf.mo_coeff[:, p] + sn * mf.mo_coeff[:, q],
                        -sn * mf.mo_coeff[:, p] + cs * mf.mo_coeff[:, q])
    mf.mo_coeff = c
    return mf


def bse(mol, mf, coupling):
    return BSEqbAdjoint(mf, mo_eri(mf, mol), mol.nelectron // 2,
                        screening='rpa', bse_tda=True, pinned=True,
                        qp_coupling=coupling)


@pytest.mark.parametrize('pair', [(5, 6), (6, 7)], ids=['5-6', '6-7'])
@pytest.mark.parametrize('mode', ['full', 'A_sw'])
def test_a_degenerate_pair_is_invariant_to_its_rotation(mode, pair):
    warnings.simplefilter('ignore')
    mol = water()
    spread = {}
    for rule in (QP_KS_BLOCK_SWITCH, None):
        omegas = []
        for theta in THETAS:
            mf = degenerate(rhf(mol), *pair, theta)
            b = bse(mol, mf, QBHamiltonian(mode, ks_block=rule))
            if rule is not None:
                assert [tuple(r['pair']) for r in b.qp_coupling.ks_pairs
                        if r['b'] == 1.0] == [pair]
            omegas.append(np.asarray(b.Omega[:4]))
        spread[rule is None] = float(np.ptp(omegas, axis=0).max())
    assert spread[False] < INVARIANT_TOL, spread
    assert spread[True] > VARIANT_MIN, spread


@pytest.mark.parametrize('mode', ['full', 'A_sw'])
def test_without_a_pair_in_range_the_rule_changes_nothing(mode):
    warnings.simplefilter('ignore')
    mol = water()
    mf = rhf(mol)
    on = bse(mol, mf, QBHamiltonian(mode))
    off = bse(mol, mf, QBHamiltonian(mode, ks_block=None))
    assert on.qp_coupling.ks_pairs == [] and off.qp_coupling.ks_pairs is None
    assert on.qp_coupling.ks_block is None
    assert np.array_equal(on.qp_coupling.h, off.qp_coupling.h)
    assert np.array_equal(on.Omega, off.Omega)


@pytest.mark.parametrize('mode,factory', [('A_sw', rhf), ('full', rhf),
                                          ('A_sw', ks), ('full', ks)],
                         ids=['A_sw-hf', 'full-hf', 'A_sw-ks', 'full-ks'])
def test_the_pair_rule_force_is_the_derivative(mode, factory):
    warnings.simplefilter('ignore')
    mol = water()
    kw = ({} if factory is rhf else
          dict(auxbasis=BASIS + '-ri', ground='dft'))
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao),
                        scf=factory, numerics=Numerics(), qp_mode=mode,
                        qp_ks_block=WIDE, **kw)
    grad, _, diag = s.total_gradient()
    assert diag['qp_ks_block'] == list(WIDE)
    pairs = s.qp_ks_block_pairs
    # pairs on the blend, and an orbital in two pairs (a chain)
    assert any(0.0 < r['b'] < 1.0 for r in pairs), pairs
    held = [x for r in pairs for x in r['pair']]
    assert any(held.count(x) > 1 for x in held), pairs
    for atom, axis in ((0, 2), (1, 1), (2, 0)):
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


def test_the_diagonal_mode_flags_a_degenerate_pair():
    warnings.simplefilter('ignore')
    mol = water()
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao),
                        scf=lambda m: degenerate(rhf(m), 6, 7),
                        numerics=Numerics(), qp_mode='diagonal')
    with pytest.warns(RuntimeWarning, match='diagonal quasiparticles'):
        s.total_energy()
    assert s.qp_ks_diagonal_pairs == [{'pair': [6, 7], 'ks_gap_Ha': 0.0}]
    assert s.qp_ks_block_pairs is None
    assert s._mode_record()['qp_ks_block'] is None


def test_the_coupled_modes_record_their_pairs_and_the_rule():
    warnings.simplefilter('ignore')
    mol = water()
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=range(mol.nao),
                        scf=rhf, numerics=Numerics(), qp_mode='full',
                        qp_ks_block=WIDE)
    s.total_energy()
    pairs = s.qp_ks_block_pairs
    assert pairs and s.qp_hamiltonian_record['ks_block'] == pairs
    for r in pairs:
        assert set(r) == {'pair', 'ks_gap_Ha', 'b', 's', 'ebar_eV',
                          'levels_eV', 'pole_gate', 'm_eigenvalues'}
        assert 0.0 < r['b'] <= 1.0 and r['s'] == 1.0
        # exact poles: 1 - Sigma' >= 1, away from a pole the gate is 1
        # on the exact poles 1 - Sigma' >= 1; the gate is 1 unless a pole
        # lies at the mean of the roots (an eigenvalue above the ramp's start)
        m = r['m_eigenvalues']
        assert min(m) >= 1.0 - 1e-12
        assert r['pole_gate'] == 1.0 or max(m) > QP_KS_BLOCK_POLE_GATE[2]
        assert (r['levels_eV'] is None) == (r['pole_gate'] == 0.0)
        assert abs(r['ks_gap_Ha']) < WIDE[1]
    assert s._mode_record()['qp_ks_block'] == list(WIDE)
    assert s.qp_ks_diagonal_pairs is None
    # the rule travels with a refreeze
    assert s.refreeze(mol).qp_ks_block == WIDE


def test_a_rule_out_of_order_is_refused():
    for rule in ((0.06, 0.02), (-0.01, 0.02), (0.02,)):
        with pytest.raises(ValueError, match='qp_ks_block'):
            DenseBSESurface(water(), qp_mode='full', numerics=Numerics(),
                            qp_ks_block=rule)
