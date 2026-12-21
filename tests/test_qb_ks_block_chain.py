"""The Kohn-Sham pair rule on the dense quasi-boson route against the
pole-model chain's (`qp_ks_block`): water, aug-cc-pVDZ, BHHLYP fitted as the
density-fitted chain fits (-jkfit mean field, -ri post-SCF), TDA singlet,
A_sw, the chain on chi0 summed in imaginary frequency with the SOP residues
and the outside curve, the quasi-boson surface on the chain's own set, the
rule widened to WIDE on both.

Both take the same pairs with the same blend b (it reads the Kohn-Sham gap
alone). Below orbital LOW the pairs' mean roots and levels agree to LEVEL_TOL;
above it the chain's pole model departs from the exact poles (up to ~0.1 eV
at 14/15), so those are not compared. The rule's shift of S1 agrees to
SHIFT_TOL (chain -6.05 meV, quasi-boson -5.98 meV).
"""
import warnings

import pytest
from pyscf import dft, gto

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import HARTREE_TO_EV, QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.surface import driven_chain

BASIS = 'aug-cc-pvdz'
WATER = 'O 0 0.05 0.117; H 0.1 0.757 -0.468; H 0 -0.757 -0.468'
#: Ha: the rule's (Delta1, Delta2), wide enough to take pairs of water
WIDE = (0.02, 0.12)
#: the pairs below this orbital are compared level by level
LOW = 12
#: eV
LEVEL_TOL = 5e-4
#: eV, the rule's shift of S1, chain against quasi-boson
SHIFT_TOL = 2e-4


def ks(mol):
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=BASIS + '-jkfit')
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def chain(mol, mf, rule):
    s = potential_energy_surface(
        mol, ks, mf=mf, ground_state=GroundState('dft', 'bhandhlyp'),
        excitation=Excitation('singlet', kernel='bse-tda'),
        chi0='imagfrequency', factorization='df', residues='sop',
        numerics=Numerics(qp={'hamiltonian': True,
                              'switch': tuple(QP_SWITCH),
                              'outside_scissor': 'curve', 'ks_block': rule}))
    ch = driven_chain(s)
    return float(ch.excitation(mol)), ch


def dense(mol, mf, qp_set, rule):
    s = DenseBSESurface(mol, 'BSEtda@GW', 0, qp_orbs=qp_set, scf=ks,
                        numerics=Numerics(), qp_mode='A_sw',
                        auxbasis=BASIS + '-ri', ground='dft',
                        qp_ks_block=rule)
    return float(s._solve(mol, mf)[0].Omega[0]), s


def test_the_pair_rule_agrees_with_the_chain():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER, basis=BASIS, verbose=0)
    mf = ks(mol)
    s1_chain, ch = chain(mol, mf, WIDE)
    s1_chain_off, _ = chain(mol, mf, None)
    qp_set = sorted(int(p) for p in ch.resolved.qp_set)
    s1_qb, qb = dense(mol, mf, qp_set, WIDE)
    s1_qb_off, _ = dense(mol, mf, qp_set, None)
    by_chain = {tuple(r['pair']): r for r in ch.qp_ks_block_pairs}
    by_qb = {tuple(r['pair']): r for r in qb.qp_ks_block_pairs}
    assert by_chain and set(by_chain) == set(by_qb)
    for pair, r in by_chain.items():
        o = by_qb[pair]
        assert r['b'] == pytest.approx(o['b'], abs=1e-12), pair
        if pair[1] < LOW:
            assert abs(r['ebar_eV'] - o['ebar_eV']) < LEVEL_TOL, (pair, r, o)
            for x, y in zip(r['levels_eV'], o['levels_eV']):
                assert abs(x - y) < LEVEL_TOL, (pair, r, o)
    shift_chain = (s1_chain - s1_chain_off) * HARTREE_TO_EV
    shift_qb = (s1_qb - s1_qb_off) * HARTREE_TO_EV
    assert abs(shift_qb) > 10 * SHIFT_TOL, shift_qb
    assert abs(shift_chain - shift_qb) < SHIFT_TOL, (shift_chain, shift_qb)
