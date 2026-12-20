"""In mode B a switched pair absorbed at a tie is one group of the
quasiparticle Hamiltonian, solved on common poles
(`QuasiparticleSet._solved_tied`).

Mode B keeps every set member on its own root and its own frozen poles. Where
two orbitals whose quasiparticle corrections differ cross in the mean field,
their Kohn-Sham orbitals turn into each other within the width of the
crossing, and a surface that reads them one by one follows the mixing angle:
a step or a sharp bend a walk cannot cross. A walk's refreeze at the tie
(`FrozenConventions._matched`, `absorb`) keeps the pair as `tied`; mode B
then solves it as one group, whose H at its own eigenvalues on one set of
poles is the same operator however the two rotate, where the pair's
Kohn-Sham gap at the reference lies below Delta2 of the Kohn-Sham pair rule
(qp.ks_block).

Formaldehyde/cc-pVDZ, Hartree-Fock, SOP, A_sw (`test_qp_switch.chain`, mode
B), the occupied pair PAIR (HOMO-1 and HOMO, 0.094 Ha apart):

  * with the pair made degenerate in the mean field (its two energies set to
    their mean at every geometry) and absorbed as tied, the pair is one
    group, and with its orbitals turned by phi into each other at the
    reference geometry the excitation energy is one for every phi; the same
    pair untied moves with phi (the check can fail);
  * on the plain mean field, absorbed as tied with the pair rule's Delta2
    above its gap, the force is the derivative of the energy;
  * with the pair rule's default Delta2 below its gap the tied pair stays
    apart, flagged 'qp_switched_pair_grouped_unavailable'.

A tie met where no caller rebuilds the surface is warned once a pair.

Run: python -m pytest -q tests/test_qp_tied_pair_mode_b.py
"""
import copy
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import QP_KS_BLOCK_SWITCH
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.rpa.chain_settings import with_setting
from tests.test_qp_hamiltonian import (COORDINATES, FD_STEP, FD_TOL,
                                       displaced, rhf)
from tests.test_qp_switch import chain, coupling
from tests.test_qp_switched_pair_tie import turned

#: the occupied pair turned into each other: HOMO-1 and HOMO
PAIR = (6, 7)
#: Ha: the excitation energies of the turned tied pair agree to this (the
#: group's Newton and the Casida solve, round-off)
TURN_TOL = 1e-11
#: Ha: what the untied pair moves by at least as it is turned
UNTIED_MOVE = 1e-9
#: radians: the turns of the pair
PHIS = (0.0, 0.4, np.pi / 4)
#: Ha: a pair rule's Delta2 above the pair's Kohn-Sham gap on the plain mean
#: field
WIDE_DELTA2 = 0.2


def degenerate_pair(mol):
    """The Hartree-Fock mean field with PAIR's energies set to their mean."""
    mf = rhf(mol)
    e = np.array(mf.mo_energy, float).copy()
    e[list(PAIR)] = e[list(PAIR)].mean()
    mf.mo_energy = e
    return mf


def tied_chain(factory=rhf, delta2=None, tied=True):
    """Mode B on `factory`'s mean field, the pair rule's Delta2 at `delta2`
    (its default where None), PAIR absorbed at a tie (or not)."""
    ch = chain(factory=factory)
    if delta2 is not None:
        numerics = with_setting(ch.settings, 'qp.ks_block',
                                (QP_KS_BLOCK_SWITCH[0], delta2))
        ch = ExcitedStateChain(ch.mol0, ch.scf_factory, mf=ch.mf0,
                               numerics=numerics)
    if tied:
        ch.absorb_groups([PAIR], tied=[PAIR])
    return ch


def turned_mean_field(mf, phi):
    """`mf` with PAIR turned by phi into each other."""
    out = copy.copy(mf)
    c = np.array(mf.mo_coeff, float).copy()
    p, q = PAIR
    a, b = c[:, p].copy(), c[:, q].copy()
    c[:, p] = np.cos(phi) * a + np.sin(phi) * b
    c[:, q] = -np.sin(phi) * a + np.cos(phi) * b
    out.mo_coeff = c
    return out


def turned_energies(ch):
    """The excitation energy at the reference geometry on the turned mean
    fields, one per PHIS (the reference forward first, which anchors)."""
    warnings.simplefilter('ignore')
    ch.excitation()
    out = []
    for phi in PHIS:
        ch.evaluations.clear()
        out.append(ch.excitation(ch.mol0, turned_mean_field(ch.mf0, phi)))
    return np.array(out)


def test_a_tied_degenerate_pair_is_one_group():
    ch = tied_chain(degenerate_pair)
    groups = [tuple(g.orbitals) for g in coupling(ch).groups]
    assert groups == [PAIR]
    record = ch.conventions.qp_subspace_record
    assert record['solved'] == [list(PAIR)]


def test_the_tied_pair_does_not_follow_its_mixing_angle():
    grouped = turned_energies(tied_chain(degenerate_pair))
    assert np.ptp(grouped) < TURN_TOL, grouped
    apart = turned_energies(tied_chain(degenerate_pair, tied=False))
    assert np.ptp(apart) > UNTIED_MOVE, apart


def test_the_force_through_a_tied_pair_is_its_derivative():
    ch = tied_chain(delta2=WIDE_DELTA2)
    assert [tuple(g.orbitals) for g in coupling(ch).groups] == [PAIR]
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def test_a_tied_pair_beyond_the_pair_rule_stays_apart():
    ch = tied_chain()
    eps = ch.mf0.mo_energy
    assert abs(eps[PAIR[1]] - eps[PAIR[0]]) > QP_KS_BLOCK_SWITCH[1]
    flags = []
    with collecting(flags):
        qp_h = coupling(ch)
    assert not (qp_h is not None and qp_h.groups)
    assert ch.conventions.qp_subspace_record['solved'] == []
    assert 'qp_switched_pair_grouped_unavailable' in [f['flag']
                                                       for f in flags]


def test_with_no_caller_to_rebuild_a_tie_is_warned_once():
    conv, t = turned(np.pi / 4)
    names = []
    for _ in range(3):
        flags = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with collecting(flags):
                conv._matched(t)
        names.append([f['flag'] for f in flags])
    assert names[0] == ['qp_switch_mixed',
                        'qp_switched_pair_grouped_unavailable']
    assert names[1] == names[2] == []


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
