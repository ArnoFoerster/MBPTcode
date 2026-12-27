"""Joining two orbitals into one group leaves the switched couplings where
they were (`QuasiparticleSet.switched_hamiltonian`, `qp_switch`).

A walk that meets a tie joins two orbitals into one group at nuclei where
nothing else changes. Each orbital of the group shows the switch its own
diagonal element, blended as a lone one's (`KSEnergyBlend`), so every link
keeps its s. A group shown by its two eigenvalues, with a partner's s taken as
1 - (1 - s_1)(1 - s_2), counts each partner once for every orbital: from 0.42
to 0.66 for two diffuse virtuals of a six-ring ketone, where the excited state
moved by 8 meV.

  * orbitals degenerate in the mean field may turn into each other beside a
    third and a fourth at partial weights: no shown energy moves;
  * formaldehyde/cc-pVDZ, Hartree-Fock, SOP, A_sw (`test_qp_switch.chain`),
    HOMO-1 and HOMO degenerate, an orbital below them on the ramp: joining the
    two leaves the excitation energy, which then does not follow how they turn
    into each other;
  * with the two apart in the mean field, on the pair rule's ramp, joining
    them leaves the s of every link;
  * the force of such a pair is the derivative of the energy, also in a
    solvent.

Run: python -m pytest -q tests/test_qp_joined_pair_switch.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import QP_KS_BLOCK_SWITCH
from src.gradients.gwbse.qp_switch import ks_energy_blend
from tests.test_qp_hamiltonian import (COORDINATES, FD_STEP, FD_TOL,
                                       displaced, rhf)
from tests.test_qp_switch import chain, coupling
from tests.test_qp_tied_pair_third_orbital import (PAIR, PHIS, RAMP, SECOND,
                                                   group_pairs, tied, turned)

#: Ha: joining the pair moves the excitation energy by less than this (the
#: group's common poles against each orbital's own)
JOIN_TOL = 2e-5
#: joining the pair moves the s of a link by less than this, for that reason
S_TOL = 0.02
#: Ha: the group is one operator, so its turns change nothing
TURN_TOL = 1e-10


def pair_apart(mol, gap=0.0):
    """The Hartree-Fock mean field with PAIR `gap` apart about its mean
    energy, no other orbital in the pair rule's range of it."""
    mf = rhf(mol)
    e = np.array(mf.mo_energy, float).copy()
    e[list(PAIR)] = e[list(PAIR)].mean() + 0.5 * gap * np.array([-1.0, 1.0])
    others = np.delete(e, list(PAIR))
    assert min(np.min(np.abs(others - e[p])) for p in PAIR) \
        > QP_KS_BLOCK_SWITCH[1]
    mf.mo_energy = e
    return mf


def switches(ch):
    """{(p, q): s} of the links between orbitals."""
    switch = coupling(ch).switch
    return {tuple(sorted((p, q))): s for i, j, s, *_ in switch.links
            for p in switch.units[i][0] for q in switch.units[j][0]}


def test_degenerate_orbitals_turn_into_each_other_beside_two_more():
    eps = np.array([0.0, 0.0, -0.003, 0.004])
    blend = ks_energy_blend(range(4), eps, 0, QP_KS_BLOCK_SWITCH)
    assert [0.0 < b < 1.0 for _, b, _ in blend.rows[0]] == [False, True, True]
    shown = []
    for d in (0.0, 0.01, 0.03):
        out = blend.apply({0: 0.10 + d, 1: 0.12 - d, 2: 0.13, 3: 0.17})
        shown.append([out[p] for p in range(4)])
    assert np.max(np.ptp(shown, axis=0)) < 1e-14, shown


@pytest.mark.parametrize('gap', [0.0, 0.003, 0.005])
def test_joining_a_pair_leaves_the_switch(gap):
    warnings.simplefilter('ignore')
    apart = chain(factory=lambda mol: pair_apart(mol, gap), switched=RAMP)
    ch = tied(chain(factory=lambda mol: pair_apart(mol, gap)), switch=RAMP)
    assert not coupling(apart).groups
    assert [tuple(g.orbitals) for g in coupling(ch).groups] == [PAIR]
    alone, joined = switches(apart), switches(ch)
    alone.pop(PAIR, None)
    assert PAIR not in joined
    assert any(0.0 < s < 1.0 for pq, s in alone.items() if set(pq) & set(PAIR))
    moved = {pq: joined.get(pq, 0.0) - alone.get(pq, 0.0)
             for pq in set(alone) | set(joined)}
    assert max(map(abs, moved.values())) < S_TOL, moved


def test_joining_a_degenerate_pair_leaves_the_excitation_energy():
    warnings.simplefilter('ignore')
    apart = chain(factory=pair_apart, switched=RAMP)
    ch = tied(chain(factory=pair_apart), switch=RAMP)
    e = ch.excitation()
    assert abs(e - apart.excitation()) < JOIN_TOL, (e, apart.excitation())
    for phi in PHIS[1:]:
        ch.evaluations.clear()
        got = ch.excitation(ch.mol0, turned(ch.mf0, *PAIR, phi))
        assert abs(got - e) < TURN_TOL, (phi, got, e)


@pytest.mark.parametrize('solvent', [False, True])
def test_the_force_with_a_pair_on_its_own_is_the_derivative(solvent):
    warnings.simplefilter('ignore')
    ch = chain(environment=solvent)
    e = np.asarray(ch.mf0.mo_energy, float)[:ch.nocc]
    others = np.delete(e, list(SECOND))
    # the rule's edge above the pair's own gap, below every other gap to it
    gap = e[SECOND[1]] - e[SECOND[0]]
    reach = min(np.min(np.abs(others - e[p])) for p in SECOND)
    assert gap < reach
    ch = tied(ch, pairs=(SECOND,), switch=RAMP,
              ks_block=(QP_KS_BLOCK_SWITCH[0], 0.5 * (gap + reach)))
    qp_h = coupling(ch)
    assert [tuple(g.orbitals) for g in qp_h.groups] == [SECOND]
    assert not group_pairs(qp_h)
    # the two share their energies, by a partial weight, and with no other
    rows = qp_h.switch.energy_blend.rows
    (partner, weight, _), = rows[SECOND[0]]
    assert partner == SECOND[1] and 0.0 < weight < 1.0
    assert any(0.0 < s < 1.0 for pq, s in switches(ch).items()
               if set(pq) & set(SECOND))
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
