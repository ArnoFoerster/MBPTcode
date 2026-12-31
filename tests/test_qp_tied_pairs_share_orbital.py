"""Tied pairs that share an orbital are one group of the quasiparticle
Hamiltonian (`qp_set.tied_groups`).

A walk or a solvation loop that meets the ties (p, q) and (q, r) keeps both
pairs. As two groups the orbital q would have two Hamiltonians, and the
Kohn-Sham pair rule, which looks up one group for an orbital, finds no
partner in it. Joined, the three are solved on one set of poles.

Formaldehyde/cc-pVDZ, Hartree-Fock, SOP, A_sw (`test_qp_switch.chain`), the
occupied orbitals THIRD, HOMO-1 and HOMO in a chain of two ties:

  * degenerate in the mean field they are one group, and turning any two of
    them into each other leaves the excitation energy where it is;
  * on the plain mean field, with the pair rule wide enough for both ties,
    the force is the derivative of the energy, an orbital outside the group
    lying on the rule's ramp; also in a solvent;
  * a tie too wide for the pair rule stays apart, flagged, and does not join
    its orbitals to the group of the other tie; where a chain of closer ties
    joins its two orbitals already, it is solved with them;
  * the retired mode A solves the chain as one group as well;
  * the group is the same one read back from a record and after a refreeze;
  * conventions of a record that has an orbital in two solved groups are
    refused, and so are mode B's that hold a tied pair but not which groups
    were solved: resumed, they would solve every coupled group. The refusal
    says how to go on.

Run: python -m pytest -q tests/test_qp_tied_pairs_share_orbital.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import QP_MODE_A_RESUMED
from src.gradients.gwbse.qp_set import tied_groups
from tests.test_qp_hamiltonian import (COORDINATES, FD_STEP, FD_TOL,
                                       displaced)
from tests.test_qp_switch import chain, coupling
from tests.test_qp_tied_pair_third_orbital import (PAIR, PHIS, SECOND, THIRD,
                                                   WIDE, degenerate,
                                                   group_pairs, tied, turned)

#: two ties that share HOMO-1, and the group they make
TIES = ((THIRD, PAIR[0]), PAIR)
JOINED = (THIRD, *PAIR)
#: Ha: the excitation energies of the turned group agree to this
TURN_TOL = 1e-10
#: Ha: a surface read back or frozen again at its reference geometry
SAME_SURFACE_TOL = 1e-8


def groups_of(ch):
    return [tuple(g.orbitals) for g in coupling(ch).groups]


def gaps(ch, pairs):
    e = ch.mf0.mo_energy
    return [float(e[q] - e[p]) for p, q in pairs]


@pytest.mark.parametrize('pairs,groups', [
    ([(1, 2), (2, 3)], [(1, 2, 3)]),
    ([(5, 6), (1, 2), (8, 9), (2, 3), (3, 8)], [(5, 6), (1, 2, 3, 8, 9)]),
    ([(1, 2), (2, 3), (1, 3)], [(1, 2, 3)]),
    ([(4, 6), (1, 2)], [(4, 6), (1, 2)]),
    ([], [])])
def test_pairs_that_share_an_orbital_are_one_group(pairs, groups):
    assert tied_groups(pairs) == groups


def test_two_degenerate_ties_are_one_group_and_do_not_follow_its_turns():
    warnings.simplefilter('ignore')
    ch = tied(chain(factory=degenerate), pairs=TIES)
    assert groups_of(ch) == [JOINED]
    record = ch.conventions.qp_subspace_record
    assert record['solved'] == [list(JOINED)]
    assert len(record['solved_at']) == 1
    energies = [ch.excitation()]
    for p, q in (*TIES, (THIRD, PAIR[1])):
        for phi in PHIS[1:]:
            ch.evaluations.clear()
            energies.append(ch.excitation(ch.mol0, turned(ch.mf0, p, q, phi)))
    assert np.ptp(energies) < TURN_TOL, energies


@pytest.mark.parametrize('solvent', [False, True])
def test_the_force_of_the_joined_group_is_the_derivative(solvent):
    warnings.simplefilter('ignore')
    ch = tied(chain(environment=solvent), pairs=TIES, ks_block=WIDE)
    qp_h = coupling(ch)
    assert [tuple(g.orbitals) for g in qp_h.groups] == [JOINED]
    # an orbital outside the group on the rule's ramp
    assert group_pairs(qp_h)
    assert any(0.0 < pr.beta < 1.0 for pr in qp_h.ks_block.pairs)
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])


def test_a_chain_of_three_ties_is_one_group():
    warnings.simplefilter('ignore')
    ch = tied(chain(), pairs=(SECOND, *TIES), ks_block=WIDE)
    assert groups_of(ch) == [(SECOND[0], *JOINED)]


def test_a_tie_too_wide_for_the_pair_rule_joins_no_group():
    warnings.simplefilter('ignore')
    ch = chain()
    near, far = [t for _, t in sorted(zip(gaps(ch, TIES), TIES))]
    edge = 0.5 * sum(gaps(ch, TIES))
    ch = tied(ch, pairs=TIES, ks_block=(WIDE[0], edge))
    flags = []
    with collecting(flags):
        assert groups_of(ch) == [near]
    said = [f['message'] for f in flags
            if f['flag'] == 'qp_switched_pair_grouped_unavailable']
    assert said and all(str(far) in m and str(near) not in m for m in said)
    record = ch.conventions.qp_subspace_record
    assert record['solved'] == [list(near)]
    assert list(far) in record['coupled']


def test_a_wide_tie_inside_a_chain_of_closer_ones_is_solved_with_it():
    warnings.simplefilter('ignore')
    ch = chain()
    whole = (THIRD, PAIR[1])
    # an edge above both short ties and below the one across them
    edge = 0.5 * (max(gaps(ch, TIES)) + gaps(ch, [whole])[0])
    ch = tied(ch, pairs=(*TIES, whole), ks_block=(WIDE[0], edge))
    flags = []
    with collecting(flags):
        assert groups_of(ch) == [JOINED]
    assert 'qp_switched_pair_grouped_unavailable' not in [
        f['flag'] for f in flags]


def test_the_retired_mode_solves_the_chain_as_one_group():
    warnings.simplefilter('ignore')
    ch = chain(at=QP_MODE_A_RESUMED)
    ch.absorb_groups([(8, 9), (9, 10)], tied=[(8, 9), (9, 10)])
    groups = groups_of(ch)
    assert (8, 9, 10) in groups
    members = [p for g in groups for p in g]
    assert len(members) == len(set(members)), groups


@pytest.mark.parametrize('retired', [False, True])
def test_a_record_with_an_orbital_in_two_groups_is_refused(retired):
    warnings.simplefilter('ignore')
    if retired:
        # its record names no solved groups: it solves every coupled one
        ties = ((8, 9), (9, 10))
        ch = chain(at=QP_MODE_A_RESUMED)
        ch.absorb_groups(ties, tied=ties)
        coupling(ch)
        assert 'solved_at' not in ch.conventions.qp_subspace_record
    else:
        ties = TIES
        ch = tied(chain(factory=degenerate), pairs=ties)
        coupling(ch)
        ch.conventions.qp_subspace_record['solved_at'] = [0, 1]
    ch.conventions.qp_coupled = ties
    with pytest.raises(ValueError, match='share an orbital') as refused:
        ch.quasiparticles.solved_groups()
    said = str(refused.value)
    assert '--restart-from' in said and 'new store' in said
    # a walk of the retired mode goes on in mode B, another scheme
    assert ('mode B' in said) == retired


def test_the_joined_group_is_read_back_and_frozen_again():
    warnings.simplefilter('ignore')
    ch = tied(chain(factory=degenerate), pairs=TIES)
    omega = ch.excitation()
    back = type(ch).from_record(ch.to_record(), ch.mol0, ch.scf_factory)
    again = ch.refreeze(ch.mol0)
    for other in (back, again):
        assert groups_of(other) == [JOINED]
        assert abs(other.excitation() - omega) < SAME_SURFACE_TOL


def test_a_mode_b_record_without_its_solved_groups_is_refused():
    """PAIR is too wide a tie here, so nothing was solved. Without the list
    the window's own group would be."""
    warnings.simplefilter('ignore')
    ch = tied(chain())
    omega = ch.excitation()
    assert not coupling(ch).groups
    record = ch.conventions.qp_subspace_record
    assert record['solved_at'] == [] and len(record['coupled']) > 1
    back = type(ch).from_record(ch.to_record(), ch.mol0, ch.scf_factory)
    assert abs(back.excitation() - omega) < SAME_SURFACE_TOL
    for name in ('solved', 'solved_at', 'ks_gap_max_Ha', 'ks_gaps_Ha'):
        record.pop(name, None)
    old = type(ch).from_record(ch.to_record(), ch.mol0, ch.scf_factory)
    with pytest.raises(ValueError, match='not which groups were solved') as no:
        old.excitation()
    said = str(no.value)
    assert str(PAIR) in said and 'share an orbital' not in said
    assert '--restart-from' in said and 'new store' in said


def test_the_flag_of_a_tie_beside_a_window_group_says_what_is_solved():
    """The retired mode: 12 is solved in the window's (12, 13), 11 alone."""
    warnings.simplefilter('ignore')
    ch = chain(at=QP_MODE_A_RESUMED)
    ch.absorb_groups([(11, 12)], tied=[(11, 12)])
    flags = []
    with collecting(flags):
        assert groups_of(ch) == [(12, 13)]
    said = [f['message'] for f in flags
            if f['flag'] == 'qp_switched_pair_grouped_unavailable']
    assert said and all('an orbital in no group keeps' in m for m in said)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
