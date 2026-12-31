"""A switched pair at a slot tie joins one quasiparticle-Hamiltonian group on
common poles (`FrozenConventions._flag_switched_mixed`, `_matched`).

Inside a switched chain two slots are matched one by one; where an orbital
holds between 1 - CONVENTION_SPAN_MIN and CONVENTION_SPAN_MIN of its slot,
which orbital carries which slot's root, poles and branch turns over, a step
of the size of the two pole models' difference. There the pair is reported
as mixing of a `ConventionsLost` (flag 'qp_switched_pair_grouped'), which a
walk (`optimize.convention_refreeze`) and a solvation loop
(`GWBSEState.refreeze_here`) absorb into one group, once, and carry: a group
is one Hamiltonian on its group poles, whose roots do not depend on how its
orbitals rotate (`test_qp_hamiltonian_rotation_invariance`). Both callers
declare they answer such events (`convention_events_handled`); with no such
caller (a finite-difference Hessian, a bare evaluation) the tie is matched as
before and flagged 'qp_switched_pair_grouped_unavailable'.

  * planted conventions (`test_qp_switch.mixed_conventions`), explicit 3 and
    4 in one switched chain turned 45 degrees: the matching raises with
    mixing ((3,), (4,)) and the flag; absorbed, the pair is one block and is
    not reported again; turned 10 degrees (weight 0.97) nothing is raised or
    flagged and the slots are matched as before; three slots of one chain
    reshuffled so that one holds 0.34 of its own slot and the slot its
    orbital holds next most only 0.04 of its own: no tie (both of a pair
    must lie in the band), warned 'qp_switch_mixed', nothing raised;
  * a solvation loop on a one-site medium whose model reads the planted
    chain at a rotation set by the charges, its density taken from the slot
    assignment where the pair is apart and from the pair's span where it is
    one group: without the grouping the loop cycles and is stopped
    (`loop_stalled`); with it the loop rebuilds its surface once and
    converges to its tolerances;
  * formaldehyde/cc-pVDZ (Hartree-Fock, SOP, the switched pairs of
    `test_qp_switch`): a switched pair absorbed at a tie (`tied`) is a
    coupled group of the quasiparticle Hamiltonian on group poles even beyond
    QP_HAMILTONIAN_WINDOW, where absorbed alone it is not, and the force
    through it is the derivative of the energy; a tied pair with an orbital
    between its two (8 and 10 around 9) is coupled as the pair alone; a
    tied pair one of whose orbitals the window already couples (11 with 12
    of the window's group (12, 13)) is not coupled and is flagged
    'qp_switched_pair_grouped_unavailable', the window's group unchanged;
  * the same planted tie on conventions of the continued self-energy, which
    solves no group: matched, flagged 'qp_tied_pair_diagonal', nothing
    raised for a rebuild;
  * planted conventions with a window group holding one slot of a tie: the
    matching raises nothing, warns 'qp_switch_mixed' and flags
    'qp_switched_pair_grouped_unavailable'.

Run: python -m pytest -q tests/test_qp_switched_pair_tie.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.step_failed import convention_events_handled
from src.Base.numerics.constants import QP_MODE_A_RESUMED
from src.Base.numerics.numerics import Numerics
from src.environments import solvation_loop as sl
from src.gradients.gwbse.conventions import ConventionsLost, FrozenConventions
from tests.test_qp_switch import (COORDINATES, FD_STEP, FD_TOL, chain,
                                  coupling, displaced, mixed_conventions)
from tests.test_solvation_loop_starts import Field, Result


def turned(theta):
    """`mixed_conventions`' chain and the overlap with 3 and 4 turned by
    theta (radians)."""
    conv, _ = mixed_conventions(((3, 4),))
    t = np.eye(6)
    c, s = np.cos(theta), np.sin(theta)
    t[np.ix_([3, 4], [3, 4])] = [[c, s], [-s, c]]
    return conv, t


def test_a_tie_in_a_switched_chain_joins_a_group():
    conv, t = turned(np.pi / 4)
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags), convention_events_handled(), \
                pytest.raises(ConventionsLost) as lost:
            conv._matched(t)
    assert lost.value.mixing == (((3,), (4,)),)
    assert [f['flag'] for f in flags] == ['qp_switched_pair_grouped']
    assert 'slots 3 and 4' in flags[0]['message']
    assert conv.absorb(lost.value.mixing)
    assert conv.absorbed == ((3, 4),)
    # kept as tied: a refreeze couples it whole on its group poles
    assert conv.tied == ((3, 4),)
    assert conv.tied_at_keys() == ((3, 4),)
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags), convention_events_handled():
            conv._matched(t)
    assert 'qp_switched_pair_grouped' not in [f['flag'] for f in flags]


def test_in_mode_b_an_absorbed_tie_is_held_together():
    """In mode B the refreeze's check that a tied pair is held together
    (`holds_together`) takes the pair absorbed, so a walk carries on past
    the tie. Where groups of the window are recorded (a mode A record) only
    a solved group holds it."""
    conv, t = turned(np.pi / 4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting([]), convention_events_handled(), \
                pytest.raises(ConventionsLost) as lost:
            conv._matched(t)
    assert not conv.group_slots()
    assert not conv.holds_together([(3, 4)])
    conv.absorb(lost.value.mixing)
    assert conv.holds_together([(3, 4)])
    conv.qp_subspaces = (tuple(range(6)), ((0, 1),))
    assert not conv.holds_together([(3, 4)])


def test_with_no_caller_to_rebuild_a_tie_is_matched_and_flagged():
    """Outside a walk's trial step or a refreezing loop (a finite-difference
    Hessian, a bare evaluation) the tie is matched as before, warned
    'qp_switch_mixed', and flagged 'qp_switched_pair_grouped_unavailable'
    naming the slots and weights; nothing is raised."""
    conv, t = turned(np.pi / 4)
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags):
            perm = conv._matched(t)
    assert sorted(perm[[3, 4]]) == [3, 4]
    assert not conv.tied
    names = [f['flag'] for f in flags]
    assert names == ['qp_switch_mixed', 'qp_switched_pair_grouped_unavailable']
    assert 'slots 3 and 4' in flags[1]['message']
    assert conv.absorbed == ()


def test_a_self_energy_that_solves_no_group_goes_on_through_a_tie():
    """On the continued self-energy a rebuild has no group to give the pair:
    also where a caller would answer the event the tie is matched, flagged
    'qp_tied_pair_diagonal' with the slots and weights at every matching, and
    nothing is raised or kept for a rebuild."""
    conv, t = turned(np.pi / 4)
    conv.qp_continued = object()
    assert conv.solves_no_group
    for _ in range(2):
        flags = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with collecting(flags), convention_events_handled():
                perm = conv._matched(t)
        assert sorted(perm[[3, 4]]) == [3, 4]
        assert [f['flag'] for f in flags] == ['qp_tied_pair_diagonal']
        assert 'slots 3 and 4' in flags[0]['message']
    assert not conv.tied and conv.absorbed == ()


def test_a_pair_off_its_tie_is_matched_as_before():
    conv, t = turned(np.radians(10.0))
    flags = []
    with collecting(flags):
        perm = conv._matched(t)
    assert not flags
    assert list(perm[[3, 4]]) == [3, 4]


def reshuffled():
    """`mixed_conventions` with 2, 3 and 4 in one switched chain, turned
    into each other so that the orbitals keep 0.35, 0.34 and 0.04 of their
    own slots, and the orbital carrying 2 or 3 holds 4 next most."""
    conv, _ = mixed_conventions(((2, 3, 4),))
    a, b, g = 1.261984, -2.289026, -0.444956
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)],
                   [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0],
                   [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0],
                   [0, 0, 1]])
    t = np.eye(6)
    t[np.ix_([2, 3, 4], [2, 3, 4])] = rz @ ry @ rx
    return conv, t


def test_a_reshuffle_of_three_slots_is_no_tie():
    """One slot inside the band is not enough: where the slot its orbital
    holds next most keeps only 0.04 of its own, more than two slots share
    the orbitals, so the pair is warned about as before and nothing is
    raised for a refreeze (the matching before it raised for (2, 4) and
    (3, 4))."""
    conv, t = reshuffled()
    w = np.diag(t) ** 2
    assert abs(w[3] - 0.34) < 5e-3 and abs(w[4] - 0.04) < 5e-3
    assert np.argmax((t[:, 3] ** 2)[[2, 4]]) == 1
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags), convention_events_handled():
            perm = conv._matched(t)
    assert list(perm[[2, 3, 4]]) == [2, 3, 4]
    assert [f['flag'] for f in flags] == ['qp_switch_mixed']
    assert not conv.tied and conv.absorbed == ()


def test_a_tie_with_a_slot_in_a_window_group_stays_apart():
    """A tied pair joins no group of the window: with 3 coupled in the
    window's group (2, 3), the tie of 3 and 4 is matched as before, warned
    and flagged, and nothing is raised for a refreeze."""
    conv, t = turned(np.pi / 4)
    conv.qp_subspaces = (conv.qp_subspaces[0], ((2, 3),))
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags), convention_events_handled():
            perm = conv._matched(t)
    assert sorted(perm[[3, 4]]) == [3, 4]
    names = [f['flag'] for f in flags]
    assert names == ['qp_switched_pair_grouped_unavailable',
                     'qp_switch_mixed']
    assert 'slots 3 and 4' in flags[0]['message']
    assert not conv.tied and conv.absorbed == ()


class TiedModel:
    """A state model on the planted chain: the charges q turn 3 and 4 by
    theta = pi/4 + 0.3 (q + 0.5). Apart, slot 3 keeps its index (`_paired`)
    and its own pole model; where the orbital carrying it holds less than
    half of it (theta > pi/4) that model answers for the other character,
    the density jumping from 0.1 to 1.0 (no fixed point). As one group, the
    pair's span answers 0.55 whatever the rotation. It rebuilds its surface
    on a `ConventionsLost` naming mixing, as `GWBSEState` does."""

    def __init__(self, grouping=True):
        self.conv, _ = turned(0.0)
        self.grouping = grouping
        if not grouping:
            self.conv._flag_switched_mixed = lambda *a: []

    def __call__(self, h, e):
        q = float(h[0, 0])
        theta = np.pi / 4 + 0.3 * (q + 0.5)
        _, t = turned(theta)
        perm = self.conv._matched(t)
        own = float(t[3, perm[3]]) ** 2
        if self.conv.absorbed:
            d = 0.55
        else:
            d = 1.0 if own < 0.5 else 0.1
        return Result(q * d + e, np.array([[d]]))

    def refreeze_here(self, exc):
        if not isinstance(exc, ConventionsLost) or not exc.mixing:
            return None
        if not exc.conventions.absorb(exc.mixing):
            return {'refrozen': False, 'reason': 'nothing to absorb'}
        return {'refrozen': True, 'absorbed': [list(g) for g in
                                               exc.conventions.absorbed]}


def loop(model):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sl.equilibrate(model, Field(), q0=np.array([-1.0]),
                              numerics=Numerics(), refreeze=True)


def test_without_the_grouping_a_loop_across_a_tie_cycles_and_is_stopped():
    """The check can fail: with the grouping switched off (the matching
    before it) the same loop never settles, and the stall rule stops it."""
    apart = loop(TiedModel(grouping=False))
    assert not apart.converged
    assert not apart.refreezes
    assert 'solvation_loop_cycling' in [f['flag'] for f in apart.flags]


def test_a_loop_across_a_tie_converges_once_the_pair_is_one_group():
    grouped = loop(TiedModel())
    assert grouped.converged
    assert len(grouped.refreezes) == 1 and grouped.refreezes[0]['refrozen']
    assert abs(float(grouped.q[0]) + 0.55) < 1e-9
    assert len(grouped.history) < 10


def test_the_force_through_a_grouped_switched_pair_is_its_derivative():
    probe = chain(at=QP_MODE_A_RESUMED)
    switched = coupling(probe).switch
    lone = [(switched.units[i][0], switched.units[j][0])
            for i, j, s, _, _ in switched.links
            if 0.0 < s < 1.0 and len(switched.units[i][0]) == 1
            and len(switched.units[j][0]) == 1]
    assert lone, 'no lone switched pair in the switching region'
    pair = tuple(sorted((lone[0][0][0], lone[0][1][0])))
    ch = chain(at=QP_MODE_A_RESUMED)
    ch.absorb_groups([pair], tied=[pair])
    groups = [tuple(g.orbitals) for g in coupling(ch).groups]
    assert any(set(pair) <= set(g) for g in groups)
    # absorbed alone (not at a tie) the pair keeps its own diagonal roots
    # beyond the window: the tie is what couples it whole
    plain = chain(at=QP_MODE_A_RESUMED)
    plain.absorb_groups([pair])
    assert not any(set(pair) <= set(tuple(g.orbitals))
                   for g in coupling(plain).groups)
    grad = ch.excitation_gradient()[0]
    for atom, axis in COORDINATES:
        fd = (ch.excitation(displaced(ch.mol0, atom, axis, FD_STEP))
              - ch.excitation(displaced(ch.mol0, atom, axis, -FD_STEP))) \
            / (2 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL, (atom, axis, fd,
                                                     grad[atom, axis])



def test_a_tied_pair_is_coupled_alone_never_its_range_or_a_window_group():
    """Formaldehyde/cc-pVDZ: the window couples (12, 13) only. A tie of 8
    and 10 is coupled as (8, 10), 9 between them keeping its own diagonal
    root; a tie of 11 and 12 is not coupled at all, flagged, and the
    window's group (12, 13) stays as it was."""
    window = [tuple(g.orbitals) for g in coupling(chain(at=QP_MODE_A_RESUMED)).groups]
    assert window == [(12, 13)]
    ch = chain(at=QP_MODE_A_RESUMED)
    ch.absorb_groups([(8, 10)], tied=[(8, 10)])
    groups = [tuple(g.orbitals) for g in coupling(ch).groups]
    assert (8, 10) in groups
    assert not any(9 in g for g in groups)
    assert (12, 13) in groups
    flags = []
    ch = chain(at=QP_MODE_A_RESUMED)
    ch.absorb_groups([(11, 12)], tied=[(11, 12)])
    with collecting(flags):
        groups = [tuple(g.orbitals) for g in coupling(ch).groups]
    assert groups == [(12, 13)]
    assert 'qp_switched_pair_grouped_unavailable' in [f['flag'] for f in flags]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
