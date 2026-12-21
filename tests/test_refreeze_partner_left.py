"""A convention refreeze that keeps what refused, where the absorption it
makes is undone at the rebuilt reference (`properties.optimize`,
`gradients.gwbse.conventions`, `QuasiparticleSet.demote_low_weight`).

A walk refused by orbitals that mixed across a unit's edge absorbs the
partner into the group and refreezes at the last accepted geometry; a
rebuild whose units are the ones that refused ends the walk
(`RefreezeReproducedRefusal`). Two ways a rebuild was judged so although it
could not, or did not, keep the refusal:

  * the partner is an orbital whose followed branch a walk lost
    (`qp_lost`), which leaves the explicit set one way at every reference:
    the rebuild took it in and sent it out again, the group's edge stayed,
    and the partition was the one that refused (cf2's first excited
    singlet, dRPA@PBE0, explicit 13 with lost 14; thiophosgene's,
    dRPA@BHLYP, group 28-31 with lost 32).
    The recovery refreeze resolves the unit that was refused
    (`recovering_refusal`): there an edge the refusal linked to a partner
    that leaves now leaves with it, as at the reference cut
    (`linked_edges_leave`), flagged 'qp_absorbed_link_left':
    formaldehyde/cc-pVDZ (Hartree-Fock, the quasiparticle Hamiltonian on,
    group 12-13), 14 lost, then 13 mixed with 14: the recovery rebuild holds
    neither, and its units are not the ones that refused. Every other
    rebuild keeps the edge, as before: the same rebuild outside a recovery
    holds 13 and records no recovered links;
  * a tie of a switched pair (`ConventionsLost.ties`) moves no unit, its
    switched chain being one unit before and after, so the partition is
    always the same: every tie on a walk ended it (formic acid's first
    excited singlet, dRPA@PBE0, slots 15 and 16). A tie is judged by whether the rebuild
    holds the pair in one group: planted conventions, rebuilt with the pair
    grouped (not reproduced) and without (reproduced).
"""
import warnings

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.step_failed import convention_events_handled
from src.gradients.gwbse.conventions import (ConventionsLost, FrozenConventions,
                                             recovering_refusal)
from src.properties.optimize import reproduces_refusal
from tests.test_absorbed_link_cut import composed_with
from tests.test_qp_switch import mixed_conventions

#: formaldehyde: the group of `test_qp_hamiltonian.chain`, its edge and the
#: orbital whose branch a walk lost
GROUP, EDGE, LOST = (12, 13), 13, 14


def explicit(chain):
    return {int(p) for p in chain.conventions.qp_set}


@pytest.mark.parametrize('recovery', [True, False])
def test_an_edge_linked_to_a_lost_partner_leaves_with_it(recovery):
    from tests.test_qp_hamiltonian import chain
    ch = chain(qp_hamiltonian=True)
    ch.excitation()
    assert ch.conventions.group_slots() == (GROUP,)
    # the walk lost 14's branch: it leaves at the next reference, one way
    ch.qp_low_weight_outside = True
    ch.conventions.qp_lost = (LOST,)
    before = ch.refreeze(ch.mol0)
    before.excitation()
    assert LOST not in explicit(before) and EDGE in explicit(before)
    # then the group's edge 13 mixed with 14: absorbed, with the edge linked
    assert before.conventions.absorb(((GROUP, (LOST,)),),
                                     (((EDGE,), (LOST,)),))
    refused = ConventionsLost('planted', mixing=[(GROUP, (LOST,))],
                              conventions=before.conventions,
                              links=[((EDGE,), (LOST,))])
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(flags):
            if recovery:
                with recovering_refusal(refused):
                    rebuilt = before.refreeze(before.mol0)
            else:
                rebuilt = before.refreeze(before.mol0)
            rebuilt.excitation()
    if not recovery:
        # any other rebuild: the edge stays, as it did
        assert LOST not in explicit(rebuilt) and EDGE in explicit(rebuilt)
        assert rebuilt.conventions.qp_recovered_links is None
        assert 'qp_absorbed_link_left' not in [f['flag'] for f in flags]
        assert 'qp_recovered_links' not in rebuilt.conventions.to_record()
        return
    assert rebuilt.conventions.qp_recovered_links == (((EDGE,), (LOST,)),)
    assert LOST not in explicit(rebuilt) and EDGE not in explicit(rebuilt)
    assert 12 in explicit(rebuilt)
    assert (rebuilt.conventions.partition_at_keys()
            != before.conventions.partition_at_keys())
    assert 'qp_absorbed_link_left' in [f['flag'] for f in flags]
    low = rebuilt.conventions.qp_low_weight
    assert 'mixed on a walk with orbital 14' in low[EDGE]['reason']


def tie():
    """The `ConventionsLost` of explicit 3 and 4 at a tie in one switched
    chain (`test_qp_switch.mixed_conventions`)."""
    old, t = mixed_conventions(((3, 4),))
    old.anchored = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with convention_events_handled(), \
                pytest.raises(ConventionsLost) as lost:
            old._matched(t)
    return old, lost.value


@pytest.mark.parametrize('grouped', [True, False])
def test_a_tie_is_judged_by_whether_the_rebuild_groups_the_pair(grouped):
    old, exc = tie()
    assert exc.ties == ((3, 4),)
    key = tuple(range(5))
    new = FrozenConventions(key_mo=np.eye(6), nocc=2, qp_set=np.arange(5),
                            qp_subspaces=(key, ((3, 4),) if grouped else ()),
                            qp_switched=((3, 4),))
    new.anchored = True
    # one switched chain before and after: the units are the same
    assert new.partition_at_keys() == old.partition_at_keys()
    assert reproduces_refusal(exc, composed_with(new)) is (not grouped)
