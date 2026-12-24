"""A refreeze keeps outside the set the orbitals its reference moved out for
want of a quasiparticle.

The reference's low-weight cut (`QuasiparticleSet.demote_low_weight`) moves
an explicit orbital with no root above QP_WINDOW_Z_MIN outside the set. A
refreeze rebuilt the set from the carried window and floor, and a slot the
floor held was exempt from the cut, so an orbital the reference had cut came
back, on a satellite root or with a lost branch at the walk's next step.

- `FrozenConventions.rebuild` carries the reference's cut slots (`cut`), and
  those of the references before it, which its own set may not have held;
- the refrozen reference moves a carried slot outside again, one way, a slot
  the floor holds included, with the reason;
- conventions frozen without a cut keep the record they had.
"""
import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.qp_set import QuasiparticleSet


class _Chain:
    def __init__(self, nocc=20):
        self.qp_low_weight_outside = True
        self.qp_select = None
        self.nocc = nocc
        self.outside_scissor = 'curve'


def test_a_rebuild_carries_the_reference_cut():
    c = FrozenConventions(qp_set=np.asarray([18, 19, 21]), nocc=20)
    c.qp_low_weight = {22: {'z': 0.02, 'reason': 'weight'}}
    assert c.rebuild(None, None)['cut'] == (22,)
    assert FrozenConventions(qp_set=np.asarray([18])).rebuild(
        None, None)['cut'] == ()


def test_the_record_keeps_its_shape_without_a_cut():
    assert 'qp_cut_before' not in FrozenConventions().to_record()
    c = FrozenConventions()
    c.set_up(qp_cut_before=(22,))
    assert c.to_record()['qp_cut_before'] == (22,)


def test_the_refrozen_reference_moves_a_held_cut_orbital_out():
    members = [18, 19, 21, 22]
    # the floor holds 22, which the surface refrozen from had cut
    c = FrozenConventions(qp_set=np.asarray(members), nocc=20,
                          qp_floor=(18, 19, 21, 22), qp_cut_before=(22,))
    chain = _Chain()
    chain.conventions = c
    chain.resolved = c.live()
    qp = QuasiparticleSet(chain)
    eps = np.linspace(-1.0, 1.0, 40)
    # every root a quasiparticle here: only the carried cut moves 22 out
    route_out = {'routes': {p: 'sop' for p in members},
                 'roots': {p: float(eps[p]) for p in members},
                 'weights': {p: 0.93 for p in members}}
    raised = []
    with collecting(raised), pytest.warns(RuntimeWarning):
        assert qp.demote_low_weight(route_out, eps)
    assert [int(p) for p in c.qp_set] == [18, 19, 21]
    assert 'refrozen from moved it outside' in c.qp_low_weight[22]['reason']
    assert [f['flag'] for f in raised] == ['qp_low_weight_outside']
    # and the next rebuild carries it on
    assert c.rebuild(None, None)['cut'] == (22,)


def test_the_cut_outlives_a_surface_that_did_not_hold_the_orbital():
    """The surface refrozen from one that cut 22 leaves it out of its window,
    so its own reference cuts nothing; its walk mixes 21 with 22, and the
    next rebuild absorbs 22 with the cut still on it."""
    members = [18, 19, 21]
    c = FrozenConventions(qp_set=np.asarray(members), nocc=20,
                          qp_cut_before=(22,))
    chain = _Chain()
    chain.conventions = c
    chain.resolved = c.live()
    eps = np.linspace(-1.0, 1.0, 40)
    route_out = {'routes': {p: 'sop' for p in members},
                 'roots': {p: float(eps[p]) for p in members},
                 'weights': {p: 0.93 for p in members}}
    assert not QuasiparticleSet(chain).demote_low_weight(route_out, eps)
    assert c.absorb([((21,), (22,))])
    carried = c.rebuild(None, None)
    assert (21, 22) in carried['absorbed']
    assert carried['cut'] == (22,)


def test_a_cut_orbital_the_set_kept_is_not_carried_as_cut():
    """A frontier orbital stays in the set whatever was cut before
    (`frontier_kept`); the next rebuild does not send it out."""
    c = FrozenConventions(qp_set=np.asarray([18, 19, 20]), nocc=20,
                          qp_cut_before=(20, 22))
    # before the reference solve nothing is kept or cut yet
    assert c.rebuild(None, None)['cut'] == (20, 22)
    c.qp_low_weight = {}
    assert c.rebuild(None, None)['cut'] == (22,)
