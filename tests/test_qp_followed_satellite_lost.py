"""A followed branch that goes on on a satellite, with no quasiparticle root
anywhere, is lost as a branch that has gone is.

Acetylene's Delta_u BHLYP walk (full BSE, def2-TZVPP, ISDF) followed slot 14
on a root of Z 0.011 that was also the root of largest weight: the orbital
had no quasiparticle there, but its branch continued, so the lost-branch rule
(`QuasiparticleSet._log_qp_branches`, branch gone) never fired. 1.4e-3 A away
the quasiparticle (Z 0.99) was back, the switch took it, and the walk energy
jumped 1.1 mHa; slot 13 rode a Z 0.010 satellite at both geometries.

Planted branches, one orbital each, on the admitted set [18, 19, 21, 22]
(nocc 20):
  - followed, Z at or below qp.sop_refit_z_min (0.1) and the largest weight
    no more: logged `lost` and `stranded`, flagged 'qp_branch_lost_to_curve',
    no 'qp_branch_flipped';
  - the same on a set that is no admitted one, or on a frontier orbital,
    which cannot move out: refused as a lost model (`QuasiparticleModelLost`,
    'qp_model_lost'), and so is a satellite followed beside a root that is
    no quasiparticle either (Z 0.30): the walk fits the model afresh;
  - followed on a quasiparticle (Z 0.93), on a weak quasiparticle above the
    bar (acetylene's deep orbital 3 at Z 0.427, after a refreeze), or on a
    weak root while another root carries more than the bar: nothing is lost;
  - an orbital the set holds for a convention (`held_slots`: absorbed,
    qp_floor, group-promoted) is lost too, and the refreeze takes it out of
    its group (acetylene's 13 and 14 were in the absorbed group [7..20]);
  - a root kept with Z outside (0, 1] is no satellite: not lost.
What breaks: dropping the stranded case (the satellite is walked on, silently),
taking the low-weight cut's bar 0.5 (a weak quasiparticle is lost), or losing
a frontier orbital, or keeping a held one.
"""
import warnings

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.step_failed import QuasiparticleModelLost
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.qp_set import QuasiparticleSet
from tests.test_qp_branch_lost_to_curve import _Chain, _View

SLOT = 21
MEMBERS = (18, 19, 21, 22)


def _logged(z, largest, chain=None, flipped=False):
    """(qp_branch_log, flags) of one followed branch of slot 21 whose root
    has pole strength z and whose root of largest weight is `largest`."""
    chain = chain or _Chain()
    if not hasattr(chain, 'conventions'):
        chain.conventions = _Held(None, SLOT)
    qp = QuasiparticleSet(chain)
    branch = {'followed': True, 'flipped': flipped, 'switched': None,
              'largest': largest}
    route_out = {'branches': {SLOT: branch}, 'roots': {SLOT: 0.68},
                 'weights': {SLOT: z}}
    raised = []
    with collecting(raised), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qp._log_qp_branches(_View(MEMBERS), route_out,
                            np.linspace(-1.0, 1.0, 40))
    return getattr(chain, 'qp_branch_log', []), [f['flag'] for f in raised]


@pytest.mark.parametrize('z, largest', [(0.0108, (0.68, 0.0108)),
                                        (0.0108, None),
                                        (0.0100, (0.25, 0.04))])
def test_a_followed_satellite_with_no_quasiparticle_is_lost(z, largest):
    log, names = _logged(z, largest, flipped=largest is not None
                         and largest[0] != 0.68)
    assert names == ['qp_branch_lost_to_curve']
    (entry,) = log
    assert entry['lost'] and entry['stranded'] and entry['followed']
    assert entry['orbital'] == SLOT and not entry['quasiparticle']


@pytest.mark.parametrize('chain, why', [
    (_Chain(admitted=False), 'no admitted set'),
    (_Chain(nocc=SLOT + 1), 'frontier')])
def test_a_followed_satellite_the_set_cannot_move_out_is_refused(chain, why):
    with pytest.raises(QuasiparticleModelLost):
        _logged(0.0108, (0.68, 0.0108), chain)
    (entry,) = chain.qp_branch_log
    assert 'lost' not in entry and why in entry['lost_kept'] and entry['model_lost']


@pytest.mark.parametrize('z, largest, flipped', [
    (0.93, (0.68, 0.93), False),
    (0.30, (0.31, 0.62), True),
    (0.427, (0.68, 0.427), False),
    (0.0108, (0.31, 0.99), True),
    (1.026, (0.68, 1.026), False)])
def test_a_branch_with_a_quasiparticle_somewhere_is_not_lost(z, largest,
                                                             flipped):
    log, names = _logged(z, largest, flipped=flipped)
    assert not any(e.get('lost') for e in log)
    assert 'qp_branch_lost_to_curve' not in names


def test_a_satellite_beside_a_weak_root_is_a_lost_model():
    # the root of largest weight (Z 0.30) is no quasiparticle either
    with pytest.raises(QuasiparticleModelLost):
        _logged(0.0108, (0.25, 0.30), flipped=True)


class _Held:
    """Conventions holding `slot`: absorbed into a group, carried as a floor,
    or promoted into a group."""

    def __init__(self, kind, slot):
        self.absorbed = ((slot, slot + 1),) if kind == 'absorbed' else ()
        self.qp_floor = (slot,) if kind == 'qp_floor' else ()
        self.group_promoted = {slot: (slot, slot + 1)} if kind == 'promoted' else {}


@pytest.mark.parametrize('kind', ['absorbed', 'qp_floor', 'promoted'])
def test_a_held_orbital_on_a_satellite_is_lost_too(kind):
    """A held orbital (acetylene's slots 13 and 14 in the absorbed group
    [7..20]) with no root above the bar has no quasiparticle left: lost, as
    a branch that has gone is."""
    chain = _Chain()
    chain.conventions = _Held(kind, SLOT)
    log, names = _logged(0.0108, (0.68, 0.0108), chain)
    (entry,) = log
    assert entry['lost'] and entry['stranded']
    assert names == ['qp_branch_lost_to_curve']


def test_the_refreeze_takes_a_lost_held_orbital_out_of_its_group():
    """The refrozen reference's low-weight cut skips held orbitals, but a
    lost one leaves whatever holds it."""
    members = [18, 19, 21, 22]
    c = FrozenConventions(qp_set=np.asarray(members), nocc=20)
    c.absorbed = ((21, 22),)
    c.lose_qp_branch([SLOT])
    chain = _Chain()
    chain.conventions = c
    chain.resolved = c.live()
    eps = np.linspace(-1.0, 1.0, 40)
    route_out = {'routes': {p: 'sop' for p in members},
                 'roots': {p: float(eps[p]) for p in members},
                 'weights': {p: 0.93 for p in members}}
    raised = []
    with collecting(raised), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert QuasiparticleSet(chain).demote_low_weight(route_out, eps)
    assert SLOT not in [int(p) for p in c.qp_set]
    assert 'lost on a walk' in c.qp_low_weight[SLOT]['reason']
