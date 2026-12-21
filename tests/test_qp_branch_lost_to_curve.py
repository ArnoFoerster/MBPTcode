"""A followed quasiparticle branch lost with no quasiparticle left moves the
orbital outside the set at the walk's last accepted geometry, one way, instead
of walking on a satellite.

The data (`data/thiophosgene_lost_branch.npz`) are one orbital's pole model
on a walk: thiophosgene's S3, BHLYP TDA, def2-TZVPP, ISDF, an anchored walk,
the orbital's pole sum (weights, poles, bare level) at two geometries one
step apart. The followed root, a quasiparticle (Z 0.93) between two poles of
negative weight, has no root left at the second: the upper pole (weight
-6.5e-7) moved to 1.6 mHa from it, and the two roots of the interval
annihilated. The root of largest weight left is a satellite, Z 0.0086, 5 eV
above. Before, the walk went on on that satellite.

- the followed branch is gone and no root is a quasiparticle there; without
  the pole that annihilated it the quasiparticle is back (the cause);
- such a branch is logged `lost` and flagged 'qp_branch_lost_to_curve', no
  'qp_branch_flipped'; a frontier orbital, or an orbital of a set that is no
  admitted one, cannot move out, and its satellite (Z at or below
  qp.sop_refit_z_min) is refused as a lost model (`QuasiparticleModelLost`,
  'qp_model_lost') instead of kept;
- the conventions record the lost slots once and leave them out of the
  record while none is lost;
- a walk's trial geometry raises `QPBranchLost` where the surface records a
  loss, and its first evaluation does not; the refreeze is the surface's;
- the low-weight cut at the refrozen reference takes a lost orbital whatever
  its root there, with the reason.
"""
import pathlib

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.step_failed import QuasiparticleModelLost
from src.Base.numerics.constants import QP_WINDOW_Z_MIN
from src.Solvers.qp_equation import solve_qp_equation_poles
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.qp_set import QuasiparticleSet
from src.properties import optimize
from src.properties.optimize import (QPBranchLost, convention_refreeze,
                                     walk_evaluate)

DATA = pathlib.Path(__file__).resolve().parent / 'data' / 'thiophosgene_lost_branch.npz'
#: the internal indices of the two negative-weight poles that bound the
#: followed root, and the slot the walk followed
BRACKET = (251, 252)
SLOT = 32


@pytest.fixture(scope='module')
def case():
    with np.load(DATA) as z:
        return {k: z[k] for k in z.files}


def _branch(case):
    """(w, Z, branch dict) of the followed root at the second geometry."""
    out = {}
    w, z = solve_qp_equation_poles(case['num'], case['pol'], float(case['a']),
                                   follow=(float(case['w_followed']), BRACKET),
                                   out=out)
    return w, z, out


def test_a_negative_pole_annihilates_the_followed_quasiparticle(case):
    out = {}
    w, z = solve_qp_equation_poles(
        case['num_before'], case['pol_before'], float(case['a_before']),
        follow=(float(case['w_followed']), BRACKET), out=out)
    assert out['followed'] and z > 0.9
    w, z, out = _branch(case)
    assert not out['followed'] and out['flipped']
    assert z <= QP_WINDOW_Z_MIN and out['largest'][1] <= QP_WINDOW_Z_MIN
    keep = np.arange(case['num'].size) != BRACKET[1]
    assert case['num'][BRACKET[1]] < 0.0
    got = {}
    w0, z0 = solve_qp_equation_poles(case['num'][keep], case['pol'][keep],
                                     float(case['a']), out=got)
    assert z0 > 0.9 and abs(w0 - float(case['w_followed'])) < 2e-3


class _View:
    geometry = 'trial-geometry-hash'

    def __init__(self, qp_set):
        self.qp_set = np.asarray(qp_set, int)

    @staticmethod
    def slot(p):
        return int(p)


class _Chain:
    def __init__(self, admitted=True, nocc=20):
        self.qp_low_weight_outside = admitted
        self.qp_select = None
        self.nocc = nocc
        self.outside_scissor = 'curve'


def _logged(case, chain, members=(30, 31, SLOT)):
    w, z, branch = _branch(case)
    qp = QuasiparticleSet(chain)
    route_out = {'branches': {SLOT: branch}, 'roots': {SLOT: w},
                 'weights': {SLOT: z}}
    eps = np.linspace(-1.0, 1.0, 40)
    raised = []
    with collecting(raised), pytest.warns(RuntimeWarning):
        qp._log_qp_branches(_View(members), route_out, eps)
    return chain.qp_branch_log, [f['flag'] for f in raised]


def test_a_lost_branch_is_logged_lost_and_flagged(case):
    log, names = _logged(case, _Chain())
    assert names == ['qp_branch_lost_to_curve']
    (entry,) = log
    assert entry['lost'] and entry['orbital'] == SLOT
    assert not entry['quasiparticle'] and not entry['followed']


@pytest.mark.parametrize('chain, why', [
    (_Chain(admitted=False), 'no admitted set'),
    (_Chain(nocc=SLOT + 1), 'frontier')])
def test_a_lost_branch_the_set_cannot_move_out_is_refused(case, chain, why):
    with pytest.raises(QuasiparticleModelLost):
        _logged(case, chain)
    (entry,) = chain.qp_branch_log
    assert 'lost' not in entry and why in entry['lost_kept'] and entry['model_lost']


def test_the_conventions_record_a_loss_once():
    c = FrozenConventions()
    assert 'qp_lost' not in c.to_record()
    assert c.lose_qp_branch([SLOT, 7]) == [7, SLOT]
    assert c.lose_qp_branch([SLOT]) == []
    assert c.qp_lost == (7, SLOT)
    assert c.to_record()['qp_lost'] == (7, SLOT)


class _Surface:
    """Flags a lost branch at every evaluation; records it when asked."""

    def __init__(self):
        self.refrozen = []

    def evaluate(self, mol):
        optimize.flag('qp_branch_lost_to_curve', 'lost here', RuntimeWarning)
        return np.zeros((1, 3)), -1.0, {}

    def lose_qp_branches(self, mol):
        return [{'orbital': SLOT, 'root': 0.37, 'z': 0.0086}]

    def refreeze(self, mol):
        self.refrozen.append(mol)
        return 'refrozen'


def test_a_walk_refreezes_at_a_lost_branch(monkeypatch):
    surface = _Surface()
    monkeypatch.setattr(optimize, 'evaluate', lambda s, m: s.evaluate(m))
    with pytest.warns(RuntimeWarning), pytest.raises(QPBranchLost) as got:
        walk_evaluate(surface, 'trial')
    assert got.value.lost[0]['orbital'] == SLOT
    assert convention_refreeze(surface, 'accepted', got.value) == 'refrozen'
    assert surface.refrozen == ['accepted']
    event = optimize.convention_event(3, got.value, 0.1, -1.0, -1.0)
    assert event['qp_lost'] == [{'orbital': SLOT, 'root': 0.37, 'z': 0.0086}]
    # the walk's first evaluation has nothing to go back to: it stands
    with pytest.warns(RuntimeWarning):
        g, e, d = walk_evaluate(surface, 'start', trial=False)
    assert e == -1.0


def test_the_refrozen_reference_moves_a_lost_orbital_out():
    members = [18, 19, 21, 22]
    c = FrozenConventions(qp_set=np.asarray(members), nocc=20)
    c.lose_qp_branch([22])
    chain = _Chain()
    chain.conventions = c
    chain.resolved = c.live()
    qp = QuasiparticleSet(chain)
    eps = np.linspace(-1.0, 1.0, 40)
    route_out = {'routes': {p: 'sop' for p in members},
                 'roots': {p: float(eps[p]) for p in members},
                 'weights': {p: 0.93 for p in members}}
    raised = []
    with collecting(raised), pytest.warns(RuntimeWarning):
        assert qp.demote_low_weight(route_out, eps)
    assert [int(p) for p in c.qp_set] == [18, 19, 21]
    assert 'lost on a walk' in c.qp_low_weight[22]['reason']
    assert [f['flag'] for f in raised] == ['qp_low_weight_outside']


def test_a_rebuild_carries_the_lost_slots():
    c = FrozenConventions(qp_set=np.asarray([18, 19, 22]), nocc=20)
    c.lose_qp_branch([22])
    assert c.rebuild(None, None)['lost'] == (22,)
    assert FrozenConventions(qp_set=np.asarray([18])).rebuild(None, None)['lost'] == ()
