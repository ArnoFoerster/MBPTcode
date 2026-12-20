"""A composed surface (E_0^dRPA + Omega, `RPABSESurface`) answers what a walk
asks about the state it follows with its excited half's answers:
the quasiparticle branches switched or lost at a trial, the flags at a
converged or non-finite geometry and the root-following record. Before, it
answered the base class's [] and a walk on the dRPA ground state kept a
trial on a demoted quasiparticle group (acetylene S1, def2-TZVPP: 37
demotions, no refusal, the walk stalled).

  1. each member reaches the excited half (`protocol_member`).
  2. `optimize.walk_evaluate` at a trial whose evaluation demotes a
     quasiparticle group raises QPBranchLost on the composed surface, and a
     root switch raises QPRootSwitched, as on the excited half alone.
  3. at the geometry the surface was rebuilt at (`walk_evaluate`, stood), a
     switch the excited half made to a quasiparticle stands on the composed
     surface, as on the half alone, and is recorded; before, the composed
     surface named no switch there and the walk ended.
  4. a refreeze keeps the state the walk followed: the rebuilt excited half
     takes the root it followed at the new geometry (`followed_root`, its
     index there, which can differ from the one it started on) and the
     rebuilt surface takes that half's state and spin. Before, the old
     surface's state was passed beside it and refused (ozone T1 followed on
     root 2, whose index at the minimum was 0: the walk converged and its
     refreeze raised).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.Base.numerical_flags import flag
from src.gradients.gwbse import rpa_bse_surface
from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
from src.gradients.surface import protocol_member
from src.properties import optimize
from src.properties.optimize import QPBranchLost, QPRootSwitched


class Half:
    """An excited half that recorded one event of each kind."""
    state = 0
    follow_log = [{'index': 0}]
    follow_coords = [np.zeros((2, 3))]

    def pin_qp_switches(self, mol):
        return [{'orbital': 7, 'switched': True}]

    def lose_qp_branches(self, mol):
        return [{'orbital': 16, 'lost': True}]

    def qp_switches_at(self, mol):
        return [{'orbital': 7, 'left_root': -0.47, 'left_z': 0.0072,
                 'root': -0.48, 'z': 0.85, 'jump_meV': -12.0,
                 'surface': 'excited'}]

    def confirm(self, mol):
        return [{'flag': 'fold_root_crossed', 'message': 'x'}]

    def flags_at(self, mol):
        return ['qp_group_unconverged_demoted']


def composed():
    surface = object.__new__(RPABSESurface)
    surface.excited = Half()
    return surface


def test_the_walk_members_are_the_excited_halfs():
    surface, half = composed(), Half()
    for name in ('pin_qp_switches', 'lose_qp_branches', 'qp_switches_at',
                 'confirm', 'flags_at'):
        assert protocol_member(surface, name)(None) == getattr(half, name)(None), name
    assert protocol_member(surface, 'follow_log') == half.follow_log
    assert protocol_member(surface, 'follow_coords') == half.follow_coords


@pytest.mark.parametrize('name,raised', [
    ('qp_group_unconverged_demoted', QPBranchLost),
    ('qp_root_switched', QPRootSwitched)])
def test_a_trial_event_is_refused_on_the_composed_surface(monkeypatch, name, raised):
    def evaluate(surface, mol):
        flag(name, 'an event of the evaluation at this trial', RuntimeWarning)
        return np.zeros((2, 3)), -1.0, {}
    monkeypatch.setattr(optimize, 'evaluate', evaluate)
    with pytest.warns(RuntimeWarning), pytest.raises(raised):
        optimize.walk_evaluate(composed(), object(), trial=True)


def test_a_switch_at_the_rebuilt_geometry_stands_on_the_composed_surface(monkeypatch):
    def evaluate(surface, mol):
        flag('qp_root_switched', 'a switch in the rebuilt evaluation',
             RuntimeWarning)
        return np.zeros((2, 3)), -1.0, {}
    monkeypatch.setattr(optimize, 'evaluate', evaluate)
    stood = []
    with pytest.warns(RuntimeWarning):
        g, e, d = optimize.walk_evaluate(composed(), object(), trial=True,
                                         stood=stood)
    assert e == -1.0
    assert stood == Half().qp_switches_at(None)


class Refrozen:
    """A half as `refreeze` returns it: on the root it followed at `mol`."""

    def __init__(self, state, spin, factorization=None):
        self.state, self.spin, self.factorization = state, spin, factorization


class Ground(Refrozen):
    def __init__(self):
        super().__init__(None, None, SimpleNamespace(rebuilt_at=lambda mol: 'new'))
        self.mf0 = 'mf at mol'

    def mean_field(self, mol, mf=None):
        return mol, 'walked mf'

    def refreeze(self, mol, factorization=None, mf=None, qp_floor=None):
        out = Refrozen(None, None, factorization)
        out.mf0 = 'mf at mol'
        return out


class Excited(Refrozen):
    """An excited half on root 2 whose followed root at the new geometry has
    index `there`."""

    def __init__(self, there, spin='triplet'):
        super().__init__(2, spin)
        self.there = there

    def refreeze(self, mol, factorization=None, mf=None, walked=None,
                 qp_floor=None):
        assert (factorization, mf, walked) == ('new', 'mf at mol', 'walked mf')
        return Refrozen(self.there, self.spin, factorization)


@pytest.mark.parametrize('there', [2, 0])
def test_a_refreeze_keeps_the_followed_state(monkeypatch, there):
    monkeypatch.setattr(rpa_bse_surface, '_halves',
                        lambda mol, scf, mf, env, num, ground, excited, fac:
                        (None, fac, ground))
    monkeypatch.setattr(rpa_bse_surface, 'require_one_numerics',
                        lambda ground, excited: None)
    surface = object.__new__(RPABSESurface)
    surface.mol0, surface._scf = 'mol0', None
    surface.ground, surface.excited = Ground(), Excited(there)
    assert (surface.state, surface.spin) == (2, 'triplet')
    out = surface.refreeze('mol')
    assert out.excited.factorization == out.ground.factorization == 'new'
    assert (out.state, out.spin) == (there, 'triplet')
