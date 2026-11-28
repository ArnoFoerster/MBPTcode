"""A composed surface (E_0^dRPA + Omega, `RPABSESurface`) answers what a walk
asks about the state it follows with its excited half's answers (B122c):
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
"""
import numpy as np
import pytest

from src.Base.numerical_flags import flag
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
