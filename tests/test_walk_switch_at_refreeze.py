"""A quasiparticle switch made by a rebuilt surface at the geometry it was
rebuilt at stands there (`properties.optimize.walk_evaluate`, stood;
`refreeze_walk`).

WHAT BREAKS IF THIS FAILS. A walk refreezes at its last accepted geometry
and evaluates the rebuilt surface there. Under scheme B that evaluation is a
solvation loop at fixed nuclei. A branch frozen in its first cycle's charges
can become a satellite by a later cycle. The solve then keeps the
quasiparticle beside it (the named flag 'qp_root_switched'). Taking this as a refused trial
(pinning the branch, raising `QPRootSwitched`, and ending the walk in
`refreeze_walk` as a refreeze that does not evaluate) would stop a
TPA-Ph2CN toluene T1 walk after 2 cycles: slot 78 went from Z 0.0072 to the quasiparticle at
Z 0.8523, moving by -76.8 meV. There is no accepted geometry to go back to,
so the switch now stands there, as at a walk's first geometry:

(a) only where every new root is a quasiparticle (`quasiparticle_weight`);
    otherwise the refreeze ends the walk as before;
(b) a branch lost there (`QPBranchLost`) no longer ends it: the
    orbital leaves the set at that geometry and the surface is rebuilt and
    evaluated again inside the same event, listed as `qp_lost_at_refreeze`
    and flagged 'qp_branch_lost_at_refreeze'. The production case: a switch pinned
    at a trial (thiocarbonylchlorofluoride A1, slot 19, Z 0.07 -> 0.70,
    -335 meV) whose new root is no quasiparticle back at the accepted
    geometry (largest weight 0.21) ended the walk after 20 cycles before
    the fix;
(c) the event records each switch (slot, roots and Z before and after, the
    move) as `qp_switches_at_refreeze`, flagged
    'qp_root_switched_at_refreeze';
(d) a switch at an ordinary trial step is refused as before.

The surface is the harmonic spring of `test_walk_qp_root_switch`. Its first
trial past the seam loses a branch (the refreeze's cause in the runs). The
surface rebuilt at the accepted geometry switches slot 78 in its own
evaluation there, until the walk commits that geometry.

Run: python -m pytest -q tests/test_walk_switch_at_refreeze.py
"""
import warnings

import numpy as np
import pytest

from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import HARTREE_TO_MEV, REFREEZE_TOL_MEV
from src.properties.optimize import QPRootSwitched, walk_evaluate
from tests.test_geometric_step_failed_retry import distances
from tests.test_walk_qp_root_switch import SwitchingSpring, run, surface, water  # noqa: F401
from tests.chain_standin import chain_standin

#: The runs' switch: slot 78, a satellite left for the quasiparticle
SWITCH = {'orbital': 78, 'left_root': -0.4797753953, 'left_z': 0.0072,
          'root': -0.4825985372, 'jump_meV': -76.8,
          'surface': {'spin': 'triplet', 'state': 0, 'tda': True}}


class RebuiltSwitches(SwitchingSpring):
    """The spring; the first trial past the seam loses orbital 7's branch.
    The surface rebuilt at the accepted geometry switches slot 78 there, to
    a root of weight `z`, while that geometry is not committed; or, with
    `lost_again`, loses a branch there. Its energy is the spring plus `step`
    from the rebuild on."""

    def __init__(self, *a, z=0.8523, lost_again=False, **kw):
        super().__init__(*a, **kw)
        self.z, self.lost_again = z, lost_again
        self.rebuilt_at, self.committed, self.lost = None, False, False
        self.lost_there, self.refreezes = False, 0

    def at_rebuild(self, mol):
        return (self.rebuilt_at is not None and not self.committed
                and np.allclose(mol.atom_coords(), self.rebuilt_at))

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        coords = mol.atom_coords()
        r = distances(coords)
        i, j = np.triu_indices(len(coords), 1)
        pull = ((r - self.target) / r)[:, None] * (coords[i] - coords[j])
        grad = np.zeros_like(coords)
        np.add.at(grad, i, pull)
        np.add.at(grad, j, -pull)
        e, d = 0.5 * float(((r - self.target) ** 2).sum()), {}
        if self.rebuilt_at is not None:
            e += self.step
        if self.rebuilt_at is None and self.far(mol):
            flag('qp_branch_lost_to_curve', 'quasiparticle 7: branch gone',
                 RuntimeWarning)
        if self.at_rebuild(mol):
            if self.lost_again and not self.lost_there:
                flag('qp_branch_lost_to_curve', 'quasiparticle 9: branch '
                     'gone at the rebuild', RuntimeWarning)
            elif not self.lost_again:
                flag('qp_root_switched', 'quasiparticle 78 switched in the '
                     'loop', RuntimeWarning)
        return grad, e, d

    def far(self, mol):
        return distances(mol.atom_coords())[0] < self.seam

    def lose_qp_branches(self, mol):
        if self.rebuilt_at is None and self.far(mol) and not self.lost:
            self.lost = True
            return [{'orbital': 7, 'root': -1.0, 'z': 0.05}]
        if self.lost_again and self.at_rebuild(mol) and not self.lost_there:
            # recorded once: the orbital is outside the set from here on
            self.lost_there = True
            return [{'orbital': 9, 'root': -2.0, 'z': 0.04}]
        return []

    def qp_switches_at(self, mol):
        if self.at_rebuild(mol) and not self.lost_again:
            return [dict(SWITCH, z=self.z)]
        return []

    def pin_qp_switches(self, mol):
        # the refusing path: the branch is pinned, and the walk refuses
        if self.at_rebuild(mol) and not self.lost_again and not self.pinned:
            self.pinned, self.pins = True, self.pins + 1
            return [dict(SWITCH, z=self.z)]
        return []

    def refreeze(self, mol, mf=None):
        self.rebuilt_at = np.array(mol.atom_coords(), float)
        self.refreezes += 1
        return self

    def commit(self, mol):
        if self.rebuilt_at is not None:
            self.committed = True


def rebuilt(water, **kw):
    s = surface(water, 0.1 * REFREEZE_TOL_MEV)
    out = RebuiltSwitches(s.mol0, s.target, s.seam, s.step, **kw)
    return out


def walk(walker, s, water, tmp_path):
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mol, info = run(walker, s, water[0], tmp_path)
    return mol, info, flags


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_quasiparticle_switch_stands_at_the_refreeze(water, walker,
                                                       tmp_path):
    """(a) and (c): the refreeze is kept, the walk converges, and the event
    and the flag carry the switch."""
    s = rebuilt(water)
    mol, info, flags = walk(walker, s, water, tmp_path)
    assert info['converged'], info['status']
    assert s.pins == 0
    events = info['convention_refreezes']
    assert len(events) == 1 and events[0]['refrozen']
    assert events[0]['status'].startswith('QPBranchLost: ')
    stood = events[0]['qp_switches_at_refreeze']
    assert stood == [{k: dict(SWITCH, z=0.8523)[k] for k in
                      ('orbital', 'left_root', 'left_z', 'root', 'z',
                       'jump_meV', 'surface')}]
    texts = [f['message'] for f in flags
             if f['flag'] == 'qp_root_switched_at_refreeze']
    assert texts and 'slot 78' in texts[0] and '-76.8 meV' in texts[0]
    assert 'Z 0.0072' in texts[0] and 'Z 0.8523' in texts[0]
    assert abs(info['energy'] - s.step) < 1e-6


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_new_root_that_is_no_quasiparticle_ends_the_walk(water, walker,
                                                          tmp_path):
    """(a): a switch to a root of Z 0.3 at the refreeze is refused as
    before, and the walk ends as a refreeze that does not evaluate."""
    s = rebuilt(water, z=0.3)
    _, info, flags = walk(walker, s, water, tmp_path)
    assert not info['converged']
    assert 'convention refreeze failed' in info['status']
    assert 'QPRootSwitched' in info['status']
    assert not any(f['flag'] == 'qp_root_switched_at_refreeze'
                   for f in flags)


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_branch_lost_at_the_refreeze_chains_into_its_refreeze(
        water, walker, tmp_path):
    """(b): a branch lost at the geometry the surface was rebuilt at is
    answered inside the same event: rebuilt once more with orbital 9
    outside, evaluated there, and the walk converges on one event."""
    s = rebuilt(water, lost_again=True)
    _, info, flags = walk(walker, s, water, tmp_path)
    assert info['converged'], info['status']
    assert s.refreezes == 2
    events = info['convention_refreezes']
    assert len(events) == 1 and events[0]['refrozen']
    assert events[0]['status'].startswith('QPBranchLost: ')
    assert events[0]['qp_lost'] == [{'orbital': 7, 'root': -1.0, 'z': 0.05}]
    assert events[0]['qp_lost_at_refreeze'] == [
        {'orbital': 9, 'root': -2.0, 'z': 0.04}]
    texts = [f['message'] for f in flags
             if f['flag'] == 'qp_branch_lost_at_refreeze']
    assert len(texts) == 1 and '[9]' in texts[0]
    assert abs(info['energy'] - s.step) < 1e-6


class PinnedSatellite(SwitchingSpring):
    """The spring of `test_walk_qp_root_switch`: the first trial past the
    seam switches orbital 5 and is refused, its branch pinned. Back at the
    accepted geometry the pinned root is no quasiparticle: the evaluation
    there loses the branch, until a refreeze moves orbital 5 outside the
    set. The thiocarbonylchlorofluoride walk's path."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.outside, self.recorded, self.refreezes = False, False, 0

    def total_gradient(self, mol=None, mf=None):
        grad, e, d = super().total_gradient(mol)
        mol = self.mol0 if mol is None else mol
        if self.pinned and not self.outside and not self.far(mol):
            flag('qp_branch_lost_to_curve', 'quasiparticle 5: the pinned '
                 'root is no quasiparticle here', RuntimeWarning)
        return grad, e, d

    def lose_qp_branches(self, mol):
        if self.pinned and not self.outside and not self.far(mol) \
                and not self.recorded:
            self.recorded = True
            return [{'orbital': 5, 'root': -0.41, 'z': 0.21}]
        return []

    def refreeze(self, mol, mf=None):
        assert self.recorded, 'only the branch lost refreezes'
        self.outside, self.refreezes = True, self.refreezes + 1
        return self


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_pinned_switch_with_no_quasiparticle_back_chains(water, walker,
                                                           tmp_path):
    """(b), the production path: a switch pinned at the trial whose root is no
    quasiparticle at the accepted geometry chains into the branch-lost
    refreeze there, and the walk converges on that one event."""
    base = surface(water, 0.1 * REFREEZE_TOL_MEV)
    s = PinnedSatellite(base.mol0, base.target, base.seam, base.step)
    _, info, flags = walk(walker, s, water, tmp_path)
    assert info['converged'], info['status']
    assert s.pins == 1 and s.refreezes == 1
    events = info['convention_refreezes']
    assert len(events) == 1 and events[0]['refrozen']
    assert events[0]['status'].startswith('QPRootSwitched: ')
    assert events[0]['qp_switches'][0]['orbital'] == 5
    assert events[0]['qp_lost_at_refreeze'] == [
        {'orbital': 5, 'root': -0.41, 'z': 0.21}]
    assert any(f['flag'] == 'qp_branch_lost_at_refreeze' for f in flags)
    assert abs(info['energy'] - s.step) < 1e-6


def test_a_switch_at_an_ordinary_trial_is_refused(water):
    """(d): at an ordinary trial geometry (no `stood`), a switch is pinned
    and refused, as before; given `stood`, the same switch to a
    quasiparticle stands and is listed."""
    s = surface(water, 30.0)
    far = water[0].copy()
    far.set_geom_(water[1], unit='Bohr')
    far.build(False, False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(QPRootSwitched):
            walk_evaluate(s, far)
        assert s.pins == 1

    class Named(SwitchingSpring):
        def qp_switches_at(self, mol):
            return [dict(SWITCH, z=0.93)] if self.far(mol) else []
    named = Named(s.mol0, s.target, s.seam, s.step)
    stood = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, e, _ = walk_evaluate(named, far, stood=stood)
    assert named.pins == 0 and stood[0]['orbital'] == 78
    assert e == pytest.approx(named.step + 0.5 * float(
        ((distances(far.atom_coords()) - named.target) ** 2).sum()))


def test_the_switches_are_read_without_pinning(water):
    """`qp_switches_at` through the real layers (chain, model, solvated
    surface, the default): the entries of the geometry read, nothing pinned,
    no evaluation dropped."""
    from types import SimpleNamespace
    from src.gradients.evaluation import geometry_hash
    from src.gradients.gwbse.state_model import GWBSEState
    from src.gradients.solvated_surface import SolvatedSurface
    from src.gradients.surface import protocol_member
    mol = water[0]
    here = geometry_hash(mol)
    chain = chain_standin(
        qp_branch_log=[dict(SWITCH, z=0.85, switched=True, geometry=here),
                       dict(SWITCH, z=0.9, switched=True, geometry='x'),
                       {'lost': True, 'geometry': here, 'orbital': 7}],
        evaluations={'held': 1})
    got = chain.qp_switches_at(mol)
    assert [e['z'] for e in got] == [0.85] and chain.evaluations == {'held': 1}
    model = GWBSEState.__new__(GWBSEState)
    model.chain = chain
    assert model.qp_switches_at(mol) == got
    model.chain = None
    assert model.qp_switches_at(mol) == []
    model.chain = chain
    solvated = SolvatedSurface.__new__(SolvatedSurface)
    solvated.last = {'state': model}
    assert solvated.qp_switches_at(mol) == got and solvated.last is not None
    solvated.last = None
    assert solvated.qp_switches_at(mol) == []
    assert protocol_member(SimpleNamespace(), 'qp_switches_at')(mol) == []
