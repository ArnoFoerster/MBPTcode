"""Along a walk the quasiparticle root is followed, not re-decided.

The equation is
solved in full at every geometry; the largest Z selects the root at the
reference, and every later geometry keeps the root continuing the one the
previous geometry kept (`Solvers.qp_equation.find_qp_root(follow=)`): for a
pole sum the root between the same two LABELLED poles, for a sampled
self-energy the root of the scan nearest the previous one. While no root is a
quasiparticle the followed one is kept where the largest weight has moved,
and the caller is told (`QPRoot.flipped`). Once the followed root is no
quasiparticle (Z at or below QP_WINDOW_Z_MIN) and another root is, the
quasiparticle has passed to that root through the avoided crossing: it is
kept and followed from there (`QPRoot.switched`), once. Nothing is refused.
Re-deciding by weight at every step jumps branches where the two branches
share the weight, back and forth as they do.

The model: Sigma = 0.05/(w + 2) + 1e-3/(w - s), a satellite pole s walked
down through the level a = 0 in steps of 2 mHa, standing in for a geometry
coordinate. The quasiparticle branch passes it by an avoided crossing (gap
about 2 sqrt(1e-3) = 63 mHa), its weight handed to the other branch.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import QP_WINDOW_Z_MIN, SOP_QP_REFIT_Z_MIN
import src.Solvers.qp_equation as qpe
from src.Solvers.qp_equation import PoleSum, SampledEquation, find_qp_root
import src.gradients.gwbse.qp_space_time as qst

A = 0.0
STEPS = 0.1 - 2e-3 * np.arange(101)         # the satellite pole, 0.1 .. -0.1


def poles(s):
    return np.array([0.05, 1e-3]), np.array([-2.0, s])


def source(kind, s):
    num, pol = poles(s)
    if kind == 'poles':
        return PoleSum(num, pol, A, 1e-13)
    f = lambda w: w - A - float(np.sum(num / (w - pol)))
    fp = lambda w: 1.0 + float(np.sum(num / (w - pol) ** 2))
    return SampledEquation(f, fp, tol=1e-12)


def walk(kind, follow, steps=STEPS):
    """[QPRoot] along the walk: re-decided by the largest Z, or the previous
    step's root followed (its labels with it)."""
    out, prev = [], None
    for s in steps:
        if not follow or prev is None:
            got = find_qp_root(source(kind, s), A)
        else:
            got = find_qp_root(source(kind, s), A,
                               follow=(prev.w, prev.labels))
        prev = got
        out.append(got)
    return out


@pytest.mark.parametrize('kind', ['poles', 'scan'])
def test_redeciding_by_weight_jumps_branches(kind):
    """The largest-weight rule at every step changes root where the two
    branches share the weight: one step moves it by the crossing's gap."""
    path = walk(kind, follow=False)
    jumps = np.abs(np.diff([g.w for g in path]))
    assert jumps.max() > 0.03
    assert jumps.max() > 10 * np.median(jumps)


@pytest.mark.parametrize('kind', ['poles', 'scan'])
def test_the_followed_root_keeps_the_quasiparticle_through_the_crossing(kind):
    """Followed, the root moves continuously (no step above 2 mHa, the
    pole's own step) except at ONE step: the first where the followed root
    is no quasiparticle and the other branch is, there it moves to that
    branch by the crossing's gap (`switched`, with the root it left). Every
    root kept carries close to half the weight or more (the old rule
    followed the branch down to Z < 0.1); the one geometry where neither
    branch is a quasiparticle keeps the branch and says so (`flipped`)."""
    path = walk(kind, follow=True)
    roots = np.array([g.w for g in path])
    z = np.array([g.z for g in path])
    switched = [i for i, g in enumerate(path) if g.switched is not None]
    assert len(switched) == 1
    k = switched[0]
    w_left, z_left = path[k].switched
    assert z_left <= QP_WINDOW_Z_MIN < path[k].z
    assert path[k].largest == (path[k].w, path[k].z)
    assert 0.03 < roots[k] - w_left < 0.07          # about the 63 mHa gap
    steps = np.abs(np.diff(roots))
    assert np.delete(steps, k - 1).max() < 2e-3 and steps[k - 1] > 0.03
    assert path[0].z > 0.85 and z.min() > 0.45 and path[-1].quasiparticle
    assert path[0].followed is None and all(g.followed for g in path[1:])
    tol = 1e-10
    flipped = [i for i, g in enumerate(path) if g.flipped(tol)]
    assert flipped == [k - 1]
    assert not path[k - 1].quasiparticle
    assert path[k - 1].largest[1] <= QP_WINDOW_Z_MIN


@pytest.mark.parametrize('kind', ['poles', 'scan'])
def test_the_switch_does_not_return(kind):
    """Walked back from the far side, the root switches once more, back to
    the branch the quasiparticle returns to: never twice at one crossing."""
    path = walk(kind, follow=True, steps=np.concatenate([STEPS, STEPS[::-1]]))
    switched = [i for i, g in enumerate(path) if g.switched is not None]
    assert len(switched) == 2
    assert all(g.z > 0.45 for g in path)


def test_both_sources_follow_the_same_branch():
    """The labelled poles and the pointwise scan follow one branch to the
    same roots and weights, step by step, through the crossing."""
    got = {k: np.array([(g.w, g.z) for g in walk(k, follow=True)])
           for k in ('poles', 'scan')}
    assert np.allclose(got['poles'], got['scan'], rtol=0, atol=1e-10)


def test_a_pole_sum_follows_its_labelled_poles_not_the_nearest_energy():
    """One long step that carries the satellite pole across the root: the
    labelled poles name the root between the same two poles (the adiabatic
    branch, pushed below the satellite with little weight); by energy, the
    previous root lies above the pole now and the root there is taken. The
    labels are each pole's index in the weights as given. The branch the
    labels name has lost the quasiparticle to the root above the pole, so
    that root is kept, with the root left beside it; by energy it was
    reached directly."""
    ref = find_qp_root(source('poles', 0.1), A)
    assert ref.labels == (0, 1)              # between -2 and the satellite
    far = source('poles', -0.05)
    by_label = find_qp_root(far, A, follow=(ref.w, ref.labels))
    by_energy = find_qp_root(far, A, follow=(ref.w, None))
    assert -2.0 < by_label.switched[0] < -0.05 < by_energy.w
    assert by_label.switched[1] < QP_WINDOW_Z_MIN < by_energy.z
    assert (by_label.w, by_label.z) == (by_energy.w, by_energy.z)
    assert by_label.labels == by_energy.labels == (1, None)
    assert by_energy.switched is None
    assert not by_label.flipped(1e-10) and not by_energy.flipped(1e-10)


def test_the_root_kept_does_not_depend_on_where_it_was_followed_from():
    """Every root is refined from its own bracket, never from the previous
    root: following from anywhere on the branch returns the same bits."""
    for kind in ('poles', 'scan'):
        here = source(kind, 0.02)
        ref = find_qp_root(here, A)
        for w in (ref.w, ref.w + 1e-3, ref.w - 2e-3):
            got = find_qp_root(source(kind, 0.02), A, follow=(w, ref.labels))
            assert got.w == ref.w and got.z == ref.z


def test_a_branch_that_has_gone_is_picked_again_by_weight():
    """Labels whose poles' positions are out of order: the branch is gone,
    the largest weight is kept again (followed False, flipped), and nothing
    is refused. A labelled pole of zero weight is no pole of f but keeps its
    position, and the bracket it bounds stands: the root between
    -2 and 0.1 is followed."""
    num, pol = np.array([0.05, 0.0]), np.array([-2.0, 0.1])
    got = find_qp_root(PoleSum(num, pol, A, 1e-13), A, follow=(0.01, (0, 1)))
    ref = find_qp_root(PoleSum(num, pol, A, 1e-13), A)
    assert got.followed is True and -2.0 < got.w < 0.1 and got.w == ref.w
    gone = find_qp_root(PoleSum(num, pol, A, 1e-13), A, follow=(0.01, (1, 0)))
    assert gone.followed is False and gone.flipped(1e-10)
    assert (gone.w, gone.z) == gone.largest and gone.w == ref.w
    swapped = find_qp_root(source('poles', 0.1), A, follow=(0.01, (1, 0)))
    assert swapped.followed is False


def test_the_entry_points_warn_and_hand_the_branch_over():
    """Without an `out` dict a switch is a RuntimeWarning with the named
    flag 'qp_root_switched' (a seed below the satellite pole, by energy), as
    is a flipped branch where no root is a quasiparticle; with one the
    branch is handed over and nothing is warned."""
    ref = find_qp_root(source('poles', 0.1), A)
    num, pol = poles(-0.05)
    with pytest.warns(RuntimeWarning, match='the quasiparticle has passed'):
        w, z = qpe.bracketed_root(num, pol, A, -0.06)
    assert w > -0.05 and z > QP_WINDOW_Z_MIN
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        w2, z2 = qpe.solve_qp_equation_poles(num, pol, A, tol=1e-13,
                                             follow=(ref.w, ref.labels),
                                             out=out)
    assert out['followed'] and not out['flipped']
    # the same root, refined to the two entry points' tolerances
    assert out['labels'] == (1, None) and np.allclose((w2, z2), (w, z),
                                                      rtol=0, atol=1e-10)
    assert out['switched'][0] < -0.05 and out['switched'][1] < QP_WINDOW_Z_MIN
    # the one step of the walk where neither branch is a quasiparticle
    k = next(i for i, g in enumerate(walk('poles', True)) if g.flipped(1e-10))
    prev = walk('poles', True, steps=STEPS[:k])[-1]
    num, pol = poles(STEPS[k])
    with pytest.warns(RuntimeWarning, match='branch is kept'):
        w3, z3 = qpe.solve_qp_equation_poles(num, pol, A, tol=1e-13,
                                             follow=(prev.w, prev.labels))
    assert z3 <= QP_WINDOW_Z_MIN


def test_the_chain_follows_the_last_accepted_branch():
    """The kernels follow the branch the conventions hand them
    (`followed_branch`): the last accepted geometry's root and labels, else
    the frozen reference root by energy, else nothing before the reference
    solve; a scalar or a mapping w0, as the conventions hand them."""
    assert qst.frozen_root(None, 3) is None
    assert qst.frozen_root(-0.4, 3) == -0.4
    assert qst.frozen_root({3: -0.4}, 3) == -0.4
    assert qst.frozen_root({2: -0.4}, 3) is None
    assert qst.followed_branch(None, None, 3) is None
    assert qst.followed_branch({}, {3: -0.4}, 3) == (-0.4, None)
    assert qst.followed_branch({3: (-0.41, [7, 9])}, {3: -0.4}, 3) == (
        -0.41, (7, 9))
    assert qst.followed_branch({3: (-0.41, None)}, None, 3) == (-0.41, None)


def test_the_chain_logs_a_switch_with_its_surface_and_jump():
    """A gradient chain's quasiparticle set logs a switch once per orbital
    and geometry in `qp_branch_log` (the record's `qp_branch_warnings`):
    the root left and its Z, the quasiparticle kept and its Z, the root's
    move in meV and the surface; the named flag 'qp_root_switched' says no
    convention is refrozen."""
    from types import SimpleNamespace
    from src.Base.numerics.constants import HARTREE_TO_EV
    from src.gradients.gwbse.qp_set import QuasiparticleSet
    qps = QuasiparticleSet.__new__(QuasiparticleSet)
    qps.chain = SimpleNamespace(spin='triplet', state=0, bse_tda=True)
    view = SimpleNamespace(geometry='g1', slot=lambda p: p + 1)
    route_out = {'roots': {3: 0.0548, 4: 0.1}, 'weights': {3: 0.52, 4: 0.9},
                 'branches': {3: {'switched': (-0.0081, 0.47),
                                  'followed': True, 'flipped': False},
                              4: {'switched': None, 'followed': True,
                                  'flipped': False}}}
    with pytest.warns(RuntimeWarning, match='No convention is refrozen'):
        qps._log_qp_branches(view, route_out)
    with warnings.catch_warnings():
        warnings.simplefilter('error')       # logged once per geometry
        qps._log_qp_branches(view, route_out)
    log = qps.chain.qp_branch_log
    assert len(log) == 1
    e = log[0]
    assert e['switched'] and e['orbital'] == 4 and e['index'] == 3
    assert (e['left_root'], e['left_z']) == (-0.0081, 0.47)
    assert (e['root'], e['z']) == (0.0548, 0.52) and e['quasiparticle']
    assert e['jump_meV'] == pytest.approx((0.0548 + 0.0081) * 1e3
                                          * HARTREE_TO_EV)
    assert e['surface'] == {'spin': 'triplet', 'state': 0, 'tda': True}


def test_a_pinned_branch_is_followed_without_a_switch():
    """A branch a walk pinned after a switch (follow = (w, labels, True))
    is followed whatever its weight, told so (`flipped`), never switched:
    the walk evaluates its last accepted geometry on it."""
    ref = find_qp_root(source('poles', 0.1), A)
    far = source('poles', -0.05)
    switched = find_qp_root(far, A, follow=(ref.w, ref.labels))
    pinned = find_qp_root(far, A, follow=(ref.w, ref.labels, True))
    assert switched.switched is not None
    assert pinned.switched is None and pinned.labels == (0, 1)
    assert pinned.w == switched.switched[0]
    assert pinned.z < QP_WINDOW_Z_MIN and pinned.flipped(1e-10)
    low = switched.switched[0]               # below the satellite pole
    assert find_qp_root(source('scan', -0.05), A,
                        follow=(low, None)).switched is not None
    scan = find_qp_root(source('scan', -0.05), A, follow=(low, None, True))
    assert scan.switched is None and scan.z < QP_WINDOW_Z_MIN
    assert qst.followed_branch({3: (-0.41, [7, 9], True)}, None, 3) == (
        -0.41, (7, 9), True)


@pytest.mark.parametrize('kind', ['poles', 'scan'])
def test_a_pinned_satellite_is_left_for_the_quasiparticle(kind):
    """A pinned branch holds a weak quasiparticle, not a satellite: where
    its root has Z at or below SOP_QP_REFIT_Z_MIN and a quasiparticle lies
    beside it, the root is switched as on an unpinned branch, the satellite
    named in `switched`. What breaks: a pin that holds any weight
    (`_switches` reading `keep` alone) keeps the Z 0.05 root here."""
    ref = find_qp_root(source('poles', 0.1), A)
    low = find_qp_root(source('poles', -0.1), A,
                       follow=(ref.w, ref.labels)).switched[0]
    follow = (ref.w, ref.labels) if kind == 'poles' else (low, None)
    deep = source(kind, -0.1)
    free = find_qp_root(deep, A, follow=follow)
    assert free.switched is not None
    assert free.switched[1] <= SOP_QP_REFIT_Z_MIN and free.z > QP_WINDOW_Z_MIN
    pinned = find_qp_root(deep, A, follow=follow + (True,))
    assert pinned.switched is not None
    assert pinned.switched[1] <= SOP_QP_REFIT_Z_MIN
    assert (pinned.w, pinned.z) == (free.w, free.z)


def test_the_chain_names_a_pin_left_for_a_satellite():
    """The switch log says when the branch left was pinned."""
    from types import SimpleNamespace
    from src.gradients.gwbse.qp_set import QuasiparticleSet
    qps = QuasiparticleSet.__new__(QuasiparticleSet)
    qps.chain = SimpleNamespace(spin='singlet', state=0, bse_tda=True,
                                conventions=SimpleNamespace(qp_pinned={18}))
    view = SimpleNamespace(geometry='g2', slot=lambda p: p)
    route_out = {'roots': {18: -0.4389}, 'weights': {18: 0.79},
                 'branches': {18: {'switched': (-1.4467, 0.0003),
                                   'followed': True, 'flipped': False}}}
    with pytest.warns(RuntimeWarning, match='a pinned branch'):
        qps._log_qp_branches(view, route_out)
    assert qps.chain.qp_branch_log[0]['pinned'] is True


def test_the_conventions_pin_the_branch_a_trial_geometry_kept():
    """`FrozenConventions.pin_qp_branch`: the root held at the trial
    geometry becomes the branch followed, marked pinned in every view; a
    slot held nowhere there is not pinned; a refreeze's reset clears it."""
    from tests.test_frozen_conventions import frozen
    c = frozen()
    c._held_branch['trial'] = {5: (0.3, (2, 3))}
    assert c.pin_qp_branch('trial', [5, 6]) == [5]
    assert c.qp_follow[5] == (0.3, (2, 3)) and c.qp_pinned == {5}
    assert c.live().qp_follow[5] == (0.3, (2, 3), True)
    assert c.keyed_copy().qp_pinned == {5}
    assert c.keyed_copy().qp_pinned is not c.qp_pinned


def test_the_chain_pins_the_switches_its_trial_geometry_made():
    """`ExcitedStateChain.pin_qp_switches`: the switches logged at `mol`
    and not pinned yet, their branches pinned, the evaluations held
    dropped; a geometry that switched nothing pins nothing, and a switch is
    pinned once."""
    from types import SimpleNamespace
    from pyscf import gto
    from src.gradients.evaluation import GeometryCache, geometry_hash
    from src.gradients.gwbse.excited_state import ExcitedStateChain
    from tests.test_frozen_conventions import frozen
    mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g',
                verbose=0)
    here = geometry_hash(mol)
    chain = SimpleNamespace(conventions=frozen(), evaluations=GeometryCache(),
                            qp_branch_log=[
                                {'orbital': 5, 'geometry': here,
                                 'switched': True},
                                {'orbital': 6, 'geometry': here,
                                 'followed': True},
                                {'orbital': 7, 'geometry': 'elsewhere',
                                 'switched': True}])
    chain.conventions._held_branch[here] = {5: (0.3, None), 6: (0.4, None)}
    chain.evaluations.put(mol, 'held')
    pin = ExcitedStateChain.pin_qp_switches
    got = pin(chain, mol)
    assert [e['orbital'] for e in got] == [5]
    assert chain.conventions.qp_pinned == {5} and len(chain.evaluations) == 0
    chain.evaluations.put(mol, 'held')
    assert pin(chain, mol) == [] and len(chain.evaluations) == 1
