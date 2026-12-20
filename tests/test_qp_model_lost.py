"""A followed quasiparticle the frozen pole model has lost is refused, and the
walk and the solvation loop answer it by fitting the model afresh.

At a displaced geometry the pole model keeps the poles fitted at its
reference; where the root it would keep has pole strength at or below
qp.sop_refit_z_min and no root of the orbital has more than QP_WINDOW_Z_MIN,
the model has lost the quasiparticle (an exact G0W0 self-energy's roots carry
weights summing to one). An emitter walk kept such a root, a satellite 32 eV
from the quasiparticle with Z 0.004, for one accepted step. Here, on planted
branch records (no chain is built):

  1. such a branch raises QuasiparticleModelLost, flagged 'qp_model_lost', and
     a repeated solve at the same geometry raises again;
  2. a followed root that is a quasiparticle beside a heavier one (Z 0.61 and
     0.80) is kept and flagged 'qp_branch_flipped' as before, and a lost
     branch in an admitted set still leaves the set
     ('qp_branch_lost_to_curve');
  3. a solvation loop's state model drops its chain on it (refreeze_here), so
     the next call fits the model at these nuclei;
  4. a walk refreezes its surface at the accepted geometry on it
     (convention_refreeze);
  5. the frozen model's own census (`pole_model_census`): a positive pole sum
     has every root's Z in (0, 1] summing to one; a signed one can have a
     root no self-energy has, and a followed orbital whose model shows one
     away from its reference is refused as well, while a model unphysical
     where it was fitted is not (a refit would fit it again).

Run: python -m pytest -q tests/test_qp_model_lost.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.step_failed import QuasiparticleModelLost
from src.gradients.gwbse import state_model
from src.SingleReference.GW.sum_over_poles import pole_model_census
from src.gradients.gwbse.qp_set import QuasiparticleSet, model_unphysical
from src.properties.optimize import convention_refreeze


def branch_set(admitted=False):
    """A QuasiparticleSet on a stub chain: an admitted set moves a lost
    orbital out; another keeps it (`_lost_kept`)."""
    qps = object.__new__(QuasiparticleSet)
    qps.chain = SimpleNamespace(sop_refit_z_min=0.1, qp_low_weight_outside=admitted,
                                qp_select=None, nocc=3)
    return qps


VIEW = SimpleNamespace(slot=lambda p: int(p), geometry='planted-geometry', qp_set=[2, 87])


def route(p, root, z, largest, followed):
    return {'weights': {p: z}, 'roots': {p: root},
            'branches': {p: {'followed': followed, 'flipped': True, 'largest': largest}}}


def flags_of(fn):
    raised = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with collecting(raised):
            try:
                fn()
            except QuasiparticleModelLost as exc:
                return [f['flag'] for f in raised], exc
    return [f['flag'] for f in raised], None


def test_a_lost_quasiparticle_is_refused():
    qps = branch_set()
    # the emitter walk's orbital 87: the followed branch gone, the heaviest
    # root a satellite of Z 0.0043
    out = route(87, -1.6291515598, 0.0043, (-1.6291515598, 0.0043), followed=False)
    names, exc = flags_of(lambda: qps._log_qp_branches(VIEW, out))
    assert isinstance(exc, QuasiparticleModelLost)
    assert 'qp_model_lost' in names and 'qp_branch_flipped' not in names
    assert [e['index'] for e in exc.entries] == [87] and exc.entries[0]['model_lost']
    # the same geometry solved again refuses again
    _, again = flags_of(lambda: qps._log_qp_branches(VIEW, out))
    assert isinstance(again, QuasiparticleModelLost)


def test_a_quasiparticle_root_is_kept_as_before():
    qps = branch_set()
    # benzene-TCNE QP 50 in its S2 loop: followed Z 0.61, heaviest 0.80
    out = route(50, -0.3800214951, 0.6125, (-0.4761741505, 0.8015), followed=True)
    names, exc = flags_of(lambda: qps._log_qp_branches(VIEW, out))
    assert exc is None and names == ['qp_branch_flipped']
    # a followed root of Z 0.05 beside one of 0.7 is the follower's to switch,
    # not a lost model: kept and flagged here
    out = route(51, -0.40, 0.05, (-0.45, 0.7), followed=True)
    names, exc = flags_of(lambda: qps._log_qp_branches(VIEW, out))
    assert exc is None and names == ['qp_branch_flipped']


def test_an_admitted_set_still_moves_a_lost_orbital_out():
    qps = branch_set(admitted=True)
    out = route(2, -1.2, 0.004, (-1.2, 0.004), followed=False)
    names, exc = flags_of(lambda: qps._log_qp_branches(VIEW, out, eps=None))
    assert exc is None and names == ['qp_branch_lost_to_curve']


def lost():
    return QuasiparticleModelLost('planted', [{'index': 87, 'orbital': 87, 'model_lost': True}])


def test_the_loop_fits_the_model_afresh(monkeypatch):
    monkeypatch.setattr(state_model, 'tied_at_keys', lambda c: ())
    monkeypatch.setattr(state_model, 'links_at_keys', lambda c: ())
    model = object.__new__(state_model.GWBSEState)
    chain = SimpleNamespace(follower=SimpleNamespace(following=lambda: None),
                            conventions=SimpleNamespace(absorbed_at_keys=lambda: ((4, 5),)))
    model.chain, model.ground_chain, model.rebuilds, model.mol = chain, None, 0, None
    event = model.refreeze_here(lost())
    assert event['refrozen'] is True and event['refit'] == [87]
    assert model.chain is None and model.rebuilds == 1 and model._absorbed == ((4, 5),)


def test_the_walk_refreezes_at_the_accepted_geometry():
    class Surface:
        def refreeze(self, mol):
            return ('rebuilt at', mol)
    assert convention_refreeze(Surface(), 'accepted', lost()) == ('rebuilt at', 'accepted')


# ------------------------------------------------ T2: the model's own census
def two_level(amp):
    """One orbital (eps 0, occupied) with one auxiliary pole at 0.1 Ha below
    it: w = 0 + A / (w + 0.1); a positive A is a self-energy's own."""
    return np.array([[amp, 0.0]]), np.array([0.1]), np.array([0.0, 1.0]), 1


def test_a_positive_pole_sum_has_weights_summing_to_one():
    amplitudes, poles, eps, nocc = two_level(0.002)
    c = pole_model_census(amplitudes, poles, eps, nocc, 0)
    assert c['n'] == 2 and 0.0 < c['z_min'] <= c['z_max'] <= 1.0
    assert c['z_sum'] == pytest.approx(1.0, abs=1e-9)
    assert model_unphysical(c) is None


def test_a_signed_pole_sum_has_a_root_no_self_energy_has():
    amplitudes, poles, eps, nocc = two_level(-0.002)
    c = pole_model_census(amplitudes, poles, eps, nocc, 0)
    assert c['z_max'] > 1.0 or c['z_min'] < 0.0
    assert model_unphysical(c) is not None


def census_route(p, census, geometry_z=0.6):
    return {'weights': {p: geometry_z}, 'roots': {p: -0.38},
            'branches': {p: {'followed': True, 'flipped': False, 'largest': None,
                             'census': census}}}


PHYSICAL = {'n': 2, 'z_max': 0.8, 'z_min': 0.05, 'z_sum': 0.88}
SIGNED = {'n': 3, 'z_max': 1.773, 'z_min': 0.172, 'z_sum': 2.561}


def test_a_model_unphysical_away_from_its_reference_is_refused():
    qps = branch_set()
    at = SimpleNamespace(slot=VIEW.slot, geometry='reference', qp_set=VIEW.qp_set)
    names, exc = flags_of(lambda: qps._log_qp_branches(at, census_route(49, PHYSICAL)))
    assert exc is None and names == []
    # benzene-TCNE QP 49 in its S2 loop: a root of Z 1.77
    names, exc = flags_of(lambda: qps._log_qp_branches(VIEW, census_route(49, SIGNED)))
    assert isinstance(exc, QuasiparticleModelLost) and names == ['qp_model_lost']
    assert 'above 1' in exc.entries[0]['unphysical']


def test_a_model_unphysical_at_its_own_reference_is_kept():
    qps = branch_set()
    at = SimpleNamespace(slot=VIEW.slot, geometry='reference', qp_set=VIEW.qp_set)
    names, exc = flags_of(lambda: qps._log_qp_branches(at, census_route(49, SIGNED)))
    assert exc is None
    names, exc = flags_of(lambda: qps._log_qp_branches(VIEW, census_route(49, SIGNED)))
    assert exc is None and names == []


def test_small_satellites_of_a_signed_fit_are_no_lost_model():
    # acetone's S_a2 PBE0 walk: satellites of Z -0.016 .. -0.051 and once
    # 1.08 beside a quasiparticle of Z 0.87; refusing them stopped the walk
    for census in ({'n': 3, 'z_max': 0.87, 'z_min': -0.0511, 'z_sum': 0.85},
                   {'n': 3, 'z_max': 1.082, 'z_min': 0.01, 'z_sum': 1.12}):
        assert model_unphysical(census) is None
    # benzene-TCNE's in its S2 loop are artefacts: refused
    for census in ({'n': 3, 'z_max': 0.578, 'z_min': -0.343, 'z_sum': 0.79},
                   {'n': 2, 'z_max': 0.973, 'z_min': 0.61, 'z_sum': 1.587}):
        assert model_unphysical(census) is not None
