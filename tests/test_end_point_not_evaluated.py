"""A walk that did not relax, whose end point its surface cannot read: the
stage stores that point flagged instead of ending the run
(`photophysics.stages.finish_minimum`, `unevaluated_minimum`).

WHAT BREAKS IF THIS FAILS. A scheme-B S1 walk ended unconverged on a
`ConventionsLost` its refreeze could not absorb, and the stage carried on
where the walk stopped. The evaluations at that point (the loop at the
minimum, the vertical, the properties) solve the same loop again and meet
the same refusal, outside any handler: every rank aborted and no record
was stored. Now such a refusal (`END_POINT_REFUSALS`) after a walk that did
not relax stores the point with no properties, flagged
'end_point_not_evaluated' with the refusal named, and the rate table refuses
the record. A T1 walk started at that point is flagged
'start_from_unevaluated_end_point', so no table reads it as a walk from an
S1 minimum. After a relaxed walk the refusal raises as before, and any other
exception is not caught.

Run: python -m pytest -q tests/test_end_point_not_evaluated.py
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from src.gradients.gwbse.conventions import ConventionsLost
from src.photophysics import stages
from src.photophysics.records import StageRefused
from src.properties.excitations import WalkNotRelaxed

LOST = 'group [75-100] gets [72-73, 76, 78-100]'


class Mol:
    def atom_coords(self):
        return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])


class LostSurface:
    """A surface whose every evaluation at the walk's end point refuses."""

    def total_energy(self, mol):
        raise ConventionsLost(LOST)


class LostManifold:
    def evaluate(self, *args, **kwargs):
        raise ConventionsLost(LOST)


def make_run(store, scheme_b):
    d = SimpleNamespace(scheme_b=scheme_b, one_shot=False,
                        solvation='toluene', kernel='bse-tda',
                        handover=False)
    return SimpleNamespace(
        declaration=d, s_key=('singlet', 0), t_key=('triplet', 0),
        saddle_checked=lambda stage, mol, info, root, final, t0: (
            mol, info, root, final, None),
        manifold=lambda *keys, chain=None: LostManifold(),
        minimum_requests=lambda s, t: ((), None, False),
        kept_start=lambda stage: None,
        write=store.__setitem__, read=store.__getitem__,
        store=SimpleNamespace(write_xyz=lambda *a: None))


def walked(unrelaxed=True):
    flags = {'walk_not_converged': 'convention refreeze failed'} if unrelaxed else {}
    info = {'converged': not unrelaxed, 'cycles': 7, 'energy': -1203.34,
            'status': 'convention refreeze failed', 'numerical_flags': flags}
    return Mol(), info, 0, LostSurface()


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(stages, 'log', lambda *a: None)


@pytest.mark.parametrize('scheme_b', [True, False])
def test_an_unrelaxed_walks_lost_end_point_is_stored_flagged(scheme_b):
    store = {}
    with pytest.warns(WalkNotRelaxed, match='end point|refused'):
        record = stages.finish_minimum(make_run(store, scheme_b), 's1',
                                       walked(), 0.0, lambda info: {'x': 1})
    assert record is store['s1']
    assert record['end_point'] == 'not evaluated'
    assert LOST in record['end_point_refusal']
    flags = record['numerical_flags']
    assert LOST in flags['end_point_not_evaluated'][0]
    assert flags['walk_not_converged']
    assert record['props']['coords_bohr'] == pytest.approx(Mol().atom_coords())
    assert record['root_followed'] == 0 and record['x'] == 1


@pytest.mark.parametrize('scheme_b', [True, False])
def test_a_relaxed_walks_lost_end_point_raises(scheme_b):
    store = {}
    with pytest.raises(ConventionsLost):
        stages.finish_minimum(make_run(store, scheme_b), 's1',
                              walked(unrelaxed=False), 0.0, lambda info: {})
    assert 's1' not in store


def test_another_exception_is_not_caught():
    class Broken(LostSurface):
        def total_energy(self, mol):
            raise RuntimeError('not a convention refusal')
    mol, info, root, _ = walked()
    with pytest.raises(RuntimeError):
        stages.finish_minimum(make_run({}, True), 's1',
                              (mol, info, root, Broken()), 0.0,
                              lambda info: {})


def test_the_rate_table_refuses_an_unevaluated_minimum():
    store = {}
    warnings.simplefilter('ignore')
    stages.finish_minimum(make_run(store, True), 's1', walked(), 0.0,
                          lambda info: {})
    store.update(hess={}, vert={}, t1={})
    run = SimpleNamespace(
        declaration=SimpleNamespace(rate_model=SimpleNamespace(name='tadf')),
        reusable=lambda name: True, read=store.__getitem__)
    with pytest.raises(StageRefused, match='s1 stored the point'):
        stages.rates(run)


def test_a_t1_walk_from_an_unevaluated_s1_is_flagged():
    store = {}
    warnings.simplefilter('ignore')
    run = make_run(store, True)
    stages.finish_minimum(run, 's1', walked(), 0.0, lambda info: {})
    t1_walk = walked()
    run.declaration.policies = SimpleNamespace(t1_start='s1',
                                               tda_t1_minimum=None,
                                               restart_from=None)
    run.reusable = lambda name: name == 's1'
    run.molecule_at = lambda coords: Mol()
    run.walked = lambda stage: t1_walk if stage == 't1' else None
    run.first = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        record = stages.t1_minimum(run)
    assert any('start_from_unevaluated_end_point' in str(w.message)
               or 'stopped, a point stored' in str(w.message) for w in caught)
    assert LOST in record['numerical_flags'][
        'start_from_unevaluated_end_point'][0]
    assert record is store['t1']
