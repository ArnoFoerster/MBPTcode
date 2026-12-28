"""A stage computed from the S0 minimum names it in its stamp, and a store
refuses a record of another minimum than the one it holds
(`record_compat.S0_MINIMUM`, `store.Store.resolved`).

The Hessian, the vertical, the walks from the S0 minimum and every stage that
reads them were stamped with the input geometry alone, so a Hessian computed
at one S0 minimum read back silently after the s0 record had been replaced by
another (a re-walked S0, a store assembled from two runs).

  * a record written under a stamp naming the S0 minimum reads back while the
    store's s0 holds the same geometry, and is refused once it holds another;
  * the name is resolved anywhere in the stamp (a later stage's stamp holds
    the Hessian's), and before the s0 record exists it is None;
  * a record written before stages named their minimum (no `s0_minimum` in
    its stamp, at any depth) reads back under the current stamp: no
    production store is refused (`record_compat.s0_minimum_absent`);
  * both drivers stamp it: the GW-BSE stages from the Hessian on, the
    correlated-method stages on every stage but s0.

Run: python -m pytest -q tests/test_store_s0_minimum.py
"""
import numpy as np
import pytest

from src.Base.utils.record_compat import S0_MINIMUM, s0_minimum_absent
from src.Base.utils.record_io import record_hash, write_record
from src.photophysics.store import Store, StoreRefused

GEOMETRY = np.array([[0.0, 0.0, -1.13], [0.0, 0.0, 1.14], [0.0, 1.79, -2.24]])


def stamped(**extra):
    return dict({'driver': 'test', 'input_bohr': [[0.0, 0.0, 0.0]]}, **extra)


def store_with_s0(tmp_path, coords=GEOMETRY):
    store = Store.at(tmp_path)
    store.write('s0', {'coords_bohr': np.array(coords, float)}, stamped(stage='s0'))
    return store


def test_a_record_of_another_minimum_is_refused(tmp_path):
    store = store_with_s0(tmp_path)
    stamp = stamped(stage='hess', s0_minimum=S0_MINIMUM)
    store.write('hess', {'hess': np.eye(9)}, stamp)
    assert store.read('hess', stamp)['hess'].shape == (9, 9)
    held = store.held('hess')['stamp']['s0_minimum']
    assert held == record_hash(GEOMETRY)
    # the S0 minimum is walked again to another geometry: the Hessian is not of it
    store.write('s0', {'coords_bohr': GEOMETRY + 1e-3}, stamped(stage='s0'))
    with pytest.raises(StoreRefused, match='s0_minimum'):
        store.read('hess', stamp)
    assert not _reusable(store, 'hess', stamp)


def _reusable(store, name, stamp):
    try:
        return store.reusable(name, stamp)
    except StoreRefused:
        return False


def test_the_minimum_is_named_at_any_depth_and_is_none_before_s0(tmp_path):
    store = Store.at(tmp_path)
    assert store.resolved({'s0_minimum': S0_MINIMUM}) == {'s0_minimum': None}
    store = store_with_s0(tmp_path)
    nested = stamped(stage='vib', hess=stamped(s0_minimum=S0_MINIMUM))
    assert store.resolved(nested)['hess']['s0_minimum'] == record_hash(GEOMETRY)
    # a field that does not name this store's minimum is left as it is
    assert store.resolved({'s0_minimum': 'abc'}) == {'s0_minimum': 'abc'}


def test_a_record_written_before_stages_named_their_minimum_still_reads(tmp_path):
    store = store_with_s0(tmp_path)
    old = stamped(stage='vib', hess=stamped(stage='hess'))
    # written as the earlier code wrote it: no s0_minimum at any depth
    write_record(store.path('vib'), {'stamp': dict(old, identity=record_hash(old)),
                                     'provenance': {}, 'medium': None,
                                     'record': {'omega': np.ones(3)}})
    now = stamped(stage='vib', s0_minimum=S0_MINIMUM,
                  hess=stamped(stage='hess', s0_minimum=S0_MINIMUM))
    assert np.array_equal(store.read('vib', now)['omega'], np.ones(3))
    # another field still refuses
    with pytest.raises(StoreRefused):
        store.read('vib', dict(now, driver='other'))


def test_the_rule_fills_only_what_the_held_stamp_lacks():
    held = {'a': 1, 'hess': {'b': 2}, 's0_minimum': 'x'}
    wanted = {'a': 1, 'hess': {'b': 2, 's0_minimum': 'y'}, 's0_minimum': 'y'}
    assert s0_minimum_absent(held, wanted) == {'a': 1, 'hess': {'b': 2, 's0_minimum': 'y'},
                                               's0_minimum': 'x'}


def test_both_drivers_stamp_the_minimum_after_s0(tmp_path):
    from tests.photophysics_cases import run_of
    run = run_of(tmp_path)
    stamps = run.stamp
    assert 's0_minimum' not in stamps('s0')
    for stage in ('hess', 'vert', 's1', 't1', 'rate', 's1_progress'):
        assert stamps(stage)['s0_minimum'] == S0_MINIMUM, stage
    from types import SimpleNamespace
    from pyscf import gto
    from src.photophysics import method_stages
    stub = SimpleNamespace(
        plugin=SimpleNamespace(name='adc2', settings=lambda: {}),
        mol0=gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0),
        medium=None, solvent_scheme=None, hessian='numerical', external_hessian=None,
        n_states=2, vert_derivatives=False, saddle_check=0, rate_model=None,
        temperature=300.0, lambda_env_ev=0.05, manifold_gaps='stacked', hessians=None,
        excited_hessians=False, fast_response=False)
    stamp = method_stages.MethodRun.stamp
    assert 's0_minimum' not in stamp(stub, 's0')
    for stage in ('hess', 'vert', 's1', 't1', 'hess_s1', 'vib', 'rate', 't1_progress'):
        assert stamp(stub, stage)['s0_minimum'] == S0_MINIMUM, stage
