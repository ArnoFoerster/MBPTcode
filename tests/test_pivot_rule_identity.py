"""A default pivot count is named in the identity by the rule that resolves it.

An AO-product fit asked for no `pivot_points` is pivoted on `ao_product_fit.pivot_count`
(ISDF_PIVOT_POINTS_PER_ATOM a atom, ISDF_PIVOT_FRACTION of the parent, the named levels' floors).
Left out of the identity at its default, a change of those constants would leave records of one
count indistinguishable from records of another, and a store would be reused or resumed at the
wrong count. `Numerics.identity` writes `default_pivot_rule()` in place of None, so:

  * a change of the constants moves the identity of every default-count AO-product fit, in the
    factors' section and in the ISDF-K mean field's;
  * an explicit count, the Duchemin-Blase fit and a run without ISDF keep theirs;
  * a store record written under another rule is refused (`Store.read`).

Run: python tests/test_pivot_rule_identity.py, or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

import src.Base.numerics.numerics as numerics_module
from src.Base.numerics.numerics import Numerics, default_pivot_rule
from src.photophysics.store import Store, StoreRefused

AO_PRODUCTS_FACTORS = {'isdf': {'level': 'G3'}}
AO_PRODUCTS_SCF = {'scf': {'grid_level': 'G3', 'test_set': 'ao_products'}}


def _identities(monkeypatch, per_atom):
    monkeypatch.setattr(numerics_module, 'ISDF_PIVOT_POINTS_PER_ATOM', per_atom)
    return {'factors': Numerics(**AO_PRODUCTS_FACTORS).identity(),
            'scf': Numerics(**AO_PRODUCTS_SCF).identity(),
            'explicit': Numerics(isdf={'level': 'G3', 'pivot_points': 5000}).identity(),
            'duchemin_blase': Numerics(isdf={'level': 'G3', 'test_set': 'duchemin_blase'}).identity(),
            'tabulated_scf': Numerics(scf={'grid_level': 'G1'}).identity(),
            'plain': Numerics().identity()}


def test_the_rule_names_its_constants(monkeypatch):
    rule = default_pivot_rule()
    assert f'{numerics_module.ISDF_PIVOT_POINTS_PER_ATOM}/atom' in rule
    monkeypatch.setattr(numerics_module, 'ISDF_PIVOT_POINTS_PER_ATOM', 123)
    assert '123/atom' in default_pivot_rule() and default_pivot_rule() != rule


def test_a_change_of_the_default_count_moves_only_default_count_fits(monkeypatch):
    now = _identities(monkeypatch, 400)
    old = _identities(monkeypatch, 200)
    assert now['factors'] != old['factors']
    assert now['scf'] != old['scf']
    for unchanged in ('explicit', 'duchemin_blase', 'tabulated_scf', 'plain'):
        assert now[unchanged] == old[unchanged], unchanged


def test_a_record_of_another_rule_is_refused(tmp_path, monkeypatch):
    store = Store.at(tmp_path)
    monkeypatch.setattr(numerics_module, 'ISDF_PIVOT_POINTS_PER_ATOM', 200)
    old_stamp = {'numerics': Numerics(**AO_PRODUCTS_FACTORS).identity()}
    store.write('s0', {'e0': -1.0}, old_stamp)
    monkeypatch.setattr(numerics_module, 'ISDF_PIVOT_POINTS_PER_ATOM', 400)
    new_stamp = {'numerics': Numerics(**AO_PRODUCTS_FACTORS).identity()}
    assert store.read('s0', old_stamp) == {'e0': -1.0}
    with pytest.raises(StoreRefused, match='another declaration'):
        store.read('s0', new_stamp)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
