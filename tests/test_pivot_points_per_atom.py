"""The per-atom count of the default pivot count is an input.

`pivot_points_per_atom` (isdf and scf sections of `Numerics`, --pivot-points-per-atom and
--scf-pivot-points-per-atom) replaces ISDF_PIVOT_POINTS_PER_ATOM in the default rule, whose
fraction term, named-level floors and growth stay. 200 is the earlier default, so:

  * the count, the levels' floors and the grown count at 200 are those of the constant set to 200;
  * the identity at None is the identity of 400, and at 200 that of the constant set to 200;
  * both fields refuse what has no meaning (zero, a fraction, beside an explicit total count);
  * an ISDF-K ground-state energy and force, and a GW-BSE excited-state energy and force, at 200
    are those with the constant set to 200, to what two runs of one mean field may differ by
    (`pins.assert_same`): over several threads its last bits change from run to run.

Run: python tests/test_pivot_points_per_atom.py, or under pytest.
"""
import argparse
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf

import src.Base.factorization.ao_product_fit as ao_product_fit
import src.Base.numerics.numerics as numerics_module
from src.Base.factorization.ao_product_fit import level_pivot_floor, pivot_count
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import ISDF_PIVOT_POINTS_PER_ATOM
from src.Base.numerics.numerics import Numerics, default_pivot_rule
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.rpa.chain_settings import with_setting
from src.gradients.isdf_mean_field import (isdf_jk_with_force,
                                           isdf_mean_field_gradient)
from src.gradients.rpa.factor_chain import FrozenFactorization
from src.photophysics import cli
from src.photophysics.declaration import scf_fit
from src.photophysics.rank_memory import excited_step_estimate
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER, WATER_C1
from tests.pins import assert_same

OLD = 200


@pytest.fixture
def constant_200(monkeypatch):
    """The constant at the earlier default 200, where every module reads it."""
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)
    monkeypatch.setattr(numerics_module, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)


def _mol(atom=WATER, basis='cc-pvdz'):
    return gto.M(atom=atom, basis=basis, verbose=0)


# ---------------------------------------------------------------- 5a: counts
@pytest.mark.parametrize('natm,n_parent', [(62, 55056), (3, 2664), (1, 150),
                                           (2, 20000), (21, 18648)])
def test_the_count_at_200_is_the_constants(monkeypatch, natm, n_parent):
    """Fraction wins (2 atoms, 20000), per-atom wins, and the parent caps."""
    asked = pivot_count(natm, n_parent, OLD)
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)
    assert asked == pivot_count(natm, n_parent)
    monkeypatch.undo()
    assert pivot_count(natm, n_parent, None) == pivot_count(natm, n_parent)
    assert pivot_count(natm, n_parent, ISDF_PIVOT_POINTS_PER_ATOM) \
        == pivot_count(natm, n_parent)


def test_the_fraction_and_the_per_atom_term_are_told_apart():
    assert pivot_count(2, 20000, 200) == pivot_count(2, 20000, 400) == 3200
    assert pivot_count(3, 2664, 200) == 600 and pivot_count(3, 2664) == 1200


@pytest.mark.parametrize('basis,level', [
    ('def2-tzvpp', 'G1'),
    ({'O': 'def2-tzvpp', 'H': 'cc-pvdz'}, 'G1'),
    ({'O': 'aug-cc-pvdz', 'H': 'cc-pvdz'}, 'G1'),
    ('cc-pvdz', 'G3')])
def test_the_level_floor_at_200_is_the_constants(monkeypatch, basis, level):
    """An atom whose basis carries no level count takes the per-atom count."""
    mol = _mol(basis=basis)
    asked = level_pivot_floor(mol, level, per_atom=OLD)
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)
    assert asked == level_pivot_floor(mol, level)
    monkeypatch.undo()
    assert level_pivot_floor(mol, level, per_atom=None) == level_pivot_floor(mol, level)


def test_the_grown_count_at_20_is_the_constants(monkeypatch):
    """Where the default count misses a density (water/cc-pVDZ on G1 at 60
    points) it grows as it does for the constant, flagged, on the same factors."""
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_FRACTION', 0.0)
    mol = _mol()
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run()
    base = g1_numerics(mol, Numerics(isdf={'auxbasis': 'cc-pvdz-ri'}))
    per = with_setting(base, 'isdf.pivot_points_per_atom', 20)
    out = {}
    for name, numerics in (('field', per), ('constant', base)):
        if name == 'constant':
            monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM', 20)
        timings, flags = {}, []
        with collecting(flags), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            factors = separable_factors(mf, mol, numerics=numerics, timings=timings)
        out[name] = (timings['pivot_points'], [f['flag'] for f in flags], factors)
    assert out['field'][0] == out['constant'][0] == 120
    assert out['field'][1] == out['constant'][1] == ['isdf_pivots_grown']
    for a, b in zip(out['field'][2], out['constant'][2]):
        assert np.array_equal(a, b)


def test_the_memory_estimate_reads_the_per_atom_count():
    n = Numerics()
    small = Numerics(isdf={'level': 'G1', 'pivot_points_per_atom': 200})
    a = excited_step_estimate(100, 300, 5, 1, n)['factors']
    b = excited_step_estimate(100, 300, 5, 1, small)['factors']
    assert b < a
    assert excited_step_estimate(100, 300, 5, 1, small)['factors'] == \
        excited_step_estimate(100, 300, 5, 1, n, npts=1000)['factors']


# ------------------------------------------------------------- 5b: identities
FACTORS = {'isdf': {'level': 'G3'}}
SCF = {'scf': {'grid_level': 'G3', 'test_set': 'ao_products'}}


def _with(spec, per_atom):
    section = next(iter(spec))
    return {section: dict(spec[section], pivot_points_per_atom=per_atom)}


@pytest.mark.parametrize('spec', [FACTORS, SCF])
def test_the_identity_at_the_default_is_unchanged(spec):
    """None and the constant's own value are one calculation, and the rule
    string is the one that records written under the constant carry."""
    assert Numerics(**spec).identity() == Numerics(
        **_with(spec, ISDF_PIVOT_POINTS_PER_ATOM)).identity()
    assert default_pivot_rule() == default_pivot_rule(ISDF_PIVOT_POINTS_PER_ATOM)
    assert default_pivot_rule().startswith(
        f'default {ISDF_PIVOT_POINTS_PER_ATOM}/atom, fraction ')


@pytest.mark.parametrize('spec', [FACTORS, SCF])
def test_the_identity_at_200_is_the_constants(monkeypatch, spec):
    asked = Numerics(**_with(spec, OLD)).identity()
    assert asked != Numerics(**spec).identity()
    monkeypatch.setattr(numerics_module, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)
    assert asked == Numerics(**spec).identity()
    assert default_pivot_rule(OLD) == default_pivot_rule()
    assert default_pivot_rule(OLD).startswith('default 200/atom, fraction ')


def test_the_identity_elsewhere_is_untouched():
    """An explicit total names no per-atom count: its identity is the one of
    the same total with the field at None, and differs from the default's."""
    assert Numerics(isdf={'level': 'G3', 'pivot_points': 800}).identity() \
        != Numerics(isdf={'level': 'G3'}).identity()
    assert Numerics(isdf={'level': 'G3', 'test_set': 'duchemin_blase'}).identity() \
        != Numerics(isdf={'level': 'G3'}).identity()


# ---------------------------------------------------------------- 5c: refusals
@pytest.mark.parametrize('bad', [0, -5, 2.5, True])
def test_a_count_that_is_not_a_positive_integer_is_refused(bad):
    with pytest.raises(ValueError, match='pivot_points_per_atom'):
        Numerics(isdf={'level': 'G1', 'pivot_points_per_atom': bad})
    with pytest.raises(ValueError, match='pivot_points_per_atom'):
        Numerics(scf={'route': 'isdf', 'grid_level': 'G1', 'pivot_points_per_atom': bad})


def test_a_total_and_a_per_atom_count_are_refused_together():
    with pytest.raises(ValueError, match='pivot_points.*pivot_points_per_atom'):
        Numerics(isdf={'level': 'G1', 'pivot_points': 800, 'pivot_points_per_atom': 200})
    with pytest.raises(ValueError, match='scf pivot_points.*scf pivot_points_per_atom'):
        Numerics(scf={'route': 'isdf', 'grid_level': 'G1', 'pivot_points': 800,
                      'pivot_points_per_atom': 200})


def test_a_per_atom_count_beside_the_duchemin_blase_fit_or_a_df_mean_field_is_refused():
    with pytest.raises(ValueError, match='duchemin_blase'):
        Numerics(isdf={'level': 'G1', 'test_set': 'duchemin_blase',
                       'pivot_points_per_atom': 200})
    with pytest.raises(ValueError, match='ISDF-K'):
        Numerics(scf={'route': 'df', 'pivot_points_per_atom': 200})


def test_a_per_atom_count_where_no_default_count_is_resolved_is_refused():
    with pytest.raises(ValueError, match='no default pivot count'):
        Numerics(isdf={'pivot_points_per_atom': 200})
    Numerics(isdf={'test_set': 'ao_products', 'pivot_points_per_atom': 200})
    Numerics(isdf={'counts': (1, 1, 1, 1), 'pivot_points_per_atom': 200})


def test_the_declaration_carries_a_per_atom_count_alone_as_the_ao_product_fit():
    n = Numerics(scf={'route': 'isdf', 'grid_level': 'G1', 'pivot_points_per_atom': 200})
    assert scf_fit(n) == ('ao_products', None, 200)
    assert scf_fit(Numerics(scf={'route': 'isdf', 'grid_level': 'G1'})) is None


def _args(*extra):
    ap = argparse.ArgumentParser()
    cli.add_factor_options(ap, required=False)
    ap.add_argument('--scf', default='isdf')
    ap.add_argument('--scf-isdf-test-set', default=None)
    ap.add_argument('--scf-pivot-points', type=int, default=None)
    ap.add_argument('--scf-pivot-points-per-atom', type=int, default=None)
    return ap.parse_args(['--grid-accuracy', 'G1', *extra])


def test_the_flags_and_their_pairs():
    assert cli.isdf_numerics_of(_args('--pivot-points-per-atom', '200')) == {
        'level': 'G1', 'fit': 'rows', 'pivot_points_per_atom': 200}
    with pytest.raises(SystemExit, match='one or the other'):
        cli.isdf_numerics_of(_args('--pivot-points', '800', '--pivot-points-per-atom', '200'))
    with pytest.raises(SystemExit, match='duchemin_blase'):
        cli.isdf_numerics_of(_args('--isdf-test-set', 'duchemin_blase',
                                   '--pivot-points-per-atom', '200'))
    assert cli.scf_fit_of(_args('--scf-pivot-points-per-atom', '200')) == {
        'pivot_points_per_atom': 200}
    with pytest.raises(SystemExit, match='one or the other'):
        cli.scf_fit_of(_args('--scf-pivot-points', '800', '--scf-pivot-points-per-atom', '200'))
    with pytest.raises(SystemExit, match='--scf df'):
        cli.scf_fit_of(_args('--scf', 'df', '--scf-pivot-points-per-atom', '200'))
    ap = argparse.ArgumentParser()
    cli.add_factor_options(ap, required=False)
    assert 'pivot-points-per-atom' in ap.format_help()
    assert '200' in ap.format_help()


# ------------------------------------------- records: the count they were made at
def _decoded(o):
    if isinstance(o, dict):
        if '__nd__' in o:
            return np.array(o['__nd__'], dtype=o['dtype'])
        if '__tuple__' in o:
            return tuple(_decoded(x) for x in o['__tuple__'])
        if '__dict__' in o:
            return {_decoded(k): _decoded(v) for k, v in o['__dict__']}
    if isinstance(o, list):
        return [_decoded(x) for x in o]
    return o


def _numerics(**isdf):
    """The numerics the record's factorization was built on (G1 counts)."""
    return g1_numerics(_mol(), Numerics(isdf=dict({'auxbasis': 'cc-pvdz-ri', 'test_set': 'ao_products'}, **isdf)))


def test_a_record_written_before_the_field_resumes_at_the_default_and_is_refused_at_200():
    """tests/data/factorization_record_before_per_atom_count/water_g1.json is
    the record the code wrote for water/cc-pVDZ on G1 (1200 points, 400 a
    atom) before the field existed: it holds no per-atom count and means the constant's. (A store
    written before the rule entered the identity is refused by the rule
    whatever count is asked, so no older record needs a path of its own.)"""
    path = os.path.join(os.path.dirname(__file__), 'data', 'factorization_record_before_per_atom_count',
                        'water_g1.json')
    with open(path) as f:
        record = {k: _decoded(v) for k, v in json.load(f).items()}
    assert 'pivot_points_per_atom' not in record
    fz = FrozenFactorization.from_record(record)
    assert fz.pivot_points_per_atom is None
    assert fz.resolved_per_atom() == ISDF_PIVOT_POINTS_PER_ATOM
    fz.require_match(_numerics())
    fz.require_match(_numerics(pivot_points_per_atom=ISDF_PIVOT_POINTS_PER_ATOM))
    with pytest.raises(ValueError, match=r'per-atom pivot count asked is 200, the '
                                         r'shared factorization.s 400'):
        fz.require_match(_numerics(pivot_points_per_atom=200))


def test_a_new_record_names_the_count_it_was_made_at():
    mol = _mol()
    for asked, resolved in ((None, ISDF_PIVOT_POINTS_PER_ATOM), (200, 200)):
        numerics = _numerics() if asked is None else _numerics(pivot_points_per_atom=asked)
        fz = FrozenFactorization(mol, numerics)
        record = fz.to_record()
        assert record['pivot_points_per_atom'] == resolved
        back = FrozenFactorization.from_record(record)
        back.require_match(numerics)
        assert back.resolved_per_atom() == resolved


# ------------------------------------------------------ 5d: ISDF-K ground state
def _isdf_k(mol, numerics):
    mf = isdf_jk_with_force(dft.RKS(mol, xc='pbe0'), auxbasis='cc-pvdz-ri',
                            numerics=numerics)
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    mf.kernel()
    return mf.e_tot, np.asarray(isdf_mean_field_gradient(mf))


def test_an_isdf_k_energy_and_force_at_200_are_the_constants(monkeypatch):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER_C1, basis='cc-pvdz', verbose=0)
    scf_ = {'grid_level': 'G1', 'test_set': 'ao_products'}
    e_field, g_field = _isdf_k(mol, Numerics(scf=dict(scf_, pivot_points_per_atom=OLD),
                                             isdf=dict(test_set='ao_products',
                                                       pivot_points_per_atom=OLD)))
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)
    e_const, g_const = _isdf_k(mol, Numerics(scf=scf_, isdf={'test_set': 'ao_products'}))
    assert_same(e_field, e_const)
    assert_same(g_field, g_const, quantity='gradient')
    monkeypatch.undo()
    e_def, g_def = _isdf_k(mol, Numerics(scf=scf_, isdf={'test_set': 'ao_products'}))
    assert abs(e_def - e_const) > 1e-9      # the counts differ: 1200 against 600 points


# -------------------------------------------------- 5e: GW-BSE excited-state force
def _excited(numerics):
    def factory(m):
        mf = isdf_jk_with_force(scf.RHF(m), auxbasis='cc-pvdz-ri', numerics=numerics)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-12, 300
        mf.kernel()
        return mf
    mol = _mol()
    chain = ExcitedStateChain(mol, factory, spin='singlet', numerics=numerics)
    return chain.energy(mol)[0], np.asarray(chain.total_gradient(mol)[0]), chain.factorization.M


def test_a_gwbse_excited_state_force_at_200_is_the_constants(monkeypatch):
    warnings.simplefilter('ignore')
    base = dict(level='G1', test_set='ao_products')
    scf_ = {'grid_level': 'G1'}
    e_field, g_field, m_field = _excited(Numerics(
        isdf=dict(base, pivot_points_per_atom=OLD), scf=dict(scf_)))
    monkeypatch.setattr(ao_product_fit, 'ISDF_PIVOT_POINTS_PER_ATOM', OLD)
    e_const, g_const, m_const = _excited(Numerics(isdf=base, scf=scf_))
    assert m_field == m_const
    assert_same(e_field, e_const)
    assert_same(g_field, g_const, quantity='gradient')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
