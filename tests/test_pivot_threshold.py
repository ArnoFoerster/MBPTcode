"""The ISDF pivot count chosen by a threshold instead of a per-atom count.

`pivot_threshold` (isdf section of `Numerics`, --pivot-threshold): the pivoted
Cholesky of the AO-product Gram matrix stops where the largest residual
diagonal falls below this fraction of the largest diagonal of the matrix, and
the points it kept are the count. Water/cc-pVDZ on the G1 grid. Gated:

  * exactly one of the threshold, a total count and the per-atom count is
    given (a refusal otherwise, at the section and on the command line), and
    the identity names the rule, so a record of the count rule is another
    calculation;
  * the threshold run's points are the first points of a count run of that
    many, in the same order and bits, and a smaller threshold keeps more;
  * a factorization decides the count at its reference geometry and keeps
    it, with its points, at every other geometry; a rebuild decides it again
    (the refreeze); the record names the mode, the threshold and the count;
  * the orbital check applies: factors that miss an orbital density grow the
    count (twice the points held), at the front end and on a factorization,
    and the grown count is the least a rebuild takes; a count that was never
    grown is the threshold's again;
  * the named levels' floors and the per-atom rule do not apply;
  * a record of the count rule is not the threshold's and the other way
    round, and a resume refuses it; the count rule's own records carry
    nothing new.

Run: python -m pytest tests/test_pivot_threshold.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.factorization.ao_product_fit import (column_pivots,
                                                   pivoted_points)
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import ISDF_PIVOT_GROWTH
from src.Base.numerics.numerics import Numerics, default_pivot_rule
from src.gradients.rpa.factor_chain import FrozenFactorization
from src.photophysics import cli, solvated
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import g1_numerics
from tests.molecules import WATER
from tests.test_isdf_pivot_growth import AUXBASIS, BASIS, rhf

#: The thresholds of the tests: a coarse one whose count misses an orbital
#: density (and grows), and a fine one that passes at once.
COARSE, FINE = 0.3, 1e-3


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis=BASIS, verbose=0)
    return mol, rhf(mol)


def _numerics(mol, **isdf):
    return g1_numerics(mol, Numerics(isdf=dict(
        {'auxbasis': AUXBASIS, 'test_set': 'ao_products'}, **isdf)))


def _nudged(mol, shift=0.05):
    """`mol` with its first hydrogen moved by `shift` Bohr."""
    coords = mol.atom_coords().copy()
    coords[1, 1] += shift
    return gto.M(atom=[(mol.atom_symbol(i), coords[i]) for i in range(3)],
                 unit='Bohr', basis=BASIS, verbose=0)


# ------------------------------------------------------------------ input
def test_exactly_one_of_threshold_and_count_is_given():
    base = {'level': 'G1', 'test_set': 'ao_products'}
    Numerics(isdf=dict(base, pivot_threshold=1e-3))
    with pytest.raises(ValueError, match='pivot_threshold.*pivot_points_per_atom'):
        Numerics(isdf=dict(base, pivot_threshold=1e-3,
                           pivot_points_per_atom=200))
    with pytest.raises(ValueError, match='pivot_threshold.*pivot_points='):
        Numerics(isdf=dict(base, pivot_threshold=1e-3, pivot_points=800))
    for bad in (0.0, 1.0, -1e-3, 2, 'a', True):
        with pytest.raises(ValueError, match='pivot_threshold'):
            Numerics(isdf=dict(base, pivot_threshold=bad))
    with pytest.raises(ValueError, match='duchemin_blase'):
        Numerics(isdf={'level': 'G1', 'test_set': 'duchemin_blase',
                       'pivot_threshold': 1e-3})
    with pytest.raises(ValueError, match='no grid'):
        Numerics(isdf={'pivot_threshold': 1e-3})


def test_the_command_line_refuses_both(capsys):
    ap = cli.argparse.ArgumentParser()
    cli.add_factor_options(ap, required=False)
    assert 'pivot-threshold' in ap.format_help()

    def isdf(*extra):
        return cli.isdf_numerics_of(ap.parse_args(
            ['--grid-accuracy', 'G1', *extra]))

    assert isdf('--pivot-threshold', '1e-3')['pivot_threshold'] == 1e-3
    assert 'pivot_threshold' not in isdf()
    for other in (('--pivot-points', '800'), ('--pivot-points-per-atom', '200')):
        with pytest.raises(SystemExit, match='give one of the three'):
            isdf('--pivot-threshold', '1e-3', *other)
    with pytest.raises(SystemExit, match='not --isdf-test-set'):
        isdf('--pivot-threshold', '1e-3', '--isdf-test-set', 'duchemin_blase')


def test_the_identity_names_the_rule():
    """The threshold's identity is neither the per-atom rule's nor another
    threshold's; the count rule's is what it was."""
    def ident(**isdf):
        return Numerics(isdf=dict({'level': 'G1', 'test_set': 'ao_products'},
                                  **isdf)).identity()

    assert ident(pivot_threshold=1e-3) != ident()
    assert ident(pivot_threshold=1e-3) != ident(pivot_threshold=1e-4)
    assert ident(pivot_threshold=1e-3) == ident(pivot_threshold=1e-3)
    assert ident() == Numerics(isdf={'level': 'G1'}).identity()
    assert 'threshold' in default_pivot_rule(threshold=1e-3)
    assert 'floors' not in default_pivot_rule(threshold=1e-3)
    assert default_pivot_rule(200) == default_pivot_rule(200, None)


# ------------------------------------------------------------------ pivot
def test_a_threshold_run_is_the_first_points_of_a_count_run(water):
    mol, _ = water
    fz = FrozenFactorization(mol, _numerics(mol, pivot_threshold=FINE))
    counted = FrozenFactorization(mol, _numerics(mol, pivot_points=fz.M))
    assert fz.M == counted.M and fz.M < fz.parent_size
    assert np.array_equal(fz.owner, counted.owner)
    for a, b in zip(fz.pts_local, counted.pts_local):
        assert np.array_equal(a, b)
    # more points under a smaller threshold; the residual at the stop is the
    # threshold's
    finer = FrozenFactorization(mol, _numerics(mol, pivot_threshold=FINE / 10))
    assert finer.M > fz.M
    assert not fz.pivot_short and fz.pivot_mode() == 'threshold'


def test_the_threshold_stops_at_its_residual_and_a_minimum_holds_it_up(water):
    mol, _ = water
    n = _numerics(mol, pivot_threshold=FINE)
    from src.Base.factorization.ao_product_fit import parent_layout, placed
    from src.Base.factorization.separable_ri import atomic_frames
    fz = FrozenFactorization(mol, n)
    pts, owner = parent_layout(mol, fz.radii, {})
    coords = placed(mol, pts, atomic_frames(mol)[0])
    order = column_pivots(mol, coords, len(coords), n, stop_fraction=FINE)
    assert len(order) == fz.M
    held = column_pivots(mol, coords, len(coords), n, stop_fraction=FINE,
                         minimum=fz.M + 25)
    assert len(held) == fz.M + 25 and np.array_equal(held[:fz.M], order)
    # the ceiling stops it where the parent is spanned
    assert len(column_pivots(mol, coords, 40, n, stop_fraction=1e-12)) == 40


def test_a_threshold_beside_a_count_is_refused_where_points_are_pivoted(water):
    mol, _ = water
    fz = FrozenFactorization(mol, _numerics(mol, pivot_threshold=FINE))
    args = (mol, fz.radii, {}, fz.frames, None)
    with pytest.raises(ValueError, match='threshold'):
        pivoted_points(*args[:4], 100, stop_fraction=FINE)
    with pytest.raises(ValueError, match='threshold'):
        pivoted_points(*args, per_atom=200, stop_fraction=FINE)


# ------------------------------------------------------------------- walk
def test_a_walk_keeps_the_count_decided_at_its_reference(water):
    """The count is the threshold's at the reference and frozen with the
    points at the next geometries; a refreeze decides it again."""
    mol, _ = water
    fz = FrozenFactorization(mol, _numerics(mol, pivot_threshold=FINE))
    count = fz.M
    for step in (_nudged(mol, 0.03), _nudged(mol, 0.06)):
        assert len(fz.coords(step)) == count and fz.M == count
        assert fz.at_reference(step) is False
    far = _nudged(mol, 0.3)
    again = fz.rebuilt_at(far)
    assert again.pivot_threshold == FINE and again.pivot_mode() == 'threshold'
    assert again.pivots_grown is None
    # decided at that geometry: its own pivot, the same one a fresh
    # factorization there makes
    fresh = FrozenFactorization(far, _numerics(far, pivot_threshold=FINE))
    assert again.M == fresh.M and np.array_equal(again.owner, fresh.owner)


def test_the_record_names_mode_threshold_and_count(water):
    mol, _ = water
    n = _numerics(mol, pivot_threshold=FINE)
    fz = FrozenFactorization(mol, n)
    record = fz.to_record()
    assert (record['pivot_mode'], record['pivot_threshold'], record['M']) == (
        'threshold', FINE, fz.M)
    assert 'pivot_points_per_atom' not in record
    back = FrozenFactorization.from_record(record)
    back.require_match(n)
    assert back.pivot_threshold == FINE and back.M == fz.M
    with pytest.raises(ValueError, match='pivot threshold asked is 0.01'):
        back.require_match(_numerics(mol, pivot_threshold=1e-2))
    with pytest.raises(ValueError, match='shared factorization'):
        back.require_match(_numerics(mol))
    # the count rule's record is what it was: nothing of the threshold in it
    counted = FrozenFactorization(mol, _numerics(mol)).to_record()
    assert 'pivot_threshold' not in counted and 'pivot_mode' not in counted
    assert counted['pivot_points_per_atom'] == 400
    with pytest.raises(ValueError, match='shared factorization'):
        FrozenFactorization.from_record(counted).require_match(n)
    # a record from before the field reads as the count rule
    counted.pop('pivot_points_per_atom')
    assert FrozenFactorization.from_record(counted).pivot_threshold is None


def test_the_levels_floor_does_not_apply_to_a_threshold(water):
    """G1 carries a floor (a count rule's); the threshold's count is its own."""
    mol, _ = water
    n = Numerics(isdf={'level': 'G1', 'auxbasis': AUXBASIS,
                       'pivot_threshold': 0.3})
    fz = FrozenFactorization(mol, n)
    assert fz.pivots_grown is None and fz.M < 3 * 400


# ----------------------------------------------------------------- growth
def test_the_front_end_grows_a_threshold_count_that_misses_an_orbital(water):
    mol, mf = water
    n = _numerics(mol, pivot_threshold=COARSE)
    held = FrozenFactorization(mol, n).M
    timings, flags = {}, []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        grown = separable_factors(mf, mol, numerics=n, timings=timings)
    assert [f['flag'] for f in flags] == ['isdf_pivots_grown']
    assert timings['pivot_points'] == ISDF_PIVOT_GROWTH * held
    # the factors are those of the grown count asked for
    asked = separable_factors(mf, mol, numerics=_numerics(
        mol, pivot_points=ISDF_PIVOT_GROWTH * held))
    for a, b in zip(grown, asked):
        assert np.array_equal(a, b)


def test_a_factorization_grows_and_the_grown_count_is_carried(water):
    mol, _ = water
    fz = FrozenFactorization(mol, _numerics(mol, pivot_threshold=COARSE))
    held = fz.M
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fz.grow_at_reference(mol)
    assert fz.M == ISDF_PIVOT_GROWTH * held and fz.pivots_grown == fz.M
    assert fz.pivot_mode() == 'threshold' and fz.to_record()['M'] == fz.M
    # a rebuild takes at least the grown count, and the threshold's where
    # that is more
    assert fz.rebuilt_at(mol).M == fz.M
    fine = FrozenFactorization(mol, _numerics(mol, pivot_threshold=FINE),
                               pivot_floor=held)
    assert fine.M > held and fine.pivots_grown == held
    # a growth asked of the next rebuild (a refreeze)
    plain = FrozenFactorization(mol, _numerics(mol, pivot_threshold=COARSE))
    assert plain.can_grow() and plain.ask_more_points()
    assert plain.rebuilt_at(mol).M == ISDF_PIVOT_GROWTH * plain.M


# ----------------------------------------------------------------- resume
def _gwbse_args(tmp_path, *extra, out='r.json'):
    xyz = tmp_path / 'w.xyz'
    xyz.write_text('3\n\nO 0 0 0.119\nH 0 0.763 -0.477\nH 0 -0.763 -0.477\n')
    return solvated._parse_args(
        ['--xyz', str(xyz), '--basis', 'cc-pvdz', '--method', 'gwbse',
         '--environment', 'none', '--grid-accuracy', 'G1', '--saddle-check',
         '0', '--out', str(tmp_path / out), *extra])


def test_a_record_of_the_other_mode_or_threshold_is_refused_on_resume(tmp_path):
    assert 'pivot_threshold' in solvated.RESUME_KEY
    made = _gwbse_args(tmp_path, '--pivot-threshold', '1e-3')
    rec = solvated._start_record(made)
    assert rec['pivot_threshold'] == 1e-3
    solvated._save(rec, made.out)
    assert solvated._start_record(
        _gwbse_args(tmp_path, '--pivot-threshold', '1e-3'))
    for extra in (('--pivot-threshold', '1e-4'), (),
                  ('--pivot-points-per-atom', '200')):
        with pytest.raises(SystemExit, match='other settings'):
            solvated._start_record(_gwbse_args(tmp_path, *extra))
    # a record of the count rule, and one from before the option existed
    plain = _gwbse_args(tmp_path, out='count.json')
    older = solvated._start_record(plain)
    assert older['pivot_threshold'] is None
    older.pop('pivot_threshold')
    solvated._save(older, plain.out)
    assert solvated._start_record(plain)['pivot_threshold'] is None
    with pytest.raises(SystemExit, match='other settings'):
        solvated._start_record(_gwbse_args(
            tmp_path, '--pivot-threshold', '1e-3', out='count.json'))
