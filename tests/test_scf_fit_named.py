"""The ISDF-K mean field's fit is named wherever a run speaks or records.

Gates:
  * the header names each fit: the level's tabulated Duchemin-Blase grid
    where nothing is declared, the ao_products pivoted fit with its count
    (or the per-atom rule) where one is, and the flag that implied it where
    a pivot count was given alone;
  * the ground state's record body holds the resolved fit (`scf_fit`), so two
    records of different mean-field fits differ, and the factors' fit never
    reaches it;
  * a default run's stamps and identity do not carry the record's fields:
    the declaration's identity, every stage's stamp and the numerics'
    identity are what they were before the fit was named;
  * the CLI help of the two pivot flags says they switch the fit.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.photophysics import stages
from src.photophysics.cli import parser
from src.photophysics.declaration import scf_fit_record, scf_fit_text
from tests.photophysics_cases import declaration, run_in

TABULATED = 'tabulated Duchemin-Blase grid'


def text_of(*extra):
    return declaration(*extra).mean_field_fit


@pytest.mark.parametrize('extra, want', [
    ((), TABULATED),
    (('--scf-isdf-test-set', 'duchemin_blase'), TABULATED),
    (('--isdf-test-set', 'ao_products', '--pivot-points', '200'), TABULATED),
    (('--scf-isdf-test-set', 'ao_products', '--scf-pivot-points', '200'),
     'ao_products pivoted fit, 200 points)'),
    (('--scf-isdf-test-set', 'ao_products'),
     'ao_products pivoted fit, points by the default rule, 400 per atom, '
     '800 with an atom past neon, which counts 2)'),
    (('--scf-pivot-points', '200'),
     'ao_products pivoted fit, 200 points; implied by --scf-pivot-points)'),
    (('--scf-pivot-points-per-atom', '200'),
     'ao_products pivoted fit, points by the per-atom rule, 200 per atom; '
     'implied by --scf-pivot-points-per-atom)')])
def test_the_text_names_the_fit(extra, want):
    assert want in text_of(*extra)


def test_the_tabulated_text_names_its_level():
    d = declaration()
    level = d.numerics.scf.grid_level
    assert f'level {level})' in d.mean_field_fit


def test_the_header_holds_the_fit(monkeypatch):
    lines = []
    monkeypatch.setattr(stages, 'log', lines.append)
    grid = {'grid_points_per_atom': 1}
    for extra, want in (((), TABULATED),
                        (('--scf-pivot-points', '200'), 'implied by')):
        d = declaration(*extra)
        run = run_in(tempfile.mkdtemp(), d)
        del lines[:]
        stages.describe_run(run, ('s0',), grid)
        assert want in lines[0], lines[0]


def test_the_record_holds_the_resolved_fit():
    plain = scf_fit_record(declaration().numerics)
    assert plain['test_set'] == 'duchemin_blase'
    assert (plain['pivot_points'], plain['pivot_points_per_atom'],
            plain['implied']) == (None, None, False)
    alone = scf_fit_record(declaration('--scf-pivot-points', '200').numerics)
    assert (alone['test_set'], alone['pivot_points'], alone['implied']) == \
        ('ao_products', 200, True)
    named = scf_fit_record(declaration(
        '--scf-isdf-test-set', 'ao_products',
        '--scf-pivot-points-per-atom', '200').numerics)
    assert (named['test_set'], named['pivot_points_per_atom'],
            named['implied']) == ('ao_products', 200, False)
    assert alone != plain != named
    # the factors' fit never reaches the mean field's
    factors = declaration('--isdf-test-set', 'ao_products',
                          '--pivot-points', '200')
    assert scf_fit_record(factors.numerics) == plain
    df = scf_fit_record(declaration('--scf', 'df').numerics)
    assert df['test_set'] is None and df['route'] == 'df'


def test_a_default_run_keeps_its_stamps_and_identity():
    plain = declaration()
    factors = declaration('--isdf-test-set', 'ao_products',
                          '--pivot-points', '200')
    stamp = {k: run_in(tempfile.mkdtemp(), x).stamp.stamps['s0']
             for k, x in (('plain', plain), ('factors', factors))}
    for name in ('scf_fit', 'implied'):
        assert name not in stamp['plain']
        assert name not in stamp['plain']['scf']
    for name in ('test_set', 'pivot_points', 'pivot_points_per_atom'):
        assert name not in stamp['plain']['scf']
    assert stamp['plain']['mean_field']['name'] == \
        f'ISDF-K {plain.numerics.scf.grid_level}'
    assert 'scf_fit' not in plain.to_record()
    assert 'scf_fit' not in plain.numerics.to_record()


@pytest.mark.parametrize('flag', ['--scf-pivot-points',
                                  '--scf-pivot-points-per-atom'])
def test_the_help_says_the_flag_switches_the_fit(flag):
    action = next(a for a in parser()._actions if flag in a.option_strings)
    assert 'SWITCHES' in action.help
    assert 'tabulated Duchemin-Blase' in action.help
    assert text_of(flag, '200') != text_of()
