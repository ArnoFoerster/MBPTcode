"""The solvated driver's --walk-start STATE=PATH (`python -m src.photophysics
solvated`): an S1 / T1 walk started at a given geometry. Water 6-31G, toluene
IEF-PCM, frozen 1, cc-pvdz-ri / cc-pvdz-jkfit (ADC(2)).

  1. refusals, before anything is computed: a file whose atoms are not those
     of --xyz in the same order, a malformed entry, a state other than S1 /
     T1, one named twice, one --states does not run, a missing file.
  2. record and resume: the start files' sha256 are the record's walk_start
     setting and in its resume key, so a rerun with another start (or none)
     is refused; a record made before the option existed resumes without it;
     a walk's progress stamp does not hold the setting (its start is checked
     apart).
  3. the walk (relax stubbed): it starts at the given geometry, not nudged,
     on a surface built there; in a solvent its first loop ran from S0's and
     the other spin's charges there (start_loop_starts, start_loop_kept);
     the minimum names its start (path and sha256), and 'S0 minimum' without
     the option.
  4. the emission at a minimum on a branch S0's charges do not lead to: its
     equilibrium loop starts from the walk's charges too, and the adiabatic
     energy carries 'solvation_starts_disagree' only where that loop found a
     lower solution than the one the walk's start leads to there, however far
     the walk's own G lies from it (another frozen chain).

The walks themselves (formaldehyde, gas and toluene, same minimum from a
given start as from the S0 nudge) are tests/test_solvated_walk_start_walks.py.

Run: python -m pytest -s tests/test_solvated_walk_start.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import BOHR_TO_ANGSTROM, START_NUDGE_BOHR
from src.photophysics import solvated
from tests.adc_common import ATOMS, molecule


def _write(path, atoms):
    path.write_text(f'{len(atoms)}\n\n'
                    + '\n'.join(f'{a} {x} {y} {z}' for a, (x, y, z) in atoms) + '\n')
    return str(path)


#: A bent water near ATOMS, the given start of the tests.
MOVED = [('O', (0.0, 0.0, 0.12)), ('H', (0.0, 0.78, -0.47)), ('H', (0.02, -0.75, -0.46))]


def _args(tmp_path, *extra, out='r.json'):
    argv = ['--xyz', _write(tmp_path / 'w.xyz', ATOMS), '--basis', '6-31g',
            '--environment', 'toluene', '--frozen', '1', '--saddle-check', '0',
            '--out', str(tmp_path / out), *extra]
    args = solvated._parse_args(argv)
    solvated._resolve_basis(args)
    mol0 = molecule(ATOMS)
    solvated._check_args(args, mol0)
    args.walk_starts = solvated._walk_starts(args, mol0)
    return args


def test_refusals(tmp_path):
    good = _write(tmp_path / 'good.xyz', MOVED)
    cases = {
        'not those of --xyz': _write(tmp_path / 'order.xyz', [MOVED[1], MOVED[0], MOVED[2]]),
        'not those of --xyz ': _write(tmp_path / 'less.xyz', MOVED[:2] + [('O', (1, 1, 1))]),
    }
    for match, path in cases.items():
        with pytest.raises(SystemExit, match=match.strip()):
            _args(tmp_path, '--walk-start', f'T1={path}')
    for given, match in ((good, 'STATE=PATH'), (f'S2={good}', 'one of S1, T1'),
                         ('T1=', 'STATE=PATH'), (f'T1={tmp_path}/none.xyz', 'no file')):
        with pytest.raises(SystemExit, match=match):
            _args(tmp_path, '--walk-start', given)
    with pytest.raises(SystemExit, match='T1 twice'):
        _args(tmp_path, '--walk-start', f'T1={good}', '--walk-start', f'T1={good}')
    with pytest.raises(SystemExit, match='runs no singlet'):
        _args(tmp_path, '--states', 'triplet', '--walk-start', f'S1={good}')
    args = _args(tmp_path, '--walk-start', f'T1={good}', '--walk-start', f'S1={good}')
    assert sorted(args.walk_starts) == ['S1', 'T1']
    assert np.allclose(args.walk_starts['T1']['coords_bohr'] * BOHR_TO_ANGSTROM,
                       [xyz for _, xyz in MOVED])


def test_a_changed_start_is_refused_on_resume(tmp_path):
    assert 'walk_start' in solvated.RESUME_KEY
    one = _write(tmp_path / 'one.xyz', MOVED)
    other = _write(tmp_path / 'other.xyz', [(a, tuple(np.add(x, 0.01))) for a, x in MOVED])
    given = _args(tmp_path, '--walk-start', f'T1={one}')
    rec = solvated._start_record(given)
    assert rec['walk_start'] == {'T1': solvated._sha256(one)}
    solvated._save(rec, given.out)
    # the content counts, not the path
    copy = _write(tmp_path / 'copy.xyz', MOVED)
    assert solvated._start_record(_args(tmp_path, '--walk-start', f'T1={copy}'))
    for extra in (('--walk-start', f'T1={other}'), ('--walk-start', f'S1={one}'), ()):
        with pytest.raises(SystemExit, match='other settings'):
            solvated._start_record(_args(tmp_path, *extra))
    # a record made before the option existed walked from the S0 minimum
    plain = _args(tmp_path, out='old.json')
    older = solvated._start_record(plain)
    assert older['walk_start'] is None
    older.pop('walk_start')
    solvated._save(older, plain.out)
    assert solvated._start_record(plain)['walk_start'] is None
    with pytest.raises(SystemExit, match='other settings'):
        solvated._start_record(_args(tmp_path, '--walk-start', f'T1={one}', out='old.json'))
    # a walk's progress is stamped without it: its start is checked apart
    assert (solvated._walk_stamp(given, 'triplet')
            == solvated._walk_stamp(plain, 'triplet'))


def _excited(args, monkeypatch, X=None):
    """(the walk's start geometry, its nudge, the surface, the minimum's
    entry) of the driver's T1 walk in toluene from the S0 geometry ATOMS,
    relax stubbed to return its start."""
    seen = {}

    def stub(surf, at, nudge=0, **kw):
        seen.update(at=at.atom_coords(), nudge=nudge, surf=surf)
        return at, dict(converged=True, cycles=0, opt_grad_max=0.0)
    monkeypatch.setattr(solvated, 'relax', stub)
    monkeypatch.setattr(solvated, '_geom', lambda m: m.atom_coords().tolist())
    monkeypatch.setattr(solvated.SolvatedSurface, 'total_energy', lambda self, m: -1.0)
    loop_kw = dict(numerics=solvated.adc2_numerics(args))
    make_field, make_state = solvated._factories(args, 'toluene', loop_kw)
    X = {} if X is None else X
    rec = {}
    solvated._excited_minimum(args, rec, X, 'T1', 'triplet', 'toluene', molecule(ATOMS),
                              make_field, make_state, loop_kw, solvated._walk_store(args))
    return seen, X['minimum']


def test_the_walk_starts_at_the_given_geometry(tmp_path, monkeypatch):
    path = _write(tmp_path / 'start.xyz', MOVED)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        seen, entry = _excited(_args(tmp_path, '--walk-start', f'T1={path}'), monkeypatch)
    want = np.array([xyz for _, xyz in MOVED]) / BOHR_TO_ANGSTROM
    assert np.allclose(seen['at'], want, atol=1e-12) and seen['nudge'] == 0
    assert np.allclose(seen['surf'].mol0.atom_coords(), want, atol=1e-12)
    assert entry['walk_start'] == {'path': os.path.abspath(path),
                                   'sha256': solvated._sha256(path)}
    starts = {s['start'] for s in entry['start_loop_starts']}
    print(f"start loops: {entry['start_loop_starts']}, kept {entry['start_loop_kept']}")
    assert starts == {'default', 'partner'}
    assert all(s['converged'] for s in entry['start_loop_starts'])
    assert entry['start_loop_kept'] in starts
    # a start kept by the jitter of G alone is S0's solution, not flagged
    G = {s['start']: s['G'] for s in entry['start_loop_starts']}
    assert (('walk_start_non_default' in entry['flags'])
            == (G['default'] - G['partner'] > 1e-5))


def test_without_the_option_the_walk_is_nudged_off_the_s0_minimum(tmp_path, monkeypatch):
    seen, entry = _excited(_args(tmp_path), monkeypatch)
    assert np.allclose(seen['at'], molecule(ATOMS).atom_coords(), atol=1e-12)
    assert seen['nudge'] == START_NUDGE_BOHR
    assert entry['walk_start'] == 'S0 minimum' and 'start_loop_starts' not in entry


@pytest.mark.parametrize('charges', [None, [0.1, -0.2]])
@pytest.mark.parametrize('kept,lower,caveat', [
    ('partner', 1e-3, True), ('partner', 1e-7, False), ('own', 0.0, False)])
def test_the_emission_starts_from_the_walks_charges(tmp_path, monkeypatch, charges,
                                                    kept, lower, caveat):
    asked, own = {}, 'default' if charges is None else 'walk'

    def vertical(make_field, make_state, kind, m, loop_kw, **kw):
        asked.update(kw)
        G = -1.0 - 5e-5
        loop = SimpleNamespace(
            start=own if kept == 'own' else kept, converged=True, energy=G,
            starts=[dict(start=own, G=G + lower, converged=True),
                    dict(start='partner', G=G if kept == 'partner' else -0.9, converged=True)])
        return dict(emission=0.1, G={'eq_state': G}, loops={'eq_state': loop},
                    flags={'eq_state': ['solvation_starts_disagree']})
    monkeypatch.setattr(solvated, 'vertical', vertical)
    args = _args(tmp_path)
    geometry = [[a, list(np.asarray(xyz) / BOHR_TO_ANGSTROM)] for a, xyz in ATOMS]
    monkeypatch.setattr(solvated, '_mol_of', lambda *a: molecule(ATOMS))
    X = {'minimum': dict(geometry=geometry, G=-1.0, flags=[],
                         **({} if charges is None else {'loop_charges': charges}))}
    solvated._emission(args, {}, {'S0': {'G': -1.1, 'flags': []}}, X, 'triplet', None, None,
                       dict(numerics=solvated.adc2_numerics(args)))
    assert asked['starts'] == (None if charges is None else {'walk': charges})
    assert ('solvation_starts_disagree' in X['adiabatic_flags']) is caveat


if __name__ == '__main__':
    sys.exit(pytest.main(['-s', __file__]))
