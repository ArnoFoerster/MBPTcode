"""The adiabatic S1 and T1 energies and dE_ST in the t1 record
(`stages.adiabatic`), written when the t1 stage ends, so a run that takes no
rate table has them. Records written by hand; nothing is evaluated.

  1. they are the rate table's numbers (`rates.adiabatic_energies`, which the
     table calls): S1 and T1 at their own minima against E_0 at R0.
  2. each names the flags of the records it stands on, by stage: dE_ST those
     of s1 and t1 alone; E_0's under scheme B those of S0's loop at R0, not
     those of an absorption.
  3. a number whose record is missing, another declaration's, a point
     stored with no properties, or without the state's energy is None, and
     the others stand.
  4. the stage's record is otherwise what it was, and a relaunch adds them to
     one written before.

Run: python -m pytest -q tests/test_adiabatic_energies_record.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import HARTREE_TO_EV
from src.photophysics import rates, stages
from tests.photophysics_cases import FORMALDEHYDE_B, run_of

E0, E_S1, E_T1 = -100.0, -99.86, -99.88
NUMBERS = {'S1_adiabatic_eV': (E_S1 - E0) * HARTREE_TO_EV,
           'T1_adiabatic_eV': (E_T1 - E0) * HARTREE_TO_EV,
           'dE_ST_adiabatic_eV': (E_S1 - E_T1) * HARTREE_TO_EV}


def props(energy_s, energy_t, e0):
    energy = {k: e for k, e in (('S1', energy_s), ('T1', energy_t))
              if e is not None}
    return {'coords_bohr': np.zeros((4, 3)), 'e0': e0, 'energy': energy,
            'omega': {k: e - e0 for k, e in energy.items()},
            'emitter': 'S1', 'reservoir': 'T1', 'dipole': np.zeros((1, 3)),
            'f_osc': np.zeros(1)}


def stored(run, *names, flags=None, vert=None):
    """The records of `names`, each with its `flags`."""
    records = {'s0': {'coords_bohr': np.zeros((4, 3))},
               'vert': dict({'props': props(-99.85, -99.86, E0)}, **(vert or {})),
               's1': {'props': props(E_S1, -99.87, -99.99)},
               't1': {'props': props(-99.84, E_T1, -99.98)}}
    for name in names:
        run.write(name, dict(records[name], numerical_flags=dict.fromkeys(
            (flags or {}).get(name, ()), 'said')))


def test_they_are_the_rate_tables_numbers(tmp_path):
    run = run_of(tmp_path)
    stored(run, 's0', 'vert', 's1', 't1')
    before = run.read('t1')
    record = stages.adiabatic(run)
    held = record.pop('adiabatic')
    assert held.pop('r0') == 'walk'
    assert held.pop('flags') == dict.fromkeys(NUMBERS, {})
    assert held == NUMBERS == rates.adiabatic_energies(E0, E_S1, E_T1)
    assert record.keys() == before.keys()
    # written once: a relaunch finds them and writes nothing
    path = run.store.path('t1')
    stamp = path.read_bytes()
    assert stages.adiabatic(run)['adiabatic']['S1_adiabatic_eV'] == \
        NUMBERS['S1_adiabatic_eV']
    assert path.read_bytes() == stamp


def test_each_names_the_flags_it_stands_on(tmp_path):
    run = run_of(tmp_path)
    stored(run, 's0', 'vert', 's1', 't1', flags={
        's0': ['walk_not_converged'], 'vert': ['scf_not_converged'],
        's1': ['saddle_check'], 't1': ['hessian_asymmetric', 'a']})
    flags = stages.adiabatic(run)['adiabatic']['flags']
    at_r0 = {'s0': ['walk_not_converged'], 'vert': ['scf_not_converged']}
    assert flags == {
        'S1_adiabatic_eV': dict(at_r0, s1=['saddle_check']),
        'T1_adiabatic_eV': dict(at_r0, t1=['a', 'hessian_asymmetric']),
        'dE_ST_adiabatic_eV': {'s1': ['saddle_check'],
                               't1': ['a', 'hessian_asymmetric']}}


def test_under_scheme_b_the_ground_energy_carries_its_own_loops_flags(tmp_path):
    run = run_of(tmp_path, *FORMALDEHYDE_B)
    stored(run, 's0', 'vert', 's1', 't1',
           flags={'vert': ['solvation_starts_disagree', 'solvation_loop_damped',
                           'scf_not_converged']},
           vert={'absorption_flags': {
               'S1': {'eq_ground': ['solvation_loop_damped']},
               'T1': {'eq_state': ['solvation_starts_disagree']}}})
    flags = stages.adiabatic(run)['adiabatic']['flags']
    assert flags['S1_adiabatic_eV'] == {
        'vert': ['scf_not_converged', 'solvation_loop_damped']}
    assert flags['dE_ST_adiabatic_eV'] == {}


def test_a_missing_record_leaves_its_numbers_out(tmp_path):
    none = dict.fromkeys(NUMBERS)
    run = run_of(tmp_path / 'no_s1')
    stored(run, 's0', 'vert', 't1')
    held = stages.adiabatic(run)['adiabatic']
    assert {k: held[k] for k in none} == dict(
        none, T1_adiabatic_eV=NUMBERS['T1_adiabatic_eV'])
    assert set(held['flags']) == {'T1_adiabatic_eV'}
    run = run_of(tmp_path / 'no_vert')
    stored(run, 's0', 's1', 't1')
    held = stages.adiabatic(run)['adiabatic']
    assert {k: held[k] for k in none} == dict(
        none, dE_ST_adiabatic_eV=NUMBERS['dE_ST_adiabatic_eV'])
    # a T1 walk that stopped where nothing could be evaluated
    run = run_of(tmp_path / 'stopped')
    stored(run, 's0', 'vert', 's1')
    run.write('t1', {'props': {'coords_bohr': np.zeros((4, 3))},
                     'end_point': 'not evaluated'})
    held = stages.adiabatic(run)['adiabatic']
    assert {k: held[k] for k in none} == dict(
        none, S1_adiabatic_eV=NUMBERS['S1_adiabatic_eV'])


def test_a_spin_a_record_was_not_solved_for_leaves_its_number_out(tmp_path):
    # an earlier launch of the singlet stages alone names a reservoir whose
    # energy it does not hold
    run = run_of(tmp_path)
    stored(run, 's0', 't1')
    for name, singlets in (('vert', props(-99.85, None, E0)),
                           ('s1', props(E_S1, None, -99.99))):
        run.write(name, {'props': singlets, 'numerical_flags': {}})
    held = stages.adiabatic(run)['adiabatic']
    assert {k: held[k] for k in NUMBERS} == NUMBERS
    bare = run_of(tmp_path / 'bare')
    stored(bare, 's0', 'vert', 's1')
    bare.write('t1', {'props': props(-99.84, None, -99.98),
                      'numerical_flags': {}})
    held = stages.adiabatic(bare)['adiabatic']
    assert held['T1_adiabatic_eV'] is held['dE_ST_adiabatic_eV'] is None
    assert held['S1_adiabatic_eV'] == NUMBERS['S1_adiabatic_eV']


def test_a_vert_record_of_another_declaration_is_left_out(tmp_path):
    other = run_of(tmp_path, *FORMALDEHYDE_B, '--loop-starts', 'single')
    stored(other, 's0', 'vert')
    run = run_of(tmp_path, *FORMALDEHYDE_B)
    stored(run, 's1', 't1')
    held = stages.adiabatic(run)['adiabatic']
    assert held['S1_adiabatic_eV'] is None
    assert held['dE_ST_adiabatic_eV'] == NUMBERS['dE_ST_adiabatic_eV']


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
