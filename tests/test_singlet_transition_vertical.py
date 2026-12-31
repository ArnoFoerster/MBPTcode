"""The vertical record of a scheme-B run whose singlet is named by its
transition describes the root that was picked: emitter, energies and
properties under one label, which a relaunch reads back.

Water/cc-pVDZ in toluene, a real GW-BSE vertical on the DF mean field; H-1:L
is not the lowest singlet (H:L is), and --singlet keeps its default.

Run: python -m pytest -q tests/test_singlet_transition_vertical.py
"""
import warnings

import pytest

from src.Base.numerics.constants import HARTREE_TO_EV
from src.photophysics import stages
from src.photophysics.records import label
from tests.photophysics_cases import (SCHEME_B_RUN, WATER_AUG, declaration,
                                      run_at_r0)

NAMED = (*SCHEME_B_RUN, *WATER_AUG, '--basis', 'cc-pvdz', '--r0', 'input',
         '--properties', 'energies', '--singlet-transition', 'H-1:L')


def test_the_vertical_record_describes_the_picked_singlet(tmp_path):
    run = run_at_r0(tmp_path, declaration(*NAMED))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        record = stages.scheme_b_vertical(run)
    (name, loops), = [(k, v) for k, v in record['followed_root'].items()
                      if k.startswith('S')]
    picked = loops['eq_state'][0]
    assert picked >= 1, 'the case needs a state above the lowest singlet'
    assert name == label(('singlet', picked))
    props = record['props']
    assert props['emitter'] == name and props['root'][name] == picked
    assert props['omega'][name] * HARTREE_TO_EV == pytest.approx(
        record['absorption_eV'][name], abs=1e-6)
    # the lowest singlet stands below it by their distance in one field
    assert props['omega'][name] - props['omega']['S1'] == pytest.approx(
        props['field_omega'][name] - props['field_omega']['S1'], abs=1e-10)
    again = run_at_r0(tmp_path, declaration(*NAMED))
    assert again.s_key == run.s_key == ('singlet', picked)
    assert again.couplings[0] == (('singlet', picked), ('singlet', picked + 1))
