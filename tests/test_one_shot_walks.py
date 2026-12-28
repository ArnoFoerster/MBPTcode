"""The walks of a photophysics run in the one-shot state-specific scheme
(`--solvent-scheme one-shot-ss`): formaldehyde cc-pVDZ in toluene as in
test_photophysics_scheme_b_stages, the DF mean field, energies alone.

The stages s0, s1 and t1 run and no other loop does: no state-specific
vertical, no triplet above. A minimum's energy is the scheme's G there, its
omega the emission, its e0 their difference; a T1 walk stopped after its
first steps goes on from its checkpoint to the same minimum; another launch
reads every stage back.

The force of the run's own surface on the interpolated-exchange mean field, the
command line's default, is the five-point difference of its energy, S1 and T1 of
water (`scheme_b_force_gate`). The bar is ten times the gate's: the excitation
energy is first order in S0's charges, converged to 1e-9 e, where the
state-specific loop's free energy is second order.

Run: python -m pytest tests/test_one_shot_walks.py
"""
import numpy as np
import pytest

from src.Base.numerics.constants import HARTREE_TO_EV
from src.environments.solvent_vocabulary import ONE_SHOT
from src.photophysics import stages
from src.photophysics.stages import run_tadf
from src.photophysics.store import Store
from tests.photophysics_cases import (FORMALDEHYDE_B, Stop, declaration,
                                      refusing)
from tests.scheme_b_force_gate import FORCE_BAR, force_gate

STAGES = ('s0', 's1', 't1')


@pytest.mark.parametrize('kind', ['singlet', 'triplet'])
def test_the_force_on_the_interpolated_exchange(tmp_path, kind):
    force_gate(tmp_path, 'water', 'isdf', ONE_SHOT, 'tda', kind,
               bar=10 * FORCE_BAR)


def test_the_walks_and_their_records(tmp_path, monkeypatch):
    d = declaration(*FORMALDEHYDE_B, '--solvent-scheme', ONE_SHOT,
                    '--properties', 'energies')
    monkeypatch.setattr(stages.state_specific, 'vertical', refusing(
        'the scheme has no loop of an excited state'))
    monkeypatch.setattr(stages, 'triplets_above', refusing(
        'the scheme walks one triplet'))

    def launch(names):
        return run_tadf(d, Store(tmp_path, d), max_memory=4000, stages=names)
    out = launch(('s0', 's1'))
    original = stages.Run.write

    def stop_after_two(self, name, record):
        original(self, name, record)
        if name == 't1_progress' and len(record['state']['history']) >= 2:
            raise Stop
    monkeypatch.setattr(stages.Run, 'write', stop_after_two)
    with pytest.raises(Stop):
        launch(('t1',))
    monkeypatch.setattr(stages.Run, 'write', original)
    out.update(launch(('t1',)))
    for stage, key in (('s1', 'S1'), ('t1', 'T1')):
        rec = out[stage]
        props, energies = rec['props'], rec['one_shot']
        assert rec['converged'] and rec['solvent_scheme'] == ONE_SHOT
        assert rec['solvation'] == 'equilibrium'
        assert 'triplets_above' not in rec and 'emission_G' not in rec
        assert props['energy'][key] == rec['G_eq'] \
            == energies['equilibrium']['G']
        assert props['omega'][key] == pytest.approx(energies['emission'],
                                                    abs=1e-12)
        assert rec['emission_eV'] == energies['emission'] * HARTREE_TO_EV
        assert rec['G_eq_S0'] == energies['G_0'] < rec['G_eq']
        # the walk's last step stands on the surface the record was read on
        assert abs(rec['e_walk'] - rec['G_eq']) < 1e-6
        assert {entry['mode'] for entry in rec['loop_log']} == {'full'}
    assert out['t1']['G_eq'] < out['s1']['G_eq']
    # a resumed walk is not a new one
    assert out['t1'].get('restarted_from') is None

    monkeypatch.setattr(stages.SolvatedSurface, 'total_energy', refusing(
        'a stored walk was evaluated again'))
    again = launch(STAGES)
    for stage in ('s1', 't1'):
        assert again[stage]['G_eq'] == out[stage]['G_eq']
        assert np.array_equal(again[stage]['props']['coords_bohr'],
                              out[stage]['props']['coords_bohr'])
