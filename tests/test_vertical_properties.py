"""The property set of the vertical stage and of the walks' minima
(--properties).

Gates:
  * --properties energies runs no spin-orbit pass and no coupling (both stubbed
    to fail), keeps the energies, oscillator strengths and dipoles, and its
    energies are the full property set's (formaldehyde LRC-wPBEh/cc-pVDZ,
    ISDF-K GH, the pole model, R0 the input geometry);
  * the s1 and t1 minima under --properties energies (the walk stubbed to
    stop where it starts) ask their evaluation for no interstate numerator
    and no element response, run no derivative coupling, spin-orbit pass or
    element request (stubbed to fail), and keep their energies and
    oscillator strengths;
  * the vert, s1 and t1 stamps carry 'properties' only away from 'all', so
    every earlier record keeps its stamp and no stored walk of one set is
    read by the other;
  * a stage that reads the spin-orbit table or a coupling (vib, rate) is
    refused before any SCF under --properties energies; the walks are not.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.gradients.gwbse import derivative_coupling
from src.gradients.gwbse.state_manifold import StateManifold
from src.photophysics import stages
from src.photophysics.records import StageRefused
from src.photophysics.stages import run_tadf
from tests.photophysics_cases import declaration, refusing, run_in

ENERGIES = ('--properties', 'energies', '--r0', 'input', '--qp-states',
            'admitted')


def vert(tmp_path, *extra):
    d = declaration(*extra)
    return run_tadf(d, run_in(tmp_path, d).store, max_memory=4000,
                    stages=('vert',))['vert']


def test_energies_skip_the_spin_orbit_pass(tmp_path, monkeypatch):
    full = vert(tmp_path / 'all', '--r0', 'input', '--qp-states', 'admitted')
    assert full['solvation'] == 'gas'   # R0's medium, as the s1 and t1 records say
    monkeypatch.setattr(stages, 'spin_orbit_couplings',
                        refusing('the spin-orbit pass ran'))
    monkeypatch.setattr(stages, 'analytic_coupling',
                        refusing('a coupling ran'))
    monkeypatch.setattr(stages, 'analytic_ground_coupling',
                        refusing('a ground coupling ran'))
    rec = vert(tmp_path / 'energies', *ENERGIES)
    props = rec['props']
    for name in ('socme', 'soc_v0', 'd_ground', 'nac', 'soc_dv_cart'):
        assert props[name] is None, name
    assert np.allclose(props['f_osc'], full['props']['f_osc'], atol=1e-10)
    for name, w in full['props']['omega'].items():
        assert props['omega'][name] == pytest.approx(w, abs=1e-10), name


def test_the_walks_minima_skip_the_couplings(tmp_path, monkeypatch):
    for name in ('configuration_coupling', 'ov_coupling'):
        monkeypatch.setattr(derivative_coupling, name,
                            refusing(f'a derivative coupling ran ({name})'))
    for name in ('spin_orbit_couplings', 'analytic_coupling',
                 'analytic_ground_coupling', 'element_requests'):
        monkeypatch.setattr(stages, name, refusing(f'{name} ran'))
    asked = []
    evaluate = StateManifold.evaluate

    def recorded(self, *a, couplings=(), elements=None, **k):
        asked.append((tuple(couplings), elements))
        return evaluate(self, *a, couplings=couplings, elements=elements, **k)
    monkeypatch.setattr(StateManifold, 'evaluate', recorded)
    walked = []

    def stop_where_it_starts(run_, stage, surface, start, resume,
                             hess_init=None):
        walked.append(stage)
        info = {'converged': True, 'cycles': 0, 'history': [],
                'energy': None, 'opt_grad_max': 0.0, 'status': 'converged',
                'numerical_flags': {}}
        return start, info, 0, surface
    monkeypatch.setattr(stages, 'walked_minimum', stop_where_it_starts)
    d = declaration(*ENERGIES)
    out = run_tadf(d, run_in(tmp_path, d).store, max_memory=4000,
                   stages=('vert', 's1', 't1'))
    assert walked == ['s1', 't1']
    # every evaluation of the run, R0's and each minimum's, asks for no
    # interstate numerator and no element response
    assert asked and all(a == ((), None) for a in asked), asked
    for stage in ('s1', 't1'):
        props = out[stage]['props']
        for name in ('socme', 'soc_v0', 'd_ground', 'nac', 'soc_dv_cart'):
            assert props[name] is None, (stage, name)
        assert np.all(np.isfinite(props['f_osc'])), stage
        assert all(np.isfinite(w) for w in props['omega'].values()), stage


def test_the_stamp(tmp_path):
    full = run_in(tmp_path / 'a', declaration()).stamp.stamps
    part = run_in(tmp_path / 'e', declaration(*ENERGIES)).stamp.stamps
    for stage in ('vert', 's1', 't1'):
        assert 'properties' not in full[stage], stage
        assert part[stage]['properties'] == 'energies', stage


@pytest.mark.parametrize('stage', ['vib', 'rate'])
def test_a_stage_reading_couplings_is_refused(tmp_path, stage):
    d = declaration(*ENERGIES)
    with pytest.raises(StageRefused, match='--properties energies'):
        run_tadf(d, run_in(tmp_path, d).store, max_memory=4000,
                 stages=('vert', stage))


def test_the_walks_are_not_refused():
    stages.refuse_energy_stages(declaration(*ENERGIES),
                                ('s0', 'hess', 'vert', 's1', 't1'))
