"""A stopped scheme-B walk resumes (formaldehyde cc-pVDZ in toluene as in
test_photophysics_scheme_b_stages, no refreeze, scheme-b-noneq): a T1 walk
stopped after its first accepted step is resumed by the next launch where it
stood, on the surface its checkpoint recorded (no `restarted_from`: not a
new walk; `test_scheme_b_resume_restores_surface` checks the steps), and
reaches the minimum of G_neq(T1 | S0), the surface it walks;
its energies are that walk's (T1 in S0's slow charges at its minimum, S0 in
its own equilibrium there). On the DF mean field and on ISDF-K.

Run: python -m pytest tests/test_photophysics_scheme_b_restart.py
"""
import pytest

from src.photophysics import stages
from src.photophysics.stages import run_tadf
from src.photophysics.store import Store
from tests.photophysics_cases import FORMALDEHYDE_B, Stop, declaration, scf_route


@pytest.mark.parametrize('route', ['df', 'isdf'])
def test_a_stopped_walk_restarts_from_its_last_step(tmp_path, monkeypatch,
                                                     route):
    d = declaration(*FORMALDEHYDE_B, '--refreeze', '0', '--solvent-scheme',
                    'scheme-b-noneq', '--relaxed-solvation', 'nonequilibrium',
                    *scf_route(route, 900))
    run_tadf(d, Store(tmp_path, d), max_memory=4000,
             stages=('s0', 'hess', 'vert', 's1'))
    original = stages.Run.write

    def stop_after_one(self, name, record):
        original(self, name, record)
        if name == 't1_progress' and len(record['state']['history']) >= 2:
            raise Stop
    monkeypatch.setattr(stages.Run, 'write', stop_after_one)
    with pytest.raises(Stop):
        run_tadf(d, Store(tmp_path, d), max_memory=4000, stages=('t1',))
    monkeypatch.setattr(stages.Run, 'write', original)
    t1 = run_tadf(d, Store(tmp_path, d), max_memory=4000,
                  stages=('t1',))['t1']
    assert t1.get('restarted_from') is None
    assert t1['converged']
    # scheme-b-noneq: T1 at its minimum in S0's slow charges, S0 in its own
    # equilibrium there, so omega(T1) is the absorption at the T1 minimum
    assert t1['props']['energy']['T1'] == t1['G_neq']
    assert t1['props']['e0'] == t1['G_eq_S0']
    assert t1['solvent_scheme'] == 'scheme-b-noneq'
    assert t1['solvation'] == 'nonequilibrium'
