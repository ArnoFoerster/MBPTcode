"""An ISDF-vs-DF acceptance check that raises is not a failed check
(`stages.Run.accept`): the run stops with `AcceptanceCheckCrashed` and records
nothing, so a relaunch runs the check again; a check that returns a failing
verdict is recorded as one. Stand-ins for the check; no SCF runs.

Run: python -m pytest tests/test_accept_crash.py
"""
import pytest

from src.photophysics import df_check, stages
from tests.photophysics_cases import run_of


def accepting(tmp_path):
    run = run_of(tmp_path, '--df-check', '1')
    run.write('vert', {'props': {}})
    return run


def test_a_crashing_check_stops_the_run_and_records_nothing(tmp_path, monkeypatch):
    run = accepting(tmp_path)

    def crash(*_):
        raise TypeError('a coding error')

    monkeypatch.setattr(df_check, 'check_stage', crash)
    with pytest.raises(stages.AcceptanceCheckCrashed, match='TypeError: a coding error'):
        run.accept('vert')
    assert run.read('vert').get('isdf_df_check') is None
    assert not run.store.has('isdf_df_check_vert')


def test_a_failed_check_is_recorded_as_a_verdict(tmp_path, monkeypatch):
    run = accepting(tmp_path)
    monkeypatch.setattr(df_check, 'check_stage',
                        lambda *_: {'verdict': 'fail', 'reason': 'planted'})
    run.accept('vert')
    assert run.read('vert')['isdf_df_check']['verdict'] == 'fail'
    assert run.store.has('isdf_df_check_vert')
