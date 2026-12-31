"""Progress lines of a run's long stages (src.Base.progress).

  * a stage prints nothing while it is short; once due, a line names where
    the run is (the enclosing labels), the stage, its cycle and its wall
    time, and one more line when it ends; a later pass replaces the label of
    the pass before (keyed labels) instead of nesting it;
  * a cycle given to `Stage.report` prints its line at once in a stage that
    has run PROGRESS_FIRST_SECONDS, and none in a shorter one; an
    orbital-response solve reports every restart so;
  * the wait between two lines of a stage grows by PROGRESS_GROWTH a line up
    to PROGRESS_LONGEST_SECONDS, and the lines do not stop while it runs;
  * with no sink installed, nothing is printed and nothing runs;
  * the heartbeat thread runs inside `reporting` and stops after it;
  * an SCF (H2/cc-pVDZ, RHF) inside the 'scf' stage reports its cycle
    through `SCFHistory`, in as many cycles as the same SCF with no progress
    lines at all, and with its energy, orbital energies and density to
    SAME_SCF_BAR (rounding; conv_tol is 1e-12).

Run: python -m pytest -q tests/test_progress_lines.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base import progress
from src.Base.numerics.constants import (PROGRESS_EVERY_SECONDS,
                                         PROGRESS_GROWTH,
                                         PROGRESS_LONGEST_SECONDS)
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf import cphf
from src.Base.pyscf.scf_convergence import SCFHistory


@pytest.fixture
def at_once(monkeypatch):
    """Every heartbeat is due at once, and the thread never beats on its own
    (the test beats by hand)."""
    monkeypatch.setattr(progress, 'PROGRESS_FIRST_SECONDS', 0.0)
    monkeypatch.setattr(progress, 'PROGRESS_EVERY_SECONDS', 0.0)
    monkeypatch.setattr(progress, 'PROGRESS_POLL_SECONDS', 3600.0)


def test_a_long_stage_says_where_it_is(at_once):
    lines = []
    with progress.reporting(lines.append):
        with progress.where('t1', key='stage'), \
                progress.where('refreeze pass 1', key='refreeze'):
            with progress.stage('gw/qp') as s:
                s.tick(2, '40 states')
                progress.beat()
            with progress.where('refreeze pass 2', key='refreeze'):
                with progress.stage('bse', '6 roots'):
                    progress.beat()
    assert lines[0].startswith('progress t1 / refreeze pass 1: gw/qp cycle 2,')
    assert 'running for' in lines[0] and '(40 states)' in lines[0]
    assert 'done after' in lines[1]
    assert lines[2].startswith('progress t1 / refreeze pass 2: bse 6 roots,')
    assert len(lines) == 4


def test_a_short_stage_prints_nothing():
    lines = []
    with progress.reporting(lines.append):
        with progress.stage('scf'):
            progress.beat()
    assert lines == []


def test_a_reported_cycle_prints_its_line(at_once):
    lines = []
    with progress.reporting(lines.append):
        with progress.stage('orbital response') as s:
            s.report(1, '28 applications')
            s.report(2, '39 applications')
    assert [line.split(',')[0] for line in lines] == [
        f'progress: orbital response cycle {k}' for k in (1, 2, 2)]
    assert '(28 applications)' in lines[0] and 'done after' in lines[2]


def test_a_reported_cycle_of_a_short_stage_prints_nothing():
    lines = []
    with progress.reporting(lines.append):
        with progress.stage('orbital response') as s:
            s.report(1, '28 applications')
    assert lines == [] and (s.cycle, s.text) == (1, '28 applications')


def test_an_orbital_response_solve_reports_its_restarts(at_once):
    rng = np.random.default_rng(4)
    d = np.linspace(1.0, 5.0, 30)
    a = np.diag(d) + 0.05 * rng.standard_normal((30, 30))
    lines = []
    with progress.reporting(lines.append):
        cphf.solve_operator(lambda v: a @ v, rng.standard_normal(30), d,
                            Numerics())
    assert lines[0].startswith('progress: orbital response cycle 1, running')
    assert 'applications, residual' in lines[0]
    assert 'accepted below' in lines[0] and 'done after' in lines[-1]


def test_the_wait_between_lines_grows_and_the_lines_do_not_stop(monkeypatch):
    """A clock the test moves: the lines of a stage that runs for days come at
    the geometric waits up to the longest, and keep coming."""
    clock = [0.0]
    monkeypatch.setattr(progress.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(progress, 'PROGRESS_POLL_SECONDS', 3600.0)
    lines, stamps = [], []
    with progress.reporting(lambda text: (lines.append(text),
                                          stamps.append(clock[0]))):
        with progress.stage('scf'):
            for _ in range(5 * 24 * 3600 // 5):
                clock[0] += 5.0
                progress.beat()
    waits = np.diff(stamps)
    assert len(lines) > 100, len(lines)
    assert stamps[0] == pytest.approx(progress.PROGRESS_FIRST_SECONDS, abs=5.0)
    assert waits[0] == pytest.approx(PROGRESS_EVERY_SECONDS, abs=5.0)
    assert waits[1] == pytest.approx(PROGRESS_EVERY_SECONDS * PROGRESS_GROWTH,
                                     abs=5.0)
    assert (np.diff(waits[:10]) > 0).all()
    assert waits.max() <= PROGRESS_LONGEST_SECONDS + 5.0
    # (the last line is the stage's own end)
    assert waits[-2] == pytest.approx(PROGRESS_LONGEST_SECONDS, abs=5.0)


def test_without_a_sink_nothing_is_printed_or_run(at_once):
    with progress.reporting(None):
        assert progress._STATE['thread'] is None
        with progress.stage('scf') as s:
            progress.beat()
            assert s.lines == 0


def test_the_heartbeat_runs_inside_reporting_alone():
    with progress.reporting(lambda line: None):
        thread = progress._STATE['thread']
        assert thread is not None and thread.is_alive()
    assert not thread.is_alive() and progress._STATE['sink'] is None


#: Two solves of one SCF agree to rounding: far below what any change of the
#: iterations (conv_tol 1e-12 on the energy) would leave.
SAME_SCF_BAR = 1e-13


def _rhf(history=None):
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    if history is not None:
        history.attach(mf)
    mf.kernel()
    return mf


def test_an_scf_reports_its_cycle_and_its_numbers_do_not_move(at_once):
    plain = _rhf()
    lines = []
    with progress.reporting(lines.append):
        with progress.stage('scf') as s:
            logged = _rhf(SCFHistory())
            progress.beat()
    assert s.cycle is not None and s.cycle >= 1 and '|g|' in s.text
    assert lines[0].startswith(f'progress: scf cycle {s.cycle},')
    # two solves agree to rounding, not bitwise (a reduction in another order
    # moves the last bits, and the degenerate pi orbitals turn freely within
    # their pair): the energy, the orbital energies and the density, which no
    # such turn changes, to SAME_SCF_BAR
    assert logged.cycles == plain.cycles
    assert abs(logged.e_tot - plain.e_tot) < SAME_SCF_BAR
    assert np.abs(logged.mo_energy - plain.mo_energy).max() < SAME_SCF_BAR
    assert np.abs(logged.make_rdm1() - plain.make_rdm1()).max() < SAME_SCF_BAR


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
