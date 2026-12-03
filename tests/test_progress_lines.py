"""Progress lines of a run's long stages (src.Base.progress).

  * a stage prints nothing while it is short; once due, a line names where
    the run is (the enclosing labels), the stage, its cycle and its wall
    time, and one more line when it ends; a later pass replaces the label of
    the pass before (keyed labels) instead of nesting it;
  * at most PROGRESS_MAX_LINES lines a stage, however long it runs;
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
from src.Base.numerics.constants import PROGRESS_MAX_LINES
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


def test_a_stage_prints_at_most_its_cap(at_once):
    lines = []
    with progress.reporting(lines.append):
        with progress.stage('scf'):
            for _ in range(3 * PROGRESS_MAX_LINES):
                progress.beat()
    assert len(lines) == PROGRESS_MAX_LINES
    assert 'done after' in lines[-1]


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
