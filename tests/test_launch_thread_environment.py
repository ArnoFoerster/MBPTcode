"""The thread environment a photophysics launch sets before numpy loads
(`photophysics.launch.set_threads`).

  * every thread variable at the count, OpenBLAS clamped to
    OPENBLAS_MAX_THREADS;
  * OMP_WAIT_POLICY at OMP_WAIT_POLICY_DEFAULT ('passive') where the
    environment names none: an active wait spins every idle OpenMP thread
    against the BLAS pool between parallel regions;
  * a policy the environment names is kept.

FAILS without the default: the policy stayed unset (OpenMP's own default).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.Base.numerics.constants import (OMP_WAIT_POLICY_DEFAULT,
                                         OPENBLAS_MAX_THREADS)
from src.photophysics.launch import THREAD_VARIABLES, set_threads


@pytest.fixture
def clean_environment(monkeypatch):
    for name in THREAD_VARIABLES + ('OPENBLAS_NUM_THREADS', 'OMP_WAIT_POLICY'):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_counts_and_the_openblas_clamp(clean_environment):
    set_threads(OPENBLAS_MAX_THREADS + 8)
    for name in THREAD_VARIABLES:
        assert os.environ[name] == str(OPENBLAS_MAX_THREADS + 8)
    assert os.environ['OPENBLAS_NUM_THREADS'] == str(OPENBLAS_MAX_THREADS)


def test_openmp_waits_passively_where_no_policy_is_named(clean_environment):
    set_threads(16)
    assert OMP_WAIT_POLICY_DEFAULT == 'passive'
    assert os.environ['OMP_WAIT_POLICY'] == 'passive'


@pytest.mark.parametrize('named', ['active', 'PASSIVE'])
def test_a_named_policy_is_kept(clean_environment, named):
    clean_environment.setenv('OMP_WAIT_POLICY', named)
    set_threads(16)
    assert os.environ['OMP_WAIT_POLICY'] == named


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
