"""The central-difference helper every finite-difference derivative goes
through: the stencil's arithmetic, and the order the displaced values are
evaluated in, which a warm start or a cache meets them in; and the runner that
spreads the displaced evaluations over the ranks and reports its progress."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

import pytest

from src.Base import progress
from src.Base.utils.finite_difference import (central_difference,
                                              central_differences,
                                              displaced_values, over_ranks)
from src.Base.utils.parallel.mpi_grid import current_comm
from src.Base.utils.parallel.simulated_comm import run_simulated


def _value(job):
    """A displaced value with its own bits per job: (job, sign) -> array."""
    k, sign = job
    return np.sin(np.arange(4.0) * (k + 1)) * sign + k / 7.0


def test_the_stencil_is_the_hand_written_one_bit_for_bit():
    rng = np.random.default_rng(7)
    plus, minus, h = rng.normal(size=5), rng.normal(size=5), 1e-3
    assert np.array_equal(central_difference(plus, minus, h),
                          (plus - minus) / (2.0 * h))


def test_values_are_evaluated_axis_by_axis_in_the_order_of_the_signs():
    seen = []

    def value_at(job):
        seen.append(job)
        return 0.0

    displaced_values(value_at, ['x', 'y'], signs=(-1.0, 1.0))
    assert seen == [('x', -1.0), ('x', 1.0), ('y', -1.0), ('y', 1.0)]


def test_a_step_per_axis_and_the_values_beside_the_slopes():
    def value_at(job):
        axis, sign = job
        return (axis + 1.0) ** 2 * sign

    slopes, values = central_differences(value_at, range(3), [0.5, 1.0, 2.0])
    assert slopes == [2.0, 4.0, 4.5]
    assert values[(2, -1)] == -9.0


def test_the_runner_evaluates_every_job():
    calls = []

    def runner(fn, jobs):
        calls.append(list(jobs))
        return [fn(j) for j in jobs]

    slopes, _ = central_differences(lambda job: job[1] * 3.0, ['a'], 0.1,
                                    runner=runner)
    assert calls == [[('a', 1), ('a', -1)]]
    assert slopes == [(3.0 - -3.0) / (2.0 * 0.1)]


def test_over_ranks_serially_is_the_builtin_map():
    serial = central_differences(_value, range(5), 1e-2)
    spread = central_differences(_value, range(5), 1e-2,
                                 runner=over_ranks('displacements'))
    assert all(np.array_equal(a, b) for a, b in zip(serial[0], spread[0]))


@pytest.mark.parametrize('size', [2, 3])
def test_over_ranks_divides_the_jobs_and_returns_every_value_everywhere(size):
    serial, _ = central_differences(_value, range(5), 1e-2)
    ran = []

    def one_rank(comm):
        rank = comm.Get_rank()

        def value_at(job):
            # each job runs on one rank, with no communicator inside
            ran.append((rank, job, current_comm()))
            return _value(job)
        slopes, _ = central_differences(value_at, range(5), 1e-2,
                                        runner=over_ranks('displacements'))
        return slopes
    out = run_simulated(one_rank, size)
    assert sorted(job for _, job, _ in ran) == sorted(
        (k, s) for k in range(5) for s in (1, -1))
    assert {rank for rank, _, _ in ran} == set(range(size))
    assert all(comm is None for _, _, comm in ran)
    for slopes in out:
        assert all(np.array_equal(a, b) for a, b in zip(slopes, serial))


def test_over_ranks_reports_the_jobs_done_and_the_time_left(monkeypatch):
    ticks = []
    real = progress.Stage.tick

    def seen(stage, cycle, text=''):
        ticks.append((stage.name, cycle, text))
        real(stage, cycle, text)
    monkeypatch.setattr(progress.Stage, 'tick', seen)
    central_differences(_value, range(3), 1e-2,
                        runner=over_ranks('soc operator displacements'))
    assert [cycle for _, cycle, _ in ticks] == [1, 2, 3, 4, 5, 6]
    assert {name for name, _, _ in ticks} == {'soc operator displacements'}
    assert ticks[0][2].startswith('of 6 over 1 rank, about ')
    assert ticks[-1][2].endswith('about 0 s left')
