"""The central-difference helper every finite-difference derivative goes
through: the stencil's arithmetic, and the order the displaced values are
evaluated in, which a warm start or a cache meets them in."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.utils.finite_difference import (central_difference,
                                              central_differences,
                                              displaced_values)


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
