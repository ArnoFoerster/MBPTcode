"""Central differences: the one stencil every finite-difference derivative
takes, (f(+h) - f(-h)) / (2 h), and the displaced evaluations it is taken from.

A derivative by differences is evaluated pair by pair along its axes (atoms
and components, normal modes, field directions). `displaced_values` runs every
displaced evaluation in one stated order -- axis by axis, the signs in the
order given -- which is the order a warm start or a cache meets them in, and
through a `runner` with `map`'s signature, so independent evaluations can go
to a pool; `central_difference` is the arithmetic, one expression for all.
"""
import numpy as np


def central_difference(plus, minus, step):
    """(plus - minus) / (2 step): the central difference of the values at
    +step and -step, numbers or arrays (`step` broadcast against them)."""
    return (plus - minus) / (2.0 * step)


def displaced_values(value_at, axes, signs=(+1, -1), runner=map):
    """{(axis, sign): value_at((axis, sign))} for every axis in `axes` and
    every sign in `signs`, evaluated by `runner` axis by axis, the signs in
    the order given."""
    jobs = [(axis, sign) for axis in axes for sign in signs]
    return dict(zip(jobs, runner(value_at, jobs)))


def central_differences(value_at, axes, step, signs=(+1, -1), runner=map):
    """(slopes, values): the central difference along each axis of `axes`, in
    their order, of `displaced_values`' values, which come back beside them.
    step: one number, or one per axis."""
    axes = list(axes)
    steps = [step] * len(axes) if np.ndim(step) == 0 else list(step)
    values = displaced_values(value_at, axes, signs, runner)
    return ([central_difference(values[(a, +1)], values[(a, -1)], h)
             for a, h in zip(axes, steps)], values)
