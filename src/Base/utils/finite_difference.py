"""Central differences: the one stencil every finite-difference derivative
takes, (f(+h) - f(-h)) / (2 h), and the displaced evaluations it is taken from.

A derivative by differences is evaluated pair by pair along its axes (atoms
and components, normal modes, field directions). `displaced_values` runs every
displaced evaluation in one stated order -- axis by axis, the signs in the
order given -- which is the order a warm start or a cache meets them in, and
through a `runner` with `map`'s signature, so independent evaluations can go
to a pool; `central_difference` is the arithmetic, one expression for all.
`over_ranks` is that runner for evaluations that hold no collective of their
own: it spreads them over the ranks of the enclosing distribution and says how
far it has got.
"""
import time

import numpy as np

from src.Base import progress
from src.Base.utils.parallel.mpi_grid import current_comm, mpi_map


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


def over_ranks(name):
    """A `runner` with `map`'s signature that stripes the jobs over the ranks
    of the enclosing distribution (`mpi_map` on `current_comm()`): each job
    runs on one rank, serially (a kernel inside sees no communicator), and
    every value comes back on every rank in the jobs' order. Serial where
    there is no distribution. A value is the one the job's serial evaluation
    gives wherever its kernels promise the same bits at every rank count.

    It runs as the progress stage `name` (`Base.progress`): its cycle is the
    jobs done over all ranks as this rank's count times the ranks, and its
    text the jobs in all and the seconds left at this rank's pace, so a phase
    of hours prints where it is."""
    def runner(fn, jobs):
        jobs = list(jobs)
        comm = current_comm()
        size = 1 if comm is None else comm.Get_size()
        rank = 0 if comm is None else comm.Get_rank()
        share = len(range(rank, len(jobs), size))
        with progress.stage(name) as stage:
            start, done = time.perf_counter(), [0]

            def counted(job):
                value = fn(job)
                done[0] += 1
                pace = (time.perf_counter() - start) / done[0]
                ranks = '1 rank' if size == 1 else f'{size} ranks'
                stage.tick(min(len(jobs), done[0] * size),
                           f'of {len(jobs)} over {ranks}, about '
                           f'{pace * (share - done[0]):.0f} s left')
                return value

            return mpi_map(counted, jobs, comm)
    return runner
