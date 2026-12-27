"""Krylov solves whose operator is a collective: rank 0 iterates, the other
ranks serve its operator applications until a sentinel.

An operator built on distributed Fock pieces reduces over the ranks inside
every application. If each rank iterated on its own arithmetic, a rank that
converged one iteration earlier would leave the others waiting inside a
reduction. Here rank 0 alone decides the next vector and when to stop: it
broadcasts each vector before applying it, the others apply the same vector
with it, and rank 0's solution is replicated to every rank.
`lgmres_root_driven` drives scipy's lgmres this way; `root_driven_solve`
drives any solver on blocks of vectors, or a serial step with no operator
whose stop or refusal must be rank 0's. The single-process GMRES of the
coupled-cluster solvers, with its Krylov vectors in host or file-mapped
rows, is `Solvers.gmres`.

An operator whose round-off floor lies above the requested tolerance stalls
lgmres there: the outer cycles restart on a residual that is mostly the
operator's round-off, and the solve can run to its iteration ceiling. `lgmres_root_driven(stall=)` stops
such a solve once its true residual is below a bar the caller accepts and an
outer cycle ends with either sign of the floor (`Stall`):
  * the residual is, by a given share, the difference between the operator on
    the cycle's step and the same product combined from the Krylov vectors
    (`floor_share`): the residual is mostly the operator's error on the
    vectors of this cycle. The next cycle could still end lower, by chance of
    the round-off or where the error does not grow with the vector (an
    absolute screening threshold). The solve gives that up, on a residual of
    at most `ratio` times the bar: above that this sign does not count. The
    norm is the residual's own: in the preconditioned one, the error on a
    single small denominator hides residuals that still fall;
  * the cycle lowered the residual by less than a given ratio.

A floor above that bar shows in the same departure. There the residual of a
restart is the operator's round-off on the new iterate: it moves up and down
from one restart to the next, and a lower one is chance. The solve ends at the
first restart whose residual is above `gain` times the lowest before it and,
by the same share, that departure, and returns the iterate of the lowest
residual. Where the residual is a new lowest, the departure itself has to be
above the bar: below it the next restarts can still reach the bar. A solve
that lowers its residual by that factor at every restart is not ended, nor one
whose residual is unfinished work of the solver (a small share), however
slowly it falls.

The number of operator applications is bounded by a ceiling, read at every
restart; there too the iterate of the lowest residual is returned.

The true residual is the one lgmres itself forms at the start of every outer
cycle, and the combined product the one it keeps for its next cycle, so the
checks cost no operator application and leave every iterate unchanged to the
bit.
"""
from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, lgmres

from src.Base.step_failed import StepFailed
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, distributed,
                                              replicate)


def lgmres_root_driven(matvec, rhs, precond, atol, maxiter, comm=None,
                       stall=None, report=None):
    """(x, info) of scipy's lgmres on matvec x = rhs, preconditioned by
    `precond`, with `rtol=0` and `atol`; rank 0's on every rank.

    maxiter: the most operator applications, read at every restart, so that
        the last outer cycle may pass it; info is then their number.
    stall: None, or the `Stall` by which the solve also ends, with info 0.
    report: None, or called on rank 0 at every restart with its number, the
        operator applications so far and the true residual.

    Serially, and on a world of one, this is scipy's call. What rank 0
    raises is raised on every rank, with rank 0's reason attached.
    """
    comm = current_comm() if comm is None else comm
    n = int(np.size(rhs))
    precond_op = LinearOperator((n, n), matvec=precond)
    if comm is None or comm.Get_size() == 1:
        return _lgmres(matvec, rhs, precond_op, atol, maxiter, stall, report)
    if comm.Get_rank() != 0:
        return _follow_root(matvec, n, comm)

    def announced(v):
        v = np.array(v, dtype=float, order='C')
        broadcast(True, comm)
        replicate(v, comm=comm)
        return matvec(v)

    try:
        x, info = _lgmres(announced, rhs, precond_op, atol, maxiter, stall,
                          report)
    except Exception as exc:
        broadcast(None, comm)
        broadcast(('error', _error_payload(exc)), comm)
        raise
    broadcast(None, comm)
    broadcast(('ok', int(info)), comm)
    x = np.array(x, dtype=float, order='C')
    replicate(x, comm=comm)
    return x, int(info)


#: |difference| of two unit vectors taken for the same step: x_after - x_before
#: carries the round-off of x, which a small late step feels most
STEP_MATCH = 1e-3


class Stall(NamedTuple):
    """The solve ends at the first outer cycle whose true residual is above its
    tolerance, at most `bar`, and either above `ratio` times the previous
    cycle's or, where it is at most `ratio` times `bar`, made up to at least
    `share` of the operator's departure from the Krylov vectors
    (`floor_share`; module docstring). It also ends, on the iterate of its
    lowest residual, at the first outer cycle whose residual is above `bar`,
    above `gain` times the lowest before it, and by `share` that departure;
    where it is below that lowest, the departure has to be above `bar` too.

    denominators: what the preconditioner divides by; None leaves the tests
        on the departure out.
    gain: None leaves the end above `bar` out."""
    bar: float
    ratio: float
    share: float = np.inf
    denominators: np.ndarray = None
    gain: float = None


class _Stopped(Exception):
    """The solve ends at a restart, on the iterate `x` with `info`."""

    def __init__(self, x, info=0):
        super().__init__('stopped')
        self.x, self.info = np.array(x), info


def floor_share(steps, dx, adx, residual, denominators):
    """|A dx - |dx| m w| / |residual|: how much of the residual is the departure
    of the operator from the Krylov vectors on the last cycle's step dx, w
    their combination for the preconditioned operator on dx / |dx| and m the
    denominators, which take it back to the residual's own norm.

    steps: scipy's `outer_v`, whose last entry is (dx / |dx|, w). What scipy
    keeps there is its own affair: 0.0, no departure seen, where the entry is
    missing, has another form or does not belong to dx."""
    size = np.linalg.norm(dx)
    try:
        unit, product = (np.asarray(v, float).ravel() for v in steps[-1])
    except (IndexError, TypeError, ValueError):
        return 0.0
    if (not size or unit.shape != dx.shape or product.shape != dx.shape
            or np.linalg.norm(unit - dx / size) > STEP_MATCH):
        return 0.0
    departure = adx - size * np.ravel(denominators) * product
    return float(np.linalg.norm(departure) / np.linalg.norm(residual))


def _lgmres(matvec, rhs, precond_op, atol, maxiter, stall, report=None):
    """scipy's lgmres with `rtol=0`, ended early by `stall` or by the ceiling
    `maxiter` on the operator applications (module docstring): lgmres forms
    the true residual from matvec(x) just before it calls back with x, so the
    callback reads that residual off the last application instead of applying
    the operator again; the last entry of `outer_v` is the cycle's step dx and
    the preconditioned A dx combined from the Krylov vectors, both over
    |dx|."""
    n = int(np.size(rhs))
    last, steps, applied = [None, None], [], 0
    before, lowest, restart = None, (np.inf, None), 0

    def recorded(v):
        nonlocal applied
        applied += 1
        out = matvec(v)
        last[0], last[1] = np.array(v, dtype=float).ravel(), out
        return out

    def check(xk):
        nonlocal before, lowest, restart
        if last[0] is None or not np.array_equal(last[0], np.ravel(xk)):
            return
        x, ax = last[0], np.array(last[1], dtype=float).ravel()
        r = float(np.linalg.norm(ax - rhs))
        first = before is None
        so_far = lowest[0]
        if r < so_far:
            lowest = r, x
        if not first:
            restart += 1
            if report is not None:
                report(restart, applied, r)
        if not first and r > atol:
            r_before, x_before, ax_before = before

            def departure():
                if stall.denominators is None:
                    return 0.0
                share = floor_share(steps, x - x_before, ax - ax_before,
                                    ax - rhs, stall.denominators)
                return share * r if share >= stall.share else 0.0
            if stall is not None and r <= stall.bar:
                if r > stall.ratio * r_before or (
                        r <= stall.ratio * stall.bar and departure()):
                    raise _Stopped(x)
            elif (stall is not None and stall.gain is not None
                  and r > stall.gain * so_far
                  and departure() > (stall.bar if r < so_far else 0.0)):
                raise _Stopped(lowest[1])
            if applied >= maxiter:
                raise _Stopped(lowest[1], applied)
        before = r, x, ax

    # without a dtype scipy finds it by one more application
    op = LinearOperator((n, n), matvec=recorded, dtype=float)
    try:
        return lgmres(op, rhs, M=precond_op, rtol=0.0, atol=atol,
                      maxiter=maxiter, callback=check, outer_v=steps)
    except _Stopped as stop:
        return stop.x, stop.info


def root_driven_solve(solve, apply=None, rows=0, comm=None):
    """`solve(act)` on rank 0 alone, `act` being its only route to the
    collective `apply`; rank 0's result, or its exception, on every rank.

    A solver run replicated decides from its own arithmetic when to stop and
    which directions to add, and threaded BLAS on two nodes does not agree to
    the bit: a rank that stops early leaves the others waiting in a
    reduction, and one rank's refusing residual check aborts the job. A
    `lockstep` on a solver's inputs and outputs cannot pair its iteration
    counts. Here only rank 0 iterates; each block it applies is announced
    (width, then block) and applied on every rank, which serve until the
    sentinel.

    apply: the collective action, (rows, k) to (rows, k), called on every
           rank with rank 0's block; None for a step with nothing collective
           inside (`act` is then None).
    solve: a serial solver calling nothing collective but `act`; its return
           value is pickled to the other ranks, so keep it to the solution.
           It runs in a serial region (`distributed(None)`), and `act` in
           the caller's, so a kernel inside it that falls back to
           `current_comm()` stays on rank 0 instead of pairing with the
           other ranks' broadcasts: the shared Casida Davidson's
           pair-row loop locksteps its subspace solution on the current comm,
           and under the ranks its first cycle's lockstep met the workers'
           wait for a block (the fragment partition's full-BSE block
           solve, real MPI: hung past 2.5 h; simulated ranks: a worker
           unpacked None).
    Serially, and on a world of one, this is `solve(apply)`.
    """
    comm = current_comm() if comm is None else comm
    if comm is None or comm.Get_size() == 1:
        return solve(apply)
    if comm.Get_rank() != 0:
        while True:
            width = broadcast(None, comm)
            if width is None:
                break
            x = np.empty((rows, width))
            replicate(x, comm=comm)
            apply(x)
        status, payload = broadcast(None, comm)
        if status != 'ok':
            raise _root_error(payload, 'rank 0 raised inside a root-driven '
                              'solve, so this rank has no result')
        return payload

    outer = current_comm()

    def act(x):
        x = np.array(np.reshape(x, (rows, -1)), dtype=float, order='C')
        with distributed(outer):
            broadcast(x.shape[1], comm)
            replicate(x, comm=comm)
            return apply(x)
    try:
        with distributed(None):
            result = solve(None if apply is None else act)
    except Exception as exc:
        broadcast(None, comm)
        broadcast(('error', _error_payload(exc)), comm)
        raise
    broadcast(None, comm)
    broadcast(('ok', result), comm)
    return result


#: The errors of rank 0 a caller may answer (a walk shortens its step or ends
#: with its record): the other ranks raise the same class, so that it is one
#: event on all of them (`mpi_grid.agreed`).
_ROOT_ERRORS = {'StepFailed': StepFailed, 'LinAlgError': np.linalg.LinAlgError,
                'ArithmeticError': ArithmeticError}


def _error_payload(exc):
    """(the name in _ROOT_ERRORS or None, the text) of rank 0's error."""
    kind = next((k for k, c in _ROOT_ERRORS.items() if isinstance(exc, c)), None)
    return kind, f'{type(exc).__name__}: {exc}'


def _root_error(payload, what):
    """The error of a rank that followed rank 0 into its failure."""
    kind, text = payload
    return _ROOT_ERRORS.get(kind, RuntimeError)(f'{what}: {text}')


def _follow_root(matvec, n, comm):
    """A worker's side: apply rank 0's vectors until the sentinel, then take
    rank 0's (x, info), or raise what rank 0 raised."""
    while broadcast(None, comm) is not None:
        v = np.empty(n)
        replicate(v, comm=comm)
        matvec(v)
    status, payload = broadcast(None, comm)
    if status != 'ok':
        raise _root_error(payload, 'rank 0 raised inside the root-driven '
                          'lgmres, so this rank has no solution')
    x = np.empty(n)
    replicate(x, comm=comm)
    return x, payload
