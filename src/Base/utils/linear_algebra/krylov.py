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
The true residual is the one lgmres itself forms at the start of every outer
cycle, and the combined product the one it keeps for its next cycle, so the
check costs no operator application and leaves every iterate unchanged to the
bit.
"""
from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, lgmres

from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, distributed,
                                              replicate)


def lgmres_root_driven(matvec, rhs, precond, atol, maxiter, comm=None,
                       stall=None):
    """(x, info) of scipy's lgmres on matvec x = rhs, preconditioned by
    `precond`, with `rtol=0` and `atol`; rank 0's on every rank.

    stall: None, or the `Stall` by which the solve also ends, with info 0.

    Serially, and on a world of one, this is scipy's call. What rank 0
    raises is raised on every rank, with rank 0's reason attached.
    """
    comm = current_comm() if comm is None else comm
    n = int(np.size(rhs))
    precond_op = LinearOperator((n, n), matvec=precond)
    if comm is None or comm.Get_size() == 1:
        return _lgmres(matvec, rhs, precond_op, atol, maxiter, stall)
    if comm.Get_rank() != 0:
        return _follow_root(matvec, n, comm)

    def announced(v):
        v = np.array(v, dtype=float, order='C')
        broadcast(True, comm)
        replicate(v, comm=comm)
        return matvec(v)

    try:
        x, info = _lgmres(announced, rhs, precond_op, atol, maxiter, stall)
    except Exception as exc:
        broadcast(None, comm)
        broadcast(('error', f'{type(exc).__name__}: {exc}'), comm)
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
    (`floor_share`; module docstring).

    denominators: what the preconditioner divides by; None leaves the test on
    the departure out."""
    bar: float
    ratio: float
    share: float = np.inf
    denominators: np.ndarray = None


class _Stalled(Exception):
    """An outer cycle that ends on the operator's floor, with its iterate."""

    def __init__(self, x):
        super().__init__('stalled')
        self.x = x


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


def _lgmres(matvec, rhs, precond_op, atol, maxiter, stall):
    """scipy's lgmres with `rtol=0`, ended early by `stall` (module
    docstring): lgmres forms the true residual from matvec(x) just before it
    calls back with x, so the callback reads that residual off the last
    application instead of applying the operator again; the last entry of
    `outer_v` is the cycle's step dx and the preconditioned A dx combined from
    the Krylov vectors, both over |dx|."""
    n = int(np.size(rhs))
    if stall is None:
        return lgmres(LinearOperator((n, n), matvec=matvec), rhs,
                      M=precond_op, rtol=0.0, atol=atol, maxiter=maxiter)
    last, previous, steps = [None, None], [None], []

    def recorded(v):
        out = matvec(v)
        last[0], last[1] = np.array(v, dtype=float).ravel(), out
        return out

    def check(xk):
        xk = np.ravel(xk)
        if last[0] is None or not np.array_equal(last[0], xk):
            return
        ax = np.array(last[1], dtype=float).ravel()
        r = float(np.linalg.norm(ax - rhs))
        if atol < r <= stall.bar and previous[0] is not None:
            r_before, x_before, ax_before = previous[0]
            if r > stall.ratio * r_before or (
                    r <= stall.ratio * stall.bar
                    and stall.denominators is not None
                    and floor_share(steps, last[0] - x_before, ax - ax_before,
                                    ax - rhs, stall.denominators)
                    >= stall.share):
                raise _Stalled(last[0].copy())
        previous[0] = r, last[0], ax

    try:
        return lgmres(LinearOperator((n, n), matvec=recorded), rhs,
                      M=precond_op, rtol=0.0, atol=atol, maxiter=maxiter,
                      callback=check, outer_v=steps)
    except _Stalled as stop:
        return stop.x, 0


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
            raise RuntimeError('rank 0 raised inside a root-driven solve, so '
                               f'this rank has no result: {payload}')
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
        broadcast(('error', f'{type(exc).__name__}: {exc}'), comm)
        raise
    broadcast(None, comm)
    broadcast(('ok', result), comm)
    return result


def _follow_root(matvec, n, comm):
    """A worker's side: apply rank 0's vectors until the sentinel, then take
    rank 0's (x, info), or raise what rank 0 raised."""
    while broadcast(None, comm) is not None:
        v = np.empty(n)
        replicate(v, comm=comm)
        matvec(v)
    status, payload = broadcast(None, comm)
    if status != 'ok':
        raise RuntimeError(f'rank 0 raised inside the root-driven lgmres, so '
                           f'this rank has no solution: {payload}')
    x = np.empty(n)
    replicate(x, comm=comm)
    return x, payload
