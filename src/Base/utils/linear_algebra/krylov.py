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
lgmres there: each outer cycle restarts on a residual it cannot lower, and
the solve runs to its iteration ceiling. `lgmres_root_driven(stall=)` stops
such a solve once its true residual is below a bar the caller accepts and an
outer cycle no longer lowers it by the given ratio. The true residual is the
one lgmres itself forms at the start of every outer cycle, so the check costs
no operator application and leaves every iterate, and a solve that reaches
its tolerance, unchanged to the bit.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, lgmres

from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, distributed,
                                              replicate)


def lgmres_root_driven(matvec, rhs, precond, atol, maxiter, comm=None,
                       stall=None):
    """(x, info) of scipy's lgmres on matvec x = rhs, preconditioned by
    `precond`, with `rtol=0` and `atol`; rank 0's on every rank.

    stall: None, or (bar, ratio): the solve also ends, with info 0, at the
    first outer cycle whose true residual is above `atol`, at most `bar` and
    above `ratio` times the previous cycle's (module docstring).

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


class _Stalled(Exception):
    """An outer cycle that no longer lowers the residual, with its iterate."""

    def __init__(self, x):
        super().__init__('stalled')
        self.x = x


def _lgmres(matvec, rhs, precond_op, atol, maxiter, stall):
    """scipy's lgmres with `rtol=0`, ended early by `stall` (module
    docstring): lgmres forms the true residual from matvec(x) just before it
    calls back with x, so the callback reads that residual off the last
    application instead of applying the operator again."""
    n = int(np.size(rhs))
    if stall is None:
        return lgmres(LinearOperator((n, n), matvec=matvec), rhs,
                      M=precond_op, rtol=0.0, atol=atol, maxiter=maxiter)
    bar, ratio = stall
    last, previous = [None, None], [None]

    def recorded(v):
        out = matvec(v)
        last[0], last[1] = np.array(v, dtype=float).ravel(), out
        return out

    def check(xk):
        xk = np.ravel(xk)
        if last[0] is None or not np.array_equal(last[0], xk):
            return
        r = float(np.linalg.norm(np.ravel(last[1]) - rhs))
        if (atol < r <= bar and previous[0] is not None
                and r > ratio * previous[0]):
            raise _Stalled(np.array(xk, dtype=float))
        previous[0] = r

    try:
        return lgmres(LinearOperator((n, n), matvec=recorded), rhs,
                      M=precond_op, rtol=0.0, atol=atol, maxiter=maxiter,
                      callback=check)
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
