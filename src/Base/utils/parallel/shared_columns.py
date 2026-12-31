"""One calculation whose columns the ranks divide: every rank holds the inputs
whole and evaluates its own block of a list of independent directions, and the
blocks are gathered on every rank.

An analytic Hessian is such a calculation. Inside `ranks_share_columns` a rank
works alone (`mpi_grid.distributed(None)`), so the kernels underneath run
serially and nothing they hold is cut over the ranks, except

  * in `shared`, which evaluates this rank's block of the items and gathers
    every block verbatim: the same bits on every rank;
  * in `in_step`, which puts the ranks back in step for a stretch that is
    distributed itself, or that decides something every rank must decide alike
    (the iterations of a solver whose operator is `shared`).

The time of the columns falls with the ranks; the memory of a rank is that of the
serial calculation. A `shared` inside another runs whole on the rank that calls it.
Outside `ranks_share_columns`, or on one rank, all three do nothing.
"""
import contextlib
import threading

import numpy as np

from src.Base.utils.parallel.mpi_grid import (allgather_blocks,
                                              contiguous_block, current_comm,
                                              distributed, lockstep_mean_field)


class _Team(threading.local):
    comm = None


_team = _Team()


@contextlib.contextmanager
def _as_team(comm):
    held, _team.comm = _team.comm, comm
    try:
        yield
    finally:
        _team.comm = held


@contextlib.contextmanager
def ranks_share_columns(mf):
    """The region of the module docstring over the ranks of the current
    communicator. mf: the mean field it stands on, rank 0's on every rank
    from here on."""
    comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        yield
        return
    lockstep_mean_field(mf)
    with _as_team(comm), distributed(None):
        yield


@contextlib.contextmanager
def in_step():
    """The ranks of the enclosing `ranks_share_columns` together again."""
    if _team.comm is None:
        yield
        return
    with distributed(_team.comm):
        yield


def shared(fn, items):
    """fn(items), a tuple of arrays with one row an item, each rank evaluating
    its own contiguous block of the items (module docstring)."""
    comm = _team.comm
    if comm is None or len(items) == 0:
        return fn(items)
    rank, size = comm.Get_rank(), comm.Get_size()
    start, stop = contiguous_block(len(items), rank, size)
    mine = None
    if stop > start:
        with _as_team(None), distributed(None):
            mine = [np.asarray(a, float) for a in fn(items[start:stop])]
    # a rank without an item learns the shapes from the others
    shapes = next(s for s in comm.allgather(
        None if mine is None else [a.shape[1:] for a in mine])
        if s is not None)
    out = []
    for i, shape in enumerate(shapes):
        whole = np.zeros((len(items),) + tuple(shape))
        if mine is not None:
            whole[start:stop] = mine[i]
        out.append(allgather_blocks(whole, comm))
    return tuple(out)
