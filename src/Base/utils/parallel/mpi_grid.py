"""Distribution of imaginary-time / imaginary-frequency grid points over ranks.

The space-time loops are sums over grid points, so a rank computes the terms it
owns and the results are added: no halo, no ordering constraint, and the answer
is bit-comparable to the serial one up to summation order.

mpi4py is imported ON DEMAND, never at module import time -- the same rule
`linear_algebra/diagonalization.py` documents at length: `from mpi4py import MPI`
runs MPI_Init at import, and on a node whose interconnect is unusable MPI aborts
the process from C rather than raising, so an import at module scope kills jobs
that never wanted MPI at all.

BEFORE USING THIS, weigh the all-reduce against the compute. On a 1 GbE
interconnect the chi0 all-reduce (nfreq x naux^2) can cost more than the
compute it saves, and distributing tau across nodes there makes the
calculation SLOWER. That is a property of the FABRIC, not of the split:
the volume is set by the problem, and on InfiniBand the same bytes move two
orders of magnitude faster. Job-level parallelism (one molecule or one state
per node) needs none of this and always scales; `mpi_map` below is that axis
for a driver's loops over whole calculations.

WHICH AXIS TO SPLIT. Tau is where the M^2 sweep is, and every tau point feeds
every frequency, so a tau split always ends in one reduction of (nfreq or
ntau) x naux^2 -- chi0 and proj(tau) -- or npade x nao^2 for the AO
self-energy. Frequency is where a per-point LU is, and a frequency's result
is its own row, so a frequency split needs no reduction; but splitting chi0
over frequency would REPLICATE the tau sweep and save nothing. So: tau for
the sweeps (`polarizability_projected_sweep`, the self-energy, the static W
of the BSE kernel), frequency for the contour-deformation contraction and the
dRPA frequency loop, rows of Zt for the BSE block action. All of them take a
`comm`; every rank runs the whole driver in lockstep and the reductions make
the ranks agree bitwise.

WHAT THE RANKS MUST AGREE ON. A reduction adds the ranks' partials, so the
partials have to be partials OF ONE CALCULATION: every rank's copy of the
inputs it contracts must hold the same bits. That does not happen by itself.
Each rank runs its own SCF and its own ISDF fit, on its own node, with its own
threads, and two runs of the same threaded dense arithmetic on different nodes
are not bit-identical -- measured across two nodes, where
the ranks' interpolation points and eigenvalues drift apart and the reduced
sum is then of terms belonging to different calculations. Worse, a DISCRETE
decision taken from that arithmetic (an auto-sized grid, a pivot count, how
many trial vectors a Davidson keeps) can differ outright, and then the ranks
call the same collective with buffers of different sizes: MPI_ERR_TRUNCATE, or
a deadlock. `replicate` and `lockstep` close the first half -- rank 0's inputs
overwrite everyone's. The second is closed either by a ROOT-DRIVEN iterative
solver, which leaves every decision to rank 0 and lets the other ranks serve
only the partials it asks for, or by `lockstep` at the entry of every kernel,
which makes every kernel's output, and so every decision taken from it, the
same on every rank.

THE DISTRIBUTION CONTEXT. `with distributed(comm):` makes `comm` the current
communicator of everything that runs inside the block on this thread, and
`current_comm()` reads it. Only realization kernels communicate: a kernel takes
`comm=None` and falls back to `current_comm()`, locksteps its inputs, computes
its serial-shaped partial and gathers or all-reduces it. An all-reduced buffer
is identical on every rank by the MPI standard and a gathered one travels
verbatim, so the kernel's output holds the same bits everywhere, and a driver
replicated on every rank (a Davidson loop, an SCF loop, a geometry walk) takes
the same decisions everywhere without carrying a communicator or speaking a
protocol. The context is per THREAD because `run_simulated` runs its ranks as
threads of one process; on a real communicator the block also aborts the job
when an exception leaves it, since the rank that raised will never enter the
collective its peers are waiting in.

Set MBPT_USE_MPI=0 to force the serial path.

`simulated_world(size)` gives `size` communicators that reduce through shared
memory across THREADS of one process. It exists so every distributed path can
be exercised where MPI cannot start -- the sandboxed test runner, a machine
without mpirun -- with the real reduction, not a no-op: each rank runs in its
own thread and `reduce_sum` blocks until every rank has contributed, then
hands all of them the rank-ordered sum. tests/test_mpi_routes.py and
tests/test_mpi_grid_distribution.py under mpirun remain the check that the
wire protocol matches.
"""
import contextlib
import hashlib
import os
import pickle
import sys
import threading
import time
import traceback
import weakref

import numpy as np

from src.Base.numerics.constants import (AGREEMENT_DIGEST_BLOCK, AGREEMENT_DIGEST_SEED,
                                         MPI_COUNT_MAX, MPI_STAGE_DOUBLES,
                                         NODE_IDLE_POLL_S, RANK_FAILURE_REPORT_S,
                                         RANK_FAILURE_WAIT_S,
                                         RANK_FAILURE_WAIT_SHARE,
                                         SIMULATED_FAILURE_WAIT_S)
from src.Base.step_failed import StepFailed, event_content
from src.Base.utils.parallel.simulated_comm import SimulatedComm

MPI = None
_HAS_MPI = False
_TRIED = False


class _Frame:
    """One `distributed` block: its communicator, whether it audits, and the
    copy of the communicator its ranks compare outcomes on (`_outcomes`), with
    the number of `agreed` steps it is inside of and the time of the last
    comparison."""

    __slots__ = ('comm', 'audit', 'apart', 'depth', 'compared')

    def __init__(self, comm, audit):
        self.comm, self.audit, self.apart = comm, audit, None
        self.depth, self.compared = 0, 0.0


class _ContextState(threading.local):
    """Per-thread distribution state: each simulated rank is a thread."""

    def __init__(self):
        self.stack = []                        # _Frame, innermost last
        self.guarded = False                   # an abort guard is active here
        self.reset_stats()

    def reset_stats(self):
        """Zero this thread's lockstep counters."""
        self.stats = {'calls': 0, 'bytes': 0, 'checked_calls': 0,
                      'skipped_bytes': 0, 'audited_calls': 0,
                      'mismatched_calls': 0, 'max_abs_diff': 0.0}


_context = _ContextState()


def _try_init_mpi():
    """Import mpi4py on first real use. Returns True if usable."""
    global MPI, _HAS_MPI, _TRIED
    if _TRIED:
        return _HAS_MPI
    _TRIED = True
    if os.environ.get('MBPT_USE_MPI', '').lower() in ('0', 'false', 'no'):
        return False
    try:
        from mpi4py import MPI as _MPI               # may MPI_Init here
        # a launch that set MPI4PY_RC_INITIALIZE=0 imports the module without
        # starting MPI, and any communicator call before an MPI_Init kills the
        # process: usable means the library is running, not that it imports
        MPI, _HAS_MPI = _MPI, bool(_MPI.Is_initialized())
    except (ImportError, RuntimeError):
        _HAS_MPI = False
    if _HAS_MPI:
        stacks_on_signal()
    return _HAS_MPI


def stacks_on_signal():
    """`kill -USR1 <pid>` makes this process write every thread's Python
    stack to stderr and go on, so a rank that waits for ever in a collective
    can be read without a debugger. Once per process, where the platform has
    SIGUSR1; registered when MPI starts."""
    import faulthandler
    import signal
    if hasattr(signal, 'SIGUSR1'):
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)


def _mpi():
    """The mpi4py.MPI module for a call on a genuine communicator. Holding one
    means mpi4py is imported and MPI initialized, also when the caller passed
    it and grid_comm never probed, so this binds the module and starts nothing."""
    global MPI, _HAS_MPI
    if MPI is None:
        MPI, _HAS_MPI = sys.modules['mpi4py.MPI'], True
    return MPI


def grid_comm(comm=None):
    """(comm, rank, size), or (None, 0, 1) when MPI is unavailable or disabled.

    Passing a comm explicitly skips the probe, so a caller that already has one
    never risks a second MPI_Init.
    """
    if comm is not None:
        return comm, comm.Get_rank(), comm.Get_size()
    if not _try_init_mpi():
        return None, 0, 1
    c = MPI.COMM_WORLD
    return c, c.Get_rank(), c.Get_size()


def partition(n, rank, size):
    """Grid indices owned by `rank`, round-robin.

    Round-robin rather than contiguous blocks: tau points cost the same here,
    but the frequency grids span decades and any future per-point cost variation
    is spread evenly instead of landing on one rank. With size > n the surplus
    ranks get nothing and contribute zero to the reduction, which is correct
    rather than an error -- 18 tau points on 32 ranks is a legitimate, if
    wasteful, configuration.
    """
    return np.arange(rank, n, size)


def contiguous_block(n, rank, size):
    """[start, stop) of the rows `rank` owns when n rows are cut into `size`
    contiguous blocks, the first n % size of them one row longer.

    Contiguous rather than round-robin: this partitions the ROW index of a
    grid-space matrix (the Zt of the BSE block action), where a GEMM on a
    contiguous slab is the operation and a strided gather would be paid on
    every application. Surplus ranks own an empty block.
    """
    q, r = divmod(int(n), int(size))
    start = rank * q + min(rank, r)
    return start, start + q + (1 if rank < r else 0)


def reduce_sum(a, comm):
    """In-place all-reduce (sum) of a numpy array. No-op without a comm.

    A `SimulatedComm` reduces through shared memory; anything else is an
    mpi4py communicator. The sum is elementwise, so it is taken in windows of
    at most `MPI_COUNT_MAX` elements, one call each; an array below that is
    one window and one call, as it always was.
    """
    if comm is None or comm.Get_size() == 1:
        return a
    buf = np.ascontiguousarray(a)
    for part in _element_windows(buf):
        if isinstance(comm, SimulatedComm):
            comm.allreduce_sum(part)
        else:
            for piece, stage in _staged(part, comm):
                comm.Allreduce(_mpi().IN_PLACE, stage, op=_mpi().SUM)
                piece[...] = stage
    if buf is not a:
        a[...] = buf
    return a


def ordered_sum(addends, comm, shape=None, onto=None):
    """The sum of every rank's indexed `addends`, [(index, array)], added in
    index order onto the first (onto `onto` where given, which a kernel that
    starts its sum from zeros passes): the same bits on every rank and at
    every rank count, one rank included, where `reduce_sum` joins the ranks'
    partials in an order the rank count decides. Serially it is the addends'
    own sum in that order, so a kernel that adds its tiles' addends in tile
    order onto the first gives the one-rank bits at any rank count.

    Every rank receives every addend (one allgather), so this is for small
    sums: the cost is the number of addends times the sum's size. Indices are
    distinct over the ranks; `shape` is the sum's where no rank holds one.
    """
    if comm is not None and comm.Get_size() > 1:
        addends = [pair for part in comm.allgather(list(addends))
                   for pair in part]
    addends = sorted(addends, key=lambda pair: pair[0])
    if onto is not None:
        total = np.array(onto, dtype=float, copy=True)
    elif not addends:
        return np.zeros(shape)
    else:
        total, addends = (np.array(addends[0][1], dtype=float, copy=True),
                          addends[1:])
    for _, a in addends:
        total += a
    return total


def ordered_chain_sum(terms, owners, comm, onto, root=None):
    """The sum of n indexed terms in index order onto `onto`, term k held by
    rank `owners[k]` alone ({k: array} of this rank's): the same bits on
    every rank and at every rank count, and serially the terms' own sum in
    order, where `reduce_sum` would join partials in an order the rank count
    decides.

    For terms too large for `ordered_sum` to gather: the running sum travels
    from one owner to the next, each adding its terms in index order, and
    the last owner broadcasts the result. A rank holds the running sum, one
    copy in flight and its own terms; the running sum crosses once per change
    of owner along the index, so owners should hold consecutive runs. The
    owners must hold their terms before the chain starts.

    root: the one rank that holds `onto` and receives the sum, for a sum only
    its owner keeps; the chain starts from it and ends at it, and every other
    rank passes `onto` as an array of the sum's shape (its values unread) and
    gets None back. Serially it is the call without root.
    """
    if root is not None and comm is not None and comm.Get_size() > 1:
        return _ordered_chain_sum_at(terms, owners, comm, onto, int(root))
    total = np.array(onto, dtype=np.float64, order='C', copy=True)
    if comm is None or comm.Get_size() == 1:
        for k in range(len(owners)):
            total += terms[k]
        return total
    size, rank = comm.Get_size(), comm.Get_rank()
    holder = int(owners[0]) if len(owners) else 0
    for k, owner in enumerate(int(o) for o in owners):
        if owner != holder:
            total = _hand_over(total, holder, owner, comm)
            holder = owner
        if rank == owner:
            total += terms[k]
    broadcast_rows(total, holder, comm)
    return total


def _ordered_chain_sum_at(terms, owners, comm, onto, root):
    """`ordered_chain_sum` with the running sum starting from and ending at
    `root`: the same additions in the same order, no broadcast."""
    rank = comm.Get_rank()
    total = (np.array(onto, dtype=np.float64, order='C', copy=True)
             if rank == root else
             np.empty(np.shape(onto), dtype=np.float64))
    holder = root
    for k, owner in enumerate(int(o) for o in owners):
        if owner != holder:
            total = _hand_over(total, holder, owner, comm)
            holder = owner
        if rank == owner:
            total += terms[k]
    if holder != root:
        total = _hand_over(total, holder, root, comm)
    return total if rank == root else None


def _hand_over(total, holder, owner, comm):
    """The running sum of a chain moved from `holder` to `owner`, verbatim:
    the owner's `total` overwritten with the holder's, every rank in the
    call."""
    size, rank = comm.Get_size(), comm.Get_rank()
    empty = np.empty((0,) + total.shape[1:])
    send = [total if (rank == holder and peer == owner) else empty
            for peer in range(size)]
    shapes = [total.shape if (rank == owner and peer == holder)
              else empty.shape for peer in range(size)]
    got = exchange_blocks(send, shapes, comm)
    if rank == owner:
        total[...] = got[holder]
    return total


_TEAM_KEY = []


def team_comm(comm, team):
    """The ranks of `comm` of this rank's colour, rank % team, in rank order:
    a split made once per (comm, team) and kept on `comm` (an MPI attribute
    on a genuine communicator), so the first call is a collective on `comm`.
    Rank r is r // team in it."""
    if isinstance(comm, SimulatedComm):
        teams = comm.__dict__.setdefault('_teams', {})
    else:
        mod = _mpi()
        if not _TEAM_KEY:
            _TEAM_KEY.append(mod.Comm.Create_keyval())
        teams = comm.Get_attr(_TEAM_KEY[0])
        if teams is None:
            teams = {}
            comm.Set_attr(_TEAM_KEY[0], teams)
    if team not in teams:
        rank = comm.Get_rank()
        teams[team] = comm.Split(rank % team, rank)
    return teams[team]


class OwnedSlices:
    """n arrays of one shape, each held by one rank alone: rank r holds the
    items of its `contiguous_block` of the n indices, so the whole list is
    on no rank and what a rank holds falls with the rank count. One rank
    holds every item.

    `fetch(i)` is collective -- every rank calls it, for the same i, in the
    same order -- and gives every rank item i: the owner its own array, the
    others a broadcast copy of its bits. `put` and `held` are the owner's.
    """

    def __init__(self, n, shape, comm=None):
        self.n, self.shape, self.comm = int(n), tuple(shape), comm
        self.size = 1 if comm is None else comm.Get_size()
        self.rank = 0 if comm is None else comm.Get_rank()
        self.bounds = [contiguous_block(self.n, r, self.size)
                       for r in range(self.size)]
        self.held = {}

    def __len__(self):
        return self.n

    def owner(self, i):
        """The rank whose block holds item i."""
        for r, (start, stop) in enumerate(self.bounds):
            if start <= i < stop:
                return r
        raise IndexError(f'item {i} of {self.n}')

    def mine(self):
        """The indices this rank holds."""
        return range(*self.bounds[self.rank])

    def put(self, i, a):
        """Item i, which this rank owns."""
        if self.owner(i) != self.rank:
            raise ValueError(f'item {i} is rank {self.owner(i)}\'s, not '
                             f'rank {self.rank}\'s')
        self.held[int(i)] = a

    def fetch(self, i):
        """Item i on every rank (collective)."""
        i = int(i)
        if self.size == 1:
            return self.held[i]
        owner = self.owner(i)
        buf = (self.held[i] if self.rank == owner
               else np.empty(self.shape, dtype=np.float64))
        return broadcast_rows(buf, owner, self.comm)

    def fetch_columns(self, i, q0, q1):
        """Columns q0..q1 of item i on every rank (collective): the owner's
        bits, verbatim, (shape[0], q1 - q0); a block of a slice instead of
        the whole one."""
        i = int(i)
        if self.size == 1:
            return self.held[i][:, q0:q1]
        owner = self.owner(i)
        buf = (np.ascontiguousarray(self.held[i][:, q0:q1])
               if self.rank == owner
               else np.empty((self.shape[0], q1 - q0), dtype=np.float64))
        return broadcast_rows(buf, owner, self.comm)

    def fetch_batch(self, items, team, columns=None):
        """Item items[m] on the ranks of colour m (rank % team == m) alone,
        for a team whose m-th member works on the batch's m-th item:
        [item or None] by position, the item where this rank is of that
        colour (collective). Team 1 is `fetch` of each item on every rank.
        An item may be None: its colour gets None and nothing moves for it.
        columns: (q0, q1), that column block of each item instead of the
        whole one (`fetch_columns`).

        Over ranks: an owner of another colour first hands the item to the
        rank of its colour in the owner's own team (o - o % team + m, the
        same node where the team divides a node's ranks; rank m past the last
        whole team), all of the batch's hand-overs in one exchange; then each
        colour broadcasts its item inside its `team_comm`. The bits are the
        owner's, verbatim, so a rank receives 1/team of what `fetch` sends."""
        items = [None if i is None else int(i) for i in items]
        q0, q1 = (0, self.shape[1]) if columns is None else map(int, columns)
        shape = (self.shape[0], q1 - q0) + tuple(self.shape[2:])

        def own(i):
            a = self.held[i]
            return a if columns is None else np.ascontiguousarray(a[:, q0:q1])

        if self.size == 1 or team == 1:
            return [None if i is None
                    else self.fetch(i) if columns is None
                    else self.fetch_columns(i, q0, q1) for i in items]
        if len(items) > team:
            raise ValueError(f'a batch of {len(items)} items for teams of '
                             f'{team}')
        empty = np.empty((0,) + shape)
        roots = []
        hops = [[] for _ in range(self.size)]
        for m, i in enumerate(items):
            if i is None:
                roots.append(None)
                continue
            owner = self.owner(i)
            root = owner if owner % team == m else owner - owner % team + m
            if root >= self.size:
                root = m
            roots.append(root)
            if root != owner:
                hops[owner].append((m, root))
        colour = self.rank % team
        mine = (colour if colour < len(items) and items[colour] is not None
                else None)
        held = None
        if mine is not None and self.owner(items[mine]) == self.rank \
                and roots[mine] == self.rank:
            held = own(items[mine])
        if any(hops):
            send = [empty] * self.size
            for m, root in hops[self.rank]:
                send[root] = own(items[m])
            shapes = [shape if any(root == self.rank
                                   for _, root in hops[peer])
                      else empty.shape for peer in range(self.size)]
            got = exchange_blocks(send, shapes, self.comm)
            if mine is not None and roots[mine] == self.rank and held is None:
                held = np.ascontiguousarray(got[self.owner(items[mine])])
            got = send = None
        sub = team_comm(self.comm, team)
        out = [None] * len(items)
        if mine is not None:
            buf = held if held is not None else np.empty(shape)
            out[mine] = broadcast_rows(buf, roots[mine] // team, sub)
        return out

    def zeros(self, items):
        """An `OwnedSlices` of the same layout holding zeros for the items of
        `items` this rank owns."""
        out = OwnedSlices(self.n, self.shape, self.comm)
        for i in items:
            if out.owner(i) == out.rank:
                out.put(i, np.zeros(self.shape))
        return out


def reduce_scatter_rows(a, comm, out=None):
    """This rank's `contiguous_block` of rows of the sum over ranks of `a`.

    The part of `reduce_sum` a rank that reads only its own rows of the sum
    needs: every rank hands in its whole partial `a` (left unchanged) and
    receives the summed rows [start, stop) it owns, into `out` (allocated when
    None) and nothing else, so each rank sends and receives one partial's worth
    of data where a bandwidth-optimal all-reduce moves two. Serially the one
    block is the whole array: `a` itself, or copied into `out`.

    A SUM, RE-ASSOCIATED like any: MPI's Reduce_scatter may add the partials
    in another order than its Allreduce, so the rows agree with `reduce_sum`'s
    to the summation order; the simulated communicator adds in rank order for
    both, bitwise. The sum is elementwise, so a caller may lay its own data out
    in any order inside each rank's rows. float64; past `MPI_COUNT_MAX`
    doubles it runs in rounds, each rank's next window of rows per call, the
    counts in doubles.
    """
    if comm is None or comm.Get_size() == 1:
        if out is None:
            return a
        out[...] = a
        return out
    size, rank = comm.Get_size(), comm.Get_rank()
    buf = np.ascontiguousarray(a)
    if buf.dtype != np.float64:
        raise TypeError(f'reduce_scatter_rows sums float64, not {buf.dtype}')
    row = _row_length(buf)
    _check_row(row)
    blocks = [contiguous_block(buf.shape[0], r, size) for r in range(size)]
    r0, r1 = blocks[rank]
    shape = (r1 - r0,) + buf.shape[1:]
    if out is None:
        out = np.empty(shape)
    elif (out.shape != shape or out.dtype != np.float64
          or not out.flags.c_contiguous):
        raise ValueError(f'reduce_scatter_rows writes a C-contiguous float64 '
                         f'{shape} block, not a {out.dtype} {out.shape} one')
    if buf.size <= MPI_COUNT_MAX:
        _reduce_scatter_once(buf.reshape(-1), out.reshape(-1),
                             [(s1 - s0) * row for s0, s1 in blocks], comm)
        return out
    per = max(1, MPI_COUNT_MAX // max(size * row, 1))
    longest = max(s1 - s0 for s0, s1 in blocks)
    for t0 in range(0, longest, per):
        windows = [(s0 + min(t0, s1 - s0), s0 + min(t0 + per, s1 - s0))
                   for s0, s1 in blocks]
        send = np.concatenate([buf[w0:w1].reshape(-1) for w0, w1 in windows])
        w0, w1 = windows[rank]
        _reduce_scatter_once(send, out[w0 - r0:w1 - r0].reshape(-1),
                             [(v1 - v0) * row for v0, v1 in windows], comm)
    return out


def _reduce_scatter_once(send, recv, counts, comm):
    """recv <- the sum over ranks of their segment `rank` of the flat send,
    cut into consecutive segments of counts[r] doubles: one Reduce_scatter."""
    if isinstance(comm, SimulatedComm):
        comm.reduce_scatter_sum(send, recv, counts)
    else:
        comm.Reduce_scatter([send, _mpi().DOUBLE], [recv, _mpi().DOUBLE],
                            recvcounts=counts, op=_mpi().SUM)


def allgather_blocks(a, comm):
    """In-place all-gather of the `contiguous_block` row blocks of an array.

    Rank r arrives having filled a[start_r:stop_r] and leaves holding the whole
    array. This is an OUTPUT PARTITION, not a reduction: every row is computed
    once, by the rank that owns it, and travels verbatim, so the gathered array
    carries no summation order and holds the same bits on every rank. Use it
    where an intermediate that a rank needs WHOLE is cheaper to split and
    exchange than to form whole on each rank -- z X_v^T in the BSE block
    action, whose exchange reads the entire grid index of it.

    float64, which is every array split this way here; Allgatherv needs the
    datatype named and a silent reinterpretation of another one is not worth
    the generality. An array past `MPI_COUNT_MAX` doubles is gathered in
    rounds of row windows, as `allgather_rows` does.
    """
    if comm is None or comm.Get_size() == 1:
        return a
    size = comm.Get_size()
    blocks = [contiguous_block(a.shape[0], r, size) for r in range(size)]
    buf = np.ascontiguousarray(a)
    if buf.dtype != np.float64:
        raise TypeError(f'allgather_blocks moves float64, not {buf.dtype}')
    if buf.size > MPI_COUNT_MAX:
        _gather_in_rounds(buf, [[b] for b in blocks], comm)
    elif isinstance(comm, SimulatedComm):
        comm.allgather_blocks(buf, blocks)
    else:
        row = int(np.prod(buf.shape[1:], dtype=int))
        counts = [(stop - start) * row for start, stop in blocks]
        displs = [start * row for start, _ in blocks]
        comm.Allgatherv(_mpi().IN_PLACE, [buf, counts, displs, _mpi().DOUBLE])
    if buf is not a:
        a[...] = buf
    return a


def allgather_rows(a, comm):
    """`allgather_blocks` counted in ROWS, for an array of any size.

    Allgatherv's counts and displacements are C ints. Counted in doubles, the
    displacement of the last block of a large D (1e5 grid rows by 3e4
    auxiliary functions, 3e9 doubles) is past 2^31, so `allgather_blocks`
    cannot move it at all; counted in rows of one contiguous row datatype
    they stay below the grid size. The same output partition, verbatim rows,
    the same bits on every rank. float64, like `allgather_blocks`.

    What one call gathers is still bounded: an array past `MPI_COUNT_MAX`
    doubles (D above is 3.3e9) is gathered in rounds, each rank sending the
    next window of its rows, so no call moves more than that; the rows travel
    verbatim either way and the result is the one call's bit for bit.
    """
    if comm is None or comm.Get_size() == 1:
        return a
    size = comm.Get_size()
    blocks = [contiguous_block(a.shape[0], r, size) for r in range(size)]
    buf = np.ascontiguousarray(a)
    if buf.dtype != np.float64:
        raise TypeError(f'allgather_rows moves float64, not {buf.dtype}')
    if buf.size > MPI_COUNT_MAX:
        _gather_in_rounds(buf, [[b] for b in blocks], comm)
    elif isinstance(comm, SimulatedComm):
        comm.allgather_blocks(buf, blocks)
    else:
        row = int(np.prod(buf.shape[1:], dtype=int))
        if row:
            rowtype = _mpi().DOUBLE.Create_contiguous(row).Commit()
            try:
                comm.Allgatherv(_mpi().IN_PLACE,
                                [buf, [stop - start for start, stop in blocks],
                                 [start for start, _ in blocks], rowtype])
            finally:
                rowtype.Free()
    if buf is not a:
        a[...] = buf
    return a


def reduce_max(a, comm):
    """In-place all-reduce (max) of a float64 array. No-op without a comm.

    A maximum is exact and commutative, so every rank ends on the same bits
    whatever order the contributions meet in and whatever the rank count --
    where `reduce_sum`'s additions re-associate with the partition. A maximum
    over each rank's own grid points is therefore the maximum over the whole
    grid, bit for bit, at any number of ranks.
    """
    if comm is None or comm.Get_size() == 1:
        return a
    buf = np.ascontiguousarray(a)
    if buf.dtype != np.float64:
        raise TypeError(f'reduce_max reduces float64, not {buf.dtype}')
    for part in _element_windows(buf):
        if isinstance(comm, SimulatedComm):
            comm.allreduce_max(part)
        else:
            for piece, stage in _staged(part, comm):
                comm.Allreduce(_mpi().IN_PLACE, stage, op=_mpi().MAX)
                piece[...] = stage
    if buf is not a:
        a[...] = buf
    return a


def broadcast_rows(a, root, comm, reused=False):
    """Rank `root`'s C-contiguous float64 array written into every rank's `a`.

    The in-place broadcast of one block from the rank that owns it -- a
    diagonal factor, a solved substitution block, a block of fitting
    coefficients -- counted in ROWS of one contiguous row datatype, like
    `allgather_rows`, so a block past 2^31 doubles still moves. The shape is
    the caller's to know on every rank, as for any Bcast. A block past
    `MPI_COUNT_MAX` doubles goes in row windows, at most that many a call.
    Over several nodes every rank moves it through its staging buffer
    (`_staged`), the root's bits either way.

    reused: `a` is the same memory on every call of this caller (one buffer
    a stream refills), so the network registers it once and the Bcast goes
    into it directly over several nodes too, without the two staging copies
    (measured 20-28% faster at 40 MB to 1 GB over 8 nodes). A fresh array would be registered again on
    every call, which the staging exists to avoid; leave it False there.
    """
    if comm is None or comm.Get_size() == 1:
        return a
    if a.dtype != np.float64 or not a.flags.c_contiguous:
        raise TypeError('broadcast_rows moves a C-contiguous float64 array, '
                        f'not a {a.dtype} one with flags {a.flags}')
    row = _row_length(a)
    windows = _windows(a.shape[0], MPI_COUNT_MAX // max(row, 1))
    for w0, w1 in windows:
        part = a if len(windows) == 1 else a[w0:w1]
        if isinstance(comm, SimulatedComm):
            comm.bcast_into(part, root)
        elif part.size and not reused and _spans_nodes(comm):
            for piece, stage in _staged(part, comm):
                comm.Bcast(stage, root=root)
                piece[...] = stage
        elif part.size:
            rowtype = _mpi().DOUBLE.Create_contiguous(row).Commit()
            try:
                comm.Bcast([part, part.shape[0], rowtype], root=root)
            finally:
                rowtype.Free()
    return a


def allgather_ranges(a, ranges, comm):
    """In place: rank r arrives having filled the rows `ranges[r]` of `a`, a
    list of [start, stop) pairs, and leaves holding every rank's.

    The gather of a BLOCK-CYCLIC distribution, where a rank owns many
    disjoint row ranges rather than one contiguous block: an output
    partition, each row computed by its owner and moved verbatim, so every
    rank ends on the same bits and nothing is added. Counted in rows of one
    contiguous row datatype, as `allgather_rows` is. The ranges must be
    disjoint and the same list on every rank; float64. Past `MPI_COUNT_MAX`
    doubles in all the ranges together it gathers in rounds, each rank
    sending the next window of its rows in their order.
    """
    if comm is None or comm.Get_size() == 1:
        return a
    size = comm.Get_size()
    if len(ranges) != size:
        raise ValueError(f'allgather_ranges needs one range list per rank: '
                         f'{len(ranges)} on a comm of {size}')
    buf = np.ascontiguousarray(a)
    if buf.dtype != np.float64:
        raise TypeError(f'allgather_ranges moves float64, not {buf.dtype}')
    total = sum(s1 - s0 for own in ranges for s0, s1 in own)
    if total * _row_length(buf) > MPI_COUNT_MAX:
        _gather_in_rounds(buf, ranges, comm)
    else:
        _gather_ranges_once(buf, ranges, comm)
    if buf is not a:
        a[...] = buf
    return a


def genuine_mpi(comm):
    """True when `comm` is an mpi4py communicator of more than one rank (not
    None, a world of one or a `SimulatedComm`). Nothing here starts MPI."""
    mod = sys.modules.get('mpi4py.MPI')
    return (comm is not None and comm.Get_size() > 1 and mod is not None
            and isinstance(comm, mod.Comm))


def node_comm(comm):
    """The ranks of `comm` that share this rank's node, in `comm`'s rank
    order: an MPI shared-memory split of a genuine mpi4py communicator (a
    collective on `comm`; the caller frees it), and `comm` itself -- one node
    -- serially, on a world of one and on a `SimulatedComm`. A kernel that
    would send every rank the same large block computed on demand can compute
    it once per node instead and move it only inside the node."""
    if not genuine_mpi(comm):
        return comm
    return comm.Split_type(_mpi().COMM_TYPE_SHARED, key=comm.Get_rank())


def on_root_with_node_cpus(fn, comm, root=0, interleave_memory=True):
    """fn() on rank `root` of `comm` alone, with its threads spread over the
    CPUs of every rank of `comm` on root's node while all the other ranks wait
    without spinning: fn's value on root, None on every other rank. A
    collective on `comm`.

    For a step that is cheaper to run once than to divide: a dense
    eigensolve that is bound by memory bandwidth gains the node's other
    memory controllers this way, and its bits do not move, since the thread
    count stays root's own (`threads.spread_over`). With `interleave_memory`
    the pages fn touches first are also dealt over every memory node of the
    node (`threads.interleaved_memory`), which no first touch by threads
    spread over the node achieves for arrays root's main thread fills, at the
    same bits. The other ranks wait at a
    non-blocking barrier they test every NODE_IDLE_POLL_S seconds, so no core
    of the node spins. Serially, on a world of one and on a `SimulatedComm`,
    fn() runs on root as it is.
    """
    from src.Base.utils.parallel.threads import interleaved_memory, spread_over
    if comm is None or not genuine_mpi(comm):
        return fn() if comm is None or comm.Get_rank() == root else None
    node = _node_of(comm).comm
    mine = (sorted(os.sched_getaffinity(0))
            if hasattr(os, 'sched_getaffinity') else None)
    here = node.allgather((comm.Get_rank(), mine))
    if comm.Get_rank() == root:
        masks = [m for _, m in here]
        cpus = (set().union(*masks)
                if all(m is not None for m in masks) else None)
        memory = (interleaved_memory() if interleave_memory
                  else contextlib.nullcontext())
        with spread_over(cpus), memory:
            value = fn()
        comm.Ibarrier().Wait()
        return value
    pending = comm.Ibarrier()
    while not pending.Test():
        time.sleep(NODE_IDLE_POLL_S)
    return None


class NodeShared:
    """A float64 array held once per node: every rank of `comm` on one node maps
    the same memory (an MPI-3 shared window on the node's communicator), so an
    array every rank reads whole costs one copy per node instead of one per
    rank. `fills` is True on the rank that writes it (the node's first);
    `ready()` is the node barrier after which the others may read. Serially, on
    a world of one and on a SimulatedComm the array is private and `fills` is
    True.

    The node's communicator is split from `comm` once and reused, and a window
    is freed once no rank of the node holds the array or a view of it any
    more, at a later NodeShared on the same `comm` (`_Node`). Communicators
    and windows each take an MPI context, of which a process has a few
    thousand, so a long run that builds one per call would run out."""

    def __init__(self, shape, comm):
        shape = tuple(int(x) for x in shape)
        self.node = self._windows = None
        if not genuine_mpi(comm):
            self.array, self.fills = np.empty(shape), True
            return
        node = _node_of(comm)
        self.node, self._windows = node.comm, node
        self.fills = self.node.Get_rank() == 0
        nbytes = 8 * int(np.prod(shape, dtype=np.int64)) if self.fills else 0
        self.array = node.allocate(nbytes, shape)

    def ready(self):
        """Barrier on the node: the filling rank has written the array."""
        if self.node is not None:
            self.node.Barrier()

    def release(self):
        """Drop the array and free its window now, where no rank of the node
        holds a view of it any more, instead of at the next NodeShared on the
        same communicator. A collective on the node."""
        self.array = None
        if self._windows is not None:
            self._windows.sweep()


_NODE_KEY = []


def _node_of(comm):
    """The `_Node` of the genuine mpi4py communicator `comm`: split once (a
    collective on `comm`, the first time on every rank) and kept on `comm` as
    an MPI attribute."""
    mod = _mpi()
    if not _NODE_KEY:
        _NODE_KEY.append(mod.Comm.Create_keyval())
    node = comm.Get_attr(_NODE_KEY[0])
    if node is None:
        node = _Node(comm.Split_type(mod.COMM_TYPE_SHARED))
        comm.Set_attr(_NODE_KEY[0], node)
    return node


class _Segment:
    """A window's memory as numpy sees it: the array and every view of it hold
    this object, so it lives exactly as long as some view of the memory does
    on this rank."""

    def __init__(self, buf, shape):
        self.buf = buf
        self.__array_interface__ = np.ndarray(buffer=buf, dtype=np.float64,
                                              shape=shape).__array_interface__


class _Node:
    """The shared-memory communicator of one parent communicator and the
    windows allocated on it, each with a weak reference to its `_Segment`."""

    def __init__(self, comm):
        self.comm, self.windows = comm, []

    def allocate(self, nbytes, shape):
        """A new window of `nbytes` on this rank (the node's memory is the
        first rank's), as an array of `shape` over the first rank's memory.
        Windows no rank views any more are freed first."""
        self.sweep()
        win = _mpi().Win.Allocate_shared(nbytes, 8, comm=self.comm)
        buf, _ = win.Shared_query(0)
        seg = _Segment(buf, shape)
        self.windows.append((weakref.ref(seg), win))
        return np.asarray(seg)

    def sweep(self):
        """Free the windows whose memory no rank of the node views. A
        collective on the node: every rank holds the same windows in the same
        order (each came from a collective allocation), and a window that one
        rank still views waits for a later sweep."""
        if not self.windows:
            return
        dead = [ref() is None for ref, _ in self.windows]
        gone = [all(d) for d in zip(*self.comm.allgather(dead))]
        for (_, win), free in zip(self.windows, gone):
            if free:
                win.Free()
        self.windows = [w for w, free in zip(self.windows, gone) if not free]


def _gather_ranges_once(buf, ranges, comm):
    """`allgather_ranges` in one collective, in place on the contiguous buf."""
    rank = comm.Get_rank()
    if isinstance(comm, SimulatedComm):
        comm.allgather_ranges(buf, ranges)
    else:
        counts = [sum(stop - start for start, stop in own) for own in ranges]
        row = int(np.prod(buf.shape[1:], dtype=int))
        if row and sum(counts):
            tail = buf.shape[1:]
            mine = (np.concatenate([buf[s0:s1] for s0, s1 in ranges[rank]])
                    if counts[rank] else np.empty((0,) + tail))
            recv = np.empty((sum(counts),) + tail)
            rowtype = _mpi().DOUBLE.Create_contiguous(row).Commit()
            try:
                comm.Allgatherv([mine, counts[rank], rowtype],
                                [recv, counts, _displacements(counts),
                                 rowtype])
            finally:
                rowtype.Free()
            at = 0
            for own in ranges:
                for s0, s1 in own:
                    buf[s0:s1] = recv[at:at + s1 - s0]
                    at += s1 - s0


def _gather_in_rounds(buf, ranges, comm):
    """`allgather_ranges` of the C-contiguous buf in rounds of at most
    `MPI_COUNT_MAX` doubles: in round t each rank sends the t-th window of its
    rows, in the order its ranges list them. Every rank derives the rounds
    from the same ranges, so the collectives pair."""
    size, row = comm.Get_size(), _row_length(buf)
    _check_row(row)
    per = max(1, MPI_COUNT_MAX // max(size * row, 1))
    owned = [np.concatenate([np.arange(s0, s1) for s0, s1 in own] or
                            [np.empty(0, dtype=int)]) for own in ranges]
    nrounds = max(1, max(-(-len(rows) // per) for rows in owned))
    for t in range(nrounds):
        _gather_ranges_once(buf, [_runs(rows[t * per:(t + 1) * per])
                                  for rows in owned], comm)


def _runs(rows):
    """[start, stop) of each run of consecutive integers in `rows`."""
    if len(rows) == 0:
        return []
    cut = np.flatnonzero(np.diff(rows) != 1) + 1
    return [(int(r[0]), int(r[-1]) + 1) for r in np.split(rows, cut)]


_SPANS_KEY = []
_STAGE = threading.local()


def _spans_nodes(comm):
    """True when a genuine mpi4py communicator has ranks on more than one
    node. Asked once per communicator (a collective on it, so the first
    collective of `comm` asks on every rank) and kept on it as an MPI
    attribute."""
    mod = sys.modules.get('mpi4py.MPI')
    if (comm is None or comm.Get_size() == 1 or mod is None
            or not isinstance(comm, mod.Comm)):
        return False
    if not _SPANS_KEY:
        _SPANS_KEY.append(mod.Comm.Create_keyval())
    spans = comm.Get_attr(_SPANS_KEY[0])
    if spans is None:
        node = comm.Split_type(mod.COMM_TYPE_SHARED, key=comm.Get_rank())
        spans = bool(comm.allreduce(int(node.Get_size() < comm.Get_size()),
                                    op=mod.MAX))
        node.Free()
        comm.Set_attr(_SPANS_KEY[0], spans)
    return spans


def _staged(part, comm):
    """(piece, stage) pairs that move the C-contiguous float64 `part` through
    this thread's staging buffer when `comm` spans several nodes: each piece
    is copied into its stage, the caller runs the collective on the stage and
    copies it back. Memory the network has registered once serves every
    transfer, where a freshly allocated array would be registered again each
    time. On one node `part` is its own stage, one piece."""
    if part.dtype != np.float64 or not _spans_nodes(comm):
        yield part, part
        return
    stage = getattr(_STAGE, 'buf', None)
    if stage is None:
        stage = _STAGE.buf = np.empty(MPI_STAGE_DOUBLES)
    flat = part.reshape(-1)
    for w0, w1 in _windows(flat.size, stage.size):
        piece, window = flat[w0:w1], stage[:w1 - w0]
        window[...] = piece
        yield piece, window


def _windows(n, per):
    """[start, stop) windows of at most `per` over range(n); a single window,
    empty for n = 0, when one call carries it all."""
    per = max(int(per), 1)
    if n <= per:
        return [(0, int(n))]
    return [(w0, min(w0 + per, n)) for w0 in range(0, n, per)]


def _element_windows(buf):
    """The C-contiguous buf itself, or flat views of it of at most
    `MPI_COUNT_MAX` elements each: what an elementwise collective sends."""
    windows = _windows(buf.size, MPI_COUNT_MAX)
    if len(windows) == 1:
        return [buf]
    flat = buf.reshape(-1)
    return [flat[w0:w1] for w0, w1 in windows]


def _row_length(a):
    """Elements in one row (axis 0) of `a`: the length of its row datatype."""
    return int(np.prod(a.shape[1:], dtype=int))


def _check_row(row):
    """A row datatype is built from a C-int count as well."""
    if row > MPI_COUNT_MAX:
        raise ValueError(f'one row of {row} doubles is past MPI_COUNT_MAX = '
                         f'{MPI_COUNT_MAX}; split the trailing axes')


def _bcast_array(buf, root, comm):
    """Rank `root`'s C-contiguous buf into every rank's, in windows of at most
    `MPI_COUNT_MAX` elements: the broadcast `lockstep` and `replicate` send."""
    for part in _element_windows(buf):
        if isinstance(comm, SimulatedComm):
            comm.bcast_into(part, root)
        else:
            for piece, stage in _staged(part, comm):
                comm.Bcast(stage, root=root)
                piece[...] = stage


def exchange_rows(send, send_ranges, recv, recv_ranges, comm):
    """In place, for every ordered pair of ranks at once: the rows
    send[a:b] go to rank s for (a, b) = send_ranges[s], and rank r's rows land
    in recv[c:d] for (c, d) = recv_ranges[r].

    `exchange_blocks` for pieces that are row ranges of two arrays with rows
    of one length -- a (ntau, naux, naux) sweep's tau slices turned into
    auxiliary rows and back, a frequency's rows gathered to the rank that
    factorizes it -- so nothing is packed or unpacked: the ranges ARE the
    Alltoallv's displacements, counted in rows of one contiguous row datatype
    (`allgather_rows`). An output partition, every row moved verbatim, no
    summation order.

    Counts and displacements stay C ints at any size, and no call moves more
    than `MPI_COUNT_MAX` doubles into or out of a rank: each pair's range goes
    in windows of that budget over the ranks, in as many rounds as the longest
    range anywhere needs, which one small allgather settles so that every
    rank makes the same calls. The pair's two ranges must have the same
    length -- what s receives from r is what r sends to s -- and the shapes
    are the caller's to know, as for `exchange_blocks`. float64, C-contiguous.
    """
    size = 1 if comm is None else comm.Get_size()
    for a in (send, recv):
        if a.dtype != np.float64 or not a.flags.c_contiguous:
            raise TypeError('exchange_rows moves C-contiguous float64 arrays, '
                            f'not a {a.dtype} one with flags {a.flags}')
    if len(send_ranges) != size or len(recv_ranges) != size:
        raise ValueError(
            f'exchange_rows needs one range per rank: {len(send_ranges)} to '
            f'send and {len(recv_ranges)} to receive on a comm of {size}')
    if size == 1:
        (a0, a1), (c0, c1) = send_ranges[0], recv_ranges[0]
        recv[c0:c1] = send[a0:a1]
        return recv
    row = max(_row_length(send), _row_length(recv))
    _check_row(row)
    per = max(1, MPI_COUNT_MAX // max(size * row, 1))
    longest = max([b - a for a, b in send_ranges]
                  + [d - c for c, d in recv_ranges])
    nrounds = max(comm.allgather(-(-longest // per)) + [1])
    for t in range(nrounds):
        sends = [(a + min(t * per, b - a), a + min((t + 1) * per, b - a))
                 for a, b in send_ranges]
        recvs = [(c + min(t * per, d - c), c + min((t + 1) * per, d - c))
                 for c, d in recv_ranges]
        if isinstance(comm, SimulatedComm):
            got = comm.alltoall_blocks([send[a:b] for a, b in sends])
            for (c, d), piece in zip(recvs, got):
                recv[c:d] = piece
        elif row:
            rowtype = _mpi().DOUBLE.Create_contiguous(row).Commit()
            try:
                comm.Alltoallv(
                    [send, [b - a for a, b in sends], [a for a, _ in sends],
                     rowtype],
                    [recv, [d - c for c, d in recvs], [c for c, _ in recvs],
                     rowtype])
            finally:
                rowtype.Free()
    return recv


def cyclic_tiles_to_blocks(tiles, npts, block, ncol, comm):
    """This rank's `contiguous_block` rows of an (npts, ncol) array that the
    ranks hold as BLOCK-CYCLIC tiles: tile t is rows [t*block, (t+1)*block),
    owned by rank t % size, and `tiles` maps each tile this rank owns to its
    rows.

    The change of layout between a distribution that balances a right-looking
    factorization (block-cyclic: the early tiles fall silent first) and the
    one `SlicedFactors` consumers read (contiguous). An output partition, one
    `exchange_blocks` per round of `size` consecutive tiles -- every rank owns
    at most one tile of a round -- so each round moves at most one tile per
    rank, and every row arrives verbatim. Serially the tiles are simply
    stacked.
    """
    size = 1 if comm is None else comm.Get_size()
    rank = 0 if comm is None else comm.Get_rank()
    ntiles = -(-int(npts) // int(block))
    r0, r1 = contiguous_block(npts, rank, size)
    out = np.empty((r1 - r0, ncol))
    for c0 in range(0, ntiles, size):
        send, shapes, lands = [], [], []
        for peer in range(size):
            s0, s1 = contiguous_block(npts, peer, size)
            t = c0 + rank
            if t < ntiles:
                a0, a1 = t * block, min((t + 1) * block, npts)
                lo, hi = max(a0, s0), min(a1, s1)
                send.append(np.ascontiguousarray(
                    tiles[t][max(lo - a0, 0):max(hi - a0, 0)]))
            else:
                send.append(np.empty((0, ncol)))
            t = c0 + peer
            lo = hi = r0
            if t < ntiles:
                lo = max(t * block, r0)
                hi = max(min((t + 1) * block, npts, r1), lo)
            shapes.append((hi - lo, ncol))
            lands.append(lo)
        for lo, piece in zip(lands, exchange_blocks(send, shapes, comm)):
            out[lo - r0:lo - r0 + piece.shape[0]] = piece
    return out


def exchange_blocks(send_blocks, recv_shapes, comm):
    """Rank r's `send_blocks[s]` to rank s, for every ordered pair, at once.

    The collective for TRANSPOSING a distribution: an array cut one way across
    the ranks arriving cut the other way. `send_blocks[s]` is this rank's
    piece for rank s and `recv_shapes[s]` the shape of the piece rank s is
    sending here; what comes back is that list of pieces, rank-ordered. Like
    `allgather_blocks` this is an OUTPUT PARTITION and not a reduction --
    every element is computed once, by one rank, and travels verbatim -- so
    the exchanged array holds the bits its owner computed and no summation
    order at all.

    The shapes are the caller's to know. Every rank's counts go round in one
    small allgather first, so a shape that does not match its sender's block
    is refused on every rank alike, before anything moves.

    Counts and displacements stay C ints at any size, and no call moves more
    than `MPI_COUNT_MAX` doubles into or out of a rank. When every rank sends
    and receives at most that many, it is the one Alltoallv. Otherwise it runs
    in rounds over each receiver's buffer: in round t rank s receives the
    window [t W, (t + 1) W) of its concatenated pieces, W = MPI_COUNT_MAX //
    size, straight into the result, and each sender packs the parts of its
    blocks that fall in those windows (at most W per receiver) into one
    staging buffer. The pieces come back as views of one receive buffer, as
    from the one call, and the extra memory is that stage, at most what the
    one call's concatenated send buffer took.

    float64, as `allgather_blocks` is, and for the same reason.
    """
    if comm is None or comm.Get_size() == 1:
        return [np.ascontiguousarray(send_blocks[0])]
    size, rank = comm.Get_size(), comm.Get_rank()
    if len(send_blocks) != size or len(recv_shapes) != size:
        raise ValueError(
            f'exchange_blocks needs one block per rank: {len(send_blocks)} to '
            f'send and {len(recv_shapes)} to receive on a comm of {size}')
    if any(np.asarray(b).dtype != np.float64 for b in send_blocks):
        raise TypeError('exchange_blocks moves float64')
    flats = [np.ravel(b) for b in send_blocks]
    counts = [int(np.prod(shape, dtype=int)) for shape in recv_shapes]
    every = comm.allgather(([f.size for f in flats], counts))
    sent = np.array([s for s, _ in every], dtype=np.int64)   # [from, to]
    told = np.array([r for _, r in every], dtype=np.int64)   # [at, from]
    if not np.array_equal(sent, told.T):
        bad = [(int(r), int(s))
               for r, s in zip(*np.nonzero(sent != told.T))]
        raise ValueError(
            'exchange_blocks: a receive shape does not match its sender\'s '
            f'block for the (sender, receiver) pairs {bad[:8]}')
    window, nrounds = _exchange_rounds(sent, MPI_COUNT_MAX)
    starts = np.cumsum(sent, axis=0) - sent   # [from, to]: offset at `to`
    # per round: [a, b) of my block for each receiver, of each sender's for me
    sends = [_in_window(starts[rank], sent[rank], t, window)
             for t in range(nrounds)]
    recvs = [_in_window(starts[:, rank], sent[:, rank], t, window)
             for t in range(nrounds)]
    recvbuf = np.empty(int(sent[:, rank].sum()))
    simulated = isinstance(comm, SimulatedComm)
    if not simulated:
        stage = np.empty(max(int((b - a).sum()) for a, b in sends))
    for t in range(nrounds):
        (sa, sb), (ra, rb) = sends[t], recvs[t]
        if simulated:
            got = comm.alltoall_blocks(
                [flats[s][sa[s]:sb[s]] for s in range(size)])
            for r, piece in enumerate(got):
                lo = int(starts[r, rank] + ra[r])
                recvbuf[lo:lo + piece.size] = piece
            continue
        scounts = [int(n) for n in sb - sa]
        sdispls = _displacements(scounts)
        for s in range(size):
            stage[sdispls[s]:sdispls[s] + scounts[s]] = flats[s][sa[s]:sb[s]]
        # a piece outside the window sends nothing and starts at 0
        w0, rcounts = t * window, rb - ra
        rdispls = np.where(rcounts > 0, starts[:, rank] + ra - w0, 0)
        comm.Alltoallv([stage, scounts, sdispls, _mpi().DOUBLE],
                       [recvbuf[w0:], [int(n) for n in rcounts],
                        [int(d) for d in rdispls], _mpi().DOUBLE])
    offsets = _displacements(counts)
    return [np.reshape(recvbuf[d:d + n], shape)
            for d, n, shape in zip(offsets, counts, recv_shapes)]


def _exchange_rounds(sent, limit):
    """(W, rounds) of `exchange_blocks` for the count matrix sent[from, to],
    the same on every rank: one round over the whole buffers when no rank
    sends or receives more than `limit`, else receive windows of W = limit //
    size, so that no sender packs more than `limit` into one round either."""
    received = int(sent.sum(axis=0).max())
    if max(received, int(sent.sum(axis=1).max())) <= limit:
        return max(received, 1), 1
    window = max(1, int(limit) // sent.shape[0])
    return window, -(-received // window)


def _in_window(starts, n, t, window):
    """(a, b): for pieces of n doubles that start at `starts` in their
    receiver's buffer, the offsets into each piece of what falls in that
    buffer's round-t window [t W, (t + 1) W)."""
    a = np.clip(t * window - starts, 0, n)
    b = np.clip((t + 1) * window - starts, 0, n)
    return a, b


def _displacements(counts):
    """Where each rank's piece starts in a concatenated buffer."""
    out, off = [], 0
    for n in counts:
        out.append(off)
        off += n
    return out


def broadcast(obj, comm, root=0):
    """Rank `root`'s object on every rank; the object itself, not a partial.

    For the SMALL things a root-driven algorithm has to agree on -- a shape, a
    sentinel, a converged flag, a result tuple at the end. mpi4py's lowercase
    `bcast` pickles, so keep it small; arrays belong in `lockstep` or
    `replicate`.
    """
    if comm is None or comm.Get_size() == 1:
        return obj
    if isinstance(comm, SimulatedComm):
        return comm.bcast(obj, root)
    return comm.bcast(obj, root=root)


def replicate(*objects, comm=None, root=0):
    """Overwrite every rank's copy of each object with rank `root`'s.

    THE RESULT OF A DISTRIBUTED CALL IS THE RESULT OF RANK `root`'s INPUTS.
    The other ranks' copies are discarded -- in place for arrays, so the
    caller's own buffers change under it -- and what comes back is one
    calculation's, not an average of several. Call it on everything a
    distributed entry point contracts into a reduced sum, and call it BEFORE
    anything is decided from those numbers: an auto-sized grid or an
    interpolation-point count read off diverged inputs changes the shape of a
    later collective, which no amount of agreeing afterwards can repair.

    Arrays travel through `Bcast` and keep their identity; anything else is
    pickled through `broadcast` and must be taken from the return value.
    Replication is idempotent, so nested entry points re-send data that is
    already equal rather than trusting the call path.
    """
    if comm is None or comm.Get_size() == 1:
        return objects[0] if len(objects) == 1 else objects
    out = []
    for obj in objects:
        if not isinstance(obj, np.ndarray):
            out.append(broadcast(obj, comm, root=root))
            continue
        # Ranks whose arrays have different SHAPES have diverged before this
        # call -- an ISDF fit that took a different number of interpolation
        # points, say -- and a Bcast would only report MPI_ERR_TRUNCATE.
        want = broadcast((obj.shape, obj.dtype.str), comm, root=root)
        if (obj.shape, obj.dtype.str) != want:
            raise ValueError(
                f'rank {comm.Get_rank()} holds a {obj.shape} {obj.dtype} array '
                f'where rank {root} holds {want[0]} {want[1]}: the ranks built '
                'different calculations, and replicating one into the other '
                'would only hide it. Build this object once and pass it in.')
        buf = np.ascontiguousarray(obj)
        _bcast_array(buf, root, comm)
        if buf is not obj:
            obj[...] = buf
        out.append(obj)
    return out[0] if len(out) == 1 else tuple(out)


@contextlib.contextmanager
def distributed(comm, audit=None):
    """Make `comm` the current communicator of this thread inside the block.

    THE CONTRACT. Kernels take `comm=None` and fall back to `current_comm()`;
    drivers, chains, surfaces and optimizers never see a communicator. Only an
    entry point enters this block (a job script around its whole run,
    `run_simulated` around each rank); a kernel that holds a comm passes it to
    the kernels it calls rather than entering the block again.

    The innermost block wins and leaving it -- normally or by an exception --
    restores the enclosing one. `distributed(None)` is a serial region inside a
    distributed one: `mpi_map` runs its items there, because the ranks call
    them on DIFFERENT items and a collective inside would pair mismatched
    calls. The state is thread-local, so each rank-thread of `run_simulated`
    sees its own `SimulatedComm` and the calling thread sees none of them.

    On a real mpi4py communicator with more than one rank the block is also an
    `abort_on_exception` guard; on a `SimulatedComm` or None nothing is
    installed and exceptions propagate as usual.

    audit: True makes every `lockstep` inside compare each rank's copy with
           the one it received (`lockstep_stats`); None inherits the enclosing
           block's setting, False outside every block.
    """
    stack = _context.stack
    depth = len(stack)
    if audit is None:
        audit = stack[-1].audit if stack else False
    frame = _Frame(comm, bool(audit))
    stack.append(frame)
    try:
        with abort_on_exception(comm):
            yield comm
            if frame.apart is not None:        # collective, as its Dup was
                frame.apart.Free()
    finally:
        del stack[depth:]


def current_comm():
    """This thread's innermost `distributed` communicator, or None."""
    stack = _context.stack
    return stack[-1].comm if stack else None


def is_root():
    """Whether this rank is rank 0 of the enclosing distribution, or runs in
    none: the rank that writes and prints."""
    comm = current_comm()
    return comm is None or comm.Get_rank() == 0


def n_ranks():
    """The ranks of the enclosing distribution, 1 outside one."""
    comm = current_comm()
    return 1 if comm is None else comm.Get_size()


def _end_process(code):
    """End this process at once with `code`, whatever else is running in it
    (`abort_on_exception`)."""
    os._exit(code)


def _print_error(comm, why, exc_type, exc, tb):
    """`why` and the traceback on stderr, with the rank."""
    sys.stderr.write(f'rank {comm.Get_rank()} of {comm.Get_size()}: {why}\n')
    traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()


def _abort_job(comm, why, exc_type, exc, tb):
    """Print `why` and the traceback with the rank, and end every rank
    (`abort_on_exception`)."""
    try:
        _print_error(comm, f'{why}; aborting every rank', exc_type, exc, tb)
    finally:
        try:
            comm.Abort(1)
        finally:
            _end_process(1)


@contextlib.contextmanager
def abort_on_exception(comm):
    """MPI_Abort the job when an exception escapes the block on a real comm.

    A rank that raises leaves the lockstep: its peers wait in a collective it
    will never enter, and at interpreter exit mpi4py's MPI_Finalize waits for
    them in turn, so the job hangs until the wall clock kills it. Here the
    traceback is printed with the rank and `comm.Abort(1)` ends every rank,
    and then the process ends itself (`os._exit(1)`): a launcher whose
    process manager does not tear the job down on MPI_Abort (srun with pmi2
    under MPICH) leaves a rank that returned from Abort, or still sits in it,
    holding its node until the wall clock.

    An exception raised inside the block reaches this guard's exit before it
    could reach any excepthook, so the exit is where it aborts; the
    `sys.excepthook` and `threading.excepthook` installed for the block's
    duration cover a thread started inside it that dies. Only the outermost
    guard of a thread acts, so an exception handled inside the outermost
    region -- on every rank alike -- aborts nothing. SystemExit with a success
    code is a normal exit and propagates. A `SimulatedComm`, None and a
    one-rank communicator install nothing: no rank can be left waiting, and
    `run_simulated` already turns one rank's exception into the caller's.
    """
    if (comm is None or isinstance(comm, SimulatedComm)
            or comm.Get_size() == 1 or _context.guarded):
        yield
        return

    def abort(exc_type, exc, tb):
        _abort_job(comm, 'an exception left a distributed region',
                   exc_type, exc, tb)

    previous_sys, previous_thread = sys.excepthook, threading.excepthook

    def abort_thread(args):
        if issubclass(args.exc_type, SystemExit):
            previous_thread(args)              # an exit is not a failure
        else:
            abort(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook, threading.excepthook = abort, abort_thread
    _context.guarded = True
    try:
        yield
    except SystemExit as exc:
        if exc.code not in (None, 0):
            abort(type(exc), exc, exc.__traceback__)
        raise
    except BaseException as exc:                # noqa: BLE001 -- re-raised
        abort(type(exc), exc, exc.__traceback__)
        raise
    finally:
        _context.guarded = False
        sys.excepthook, threading.excepthook = previous_sys, previous_thread


class RanksDisagree(ArithmeticError):
    """A step raised on some ranks and not on the others, or raised different
    errors on them (`agreed`): on every rank, in place of its own outcome. What
    the ranks hold may differ from here on, so it is an event that ends a walk,
    never one that a shorter step answers. `outcomes`: per rank, the error as
    'Class: message', None where there was none."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        super().__init__(
            'the ranks did not end the step alike: ' + '; '.join(
                f'rank {r}: {"no error" if o is None else o}'
                for r, o in enumerate(self.outcomes)))


class _Unwind(BaseException):
    """Takes a rank out of a deeper `agreed` than the one another rank ended
    (`agreed`, DEPTH). No handler between the two may answer it, so it is no
    `Exception`; it never leaves the `agreed` it is addressed to."""

    def __init__(self, depth, error):
        self.depth, self.error = depth, error
        super().__init__(str(error))


def agreed(fn, *args, events, **kwargs):
    """fn(*args, **kwargs), run by every rank, with one outcome on all of them.

    WHY. A caller that answers an error (a walk that keeps its last minimum
    when an evaluation raises) must do so on every rank. An error that only one
    rank raised (a singular solve on one node's last bits) sends that rank on
    while the others wait in a reduction it never enters: the job stands still
    until its wall clock.

    Each rank ends `fn` and tells the others whether it raised one of `events`,
    its class, and what a caller decides by (`step_failed.event_content`: the
    orbitals a convention event names):
      no rank did                              the result;
      every rank, alike in class and content   each rank's own error;
      every rank a `StepFailed`, none of them  one `StepFailed` on every rank:
      with a content                           the step was too long for all;
      anything else                            `RanksDisagree` on every rank.

    A rank that raised waits for the others RANK_FAILURE_WAIT_S, or
    RANK_FAILURE_WAIT_SHARE of the time since the ranks last compared (in `fn`
    or at its start) if that is longer; it prints its error meanwhile.
    Those still missing then wait in a collective of `fn` that this rank left,
    which no message can end: the job is aborted with the error's traceback, as
    for an error nobody answers (`abort_on_exception`), and a relaunch goes on
    from its checkpoint. An error outside `events` propagates at once, to that
    same guard. A `RanksDisagree` out of an `agreed` inside `fn` is known to
    every rank already and passes through.

    DEPTH. `agreed` nests (an evaluation inside a refreeze pass), and a rank
    that raises between two levels ends the outer one while the others are at
    the inner. Each outcome carries its level. Where the levels differ, all
    ranks end the shallowest of them, with `RanksDisagree` there.

    Collective on `current_comm()`, on a communicator of its own, so it never
    pairs with a collective of `fn`; that one is made before `fn` runs, while
    the ranks are still together. Without a communicator, or on one rank, it is
    `fn`.
    """
    comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        return fn(*args, **kwargs)
    frame = _context.stack[-1]
    if frame.apart is None and genuine_mpi(comm):
        frame.apart = comm.Dup()
    frame.depth += 1
    depth, start = frame.depth, time.monotonic()
    try:
        out = error = None
        try:
            out = fn(*args, **kwargs)
        except RanksDisagree:
            raise
        except events as exc:
            error = exc
        mine = (None if error is None else
                (type(error).__name__, str(error), event_content(error),
                 isinstance(error, StepFailed)))
        said = _outcomes((depth, mine), comm, frame, error,
                         time.monotonic() - max(start, frame.compared))
        frame.compared = time.monotonic()
        if said is None:
            return out
        shallowest = min(d for d, _ in said)
        failed = [m for _, m in said if m is not None]
        if all(d == depth for d, _ in said):
            if not failed:
                return out
            if len(failed) == len(said):
                if len({(m[0], m[2]) for m in failed}) == 1:
                    raise error
                if all(m[3] and m[2] is None for m in failed):
                    raise StepFailed(_told(said)) from error
        apart = RanksDisagree(_words(said))
        apart.__cause__ = error
        if depth > shallowest:
            raise _Unwind(shallowest, apart)
        raise apart
    except _Unwind as up:
        if up.depth != depth:
            raise
        raise up.error
    finally:
        frame.depth -= 1


def _words(said):
    """Per rank, the error of its outcome as 'Class: message', or None."""
    return [None if m is None else f'{m[0]}: {m[1]}' for _, m in said]


def _told(said):
    return 'the ranks rejected the step for different reasons: ' + '; '.join(
        f'rank {r}: {w}' for r, w in enumerate(_words(said)))


def _outcomes(mine, comm, frame, error, ran):
    """[(level, error or None) of rank 0, of rank 1, ...] (`agreed`); None
    where no rank raised and all ended one level; or the end of the job. `ran`:
    seconds this rank worked since the ranks last compared."""
    raised = mine[1] is not None
    simulated = isinstance(comm, SimulatedComm)
    limit = max(SIMULATED_FAILURE_WAIT_S if simulated else RANK_FAILURE_WAIT_S,
                RANK_FAILURE_WAIT_SHARE * ran) if raised else None
    why = (f'this rank raised, and after {limit:.0f} s the others have not '
           'ended the same step') if raised else None
    if simulated:
        said = comm.outcomes(mine, limit)
        if said is None:
            raise RuntimeError(why) from error
        return said
    if not genuine_mpi(comm):                  # a test's stand-in
        return comm.allgather(mine)
    here = np.array([raised, mine[0], -mine[0]], dtype=np.int32)
    most = np.zeros(3, dtype=np.int32)
    request = frame.apart.Iallreduce(here, most, op=sys.modules['mpi4py.MPI'].MAX)
    start, pause = time.monotonic(), 1e-5
    told = not raised
    while not request.Test():
        waited = time.monotonic() - start
        if not told and waited > RANK_FAILURE_REPORT_S:
            told = True
            # a closed (ValueError) or full stderr must not end the wait
            with contextlib.suppress(OSError, ValueError):
                _print_error(comm, 'this rank raised and waits for the others, '
                             f'at most {limit:.0f} s',
                             type(error), error, error.__traceback__)
        if raised and waited > limit:
            _abort_job(comm, why, type(error), error, error.__traceback__)
        time.sleep(pause)
        pause = min(2.0 * pause, NODE_IDLE_POLL_S)
    if not most[0] and most[1] == -most[2]:
        return None
    return frame.apart.allgather(mine)


def lockstep(x, comm=None, check=False):
    """Rank 0's copy of `x` on every rank, written into every rank's `x`.

    WHY. The ranks' copies of a replicated input are not the same bits: two
    runs of one threaded SCF on two nodes gave orbital
    energies 1.3e-10 Ha apart and orbitals in different gauges. Every
    realization kernel locksteps its inputs at entry, so its partials are
    partials of ONE calculation and its output is identical on every rank;
    every decision a driver then takes from that output is the same on every
    rank, and the replicated drivers stay in lockstep with no protocol.

    comm: defaults to `current_comm()`; None or one rank returns `x` itself,
          untouched and uncopied.
    check: prove agreement before moving anything. Each rank reduces each
           array to `agreement`'s 64-bit digest, the digests ride in the
           allgather that compares the structure anyway, and only an array
           whose digests differ between ranks is broadcast. Pickled leaves
           (scalars, small objects) are broadcast either way.

    WHY CHECK. Where the ranks agree by construction -- trial vectors of a
    Davidson run on an all-reduced action, a density from an all-reduced Fock
    matrix, factors fitted on lockstepped orbitals and points -- the broadcast
    is insurance and a digest is the cheaper proof: it reads each array once
    at memory bandwidth and sends 8 bytes an array, where a broadcast sends
    the array. A drifted array still shows in its digest and is
    broadcast as unchecked (one changed word always does, several cancel with
    probability ~2^-64), and every rank decides from the same gathered
    digests, so the collectives pair.

    A C-contiguous array is broadcast IN PLACE and returned (the same object);
    any other array through a C-ordered temporary copied back into it. A
    tuple, list, namedtuple or dict is handled element by element, recursively,
    and comes back as the same container type holding the same array objects.
    None stays None; anything else (a scalar, a small object, an object-dtype
    array) is pickled across in one `broadcast` and must be taken from the
    return value. Shapes, dtypes and the container structure must already
    agree on every rank -- these are replicated inputs -- and are checked in
    one allgather first: a disagreement, or a read-only array on a rank that
    would be written, raises ValueError on EVERY rank before any buffer moves.
    A checked call refuses a read-only receiver as well, whether or not the
    digests agree: otherwise the refusal would surface only on the run whose
    ranks drifted.

    This is a collective: every rank calls it the same number of times in the
    same order. Each call adds the array bytes it broadcast to `bytes` in
    `lockstep_stats`; a checked call also counts in `checked_calls` and adds
    the bytes it did not send to `skipped_bytes`. Inside `distributed(comm,
    audit=True)` it compares each rank's copy of every array it broadcast with
    the one it received and counts the calls where any element differed.
    """
    if comm is None:
        comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        return x
    rank = comm.Get_rank()
    signature, arrays, objects = [], [], []
    _flatten(x, '', signature, arrays, objects)
    read_only = tuple(p for p, a in arrays if not a.flags.writeable)
    digests = tuple(_digest(a) for _, a in arrays) if check else None
    seen = comm.allgather((tuple(signature), read_only, digests))
    _refuse_divergence(seen, rank)
    agreed = ([len({entry[2][i] for entry in seen}) == 1
               for i in range(len(arrays))] if check
              else [False] * len(arrays))
    audit = bool(_context.stack) and _context.stack[-1].audit
    mismatched, largest = False, 0.0
    if any(kind == 'object' for _, kind, _ in seen[0][0]):
        before = pickle.dumps(objects) if audit and rank != 0 else None
        objects = broadcast(objects, comm, root=0)
        if before is not None and pickle.dumps(objects) != before:
            mismatched = True
    moved = skipped = 0
    for (_, a), same in zip(arrays, agreed):
        if same:                               # rank 0's bytes everywhere
            skipped += int(a.nbytes)
            continue
        moved += int(a.nbytes)
        if a.size == 0:
            continue
        if a.flags.c_contiguous:
            buf = a
        elif rank == 0:
            buf = np.ascontiguousarray(a)
        else:
            buf = np.empty(a.shape, dtype=a.dtype)
        before = _audit_snapshot(a) if audit and rank != 0 else None
        _bcast_array(buf, 0, comm)
        if buf is not a and rank != 0:
            a[...] = buf
        if before is not None and not _same_bits(before, buf):
            mismatched = True
            largest = max(largest, _largest_difference(before, buf))
    stats = _context.stats
    stats['calls'] += 1
    stats['bytes'] += moved
    if check:
        stats['checked_calls'] += 1
        stats['skipped_bytes'] += skipped
    if audit:
        stats['audited_calls'] += 1
        stats['mismatched_calls'] += int(mismatched)
        stats['max_abs_diff'] = max(stats['max_abs_diff'], largest)
    return _rebuild(x, iter(a for _, a in arrays), iter(objects))


def lockstep_stats(reset=False):
    """This thread's lockstep counters, a copy; `reset` zeroes them after.

    calls, bytes: every `lockstep` that communicated and the array bytes it
        broadcast
    checked_calls, skipped_bytes: of those, the calls made with `check=True`
        and the array bytes they did not broadcast because every rank's
        digest agreed; `bytes + skipped_bytes` is the volume the calls covered
    audited_calls, mismatched_calls: of those inside an audit block, how many
        found this rank's copy different from rank 0's (always 0 on rank 0)
    max_abs_diff: the largest finite |difference| such a call repaired
    agreement_calls, disagreements: every `agreement` that communicated, and
        how many found the ranks' bytes different (the same on every rank)
    first_disagreement: the label of the first such call, None if none
    The last three appear with this thread's first `agreement` across ranks
    and are absent before it, so a run that audits nothing reports exactly
    the lockstep counters; read them with `.get(key, 0)`.
    """
    out = dict(_context.stats)
    if reset:
        _context.reset_stats()
    return out


def agreement(x, comm=None, label=None, audit_only=False):
    """Whether every rank holds the same bytes in `x`, without moving them.

    WHY. A kernel's large inputs (the factors, W, proj(tau), each up to tens
    of GB) come out of upstream kernels that lockstep
    or all-reduce them, so they are identical by construction and a kernel
    does not broadcast them again. This checks the construction instead: each
    rank reduces its copy to a 64-bit digest and one allgather compares them,
    so a run can show that every kernel's inputs and outputs held one set of
    bits on every rank while moving 8 bytes an array.

    THE DIGEST. The C-ordered bytes are read as 64-bit words u_i, the tail
    zero-padded, and summed mod 2^64 against W[i mod L] c[i div L], W and c
    odd words of one PCG64 stream (`AGREEMENT_DIGEST_SEED`, L =
    `AGREEMENT_DIGEST_BLOCK`). A change confined to one word always changes
    the sum, because an odd weight is invertible mod 2^64; changes in several
    words cancel only where their differences stand in the ratio of two
    pseudo-random weights, ~2^-64, which also catches swapped elements. It
    runs near memory bandwidth, several times faster than blake2b, sha1 or a
    32-bit crc32; a sum over a strided sample would miss the one-ulp drift in an unsampled
    element, and that drift is what this looks for. The shapes, dtypes and
    container structure are compared with the digests; any other leaf (a
    scalar, a mapping value) by a blake2b digest of its pickle.

    comm: defaults to `current_comm()`; None or one rank is True at once,
          uncounted.
    label: recorded as `first_disagreement` in `lockstep_stats` when this is
           the first call on this thread to find the ranks apart.
    audit_only: communicate only inside `distributed(comm, audit=True)` and
                return True elsewhere -- how a kernel checks its inputs and
                outputs in an audited run at no cost in a production one. The
                audit setting must then be the same on every rank, as it is
                when every rank enters the same block.

    A collective, like `lockstep`: every rank calls it the same number of
    times in the same order, and every rank gets the same verdict.
    """
    if comm is None:
        comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        return True
    if audit_only and not (_context.stack and _context.stack[-1].audit):
        return True
    signature, arrays, objects = [], [], []
    _flatten(x, '', signature, arrays, objects)
    mine = (tuple(signature), tuple(_digest(a) for _, a in arrays),
            tuple(_object_digest(o) for o in objects))
    seen = comm.allgather(mine)
    same = all(other == seen[0] for other in seen[1:])
    stats = _context.stats
    stats['agreement_calls'] = stats.get('agreement_calls', 0) + 1
    stats['disagreements'] = stats.get('disagreements', 0) + int(not same)
    if stats.get('first_disagreement') is None:
        stats['first_disagreement'] = None if same else label
    return same


def lockstep_mean_field(mf, comm=None, check=False):
    """Rank 0's orbital energies, orbitals, occupations, e_tot and converged
    flag on every rank, written into `mf`; `mf` is returned.

    The spectrum is where a run over ranks diverges first: two runs of one
    threaded SCF on two nodes gave orbital energies 1.3e-10
    Ha apart and orbitals in different gauges, and an auto-sized minimax grid
    then reads a different point count off them. A kernel reading a mean field
    locksteps these arrays at its entry; this is the same call on the object,
    one packed `lockstep` of whichever of the five attributes `mf` carries,
    never of the object itself (which would be pickled). It lives here, below
    every kernel, so replicating a mean field imports no GW code.

    comm: defaults to `current_comm()`; None or one rank returns `mf`
          untouched. Collective, as `lockstep` is.
    check: passed to `lockstep` (the arrays move only where a digest shows a
          rank apart).
    """
    if comm is None:
        comm = current_comm()
    if comm is None or comm.Get_size() == 1:
        return mf
    fields = [name for name in ('mo_energy', 'mo_coeff', 'mo_occ', 'e_tot',
                                'converged') if hasattr(mf, name)]
    values = lockstep(tuple(getattr(mf, name) for name in fields), comm,
                      check=check)
    for name, value in zip(fields, values):
        setattr(mf, name, value)
    return mf


def _flatten(x, path, signature, arrays, objects):
    """Walk `x` in a fixed order: one (path, kind, meta) signature entry per
    node, the (path, array) leaves and the other leaves in that order."""
    if x is None:
        signature.append((path, 'none', ()))
    elif _is_array(x):
        signature.append((path, 'array', (x.shape, x.dtype.str)))
        arrays.append((path, x))
    elif _is_container(x):
        signature.append((path, 'container', (type(x).__name__, len(x))))
        items = x.items() if type(x) is dict else enumerate(x)
        for key, value in items:
            _flatten(value, f'{path}[{key!r}]', signature, arrays, objects)
    else:
        signature.append((path, 'object', ()))
        objects.append(x)


def _rebuild(x, arrays, objects):
    """`x` with its arrays and other leaves taken, in `_flatten` order, from
    the two iterators."""
    if x is None:
        return None
    if _is_array(x):
        return next(arrays)
    if type(x) is dict:
        return {key: _rebuild(value, arrays, objects)
                for key, value in x.items()}
    if _is_container(x):
        items = [_rebuild(value, arrays, objects) for value in x]
        if type(x) in (tuple, list):
            return type(x)(items)
        return type(x)(*items)                 # a namedtuple takes fields
    return next(objects)


def _is_array(x):
    """An array a buffer broadcast can move; object arrays are pickled."""
    return isinstance(x, np.ndarray) and not x.dtype.hasobject


def _is_container(x):
    """tuple, list, dict or namedtuple: walked element by element."""
    return (type(x) in (tuple, list, dict)
            or (isinstance(x, tuple) and hasattr(type(x), '_fields')))


def _describe(entry):
    """'a float64 array of shape (3, 4) at [1]' for one signature entry."""
    path, kind, meta = entry
    where = f' at {path}' if path else ''
    if kind == 'array':
        return f'a {np.dtype(meta[1]).name} array of shape {meta[0]}{where}'
    if kind == 'container':
        return f'a {meta[0]} of length {meta[1]}{where}'
    return f'{"None" if kind == "none" else "an object"}{where}'


def _refuse_divergence(seen, rank):
    """Raise on every rank if any rank's structure differs from rank 0's or a
    rank that will be written holds a read-only array."""
    for other, entry in enumerate(seen):
        if not (isinstance(entry, tuple) and len(entry) == 3):
            # what another collective sent: that rank's loop is elsewhere
            raise ValueError(
                f'lockstep (raised on rank {rank}): rank {other} sent '
                f'{type(entry).__name__} where a lockstep sends its '
                'structure; that rank is in another collective. The ranks '
                'took different decisions before this call -- an input one '
                'rank computed differently, never locked.')
    reference = seen[0][0]
    for other, entry in enumerate(seen):
        signature = entry[0]
        if signature == reference:
            continue
        i = next((k for k, (a, b) in enumerate(zip(signature, reference))
                  if a != b), min(len(signature), len(reference)))
        theirs = (_describe(signature[i]) if i < len(signature)
                  else 'nothing more')
        ours = (_describe(reference[i]) if i < len(reference)
                else 'nothing more')
        raise ValueError(
            f'lockstep (raised on rank {rank}): rank {other} holds {theirs} '
            f'where rank 0 holds {ours}. The ranks built different '
            'calculations before this call; broadcasting one into the other '
            'would corrupt a buffer or hide the divergence. Build this input '
            'identically on every rank before it reaches a kernel.')
    for other, entry in enumerate(seen):
        read_only = entry[1]
        if other and read_only:
            where = ', '.join(p or 'the top level' for p in read_only)
            raise ValueError(
                f'lockstep (raised on rank {rank}): rank {other} holds a '
                f"read-only array at {where}; lockstep writes rank 0's values "
                'into it in place.')
    checked = [other for other, entry in enumerate(seen)
               if entry[2] is not None]
    if checked and len(checked) != len(seen):
        raise ValueError(
            f'lockstep (raised on rank {rank}): ranks {checked} asked for a '
            'checked call and the others did not; one lockstep is one '
            'collective, called the same way on every rank.')


def _audit_snapshot(a):
    """A C-ordered copy of this rank's array before the broadcast."""
    return np.array(a, order='C')


def _same_bits(before, after):
    """Whether two C-contiguous arrays of one dtype hold identical bytes."""
    return np.array_equal(before.reshape(-1).view(np.uint8),
                          after.reshape(-1).view(np.uint8))


def _largest_difference(before, after):
    """Largest finite |before - after|; 0 for a dtype without a difference."""
    if before.dtype.kind not in 'iufc':
        return 0.0
    kind = complex if before.dtype.kind == 'c' else float
    diff = np.abs(np.asarray(before, dtype=kind)
                  - np.asarray(after, dtype=kind))
    return float(np.max(diff, initial=0.0, where=np.isfinite(diff)))


def _digest(a):
    """`agreement`'s 64-bit digest of the C-ordered bytes of one array."""
    raw = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    nwords, tail = divmod(raw.size, 8)
    words = raw[:8 * nwords].view(np.uint64)
    if tail:
        last = np.frombuffer(raw[8 * nwords:].tobytes() + bytes(8 - tail),
                             dtype=np.uint64)
        words = np.concatenate([words, last])
    size = AGREEMENT_DIGEST_BLOCK
    nblocks = -(-words.size // size)
    odd = (np.random.default_rng(AGREEMENT_DIGEST_SEED).bit_generator
           .random_raw(size + nblocks) | np.uint64(1))
    weights, scales = odd[:size], odd[size:]
    full = words.size // size
    sums = np.empty(nblocks, dtype=np.uint64)
    if full:
        sums[:full] = words[:full * size].reshape(full, size) @ weights
    if full < nblocks:
        rest = words[full * size:]
        sums[full] = rest @ weights[:rest.size]
    return int(sums @ scales)              # uint64 arithmetic wraps mod 2^64


def _object_digest(obj):
    """`agreement`'s digest of a leaf that is not an array: its pickle's."""
    return hashlib.blake2b(pickle.dumps(obj), digest_size=8).hexdigest()


def mpi_map(fn, items, comm=None):
    """map(fn, items) with the items striped over the ranks and the results
    all-gathered, in order, onto every rank.

    This is job-level parallelism for the loops whose iterations are whole
    calculations -- the 6 natm displaced solves of a numerical Hessian or a
    finite-difference gradient, the starts of a conformer search. Rank r
    evaluates items r, r + size, ..., so a ragged cost is
    spread rather than piled on one rank; the results travel as Python
    objects (mpi4py's lowercase allgather pickles them), so keep them small
    and picklable -- coordinates and numbers, not a Mole. Without a comm it
    is the builtin map.

    The comm here and any comm the mapped function uses inside must not be the
    same one: the ranks call fn on DIFFERENT items, so a collective inside fn
    would pair up mismatched calls. Give the inner chain None, or a
    sub-communicator; fn runs inside `distributed(None)`, so a kernel in it
    that falls back to `current_comm()` runs serially.

    Use it as a `map_fn`: `functools.partial(mpi_map, comm=comm)`.
    """
    items = list(items)
    if comm is None or comm.Get_size() == 1:
        return list(map(fn, items))
    rank, size = comm.Get_rank(), comm.Get_size()
    with distributed(None):
        mine = [(i, fn(items[i])) for i in range(rank, len(items), size)]
    out = [None] * len(items)
    for chunk in comm.allgather(mine):
        for i, result in chunk:
            out[i] = result
    return out


def ordered_sliced_fold(windows, comm, onto):
    """`ordered_sliced_sum` of a long run of terms, fed one window at a time:
    the same additions in index order onto `onto`, element by element, so
    the same bits, while a rank holds one window's terms, not all of them.

    windows: an iterable of (terms, owners), each a run of consecutive
    indices in order: owners[j] the rank holding the run's j-th term, terms
    {j: array} this rank's. Every rank iterates the same windows (one
    exchange each). `onto` is the same on every rank (zeros, for a sum from
    zero); each rank keeps its slice of the running sum between windows, and
    the slices are gathered once at the end. Serially it is the terms' own
    sum in order onto `onto`."""
    if comm is None or comm.Get_size() == 1:
        total = np.array(onto, dtype=np.float64, order='C', copy=True)
        for terms, owners in windows:
            for j in range(len(owners)):
                total += terms[j]
        return total
    size, rank = comm.Get_size(), comm.Get_rank()
    shape = tuple(np.shape(onto))
    n = int(np.prod(shape, dtype=np.int64))
    cuts = [contiguous_block(n, s, size) for s in range(size)]
    c0, c1 = cuts[rank]
    total = np.array(np.ravel(np.asarray(onto, dtype=np.float64))[c0:c1],
                     copy=True)
    for terms, owners in windows:
        owners = [int(o) for o in owners]
        rows = [np.ravel(np.asarray(terms[j], dtype=np.float64))
                for j, owner in enumerate(owners) if owner == rank]
        send = [np.array([row[a:b] for row in rows],
                         dtype=np.float64).reshape(len(rows), b - a)
                for a, b in cuts]
        rows = None
        counts = [owners.count(r) for r in range(size)]
        got = exchange_blocks(send, [(counts[r], c1 - c0)
                                     for r in range(size)], comm)
        send = None
        nth = [0] * size
        for owner in owners:
            total += got[owner][nth[owner]]
            nth[owner] += 1
        got = None
    out = np.zeros(n)
    out[c0:c1] = total
    allgather_ranges(out.reshape(n, 1), [[cut] for cut in cuts], comm)
    return out.reshape(shape)


def ordered_sliced_sum(terms, owners, comm, onto, root=None):
    """`ordered_chain_sum`'s sum, to the bit, in two collectives instead of
    one hand-over per change of owner.

    The sum's elements are cut into one contiguous slice per rank
    (`contiguous_block`); every rank sends each slice of its terms -- and
    the chain's start its slice of `onto` -- to that slice's rank
    (`exchange_blocks`); each rank adds its slice's terms onto `onto`'s in
    index order, the additions the chain makes, element by element; and the
    slices are gathered, to `root` alone where it is given (every other rank
    gets None) and to every rank otherwise. The chain starts from `root`'s
    `onto`, or without one from the first owner's, and so does this.

    A rank receives 1 / size of every term and one sum, where the chain
    carries the whole running sum across once per change of owner and makes
    every rank wait for each hand-over. The arguments are
    `ordered_chain_sum`'s; serially it is that call.
    """
    if comm is None or comm.Get_size() == 1:
        return ordered_chain_sum(terms, owners, comm, onto, root=root)
    size, rank = comm.Get_size(), comm.Get_rank()
    owners = [int(o) for o in owners]
    start = int(root) if root is not None else (owners[0] if owners else 0)
    shape = tuple(np.shape(onto))
    n = int(np.prod(shape, dtype=np.int64))
    cuts = [contiguous_block(n, s, size) for s in range(size)]
    rows = [np.ravel(np.asarray(terms[k], dtype=np.float64))
            for k, owner in enumerate(owners) if owner == rank]
    if rank == start:
        rows.insert(0, np.ravel(np.asarray(onto, dtype=np.float64)))
    send = [np.array([row[c0:c1] for row in rows],
                     dtype=np.float64).reshape(len(rows), c1 - c0)
            for c0, c1 in cuts]
    rows = None
    c0, c1 = cuts[rank]
    counts = [owners.count(r) + (r == start) for r in range(size)]
    got = exchange_blocks(send, [(counts[r], c1 - c0) for r in range(size)],
                          comm)
    send = None
    # this slice of `onto` from the chain's start, then each term's in index
    # order: the k-th term of an owner is that owner's k-th row
    nth = [0] * size
    nth[start] = 1
    total = np.array(got[start][0], dtype=np.float64, copy=True)
    for owner in owners:
        total += got[owner][nth[owner]]
        nth[owner] += 1
    got = None
    if root is None:
        out = np.zeros(n)
        out[c0:c1] = total
        allgather_ranges(out.reshape(n, 1), [[cut] for cut in cuts], comm)
        return out.reshape(shape)
    empty = np.empty(0)
    pieces = exchange_blocks(
        [total if peer == root else empty for peer in range(size)],
        [((cuts[r][1] - cuts[r][0]) if rank == root else 0,)
         for r in range(size)], comm)
    if rank != root:
        return None
    return np.concatenate(pieces).reshape(shape)


def claimed(order, comm):
    """The items of `order` this rank takes, in the order it takes them:
    whenever a rank is free it claims the next unclaimed item (an atomic
    counter on rank 0: a one-sided fetch-and-add under MPI, a locked counter
    among simulated ranks), so ranks whose items ran short take more. Which
    rank takes an item depends on timing: a caller gathers per-item results
    verbatim and combines them in item order, so its result does not.

    Collective where it starts and where every rank has run out of items;
    the caller consumes the whole generator on every rank. Serially it is
    `order` itself.
    """
    order = list(order)
    if comm is None or comm.Get_size() == 1:
        yield from order
        return
    rank = comm.Get_rank()
    if isinstance(comm, SimulatedComm):
        counter = comm.allgather({'next': 0, 'lock': threading.Lock()}
                                 if rank == 0 else None)[0]

        def take():
            with counter['lock']:
                i = counter['next']
                counter['next'] += 1
            return i

        def free():
            comm.allgather(None)
    else:
        MPI = _mpi()
        win = MPI.Win.Allocate(8 if rank == 0 else 0, 8, comm=comm)
        if rank == 0:
            win.Lock(0)
            win.Put(np.zeros(1, dtype=np.int64), 0)
            win.Unlock(0)
        comm.Barrier()
        win.Lock_all()
        one, got = np.ones(1, dtype=np.int64), np.empty(1, dtype=np.int64)

        def take():
            win.Fetch_and_op(one, got, 0, 0, MPI.SUM)
            win.Flush(0)
            return int(got[0])

        def free():
            win.Unlock_all()
            win.Free()
    while True:
        i = take()
        if i >= len(order):
            break
        yield order[i]
    free()
