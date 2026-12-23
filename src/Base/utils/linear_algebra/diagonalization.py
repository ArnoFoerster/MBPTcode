import atexit
import os
import sys
import traceback
import warnings

import numpy as np
import scipy.linalg as la

from src.Base.numerics.constants import (EIGH_DEGENERATE_RTOL, INT32_MAX,
                                          MPI_COUNT_MAX)
from src.Base.numerics.numerics import numerics_or_default

# mpi4py/ELPA are imported ON DEMAND, never at module import time.
#
# WHY (this is not a style preference): `from mpi4py import MPI` runs MPI_Init at
# import. If the interconnect is unavailable -- e.g. a machine whose IB
# device returns I/O errors -- MPI ABORTS THE PROCESS from C. It does not raise,
# so a try/except around this import cannot catch it, and merely importing this
# module would kill the job with a bare
#     Abort(...) Fatal error in internal_Init_thread ... ucx function returned
#     with failed status
# and no Python traceback, in callers that never use ELPA at all, via
# casida.py -> diagonalization.py.
#
# Deferring the import is the whole fix: code that never asks for a large
# diagonalization never initializes MPI, so it cannot abort. Code that DOES
# cross the ELPA threshold still gets ELPA automatically.
# Set MBPT_USE_ELPA=0 to force the scipy path even above the threshold (useful
# on a machine with a broken interconnect, where MPI_Init would abort). ELPA and
# LAPACK agree to round-off, not to the bit, and this environment choice is not
# part of the run's `Numerics` identity: a run that must reproduce bits fixes it.
MPI = None
ElpaEigensolver = None
HAS_MPI = False
_MPI_TRIED = False


def _try_init_mpi():
    """Import mpi4py + ELPA on first real use. Returns True if usable."""
    global MPI, ElpaEigensolver, HAS_MPI, _MPI_TRIED
    if _MPI_TRIED:
        return HAS_MPI
    _MPI_TRIED = True
    if os.environ.get('MBPT_USE_ELPA', '').lower() in ('0', 'false', 'no'):
        return False                                  # explicit opt-OUT only
    try:
        # elpa.py imports the binding before mpi4py, the order it insists on;
        # MPI_Init happens inside that import.
        from src.Base.utils.linear_algebra.elpa import ElpaEigensolver as _Elpa
        from mpi4py import MPI as _MPI
        # MPI4PY_RC_INITIALIZE=0 imports without MPI_Init; ELPA then has no
        # running MPI to work in
        if _MPI.Is_initialized():
            MPI, ElpaEigensolver, HAS_MPI = _MPI, _Elpa, True
    except (ImportError, RuntimeError):
        HAS_MPI = False
    return HAS_MPI


# CuPy is imported on the first solve that may use it, as mpi4py is above.
# numerics.layout.eigh_device picks the device of a dense solve: 'auto' (the
# default) uses a visible GPU at or above the threshold and the host below it,
# or when the device runs out of memory or cuSOLVER refuses the size; 'cpu'
# never uses the GPU; 'gpu' always does, at any size, and raises where it cannot.
EIGH_DEVICES = ('auto', 'cpu', 'gpu')
_CP = None
_CP_TRIED = False


def _cupy():
    """CuPy when it imports and sees a GPU, else None; tried once."""
    global _CP, _CP_TRIED
    if not _CP_TRIED:
        _CP_TRIED = True
        from src.Base.utils.device import cupy_module  # noqa: PLC0415 -- CuPy is looked for on first use
        _CP = cupy_module()
    return _CP


def _eigh_device(numerics):
    """numerics.layout.eigh_device, checked; None reads the default."""
    device = numerics_or_default(numerics).layout.eigh_device
    if device not in EIGH_DEVICES:
        raise ValueError(f'layout.eigh_device={device!r}; expected one of '
                         f'{EIGH_DEVICES}')
    return device


def _eigh_gpu(M, required):
    """(w, Z) of Hermitian M from the GPU as host arrays; None to solve on the host.

    required: raise where the device cannot take M, instead of returning None.
    """
    cp = _cupy()
    if cp is None:
        if required:
            raise RuntimeError("layout.eigh_device='gpu' needs CuPy and a "
                               'visible GPU')
        return None
    try:
        w, Z = cp.linalg.eigh(cp.asarray(M))
        return cp.asnumpy(w), cp.asnumpy(Z)
    # Xsyevd's workspace query rejects a size it cannot take with INVALID_VALUE
    except (cp.cuda.memory.OutOfMemoryError, cp.cuda.cusolver.CUSOLVERError) as exc:
        if required:
            raise
        reason = f'{type(exc).__name__}: {exc}'
    # outside the except, so the failed solve's arrays are released first
    cp.get_default_memory_pool().free_all_blocks()
    warnings.warn(f'GPU diagonalization failed at N={M.shape[0]} ({reason}); '
                  f'solving on the host', RuntimeWarning, stacklevel=3)
    return None

def get_global_indices_1d(local_size, block_size, grid_dim, process_coord):
    """Generates global coordinates mapping for 2D block-cyclic layout."""
    local_indices = np.arange(local_size)
    block_num_local = local_indices // block_size
    offset_in_block = local_indices % block_size
    global_block_num = block_num_local * grid_dim + process_coord
    global_indices = global_block_num * block_size + offset_in_block
    return global_indices

def _chunk_indices(solver, rank):
    """Global (rows, cols) index arrays of the block-cyclic chunk `rank` owns."""
    prow, pcol = rank % solver.Pr, rank // solver.Pr
    nrows = solver._numroc(solver.global_N, solver.Nb, prow, 0, solver.Pr)
    ncols = solver._numroc(solver.global_N, solver.Nb, pcol, 0, solver.Pc)
    return (get_global_indices_1d(nrows, solver.Nb, solver.Pr, prow),
            get_global_indices_1d(ncols, solver.Nb, solver.Pc, pcol))

# Both transfers are buffered point-to-point rather than comm.gather/scatter:
# the pickled collectives cap one message at 2 GB and hold every chunk a second
# time on rank 0, so neither reaches a Casida matrix of 10^5 pair states.
# An MPI count is a C int, so a chunk past 2**31 - 1 elements makes Recv raise
# MPI_ERR_ARG (8 ranks, N > 131071); every chunk goes in pieces of at most
# MPI_COUNT_MAX elements, the bound mpi_grid's collectives keep.

def _send_pieces(comm, chunk, dest, tag):
    """Send a chunk, flattened in C order, in pieces of at most MPI_COUNT_MAX."""
    flat = chunk.reshape(-1)
    for k in range(0, flat.size, MPI_COUNT_MAX):
        comm.Send(flat[k:k + MPI_COUNT_MAX], dest=dest, tag=tag)

def _recv_pieces(comm, chunk, source, tag):
    """Receive _send_pieces' pieces, in send order, into a C-contiguous chunk."""
    flat = chunk.reshape(-1)          # a view, so the pieces land in chunk
    for k in range(0, flat.size, MPI_COUNT_MAX):
        comm.Recv(flat[k:k + MPI_COUNT_MAX], source=source, tag=tag)

def gather_block_cyclic(Z_local, global_N, solver, comm):
    """Gathers distributed block-cyclic matrix Z_local to Rank 0; None elsewhere."""
    rank = comm.Get_rank()
    if rank != 0:
        _send_pieces(comm, np.ascontiguousarray(Z_local), 0, 1)
        return None
    Z_full = np.empty((global_N, global_N), dtype=Z_local.dtype)
    for src in range(comm.Get_size()):
        idx_i, idx_j = _chunk_indices(solver, src)
        if src == 0:
            chunk = Z_local
        else:
            chunk = np.empty((len(idx_i), len(idx_j)), dtype=Z_local.dtype)
            _recv_pieces(comm, chunk, src, 1)
        Z_full[np.ix_(idx_i, idx_j)] = chunk
    return Z_full

def scatter_block_cyclic(matrix_full, solver, comm):
    """Scatters global matrix on Rank 0 to all ranks as block-cyclic chunks."""
    rank = comm.Get_rank()
    dtype = comm.bcast(matrix_full.dtype if rank == 0 else None, root=0)
    if rank != 0:
        idx_i, idx_j = _chunk_indices(solver, rank)
        chunk = np.empty((len(idx_i), len(idx_j)), dtype=dtype)
        _recv_pieces(comm, chunk, 0, 2)
        return chunk
    own = None
    for dest in range(comm.Get_size()):
        idx_i, idx_j = _chunk_indices(solver, dest)
        chunk = matrix_full[np.ix_(idx_i, idx_j)]
        if dest == 0:
            own = chunk
        else:
            _send_pieces(comm, chunk, dest, 2)
    return own

_FALLBACK_WARNED = False

# Every common launcher advertises its size in the environment. Read it from
# there rather than from MPI: this is the path where mpi4py is absent or
# unusable, so there is nothing to ask.
_LAUNCHER_RANK_VARS = ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'MV2_COMM_WORLD_SIZE',
                       'MPI_LOCALNRANKS', 'SLURM_NTASKS')


def _launcher_ranks():
    """How many ranks the launcher started, or 1 if it did not say."""
    for var in _LAUNCHER_RANK_VARS:
        value = os.environ.get(var, '')
        if value.isdigit():
            return int(value)
    return 1


def _warn_elpa_unavailable(global_N):
    """Say so, ONCE, when a matrix cleared the threshold and ELPA was missing.

    Without this the fallback is silent, and silence here is expensive: under
    `mpirun -n 4` every rank runs the whole calculation serially and gets the
    same answer, so nothing looks wrong -- the numbers agree to the last bit
    and a four-way redundant job burns its allocation to no effect. The only
    visible symptom was a test asserting `distributed=True`, which a
    production run does not do.

    Silent for an explicit MBPT_USE_ELPA=0: that is the caller saying they
    know. Silent below the threshold too -- a small matrix was never going to
    distribute.
    """
    global _FALLBACK_WARNED
    if _FALLBACK_WARNED or os.environ.get(
            'MBPT_USE_ELPA', '').lower() in ('0', 'false', 'no'):
        return
    _FALLBACK_WARNED = True
    n_ranks = _launcher_ranks()
    where = (f'and this job has {n_ranks} ranks, so every one of them is now '
             f'solving it redundantly on its own'
             if n_ranks > 1 else 'so it is being solved locally')
    warnings.warn(
        f'ELPA is unavailable (mpi4py and/or pyelpa did not import), {where}. '
        f'The N={global_N} eigensolve cleared the distribution threshold and '
        f'would otherwise have been spread over the ranks. Install pyelpa (see '
        f'"Distributed eigensolve" in docs/parallel.md), or set '
        f'MBPT_USE_ELPA=0 to silence this.', RuntimeWarning, stacklevel=3)


def evd_fits(n):
    """Whether LAPACK's divide-and-conquer eigensolver ('evd', what
    `numpy.linalg.eigh` calls) can size its workspace for an n x n symmetric
    matrix: it needs 1 + 6n + 2n^2 words, a 32-bit integer up to n = 32766.
    Above that a 32-bit LAPACK refuses the call ("DSTEDC parameter number 8
    had an illegal value") and numpy reports a LinAlgError."""
    return 1 + 6 * n + 2 * n * n <= INT32_MAX


def lapack_safe_eigh(M):
    """(w, v) of the symmetric M, ascending: `numpy.linalg.eigh` where its
    workspace fits a 32-bit LAPACK (`evd_fits`), the same call and bits as
    before; above that scipy's RRR driver ('evr', 26n words of workspace),
    which agrees to the matrix's own round-off but not bitwise."""
    if evd_fits(M.shape[0]):
        return np.linalg.eigh(M)
    return la.eigh(M, driver='evr', check_finite=False)


def diagonalize_matrix(M, numerics=None, local=False):
    """Diagonalize symmetric M: on the GPU as numerics.layout.eigh_device
    selects (None: its default), else distributed ELPA if dim >=
    numerics.layout.eigh_distribute_min and MPI available, else local
    scipy.linalg.eigh. `local` keeps the solve on this rank's LAPACK at any
    size: a factorization every rank needs whole.

    Returns (eigenvalues, Z, is_distributed, solver, comm). Distributed, M is
    read on rank 0 only, scattered in block-cyclic chunks, and Z comes back whole
    on rank 0 and None on every other rank; the eigenvalues are on all ranks.
    From the GPU, both are host arrays and the solve is local.
    """
    global_N = M.shape[0] if M is not None else 0
    threshold = (np.inf if local else
                 numerics_or_default(numerics).layout.eigh_distribute_min)

    device = _eigh_device(numerics)
    if M is not None and (device == 'gpu'
                          or (device == 'auto' and global_N >= threshold)):
        out = _eigh_gpu(M, required=device == 'gpu')
        if out is not None:
            return out[0], out[1], False, None, None

    # size check FIRST, so MPI is never initialized for small matrices; elpa.py
    # solves real matrices only, so a complex Hermitian M stays local
    wants_elpa = global_N >= threshold and not np.iscomplexobj(M)
    if wants_elpa and _try_init_mpi():
        try:
            comm = MPI.COMM_WORLD
            comm.bcast(global_N, root=0)          # served workers read it here
            solver = ElpaEigensolver(global_N=global_N, block_size=64, comm=comm)
            M_local = scatter_block_cyclic(M, solver, comm)
            eigenvalues, Z_local = solver.solve(M_local)
            del M_local
            Z = gather_block_cyclic(Z_local, global_N, solver, comm)
            del Z_local
            return eigenvalues, Z, True, solver, comm
        except Exception as exc:
            if _SERVING:
                # the workers are inside this solve's transfers; a local
                # fallback would leave them waiting until the walltime
                _abort(exc)
            # Do not fail silently: without this the caller cannot tell a
            # distributed solve from a local one, and the local fallback has a
            # hard size ceiling (below) that the distributed path does not.
            warnings.warn(f'distributed ELPA diagonalization unavailable at '
                          f'N={global_N} ({type(exc).__name__}: {exc}); falling '
                          f'back to a local solve', RuntimeWarning, stacklevel=2)
    elif wants_elpa:
        # above the threshold, real, and ELPA never came up
        _warn_elpa_unavailable(global_N)

    # Driver choice is a correctness matter, not a tuning knob. 'evd'
    # (divide-and-conquer) needs 1 + 6N + 2N^2 workspace, which crosses
    # INT32_MAX at N ~ 32700 and then fails outright against a 32-bit LAPACK:
    #   "Too large work array required -- computation cannot be performed with
    #    standard 32-bit LAPACK."
    # For a Casida problem that is N_ov, so it bites between anthracene
    # (N_ov = 24111, 0.54 x INT32_MAX) and tetracene (38880, 1.41 x).
    # 'evr' (RRR) needs O(N) workspace instead and has no such ceiling.
    driver = 'evd' if evd_fits(global_N) else 'evr'
    eigenvalues, Z = la.eigh(M, driver=driver)
    return eigenvalues, Z, False, None, None


def eigh_symmetric(M, numerics=None, local=False):
    """THE dense symmetric eigensolver for a method's final matrix. Every
    route that ends in a dense diagonalization -- ADC (charged and ee),
    Casida -- goes through here, so they share one backend, one threshold
    (numerics.layout.eigh_distribute_min) and one distributed convention instead of a mix of this and bare
    `np.linalg.eigh`.

    Wraps diagonalize_matrix and absorbs the bookkeeping every caller was
    repeating: destroying the ELPA solver, and returning early on the ranks
    that do not own the eigenvectors.

    Returns (w, Z, is_distributed). `w` is on EVERY rank; `Z` is the full
    eigenvector matrix on rank 0 and **None on every other rank** when the
    solve was distributed.

    That None is the whole reason this is not a drop-in replacement for every
    eigh in the tree. It is correct for a SOLVER ENDPOINT, where rank 0 owns
    the answer and the other ranks are done. It is wrong for an intermediate
    FACTORIZATION whose result every rank needs to continue computing with --
    an ISDF/RI fitting matrix, a cavity operator, a W_aux eigendecomposition.
    Those must stay local, or gain an explicit broadcast first; handing them a
    None on rank 1 is how a replicated calculation silently diverges across
    ranks. Small-by-construction blocks (a few-configuration S^2 block, a
    downfolded seed window) stay local too -- there is nothing to distribute,
    and diagonalize_matrix would short-circuit anyway.
    """
    w, Z, is_distributed, solver, comm = diagonalize_matrix(M, numerics=numerics,
                                                            local=local)
    if is_distributed:
        # Z came back whole on rank 0; the other ranks are done.
        solver.destroy()
        if comm.Get_rank() != 0:
            return w, None, True
    return w, Z, is_distributed


def eigenvector_gauge(w, Z, rtol=EIGH_DEGENERATE_RTOL):
    """Z, the eigenvectors of ascending eigenvalues w, with a basis that the
    eigenspaces fix rather than the solver, in place.

    A simple eigenvector takes the sign that makes its first component of at
    least half its largest magnitude positive (the largest one alone would
    flip between two components of equal size, which a symmetric molecule
    makes common). Eigenvalues within rtol of the largest |w| of their
    neighbours span one subspace, whose basis is the subspace's projector
    applied to the unit vectors of the rows a pivoted QR picks, made
    orthonormal in pivot order with a positive diagonal: a function of the
    projector alone. Two solvers then return the same vectors up to rounding.
    """
    n = len(w)
    scale = max(float(np.max(np.abs(w))), np.finfo(float).tiny) if n else 1.0
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and w[stop] - w[stop - 1] <= rtol * scale:
            stop += 1
        if stop - start > 1:
            Zc = Z[:, start:stop]
            k = stop - start
            piv = la.qr(Zc.T, mode='r', pivoting=True)[1][:k]
            Q, R = np.linalg.qr(Zc @ Zc[piv].T)
            Q *= np.where(np.diag(R) < 0, -1.0, 1.0)[None, :]
            Z[:, start:stop] = Q
        start = stop
    for c0 in range(0, Z.shape[1], 512):
        block = Z[:, c0:c0 + 512]
        size = np.abs(block)
        first = np.argmax(size >= 0.5 * size.max(axis=0)[None, :], axis=0)
        block *= np.where(block[first, np.arange(block.shape[1])] < 0,
                          -1.0, 1.0)[None, :]
    return Z


_ELPA_FALLBACK_WARNED = False


def _elpa_grid_edge(size):
    """The larger side of `ElpaEigensolver`'s process grid over `size` ranks."""
    pc = int(np.floor(np.sqrt(size)))
    while size % pc:
        pc -= 1
    return max(pc, size // pc)


def _elpa_block(n, size):
    """The block edge of a shared solve of an n x n matrix over `size` ranks:
    64, or less where n is too small for every process row and column of
    `ElpaEigensolver`'s grid to hold a whole block. A process with no rows
    makes ELPA fail or hand back wrong eigenvectors (water's 41 orbitals and
    118 fit functions on 3 and 4 ranks). Wherever n holds 64 rows per process
    row and column the edge stays 64. n below the grid's larger side has no
    such edge: `elpa_ranks` keeps that solve serial."""
    return min(64, n // _elpa_grid_edge(size))


def shares_eigensolves(comm):
    """Whether the ranks of comm can solve an eigenproblem together: an
    mpi4py communicator of more than one rank (not None, a world of one or
    simulated thread-ranks). Nothing here starts MPI."""
    mod = sys.modules.get('mpi4py.MPI')
    return (comm is not None and mod is not None and isinstance(comm, mod.Comm)
            and comm.Get_size() > 1)


def elpa_ranks(n, comm, numerics=None):
    """Whether `elpa_eigh` solves an n x n problem over comm: a genuine MPI
    communicator of more than one rank, numerics.layout.shared_eigensolve_min
    set (numerics None: the default Numerics, whose field is None, off) and n
    at least it and at least the
    larger side of the process grid (every process row and column holds a
    row), and ELPA importable on every rank. The same answer on every rank (a
    collective where the first two hold); said once where ELPA is missing."""
    global _ELPA_FALLBACK_WARNED
    least = numerics_or_default(numerics).layout.shared_eigensolve_min
    if (least is None or not shares_eigensolves(comm) or n < least
            or n < _elpa_grid_edge(comm.Get_size())):
        return False
    here = _try_init_mpi()
    every = comm.allreduce(int(here), op=sys.modules['mpi4py.MPI'].MIN)
    if not every and not _ELPA_FALLBACK_WARNED and os.environ.get(
            'MBPT_USE_ELPA', '').lower() not in ('0', 'false', 'no'):
        _ELPA_FALLBACK_WARNED = True
        if comm.Get_rank() == 0:
            warnings.warn(
                f'ELPA is unavailable on some of the {comm.Get_size()} ranks '
                f'(pyelpa did not import, or was imported after mpi4py), so '
                f'the N={n} eigensolves stay serial; install pyelpa (see '
                f'"Distributed eigensolve" in docs/parallel.md) or set '
                f'MBPT_USE_ELPA=0 to silence this.', RuntimeWarning,
                stacklevel=3)
    return bool(every)


def elpa_eigh(M, comm, replicated=False, everywhere=False, numerics=None):
    """(w, Z) of the real symmetric M solved by every rank of comm together
    with ELPA, `eigenvector_gauge` applied on rank 0; None on every rank
    where `elpa_ranks` says the solve stays serial, for the caller's own.

    M: whole on rank 0 (anything elsewhere), scattered in block-cyclic chunks;
    with `replicated`, whole on every rank, each taking its own chunk. w is on
    every rank; Z whole on rank 0 and None elsewhere, or on every rank with
    `everywhere`. numerics: the run's Numerics, whose
    layout.shared_eigensolve_min decides (None: the default). A collective on
    comm.
    """
    if not shares_eigensolves(comm):
        return None
    rank = comm.Get_rank()
    n = M.shape[0] if replicated else comm.bcast(
        M.shape[0] if rank == 0 else None, root=0)
    if not elpa_ranks(n, comm, numerics):
        return None
    solver = ElpaEigensolver(global_N=n, block_size=_elpa_block(n, comm.Get_size()),
                             comm=comm)
    try:
        if replicated:
            rows, cols = _chunk_indices(solver, rank)
            M_local = np.asarray(M, dtype=float)[np.ix_(rows, cols)]
        else:
            M_local = scatter_block_cyclic(np.asarray(M, dtype=float)
                                           if rank == 0 else None, solver, comm)
        w, Z_local = solver.solve(M_local)
        del M_local
        Z = gather_block_cyclic(Z_local, n, solver, comm)
        del Z_local
    finally:
        solver.destroy()
    if rank == 0:
        Z = eigenvector_gauge(w, Z)
    if everywhere:
        if rank != 0:
            Z = np.empty((n, n))
        rows = max(1, MPI_COUNT_MAX // n)
        for r0 in range(0, n, rows):
            part = np.ascontiguousarray(Z[r0:r0 + rows])
            comm.Bcast(part, root=0)
            Z[r0:r0 + rows] = part
    return w, Z


_SERVING = False


def serve_distributed_solves():
    """Park every rank but 0 to serve the distributed solves rank 0 requests.

    Called once at the top of a driver started under mpirun. Rank 0 returns
    False at once and runs the driver alone, so the matrices are built once;
    the other ranks return True only after rank 0 calls release_workers(), and
    the driver exits on True. In between, each diagonalize_matrix on rank 0
    above its threshold is one served solve: the size by broadcast, the chunk
    of M, the eigenvectors back. Without MPI, or with MBPT_USE_ELPA=0, every
    rank returns False and the driver runs as before.

    A failure inside a served solve, on any rank, aborts every rank: the others
    are mid-transfer and would otherwise wait until the walltime. A driver that
    ends without release_workers(), by an exception or sys.exit, releases the
    workers at interpreter exit.
    """
    global _SERVING
    if not _try_init_mpi():
        return False
    comm = MPI.COMM_WORLD
    if comm.Get_rank() == 0:
        _SERVING = comm.Get_size() > 1
        if _SERVING:
            atexit.register(release_workers)
        return False
    while True:
        try:
            global_N = comm.bcast(None, root=0)
            if global_N == 0:
                return True
            solver = ElpaEigensolver(global_N=global_N, block_size=64, comm=comm)
            M_local = scatter_block_cyclic(None, solver, comm)
            _, Z_local = solver.solve(M_local)
            del M_local
            gather_block_cyclic(Z_local, global_N, solver, comm)
            del Z_local
            solver.destroy()
        except Exception as exc:
            _abort(exc)


def _abort(exc):
    """Print exc and abort every rank; a served solve cannot recover. The
    process then ends itself, in case MPI_Abort returns or leaves it behind
    (`mpi_grid.abort_on_exception`)."""
    traceback.print_exception(exc)
    sys.stderr.flush()
    sys.stdout.flush()
    try:
        MPI.COMM_WORLD.Abort(1)
    finally:
        os._exit(1)


def release_workers():
    """End the service serve_distributed_solves started; rank 0, driver end."""
    global _SERVING
    if _SERVING:
        MPI.COMM_WORLD.bcast(0, root=0)
        _SERVING = False
