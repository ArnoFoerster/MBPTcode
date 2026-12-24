"""The SCF's Fock build divided over the ranks: the auxiliary index of the
density fit, and the points of the exchange-correlation grid.

Every other stage of a GW/BSE run divides over the ranks (tau, frequency, the
rows of Zt, the screened kernel). Undivided, the mean field is the same SCF on
the same data on every rank, with `cderi`, naux x nao(nao+1)/2 doubles, whole
on every rank, and spilled to disk and streamed back once per cycle where it
exceeds max_memory (`pyscf/df/df.py::DF.build`).

What divides. J and K are sums over the auxiliary index,

    J_{mu nu} = sum_P L^P_{mu nu} sum_{la si} L^P_{la si} D_{la si}
    K_{mu nu} = sum_P sum_{la si} L^P_{mu la} D_{la si} L^P_{si nu}

with L^P the fitted three-index tensor, so a contiguous block of P gives a
partial of both and the partials add. Rank r holds only its block of rows
(`contiguous_block(naux, r, nranks)`, ceil(naux/nranks) of them, tiling the
auxiliary index), and its partial comes from pyscf's own contraction: this
object is a `pyscf.df.DF` whose stored tensor is the slice, so
`pyscf/df/df_jk.py::get_jk` reads it through `DF.loop` and sums over the rows
that are there, with nothing re-implemented. One reduction adds the ranks'
partials. Per-rank storage is naux_r x nao(nao+1)/2 x 8 bytes.

The grid. On a hybrid, `nr_rks` costs more than the fitted exchange it
accompanies, so dividing J and K alone divides a small share of the time. The
grid integral is a sum over points,

    nelec = sum_g w_g rho(r_g),   E_xc = sum_g w_g rho(r_g) eps_xc(r_g)
    V_g^{mu nu} = sum_g w_g v_xc(r_g) chi_mu(r_g) chi_nu(r_g)

so a contiguous block of points is a partial of all three and the partials
add, as the auxiliary rows do. Rank 0 builds `mf.grids` (pyscf's own
`Grids.build`, with pyscf's own pruning, and the density-dependent
`prune_small_rho_grids_` its SCF applies on the first Fock build) and
broadcasts the coordinates and weights once, 32 bytes a point. Every rank then
takes its block, rebuilds the screening mask for it (`make_mask` on its own
points, since `non0tab` is indexed in blocks of the array it was made for) and
runs pyscf's own `numint.nr_rks` on a `Grids` carrying nothing else. The blocks
have equal estimated cost where pyscf screens its AO products and equal length
where it does not (`_point_range`). They are cut in units of `ALIGNMENT_UNIT`
points, because `NumInt.block_loop` turns the sparse AO kernels off on a grid
whose length is not a multiple of it.

The long-range operator is a second tensor. A range-separated hybrid asks for
the exchange of erf(omega r)/r beside the bare one (LRC-wPBEh: 0.2 of the bare
K and 0.8 of the long-range one at omega = 0.2), and pyscf answers it from a
second fitted tensor, built from the attenuated three- and two-centre
integrals (`pyscf/df/df.py::range_coulomb`). Here that is a second
`DistributedDF` for that omega, built the same way inside the attenuated
operator the first time the SCF asks for it and cut by the same rule into the
rows of its metric factor (the attenuated metric is singular, so it takes
pyscf's eigen-replacement and has fewer rows than the bare one). Its partials
reduce as the bare one's. It doubles a rank's slice.

The split does not reduce the resident grid memory: `block_loop` already
streams the AO values in blocks capped at 1200 x BLKSIZE points and by
max_memory, whatever the rank count, until a rank's slice falls below one
block. What falls with the rank count is the number of blocks a rank walks,
which is the time.

Not split: the NLC grid (`nr_nlc_vxc` on `nlcgrids`), integrated on rank 0
alone because VV10 is a double sum over the points and not a sum of blocks;
the density probe `prune_small_rho_grids_` reads, because what it prunes is
the grid rank 0 hands out; and with `split_grid=False` the whole quadrature,
which is the fit's division timed apart from the grid's. Rank 0's result is
shared through the same reduction, the other ranks adding exact zeros.

How a rank gets its rows: the tensor is cut twice. cderi = L^-1 (P|mu nu) with
L the Cholesky factor of the auxiliary metric (P|Q), so row P of the result
reads raw rows 0..P: no factorization of the metric lets a rank evaluate its
own rows from its own auxiliary shells. What a row slice does not need is the
whole raw tensor, only the whole auxiliary extent of the AO-pair columns in
flight, which is the block `pyscf/df/incore.py::cholesky_eri` forms in its
buffer. So the evaluation is cut by column and the storage by row, and one
exchange turns the first into the second: each rank takes its share of
pyscf's own block list (round-robin, so a round is one block per rank),
evaluates those blocks whole and solves the metric against them, and each
round the ranks trade the row slices of the blocks they just built. Every
column is evaluated by one rank, the whole tensor crosses the wire once, and
no rank holds more of it than its slice plus one round. (A replicated
evaluation, every rank walking every block, would need no communication but
would not divide in time.)

The last bit of the tensor belongs to the blocking, not the split. How many
columns go into one `solve_triangular` decides how LAPACK blocks the solve, so
cderi is not bit-stable in the width of the blocks: `incore.cholesky_eri` on
ethylene/cc-pVTZ differs from itself by 2.5e-17 between max_memory 4000 and
20. The ranks' slices reassemble bitwise into the same block list walked by
one rank, which is what says the split is exact; against pyscf's default
blocking they sit that same last bit away.

Every rank runs the driver; only the two handles communicate. pyscf's SCF
loop runs unchanged on every rank. It takes discrete decisions from its own
arithmetic (the DIIS extrapolation, the occupation, when it has converged),
and ranks deciding them from last-bit-different numbers fall out of step and
then call the same collective a different number of times. So both handles
`lockstep` their input at entry: `get_jk` and the quadrature write rank 0's
density matrix, and the orbitals and occupations tagging it (both
`df_jk.get_jk` and the rho evaluator read them), into every rank's own arrays
in place before any partial is formed. The partials are then partials of one
density, the all-reduced J, K and V_xc are the same bits on every rank, and
because the lockstep wrote into the loop's own density and orbitals, whatever
pyscf decides next (the energy, the orbital gradient, the DIIS error vector)
is computed from the same inputs on every rank. What no per-call lockstep
reaches is the loop's exit, so `conv_tol`, `conv_tol_grad`, `max_cycle` and
`conv_check` are rank 0's from the start, and the converged spectrum,
orbitals, occupations, energy and flag are locked once more at the end, so
every rank returns rank 0's mean field bit for bit even where a rank's
eigensolver differed in a last bit. The grid is the one piece not run
everywhere: while the quadrature handle is installed only rank 0's
`initialize_grids` builds anything, and its points reach the others inside the
quadrature, once per epoch. At the end rank 0's whole grid (the points pruned
against its density) is written onto every rank's `mf.grids` (and
`nlcgrids`), so no rank builds and prunes its own afterwards: a rank pruning
against the converged density keeps another point count, and every later
consumer of the grid (a Fock build, a response kernel, a grid-response
skeleton, pyscf's gradient) would integrate another quadrature on each rank.

Per Fock build that is two locksteps of the density and its orbitals,
2 x (2 nao^2 + nmo) doubles, one all-reduce of 2 nao^2 for (J, K) and one of
nao^2 for (nelec, E_xc, V_xc). The two locksteps are checked
(`mpi_grid.lockstep(check=True)`), so where the ranks agree they send 8 bytes
an array and only the all-reduces carry volume. One-off on top of that: the
metric factor, the grid and the fitted tensor's one crossing.

What the SCF leaves behind. The slices outlive the SCF that built them, on
`mf._distributed`, because the static exchange every quasiparticle route
builds next is the same two operators over the same ranks: one K and one
v_xc on the DFT grid. They are not left installed (a downstream
`with_df.loop()` or a response kernel would read one rank's block as the
whole), so `distributed_fock` is the bracket that installs them for a stage
and takes them off again. What they hold is this rank's slice;
`release_distributed` gives it back.

Where the wall clock goes. A distributed run leaves `TIMING_KEYS` on
`mf._distributed_timings`, filled on every rank, because the question a rank
count raises is not how long the SCF took but which part of it did not divide.
The loop's own work, `scf_driver`, is replicated and the same on every rank;
what a rank cannot spend on its own share it spends waiting inside the
reductions and the locksteps for the slowest rank, `scf_reduce` and
`scf_lockstep`.

What the numbers do. The reductions re-associate the sums over P and over the
grid points, so J, K and V_xc differ from the serial ones in the last bits,
and the SCF converges to a mean field that differs at the convergence
tolerance and not more, because every rank takes every decision from the same
numbers. Gated on water/cc-pVDZ and ethylene/cc-pVTZ at RHF, PBE0 and UKS with
conv_tol 1e-12: energies within 1e-10 Ha of serial, densities within 1e-8,
orbital energies within 1e-8 Ha, and the orbitals identical bit for bit across
ranks.

pyscf internals. Three of the names imported below are private to pyscf:
`df.incore._eig_decompose` (the metric factor's eigen-fallback),
`df.outcore._guess_shell_ranges` (the AO-pair column blocks `cholesky_eri`
walks) and `dft.gen_grid.ALIGNMENT_UNIT` (the point count `block_loop` keeps
its sparse kernels on for), because the split is exact only if it walks
pyscf's own blocking. They were checked against pyscf 2.12.1, the version the
tests here run on; a pyscf that renames one fails at import, not in a result.
"""
import contextlib
import tempfile
import time
import weakref

import numpy as np
import scipy.linalg
from pyscf import df, gto, lib
from pyscf.df import addons, df_jk, incore, outcore
from pyscf.df.incore import LINEAR_DEP_THR, _eig_decompose
from pyscf.df.outcore import _guess_shell_ranges
from pyscf.dft import gen_grid, numint
from pyscf.dft.gen_grid import ALIGNMENT_UNIT, BLKSIZE, NBINS
from pyscf.lib import logger
from pyscf.scf import hf

from src.Base import progress
from src.Base.numerics.constants import (BYTES_PER_GB, DF_EXCHANGE_TRANSIENT_FRACTION, DF_JK_BLOCK_GB,
                                         DF_JK_BLOCK_ROWS_MAX, SCF_CHKFILE_INTERVAL_S,
                                         XC_BLOCK_MAX_MB, XC_COST_AO_VALUES, XC_COST_KEPT_AO,
                                         XC_COST_ORBITAL_PRODUCT, XC_COST_PAIR_PRODUCTS,
                                         XC_PAIR_CUTOFF_FACTOR)
from src.Base.numerics.numerics import required_numerics
from src.Base.environment_seam import attach_cavity_comm, detach_cavity_comm
from src.Base.factorization.df_distribution import (InstalledWithDF, add_count, add_seconds,
                                                   distributed_handles, lockstep_density,
                                                   reduce_parts)
from src.Base.factorization.distributed_diis import install_distributed_diis
from src.Base.pyscf.scaled_diis import install_scaled_diis
from src.Base.factorization.distributed_isdf_jk import distributed_isdf_jk
from src.Base.factorization.isdf_jk import ISDFJK, omega_key
from src.Base.utils.linear_algebra.diagonalization import elpa_eigh, elpa_ranks
from src.Base.utils.parallel import memory
from src.Base.utils.parallel.memory import fits
from src.Base.utils.parallel.mpi_grid import (broadcast, contiguous_block,
                                              current_comm, exchange_blocks, lockstep,
                                              lockstep_mean_field, lockstep_stats,
                                              partition, reduce_max, reduce_sum,
                                              replicate)
from src.Base.utils.parallel.threads import blas_full_pool, blas_single_threaded

#: What a distributed run leaves on `mf._distributed_timings`, on every rank.
#: Seconds, except the counts in `_COUNT_KEYS` and the two `_mb` volumes. The
#: stages: `scf_build_slices` is this rank's rows of cderi, start to finish --
#: the metric broadcast plus `scf_build_integrals`, the column blocks this rank
#: evaluated and solved against the metric factor (the solve is most of it),
#: plus `scf_build_exchange`, the transposition of those columns
#: into everyone's rows; `scf_guess` is pyscf's initial guess; `scf_grid` is
#: the grid -- rank 0's build and density pruning, and on every rank the wait
#: for a new grid's header, its share of the broadcast and its own mask;
#: `scf_fock_jk` and `scf_fock_xc` are this rank's own partials, summed over
#: every Fock piece it contributed to; `scf_reduce` is the time inside the
#: reductions and `scf_lockstep` inside the locksteps and the per-quadrature
#: header, both largely the wait for the slowest rank; `scf_driver` is the
#: rest of pyscf's loop -- DIIS, the eigenproblem, the density, the energy, the
#: convergence test -- which every rank runs. A build made inside the loop (the
#: ISDF handle fits on its first request) is `scf_build_slices`, not driver.
#: Inside `scf_driver`, `_DRIVER_STAGES`: `scf_driver_eig` the generalized
#: eigenproblems, `scf_driver_fock` the Fock assembly with its DIIS
#: extrapolation, `scf_driver_rdm1` the densities, `scf_driver_grad` the
#: orbital gradients; `scf_driver_other` is the rest. No rank idles and none
#: runs the loop alone, so no key is one rank's. They sum to no more than
#: `scf_total`, the whole call. `scf_lockstep_mb` is what this rank moved
#: through `lockstep` in the call and `scf_lockstep_skipped_mb` what the checked
#: locksteps of the density and the result did not move because every rank's
#: digest agreed. `scf_requests_jk` and `scf_requests_xc` count the
#: J/K builds and the quadratures this rank contributed a partial to.
TIMING_KEYS = ('scf_build_slices', 'scf_build_integrals',
               'scf_build_exchange', 'scf_guess', 'scf_grid', 'scf_fock_jk',
               'scf_fock_xc', 'scf_reduce', 'scf_lockstep', 'scf_driver',
               'scf_lockstep_mb', 'scf_lockstep_skipped_mb', 'scf_cycles',
               'scf_requests_jk', 'scf_requests_xc', 'scf_build_blocks',
               'scf_driver_eig', 'scf_driver_fock', 'scf_driver_rdm1',
               'scf_driver_grad', 'scf_driver_other', 'scf_total')

#: The keys of TIMING_KEYS that count rather than measure.
_COUNT_KEYS = ('scf_cycles', 'scf_requests_jk', 'scf_requests_xc',
               'scf_build_blocks')

#: The stages of pyscf's own SCF driver that are timed around rather than
#: inside a handle. They are timed by wrapping the bound method, not by calling
#: it here: pyscf passes its own arguments to both (`get_init_guess(mol,
#: mf.init_guess, s1e=s1e, **kwargs)`), and a copy of that call could drift (a
#: guess taken with the wrong key lands on a different SCF solution).
#: `initialize_grids` carries `Grids.build` and the `prune_small_rho_grids_`
#: pass, which evaluates the density on the whole grid on rank 0 and builds
#: nothing on the others.
_TIMED_STAGES = (('get_init_guess', 'scf_guess'),
                 ('initialize_grids', '_grid_build'))

#: The dense linear algebra of pyscf's loop, which every rank runs whole on a
#: nao x nao problem: the generalized eigensolve, DIIS's extrapolation (its
#: error vector C^T (S D F - F D S) C is divided over the ranks in row blocks,
#: `distributed_diis`), the density and the orbital gradient. Wrapped like `_TIMED_STAGES`, and each takes back the
#: BLAS pool the driver's wrap took (`blas_full_pool`): held at one thread
#: they run a rank's whole nao^3 share of every cycle on one of its cores.
#: A call that would build a Fock piece (`get_fock` without `vhf`, a solvent's
#: without its `v_solvent`; `get_grad` without `fock`) runs as it came, on one
#: thread and off these clocks.
_DRIVER_STAGES = (('eig', 'scf_driver_eig'),
                  ('get_fock', 'scf_driver_fock'),
                  ('make_rdm1', 'scf_driver_rdm1'),
                  ('get_grad', 'scf_driver_grad'))

#: A continuum solvent's calls inside a Fock build (`_lock_solvent`): its
#: reaction field of a density, and that field's linear response.
_SOLVENT_CALLS = ('kernel', '_B_dot_x')

#: The keys a stage inside `mf.kernel()` adds to; what is left of the kernel's
#: wall is `scf_driver`.
_KERNEL_STAGES = ('scf_build_slices', 'scf_guess', '_grid_build', 'scf_grid',
                  'scf_fock_jk', 'scf_fock_xc', 'scf_reduce', 'scf_lockstep')

#: A mean field's quadrature grids, each rank 0's on every rank after the SCF.
_GRID_ATTRIBUTES = ('grids', 'nlcgrids')

#: What a built and pruned pyscf `Grids` holds: the points and their Becke
#: weights, each point's atom and unpartitioned weight (the grid response
#: reads both), and the AO screening mask of those points.
_GRID_ARRAYS = ('coords', 'weights', 'atm_idx', 'quadrature_weights',
                'non0tab', 'screen_index')


def _timed(func, timings, key):
    """`func` with the clock read around it and nothing else changed."""
    def call(*args, **kwargs):
        t0 = time.time()
        try:
            return func(*args, **kwargs)
        finally:
            add_seconds(timings, key, t0)
    return call


def _time_stages(mf, timings):
    """Clock reads around `_TIMED_STAGES` on `mf`; what to put back."""
    saved = []
    for name, key in _TIMED_STAGES:
        if not hasattr(mf, name):
            continue                       # a Hartree-Fock mean field: no grid
        saved.append((name, mf.__dict__.get(name)))
        setattr(mf, name, _timed(getattr(mf, name), timings, key))
    return saved


def _driver_stages(mf, timings):
    """`_DRIVER_STAGES` on `mf` timed and on the full BLAS pool; what to put
    back."""
    saved = []
    for name, key in _DRIVER_STAGES:
        saved.append((name, mf.__dict__.get(name)))
        setattr(mf, name, _pooled(getattr(mf, name), mf, name, timings, key))
    return saved


def _pooled(func, mf, name, timings, key):
    """`func` on the pool the driver's wrap took, timed under `key`, where
    the call is linear algebra only; as it came otherwise."""
    def call(*args, **kwargs):
        if not _builds_nothing(mf, name, args, kwargs):
            return func(*args, **kwargs)
        t0 = time.time()
        try:
            with blas_full_pool():
                return func(*args, **kwargs)
        finally:
            add_seconds(timings, key, t0)
    return call


def _builds_nothing(mf, name, args, kwargs):
    """Whether this call of a `_DRIVER_STAGES` method needs no Fock piece:
    `get_fock` handed h1e and vhf (with a solvent's v_solvent on it), and
    `get_grad` handed the Fock matrix."""
    if name == 'get_fock':
        h1e = kwargs.get('h1e', args[0] if len(args) > 0 else None)
        vhf = kwargs.get('vhf', args[2] if len(args) > 2 else None)
        solvated = getattr(mf, 'with_solvent', None) is not None
        return (h1e is not None and vhf is not None
                and (not solvated
                     or getattr(vhf, 'v_solvent', None) is not None))
    if name == 'get_grad':
        fock = kwargs.get('fock', args[2] if len(args) > 2 else None)
        return fock is not None
    return True


def _shared_eigh(mf, comm, numerics=None):
    """pyscf's generalized eigensolve of the loop (`_eigh`) solved by every
    rank together (`elpa_eigh`) where that solver takes the orbital space and
    `mf` has pyscf's own; what to put back. A collective on comm.

    The installed solve takes pyscf's arguments of either version: (h, s) on
    pyscf 2.12, (h, s, overwrite, x) on 2.13, whose loop passes the
    orthogonalizer x (x^T s x = 1, near-null overlap directions dropped) and
    no longer reads s. Where ELPA declines the size it is the class's own
    `_eigh` with the same arguments, pyscf's bits."""
    if '_eigh' in mf.__dict__ or getattr(type(mf), '_eigh', None) \
            is not hf.SCF._eigh:
        return []
    if not elpa_ranks(mf.mol.nao_nr(), comm, numerics):
        return []
    saved = [('_eigh', None)]
    own = type(mf)._eigh.__get__(mf)

    def _eigh(h, s, *args, **kwargs):
        x = kwargs.get('x', args[1] if len(args) > 1 else None)
        solved = _shared_generalized_eigh(h, s, comm, numerics, x=x)
        return solved if solved is not None else own(h, s, *args, **kwargs)
    mf._eigh = _eigh
    return saved


def _shared_generalized_eigh(h, s, comm, numerics=None, x=None):
    """(e, c) of h c = s c e as pyscf's `_eigh` returns them, solved by every
    rank of comm together (`elpa_eigh`); None on every rank where that solver
    declines (the caller's own solve then). h, s and x whole on every rank,
    (e, c) on every rank; each c's component of largest magnitude positive,
    pyscf's rule.

    x None: the standard problem U^-T h U^-1 (s = U^T U). x given (pyscf
    2.13's orthogonalizer, x^T s x = 1, possibly fewer columns than rows):
    x^T h x, as pyscf solves it, and c = x Z."""
    if x is None:
        U = scipy.linalg.cholesky(s, lower=False)
        a = scipy.linalg.solve_triangular(U, h, trans='T')
        a = scipy.linalg.solve_triangular(U, a.T, trans='T')
    else:
        a = x.T @ h @ x
    a += a.T
    a *= 0.5
    solved = elpa_eigh(a, comm, replicated=True, everywhere=True,
                       numerics=numerics)
    if solved is None:
        return None
    e, Z = solved
    del a
    c = scipy.linalg.solve_triangular(U, Z) if x is None else x @ Z
    idx = np.argmax(np.abs(c), axis=0)
    c[:, c[idx, np.arange(len(e))] < 0] *= -1
    return e, c


def _restore_methods(mf, saved):
    """The bound methods back as they were."""
    for name, original in saved:
        if original is None:
            mf.__dict__.pop(name, None)    # the class's method again
        else:
            setattr(mf, name, original)


def metric_mode(j2c):
    """The factor a fit takes on the Coulomb metric j2c: 'eig' (the
    eigen-replacement) where an eigenvalue lies below LINEAR_DEP_THR, the cut
    that replacement applies, and 'cd' (Cholesky) otherwise.

    pyscf's own choice (`pyscf/df/incore.py::cholesky_eri`) is whether the
    Cholesky factorization happens to fail, and on a metric whose smallest
    eigenvalues lie near round-off that is a property of the BLAS: one library
    whitens directions another drops, and the fit's energy and force move with
    it (1e-7 Ha and more on augmented fitting sets). From the spectrum the
    choice is the same on every library, and a metric it gives 'cd' is
    positive definite far above round-off, so its Cholesky factor is pyscf's.
    """
    return 'eig' if scipy.linalg.eigvalsh(j2c)[0] < LINEAR_DEP_THR else 'cd'


def metric_factor(mol, auxmol, j2c=None, mode=None):
    """(L, mode) with (P|Q) = L L^T (mode 'cd'), or the eigen-replacement
    (mode 'eig'): L^T the kept eigenvectors over the square roots of their
    eigenvalues (above LINEAR_DEP_THR), so L L^T is the pseudo-inverse.
    j2c: the metric matrix itself, by default pyscf's (hermi=1). mode None
    is `metric_mode`'s choice from the spectrum; 'cd' or 'eig' takes that
    factor.

    Rank 0's alone across ranks (`rank0_metric_factor`): the factor is
    threaded dense arithmetic, and rows built against two factors that differ
    in the last bits are rows of two different tensors.
    """
    if j2c is None:
        j2c = auxmol.intor('int2c2e', hermi=1)
    if mode is None:
        mode = metric_mode(j2c)
    if mode == 'eig':
        return _eig_decompose(mol, j2c), 'eig'
    return scipy.linalg.cholesky(j2c, lower=True), 'cd'


def auxmol_metric_mode(auxmol, comm=None):
    """`metric_mode` of the Coulomb metric of auxmol (under whatever
    range-separation parameter it carries now), rank 0's on every rank of comm
    (None: this process alone), as `rank0_metric_factor`'s."""
    def decide():
        return metric_mode(auxmol.intor('int2c2e', hermi=1))
    if comm is None or comm.Get_size() == 1:
        return decide()
    return broadcast(decide() if comm.Get_rank() == 0 else None, comm)


def build_by_spectrum(with_df, comm=None):
    """`with_df` (a `pyscf.df.DF`) built in place with the factor
    `auxmol_metric_mode` chooses on this process, where pyscf's `DF.build`
    takes pyscf's: in memory where the tensor fits, on disk as `DF.build`
    would put it otherwise. Returns with_df.

    Over more than one rank of comm every rank builds the whole tensor, and
    each choice is rank 0's (`_build_on_rank0_factor`): a choice taken on each
    rank alone splits the ranks where the metric has an eigenvalue within
    round-off of the cut, into tensors with different numbers of rows, and
    every collective sized by those rows then differs between the ranks."""
    if comm is not None and comm.Get_size() > 1:
        return _build_on_rank0_factor(with_df, comm)
    mol = with_df.mol
    auxmol = with_df.auxmol = addons.make_auxmol(mol, with_df.auxbasis)
    mode = auxmol_metric_mode(auxmol)
    nao_pair = mol.nao_nr() * (mol.nao_nr() + 1) // 2
    free = with_df.max_memory - lib.current_memory()[0]
    int3c, int2c = mol._add_suffix('int3c2e'), mol._add_suffix('int2c2e')
    if nao_pair * auxmol.nao_nr() * 8 / 1e6 < .9 * free:
        with_df._cderi = incore.cholesky_eri(mol, int3c=int3c, int2c=int2c, auxmol=auxmol,
                                             max_memory=free, decompose_j2c=mode,
                                             lindep=LINEAR_DEP_THR)
    else:
        with_df._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
        outcore.cholesky_eri_b(mol, with_df._cderi_to_save.name, dataname=with_df._dataname,
                               int3c=int3c, int2c=int2c, auxmol=auxmol, max_memory=free,
                               decompose_j2c='ED' if mode == 'eig' else 'CD',
                               lindep=LINEAR_DEP_THR)
        with_df._cderi = with_df._cderi_to_save
    return with_df


def _build_on_rank0_factor(with_df, comm):
    """`build_by_spectrum` over the ranks of comm: rank 0's metric factor
    (`rank0_metric_factor`: its mode, and in the eigen-replacement its kept
    rows) on every rank, and rank 0's choice of memory or disk, so every rank
    holds the same tensor, row for row and bit for bit.

    Each rank solves the factor against every AO-pair column block of pyscf's
    own boundaries (`_solve_column_block`, one iteration of
    `incore.cholesky_eri`), on a block list that is a pure function of the
    problem (`_column_blocks` at one rank), never of a rank's free memory. On
    disk the tensor is one (naux, nao_pair) dataset, which `DF.loop` reads as
    pyscf's own. The rows every rank built are checked against rank 0's, and a
    difference raises on every rank: by construction it cannot happen, so it
    is a defect, and a rank that went on would wait in a collective for
    ever."""
    mol = with_df.mol
    auxmol = with_df.auxmol = addons.make_auxmol(mol, with_df.auxbasis)
    nao_pair = mol.nao_nr() * (mol.nao_nr() + 1) // 2
    in_memory = None
    if comm.Get_rank() == 0:
        free = with_df.max_memory - lib.current_memory()[0]
        in_memory = bool(nao_pair * auxmol.nao_nr() * 8 / 1e6 < .9 * free)
    in_memory = broadcast(in_memory, comm)
    low, mode = rank0_metric_factor(mol, auxmol, comm)
    naux = low.shape[0]
    blocks = _column_blocks(mol, nao_pair, naux, 1)
    if in_memory:
        cderi = out = np.empty((naux, nao_pair))
    else:
        import h5py
        with_df._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
        feri = h5py.File(with_df._cderi_to_save.name, 'w')
        out = feri.create_dataset(with_df._dataname, (naux, nao_pair), 'f8')
    widest = max(width for _, _, width, _ in blocks)
    bufs = [np.empty((widest, low.shape[1])), np.empty((widest, low.shape[1]))]
    env = _int3c_env(mol, auxmol)
    with blas_single_threaded():
        for block in blocks:
            offset, width = block[3], block[2]
            out[:, offset:offset + width] = _solve_column_block(env, low, mode,
                                                                block, bufs)
    low = bufs = None
    if in_memory:
        with_df._cderi = cderi
    else:
        feri.close()
        with_df._cderi = with_df._cderi_to_save
    rows = comm.allgather(int(naux))
    if any(n != rows[0] for n in rows):
        raise RuntimeError(
            f'the correlation fit has {rows} auxiliary rows on ranks 0..'
            f'{len(rows) - 1} though every rank built it on rank 0\'s metric '
            f'factor: a defect in the build, refused on every rank rather '
            f'than left to the collectives sized by those rows')
    return with_df


#: The last correlation fit built in memory on a single process, with its key
#: (`_fit_key`): (key, DF) or None.
_LAST_CORRELATION_FIT = None


def _fit_key(mol, auxbasis):
    """What fixes the correlation fit of auxbasis on mol: the molecule's atoms,
    shells and environment (geometry and basis) and the auxiliary set."""
    return (mol._atm.tobytes(), mol._bas.tobytes(), mol._env.tobytes(),
            bool(mol.cart), repr(auxbasis))


def correlation_df(mol, auxbasis, max_memory, comm=None):
    """A built `pyscf.df.DF` of the correlation fit auxbasis on mol, with the
    factor `auxmol_metric_mode` chooses on this process, or over the ranks of
    comm rank 0's (`build_by_spectrum`).

    On a single process the last fit built in memory is kept and handed back
    while geometry, basis and auxiliary set stay the same: a state-specific
    solvent loop asks for the same tensor in every factor and density of
    every cycle. Callers only read it. A new geometry or set replaces it; over
    several ranks, or on disk, every call builds anew."""
    global _LAST_CORRELATION_FIT
    single = comm is None or comm.Get_size() == 1
    key = _fit_key(mol, auxbasis) if single else None
    if single and _LAST_CORRELATION_FIT is not None and _LAST_CORRELATION_FIT[0] == key:
        return _LAST_CORRELATION_FIT[1]
    _LAST_CORRELATION_FIT = None
    with_df = df.DF(mol, auxbasis=auxbasis)
    with_df.max_memory = max_memory
    build_by_spectrum(with_df, comm)
    if single and isinstance(with_df._cderi, np.ndarray):
        _LAST_CORRELATION_FIT = (key, with_df)
    return with_df


def release_correlation_fit():
    """Drop the kept correlation fit (`correlation_df`)."""
    global _LAST_CORRELATION_FIT
    _LAST_CORRELATION_FIT = None


def fit_by_spectrum(mf):
    """`mf`'s own density fit (pyscf's DF, not yet built) built now with the
    factor `metric_mode` chooses (`build_by_spectrum`), and so is its
    range-separated twin at the functional's attenuation, which pyscf's
    exchange builds on demand from the same set. Nothing for any other fit
    (ISDF, a distributed handle) or one already built. Returns mf."""
    with_df = getattr(mf, 'with_df', None)
    if type(with_df) is not df.df.DF or with_df._cderi is not None:
        return mf
    build_by_spectrum(with_df)
    omega = 0.0
    if hasattr(mf, 'xc'):
        omega = mf._numint.rsh_and_hybrid_coeff(mf.xc, mf.mol.spin)[0]
    if omega:
        with with_df.range_coulomb(omega) as rsh_df:
            build_by_spectrum(rsh_df)
    return mf


def rank0_metric_factor(mol, auxmol, comm=None, j2c=None, mode=None,
                        numerics=None):
    """Rank 0's `metric_factor` and its mode on every rank of comm (default:
    the current region's; None or one rank: this process alone). Every rank
    takes rank 0's choice between the Cholesky factor and the
    eigen-replacement, so no rank decides it alone; mode as `metric_factor`'s.

    L^-1 mixes the whole auxiliary index into every row, so rows built against
    two factors that differ in the last bits are rows of two different tensors
    and their partials are not partials of one sum. (naux, naux) doubles, one
    broadcast, once.

    The eigen-replacement is solved by every rank together (`elpa_eigh`)
    where that solver takes the metric (numerics.layout.shared_eigensolve_min,
    None: its default), and on rank 0 alone otherwise. mode None is rank 0's
    `metric_mode`.
    """
    comm = current_comm() if comm is None else comm
    if comm is None or comm.Get_size() == 1:
        return metric_factor(mol, auxmol, j2c, mode)
    rank = comm.Get_rank()
    low = None
    if rank == 0:
        if j2c is None:
            j2c = auxmol.intor('int2c2e', hermi=1)
        if mode is None:
            mode = metric_mode(j2c)
        if mode == 'cd':
            low = scipy.linalg.cholesky(j2c, lower=True)
    if broadcast(mode, comm) == 'eig':
        solved = elpa_eigh(j2c, comm, numerics=numerics)
        if rank == 0:
            low = (_eig_decompose(mol, j2c) if solved is None
                   else _eig_factor(*solved))
    if rank == 0:
        order = 'C' if low.flags.c_contiguous else 'F'
        header = (mode, low.shape, low.dtype.str, order)
    else:
        low, header = None, None
    mode, shape, dtype, order = broadcast(header, comm)
    if low is None:
        # rank 0's memory order too: a triangular solve against the same
        # factor in the other order takes another BLAS path and other bits
        low = np.empty(shape, dtype=dtype, order=order)
    replicate(low, comm=comm)
    return low, mode


def _eig_factor(w, Z):
    """`_eig_decompose`'s factor from the metric's eigensystem (w, Z): the
    eigenvectors above LINEAR_DEP_THR over the square roots of their
    eigenvalues, transposed."""
    keep = w > LINEAR_DEP_THR
    v = Z[:, keep]
    v /= np.sqrt(w[keep])
    return v.T


def _column_blocks(mol, nao_pair, naux, size):
    """The AO-pair column blocks the ranks divide: (bstart, bend, width,
    offset), in order, tiling the pair index.

    pyscf's own boundaries (`pyscf/df/outcore.py::_guess_shell_ranges`, the
    list `incore.cholesky_eri` walks), so a block is a whole number of AO
    shells and every column of cderi is evaluated by one rank with the
    arithmetic a serial walk of the same list gives it.

    A pure function of the problem and the rank count: a width read off the
    free memory a rank happens to have would differ between ranks, and a
    block list that does not tile is columns nobody evaluates. It is sized
    against the slice instead: four buffers of (naux, width) are live at once
    (the two integral buffers, the piece this rank sends, the pieces it
    receives), and `DF_EXCHANGE_TRANSIENT_FRACTION` is what they may add up to
    beside the slice being built. `build` refuses upfront if that
    peak does not fit, rather than shrinking the blocks until the exchange is
    all the run does.
    """
    width = (DF_EXCHANGE_TRANSIENT_FRACTION * max(naux // size, 1)
             * nao_pair / (4 * naux))
    buflen = min(max(int(width), 8), nao_pair)
    blocks, offset = [], 0
    for bstart, bend, block in _guess_shell_ranges(mol, buflen, 's2ij'):
        blocks.append((bstart, bend, block, offset))
        offset += block
    return blocks


def _round_block(blocks, cycle, rank, size):
    """(width, offset) of the block rank `rank` owns in this exchange round.

    Round-robin, `partition`'s rule: rank r owns blocks r, r + size, ..., so
    round k is one block per rank, in rank order. A round past the end
    of the list leaves the last ranks with nothing to send, which is a legal
    round of zero-width pieces rather than a special case.
    """
    index = cycle * size + rank
    if index >= len(blocks):
        return 0, 0
    return blocks[index][2], blocks[index][3]


def _solve_column_block(env, low, mode, block, bufs):
    """One AO-pair column block of cderi = L^-1 (P|mu nu), (naux, width).

    `pyscf/df/incore.py::cholesky_eri` (lines 188-217 in pyscf 2.12), one
    iteration of it: the three-centre integrals of those AO pairs against the
    whole auxiliary index, and the metric factor solved against them. The
    same branch on the contiguity of the integral block, because that decides
    which LAPACK call runs and the serial tensor is what these columns must
    equal.

    The result aliases the integral buffer the solve overwrote, so the next
    block destroys it: consume it before asking for another.

    Two pools: the integrals are libcint's, OpenMP over the block's (i, P)
    shell jobs, and run inside the caller's `blas_single_threaded`; the solve
    is BLAS's, naux^2 flops per column against naux for the integrals, and
    runs on the pool that wrap took (`blas_full_pool`), since held at one
    thread it would dominate the build.
    """
    mol, auxmol, int3c, atm, bas, benv, ao_loc, cintopt = env
    bufs1, bufs2 = bufs
    naoaux = low.shape[1]
    bstart, bend = block[0], block[1]
    shls_slice = (bstart, bend, 0, mol.nbas, mol.nbas, mol.nbas + auxmol.nbas)
    ints = gto.moleintor.getints3c(int3c, atm, bas, benv, shls_slice, 1,
                                   's2ij', ao_loc, cintopt, out=bufs1)
    if ints.ndim == 3 and ints.flags.f_contiguous:
        ints = lib.transpose(ints.T, axes=(0, 2, 1),
                             out=bufs2).reshape(naoaux, -1)
        bufs[0], bufs[1] = bufs2, bufs1
    else:
        ints = ints.reshape((-1, naoaux)).T
    with blas_full_pool():
        return _metric_solve(low, mode, ints)


def _metric_solve(low, mode, ints):
    """L^-1 (P|mu nu) of one column block, or the eigen-replacement's product,
    overwriting `ints` where LAPACK solves in place."""
    if mode != 'cd':
        return lib.dot(low, ints)
    if ints.flags.c_contiguous:
        trsm, = scipy.linalg.get_blas_funcs(('trsm',), (low, ints))
        return trsm(1.0, low, ints.T, lower=True, trans_a=1, side=1,
                    overwrite_b=True).T
    return scipy.linalg.solve_triangular(low, ints, lower=True,
                                         overwrite_b=True, check_finite=False)


def _int3c_env(mol, auxmol):
    """The libcint environment the three-centre blocks are evaluated in."""
    int3c = gto.moleintor.ascint3(mol._add_suffix('int3c2e'))
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    ao_loc = gto.moleintor.make_loc(bas, int3c)
    cintopt = gto.moleintor.make_cintopt(atm, bas, env, int3c)
    return mol, auxmol, int3c, atm, bas, env, ao_loc, cintopt


def _distributed_cderi(mol, auxmol, low, mode, blocks, comm, timings=None):
    """This rank's contiguous auxiliary rows of cderi, built by every rank at
    once and transposed from columns to rows in one exchange.

    The integrals are cut by AO-pair column, the only index the evaluation
    divides along: the metric factor is triangular, so a row of the result
    reads the whole auxiliary extent of the columns in flight. The result is
    stored cut by auxiliary row, the index J and K sum over. So each rank
    walks its own blocks (round-robin over pyscf's block list, one block per
    rank per round), and each round the ranks exchange the row-slices of the
    blocks they just built, every rank's piece of every block going straight
    into its own slice. The whole tensor crosses the wire once and no rank
    holds more of it than its slice plus one round.
    """
    naux = low.shape[0]
    rank, size = comm.Get_rank(), comm.Get_size()
    row_blocks = [contiguous_block(naux, r, size) for r in range(size)]
    start, stop = row_blocks[rank]
    nao_pair = blocks[-1][2] + blocks[-1][3]
    rows = np.empty((stop - start, nao_pair))
    widest = max(width for _, _, width, _ in blocks)
    bufs = [np.empty((widest, low.shape[1])), np.empty((widest, low.shape[1]))]
    env = _int3c_env(mol, auxmol)
    for cycle in range(-(-len(blocks) // size)):
        t0 = time.time()
        index = cycle * size + rank
        dat = (_solve_column_block(env, low, mode, blocks[index], bufs)
               if index < len(blocks) else np.empty((naux, 0)))
        add_seconds(timings, 'scf_build_integrals', t0)
        t0 = time.time()
        pieces = exchange_blocks(
            [dat[lo:hi] for lo, hi in row_blocks],
            [(stop - start, _round_block(blocks, cycle, r, size)[0])
             for r in range(size)], comm)
        for r, piece in enumerate(pieces):
            offset = _round_block(blocks, cycle, r, size)[1]
            rows[:, offset:offset + piece.shape[1]] = piece
        dat = pieces = None
        add_seconds(timings, 'scf_build_exchange', t0)
    return rows


def _screening_costs(mol, coords, cutoff, make_mask):
    """(estimated cost of each screening block of BLKSIZE points, int64;
    number of (block, shell) pairs the screening keeps).

    A point costs what one SCF call and one f_xc response together do there:
    `XC_COST_PAIR_PRODUCTS` operations for every pair of functions whose
    product the screening keeps (the density from D once, the potential matrix
    twice), `XC_COST_KEPT_AO` for every function it keeps (values and
    gradients contracted into a density and scaled by a potential), and a part
    taken as the same at every point, the AO values and the SCF's density from
    the occupied orbitals. pyscf skips the shells absent from a block in that
    part too, so a block at the molecule's edge is priced above its time.

    A pair counts where both screening indices are nonzero and their sum is at
    least `nbins`, as in pyscf's `lib/dft/nr_numint_sparse.c`. pyscf also drops
    the pairs of shells that overlap too little (its `pair_mask`), so this is
    an upper bound. It takes the SCF's density from D as well, one product
    more, once few enough pairs of shells overlap
    (`NumInt._gen_rho_evaluator`; its GGA threshold is used here).
    """
    screen = make_mask(mol, coords)
    width = np.diff(mol.ao_loc_nr())
    levels = np.iinfo(screen.dtype).max + 1
    # functions[b, s]: number of AOs of screening index s in block b
    functions = np.array([np.bincount(row, weights=width, minlength=levels)
                          for row in screen]).reshape(-1, levels)
    functions = functions.astype(np.int64)
    functions[:, 0] = 0
    at_least = functions[:, ::-1].cumsum(axis=1)[:, ::-1]
    pair_cutoff = cutoff * XC_PAIR_CUTOFF_FACTOR
    nbins = NBINS * 2 - int(NBINS * np.log(pair_cutoff) / np.log(cutoff))
    partner = np.clip(nbins - np.arange(levels), 1, levels - 1)
    pairs = (functions * at_least[:, partner]).sum(axis=1)
    points = np.full(len(screen), BLKSIZE, dtype=np.int64)
    points[-1:] = len(coords) - BLKSIZE * (len(screen) - 1)
    nao, nocc = mol.nao_nr(), (mol.nelectron + 1) // 2
    overlapping = mol.get_overlap_cond() < -np.log(pair_cutoff)
    products, flat = XC_COST_PAIR_PRODUCTS, 2 * XC_COST_AO_VALUES * nao
    # a GGA density from the occupied orbitals: the value and three gradients
    orbital_terms = 4 * nocc * nao
    if width @ overlapping @ width < orbital_terms:
        products += 1
    else:
        flat += int(XC_COST_ORBITAL_PRODUCT * orbital_terms)
    costs = points * (products * pairs + XC_COST_KEPT_AO * at_least[:, 1]
                      + flat)
    return costs, np.count_nonzero(screen)


def _equal_cost_edges(costs, size):
    """The size + 1 edges that cut the blocks into `size` contiguous runs of
    nearly equal cost: edge r is the block boundary nearest to r / size of the
    total, so a run exceeds its share by at most one block's cost. Integer
    arithmetic throughout; a run may be empty.

    costs: positive int64, one per block.
    """
    spent = np.concatenate(([0], np.cumsum(costs, dtype=np.int64)))
    total = int(spent[-1])
    edges = [0]
    for rank in range(1, size):
        goal = total * rank // size
        i = int(np.searchsorted(spent, goal))
        if i > 0 and goal - int(spent[i - 1]) < int(spent[i]) - goal:
            i -= 1
        edges.append(i)
    return edges + [len(costs)]


def _point_range(mol, coords, cutoff, comm, make_mask):
    """[start, stop) of the grid points this rank integrates. Collective.

    Where pyscf's block loop takes its screened kernels (more AOs than
    `numint.SWITCH_SIZE`, or fewer than half of the shells kept) the ranges
    have equal estimated cost (`_screening_costs`) and end on screening
    blocks. Elsewhere its products are dense, every point costs the same, and
    the ranges have equal length in units of ALIGNMENT_UNIT points, which
    keeps the sparse kernels on (`_grid_slice`).

    Each rank estimates an equal share of the blocks and the integers are
    summed, so all ranks cut the same costs even where their own screening
    would round differently.
    """
    npoints, rank, size = len(coords), comm.Get_rank(), comm.Get_size()
    nblocks = -(-npoints // BLKSIZE)
    first, last = contiguous_block(nblocks, rank, size)
    shared = np.zeros(nblocks + 1, dtype=np.int64)
    shared[first:last], shared[-1] = _screening_costs(
        mol, coords[first * BLKSIZE:last * BLKSIZE], cutoff, make_mask)
    reduce_sum(shared, comm)
    costs, kept = shared[:-1], int(shared[-1])
    aligned = npoints % ALIGNMENT_UNIT == 0
    if aligned and (mol.nao_nr() > numint.SWITCH_SIZE
                    or 2 * kept < nblocks * mol.nbas):
        edges = _equal_cost_edges(costs, size)
        return tuple(min(edge * BLKSIZE, npoints)
                     for edge in edges[rank:rank + 2])
    unit = ALIGNMENT_UNIT if aligned else 1
    start, stop = contiguous_block(npoints // unit, rank, size)
    return start * unit, stop * unit


def _grid_slice(mol, coords, weights, cutoff, make_mask):
    """A `Grids` carrying these points and their own screening mask.

    `NumInt.block_loop` turns the sparse AO kernels off on a grid whose length
    is not a multiple of ALIGNMENT_UNIT (`pyscf/dft/numint.py:2816`), and
    pyscf's own grid is padded to that multiple, so a rank's block should be
    too (`_point_range`).

    `non0tab` is rebuilt rather than sliced: it is indexed in blocks of
    BLKSIZE rows of the coordinate array it was made for, so a block that
    starts between two of them starts at the wrong place in rank 0's mask.
    Nothing calls `build` on the result (`block_loop` rebuilds a grid only
    when `coords is None`), and it carries no `atm_idx` or
    `quadrature_weights`, which the quadrature does not read and only a
    grid-response gradient would.
    """
    grids = gen_grid.Grids(mol)
    grids.coords = np.ascontiguousarray(coords)
    grids.weights = np.ascontiguousarray(weights)
    grids.cutoff = cutoff
    grids.non0tab = grids.screen_index = make_mask(mol, grids.coords)
    return grids


def _builds_no_grid(mf):
    """`initialize_grids` for a rank other than 0 while the quadrature handle
    is installed: the grid is rank 0's to build and prune, and it arrives
    inside the quadrature."""
    def initialize_grids(mol=None, dm=None):
        return mf
    return initialize_grids


def exchange_block_rows(nao):
    """Auxiliary rows per block of a rank's J/K build at `nao` AOs: pyscf's
    K loop holds (2, rows, nao, nao), kept under DF_JK_BLOCK_GB, between 4
    and DF_JK_BLOCK_ROWS_MAX. Depends on nao alone, so the K sum's blocking,
    and its bits, never depend on the free memory."""
    return fits(DF_JK_BLOCK_GB, 16.0 * int(nao) ** 2, cap=DF_JK_BLOCK_ROWS_MAX, least=4)


class DistributedDF(InstalledWithDF, df.df.DF):
    """A `with_df` holding one contiguous block of the auxiliary index.

    Subclasses pyscf's DF for the plumbing `_DFHF` expects and for `DF.loop`,
    which yields the stored tensor in blocks: that tensor being this rank's
    rows is the whole mechanism, and `df_jk.get_jk` then sums over them
    without knowing it is computing a partial.

    Every rank calls `get_jk` at the same point of the same SCF loop: it
    locksteps the density, adds this rank's partial to the others' and
    returns the total, which is what pyscf's SCF asked for.
    """

    _keys = {'comm', 'row_slice', 'column_blocks', 'timings', 'omega',
             'numerics'}

    def __init__(self, mol, auxbasis=None, comm=None, timings=None,
                 omega=None, numerics=None):
        super().__init__(mol, auxbasis=auxbasis)
        comm = current_comm() if comm is None else comm
        if comm is None or comm.Get_size() == 1:
            raise ValueError(
                'DistributedDF divides the auxiliary index over ranks and '
                'needs a communicator of more than one. Without one use '
                'pyscf.df.DF, which is what distributed_mean_field falls back '
                'to: a one-rank world must not touch the serial path at all.')
        self.comm = comm
        #: [start, stop) of the auxiliary rows this rank owns, once built.
        self.row_slice = None
        #: Indices, in pyscf's own block list, of the AO-pair column blocks
        #: this rank evaluated. They tile the list across the ranks.
        self.column_blocks = ()
        #: Filled at stage boundaries when a caller wants the wall clock.
        self.timings = timings
        #: The operator the rows are fitted with, pyscf's `range_coulomb`
        #: convention: 0 bare, > 0 long-range erf(omega r)/r, < 0 its
        #: short-range complement.
        self.omega = 0.0 if omega is None else float(omega)
        #: The run's Numerics, whose layout decides how the ranks solve the
        #: metric's eigen-replacement (`rank0_metric_factor`); None: its
        #: defaults.
        self.numerics = numerics
        self._blocks = ()
        self._replaced = None
        self._range_separated = {}

    # -- construction --------------------------------------------------------

    def build(self):
        """This rank's rows of cderi, from the column blocks it evaluates."""
        if self._cderi is not None:
            return self
        # The attenuated operator is read from both molecules' environments
        # while the integrals are evaluated, and from nowhere after.
        with self.mol.with_range_coulomb(self.omega or None):
            return self._build()

    def _build(self):
        """`build` under whichever operator the molecule carries now."""
        log = logger.new_logger(self)
        t0 = (logger.process_clock(), logger.perf_counter())
        t_build = time.time()
        mol = self.mol
        auxmol = self.auxmol = addons.make_auxmol(mol, self.auxbasis)
        low, mode = rank0_metric_factor(mol, auxmol, self.comm,
                                        numerics=self.numerics)
        naux = low.shape[0]
        rank, size = self.comm.Get_rank(), self.comm.Get_size()
        start, stop = contiguous_block(naux, rank, size)
        self.row_slice = (start, stop)
        nao = mol.nao_nr()
        nao_pair = nao * (nao + 1) // 2
        left = memory.left_mb(self.max_memory)
        need = (stop - start) * nao_pair * 8 / 1e6
        peak = need * (1 + DF_EXCHANGE_TRANSIENT_FRACTION)
        whole = naux * nao_pair * 8 / 1e6
        # the slice and the free memory differ per rank: the verdict is the
        # worst rank's, so every rank raises or none does
        short = reduce_max(np.array([peak - left]), self.comm)[0]
        if short > 0:
            ranks_needed = int(np.ceil(whole / left)) if left > 0 else None
            raise MemoryError(
                f'one rank is {short:.0f} MB short of max_memory for its slice '
                f"of the fitted tensor. This rank's {stop - start} of {naux} "
                f'auxiliary rows are {need:.0f} MB, {peak:.0f} MB while the '
                f'exchange that fills them is in flight, and {left:.0f} MB of '
                f'max_memory are left here; the whole tensor is {whole:.0f} MB '
                f'and {ranks_needed} ranks or more would hold it in core. This route '
                'keeps its slice in core by construction and will not spill it '
                'to disk, which is the cost it exists to remove.')
        # pyscf's J/K loops block by min(blockdim, free memory): a block of
        # this many rows keeps their buffers under DF_JK_BLOCK_GB
        self.blockdim = exchange_block_rows(nao)
        blocks = self._blocks = _column_blocks(mol, nao_pair, naux, size)
        self.column_blocks = tuple(int(i) for i
                                   in partition(len(blocks), rank, size))
        self._cderi = _distributed_cderi(mol, auxmol, low, mode, blocks,
                                         self.comm, self.timings)
        low = None
        add_count(self.timings, 'scf_build_blocks', len(self.column_blocks))
        add_seconds(self.timings, 'scf_build_slices', t_build)
        log.timer('cderi rows %d:%d of %d from %d of %d column blocks '
                  '(%.0f MB here, %.0f MB whole)'
                  % (start, stop, naux, len(self.column_blocks), len(blocks),
                     need, whole), *t0)
        return self

    def reset(self, mol=None):
        super().reset(mol)
        if mol is not None:
            self.row_slice = None
            self.column_blocks = ()
            self._range_separated = {}
        return self

    def range_separated(self, omega):
        """This rank's rows of the tensor fitted with the attenuated operator
        `omega`, one object per omega, built on the first request -- which
        every rank makes at the same point of its SCF, since the build is
        collective."""
        key = omega_key(omega)
        rows = self._range_separated.get(key)
        if rows is None:
            rows = DistributedDF(self.mol, auxbasis=self.auxbasis,
                                 comm=self.comm, timings=self.timings,
                                 omega=omega, numerics=self.numerics)
            rows.max_memory = self.max_memory
            rows.stdout, rows.verbose = self.stdout, self.verbose
            with blas_single_threaded():
                rows.build()
            self._range_separated[key] = rows
        rows.timings = self.timings
        return rows

    # -- the interface _DFHF calls ------------------------------------------

    def get_jk(self, dm, hermi=1, with_j=True, with_k=True,
               direct_scf_tol=1e-13, omega=None):
        """The whole J and K of rank 0's density, from every rank's rows of
        the tensor fitted with the operator `omega` (None or 0 the bare one).
        Collective: every rank calls it at the same point of its SCF."""
        dms = lockstep_density(dm, self.comm, self.timings)
        rows = self.range_separated(omega) if omega else self
        vj, vk = rows.partial_jk(dms, hermi, with_j, with_k, direct_scf_tol)
        # K on the read columns is K C C^+, not symmetric
        on_columns = (getattr(dms, 'read_columns', None) is not None
                      and np.ndim(dms) == 2)
        return self._reduce_jk(vj, vk, with_j, with_k,
                               symmetric=(hermi == 1, hermi == 1
                                          and not on_columns))

    def partial_jk(self, dm, hermi=1, with_j=True, with_k=True,
                   direct_scf_tol=1e-13):
        """This rank's rows' contribution to J and K.

        `df_jk.get_jk` on this object: the contraction is pyscf's, and it sums
        over the rows `DF.loop` yields, which are the ones this rank owns. A
        rank that owns none contributes zeros (surplus ranks are a legitimate
        configuration, and pyscf's accumulator would meet no block at all).
        """
        if self._cderi is None:
            self.build()
        t0 = time.time()
        columns = getattr(dm, 'read_columns', None)
        if self._cderi.shape[0] == 0:
            zero = np.zeros(np.shape(dm))
            vj, vk = zero, zero.copy()
        elif with_k and columns is not None and np.ndim(dm) == 2:
            vj = (df_jk.get_jk(self, dm, hermi, True, False, direct_scf_tol)[0]
                  if with_j else None)
            vk = self._exchange_on_columns(np.asarray(dm), columns)
        else:
            vj, vk = df_jk.get_jk(self, dm, hermi, with_j, with_k,
                                  direct_scf_tol)
        add_seconds(self.timings, 'scf_fock_jk', t0)
        add_count(self.timings, 'scf_requests_jk')
        return (vj if with_j else None), (vk if with_k else None)

    def _exchange_on_columns(self, dm, columns):
        """This rank's rows' K[dm] where the caller reads it only as K C.

        A density tagged `read_columns` = C (nao, k) belongs to a caller that
        uses the potential only through v C (`multipliers.rotation_gradient`
        reads the occupied columns of C^T G C). K C = sum_Q L_Q dm (L_Q C)
        costs 3 naux nao^2 k against the 2 naux nao^3 of a general K, and
        (K C) C^+ stands for K: it is linear in the rows, so the ranks'
        partials add up to the total's, and (K C) C^+ C = K C because C has
        full column rank. Any other reader of a tagged density's potential
        would get a different matrix, which is why only the caller that
        reads columns sets the tag.
        """
        C = np.ascontiguousarray(columns, dtype=float)
        nao, k = C.shape
        KC = np.zeros((nao, k))
        for eri1 in self.loop(exchange_block_rows(nao)):
            L = lib.unpack_tril(eri1).reshape(-1, nao)       # (nb nao, nao)
            nb = L.shape[0] // nao
            X = (L @ C).reshape(nb, nao, k)                  # L_Q C
            T = dm @ X.transpose(1, 0, 2).reshape(nao, nb * k)
            T = np.ascontiguousarray(
                T.reshape(nao, nb, k).transpose(1, 0, 2)).reshape(nb * nao, k)
            KC += L.T @ T                                    # L_Q symmetric
        return KC @ np.linalg.pinv(C)

    def _reduce_jk(self, vj, vk, with_j, with_k, symmetric=(False, False)):
        """The ranks' partials added, in one reduction of both matrices.

        The sum over the auxiliary index is re-associated here (rank
        boundaries first, then rows within a rank), so J and K differ from the
        serial ones in the last bits. `reduce_sum` adds in rank order, so they
        differ in the same last bits on every rank and in every repeat.
        symmetric: (J's, K's) flag; a symmetric one travels as its lower
        triangle (`reduce_parts`).
        """
        t0 = time.time()
        pick = [(x, sym) for x, want, sym in ((vj, with_j, symmetric[0]),
                                              (vk, with_k, symmetric[1]))
                if want]
        out = iter(reduce_parts([x for x, _ in pick], self.comm,
                                symmetric=[sym for _, sym in pick]))
        add_seconds(self.timings, 'scf_reduce', t0)
        return (next(out) if with_j else None), (next(out) if with_k else None)

    def release(self):
        """Drop this rank's rows of every tensor it holds, the attenuated
        operators' included, and the object with them."""
        self.uninstall()
        for rows in self._range_separated.values():
            rows.release()
        self._range_separated = {}
        self._cderi = None
        self.row_slice, self.column_blocks, self._blocks = None, (), ()
        return self


class DistributedNumInt(numint.NumInt):
    """The numint whose quadrature runs on this rank's block of grid points.

    `pyscf/dft/rks.py::get_veff` reaches the grid through `ks._numint.nr_rks`,
    so this object standing in for `mf._numint` is the whole hook. Everything
    it does not override (`eval_xc_eff`, `get_rho`, the response kernels a
    later TDDFT or gradient asks for) is pyscf's and runs on whatever grid it
    is handed, which on rank 0 is still the whole one.

    Every rank calls the quadrature at the same point of the same SCF loop: it
    locksteps the density, adds this rank's points' partial to the others' and
    returns the total. The grid itself travels once per epoch, rank 0's count
    of how many times the grid it was handed has changed: the SCF's first
    Fock build prunes it by density, and that is a decision, so the other
    ranks take rank 0's points rather than repeat it.

    split: False gives rank 0 every point and the other ranks none, which is
           the quadrature whole on rank 0 with its result shared through the
           same reduction.
    """

    _keys = {'comm', 'mol', 'point_slice', 'timings', 'split'}

    def __init__(self, ni, mol, comm=None, timings=None, split=True):
        self.__dict__.update(ni.__dict__)
        comm = current_comm() if comm is None else comm
        if comm is None or comm.Get_size() == 1:
            raise ValueError(
                'DistributedNumInt divides the grid over ranks and needs a '
                'communicator of more than one; without one the mean '
                "field's own numint is the quadrature.")
        self.mol = mol
        self.comm = comm
        self.split = bool(split)
        #: [start, stop) of rank 0's grid this rank integrates, once known.
        self.point_slice = None
        #: Filled at stage boundaries when a caller wants the wall clock.
        self.timings = timings
        self._grids = None
        self._source = self._source_coords = None
        self._epoch = 0
        self._replaced = None

    # -- the interface get_veff calls ---------------------------------------

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None):
        """(nelec, E_xc, V_xc) over the whole grid, from every rank's block."""
        return self._quadrature('nr_rks', mol, grids, xc_code, dms,
                                relativity, hermi, max_memory, verbose)

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None):
        """The same for a spin-polarized density; the partials still add."""
        return self._quadrature('nr_uks', mol, grids, xc_code, dms,
                                relativity, hermi, max_memory, verbose)

    def nr_nlc_vxc(self, mol, grids, xc_code, dm, relativity=0, hermi=1,
                   max_memory=2000, verbose=None):
        """The non-local correlation on rank 0's whole NLC grid, shared.

        VV10 is a double sum over the points, not a sum of blocks, so rank 0
        integrates it alone and the others add zeros to the reduction: their
        own `nlcgrids` was never built while this handle was installed.
        """
        t0 = time.time()
        if self.comm.Get_rank() == 0:
            partial = numint.nr_nlc_vxc(self, mol, grids, xc_code, dm,
                                        relativity, hermi, max_memory,
                                        verbose)
        else:
            partial = (0.0, 0.0, np.zeros(np.shape(dm)[-2:]))
        add_seconds(self.timings, 'scf_fock_xc', t0)
        return self._reduce_xc(partial, hermi)

    def _quadrature(self, method, mol, grids, xc_code, dms, relativity, hermi,
                    max_memory, verbose):
        """One collective quadrature: rank 0's grid decision, the density
        locked, this rank's points integrated, the partials added.

        `max_memory` is rank 0's, since it sets how `block_loop` blocks the
        points and so the order of the sums inside a rank's partial.
        """
        max_memory = self._follow_grid(mol, grids, max_memory)
        dms = lockstep_density(dms, self.comm, self.timings)
        return self._reduce_xc(self.partial_xc(method, mol, xc_code, dms,
                                               relativity, hermi, max_memory,
                                               verbose), hermi)

    def _follow_grid(self, mol, grids, max_memory):
        """Rank 0's grid decision on every rank, this rank's points of it
        taken where it is new; rank 0's `max_memory`, at most XC_BLOCK_MAX_MB.
        Collective."""
        t0 = time.time()
        header = None
        if self.comm.Get_rank() == 0 and grids.coords is not None:
            fresh = (self._source is not grids or self._grids is None
                     or self._source_coords is not grids.coords)
            header = (fresh, grids.weights.size, float(grids.cutoff),
                      max_memory)
        header = broadcast(header, self.comm)
        if header is None:
            raise ValueError(
                "rank 0's grid has no points: rank 0 builds the grid "
                "(pyscf's own Grids.build, with its pruning) and broadcasts "
                'it, so it must exist before the quadrature is asked for.')
        fresh, npoints, cutoff, max_memory = header
        if fresh:
            self._take_grid(mol, grids, npoints, cutoff)
        add_seconds(self.timings, 'scf_grid' if fresh else 'scf_lockstep', t0)
        return min(max_memory, XC_BLOCK_MAX_MB)

    # -- the response quadrature an orbital-response solve calls -------------

    def cache_xc_kernel(self, mol, grids, xc_code, mo_coeff, mo_occ, spin=0,
                        max_memory=2000):
        """(rho0, v_xc, f_xc) at this rank's points of rank 0's grid.

        Pointwise quantities, so this rank's block of them is what its
        partial of `nr_rks_fxc` reads and nothing is reduced; the
        orbitals are rank 0's. Collective (the grid decision).
        """
        max_memory = self._follow_grid(mol, grids, max_memory)
        mo_coeff, mo_occ = lockstep((np.asarray(mo_coeff), np.asarray(mo_occ)),
                                    self.comm, check=True)
        grids_here, npoints = self._grids, self._grids.weights.size
        if npoints == 0:
            # libxc on no points: the shapes from one zero-weight point
            grids_here = _grid_slice(mol, np.zeros((1, 3)), np.zeros(1),
                                     self._grids.cutoff, self.make_mask)
        out = numint.cache_xc_kernel(self, mol, grids_here, xc_code, mo_coeff,
                                     mo_occ, spin, max_memory)
        return tuple(np.asarray(a)[..., :npoints] for a in out)

    def nr_rks_fxc(self, mol, grids, xc_code, dm0, dms, relativity=0,
                   hermi=0, rho0=None, vxc=None, fxc=None, max_memory=2000,
                   verbose=None):
        """f_xc . dms over the whole grid, from every rank's block of points
        and of the kernel `cache_xc_kernel` returned. Collective.

        A sum over grid points like `nr_rks`'s V_xc, so the partials add in
        one reduction; the GGA hermitization inside is linear and commutes
        with it. `max_memory` is rank 0's (it blocks the points).
        """
        max_memory = self._follow_grid(mol, grids, max_memory)
        npoints = self._grids.weights.size
        if fxc is not None and np.shape(fxc)[-1] != npoints:
            raise ValueError(
                f'the response kernel holds {np.shape(fxc)[-1]} points and '
                f'this rank integrates {npoints}: it was cached on another '
                'grid than the one rank 0 now holds, so it would be read '
                'against the wrong points.')
        dms = lockstep_density(dms, self.comm, self.timings)
        t0 = time.time()
        partial = numint.nr_rks_fxc(self, mol, self._grids, xc_code, dm0, dms,
                                    relativity, hermi, rho0, vxc, fxc,
                                    max_memory, verbose)
        add_seconds(self.timings, 'scf_fock_xc', t0)
        t0 = time.time()
        out = reduce_parts([partial], self.comm, symmetric=[hermi == 1])[0]
        add_seconds(self.timings, 'scf_reduce', t0)
        return out

    def _take_grid(self, mol, grids, npoints, cutoff):
        """This rank's points of rank 0's new grid, with a mask built for
        them; rank 0's whole grid itself where rank 0 owns every point."""
        rank = self.comm.Get_rank()
        self._epoch += 1
        if rank == 0:
            self._source, self._source_coords = grids, grids.coords
        if not self.split:
            if rank == 0:
                self._grids, self.point_slice = grids, (0, npoints)
            else:
                empty = np.empty((0, 3)), np.empty(0)
                self._grids = _grid_slice(mol, *empty, cutoff, self.make_mask)
                self.point_slice = (npoints, npoints)
            return
        if rank == 0:
            coords = np.ascontiguousarray(grids.coords)
            weights = np.ascontiguousarray(grids.weights)
        else:
            coords, weights = np.empty((npoints, 3)), np.empty(npoints)
        replicate(coords, weights, comm=self.comm)
        start, stop = self.point_slice = _point_range(
            mol, coords, cutoff, self.comm, self.make_mask)
        self._grids = _grid_slice(mol, coords[start:stop], weights[start:stop],
                                  cutoff, self.make_mask)

    def partial_xc(self, method, mol, xc_code, dms, relativity=0, hermi=1,
                   max_memory=2000, verbose=None):
        """This rank's points' contribution to (nelec, E_xc, V_xc).

        pyscf's own quadrature on a `Grids` that holds only those points: the
        module-level `numint.nr_rks`, because the bound one is this object's
        collective. A rank whose block is empty meets no block in `block_loop`
        and returns zeros, which is what a surplus rank should contribute.
        """
        t0 = time.time()
        out = getattr(numint, method)(self, mol, self._grids, xc_code, dms,
                                      relativity, hermi, max_memory, verbose)
        add_seconds(self.timings, 'scf_fock_xc', t0)
        add_count(self.timings, 'scf_requests_xc')
        return out

    def _reduce_xc(self, partial, hermi=0):
        """(nelec, excsum, vmat) added over the ranks in one reduction.

        All three are sums over grid points (the electron count, the
        exchange-correlation energy and its potential matrix), so a block of
        points is a partial of each. The GGA hermitization inside `nr_rks` is
        linear (V + V^T), so it commutes with the sum over blocks. A hermi=1
        potential travels as its lower triangle (`reduce_parts`).
        """
        nelec, excsum, vmat = partial
        t0 = time.time()
        out = reduce_parts([nelec, excsum, vmat], self.comm,
                           symmetric=[False, False, hermi == 1])
        add_seconds(self.timings, 'scf_reduce', t0)
        scalar = [float(x) if np.ndim(x) == 0 else x for x in out[:2]]
        return scalar[0], scalar[1], out[2]

    # -- installation --------------------------------------------------------

    def install(self, mf):
        """Answer this mean field's quadrature until `uninstall`; on a rank
        other than 0 its `initialize_grids` builds nothing meanwhile."""
        if mf._numint is not self:
            grids = None
            if self.comm.Get_rank() != 0:
                grids = [('initialize_grids',
                          mf.__dict__.get('initialize_grids'))]
                mf.initialize_grids = _builds_no_grid(mf)
            self._replaced = (mf, mf._numint, grids)
            mf._numint = self
        return self

    def uninstall(self):
        """Put the mean field's own numint back, keeping this rank's points.

        Everything this object does not override runs on whatever grid it is
        handed, so a response kernel a later TDDFT asks for would quietly
        integrate one rank's block: it answers the quadrature only while a
        distributed stage is running.
        """
        entry, self._replaced = self._replaced, None
        if entry is not None:
            mf, ni, grids = entry
            mf._numint = ni
            if grids is not None:
                _restore_methods(mf, grids)
        return self

    def release(self):
        """Drop this rank's points, and the object with them."""
        self.uninstall()
        self._grids = self._source = self._source_coords = None
        self.point_slice = None
        return self


def distributed_df_jk(mf, comm=None, timings=None, numerics=None):
    """Give `mf` a `with_df` holding one block of the auxiliary index per rank.

    Returns the object, built and installed, or None on a one-rank world,
    where `mf` is left as it came in. From here every rank's
    `mf.get_jk` is the collective; `uninstall()` puts back the mean field's
    own DF object while the slice stays. `distributed_fock` is that bracket
    and `distributed_mean_field` the whole sequence for an SCF.

    Only pyscf's own `DF` is replaced by fitted rows: its J/K is the
    contraction of the fitted three-centre tensor that the slices divide. An
    `ISDFJK` answers J/K from interpolated factors, and gets the handle that
    divides those (`distributed_isdf_jk.DistributedISDFJK`: its grid tiles
    and auxiliary shells). Any other subclass answers J/K its own way, and
    swapping in plain density-fitted rows would converge a different mean
    field without a word, so it is refused on every rank.
    """
    comm = current_comm() if comm is None else comm
    if comm is None or comm.Get_size() == 1:
        return None
    with_df = getattr(mf, 'with_df', None)
    if with_df is None:
        raise ValueError(
            'distributed J/K replaces a density fit; mf carries no with_df. '
            'Build it with mf.density_fit(), identically on every rank.')
    if isinstance(with_df, DistributedDF):
        return with_df
    if (isinstance(with_df, ISDFJK)
            or isinstance(getattr(with_df, 'source', None), ISDFJK)):
        return distributed_isdf_jk(mf, comm, timings)
    if type(with_df) is not df.df.DF:
        raise NotImplementedError(
            f"{type(with_df).__name__} is not pyscf's DF: the distributed SCF "
            'slices the rows of a density-fitted three-centre tensor and '
            'answers J/K from those rows only, so the J/K this with_df '
            'computes would be replaced by plain density fitting. Converge '
            'this mean field serially (comm=None, or inside '
            'distributed(None)), or build it with mf.density_fit().')
    dist = DistributedDF(mf.mol, auxbasis=with_df.auxbasis, comm=comm,
                         timings=timings, numerics=numerics)
    dist.max_memory = with_df.max_memory
    dist.stdout, dist.verbose = with_df.stdout, with_df.verbose
    dist.install(mf)
    with blas_single_threaded():
        dist.build()
    return dist


def distributed_numint(mf, comm=None, timings=None, split=True):
    """Give `mf` a `_numint` that integrates only this rank's grid points.

    Returns the object, or None where there is nothing to divide: a one-rank
    world, or a mean field with no exchange-correlation grid at all (a
    Hartree-Fock one, whose whole Fock build is already J and K). The grid
    itself is not touched here: rank 0 builds it inside its own SCF, where
    pyscf prunes it against the first density, and it travels on the first
    quadrature. `split=False` keeps every point on rank 0.
    """
    comm = current_comm() if comm is None else comm
    if comm is None or comm.Get_size() == 1:
        return None
    ni = getattr(mf, '_numint', None)
    if ni is None:
        return None
    if isinstance(ni, DistributedNumInt):
        return ni
    if type(ni) is not numint.NumInt:
        raise NotImplementedError(
            f'{type(ni).__name__} is not the one-component quadrature this '
            'splits. A two- or four-component numint integrates a spinor '
            'density whose partials this reduction does not describe.')
    return DistributedNumInt(ni, mf.mol, comm, timings=timings,
                             split=split).install(mf)


def share_distributed(source, *targets, quadrature=True):
    """Hand `source`'s distributed handles (`distributed_handles`) to each of
    `targets` that holds none: mean fields on the same fit, so a stage that
    differences two of them reads the one distributed SCF's slices.
    quadrature=False hands the J/K handle alone, for a Hartree-Fock target
    of a Kohn-Sham source: it has no grid to answer."""
    handles = getattr(source, '_distributed', None)
    if handles is None:
        return
    if not quadrature:
        handles = (handles[0], None, handles[2])
    for target in targets:
        if getattr(target, '_distributed', None) is None:
            target._distributed = handles
            _share_placement(source, target)


def _share_placement(source, target):
    """Where `source`'s ISDF fit pivoted its points (`selection`, the clouds
    and their owners), hand them to `target`'s, which stands on the same
    slices and never places its grid: its force's point chain then closes on
    the points the slices were fitted on, not on the unpivoted parent."""
    src = getattr(source, 'with_df', None)
    dst = getattr(target, 'with_df', None)
    held = getattr(src, 'selection', None)
    if (held is not None and dst is not None
            and getattr(dst, 'selection', 0) is None
            and getattr(dst, 'coords', 0) is None):
        dst.selection = held


def distributed_timings(mf):
    """The stage clock a distributed SCF left on `mf` (`TIMING_KEYS`, on every
    rank), or None where the mean field did not run over ranks."""
    return getattr(mf, '_distributed_timings', None)


def release_distributed(mf):
    """Drop `mf`'s handles and the slices they hold.

    The memory they hold is the slice: this rank's rows of the fitted tensor,
    naux/nranks x nao(nao+1)/2 x 8 bytes, plus this rank's grid points and
    their screening mask, and on rank 0 a reference to the whole grid.
    That is the SCF's own working set kept alive after it; a caller that will
    not build another Fock matrix from this mean field should say so here.
    """
    handles = getattr(mf, '_distributed', None)
    if handles is None:
        return mf
    for part in handles[:2]:
        if part is not None:
            part.release()
    del mf._distributed
    return mf


#: The continua whose calls answer rank 0's numbers (`_lock_solvent`), held
#: weakly: the mark dies with the solvent object, which is pyscf's.
_RANK_LOCKED = weakref.WeakSet()


def _lock_solvent(mf, comm, timings):
    """`mf.with_solvent`'s calls answering rank 0's numbers until
    `_unlock_solvent`; what to put back, or None.

    pyscf's continuum adds itself to a Fock build in two calls
    (`_SOLVENT_CALLS`). `kernel(dm)` is the reaction field of the SCF
    density, (e_solvent, v_solvent): `get_veff` only TAGS the J/K matrix with
    it and `get_fock` and `energy_elec` add it, once per cycle. `_B_dot_x(dm1)`
    is its linear response, which an equilibrium response function adds (a
    Newton step on the solvated orbital Hessian). Every rank computes them
    from the density the J/K entry lockstepped, and the result is
    lockstepped to rank 0's (checked: only a rank apart moves anything). The
    loop's energy, Fock matrix and DIIS then read the same reaction field on
    every rank, which is what keeps the replicated drivers in step.

    Their cost is the surface potential, (nao, nao, n_surf) three-centre
    integrals, which is not small on a large molecule. Every rank enters both
    calls here at the same point, so the block attaches `comm` to the
    continuum (`attach_cavity_comm`): a continuum that splits its surface points
    over ranks (`environments.pcm_factorization.tile_cavity`) reads it, and
    any other ignores it.

    None where `mf` carries no continuum, or an enclosing block already
    locked it.
    """
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is None or solvent in _RANK_LOCKED:
        return None
    saved = []
    for name in _SOLVENT_CALLS:
        if not hasattr(solvent, name):
            continue
        saved.append((name, solvent.__dict__.get(name)))
        setattr(solvent, name, _locked_call(getattr(solvent, name), comm,
                                            timings))
    attach_cavity_comm(solvent, comm)
    _RANK_LOCKED.add(solvent)
    return solvent, saved


def _unlock_solvent(locked):
    """The continuum's own calls back (`_lock_solvent`)."""
    if locked is None:
        return
    solvent, saved = locked
    _restore_methods(solvent, saved)
    detach_cavity_comm(solvent)
    _RANK_LOCKED.discard(solvent)


def _locked_call(func, comm, timings):
    """`func`, its result rank 0's on every rank (a checked `lockstep`)."""
    def call(*args, **kwargs):
        out = func(*args, **kwargs)
        t0 = time.time()
        out = lockstep(out, comm, check=True)
        add_seconds(timings, 'scf_lockstep', t0)
        return out
    return call


@contextlib.contextmanager
def distributed_fock(mf, comm=None, split_grid=True, timings=None, build=True,
                     numerics=None):
    """`mf` answering J/K and the quadrature over the ranks inside the block.

    Yields the (J/K, quadrature, comm) handles, or None where there is nothing
    distributed (no communicator, a world of one, or `build=False` on a mean
    field that carries no handles). Inside the block every rank's Fock pieces
    are collectives, so every rank runs the same calls. On the way out the
    mean field has pyscf's own objects back and the handles stay on
    `mf._distributed`.

    `build=False` is for a stage that is only worth distributing if the SCF
    already paid for the slices: building them here costs the whole slice
    build again, which can exceed what the stage saves.

    Blocks nest: an inner block leaves installed what an enclosing one
    installed, so a routine may bracket its own Fock pieces whoever calls it.

    A mean field in a continuum (`mf.with_solvent`, pyscf's PCM) has its
    reaction field locked inside the block as well (`_lock_solvent`): every
    rank computes it from the lockstepped density and every rank ends on
    rank 0's.

    numerics: the run's Numerics the handles are built on (the layout's
    shared eigensolve of the metric); a block that only reuses handles
    (`build=False`) builds nothing and reads none.
    """
    comm = current_comm() if comm is None else comm
    handles = distributed_handles(mf, comm)
    if comm is not None and comm.Get_size() > 1 and not build:
        # Whether this stage is distributed at all is rank 0's to decide: one
        # rank entering the collective while another builds locally is a
        # deadlock rather than a wrong number.
        if not broadcast(handles is not None, comm):
            handles = None
        elif handles is None:
            raise RuntimeError(
                'rank 0 holds the distributed Fock handles for this mean '
                'field and this rank does not, so it cannot take part in the '
                'collectives rank 0 is about to enter. They are made and '
                'released together; release_distributed on some ranks only '
                'is what leaves them like this.')
    if handles is None and (comm is None or comm.Get_size() == 1 or not build):
        yield None
        return
    if handles is None:
        handles = (distributed_df_jk(mf, comm, timings, numerics),
                   distributed_numint(mf, comm, timings, split=split_grid),
                   comm)
        mf._distributed = handles
        parts = [part for part in handles[:2] if part is not None]
    else:
        # An enclosing block's handles stay installed when this one ends.
        parts = [part for part in handles[:2]
                 if part is not None and part._replaced is None]
        for part in parts:
            part.install(mf)
    for part in parts:
        part.timings = timings
    solvent = _lock_solvent(mf, comm, timings)
    try:
        yield handles
    finally:
        _unlock_solvent(solvent)
        for part in parts:
            # A handle between stages measures nothing: the next stage says
            # where its own numbers go, and a stale dict would take the
            # static exchange's Fock pieces into the SCF's record.
            part.timings = None
            part.uninstall()


def distributed_df_storage(mf, comm=None):
    """What one rank holds of the fitted tensor under this split, in GB.

    `Base.utils.parallel.memory.describe_df_storage` reads the mean field's own DF
    object, which is the whole tensor and is not what a rank stores here; and
    after `distributed_mean_field` has put that object back, unbuilt, there is
    nothing resident for it to read. This answers the same question for
    the split: how many of the naux rows this rank owns, what they weigh, and
    what the tensor would have weighed on every rank.
    """
    comm = current_comm() if comm is None else comm
    auxmol = addons.make_auxmol(mf.mol, getattr(mf.with_df, 'auxbasis', None))
    naux, nao = auxmol.nao_nr(), mf.mol.nao_nr()
    nao_pair = nao * (nao + 1) // 2
    rank, size = ((0, 1) if comm is None
                  else (comm.Get_rank(), comm.Get_size()))
    start, stop = contiguous_block(naux, rank, size)
    # The attenuated operators' rows, read off the handles a range-separated
    # SCF left on the mean field: their metric has its own rank.
    handles = distributed_handles(mf, comm)
    attenuated = ([] if handles is None or handles[0] is None
                  else list(getattr(handles[0], '_range_separated',
                                    {}).values()))
    return dict(naux=naux, ranks=size, rows=stop - start,
                slice_gb=(stop - start) * nao_pair * 8 / BYTES_PER_GB,
                whole_gb=naux * nao_pair * 8 / BYTES_PER_GB,
                range_separated_gb=sum(int(np.size(r._cderi)) * 8 / BYTES_PER_GB
                                       for r in attenuated
                                       if r._cderi is not None))


def distributed_mean_field(mf, comm=None, dm0=None, split_grid=True,
                           numerics=None):
    """`mf` converged, on every rank, with its Fock build divided over them.

    Takes an unconverged density-fitted mean field that every rank built
    identically, and returns rank 0's converged one on all of them. Every rank
    runs pyscf's SCF driver unchanged against the reduced J/K and the reduced
    quadrature, whose entry locksteps keep the loops in step; the settings
    that end the loop are rank 0's from the start, and the converged spectrum,
    orbitals, occupations, energy, flag and grid are rank 0's at the end, so
    the ranks agree bitwise before anything downstream decides a grid size or
    a point count from them.

    comm: defaults to `current_comm()`. numerics: the run's Numerics, whose
    layout.shared_eigensolve_min decides whether the ranks solve the loop's
    generalized eigenproblem together through ELPA (None: its default).

    `split_grid=False` leaves the exchange-correlation quadrature whole on rank
    0 and divides the fit alone, which is the two effects timed apart rather
    than a cheaper route: it is the same answer, and slower.

    A distributed run leaves its wall clock, stage by stage, on
    `mf._distributed_timings` (`TIMING_KEYS`, on every rank) and its
    handles on `mf._distributed`, so the next stage to want a Fock piece over
    the same ranks reuses this rank's slices instead of building them again.
    Both travel on the mean field rather than in a return value because the
    callers keep the mean field and drop the return, and under an underscore
    because that is what pyscf's `check_sanity` leaves alone. The handles hold
    the slice: `release_distributed` is how a caller gives it back.

    Without a communicator, or on a world of one, this is `mf.kernel()` with
    the DIIS extrapolation on a scaled matrix (`scaled_diis.ScaledCDIIS`) in
    place of pyscf's, and nothing else: it carries neither timings nor
    handles. Under ranks the DIIS is `distributed_diis.DistributedCDIIS`,
    which extrapolates the same way.

    Inside `scf_prelude` a mean field marked as a prelude (`mark_prelude`)
    with no continuum of its own is converged to the prelude's thresholds
    instead of its own, which it carries again on return.
    """
    tol = _prelude_tol(mf)
    if tol is None:
        return _converged_mean_field(mf, comm, dm0, split_grid, numerics)
    own = mf.conv_tol, mf.conv_tol_grad
    mf.conv_tol, mf.conv_tol_grad = tol
    try:
        return _converged_mean_field(mf, comm, dm0, split_grid, numerics)
    finally:
        mf.conv_tol, mf.conv_tol_grad = own


#: The thresholds of the open `scf_prelude` contexts, innermost last (they
#: nest).
_PRELUDES = []


@contextlib.contextmanager
def scf_prelude(numerics):
    """Inside: the mean field `distributed_mean_field` converges is a prelude,
    whose density only starts another SCF -- the gas-phase SCF before a
    continuum's, which converges to its own thresholds from it.

    numerics: the run's Numerics, whose `scf.prelude_tol` (SCF_PRELUDE_TOL)
    is the (conv_tol, conv_tol_grad) a prelude is converged to, the gas SCF's
    cycles cut by most of its length; None there converges every mean field
    to its own. Only a
    mean field its builder marked as one (`mark_prelude`) is a prelude; one
    that carries a continuum itself (`with_solvent`, the SCF a caller keeps)
    is converged to its own.
    """
    _PRELUDES.append(required_numerics(numerics, 'scf_prelude').scf.prelude_tol)
    try:
        yield
    finally:
        _PRELUDES.pop()


def mark_prelude(mf):
    """Mark `mf` as one whose SCF may be a prelude: inside `scf_prelude` its
    density only starts another SCF, and it is converged to the prelude's
    thresholds. Returns `mf`."""
    mf._scf_prelude = True
    return mf


def _prelude_tol(mf):
    """The thresholds `distributed_mean_field` converges `mf` to in place of
    its own, None outside a prelude (`scf_prelude`) or for a mean field not
    marked as one (`mark_prelude`)."""
    if (not _PRELUDES or hasattr(mf, 'with_solvent')
            or not getattr(mf, '_scf_prelude', False)):
        return None
    return _PRELUDES[-1]


def _converged_mean_field(mf, comm, dm0, split_grid, numerics=None):
    """`distributed_mean_field` at the mean field's own thresholds."""
    comm = current_comm() if comm is None else comm
    if comm is None or comm.Get_size() == 1:
        fit_by_spectrum(mf)
        saved = install_scaled_diis(mf)
        try:
            # pyscf's OpenMP runs the Fock build here as on the ranks below,
            # so BLAS is held at one thread here too: a world of one
            # left the two pools spinning against each other
            with blas_single_threaded(), progress.stage('scf'):
                mf.kernel(dm0=dm0)
        finally:
            _restore_methods(mf, saved)
        return mf
    timings = {}
    t_start = time.time()
    stats0 = lockstep_stats()
    _lockstep_exit_settings(mf, comm, timings)
    with distributed_fock(mf, comm, split_grid, timings, numerics=numerics):
        saved = (_time_stages(mf, timings) + _driver_stages(mf, timings)
                 + _shared_eigh(mf, comm, numerics))
        # The checkpoint is rank 0's to write: two ranks writing one HDF5
        # file corrupt it.
        chkfile = mf.chkfile
        if comm.Get_rank() != 0:
            mf.chkfile = None
        checkpoint = _ThrottledCheckpoint(mf, SCF_CHKFILE_INTERVAL_S)
        saved += checkpoint.saved + (install_distributed_diis(mf, comm)
                                     or install_scaled_diis(mf))
        before = {key: timings.get(key, 0.0) for key in _KERNEL_STAGES}
        t_kernel = time.time()
        try:
            # pyscf's own OpenMP runs the Fock build (the DF contraction,
            # `nr_rks` on the DFT grid), so BLAS is held at one thread and the
            # two pools stop spinning against each other; the ISDF handle's
            # GEMM stages (its row fit, Z, K) and the loop's own dense linear
            # algebra (`_DRIVER_STAGES`) take the pool back inside
            # (`blas_full_pool`).
            with blas_single_threaded(), progress.stage('scf'):
                mf.kernel(dm0=dm0)
        finally:
            checkpoint.flush()
            mf.chkfile = chkfile
            _restore_methods(mf, saved)
        _driver_time(timings, before, t_kernel)
    _lockstep_result(mf, comm, timings)
    stats = lockstep_stats()
    timings['scf_lockstep_mb'] = (stats['bytes'] - stats0['bytes']) / 1e6
    timings['scf_lockstep_skipped_mb'] = (stats['skipped_bytes']
                                          - stats0['skipped_bytes']) / 1e6
    return _attach_timings(mf, timings, t_start)


class _ThrottledCheckpoint:
    """`mf.dump_chk` writing a cycle's checkpoint only when the last write is
    at least `interval` seconds old; `flush` writes the newest cycle held back.

    pyscf's loop writes the checkpoint after every cycle on the ranks that
    carry a `chkfile` (rank 0 alone here), and every other rank waits for that
    write at the next collective. What a restart reads is the newest write, so
    holding a cycle back costs a restart at most `interval` seconds of SCF; the
    held cycle is written by `flush`, which `distributed_mean_field` calls when
    the loop ends, raise or no raise. The written content is pyscf's own
    `dump_chk` of that cycle. `interval` <= 0 is pyscf's every-cycle write.
    """

    def __init__(self, mf, interval):
        self.saved = [('dump_chk', mf.__dict__.get('dump_chk'))]
        self._dump, self.interval = mf.dump_chk, float(interval)
        self._last, self._held = None, None
        mf.dump_chk = self

    def __call__(self, envs_or_file):
        now = time.time()
        if (not isinstance(envs_or_file, dict) or self.interval <= 0
                or self._last is None or now - self._last >= self.interval):
            self._held = None
            self._last = now
            return self._dump(envs_or_file)
        # locals() of the loop, copied: the names are rebound next cycle
        self._held = dict(envs_or_file)
        return None

    def flush(self):
        """The newest cycle held back, written now; nothing if none is."""
        held, self._held = self._held, None
        if held is not None:
            self._dump(held)
            self._last = time.time()


def _lockstep_exit_settings(mf, comm, timings):
    """Rank 0's convergence thresholds and cycle cap on every rank.

    The loop's exit is the one decision the per-call locksteps do not reach:
    the energy and the orbital gradient are computed from locked inputs, but
    the thresholds they are compared against are each rank's own, and a rank
    that stopped a cycle early would leave the others waiting in a collective
    it never enters.
    """
    t0 = time.time()
    (mf.conv_tol, mf.conv_tol_grad, mf.max_cycle,
     mf.conv_check) = lockstep((mf.conv_tol, mf.conv_tol_grad, mf.max_cycle,
                                mf.conv_check), comm)
    add_seconds(timings, 'scf_lockstep', t0)


def _lockstep_result(mf, comm, timings):
    """Rank 0's converged mean field onto every rank, in place.

    The loop kept the ranks' densities and orbitals locked, but the final
    eigensolve after the last Fock build and the energy it reports are each
    rank's own arithmetic; this makes them rank 0's bit for bit. Checked, as
    the density is: the arrays move only where a digest shows a rank apart.
    The quadrature grid, which only rank 0 built, follows (`_lockstep_grids`).
    """
    t0 = time.time()
    lockstep_mean_field(mf, comm, check=True)
    add_seconds(timings, 'scf_lockstep', t0)
    t0 = time.time()
    moved = _lockstep_grids(mf, comm)
    add_seconds(timings, 'scf_grid' if moved else 'scf_lockstep', t0)


def _lockstep_grids(mf, comm):
    """Rank 0's built grids written onto every rank's `mf`, bit for bit.

    Rank 0 built and pruned them inside the SCF, against its own density;
    the other ranks' were never built (`_builds_no_grid`), and building them
    now would prune against the converged density and keep another point
    count. The arrays move verbatim, the screening mask with them, so no rank
    builds or prunes anything afterwards. A mean field without a built grid
    on rank 0 (Hartree-Fock, or no VV10 grid) moves nothing. True where a
    grid moved, on every rank.
    """
    rank, moved = comm.Get_rank(), False
    for name in _GRID_ATTRIBUTES:
        grids = getattr(mf, name, None)
        header = None
        if rank == 0 and grids is not None and grids.coords is not None:
            fields = []
            for field in _GRID_ARRAYS:
                a = getattr(grids, field, None)
                if field == 'screen_index' and a is grids.non0tab:
                    fields.append((field, 'non0tab'))
                elif a is None:
                    fields.append((field, None))
                else:
                    fields.append((field, (a.shape, a.dtype.str)))
            header = (float(grids.cutoff), tuple(fields))
        header = broadcast(header, comm)
        if header is None:
            continue
        moved = True
        if grids is None:
            raise RuntimeError(
                f'rank 0 holds a built mf.{name} and rank {rank} has none: '
                'the ranks were handed different mean fields.')
        cutoff, fields = header
        moving = [(field, spec) for field, spec in fields
                  if isinstance(spec, tuple)]
        arrays = [getattr(grids, field) if rank == 0
                  else np.empty(shape, dtype=np.dtype(dtype))
                  for field, (shape, dtype) in moving]
        if arrays:
            received = replicate(*arrays, comm=comm)
            arrays = [received] if len(arrays) == 1 else list(received)
        if rank == 0:
            continue
        values = dict(zip((field for field, _ in moving), arrays))
        for field, spec in fields:
            if spec is None:
                values[field] = None
            elif spec == 'non0tab':
                values[field] = values['non0tab']
        for field in _GRID_ARRAYS:
            setattr(grids, field, values[field])
        grids.cutoff = cutoff
    return moved


def _driver_time(timings, before, t_kernel):
    """`scf_driver`: the kernel's wall minus every stage timed inside it,
    which is pyscf's own loop (DIIS, the eigenproblem, the density, the
    energy, the convergence test), and the grid build folded into
    `scf_grid`; `scf_driver_other` is the driver less `_DRIVER_STAGES`."""
    inside = sum(timings.get(key, 0.0) - before[key] for key in _KERNEL_STAGES)
    timings['scf_driver'] = max(time.time() - t_kernel - inside, 0.0)
    timings['scf_driver_other'] = max(
        timings['scf_driver'] - sum(timings.get(key, 0.0)
                                    for _, key in _DRIVER_STAGES), 0.0)
    timings['scf_grid'] = (timings.get('scf_grid', 0.0)
                           + timings.pop('_grid_build', 0.0))


def _attach_timings(mf, timings, t_start):
    """`TIMING_KEYS` on `mf._distributed_timings`, JSON-clean, every rank.

    Plain floats and ints, no numpy scalars: a caller that writes the dict into
    a JSON record would otherwise find, at the last step, a record that cannot
    be serialized and a run whose timings were thrown away.
    """
    timings.pop('_grid_build', None)
    timings['scf_cycles'] = int(getattr(mf, 'cycles', 0))
    for key in TIMING_KEYS:
        timings.setdefault(key, 0 if key in _COUNT_KEYS else 0.0)
    for key, value in timings.items():
        timings[key] = int(value) if isinstance(value, int) else float(value)
    timings['scf_total'] = time.time() - t_start
    mf._distributed_timings = timings
    return mf
