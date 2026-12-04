"""The distributed Fock build reproduces the serial mean field, and divides
the fitted tensor and the quadrature grid.

`simulated_comm.simulated_world` runs each rank in a thread of this process and
broadcasts and reduces through shared memory, so the whole sequence runs here
without MPI: pyscf's SCF on every rank, the density and its orbitals locked at
every J/K build and every quadrature, the reductions of (J, K) and of (nelec,
E_xc, V_xc), the loop's exit settings and the converged mean field locked. The
wire protocol is not tested.

Two and three ranks: 116 and 278 auxiliary functions divide evenly by neither,
so both gates carry a rank whose block is one row short, and the slices have to
tile their index rather than merely cover it.

What is bitwise and what is not. Against the same column blocks walked by one
rank the rows a rank builds agree to a few ulp (a second walk is a second
computation, `assert_same`): the metric factor is rank 0's,
replicated, and every AO-pair column is evaluated by one rank and travels
verbatim (`test_slices_tile_the_auxiliary_index`). Against pyscf's default
blocking they differ in the last bit of the smallest elements, a property of
how many columns go into one `solve_triangular`, not of the split. The grid
points are rank 0's, broadcast and sliced, so the weights a rank integrates
concatenate back to rank 0's grid bit for bit. The reduced sums over the
auxiliary index and over the grid points are re-associated at the rank
boundaries, so the Fock matrix moves in its last bits and the SCF stops at a
mean field that differs by the convergence tolerance. Every rank takes every
decision (DIIS, the occupation, convergence) from rank 0's density and
orbitals, locked into its own arrays at every Fock piece, so after the final
lockstep the ranks hold the same orbitals bit for bit. Without a
communicator, or on a world of one, nothing here runs and the mean field is
pyscf's own (`test_one_rank_world_is_pyscf`).

Comparisons that span two SCF runs. A threaded pyscf, whose OpenMP GEMM adds
its K-split partials in thread-arrival order, does not repeat an SCF bit for
bit, so a distributed mean field against the serial one is gated on an
anchored bar (`scf_bars`): `COMPOSED_GRAD_K` times what running the serial SCF
again moves the energy, the density and the orbital energies (one ulp at the
least), floored at `E_TOL`, `DM_TOL` and `MO_TOL`; two distributed runs of one
layout are compared within `COMPOSED_GRAD_K` times the repeat alone. The
checks that the serial path is pyscf's loop with the scaled DIIS, and the
subprocess probe against the archived tree, are `==` on two runs:
single-machine gates, met where pyscf repeats its bits.

The timers read the clock at stage boundaries and are gated like every other
instrumented route: every key present on every rank, the stages inside the
total, the cycle count pyscf's own, and the dict JSON-clean.
"""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import df, dft, gto, scf
from pyscf.df import addons
from pyscf.dft.gen_grid import ALIGNMENT_UNIT

from tests.archived_tree import require_commit, unpack_commit
from tests.pins import CROSS_PATH_RTOL, assert_archive_same, assert_same
from tests.archive_radii import install_current_radii
from src.Base.factorization import distributed_df
from src.Base.utils.parallel import memory
from src.Base.numerics.constants import COMPOSED_GRAD_K
from src.Base.factorization.df_distribution import distributed_handles
from src.Base.factorization.distributed_diis import install_distributed_diis
from src.Base.pyscf.scaled_diis import ScaledCDIIS
from src.Base.factorization.distributed_df import (TIMING_KEYS, DistributedDF, DistributedNumInt,
                                                   distributed_df_jk, distributed_df_storage,
                                                   distributed_mean_field, distributed_numint)
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.Base.utils.parallel.mpi_grid import (
    contiguous_block, current_comm, distributed, lockstep_stats)
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.utils.parallel.threads import blas_single_threaded, blas_threads
from tests.isdf_test_grid import g1
from tests.pins import THREAD_CAPS
from tests.molecules import WATER

SIZES = [2, 3]
#: The widest world the gates run: more ranks than water's density fit has
#: rows for evenly (116 = 8 x 14 + 4), and eight threads of one process.
WIDE = 8
#: Hartree, the least of the bars against the serial SCF (`scf_bars`). The
#: re-associated auxiliary sum moves the Fock matrix in its last bits and the
#: SCF stops one tolerance away from where the serial one did; measured 3e-13
#: at worst over these four cases.
E_TOL = 1e-10
DM_TOL = 1e-8
MO_TOL = 1e-8
#: Tight enough that the SCF stops on the Fock matrix rather than on its own
#: cycle count, which is what makes the comparison a comparison of solutions.
CONV_TOL = 1e-12
#: pyscf's default is sqrt(conv_tol) = 1e-6, which stops the iteration with a
#: density good to ~1e-8, the density gate itself. Two runs whose fitted
#: tensors differ in the last bit then stop a cycle apart and differ by that
#: floor rather than by anything the split did (ethylene/cc-pVTZ: 1.7e-8 at
#: the default, 2.6e-12 here).
CONV_TOL_GRAD = 1e-9
#: Relative scaling of one rank's partial. Small enough to be a rounding-sized
#: defect and large enough that the energy gate catches it.
PERTURBATION = 1e-6
#: Which of rank 1's J/K builds is handed a density one ulp off rank 0's: far
#: enough into the iteration that DIIS holds several vectors, so a rank that
#: kept its own density would extrapolate another Fock matrix from there on.
PERTURBED_BUILD = 4
ETHYLENE = ('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; '
            'H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321')
CASES = [('water', WATER, 'cc-pvdz', None),
         ('water', WATER, 'cc-pvdz', 'pbe0'),
         ('ethylene', ETHYLENE, 'cc-pvtz', None),
         ('ethylene', ETHYLENE, 'cc-pvtz', 'pbe0')]

REPO = Path(__file__).resolve().parents[1]
#: A tree whose build runs its metric solve at one BLAS thread inside the
#: build's wrap: every row it makes is the row this tree must make. That tree
#: refuses a range-separated functional over ranks, so only the bare
#: operator's rows are compared.
ONE_POOL_COMMIT = 'e578ea7e10b33e02b9b4f75bfbb8b95a7f33dd44'
#: The molecules the rows probe builds, at every rank count of `SIZES`.
ROWS_CASES = (('water', WATER, 'cc-pvdz'),
              ('ethylene', ETHYLENE, 'cc-pvtz'))
#: This rank's bare rows from the tree on `sys.path`, at every case and rank
#: count, in its own process.
ROWS_PROBE = '''
import sys
import warnings

sys.path.insert(0, {tree!r})

import numpy as np
from pyscf import dft

try:
    from src.Base.factorization.distributed_df import distributed_df_jk
except ImportError:  # an older tree's module layout
    from src.Base.distributed_df import distributed_df_jk
try:
    try:
        from src.Base.utils.parallel.simulated_comm import run_simulated
    except ImportError:  # an older tree's module layout
        from src.Base.utils.simulated_comm import run_simulated
except ImportError:    # a tree from before the simulated world left mpi_grid
    try:
        from src.Base.utils.parallel.mpi_grid import run_simulated
    except ImportError:  # an older tree's module layout
        from src.Base.utils.mpi_grid import run_simulated

warnings.simplefilter('ignore')
rows = {{}}
for name, atom, basis in {cases!r}:
    for size in {sizes!r}:
        mfs = [dft.RKS(dft.gto.M(atom=atom, basis=basis, verbose=0),
                       xc='pbe0').density_fit() for _ in range(size)]

        def one_rank(comm):
            return distributed_df_jk(mfs[comm.Get_rank()], comm)._cderi.copy()

        out = run_simulated(one_rank, size)
        rows[f'{{name}}_{{size}}_bare'] = np.concatenate(out)
np.savez({out!r}, **rows)
'''
#: The stage keys that must sum to no more than `scf_total`.
STAGE_KEYS = ('scf_build_slices', 'scf_guess', 'scf_grid', 'scf_fock_jk',
              'scf_fock_xc', 'scf_reduce', 'scf_lockstep', 'scf_driver')
#: s. The clock is read at stage boundaries only, so the stages fall short of
#: the whole by the reads between them rather than exceeding it; the slack is
#: for the other direction, where a stage ends after the total was started.
TIMER_SLACK = 1e-3


class ForeignDF(df.df.DF):
    """A `with_df` subclass that answers J/K exactly as pyscf's own `DF`
    does, but is not pyscf's exact type -- the refusal it triggers catches it
    by class rather than by what it computes."""


def mean_field(atom, basis, xc, charge=0, spin=0):
    """An unconverged density-fitted mean field, the same on every rank.

    No auxbasis: pyscf's own choice from the orbital basis and the functional,
    which is the JK-fitting set for both a Hartree-Fock and a hybrid Fock
    build -- an -ri set is fitted for the correlation kernel and is the wrong
    basis for J and K.
    """
    mol = gto.M(atom=atom, basis=basis, verbose=0, charge=charge, spin=spin)
    if xc is None:
        mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc) if spin == 0 else dft.UKS(mol, xc=xc)
    mf = mf.density_fit()
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    return mf


def scf_bars(mf, again):
    """The bars a comparison with the converged `mf` is gated at when it spans
    two SCF runs: `COMPOSED_GRAD_K` times what `again`, the same SCF run a
    second time, moved the energy, the density and the orbital energies (one
    ulp at the least), floored at `E_TOL`, `DM_TOL` and `MO_TOL`; `repeat` is
    what the repeat moved the energy."""
    def bar(floor, got, ref):
        got, ref = np.asarray(got), np.asarray(ref)
        return max(floor, COMPOSED_GRAD_K * max(
            np.abs(got - ref).max(), np.spacing(np.abs(ref).max())))

    return dict(e=bar(E_TOL, again.e_tot, mf.e_tot),
                dm=bar(DM_TOL, again.make_rdm1(), mf.make_rdm1()),
                eps=bar(MO_TOL, again.mo_energy, mf.mo_energy),
                repeat=abs(again.e_tot - mf.e_tot))


@pytest.fixture(scope='module')
def serial():
    """The serial mean field of every case, and the bars a comparison with it
    stands at, read off the same SCF converged a second time."""
    out = {}
    for name, atom, basis, xc in CASES:
        mf = serial_kernel(mean_field(atom, basis, xc))
        again = serial_kernel(mean_field(atom, basis, xc))
        out[(name, xc)] = dict(e=mf.e_tot, dm=mf.make_rdm1(),
                               eps=np.asarray(mf.mo_energy), mf=mf,
                               bars=scf_bars(mf, again))
    return out


def serial_kernel(mf):
    """`mf` converged as `distributed_mean_field` converges it without
    ranks: pyscf's loop with the scaled DIIS extrapolation."""
    mf.DIIS = ScaledCDIIS
    mf.kernel()
    return mf


def on_ranks(fn, size, atom, basis, xc, charge=0, spin=0):
    """`fn(comm, mf)` on every rank of a simulated world, each rank with its
    own mean field object -- built here rather than in the threads, because
    under MPI they are separate processes and the point is that they built the
    same thing, not that they built it at the same time."""
    mfs = [mean_field(atom, basis, xc, charge, spin) for _ in range(size)]
    return run_simulated(lambda comm: fn(comm, mfs[comm.Get_rank()]), size)


def converge(comm, mf, **kwargs):
    """One rank's share of a distributed SCF, and what it ended holding."""
    distributed_mean_field(mf, comm, **kwargs)
    return dict(e=mf.e_tot, dm=np.asarray(mf.make_rdm1()),
                eps=np.asarray(mf.mo_energy), mo=np.asarray(mf.mo_coeff),
                occ=np.asarray(mf.mo_occ), converged=mf.converged,
                with_df=type(mf.with_df).__name__,
                numint=type(getattr(mf, '_numint', None)).__name__,
                handles=distributed_handles(mf, comm))


def converge_with_grid(comm, mf):
    """A distributed SCF, plus the grid this rank ended up holding and how
    many grids it built itself (`Grids.build` on its own mean field)."""
    grids, build, built = mf.grids, mf.grids.build, []

    def counted(*args, **kwargs):
        built.append(1)
        return build(*args, **kwargs)

    grids.build = counted
    out = converge(comm, mf)
    del grids.build
    out['weights'] = np.asarray(mf.grids.weights)
    out['coords'] = np.asarray(mf.grids.coords)
    out['built_grid'] = len(built)
    return out


def integrated(monkeypatch):
    """Record the points each rank actually ran the quadrature on.

    Read from inside `partial_xc`, on the grid object the quadrature is handed,
    because the slice is freed when the SCF that needed it ends -- so this is
    what a rank integrated, not what it says it integrated.
    """
    seen, partial_xc = {}, DistributedNumInt.partial_xc

    def spy(self, *args, **kwargs):
        seen.setdefault(self.comm.Get_rank(),
                        (self.point_slice, self._grids.weights.copy()))
        return partial_xc(self, *args, **kwargs)

    monkeypatch.setattr(DistributedNumInt, 'partial_xc', spy)
    return seen


def assert_one_mean_field(out, ref):
    """Rank 0's mean field is the serial one within the anchored bars of two
    SCF runs, and every rank holds rank 0's, bit for bit."""
    bars = ref['bars']
    assert all(r['converged'] for r in out)
    assert abs(out[0]['e'] - ref['e']) <= bars['e']
    assert np.abs(out[0]['dm'] - ref['dm']).max() <= bars['dm']
    assert np.abs(out[0]['eps'] - ref['eps']).max() <= bars['eps']
    for r in out:
        assert r['e'] == out[0]['e']
        assert np.array_equal(r['dm'], out[0]['dm'])
        assert np.array_equal(r['mo'], out[0]['mo'])
        assert np.array_equal(r['eps'], out[0]['eps'])
        assert np.array_equal(r['occ'], out[0]['occ'])


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('name,atom,basis,xc', CASES)
def test_distributed_scf_matches_serial(serial, size, name, atom, basis, xc):
    """The mean field is the serial one, and the ranks hold one copy of it."""
    ref = serial[(name, xc)]
    out = on_ranks(converge, size, atom, basis, xc)
    assert_one_mean_field(out, ref)
    for r in out:
        # Both slices are freed with the SCF that needed them: a caller that
        # iterates mf.with_df.loop() or asks mf._numint for a response kernel
        # afterwards must meet a whole tensor and a whole grid, not one rank's
        # block of either.
        assert r['with_df'] == 'DF'
        assert r['numint'] == ('NumInt' if xc else 'NoneType')
        # ...and reachable, holding this rank's slice for the next stage.
        df_handle, ni_handle, _ = r['handles']
        assert df_handle._cderi is not None
        assert (ni_handle is not None) == bool(xc)


@pytest.mark.parametrize('xc', [None, 'pbe0'])
def test_eight_ranks_hold_one_mean_field(serial, xc):
    """Eight ranks, each running pyscf's loop: still one mean field, and still
    the serial one to the reduction's last bits."""
    assert_one_mean_field(on_ranks(converge, WIDE, WATER, 'cc-pvdz', xc),
                          serial[('water', xc)])


def slice_record(comm, mf):
    """Build this rank's rows, report them, and take part in nothing else."""
    dist = distributed_df_jk(mf, comm)
    out = dict(rows=dist.row_slice, nbytes=dist._cderi.nbytes,
               cderi=dist._cderi.copy(), blocks=dist.column_blocks,
               all=dist._blocks)
    dist.release()
    # The reporter answers after the slice is gone, which is where the probe
    # reads it: what a rank held, not what the mean field's own DF would say.
    out['reported'] = distributed_df_storage(mf, comm)
    return out


def serial_column_walk(mf, blocks):
    """The whole cderi, one rank walking the column blocks the ranks divided.

    The reference the split is exact against. pyscf's own serial tensor is not
    bit-stable in its own `max_memory`: the column count handed to one
    `solve_triangular` decides how LAPACK blocks the solve (2.5e-17 on
    elements of order 1 on ethylene/cc-pVTZ between max_memory 4000 and 20).
    So the split is checked exact against the same block list walked by one
    rank, and the blocking immaterial by its distance to pyscf's default
    being that same last bit.
    """
    auxmol = addons.make_auxmol(mf.mol, mf.with_df.auxbasis)
    low, mode = distributed_df.metric_factor(mf.mol, auxmol)
    env = distributed_df._int3c_env(mf.mol, auxmol)
    widest = max(width for _, _, width, _ in blocks)
    bufs = [np.empty((widest, low.shape[1])), np.empty((widest, low.shape[1]))]
    # A block aliases the integral buffer the next one overwrites, so it is
    # copied out here exactly as the distributed build consumes it in place.
    return np.hstack([np.array(distributed_df._solve_column_block(
        env, low, mode, b, bufs)) for b in blocks])


def test_slices_tile_the_auxiliary_index(serial):
    """Each rank holds ceil(naux/nranks) rows at most, the blocks tile the
    auxiliary index, and the resident bytes fall with the rank count.

    The reassembled slices are the same block list walked serially, to a few
    ulp (`assert_same`: a second walk, not a copy):
    every column is evaluated by one rank and travels verbatim. That
    reference shares this module's block kernel, so it pins the exactness of
    the split, not the kernel; the kernel is pinned by the comparison against
    pyscf's own `DF.build` tensor, a different implementation that differs
    only by the blocking's last bit (see `serial_column_walk`).
    """
    for name, atom, basis, xc in (CASES[0], CASES[2]):
        ref = serial[(name, xc)]
        ref['mf'].with_df.build()
        whole = np.asarray(ref['mf'].with_df._cderi)
        naux, nao_pair = whole.shape
        largest = {}
        for size in SIZES:
            out = on_ranks(slice_record, size, atom, basis, xc)
            blocks = [r['rows'] for r in out]
            assert blocks == [contiguous_block(naux, r, size)
                              for r in range(size)]
            assert blocks[0][0] == 0 and blocks[-1][1] == naux
            assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
            rebuilt = np.concatenate([r['cderi'] for r in out], axis=0)
            assert_same(rebuilt, serial_column_walk(ref['mf'], out[0]['all']),
                        unit='1', quantity='root', label=(name, size))
            # pyscf's default-blocked tensor is another computation path: the
            # number of columns in one `solve_triangular` decides how LAPACK
            # blocks the solve
            assert (np.abs(rebuilt - whole).max()
                    <= CROSS_PATH_RTOL * np.abs(whole).max())
            rows = -(-naux // size)             # ceil
            assert max(b[1] - b[0] for b in blocks) == rows
            assert [r['nbytes'] for r in out] == [(b[1] - b[0]) * nao_pair * 8
                                                  for b in blocks]
            assert sum(r['nbytes'] for r in out) == whole.nbytes
            largest[size] = max(r['nbytes'] for r in out)
            assert largest[size] == rows * nao_pair * 8
            for r in out:
                assert r['reported']['rows'] == r['rows'][1] - r['rows'][0]
                assert r['reported']['slice_gb'] == r['nbytes'] / 1e9
                assert r['reported']['whole_gb'] == whole.nbytes / 1e9
        assert whole.nbytes > largest[2] > largest[3]


def test_column_blocks_tile_and_divide(serial):
    """Every AO-pair column block is evaluated by exactly one rank, and how
    many each evaluates falls with the rank count.

    This partition divides the integral pass, and the parts tiling pyscf's
    own block list keep the tensor one tensor.
    """
    for name, atom, basis, xc in (CASES[0], CASES[2]):
        counts = {}
        for size in SIZES:
            out = on_ranks(slice_record, size, atom, basis, xc)
            mine = [list(r['blocks']) for r in out]
            total = len(out[0]['all'])
            assert sorted(sum(mine, [])) == list(range(total))
            assert all(len(m) > 0 for m in mine)
            assert max(len(m) for m in mine) == -(-total // size)
            counts[size] = max(len(m) for m in mine)
        assert counts[2] > counts[3]


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('name,atom,basis,xc',
                         [c for c in CASES if c[3] is not None])
def test_points_tile_rank_zero_grid(monkeypatch, size, name, atom, basis, xc):
    """The blocks a rank integrates tile rank 0's grid, bit for bit.

    The grid is rank 0's (pyscf's own build and pruning against the first
    density), broadcast, not rebuilt, so the weights the ranks integrate
    concatenate back to the array rank 0 holds. The blocks
    are whole multiples of ALIGNMENT_UNIT, which is what keeps every rank on
    the sparse AO kernels the serial run uses. No other rank builds a grid of
    its own: its `initialize_grids` builds nothing while the handle is in,
    and after the SCF it holds rank 0's whole grid, bit for bit.
    """
    seen = integrated(monkeypatch)
    out = on_ranks(converge_with_grid, size, atom, basis, xc)
    assert all(r['converged'] for r in out)
    assert [r['built_grid'] for r in out] == [1] + [0] * (size - 1)
    assert all(np.array_equal(r['weights'], out[0]['weights'])
               and np.array_equal(r['coords'], out[0]['coords'])
               for r in out[1:])
    whole = out[0]['weights']
    blocks = [seen[r][0] for r in range(size)]
    weights = [seen[r][1] for r in range(size)]
    assert blocks == [tuple(x * ALIGNMENT_UNIT for x in
                            contiguous_block(whole.size // ALIGNMENT_UNIT,
                                             r, size))
                      for r in range(size)]
    assert blocks[0][0] == 0 and blocks[-1][1] == whole.size
    assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
    assert sum(w.size for w in weights) == whole.size
    assert all(w.size % ALIGNMENT_UNIT == 0 for w in weights)
    assert np.array_equal(np.concatenate(weights), whole)


def perturb_grid_partial(monkeypatch, which):
    """Scale rank 1's share of one of the three reduced quadrature terms."""
    partial_xc = DistributedNumInt.partial_xc

    def perturbed(self, *args, **kwargs):
        out = list(partial_xc(self, *args, **kwargs))
        if self.comm.Get_rank() == 1:
            out[which] = out[which] * (1 + PERTURBATION)
        return tuple(out)

    monkeypatch.setattr(DistributedNumInt, 'partial_xc', perturbed)


def test_perturbed_grid_partial_moves_the_mean_field(serial, monkeypatch):
    """One rank's V_xc scaled by 1 + 1e-6 fails the density and orbital gates.

    The energy does not catch this one, a property of the functional, not of
    the split: `rks.energy_elec` builds E from `vhf.exc`, the quadrature's
    energy, never from its potential, and E is stationary in the density, so a
    first-order defect in V_xc costs second order in the energy. The gate on
    the potential is therefore the density; the energy gate below covers the
    other half of the same reduction.
    """
    ref = serial[('water', 'pbe0')]
    perturb_grid_partial(monkeypatch, 2)
    out = on_ranks(converge, 2, WATER, 'cc-pvdz', 'pbe0')
    assert np.abs(out[0]['dm'] - ref['dm']).max() > ref['bars']['dm']
    assert np.abs(out[0]['eps'] - ref['eps']).max() > ref['bars']['eps']


def test_perturbed_grid_energy_moves_the_energy(serial, monkeypatch):
    """One rank's E_xc scaled by 1 + 1e-6 fails the energy gate, 3.0e-6 Ha out.

    The half of the reduced triple that the total energy reads. `nelec` moves
    nothing (pyscf only logs the integrated electron count), so of the three
    terms every rank reduces, one is checked here, one in the test above, and
    the third is a diagnostic.
    """
    ref = serial[('water', 'pbe0')]
    perturb_grid_partial(monkeypatch, 1)
    out = on_ranks(converge, 2, WATER, 'cc-pvdz', 'pbe0')
    assert abs(out[0]['e'] - ref['e']) > ref['bars']['e']


def test_unrestricted_matches_serial():
    """A spin-polarized mean field takes the same two splits.

    `nr_uks` sums the same grid points and `df_jk` the same auxiliary rows,
    with one density matrix per spin, so both partials add exactly as the
    closed-shell ones do.
    """
    mf = serial_kernel(mean_field(WATER, 'cc-pvdz', 'pbe0', charge=1, spin=1))
    again = serial_kernel(mean_field(WATER, 'cc-pvdz', 'pbe0', charge=1, spin=1))
    bars = scf_bars(mf, again)
    out = on_ranks(converge, 2, WATER, 'cc-pvdz', 'pbe0', charge=1, spin=1)
    assert all(r['converged'] for r in out)
    assert abs(out[0]['e'] - mf.e_tot) <= bars['e']
    assert np.abs(out[0]['dm'] - np.asarray(mf.make_rdm1())).max() <= bars['dm']
    assert np.abs(out[0]['eps'] - np.asarray(mf.mo_energy)).max() <= bars['eps']
    assert np.array_equal(out[1]['mo'], out[0]['mo'])


def test_split_grid_off_leaves_the_quadrature_whole(serial, monkeypatch):
    """`split_grid=False` divides the fit alone: rank 0 integrates its whole
    grid, the others no point, and rank 0's quadrature reaches them through
    the reduction as exact zeros added to it.

    Compared against the J/K-only handle installed by hand (the same mean
    field through `distributed_df_jk` with pyscf's own numint, every rank
    integrating its own whole grid), so rank 0's quadrature is pyscf's own
    call on pyscf's own grid, and the mean field keeps pyscf's own numint
    object, not a restored copy of it.
    """
    seen = integrated(monkeypatch)
    mfs = [mean_field(WATER, 'cc-pvdz', 'pbe0') for _ in range(2)]
    numints = [mf._numint for mf in mfs]
    flagged = run_simulated(
        lambda comm: converge(comm, mfs[comm.Get_rank()], split_grid=False), 2)
    whole = mfs[0].grids.weights.size
    assert [seen[r][0] for r in range(2)] == [(0, whole), (whole, whole)]
    assert np.array_equal(seen[0][1], mfs[0].grids.weights)
    assert seen[1][1].size == 0
    assert np.array_equal(mfs[1].grids.weights, mfs[0].grids.weights)
    assert all(mf._numint is ni for mf, ni in zip(mfs, numints))

    def jk_only(comm, mf):
        # the distributed SCF's DIIS as well, so the two runs are one layout
        dist = distributed_df_jk(mf, comm)
        install_distributed_diis(mf, comm)
        mf.kernel()
        del mf.DIIS
        dist.release()
        return mf.e_tot

    by_hand = on_ranks(jk_only, 2, WATER, 'cc-pvdz', 'pbe0')
    ref = serial[('water', 'pbe0')]
    # two runs of one layout: within the repeat alone, bitwise where it is
    assert (abs(flagged[0]['e'] - by_hand[0])
            <= COMPOSED_GRAD_K * ref['bars']['repeat'])
    assert abs(flagged[0]['e'] - ref['e']) <= ref['bars']['e']


def test_a_skipped_column_block_breaks_the_tensor(serial, monkeypatch):
    """A rank that does not evaluate one of its blocks leaves those columns
    unwritten, and nothing downstream would say so on its own.

    The exchange places what it is given, so a block nobody computed is a
    hole in the tensor, and the SCF still reports itself converged, far from
    the serial energy.
    """
    ref = serial[('water', None)]
    first = on_ranks(slice_record, 2, WATER, 'cc-pvdz', None)[0]
    skipped = first['all'][1]              # rank 1's first block, at any size
    reference = serial_column_walk(ref['mf'], first['all'])
    solve = distributed_df._solve_column_block

    def hole(env, low, mode, block, bufs):
        out = solve(env, low, mode, block, bufs)
        return np.zeros_like(out) if block[:2] == skipped[:2] else out

    monkeypatch.setattr(distributed_df, '_solve_column_block', hole)
    out = on_ranks(slice_record, 2, WATER, 'cc-pvdz', None)
    rebuilt = np.concatenate([r['cderi'] for r in out], axis=0)
    assert not np.array_equal(rebuilt, reference)
    holed = on_ranks(converge, 2, WATER, 'cc-pvdz', None)
    assert abs(holed[0]['e'] - ref['e']) > ref['bars']['e']


def test_perturbed_partial_moves_the_energy(serial, monkeypatch):
    """One rank's exchange partial scaled by 1 + 1e-6 fails the energy gate.

    The workers' rows reach the Fock matrix rank 0 iterates on, so a defect
    in one rank's partial is a defect in the answer rather than something the
    SCF absorbs.
    """
    ref = serial[('water', None)]
    partial_jk = DistributedDF.partial_jk

    def perturbed(self, dm, hermi=1, with_j=True, with_k=True,
                  direct_scf_tol=1e-13):
        vj, vk = partial_jk(self, dm, hermi, with_j, with_k, direct_scf_tol)
        if self.comm.Get_rank() == 1 and vk is not None:
            vk = vk * (1 + PERTURBATION)
        return vj, vk

    monkeypatch.setattr(distributed_df.DistributedDF, 'partial_jk', perturbed)
    out = on_ranks(converge, 2, WATER, 'cc-pvdz', None)
    assert abs(out[0]['e'] - ref['e']) > ref['bars']['e']


def test_worker_takes_no_decision(serial):
    """A worker handed a broken SCF driver changes nothing.

    Rank 1 gets conv_tol 1e-2 and one cycle, settings that on their own would
    leave the loop while rank 0 is still in it, and the answer is still rank
    0's: the loop's exit settings are locked to rank 0's before it starts and
    every other decision is taken from rank 0's density.
    """
    ref = serial[('water', None)]
    mfs = [mean_field(WATER, 'cc-pvdz', None) for _ in range(2)]
    mfs[1].conv_tol, mfs[1].max_cycle = 1e-2, 1
    out = run_simulated(lambda comm: converge(comm, mfs[comm.Get_rank()]), 2)
    assert out[1]['e'] == out[0]['e']
    assert abs(out[1]['e'] - ref['e']) <= ref['bars']['e']
    assert np.array_equal(out[1]['mo'], out[0]['mo'])
    assert (mfs[1].conv_tol, mfs[1].max_cycle) == (mfs[0].conv_tol,
                                                   mfs[0].max_cycle)


def test_checkpoint_writes_are_throttled_and_keep_the_last_cycle(
        serial, monkeypatch, tmp_path):
    """Rank 0 writes the SCF's checkpoint at most once an interval, and the
    newest cycle whatever the interval: the file a restart reads holds the
    converged orbitals, and the answer is the every-cycle one.

    `SCF_CHKFILE_INTERVAL_S` 0 is pyscf's write after every cycle; an
    interval longer than the SCF leaves the first cycle's write and the one
    the end of the loop flushes.
    """
    from pyscf.scf import chkfile as pyscf_chkfile
    from pyscf.scf import hf
    writes, dump_chk = [], hf.SCF.dump_chk

    def counted(self, envs_or_file):
        if isinstance(envs_or_file, dict):
            writes.append(1)
        return dump_chk(self, envs_or_file)

    monkeypatch.setattr(hf.SCF, 'dump_chk', counted)
    ref = serial[('water', None)]
    runs = {}
    for interval in (0.0, 3600.0):
        monkeypatch.setattr(distributed_df, 'SCF_CHKFILE_INTERVAL_S', interval)
        writes.clear()
        mfs = [mean_field(WATER, 'cc-pvdz', None) for _ in range(2)]
        path = str(tmp_path / f'scf_{interval:.0f}.chk')
        for mf in mfs:
            mf.chkfile = path
        out = run_simulated(lambda comm: converge(comm, mfs[comm.Get_rank()]), 2)
        assert out[0]['converged'] and out[1]['e'] == out[0]['e']
        assert abs(out[0]['e'] - ref['e']) <= ref['bars']['e']
        assert np.array_equal(pyscf_chkfile.load(path, 'scf/mo_coeff'),
                              out[0]['mo']), 'the file is not the last cycle'
        runs[interval] = dict(writes=len(writes), cycles=mfs[0].cycles,
                              e=out[0]['e'])
    assert runs[0.0]['writes'] >= runs[0.0]['cycles'] > 2
    assert runs[3600.0]['writes'] == 2, runs
    assert runs[3600.0]['cycles'] == runs[0.0]['cycles']
    assert abs(runs[3600.0]['e'] - runs[0.0]['e']) <= ref['bars']['e']


def test_a_perturbed_density_is_repaired_at_entry(serial, monkeypatch):
    """Rank 1's density moved one ulp per element before one J/K build is
    rank 0's again when the build starts.

    This stands in for a rank whose eigensolver differed in a last bit. The
    lockstep writes rank 0's density into rank 1's own array, the one pyscf's
    loop keeps, so every Fock matrix pyscf then diagonalizes (the DIIS
    extrapolation included, which reads the density through its error vector)
    holds the same bits on every rank, and the audit counts one repair.
    Hartree-Fock, so the J/K build is the only lockstep in a cycle and nothing
    after it can repair what it missed.
    """
    get_jk, eig = DistributedDF.get_jk, scf.hf.SCF.eig
    builds, focks = {}, {}

    def perturbed(self, dm, *args, **kwargs):
        rank = self.comm.Get_rank()
        builds[rank] = builds.get(rank, 0) + 1
        if rank == 1 and builds[rank] == PERTURBED_BUILD:
            d = np.asarray(dm)
            sign = np.random.default_rng(0).choice([-1.0, 1.0], d.shape)
            d += sign * np.spacing(np.abs(d))
        return get_jk(self, dm, *args, **kwargs)

    def recorded(self, h, *args, **kwargs):
        # forward whatever the pyscf version passes (2.13 adds `x=`)
        comm = current_comm()
        if comm is not None:
            focks.setdefault(comm.Get_rank(), []).append(np.array(h))
        return eig(self, h, *args, **kwargs)

    def audited(comm, mf):
        with distributed(comm, audit=True):
            lockstep_stats(reset=True)
            out = converge(comm, mf)
            out['stats'] = lockstep_stats()
        return out

    ref = serial[('water', None)]
    monkeypatch.setattr(DistributedDF, 'get_jk', perturbed)
    monkeypatch.setattr(scf.hf.SCF, 'eig', recorded)
    out = on_ranks(audited, 2, WATER, 'cc-pvdz', None)
    assert builds[1] > PERTURBED_BUILD
    assert len(focks[0]) == len(focks[1]) > PERTURBED_BUILD
    assert all(np.array_equal(a, b) for a, b in zip(focks[0], focks[1]))
    assert_one_mean_field(out, ref)
    assert out[0]['stats']['mismatched_calls'] == 0
    assert out[1]['stats']['mismatched_calls'] == 1
    assert 0.0 < out[1]['stats']['max_abs_diff'] < 1e-15
    assert all(r['stats']['audited_calls'] == r['stats']['calls']
               > PERTURBED_BUILD for r in out)


def test_the_context_is_the_communicator(serial):
    """Inside `distributed(comm)` the SCF finds its communicator unasked, and
    inside `distributed(None)` it is pyscf's own `kernel()`.

    The first is how a job script hands the ranks to every kernel at once;
    the second is how a stretch that every rank runs on its own (`mpi_map`'s
    items) stays serial.
    """
    explicit = on_ranks(converge, 2, WATER, 'cc-pvdz', 'pbe0')

    def implicit(comm, mf):
        distributed_mean_field(mf)
        return dict(e=mf.e_tot, mo=np.asarray(mf.mo_coeff),
                    handles=distributed_handles(mf) is not None,
                    timed=hasattr(mf, '_distributed_timings'))

    def serial_region(comm, mf):
        with distributed(None):
            distributed_mean_field(mf)
        return dict(e=mf.e_tot, handles=hasattr(mf, '_distributed'),
                    timed=hasattr(mf, '_distributed_timings'))

    # two SCF runs each time: the same to a few ulp, not bitwise
    for mine, theirs in zip(on_ranks(implicit, 2, WATER, 'cc-pvdz', 'pbe0'),
                            explicit):
        assert_same(mine['e'], theirs['e'], label='implicit against explicit')
        assert_same(mine['mo'], theirs['mo'], unit='1', quantity='vector',
                    label='implicit against explicit')
        assert mine['handles'] and mine['timed']
    for r in on_ranks(serial_region, 2, WATER, 'cc-pvdz', 'pbe0'):
        assert_same(r['e'], serial[('water', 'pbe0')]['e'],
                    label='serial region')
        assert not r['handles'] and not r['timed']


def test_one_rank_world_is_the_serial_loop(serial):
    """Without a communicator, and on a world of one, nothing distributed
    runs.

    Against pyscf's own SCF loop with the scaled DIIS (`serial_kernel`), and
    the mean field still carries pyscf's own DF object and numint: a rank count of one must not pay a reduction, a
    broadcast or a re-associated sum for a distribution that is not happening.
    The energies are two SCF runs, so they agree to a few ulp (`assert_same`
    of tests/pins.py), not bitwise; the objects say which path ran.
    """
    for xc in (None, 'pbe0'):
        ref = serial[('water', xc)]
        mf = mean_field(WATER, 'cc-pvdz', xc)
        numint_before = getattr(mf, '_numint', None)
        distributed_mean_field(mf, None)
        assert_same(mf.e_tot, ref['e'], label=('no communicator', xc))
        assert type(mf.with_df) is type(ref['mf'].with_df)
        assert getattr(mf, '_numint', None) is numint_before
        assert distributed_df_jk(mf, None) is None
        assert distributed_numint(mf, None) is None

        alone = run_simulated(
            lambda comm: converge(comm, mean_field(WATER, 'cc-pvdz', xc)), 1)
        assert_same(alone[0]['e'], ref['e'], label=('world of one', xc))
        assert alone[0]['with_df'] == 'DF'
        # No dict either: a mean field that carries one ran distributed.
        assert getattr(mf, '_distributed_timings', None) is None


def isdf_mean_field():
    """Water/cc-pVDZ Hartree-Fock whose J/K is ISDF's (`isdf_jk`), unrun."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = isdf_jk_with_force(scf.RHF(mol), auxbasis='cc-pvdz-ri', counts=g1(scf.RHF(mol)))
    mf.conv_tol, mf.conv_tol_grad = CONV_TOL, CONV_TOL_GRAD
    return mf


def foreign_mean_field():
    """Water/cc-pVDZ Hartree-Fock whose `with_df` is `ForeignDF`, built on
    the same molecule and auxbasis pyscf's own `density_fit` chose, unrun."""
    mf = mean_field(WATER, 'cc-pvdz', None)
    mf.with_df = ForeignDF(mf.mol, auxbasis=mf.with_df.auxbasis)
    return mf


def test_a_foreign_with_df_is_refused_while_isdf_is_dispatched():
    """A `with_df` whose exact type is neither pyscf's own `DF` nor an
    `ISDFJK` answers J/K some way the row slices cannot repeat, so it is
    refused on every rank, by class name, before any slice is built or any
    cycle run. An ISDF `with_df` is dispatched to
    `distributed_isdf_jk.DistributedISDFJK`, which divides its grid tiles and
    auxiliary shells rather than a fitted tensor's rows;
    `tests/test_distributed_isdf_scf.py` gates that SCF, so this only checks
    that the dispatch reaches a converged mean field. Without a communicator
    the refusal does not run and the foreign mean field is its own serial
    kernel (`serial_kernel`), to a few ulp (two SCF runs)."""
    mfs = [foreign_mean_field() for _ in range(2)]

    def one_rank(comm):
        mf = mfs[comm.Get_rank()]
        try:
            distributed_mean_field(mf, comm)
        except NotImplementedError as exc:
            return str(exc), type(mf.with_df).__name__, mf.mo_coeff
        return None, type(mf.with_df).__name__, mf.mo_coeff

    for message, with_df, mo_coeff in run_simulated(one_rank, 2):
        assert message is not None, 'a foreign with_df ran distributed'
        assert f"{with_df} is not pyscf's DF" in message
        assert 'density-fitted three-centre tensor' in message
        assert with_df == 'ForeignDF' and mo_coeff is None

    isdf_mfs = [isdf_mean_field() for _ in range(2)]
    out = run_simulated(
        lambda comm: distributed_mean_field(isdf_mfs[comm.Get_rank()], comm),
        2)
    assert all(mf is not None for mf in out), 'ISDF was refused over ranks'

    ref = serial_kernel(foreign_mean_field())
    mf = foreign_mean_field()
    distributed_mean_field(mf, comm=None)
    assert type(mf.with_df).__name__ == 'ForeignDF'
    # two SCF runs: the same to a few ulp, not bitwise
    assert_same(mf.e_tot, ref.e_tot, label='foreign with_df, serial')
    assert_same(mf.mo_coeff, ref.mo_coeff, unit='1', quantity='vector',
                label='foreign with_df, serial')
    assert getattr(mf, '_distributed_timings', None) is None


class _ShortOnRank:
    """`distributed_df.memory` with `left_mb` 0 MB on rank `short` and the
    real value elsewhere."""

    def __init__(self, short):
        self.short = short

    def __getattr__(self, name):
        return getattr(memory, name)

    def left_mb(self, max_memory):
        rank = current_comm().Get_rank()
        return 0.0 if rank == self.short else memory.left_mb(max_memory)


@pytest.mark.parametrize('short', [0, 1])
def test_memory_refusal_on_one_rank_raises_on_every_rank(monkeypatch, short):
    """The slice and the free memory differ per rank. A rank short of
    max_memory for its slice raises MemoryError; so must every other rank, or
    they enter the next collective of the build alone and wait for it. Each
    rank's verdict is gathered under a time limit, so a divergence fails
    instead of hanging."""
    monkeypatch.setattr(distributed_df, 'memory', _ShortOnRank(short))
    mfs = [mean_field(WATER, 'cc-pvdz', None) for _ in range(2)]

    def one_rank(comm):
        try:
            distributed_df_jk(mfs[comm.Get_rank()], comm)
        except MemoryError as exc:
            return str(exc)
        return None

    out = []
    worker = threading.Thread(
        target=lambda: out.append(run_simulated(one_rank, 2)), daemon=True)
    worker.start()
    worker.join(timeout=120)
    assert out, 'the ranks diverged at the memory check: the build hung'
    assert all(msg is not None and 'short of max_memory' in msg
               for msg in out[0]), out[0]


def timed(comm, mf, **kwargs):
    """A distributed SCF and the timings it left on the mean field."""
    out = converge(comm, mf, **kwargs)
    out['timings'] = mf._distributed_timings
    out['cycles'] = int(mf.cycles)
    return out


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('name,atom,basis,xc', CASES)
def test_timings_account_for_the_wall(size, name, atom, basis, xc):
    """Every key on every rank, the stages inside the total, cycles pyscf's.

    The stages fall short of the total by the installation of the handles,
    which belongs to no stage; nothing may exceed it. Every rank runs the
    guess and the loop and takes part in every lockstep, and every rank's
    locksteps cover the same payload, at least the density at every Fock
    piece (moved, or skipped by the checked locksteps where every rank's
    digest was rank 0's).
    """
    out = on_ranks(timed, size, atom, basis, xc)
    nao = gto.M(atom=atom, basis=basis, verbose=0).nao_nr()
    counts = []
    for r in out:
        t = r['timings']
        assert sorted(t) == sorted(TIMING_KEYS)
        json.dumps(t)                  # a caller may record it as JSON
        assert all(isinstance(t[k], float)
                   for k in STAGE_KEYS + ('scf_lockstep_mb',
                                          'scf_lockstep_skipped_mb'))
        assert sum(t[k] for k in STAGE_KEYS) <= t['scf_total'] + TIMER_SLACK
        assert t['scf_cycles'] == r['cycles'] > 0
        assert t['scf_build_slices'] > 0
        # The build's two halves: the columns this rank evaluated and the
        # exchange that turned everyone's columns into everyone's rows.
        assert t['scf_build_integrals'] > 0
        assert t['scf_build_exchange'] > 0
        assert t['scf_build_blocks'] > 0
        assert (t['scf_build_integrals'] + t['scf_build_exchange']
                <= t['scf_build_slices'] + TIMER_SLACK)
        assert t['scf_fock_jk'] > 0
        assert (t['scf_fock_xc'] > 0) == bool(xc)
        assert (t['scf_grid'] > 0) == bool(xc)
        assert t['scf_guess'] > 0 and t['scf_driver'] > 0
        assert t['scf_lockstep'] > 0
        counts.append((t['scf_requests_jk'], t['scf_requests_xc'],
                       t['scf_lockstep_mb'], t['scf_lockstep_skipped_mb']))
    # Every rank takes part in every Fock piece and every lockstep: a rank
    # that counted a different number of them fell out of step.
    assert len(set(counts)) == 1
    assert counts[0][0] >= out[0]['cycles']
    assert counts[0][1] == (counts[0][0] if xc else 0)
    assert (counts[0][2] + counts[0][3]
            >= (counts[0][0] + counts[0][1]) * nao ** 2 * 8 / 1e6)


def test_timings_survive_split_grid_off():
    """With the quadrature whole on rank 0 every rank still takes part in
    every quadrature (the others with no point, adding zeros), and the
    grid it builds is rank 0's own time."""
    out = on_ranks(lambda comm, mf: timed(comm, mf, split_grid=False), 2,
                   WATER, 'cc-pvdz', 'pbe0')
    for r in out:
        t = r['timings']
        assert sorted(t) == sorted(TIMING_KEYS)
        assert t['scf_requests_xc'] == t['scf_requests_jk'] > 0
        assert sum(t[k] for k in STAGE_KEYS) <= t['scf_total'] + TIMER_SLACK
    assert out[0]['timings']['scf_grid'] > 0        # rank 0 builds it


def extracted(tmp_path_factory, commit):
    """The tree of `commit`, unpacked into a temporary directory."""
    out = tmp_path_factory.mktemp(f'distributed_df_{commit[:7]}')
    tar = out.parent / f'{commit}.tar'
    require_commit(REPO, commit)
    unpack_commit(REPO, commit, tar, out)
    install_current_radii(out)
    assert (out / 'src' / 'Base' / 'distributed_df.py').is_file()
    return out


def probe_rows(tree, tmp_path):
    """Every rank's bare rows from `tree` at `ROWS_CASES` and `SIZES`, in its
    own process with the thread caps."""
    script = tmp_path / f'rows_{tree.name}.py'
    out = tmp_path / f'rows_{tree.name}.npz'
    script.write_text(ROWS_PROBE.format(tree=str(tree), cases=ROWS_CASES,
                                        sizes=SIZES, out=str(out)))
    env = dict(os.environ, **THREAD_CAPS)
    env.pop('PYTHONPATH', None)
    proc = subprocess.run([sys.executable, str(script)], cwd=str(tree),
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    return dict(np.load(out))


@pytest.fixture(scope='module')
def rows_both_trees(tmp_path_factory):
    """(the one-pool tree's rows, this tree's), keyed case_size_operator."""
    tmp = tmp_path_factory.mktemp('rows')
    old = extracted(tmp_path_factory, ONE_POOL_COMMIT)
    return probe_rows(old, tmp), probe_rows(REPO, tmp)


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('name', [c[0] for c in ROWS_CASES])
def test_rows_are_the_one_pool_trees_bits(rows_both_trees, name, size):
    """The bare rows the ranks build, reassembled, are the rows of the
    `ONE_POOL_COMMIT` tree to a few ulp (`assert_archive_same`), whose metric
    solve runs at one BLAS thread.

    Under the thread caps no wrap engages (`BLAS_WRAP_MIN_THREADS`), so what
    this pins is the integrals and everything around the solve; that the
    solve does take the pool is the next gate's.
    """
    old, new = rows_both_trees
    key = f'{name}_{size}_bare'
    assert old[key].shape == new[key].shape, key
    assert_archive_same(new[key], old[key], unit='1', quantity='root',
                        label=key)


def test_the_metric_solve_runs_on_the_pool_the_wrap_took(serial, monkeypatch):
    """Inside the build's `blas_single_threaded` the libcint pass holds BLAS
    at one thread and every block's metric solve runs on the count the wrap
    found, with the rows it gives unchanged (to a few ulp: two walks).

    The solve is naux^2 flops per column against naux for the integrals, so
    held at one thread it dominates the build. The wrap is entered here with
    `min_threads=1` on a pool of two, on the main thread, where it holds; the
    blocks are walked the way one rank walks them.
    """
    threadpoolctl = pytest.importorskip('threadpoolctl')
    mf = serial[('water', None)]['mf']
    mol = mf.mol
    auxmol = addons.make_auxmol(mol, mf.with_df.auxbasis)
    nao = mol.nao_nr()
    blocks = distributed_df._column_blocks(mol, nao * (nao + 1) // 2,
                                           auxmol.nao_nr(), 2)
    seen = {'ints': [], 'solve': []}
    getints3c = distributed_df.gto.moleintor.getints3c
    solve = distributed_df._metric_solve

    def counted_ints(*args, **kwargs):
        seen['ints'].append(blas_threads())
        return getints3c(*args, **kwargs)

    def counted_solve(*args):
        seen['solve'].append(blas_threads())
        return solve(*args)

    with threadpoolctl.threadpool_limits(limits=2, user_api='blas'):
        reference = serial_column_walk(mf, blocks)
        monkeypatch.setattr(distributed_df.gto.moleintor, 'getints3c',
                            counted_ints)
        monkeypatch.setattr(distributed_df, '_metric_solve', counted_solve)
        with blas_single_threaded(min_threads=1):
            wrapped = serial_column_walk(mf, blocks)
    assert seen['ints'] == [1] * len(blocks)
    assert seen['solve'] == [2] * len(blocks)
    assert_same(wrapped, reference, unit='1', quantity='root',
                label='rows on the pool')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
