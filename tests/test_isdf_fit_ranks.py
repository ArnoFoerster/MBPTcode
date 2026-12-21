"""The ISDF fit distributed over ranks returns the fit the serial pass returns.

`build_separable_ri` spends nearly all of its time in one loop: per shell-pair
block, one `aux_e2` call, one LU solve against the auxiliary metric, one
contraction into the (naux, nk) accumulator F D^T. The blocks are independent
and the loop ends in a sum, so a `comm` stripes them over ranks and reduces
that accumulator once. Everything else -- the Gram matrix, the Cholesky solve
-- is replicated, which is the whole contract of the keyword: a rank that
passes a comm gets the same factorization back as one that does not, and no
consumer of X, Z or M has to know which happened.

That contract has two halves and this file gates both, because either half
failing is silent. A factorization is a fit: it returns a plausible M whatever
it was built from, and a rank that dropped its blocks or added someone else's
twice produces a slightly worse fit, not an error. Every quasiparticle energy
and BSE root downstream then moves by an amount nobody can distinguish from
the grid.

  * RANKS AGREE WITH EACH OTHER, to a few ulp. The reduction is rank-ordered
    (`SimulatedComm.allreduce_sum`, and MPI_Allreduce with a fixed
    communicator), so only the last bits of each rank's own solve may move,
    and anything more means the ranks have
    silently forked into different functionals.
  * RANKS AGREE WITH SERIAL. Not bitwise, and it cannot be: the serial sum
    adds block 0, 1, 2, ... in order while r ranks add r partial sums whose
    terms were gathered in strides. Same terms, reordered additions.

WHAT THE REORDERING COSTS. On the accumulator itself it is rounding and
nothing more -- F D^T caught at the reduction differs from the serial one by
1.2e-16 relative on water/cc-pVDZ and at most 3.3e-16 on ethylene/cc-pVTZ at
2 and 3 ranks, against the 1e-13 the reduction was budgeted. The Cholesky
solve that follows amplifies it, because the balanced Gram matrix is
conditioned around 2e8, and that is what the gates below measure:

    water/cc-pVDZ     M  1.1e-09    Z  6.1e-09    D  2.9e-08
    ethylene/cc-pVTZ  M  1.9e-12    Z  8.9e-12    D  6.1e-11

Put that beside the discrepancy the repo already lives with between its own
two realizations of the same estimator, `fit_M` (Cholesky) against
`fit_M_streaming`: on water, 1.2e-08 on M and 2.6e-08 on D, on ethylene
1.8e-06 on M. The rank split moves the fit by the same amount that choosing
between the two existing fits already moves it on water, and a million times
less than that on ethylene. So `FIT_TOL` is set an order above the worst of
these, and the gate is not a converged number to re-baseline but a ceiling: a
real defect in the partition or the reduction misses by whole digits, as the
perturbations below show.

The numbers are reproducible run to run on one machine, not a spread -- the
stripe and the rank order of the reduction are both fixed -- so a change in
them is a change in the arithmetic. Across machines they follow the BLAS and
the CPU: ethylene's D through `separable_factors` on 3 ranks moves 3.4e-08 on
a workstation and 1.2e-07 on a hosted CI runner, so `FIT_TOL` sits a factor
of about 4 above the latter and still about 4 below the 1.8e-06 between the
two fit realizations on ethylene.

What breaks each gate, in `separable_ri.py`:

  * The reduction skipped (`reduce_sum(FD, comm)` deleted). Every rank keeps
    only its own stripe, so the ranks disagree with each other and miss
    serial by M 4.8e+01 / 6.7e+01 on water at 2 / 3 ranks and 1.7e+00 on
    ethylene. The 1-rank gate cannot see it: a size-1 reduction is a no-op.
  * Off-by-one on the comm path, rank 0 doing block 0 a second time. Serial is
    untouched, so the 1-rank gate, which is the one only this can reach, must
    catch the duplicate against it. M misses by 2.7e+01 / 4.1e+01 on water and
    4.1e-01 / 6.2e-01 on ethylene, D by 1.9e+02 on water. The ranks still
    AGREE with each other -- they all duplicate the same block -- which is
    why agreeing across ranks and agreeing with serial are two gates.
  * Off-by-one on both paths, block 0 done twice everywhere. Serial itself
    moves off the recorded values: M by 1.4e+01 on water and 2.1e-01 on
    ethylene, Z by 2.6e+03 and 1.0e+00. X stays within a few ulp under all three,
    being collocation the fit never touches.
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import df, gto, scf

from tests.archive_radii import install_current_radii
from src.Base.factorization import separable_ri
from src.Base.numerics.constants import RANK_THREAD_STACK
from src.Base.numerics.numerics import Numerics
from src.Base.factorization.separable_ri import (ao_l_labels, ao_blocks, atomic_grid,
                                                 build_separable_ri,
                                                 molecular_points_covariant)
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import DUCHEMIN_BLASE_FIT, TEST_GRID_LEVEL, counts_at, g1, g1_kw
from tests.archived_tree import require_commit, unpack_commit
from tests.pins import THREAD_CAPS_WITHOUT_OMP, assert_archive_same, assert_same
from tests.molecules import WATER

ETHYLENE = ('C 0.0 0.0 0.667; C 0.0 0.0 -0.667; H 0.0 0.923 1.238; '
            'H 0.0 -0.923 1.238; H 0.0 0.923 -1.238; H 0.0 -0.923 -1.238')

#: (geometry, basis, block_memory_gb). The memory budgets are far below what
#: either molecule needs, which is the point: they cut the AO index one shell
#: per block, so the pass has many more blocks than ranks and the stripe is
#: ragged (s against d and f shells). A budget that fits the whole index in
#: one block would test the distribution on a single block, i.e. not at all.
CASES = {'water': (WATER, 'cc-pvdz', 2e-4),
         'ethylene': (ETHYLENE, 'cc-pvtz', 1e-3)}

#: Ranks to simulate. 1 is the few-ulp gate; 2 and 3 straddle the even split,
#: so 3 leaves the stripe uneven over both block counts.
RANKS = (2, 3)

#: Ceiling on the fit's disagreement with serial: above the worst measured on
#: any BLAS so far (1.2e-07, a hosted CI runner) and below the discrepancy
#: between the repo's two fit realizations on ethylene (1.8e-06). Not a
#: measurement to re-baseline.
FIT_TOL = 5e-7

REPO = Path(__file__).resolve().parents[1]
#: The fit as the shell-pair screen left it (the commit that moved the
#: kept columns to whole shell pairs): every M it returned is the M this
#: tree must still return, to a few ulp. The earlier reference, the pass
#: with one `aux_e2` call and one whole co-density block per shell block,
#: kept other columns and no longer applies.
ONE_THREAD_COMMIT = '761763318a170c5f6c3ec5c944db5d282ebc233f'
#: Bytes of one slab in the kernel gate: seven rows of thirteen doubles, so
#: every kernel runs ragged slabs over ragged thread ranges.
KERNEL_SLAB_BYTES = 8 * 7 * 13
#: Serial and 1, 2 and 3 simulated ranks: the rank counts the probe runs.
PROBE_SIZES = (None, 1, 2, 3)
#: M from the tree on `sys.path`, at every case and rank count.
FIT_PROBE = '''
import sys
import warnings
import threading

# Rank threads get the stack the current tree gives them, an archived tree's
# too: the C library's default (2 MiB under glibc with an unlimited stack
# limit) can overflow in the threaded LAPACK of a rank's fit.
threading.stack_size({stack!r})

sys.path.insert(0, {tree!r})

import numpy as np
from pyscf import df, gto

import inspect

try:
    from src.Base.factorization.separable_ri import (atomic_grid, build_separable_ri,
                                       molecular_points_covariant)
except ImportError:  # an older tree's module layout
    from src.Base.separable_ri import (atomic_grid, build_separable_ri,
                                       molecular_points_covariant)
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

# the fit's working set: a keyword of older trees, a field
# of the one Numerics in newer ones
if 'numerics' in inspect.signature(build_separable_ri).parameters:
    try:
        from src.Base.numerics.numerics import Numerics
    except ImportError:  # an older tree's module layout
        from src.Base.numerics import Numerics

    def budget_kw(budget):
        return dict(numerics=Numerics(layout={{'fit_gb': budget}}))
else:
    def budget_kw(budget):
        return dict(block_memory_gb=budget)

warnings.simplefilter('ignore')
fits = {{}}
for name, (atom, basis, budget) in {cases!r}.items():
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    auxbasis = basis + '-ri'
    auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    radii, origins = {{}}, {{}}
    for el in sorted({{mol.atom_pure_symbol(i) for i in range(mol.natm)}}):
        radii[el], origins[el] = atomic_grid(el, mol.basis, auxbasis,
                                             {counts!r})
    coords = molecular_points_covariant(mol, radii, origin_by_element=origins)

    def fit(comm=None):
        return build_separable_ri(mol, coords, auxmol=auxmol,
                                  **budget_kw(budget), comm=comm)[2]

    for size in {sizes!r}:
        fits[f'{{name}}_{{size}}'] = (fit() if size is None else
                                      np.stack(run_simulated(fit, size)))
np.savez({out!r}, **fits)
'''


def reldiff(a, b):
    """max |a - b| relative to the scale of a."""
    return float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-300))


def interpolation_points(mol, auxbasis):
    """A tabulated grid at the G1 counts (`atomic_grid`): the fit is
    gated on a fixed set of points, whatever `separable_factors` would choose."""
    radii, origins = {}, {}
    for el in sorted({mol.atom_pure_symbol(i) for i in range(mol.natm)}):
        radii[el], origins[el] = atomic_grid(el, mol.basis, auxbasis,
                                             g1(mol))
    return molecular_points_covariant(mol, radii, origin_by_element=origins)


@pytest.fixture(scope='module', params=sorted(CASES))
def case(request):
    """(name, mol, auxmol, coords, block_memory_gb) for one molecule."""
    atom, basis, block_memory_gb = CASES[request.param]
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    auxbasis = basis + '-ri'
    auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    return dict(name=request.param, mol=mol, auxbasis=auxbasis, auxmol=auxmol,
                coords=interpolation_points(mol, auxbasis),
                block_memory_gb=block_memory_gb)


@pytest.fixture(scope='module')
def serial(case):
    """(X, Z, M) with no comm: the reference every rank count is held to."""
    return build_separable_ri(case['mol'], case['coords'],
                              auxmol=case['auxmol'],
                              numerics=Numerics(layout={'fit_gb': case['block_memory_gb']}))


def distributed(case, size):
    """(X, Z, M) per rank of a `size`-rank simulated world."""
    def build(comm):
        return build_separable_ri(case['mol'], case['coords'],
                                  auxmol=case['auxmol'],
                                  numerics=Numerics(layout={'fit_gb': case['block_memory_gb']}),
                                  comm=comm)
    return run_simulated(build, size)


def test_the_pass_is_many_blocks(case):
    """The stripe is only a stripe if there are blocks to spread."""
    mol, auxmol = case['mol'], case['auxmol']
    n2 = int((ao_l_labels(mol) <= 2).sum())
    blocks = ao_blocks(mol, len(case['coords']), n2, auxmol.nao_nr(),
                       case['block_memory_gb'])
    widths = [mol.ao_loc_nr()[s1] - mol.ao_loc_nr()[s0] for s0, s1 in blocks]
    print(f"\n{case['name']}: {len(blocks)} blocks of {min(widths)}-{max(widths)} "
          f"AOs at block_memory_gb={case['block_memory_gb']:g} "
          f"(nbas={mol.nbas}, nk={len(case['coords'])}, naux={auxmol.nao_nr()})")
    assert len(blocks) >= 8
    assert len(blocks) > max(RANKS)


def test_the_gram_is_many_row_blocks(case, monkeypatch):
    """The Gram matrix's lower block triangle, its transpose and its
    balancing are cut into row blocks here, so the few-ulp gates below read
    the blocked path and not one whole block."""
    seen = []
    real = separable_ri._gram_lower

    def spy(S, A, B, P, rows, threads):
        seen.append((len(S), rows))
        real(S, A, B, P, rows, threads)

    monkeypatch.setattr(separable_ri, '_gram_lower', spy)
    separable_ri.fit_M_streaming(case['mol'], case['auxmol'], case['coords'],
                                 numerics=Numerics(layout={'fit_gb': case['block_memory_gb']}))
    (nk, rows), = seen
    print(f"\n{case['name']}: Gram of {nk} points in {-(-nk // rows)} row "
          f'blocks of {rows}')
    assert -(-nk // rows) >= 8


def test_one_rank_is_the_serial_factorization(case, serial):
    """A comm of size 1 owns every block and reduces nothing, so the arithmetic
    is the serial arithmetic -- a few ulp (two runs), no fit tolerance."""
    X0, Z0, M0 = serial
    (X, Z, M), = distributed(case, 1)
    assert_same(X, X0, unit='1', quantity='root', label='X')
    assert_same(Z, Z0, unit='1', quantity='root', label='Z')
    assert_same(M, M0, unit='1', quantity='root', label='M')


@pytest.mark.parametrize('size', RANKS)
def test_every_rank_returns_the_same_arrays(case, size):
    """A few ulp across ranks: the reduction is rank-ordered and each rank
    solves the replicated Cholesky on its own, so there is no reason for two
    ranks to hold different factors, and every reason to catch it if they do
    -- they would be running different functionals in lockstep."""
    per_rank = distributed(case, size)
    for r, (X, Z, M) in enumerate(per_rank[1:], start=1):
        assert_same(X, per_rank[0][0], unit='1', quantity='root',
                    label=f'X differs on rank {r}')
        assert_same(Z, per_rank[0][1], unit='1', quantity='root',
                    label=f'Z differs on rank {r}')
        assert_same(M, per_rank[0][2], unit='1', quantity='root',
                    label=f'M differs on rank {r}')


@pytest.mark.parametrize('size', RANKS)
def test_ranks_reproduce_the_serial_fit(case, size, serial):
    """X is collocation, untouched by the split, so it stays within a few
    ulp. Z and M
    come through the reduced accumulator and the Cholesky solve."""
    X0, Z0, M0 = serial
    X, Z, M = distributed(case, size)[0]
    dz, dm = reldiff(Z0, Z), reldiff(M0, M)
    print(f"\n{case['name']}, {size} ranks: M {dm:.2e}, Z {dz:.2e} relative")
    assert_same(X, X0, unit='1', quantity='root', label='X')
    assert dm < FIT_TOL
    assert dz < FIT_TOL


def test_separable_factors_passes_the_comm_through(case):
    """The production entry point. It hands the comm to the fit and nothing
    else of it changes, so X_mo, X_ao and the grid stay within a few ulp and
    only D,
    which carries M, moves by the reordering."""
    mol, auxbasis = case['mol'], case['auxbasis']
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    kwargs = dict(auxbasis=auxbasis, numerics=Numerics(
        isdf={'test_set': DUCHEMIN_BLASE_FIT},
        layout={'fit_gb': case['block_memory_gb']}))
    ser = separable_factors(mf, mol, **g1_kw(mol, kwargs))
    per_rank = run_simulated(lambda comm: separable_factors(mf, mol, comm=comm,
                                                            **g1_kw(mol, kwargs)), 3)
    for j, name in enumerate(('X_mo', 'D', 'X_ao', 'coords')):
        for r in range(1, 3):
            assert_same(per_rank[0][j], per_rank[r][j], unit='1',
                        quantity='root',
                        label=f'{name} differs between ranks 0 and {r}')
    for j, name in ((0, 'X_mo'), (2, 'X_ao'), (3, 'coords')):
        assert_same(ser[j], per_rank[0][j], unit='1', quantity='root',
                    label=f'{name} moved')
    dd = reldiff(ser[1], per_rank[0][1])
    print(f"\n{case['name']}, separable_factors on 3 ranks: D {dd:.2e} relative")
    assert dd < FIT_TOL


def extracted(tmp_path_factory, commit):
    """The tree of `commit`, unpacked into a temporary directory."""
    out = tmp_path_factory.mktemp(f'fit_{commit[:7]}')
    tar = out.parent / f'fit_{commit}.tar'
    require_commit(REPO, commit)
    unpack_commit(REPO, commit, tar, out)
    install_current_radii(out)
    assert any((out / 'src' / 'Base' / d / 'separable_ri.py').is_file()
               for d in ('factorization', '.'))
    return out


def probe_fits(tree, tmp_path, omp_threads):
    """Every case's M from `tree` at `PROBE_SIZES`, in its own process with
    the thread caps and `omp_threads` OpenMP threads."""
    tag = f'{tree.name}_{omp_threads}'
    script = tmp_path / f'fits_{tag}.py'
    out = tmp_path / f'fits_{tag}.npz'
    script.write_text(FIT_PROBE.format(tree=str(tree), cases=CASES,
                                       stack=RANK_THREAD_STACK,
                                       sizes=PROBE_SIZES, out=str(out),
                                       counts=counts_at('cc-pvdz', TEST_GRID_LEVEL)))
    env = dict(os.environ, **THREAD_CAPS_WITHOUT_OMP,
               OMP_NUM_THREADS=str(omp_threads))
    env.pop('PYTHONPATH', None)
    proc = subprocess.run([sys.executable, str(script)], cwd=str(tree),
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    return dict(np.load(out))


@pytest.fixture(scope='module')
def fits_three_ways(tmp_path_factory):
    """(the one-thread tree's M, this tree's on a pool of two, of one)."""
    tmp = tmp_path_factory.mktemp('fits')
    old = extracted(tmp_path_factory, ONE_THREAD_COMMIT)
    return (probe_fits(old, tmp, 2), probe_fits(REPO, tmp, 2),
            probe_fits(REPO, tmp, 1))


@pytest.mark.parametrize('size', PROBE_SIZES)
@pytest.mark.parametrize('name', sorted(CASES))
def test_m_is_the_one_thread_trees_bits(fits_three_ways, name, size):
    """M, serial and on every rank, is (to a few ulp) the M the fit returned when its
    co-densities, its kept integrals and its accumulation ran on one thread
    and its integrals came from one `aux_e2` call per block, and its Gram
    matrix was combined, mirrored and balanced as whole arrays -- on a pool
    of two threads and of one: every element is the same product in any slab
    and on any thread, and a maximum is exact in any order."""
    old, two, one = fits_three_ways
    key = f'{name}_{size}'
    for new in (two, one):
        assert old[key].shape == new[key].shape, key
        assert_archive_same(new[key], old[key], unit='1', quantity='root',
                            label=key)


@pytest.mark.parametrize('threads', (1, 2, 3))
def test_pass_kernels_are_the_whole_block_arithmetic(monkeypatch, threads):
    """The pass's slabbed, threaded kernels give the whole-block numpy they
    replaced: the column peaks equal np.maximum(D.max(0), -D.min(0)) (equal,
    not byte-equal: a column of signed zeros may come back +0), and the kept
    co-densities, the kept (mu nu|P) rows and the accumulation are its
    numbers to a few ulp.

    On an F-order collocation spanning 1e-156..1, so that products reach the
    subnormal range, and weights that are not powers of two, where
    (a b) w and a (b w) differ: what the peaks rest on is that |fl(ab)| w
    rounds monotonically, not that a weight is exact.
    """
    monkeypatch.setattr(separable_ri, 'FIT_ROW_CHUNK_BYTES', KERNEL_SLAB_BYTES)
    rng = np.random.default_rng(7)
    nk, nao, naux, (a0, a1) = 101, 17, 11, (3, 7)
    X = np.asfortranarray(rng.standard_normal((nk, nao))
                          * np.exp(rng.uniform(-360.0, 0.0, (nk, nao))))
    second = np.array([0, 2, 3, 5, 8, 9, 12, 16])
    n2 = len(second)
    w = rng.uniform(0.3, 5.0, n2)
    D = (X[:, a0:a1, None] * X[:, None, second]).reshape(nk, -1)
    D *= np.tile(w, a1 - a0)[None, :]
    assert (np.abs(D) < np.finfo(float).tiny).any()      # subnormals reached
    peaks = separable_ri._pair_peaks(X, a0, a1, second, w, threads)
    assert_same(peaks, np.maximum(D.max(axis=0), -D.min(axis=0)), unit='1',
                quantity='root', label='peaks')
    keep = peaks > np.quantile(peaks, 0.6)
    kept = np.flatnonzero(keep)
    cols = separable_ri._pair_columns(X, a0 + kept // n2, second[kept % n2],
                                      w[kept % n2], threads)
    assert_same(cols, np.ascontiguousarray(D[:, keep]), unit='1',
                quantity='root', label='kept co-densities')
    e3c = np.asfortranarray(rng.standard_normal((a1 - a0, nao, naux)))
    rows = separable_ri._kept_integrals(e3c, kept // n2, second[kept % n2],
                                        threads)
    whole = e3c.reshape(a1 - a0, nao, naux)[:, second, :].reshape(-1, naux)
    assert_same(rows, whole[keep], unit='1', quantity='root',
                label='kept integrals')
    acc, part = rng.standard_normal((2, naux, nk))
    added = acc + part
    separable_ri._accumulate(acc, part, threads)
    assert_same(acc, added, unit='1', quantity='root', label='accumulation')


@pytest.mark.parametrize('threads', (1, 2, 3))
def test_gram_kernels_are_the_whole_array_arithmetic(monkeypatch, threads):
    """The Gram matrix built, transposed and balanced a slab and a tile at a
    time is the whole-array code's numbers (to a few ulp) where `posv` reads
    it -- the upper triangle and the diagonal -- and the column scaling is
    too, everywhere: GEMMs of the same shapes into S or a buffer, then each
    element multiplied, added and scaled in the same order.

    Ragged: 101 points in row blocks of 23, slabs of seven rows, transpose
    tiles of five, on collocations spanning 1e-156..1 and a balancing that is
    not a power of two, where scaling the columns first gives other bytes.
    """
    monkeypatch.setattr(separable_ri, 'FIT_ROW_CHUNK_BYTES', KERNEL_SLAB_BYTES)
    monkeypatch.setattr(separable_ri, 'FIT_TRANSPOSE_TILE', 5)
    rng = np.random.default_rng(11)
    nk, rows = 101, 23

    def collocation(n):
        return (rng.standard_normal((nk, n))
                * np.exp(rng.uniform(-360.0, 0.0, (nk, n))))

    A, B, P = collocation(17), collocation(8), np.asfortranarray(collocation(11))
    whole = np.zeros((nk, nk))
    for i0 in range(0, nk, rows):
        i1 = min(i0 + rows, nk)
        G = A[i0:i1] @ A[:i1].T
        G *= B[i0:i1] @ B[:i1].T
        G += P[i0:i1] @ P[:i1].T
        whole[i0:i1, :i1] = G
    lower = whole.copy()
    for i0 in range(0, nk, rows):
        i1 = min(i0 + rows, nk)
        whole[i0:i1, i1:] = whole[i1:, i0:i1].T
    d = 1.0 / np.sqrt(np.diag(whole))
    swapped = (whole * d[None, :]) * d[:, None]
    whole *= d[:, None]
    whole *= d[None, :]
    upper = np.triu_indices(nk)
    assert swapped[upper].tobytes() != whole[upper].tobytes()

    S = np.zeros((nk, nk))
    separable_ri._gram_lower(S, A, B, P, rows, threads)
    assert_same(S, lower, unit='1', quantity='root', label='Gram lower')
    separable_ri._balanced_upper(S, d, rows, threads)
    assert_same(S[upper], whole[upper], unit='1', quantity='root',
                label='balanced upper')

    X = collocation(13).T.copy()
    scaled = X * d[None, :]
    separable_ri._scale_columns(X, d, threads)
    assert_same(X, scaled, unit='1', quantity='root', label='scaled columns')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
