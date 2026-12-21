"""Distributed tau loops must reproduce the serial answer, and every
collective cut into windows at an artificial count limit its one call's
numbers to a few ulp (tests/test_proj_rows.py gates the same on simulated ranks under pytest).
A named flag raised on one rank reaches every rank's record.
The reduce-scatter hands each rank its rows of the all-reduce within the
spread of the summed partials over the orders a reduction adds them in, whole
and in windows: to a few ulp over simulated ranks, which add both in rank order,
at that bar over MPI ranks, whose Reduce_scatter and Allreduce may add in
different orders (tests/test_sliced_factors.py gates it under pytest).
Moved through a staging buffer, as a communicator over several nodes moves
them, the broadcasts keep their bits and the reductions agree to a few ulp; a
broadcast into a reused buffer, which skips the stage, keeps them too.
The sliced ordered sum is the chained one bit for bit over MPI ranks too,
owners in runs or round-robin, broadcast or kept by one root.
`exchange_blocks` cut into rounds at the artificial limit hands back the one
call's pieces bit for bit, with no Alltoallv count or displacement past it.

    python tests/test_mpi_grid_distribution.py           # partition algebra
    mpirun -n 3 python tests/test_mpi_grid_distribution.py   # the real check
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import warnings
from types import SimpleNamespace

import numpy as np
warnings.simplefilter('ignore')
from pyscf import gto, scf
import src.Base.utils.parallel.mpi_grid as mpi_grid
import src.SingleReference.LinearResponse.space_time as st
from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.utils.parallel.mpi_grid import (
    claimed, contiguous_block, grid_comm, ordered_chain_sum, ordered_sliced_sum, partition,
    reduce_scatter_rows, reduce_sum)
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.space_time import (solve_qp_energy_space_time,
                                               separable_factors)
from src.Base.numerics.constants import HARTREE_TO_EV
from tests.test_proj_rows import (EXCHANGE_CASES, LIMIT, collectives,
                                  exchange_block, exchanged)
from tests.test_sliced_factors import (rank_partials, reassociation_bar,
                                       scatter_shapes)
from tests.isdf_test_grid import g1
from tests.pins import RECORDING_BLAS, matches
from tests.molecules import WATER

comm, rank, size = grid_comm()


def check(ok, label, detail=''):
    if rank == 0:
        print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f'  ({detail})' if detail else ''))
    return bool(ok)


all_ok = True
if rank == 0:
    print(f'\n-- partition covers every index exactly once')
for n in (14, 18, 40):
    for s in (1, 2, 3, 5, 8, 64):
        idx = np.sort(np.concatenate([partition(n, r, s) for r in range(s)]))
        all_ok &= check(np.array_equal(idx, np.arange(n)), f'n={n}, {s} ranks')

if rank == 0:
    print(f'\n-- every collective cut at MPI_COUNT_MAX = {LIMIT} gives the '
          'numbers of its one call to a few ulp')


def windowed(run):
    """(one call each, in windows): what `run` returns at the two limits."""
    saved = mpi_grid.MPI_COUNT_MAX
    whole = run()
    mpi_grid.MPI_COUNT_MAX = LIMIT
    try:
        cut = run()
    finally:
        mpi_grid.MPI_COUNT_MAX = saved
    return whole, cut


if size > 1:
    whole, cut = windowed(lambda: collectives(comm))
    moved = [k for k in whole if not matches(cut[k], whole[k], RECORDING_BLAS,
                                             unit='1', quantity='root')]
    moved = [m for own in comm.allgather(moved) for m in own]
    all_ok &= check(not moved, f'over {size} MPI ranks', f'moved: {moved}')
else:
    for s in (2, 3, 8):
        whole, cut = windowed(lambda: run_simulated(collectives, s))
        moved = [k for a, b in zip(whole, cut) for k in a
                 if not matches(b[k], a[k], RECORDING_BLAS, unit='1',
                                quantity='root')]
        all_ok &= check(not moved, f'over {s} simulated ranks', f'moved: {moved}')

if rank == 0:
    print('\n-- every collective moved through a staging buffer of 7 doubles, as on '
          'a communicator over several nodes: the broadcasts bit for bit, the '
          'reductions to a few ulp')


def staged(run):
    """(direct, staged): what `run` returns as it is and with every rank's
    data moved through a 7-double staging buffer."""
    direct = run()
    saved = mpi_grid._spans_nodes, mpi_grid.MPI_STAGE_DOUBLES
    mpi_grid._spans_nodes, mpi_grid.MPI_STAGE_DOUBLES = (lambda c: True), 7
    mpi_grid._STAGE.buf = None
    try:
        through = run()
    finally:
        mpi_grid._spans_nodes, mpi_grid.MPI_STAGE_DOUBLES = saved
        mpi_grid._STAGE.buf = None
    return direct, through


if size > 1:
    direct, through = staged(lambda: collectives(comm))
    exact = ('broadcast_rows', 'broadcast_rows.reused', 'lockstep.x',
             'lockstep.y', 'replicate', 'reduce_max')
    moved = [k for k in direct
             if not (np.array_equal(through[k], direct[k]) if k in exact else
                     matches(through[k], direct[k], RECORDING_BLAS, unit='1',
                             quantity='root'))]
    moved = [m for own in comm.allgather(moved) for m in own]
    all_ok &= check(not moved, f'over {size} MPI ranks', f'moved: {moved}')
else:
    check(True, 'serial: nothing is staged', 'rerun under mpirun to compare')

if rank == 0:
    print(f'\n-- reduce_scatter_rows: each rank\'s rows of the all-reduce, '
          f'whole and cut at MPI_COUNT_MAX = {LIMIT}')


def scattered_rows(c):
    """Per shape: this rank's reduce-scatter rows, its rows of the all-reduce."""
    s, r = c.Get_size(), c.Get_rank()
    out = []
    for shape in scatter_shapes(s):
        mine = rank_partials(s, shape)[r]
        r0, r1 = contiguous_block(shape[0], r, s)
        out.append((reduce_scatter_rows(mine, c),
                    reduce_sum(mine.copy(), c)[r0:r1]))
    return out


def scatter_faults(s, whole, cut, exact):
    """Per rank and shape: the rows against the all-reduce's, and the windowed
    rows against the one call's, past the summation-order bar (past a few ulp
    when `exact`: two runs in rank order)."""
    faults = []
    for r, (w_rank, c_rank) in enumerate(zip(whole, cut)):
        for shape, (rows, want), (cut_rows, _) in zip(scatter_shapes(s),
                                                      w_rank, c_rank):
            bar = reassociation_bar(rank_partials(s, shape))
            for tag, got, ref in (('rows', rows, want),
                                  ('windowed', cut_rows, rows)):
                miss = (np.abs(got - ref).max(initial=0.0)
                        if got.shape == ref.shape else np.inf)
                if miss > bar or (exact and not matches(
                        got, ref, RECORDING_BLAS, unit='1', quantity='root')):
                    faults.append(f'rank {r} {shape} {tag}: {miss:.2e} '
                                  f'against {bar:.2e}')
    return faults


if size > 1:
    whole, cut = windowed(lambda: scattered_rows(comm))
    both = comm.allgather((whole, cut))
    faults = scatter_faults(size, [w for w, _ in both], [c for _, c in both],
                            exact=False)
    all_ok &= check(not faults, f'over {size} MPI ranks, within the bar',
                    '; '.join(faults))
else:
    for s in (2, 3, 8):
        whole, cut = windowed(lambda: run_simulated(scattered_rows, s))
        faults = scatter_faults(s, whole, cut, exact=True)
        all_ok &= check(not faults, f'over {s} simulated ranks, to a few ulp',
                        '; '.join(faults))

# Named flags raised on one rank reach every rank's record: `gathered` over
# the ranks, and the space-time dRPA's `flags` dict, whose frequencies are
# owned by one rank each (a planted chi0 with one non-positive determinant).
if rank == 0:
    print(f'\n-- named flags over {size} rank(s)')
raised = []
with collecting(raised):
    flag('planted', f'rank {rank}', RuntimeWarning)
got = gathered(raised, comm)
all_ok &= check(got == [{'flag': 'planted', 'message': f'rank {r}'}
                        for r in range(size)],
                'every rank gathers every rank\'s flags', f'{len(got)} entries')
NAUX, NFREQ, BAD = 4, 6, 4
q = np.linalg.qr(np.random.default_rng(0).standard_normal((NAUX, NAUX)))[0]
chi0 = np.array([(q * np.r_[1.5 if k == BAD else -0.1, -np.linspace(0.2, 0.5, NAUX - 1)])
                 @ q.T for k in range(NFREQ)])
sweep, blocks = st.polarizability_projected_sweep, st.owned_frequency_blocks
st.polarizability_projected_sweep = lambda *a, **k: np.zeros((2, NAUX, NAUX))
st.owned_frequency_blocks = lambda p, c, t, mine: iter(
    [(list(range(NFREQ) if mine is None else mine),
      chi0[list(range(NFREQ) if mine is None else mine)])])
grid = SimpleNamespace(ntau=2, nfreq=NFREQ, tau_points=np.ones(2),
                       cosft_wt=np.zeros((NFREQ, 2)), omega_weights=np.ones(NFREQ))
dets = {}
st.rpa_correlation_energy_space_time(None, np.zeros((1, NAUX)), np.array([-1.0, 1.0]),
                                     1, grid, comm=comm if size > 1 else None,
                                     flags=dets)
st.polarizability_projected_sweep, st.owned_frequency_blocks = sweep, blocks
all_ok &= check(dets == {'nonpositive_det': [BAD]},
                'every rank names the frequency one rank owns', str(dets))

mol = gto.M(atom=WATER,
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri'); mf.kernel()
nocc = mol.nelectron // 2
F = separable_factors(mf, mol, auxbasis='cc-pvdz-ri', counts=g1(mol))
serial = solve_qp_energy_space_time(mf, mol, nocc, nocc-1, factors=F) * HARTREE_TO_EV
if rank == 0:
    print('\n-- ordered_sliced_sum: ordered_chain_sum bit for bit')


def sliced_against_chain(c):
    """[(layout, root, equal)] over the ranks of c, random terms of
    magnitudes 1e-8 to 1e8 onto a nonzero start."""
    r, s = (0, 1) if c is None else (c.Get_rank(), c.Get_size())
    rng = np.random.default_rng(29)
    n = 17
    terms = [rng.standard_normal((4, 9)) * 10.0 ** rng.integers(-8, 8) for _ in range(n)]
    onto = rng.standard_normal((4, 9))
    out = []
    for layout, owners in (('runs', [q for q in range(s) for _ in range(*contiguous_block(n, q, s))]),
                           ('round-robin', [k % s for k in range(n)])):
        mine = {k: terms[k] for k in range(n) if owners[k] == r}
        for root in (None, s - 1):
            a = ordered_chain_sum(mine, owners, c, onto, root=root)
            b = ordered_sliced_sum(mine, owners, c, onto, root=root)
            same = (a is None and b is None) or (a is not None and b is not None
                                                  and np.array_equal(a, b))
            out.append((layout, root, same))
    return out


if size > 1:
    bad = [x for x in sliced_against_chain(comm) if not x[2]]
    bad = [m for own in comm.allgather(bad) for m in own]
    all_ok &= check(not bad, f'over {size} MPI ranks', f'differs: {bad}')
else:
    for s in (2, 3, 5):
        bad = [x for res in run_simulated(sliced_against_chain, s) for x in res if not x[2]]
        all_ok &= check(not bad, f'over {s} simulated ranks', f'differs: {bad}')

if rank == 0:
    print('\n-- claimed: every item taken once, each rank in claim order')


def claims_cover(c):
    """[items this rank took] for two claims in a row over 23 items, rank 1
    slowed, so the counter is shared, freed and built again."""
    r = 0 if c is None else c.Get_rank()
    out = []
    for _ in range(2):
        mine = []
        for item in claimed(range(100, 123), c):
            mine.append(item)
            if r == 1:
                time.sleep(0.01)
        out.append(mine)
    return out


def claims_ok(per_rank):
    """Every pass: the ranks' items are 100..122 once each, each rank's in
    increasing order."""
    for p in range(2):
        took = [x for own in per_rank for x in own[p]]
        if sorted(took) != list(range(100, 123)):
            return False
        if any(own[p] != sorted(own[p]) for own in per_rank):
            return False
    return True


if size > 1:
    all_ok &= check(claims_ok(comm.allgather(claims_cover(comm))),
                    f'over {size} MPI ranks')
else:
    for s in (2, 3, 5):
        all_ok &= check(claims_ok(run_simulated(claims_cover, s)),
                        f'over {s} simulated ranks')

if rank == 0:
    print(f'\n-- exchange_blocks in rounds at MPI_COUNT_MAX = {LIMIT}: the one '
          'call\'s pieces bit for bit, no count or displacement past it')


class _Logged:
    """The MPI communicator, its Alltoallv calls logged as (doubles sent,
    furthest send element, doubles received, furthest receive element)."""

    def __init__(self, c):
        self.c, self.log = c, []

    def __getattr__(self, name):
        return getattr(self.c, name)

    def Alltoallv(self, send, recv):
        (_, sc, sd, _), (_, rc, rd, _) = send, recv
        reach = lambda n, d: max([0] + [x + k for x, k in zip(d, n)])
        self.log.append((sum(sc), reach(sc, sd), sum(rc), reach(rc, rd)))
        return self.c.Alltoallv(send, recv)


if size > 1:
    bad = []
    for case in EXCHANGE_CASES:
        whole = exchanged(comm, case)
        logged = _Logged(comm)
        saved = mpi_grid.MPI_COUNT_MAX
        mpi_grid.MPI_COUNT_MAX = LIMIT
        try:
            cut = exchanged(logged, case)
        finally:
            mpi_grid.MPI_COUNT_MAX = saved
        for r, (a, b) in enumerate(zip(whole, cut)):
            want = exchange_block(case, r, rank)
            if not (np.array_equal(a, want) and np.array_equal(b, want)):
                bad.append(f'{case}: rank {rank} from {r}')
        if len(logged.log) < 2 or max(map(max, logged.log)) > LIMIT:
            bad.append(f'{case}: rank {rank} calls {logged.log}')
    bad = [m for own in comm.allgather(bad) for m in own]
    all_ok &= check(not bad, f'over {size} MPI ranks', f'differs: {bad}')
else:
    check(True, 'serial: nothing is exchanged',
          'tests/test_proj_rows.py gates it on simulated ranks')

if rank == 0:
    print(f'\n-- QP energy, {size} rank(s)')
if size > 1:
    dist = solve_qp_energy_space_time(mf, mol, nocc, nocc-1, factors=F,
                                      distribute=True) * HARTREE_TO_EV
    d = abs(dist - serial)
    all_ok &= check(d < 1e-9, f'distributed over {size} ranks == serial',
                    f'{serial:.9f} vs {dist:.9f}, |d| = {d:.2e} eV')
else:
    check(True, 'serial reference', f'{serial:.9f} eV -- rerun under mpirun to compare')

if rank == 0:
    print('\n' + ('All checks passed.' if all_ok else 'FAILURES above.'))
sys.exit(0 if all_ok else 1)
