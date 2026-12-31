"""The orbital response under ranks runs on the distributed SCF's handle.

Under ranks every Fock piece of the orbital response (`check_scf_quality`,
`fock_mo`, `response_kernel`, the multiplier solve's matvecs, the
Sigma_x - v_xc correction) is answered inside `distributed_fock(mf,
build=False)` by the ISDF-K SCF's tiles and each rank's slice of the grid,
not by the mean field's serial `ISDFJK`, which would build the (M, M) Gram
matrix, its M^3 Cholesky and X, M and L whole on every rank.

Gated here:
  * `lgmres_root_driven` serially is scipy's `lgmres` call, to a few ulp; under
    2 and 3 simulated ranks, with a matvec that is a collective and a rank
    whose own arithmetic differs, every rank applies the operator the same
    number of times and ends on rank 0's solution, which is the serial one;
    rank 0 raising raises on every rank instead of leaving them in a
    reduction; an operator with a round-off floor above the tolerance stops
    on rank 0's stall test (`stall=`), on every rank after the same number
    of applications, serially and under ranks on the same solution, in the
    cycle that reaches the floor; one small denominator, whose error fills
    the preconditioned residual alone, does not stop it; what scipy keeps of
    a cycle's step is the operator on that step;
  * a floor above the caller's bar ends the solve at the first restart that
    does not lower the residual by the factor `Stall.gain`, on the iterate of
    the lowest one, at 1 and 3 ranks; a residual that falls by that factor at
    every restart, or that is not the operator's round-off, never ends it, nor
    one that falls by less where that round-off is below the bar;
    a slow solve that is above the bar for several restarts and then reaches
    it is the same to the bit with that rule and without; the ceiling counts
    operator applications and returns the iterate of the lowest residual;
  * `ISDFJK.build` refuses under ranks once a `DistributedISDFJK` divides it,
    and builds serially;
  * `DistributedNumInt.nr_rks_fxc` on the kernel `cache_xc_kernel` returned
    is pyscf's whole-grid f_xc response within round-off at 2, 3 and 8 ranks,
    and at 3 with the grid left whole on rank 0 (ranks owning no point), the
    same bits on every rank.
The whole state-pair force, `_built` False on every rank, is gated in
`test_state_pair_force_distributed_ks.py`.
"""
import os
import sys
import copy
import threading
import zlib

import numpy as np
import pytest
import scipy.sparse.linalg
from pyscf import dft, gto
from pyscf.dft import numint

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization.distributed_df import distributed_fock
from src.Base.factorization.distributed_isdf_jk import DistributedISDFJK
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.Base.utils.linear_algebra import krylov
from src.Base.utils.linear_algebra.krylov import (Stall, floor_share,
                                                  lgmres_root_driven)
from src.Base.utils.parallel.mpi_grid import distributed, reduce_sum
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.pins import assert_same
from tests.molecules import WATER_DISTORTED

WATER = WATER_DISTORTED
BASIS = 'cc-pvdz'
N = 40
ATOL = 1e-12
MAX_ITER = 200
FXC_ROUNDOFF = 1e-12
#: small enough that a replicated lgmres takes rank 0's iteration count
RHS_DRIFT = 1e-13
_LOCK = threading.Lock()


def system():
    """A nonsymmetric, diagonally dominant operator, its diagonal
    preconditioner and a right-hand side."""
    rng = np.random.default_rng(7)
    a = np.diag(np.linspace(1.0, 5.0, N)) + 0.05 * rng.standard_normal((N, N))
    return a, (lambda v: v / np.diag(a)), rng.standard_normal(N)


def test_root_driven_lgmres_is_scipys_serially():
    a, precond, rhs = system()
    op = scipy.sparse.linalg.LinearOperator((N, N), matvec=lambda v: a @ v)
    pre = scipy.sparse.linalg.LinearOperator((N, N), matvec=precond)
    x_ref, info_ref = scipy.sparse.linalg.lgmres(op, rhs, M=pre, rtol=0.0,
                                                 atol=ATOL, maxiter=MAX_ITER)
    with distributed(None):
        x, info = lgmres_root_driven(lambda v: a @ v, rhs, precond, ATOL,
                                     MAX_ITER)
    assert info == info_ref == 0
    assert_same(x, x_ref, unit='1', quantity='root', label='lgmres solution')


@pytest.mark.parametrize('size', (2, 3))
def test_every_rank_ends_on_rank_zeros_solution(size):
    """The matvec reduces over the ranks and a rank other than 0 holds its
    right-hand side `RHS_DRIFT` apart, as a replicated input from another
    rank's arithmetic may: every rank still ends on rank 0's solution, where
    a replicated lgmres would end on each rank's own (or, drifted further, on
    another iteration count, pairing mismatched reductions)."""
    a, precond, rhs = system()
    calls = {}

    def solve(comm):
        rank = comm.Get_rank()
        rows = np.array_split(np.arange(N), comm.Get_size())[rank]

        def matvec(v):
            with _LOCK:
                calls[rank] = calls.get(rank, 0) + 1
            out = np.zeros(N)
            out[rows] = a[rows] @ v
            reduce_sum(out, comm)
            return out
        mine = rhs + RHS_DRIFT * rank
        return lgmres_root_driven(matvec, mine, precond, ATOL, MAX_ITER)

    out = run_simulated(solve, size)
    with distributed(None):
        x_ref, _ = lgmres_root_driven(lambda v: a @ v, rhs, precond, ATOL,
                                      MAX_ITER)
    assert len(set(calls.values())) == 1, calls
    for x, info in out:
        assert info == 0
        assert np.array_equal(x, out[0][0])
    assert np.abs(out[0][0] - x_ref).max() < 1e-10
    assert np.abs(a @ out[0][0] - rhs).max() < 1e-10


def floored(a, rows, floor):
    """The rows `rows` of a @ v plus a deterministic error of size `floor`
    drawn from v's bits: lgmres cannot lower the residual below it."""
    def matvec(v):
        noise = np.random.default_rng(zlib.crc32(np.asarray(v).tobytes()))
        out = np.zeros(N)
        out[rows] = a[rows] @ v + floor * noise.standard_normal(N)[rows]
        return out
    return matvec


@pytest.mark.parametrize('size', (1, 3))
def test_a_stalled_solve_stops_on_rank_zeros_test(size):
    """Floor 1e-10 above ATOL: without `stall` lgmres runs to MAX_ITER;
    with it every rank stops after the same applications, with info 0, on
    the serial solution."""
    a, precond, rhs = system()
    bar = 1e-7 * np.linalg.norm(rhs)
    with distributed(None):
        x_ref, info_ref = lgmres_root_driven(floored(a, np.arange(N), 1e-10),
                                             rhs, precond, ATOL, MAX_ITER,
                                             stall=Stall(bar, 0.1, 0.5, np.diag(a)))
        _, info_cap = lgmres_root_driven(floored(a, np.arange(N), 1e-10),
                                         rhs, precond, ATOL, MAX_ITER)
    assert info_ref == 0 and MAX_ITER <= info_cap <= MAX_ITER + 30
    assert np.linalg.norm(a @ x_ref - rhs) < bar
    calls = {}

    def solve(comm):
        rank = comm.Get_rank()
        rows = np.array_split(np.arange(N), comm.Get_size())[rank]
        mine = floored(a, rows, 1e-10)

        def matvec(v):
            with _LOCK:
                calls[rank] = calls.get(rank, 0) + 1
            out = mine(v)
            reduce_sum(out, comm)
            return out
        return lgmres_root_driven(matvec, rhs, precond, ATOL, MAX_ITER,
                                  stall=Stall(bar, 0.1, 0.5, np.diag(a)))

    out = run_simulated(solve, size)
    assert len(set(calls.values())) == 1, calls
    for x, info in out:
        assert info == 0
        assert np.array_equal(x, out[0][0])
    assert np.abs(out[0][0] - x_ref).max() < 1e-9


def test_a_solve_ends_with_the_cycle_that_reaches_the_floor():
    """Two cycles have to be compared to see that the residual no longer
    falls; the departure of the operator from its Krylov vectors shows it a
    cycle earlier, on a residual of the same size. With the bar less than ten
    times above that residual, only the comparison of two cycles counts."""
    a, precond, rhs = system()
    far = 1e-7 * np.linalg.norm(rhs)
    calls, res = {}, {}
    for bar, share in ((far, 0.5), (far, np.inf), (None, 0.5)):
        near = bar is None
        bar = 5.0 * res[0.5] if near else bar
        apply, seen = floored(a, np.arange(N), 1e-10), []

        def counted(v):
            seen.append(1)
            return apply(v)
        with distributed(None):
            x, info = lgmres_root_driven(counted, rhs, precond, ATOL,
                                         MAX_ITER,
                                         stall=Stall(bar, 0.1, share,
                                                     np.diag(a)))
        assert info == 0
        key = 'near' if near else share
        calls[key], res[key] = len(seen), np.linalg.norm(a @ x - rhs)
    print(f'\ncalls {calls}, residuals {res}')
    assert calls[0.5] < calls[np.inf] == calls['near']
    assert res[0.5] < 10.0 * 1e-10 * np.sqrt(N)


def test_a_small_denominator_does_not_end_the_solve(monkeypatch):
    """One denominator of 4e-6 among ones of order one, as an orbital pair
    split by the grid alone has, and an operator error on its row. lgmres ends
    its first cycle by the preconditioned residual, the true one still far
    above the tolerance. The error is all of the preconditioned residual and
    nothing of the true one: the solve goes on, on the bits of the one that
    does not look at the departure."""
    rng = np.random.default_rng(5)
    m = np.linspace(1.0, 5.0, N)
    m[0] = 4e-6
    s = rng.standard_normal((N, N))
    root = np.sqrt(m)
    a = np.diag(m) + 0.02 * root[:, None] * (s + s.T) * root
    rhs = rng.standard_normal(N)
    rhs[0] = 1.0
    bar = 1e-4 * np.linalg.norm(rhs)
    noisy, seen = floored(a, np.arange(1), 1e-17), []

    def matvec(v):
        out = a @ v
        out[0] = noisy(v)[0]
        return out

    def recorded(steps, dx, adx, residual, denominators):
        share = floor_share(steps, dx, adx, residual, denominators)
        left = adx / m - np.linalg.norm(dx) * steps[-1][1]
        seen.append((np.linalg.norm(residual), share,
                     np.linalg.norm(left) / np.linalg.norm(residual / m)))
        return share
    monkeypatch.setattr(krylov, 'floor_share', recorded)
    with distributed(None):
        x, info = lgmres_root_driven(matvec, rhs, lambda v: v / m, ATOL,
                                     MAX_ITER, stall=Stall(bar, 0.1, 0.5, m))
        x_ref, info_ref = lgmres_root_driven(matvec, rhs, lambda v: v / m,
                                             ATOL, MAX_ITER,
                                             stall=Stall(bar, 0.1))
    print('\nresidual, share, share in the preconditioned norm:', seen)
    assert seen[0][0] > 100.0 * ATOL
    assert seen[0][1] < 0.1 and seen[0][2] > 0.5
    assert info == info_ref == 0
    assert np.array_equal(x, x_ref)
    assert np.linalg.norm(a @ x - rhs) < 0.1 * seen[0][0]


def test_the_kept_product_is_the_operator_on_the_step():
    """scipy's `outer_v`: the last entry is the cycle's normalized step and
    the preconditioned operator on it, to round-off. Without that entry, or
    with one of another form, no departure is seen."""
    a, precond, rhs = system()
    steps, points = [], []
    scipy.sparse.linalg.lgmres(
        scipy.sparse.linalg.LinearOperator((N, N), matvec=lambda v: a @ v),
        rhs, M=scipy.sparse.linalg.LinearOperator((N, N), matvec=precond),
        rtol=0.0, atol=1e-6, inner_m=2, maxiter=MAX_ITER, outer_v=steps,
        callback=lambda x: points.append(
            (np.array(x), [tuple(np.array(v) for v in s) for s in steps])))
    assert len(points) > 2
    for (before, _), (after, kept) in zip(points, points[1:]):
        dx = after - before
        unit, product = kept[-1]
        size = np.linalg.norm(dx)
        assert np.abs(unit - dx / size).max() < 1e-8
        assert np.abs(product - precond(a @ unit)).max() < 1e-12
        args = dx, a @ dx, a @ after - rhs, np.diag(a)
        assert floor_share(kept, *args) < 1e-4
        for other in ([], [(unit, None)], [unit], [(unit[1:], product[1:])],
                      [(-unit, product)]):
            assert floor_share(other, *args) == 0.0


def test_an_error_that_does_not_grow_with_the_vector_costs_one_cycle():
    """The case the early stop gives up: the operator's error, 1e-13 on
    every vector, is large on the unit Krylov vectors of a solution of size
    1e4 and small on the short steps of a second cycle, which would reach the
    tolerance. The solve ends on the first cycle's residual, here far below
    the tenth of the caller's bar that bounds it."""
    a, precond, rhs = system()
    rhs = 1e4 * rhs
    bar, atol = 1e-7 * np.linalg.norm(rhs), 1e-10
    res = {}
    for share in (0.5, np.inf):
        with distributed(None):
            x, info = lgmres_root_driven(floored(a, np.arange(N), 1e-13), rhs,
                                         precond, atol, MAX_ITER,
                                         stall=Stall(bar, 0.1, share, np.diag(a)))
        assert info == 0
        res[share] = np.linalg.norm(a @ x - rhs)
    print(f'\nresiduals {res}, bar {bar:.1e}')
    assert res[np.inf] <= 2.0 * atol
    assert atol < res[0.5] < 1e-4 * bar


def replayed(monkeypatch, cycles, bar, maxiter=10 ** 6, gain=0.5):
    """(the outer cycle whose iterate `lgmres_root_driven` returns, info, the
    outer cycles it ran) where scipy's lgmres is replaced by one whose outer
    cycles end on the given residuals, each with the given share of the
    operator's departure: `cycles` = [(residual, share), ...], from |rhs| = 1
    at the start. The operator is the identity; info is -1 where nothing ended
    the solve before the cycles were used up."""
    rng = np.random.default_rng(2)
    rhs = np.eye(N)[0]
    m = np.linspace(1.0, 2.0, N)
    units = rng.standard_normal((len(cycles), N))
    units /= np.linalg.norm(units, axis=1)[:, None]
    points = [np.zeros(N)] + [rhs + r * u for (r, _), u in zip(cycles, units)]
    ran = []

    def lgmres(op, b, M, rtol, atol, maxiter, callback, outer_v):
        for k, x in enumerate(points):
            ran.append(k)
            op.matvec(x)
            callback(x)
            if k + 1 < len(points):
                dx, (r, share) = points[k + 1] - x, cycles[k]
                size = np.linalg.norm(dx)
                outer_v.append((dx / size,
                                (dx - share * r * units[k]) / (size * m)))
        return points[-1], -1
    monkeypatch.setattr(krylov, 'lgmres', lgmres)
    with distributed(None):
        x, info = lgmres_root_driven(lambda v: 1.0 * v, rhs, lambda v: v / m,
                                     1e-11, maxiter,
                                     stall=Stall(bar, 0.1, 0.5, m, gain))
    kept = [k for k, p in enumerate(points) if np.array_equal(p, x)]
    assert len(kept) == 1
    return kept[0], info, ran[-1]


#: true residuals of an emitter's solve at its restarts, all of them the
#: operator's round-off (ORBITAL_MULTIPLIER_FLOOR_GAIN), over a bar of 1e-7
HOVERING = [2.617e-7, 3.903e-7, 2.952e-7, 1.547e-7, 2.893e-7, 2.220e-7,
            4.083e-7, 4.982e-7, 2.293e-7, 1.727e-7, 3.887e-7, 6.458e-7]


def test_a_floor_above_the_bar_ends_on_the_lowest_residual(monkeypatch):
    """The measured residuals: the second is above the first, and the solve
    ends there on the first iterate; from the third on, the fourth is lower
    but not by half, and it ends there on the fourth. Without the rule it runs
    on."""
    cycles = [(r, 1.0) for r in HOVERING]
    assert replayed(monkeypatch, cycles, 1e-7) == (1, 0, 2)
    assert replayed(monkeypatch, cycles[2:], 1e-7) == (2, 0, 2)
    assert replayed(monkeypatch, cycles, 1e-7, gain=None) == (12, -1, 12)


def test_a_solve_that_still_improves_is_not_ended(monkeypatch):
    """Above the bar: a residual on the operator's round-off that falls by more
    than half at every restart, one that is not that round-off and falls by a
    twentieth, and one that is not and stands still all run on."""
    falling = [(1e-3 * 0.45 ** k, 1.0) for k in range(11)]
    slowly = [(1e-5 * 0.95 ** k, 0.4) for k in range(40)]
    unfinished = [(r, 0.4) for r in HOVERING]
    for cycles in (falling, slowly, unfinished):
        kept, info, ran = replayed(monkeypatch, cycles, 1e-7)
        assert (kept, info, ran) == (len(cycles), -1, len(cycles))


def test_a_solve_that_reaches_the_bar_first_ends_as_before(monkeypatch):
    """Below the bar at the restart after the first: the iterate, info and
    number of restarts are those of the solve without the rule."""
    cycles = [(r, 1.0) for r in HOVERING[:1] + [0.8e-7] + HOVERING[1:]]
    assert (replayed(monkeypatch, cycles, 1e-7) == (2, 0, 2)
            == replayed(monkeypatch, cycles, 1e-7, gain=None))


def test_a_floor_below_the_bar_does_not_end_a_residual_that_falls(monkeypatch):
    """An operator error of 0.8e-7 under a bar of 1e-7: the second residual is
    lower by a third and more than half that error, and the solve goes on to
    the third, below the bar, as without the rule. With the error above the
    bar the same residuals end it at the second."""
    residuals = [2.2e-7, 1.5e-7, 0.9e-7]
    cycles = [(r, 0.8e-7 / r) for r in residuals]
    assert (replayed(monkeypatch, cycles, 1e-7) == (3, 0, 3)
            == replayed(monkeypatch, cycles, 1e-7, gain=None))
    above = [(r, min(1.0, 1.2e-7 / r)) for r in residuals]
    assert replayed(monkeypatch, above, 1e-7) == (2, 0, 2)


def test_the_ceiling_counts_applications(monkeypatch):
    """One application a cycle here, and one for the start: the fifth is the
    fourth restart's, and the lowest residual up to there is returned."""
    cycles = [(r, 0.0) for r in HOVERING]
    assert replayed(monkeypatch, cycles, 1e-7, maxiter=4) == (1, 4, 3)
    assert replayed(monkeypatch, cycles, 1e-7, maxiter=5) == (4, 5, 4)


def test_a_slow_solve_above_the_bar_is_not_ended():
    """scipy's lgmres on a tridiagonal operator of condition number 400, which
    takes several restarts above the bar: the rule leaves the solve alone, and
    its solution has the bits of the solve without the rule."""
    n = 200
    a = 2.01 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    m = np.full(n, 2.01)
    rhs = np.random.default_rng(3).standard_normal(n)
    bar, out = 1e-7 * np.linalg.norm(rhs), []
    for gain in (None, 0.5):
        seen = []
        with distributed(None):
            x, info = lgmres_root_driven(
                lambda v: a @ v, rhs, lambda v: v / m, 1e-10, 10000,
                stall=Stall(bar, 0.1, 0.5, m, gain),
                report=lambda *row: seen.append(row))
        out.append((x, info, seen))
    print([f'{r:.1e}' for _, _, r in seen])
    assert sum(r > bar for _, _, r in seen) >= 3
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1:] == out[1][1:]
    assert out[1][1] == 0 and np.linalg.norm(a @ out[1][0] - rhs) < bar


@pytest.mark.parametrize('size', (1, 3))
def test_scipys_lgmres_on_a_floor_above_the_bar_ends(size):
    """An operator error of 1e-5 over a bar of 1e-7 |rhs|: every rank ends on
    rank 0's iterate after the same applications, long before the ceiling, and
    serially that iterate has the lowest residual of all restarts."""
    a, precond, rhs = system()
    stall = Stall(1e-7 * np.linalg.norm(rhs), 0.1, 0.5, np.diag(a), 0.5)
    ceiling, calls, seen = 10000, {}, []

    def solve(comm):
        rank = comm.Get_rank()
        rows = np.array_split(np.arange(N), comm.Get_size())[rank]
        mine = floored(a, rows, 1e-5)

        def matvec(v):
            with _LOCK:
                calls[rank] = calls.get(rank, 0) + 1
            out = mine(v)
            reduce_sum(out, comm)
            return out
        return lgmres_root_driven(matvec, rhs, precond, ATOL, ceiling,
                                  stall=stall,
                                  report=lambda *row: seen.append(row))

    out = run_simulated(solve, size)
    assert len(set(calls.values())) == 1, calls
    assert [k for k, _, _ in seen] == list(range(1, len(seen) + 1))
    assert len(seen) > 1 and seen[-1][1] == calls[0] < ceiling
    for x, info in out:
        assert info == 0
        assert np.array_equal(x, out[0][0])
    x = out[0][0]
    if size == 1:
        reached = np.linalg.norm(floored(a, np.arange(N), 1e-5)(x) - rhs)
        assert reached == pytest.approx(min(r for _, _, r in seen), rel=1e-6)
    assert np.linalg.norm(a @ x - rhs) < 100.0 * 1e-5 * np.sqrt(N)


def test_a_raise_on_rank_zero_reaches_every_rank():
    a, precond, rhs = system()
    seen = []

    def solve(comm):
        count = [0]

        def failing(v):
            count[0] += 1
            if comm.Get_rank() == 0 and count[0] == 3:
                raise FloatingPointError('the preconditioner diverged')
            return precond(v)
        try:
            return lgmres_root_driven(lambda v: a @ v, rhs, failing, ATOL,
                                      MAX_ITER)
        except Exception as exc:
            with _LOCK:
                seen.append((comm.Get_rank(), type(exc).__name__, str(exc)))
            return None

    assert run_simulated(solve, 3) == [None] * 3
    assert sorted(r for r, _, _ in seen) == [0, 1, 2]
    for rank, kind, msg in seen:
        assert 'the preconditioner diverged' in msg, (rank, kind, msg)


def isdf_mean_field(mol, xc='pbe0'):
    mf = dft.RKS(mol, xc=xc)
    counts, n_start = resolve_isdf_grid('G1', BASIS, ['H', 'O'],
                                        auxbasis=BASIS + '-ri')
    return isdf_jk_with_force(mf, auxbasis=BASIS + '-ri', counts=counts, n_start=n_start)


def test_a_divided_isdfjk_refuses_to_build_whole_under_ranks():
    mol = gto.M(atom=WATER, basis=BASIS, verbose=0)

    def attempt(comm):
        mf = isdf_mean_field(mol)
        DistributedISDFJK(mf.with_df, comm=comm)
        with pytest.raises(RuntimeError, match='distributed_fock'):
            mf.with_df.build()
        return mf.with_df._built

    assert run_simulated(attempt, 2) == [False, False]
    mf = isdf_mean_field(mol)
    DistributedISDFJK(mf.with_df, comm=None)
    with distributed(None):
        assert mf.with_df.build()._built


@pytest.fixture(scope='module')
def converged():
    """Water PBE0, converged serially, and pyscf's whole-grid f_xc response
    to one symmetric trial density."""
    mol = gto.M(atom=WATER, basis=BASIS, verbose=0)
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=BASIS + '-ri')
    mf.kernel()
    rng = np.random.default_rng(3)
    dm1 = rng.standard_normal((mol.nao, mol.nao))
    dm1 = dm1 + dm1.T
    ni = numint.NumInt()
    rho0, vxc, fxc = ni.cache_xc_kernel(mol, mf.grids, mf.xc, mf.mo_coeff,
                                        mf.mo_occ, 0)
    ref = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dm1, 0, 1, rho0, vxc,
                        fxc)
    return mol, mf, dm1, ref


@pytest.mark.parametrize('size, split', ((2, True), (3, True), (8, True),
                                         (3, False)))
def test_the_ranks_f_xc_response_is_the_whole_grids(converged, size, split):
    """`split=False` leaves every point on rank 0: ranks 1 and 2 own none."""
    mol, mf0, dm1, ref = converged

    def response(comm):
        mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=BASIS + '-ri')
        mf.grids = copy.copy(mf0.grids)
        mf.mo_coeff, mf.mo_occ = mf0.mo_coeff.copy(), mf0.mo_occ.copy()
        with distributed_fock(mf, comm, split_grid=split) as handles:
            assert handles is not None
            ni = mf._numint
            rho0, vxc, fxc = ni.cache_xc_kernel(mol, mf.grids, mf.xc,
                                                mf.mo_coeff, mf.mo_occ, 0)
            points = ni._grids.weights.size
            out = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dm1.copy(), 0,
                                1, rho0, vxc, fxc)
        return points, out

    out = run_simulated(response, size)
    assert sum(p for p, _ in out) == mf0.grids.weights.size
    for _, v in out:
        assert np.array_equal(v, out[0][1])
    assert np.abs(out[0][1] - ref).max() < FXC_ROUNDOFF


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
