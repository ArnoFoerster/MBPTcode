"""An error on one rank is known to every rank before any of them answers it.

WHAT BREAKS IF THIS FAILS. A walk answers a numerical error of an evaluation:
it shortens the step, rebuilds the conventions, or ends with its record. The
error can come up on one rank alone (a singular solve on one node's last bits).
That rank then went on without the others, which waited in the next reduction
until the job's wall clock ended. `mpi_grid.agreed` ends a step with one
outcome on every rank:

- an error every rank raised is each rank's own error, answered as before;
- an error of some ranks, or different ones, is `RanksDisagree` on every rank,
  a numerical event that ends a walk with its record; where every rank rejected
  the step and none names orbitals to act on, all reject it;
- ranks that end different levels of nested steps all end the outer one;
- a rank that raised while the others are inside a collective it left cannot
  reach them: after a bounded wait the job ends loudly.

The gates run on thread ranks. Under real MPI the same script checks the
private communicator and the end of a job that cannot go on:

    OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_rank_errors_agree.py
    OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_rank_errors_agree.py stuck

The first prints 'every check passed' and exits 0; the second must end by
itself with a nonzero status and the text 'aborting every rank'.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.step_failed import DavidsonNotConverged, StepFailed
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel import mpi_grid, simulated_comm
from src.Base.utils.parallel.mpi_grid import RanksDisagree, agreed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.gwbse.conventions import ConventionsLost
from src.properties.optimize import optimize, relax

EVENTS = (StepFailed, ArithmeticError, np.linalg.LinAlgError)
SIZES = [2, 3]


def step(comm, errors):
    """A step that reduces over the ranks and then raises `errors[rank]`."""
    total = sum(comm.allgather(comm.Get_rank()))
    error = errors.get(comm.Get_rank())
    if error is not None:
        raise error
    return total


def outcome(comm, errors):
    """('result', value) or (class name, text) of the agreed step, and what a
    reduction after it gives: the ranks still pair."""
    try:
        out = ('result', agreed(step, comm, errors, events=EVENTS))
    except EVENTS as exc:
        out = (type(exc).__name__, str(exc))
    return out, sum(comm.allgather(1))


@pytest.mark.parametrize('size', SIZES)
def test_a_step_without_an_error_returns_its_result(size):
    want = (('result', sum(range(size))), size)
    assert run_simulated(outcome, size, {}) == [want] * size


@pytest.mark.parametrize('size', SIZES)
def test_an_error_of_one_rank_reaches_every_rank(size):
    got = run_simulated(outcome, size, {1: np.linalg.LinAlgError('singular')})
    assert got == [got[0]] * size
    (name, text), after = got[0]
    assert name == 'RanksDisagree' and after == size
    assert 'rank 1: LinAlgError: singular' in text
    assert 'rank 0: no error' in text


def test_an_error_of_every_rank_stays_its_own():
    got = run_simulated(outcome, 2, {0: StepFailed('lost at 0'),
                                     1: StepFailed('lost at 1')})
    assert got == [(('StepFailed', 'lost at 0'), 2),
                   (('StepFailed', 'lost at 1'), 2)]


def test_two_kinds_of_error_are_a_disagreement():
    got = run_simulated(outcome, 2, {0: StepFailed('lost'),
                                     1: ZeroDivisionError('zero')})
    assert [o[0][0] for o in got] == ['RanksDisagree'] * 2


def test_every_rank_rejecting_the_step_rejects_it():
    """Two reasons for a shorter step, neither naming orbitals."""
    got = run_simulated(outcome, 2, {
        0: StepFailed('lost'),
        1: DavidsonNotConverged('short', [0], [1e-3], 1e-5)})
    assert got == [got[0]] * 2
    assert got[0][0][0] == 'StepFailed' and 'DavidsonNotConverged' in got[0][0][1]


@pytest.mark.parametrize('other, name', [((((3, 4), (7,)),), 'ConventionsLost'),
                                         ((((3, 4), (8,)),), 'RanksDisagree')])
def test_a_convention_event_agrees_in_its_orbitals_too(other, name):
    """The same class naming other orbitals would rebuild two surfaces."""
    got = run_simulated(outcome, 2, {
        0: ConventionsLost('left', mixing=(((3, 4), (7,)),)),
        1: ConventionsLost('left', mixing=other)})
    assert [o[0][0] for o in got] == [name] * 2


@pytest.mark.parametrize('inner_raises', [False, True])
def test_a_handler_between_two_levels_does_not_part_the_ranks(inner_raises):
    """Rank 1 ends the outer step, rank 0 the inner one, whose errors a caller
    in between answers (as a walk inside a refreeze pass does): rank 0 leaves
    that caller too, and the ranks end the outer step together."""
    def inner():
        if inner_raises:
            raise StepFailed('lost')

    def outer(comm):
        if comm.Get_rank() == 1:
            raise StepFailed('lost')
        try:
            agreed(inner, events=EVENTS)
        except EVENTS:
            return 'answered'

    def rank(comm):
        try:
            return agreed(outer, comm, events=EVENTS)
        except EVENTS as exc:
            return type(exc).__name__, sum(comm.allgather(1))

    assert run_simulated(rank, 2) == [('RanksDisagree', 2)] * 2


def test_an_error_of_rank_0_in_a_root_driven_solve_is_every_ranks():
    """The ranks that only apply the operator raise rank 0's class, so the
    step is rejected on all of them."""
    def solve(apply):
        apply(np.ones((4, 1)))
        raise DavidsonNotConverged('short', [0], [1e-3], 1e-5)

    def rank(comm):
        try:
            agreed(root_driven_solve, solve, lambda x: x, 4, events=EVENTS)
        except EVENTS as exc:
            return type(exc).__name__, sum(comm.allgather(1))

    assert run_simulated(rank, 2) == [('StepFailed', 2)] * 2


def test_an_error_between_two_levels_reaches_the_inner_step():
    """Rank 1 raises in the outer step before the inner one, where rank 0
    already is: both see one disagreement, and the next reduction pairs."""
    def outer(comm):
        if comm.Get_rank() == 1:
            raise np.linalg.LinAlgError('singular')
        return agreed(lambda: 1, events=EVENTS)

    def rank(comm):
        try:
            agreed(outer, comm, events=EVENTS)
        except RanksDisagree as exc:
            return exc.outcomes, sum(comm.allgather(1))

    want = [None, 'LinAlgError: singular']
    assert run_simulated(rank, 2) == [(want, 2)] * 2


def test_an_error_nobody_answers_leaves_at_once():
    with pytest.raises(KeyError):
        run_simulated(outcome, 2, {1: KeyError('a defect')})


def test_a_rank_that_cannot_reach_the_others_ends_the_run(monkeypatch):
    """Rank 0 waits in a reduction rank 1 left: the run ends after the bounded
    wait, naming why."""
    monkeypatch.setattr(mpi_grid, 'SIMULATED_FAILURE_WAIT_S', 0.2)

    def stuck(comm):
        if comm.Get_rank() == 1:
            raise np.linalg.LinAlgError('singular')
        return sum(comm.allgather(1))

    with pytest.raises(RuntimeError, match='have not ended the same step'):
        run_simulated(lambda comm: agreed(stuck, comm, events=EVENTS), 2)


def test_without_ranks_it_is_the_call():
    error = StepFailed('lost')
    with pytest.raises(StepFailed) as caught:
        agreed(step, simulated_comm.simulated_world(1)[0], {0: error},
               events=EVENTS)
    assert caught.value is error


class Bond:
    """E = 0.2 (r - 2.2)^2 in N2's bond length, its energy reduced over the
    ranks. `bad_rank` raises LinAlgError after that reduction, on its
    evaluation number `at`, or in `refreeze` where `at` is 'refreeze'."""

    def __init__(self, comm, mol, bad_rank, at):
        self.comm, self.mol0, self.at = comm, mol, at
        self.bad = comm.Get_rank() == bad_rank
        self.calls = 0

    def mean_field(self, mol=None, mf=None):
        return (self.mol0 if mol is None else mol), mf

    def total_gradient(self, mol=None, mf=None):
        self.calls += 1
        d = mol.atom_coords()[1] - mol.atom_coords()[0]
        r = float(np.linalg.norm(d))
        grad = np.zeros((2, 3))
        grad[1] = 0.4 * (r - 2.2) * d / r
        grad[0] = -grad[1]
        e = sum(self.comm.allgather(0.2 * (r - 2.2) ** 2)) / self.comm.Get_size()
        if self.bad and self.calls == self.at:
            raise np.linalg.LinAlgError('singular on this rank')
        return grad, e, {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def refreeze(self, mol):
        if self.bad and self.at == 'refreeze':
            raise np.linalg.LinAlgError('singular on this rank')
        return self

    def label(self):
        return 'bond toy'

    def identity(self):
        return None


def nitrogen():
    return gto.M(atom='N 0 0 0; N 0 0 2.0', unit='Bohr', basis='sto-3g',
                 verbose=0)


@pytest.mark.parametrize('size', SIZES)
def test_a_walk_with_an_error_on_one_rank_ends_on_every_rank(size):
    def walk(comm):
        mol = nitrogen()
        out, info = optimize(Bond(comm, mol, 1, 2), mol, verbose=False,
                             nudge=0.0)
        return out.atom_coords(), info['converged'], info['status'], \
            len(info['history']), sum(comm.allgather(1))

    with pytest.warns(RuntimeWarning, match='numerical event'):
        got = run_simulated(walk, size)
    for coords, converged, status, steps, after in got:
        assert np.array_equal(coords, got[0][0])
        assert converged is False and after == size
        assert status == got[0][2] and 'RanksDisagree' in status
        assert 'singular on this rank' in status
        assert steps == got[0][3] >= 1


def test_a_rebuild_with_an_error_on_one_rank_keeps_the_minimum():
    def walk(comm):
        mol = nitrogen()
        out, info = relax(Bond(comm, mol, 1, 'refreeze'), mol,
                          engine='cartesian', verbose=False, nudge=0,
                          refreeze=1)
        return out.atom_coords(), info['refreeze'], \
            info['refreeze_failed']['reason'], sum(comm.allgather(1))

    with pytest.warns(RuntimeWarning, match='pass 1 of the refreeze'):
        got = run_simulated(walk, 2)
    for coords, refreeze, reason, after in got:
        assert np.array_equal(coords, got[0][0])
        assert refreeze == 'not converged' and after == 2
        assert reason == got[0][2] and 'RanksDisagree' in reason


@pytest.mark.parametrize('error', [ValueError, OSError])
def test_an_unwritable_stderr_does_not_end_the_wait(error, monkeypatch):
    """A rank that raised prints its error while it waits. A closed stderr
    raises ValueError and a full one OSError: neither may replace the outcome
    the ranks are about to compare."""
    printed = []

    def unwritable(*args):
        printed.append(args)
        raise error('stderr')
    mine = (1, ('LinAlgError', 'singular', None, False))

    class Apart:
        def Iallreduce(self, here, most, op):
            most[:] = here
            return SimpleNamespace(Test=lambda: bool(printed))

        def allgather(self, x):
            return [x, (1, None)]
    monkeypatch.setitem(sys.modules, 'mpi4py.MPI', SimpleNamespace(MAX=None))
    monkeypatch.setattr(mpi_grid, 'genuine_mpi', lambda comm: True)
    monkeypatch.setattr(mpi_grid, 'RANK_FAILURE_REPORT_S', 0.0)
    monkeypatch.setattr(mpi_grid, '_print_error', unwritable)
    said = mpi_grid._outcomes(mine, None, SimpleNamespace(apart=Apart()),
                              np.linalg.LinAlgError('singular'), 0.0)
    assert said == [mine, (1, None)] and len(printed) == 1


def main(stuck):
    """The checks under real MPI (module docstring)."""
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    if size < 2:
        raise SystemExit('run this under mpirun with at least 2 ranks')
    with mpi_grid.distributed(comm):
        if stuck:
            mpi_grid.RANK_FAILURE_WAIT_S = 2.0

            def left(comm):
                if comm.Get_rank() == 1:
                    raise np.linalg.LinAlgError('singular')
                return sum(comm.allgather(1))
            agreed(left, comm, events=EVENTS)
            raise SystemExit('the stuck step returned')
        assert outcome(comm, {}) == (('result', sum(range(size))), size)
        (name, text), after = outcome(
            comm, {1: np.linalg.LinAlgError('singular')})
        assert name == 'RanksDisagree' and after == size
        assert 'rank 1: LinAlgError: singular' in text
        got = outcome(comm, {r: StepFailed('lost') for r in range(size)})
        assert got == (('StepFailed', 'lost'), size)

        def outer():
            if comm.Get_rank() == 1:
                raise StepFailed('lost')
            try:
                agreed(lambda: 1, events=EVENTS)
            except EVENTS:
                return 'answered'
        try:
            agreed(outer, events=EVENTS)
        except RanksDisagree:
            assert sum(comm.allgather(1)) == size
        else:
            raise SystemExit('ranks at two levels did not disagree')
        mol = nitrogen()
        _, info = optimize(Bond(comm, mol, 1, 2), mol, verbose=False, nudge=0.0)
        assert 'RanksDisagree' in info['status'] and info['history']
        assert sum(comm.allgather(1)) == size
    if comm.Get_rank() == 0:
        print('every check passed', flush=True)


if __name__ == '__main__':
    main('stuck' in sys.argv[1:])
