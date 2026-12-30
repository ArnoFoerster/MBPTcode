"""A walk stopped after any accepted step and resumed from its checkpoint
evaluates the geometries the whole walk evaluated, in both walkers
(`properties.optimize`).

The Cartesian walk keeps its Hessian in the checkpoint. geomeTRIC keeps its
Hessian, its radius and its step history to itself, so the checkpoint holds
the points of the geomeTRIC run in flight (`run_record`), and a resumed walk
has geomeTRIC take that run again on them, without an evaluation
(`GeometricWalk.repeat_run`). A walk that forgets its curvature at every
restart learns it again, a step at a time.

The same points give the Hessian geomeTRIC had at the last accepted geometry
(`GeometricWalk.curvature`), on which it is restarted after a refused step and
after a rebuild within WALK_ROUND_CARRY_MEV.

The surfaces are springs of unequal stiffness in the three distances of water,
so the starting guess is wrong and the walk has to learn (`SeamSpring`, which
also rebuilds itself once); from its guess geomeTRIC rejects one step of its
own on the way. The resumed walk is handed the checkpoint as read back from
disk.

The Cartesian walk is compared bit for bit. geomeTRIC computes its steps
again, and on some machines the repeated linear algebra rounds otherwise: its
geometries are compared to REPEAT_BOHR.

Run: python -m pytest -q tests/test_walk_resumed_steps.py
"""
import warnings

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import WALK_REPEAT_TOL_BOHR
from src.Base.step_failed import StepFailed
from src.Base.utils.parallel import threads
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.utils.record_io import read_record, write_record
from src.properties import optimize as walks
from src.properties.optimize import WalkNotRepeated, run_of_state
from tests.test_geometric_step_failed_retry import distances
from tests.test_walk_round_carry import (SeamSpring, converged_at_minimum,
                                         spring, walk,
                                         water)  # noqa: F401  a fixture

WALKERS = pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
#: meV: the seam's rebuild starts a round that carries
JUMP = 10.0
#: the evaluation refused: late enough that the walk has learned something
REFUSED = 10
#: Bohr: how far geomeTRIC's geometries of a resumed walk may be from the whole
#: walk's. Largest measured on a machine that does not repeat its bits: 8.2e-14
#: over 41 cut walks. Without the held points a walk cut after its second
#: evaluation or later is at least 2.6e-4 off
REPEAT_BOHR = 1e-11
#: Hartree: the same for the energy at the end, 1.2e-14 above the minimum's
#: (measured: 2.4e-22; without the held points at least 2.6e-15)
REPEAT_HARTREE = 1e-16


@pytest.fixture(autouse=True)
def one_thread():
    """The BLAS and OpenMP pools at one thread: a walk repeats its bits."""
    if threads.threadpool_limits is None:
        yield
        return
    with threads.threadpool_limits(limits=1):
        yield


class Spring(SeamSpring):
    """The spring that keeps every geometry it was evaluated at (`at`) and
    raises `StepFailed` at the evaluations `refused_at`; without a seam unless
    one is given."""

    def __init__(self, mol, target, refused_at=(), seam=0.0, step=0.0,
                 pinned=False):
        super().__init__(mol, target, seam, step, pinned=pinned)
        self.at, self.refused_at = [], refused_at

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        self.at.append(np.array(mol.atom_coords()))
        if len(self.at) in self.refused_at:
            raise StepFailed('refused')
        return super().total_gradient(mol)


def seam(water, pinned=False):
    s = spring(water, JUMP, pinned=pinned)
    return Spring(s.mol0, s.target, seam=s.seam, step=s.step, pinned=pinned)


def whole_walk(walker, s, start, tmp_path, **kw):
    """(molecule, record, [(state on disk, evaluations before it)]) of a walk
    whose every repetition succeeds."""
    states, flags = [], []

    def checkpoint(state):
        path = tmp_path / f'state{len(list(tmp_path.iterdir()))}.json'
        write_record(path, state)
        states.append((path, len(s.at)))
    with collecting(flags):
        mol, info = walk(walker, s, start, tmp_path, checkpoint=checkpoint,
                         **kw)
    assert 'walk_steps_not_repeated' not in [f['flag'] for f in flags]
    assert info['converged'], info['status']
    return mol, info, states


def assert_repeated(walker, x, y, bar=REPEAT_BOHR):
    """`x` is `y`: every bit of a Cartesian walk, to `bar` with geomeTRIC."""
    off = np.abs(np.asarray(x) - y).max()
    assert off <= (0.0 if walker == 'cartesian' else bar), off


def assert_the_same_from(walker, at, at_ref, n):
    """The geometries `at` are those of the whole walk after its first `n`."""
    assert len(at) == len(at_ref) - n
    for x, y in zip(at, at_ref[n:]):
        assert_repeated(walker, x, y)


@pytest.mark.parametrize('hess', [False, True], ids=['guess', 'given'])
@WALKERS
def test_a_resumed_walk_takes_the_steps_of_the_whole_one(
        water, walker, hess, tmp_path):
    """Cut after every accepted step in turn."""
    start, minimum = water
    whole = Spring(start, distances(minimum))
    mol_ref, info_ref, states = whole_walk(walker, whole, start, tmp_path,
                                           hess=hess)
    assert len(states) > 6
    if walker == 'geometric' and not hess:
        # geomeTRIC rejected a step of its own, which no checkpoint follows
        assert len(states) < len(whole.at) - 1
    for path, n in states:
        s = Spring(start, distances(minimum))
        mol, info = walk(walker, s, start, tmp_path, hess=hess,
                         resume=read_record(path))
        assert_the_same_from(walker, s.at, whole.at, n)
        assert_repeated(walker, mol.atom_coords(), mol_ref.atom_coords())
        assert info['converged'] and info['cycles'] == info_ref['cycles']
        assert_repeated(walker, info['energy'], info_ref['energy'],
                        REPEAT_HARTREE)
        if walker == 'geometric':
            assert info['resume']['geometric_restarted'] is False


@WALKERS
def test_a_walk_resumed_after_a_rebuild_takes_the_same_steps(water, walker,
                                                             tmp_path):
    """Every state after the seam: the run started on the rebuilt surface,
    on the Hessian of the run before it."""
    start, minimum = water
    whole = seam(water)
    _, info_ref, states = whole_walk(walker, whole, start, tmp_path,
                                     hess=False)
    event, = info_ref['convention_refreezes']
    assert event['hessian_carried'] is True
    after = [(p, n) for p, n in states if read_record(p)['rounds'] == 2]
    assert len(after) > 1
    for path, n in after:
        s = seam(water, pinned=True)
        mol, info = walk(walker, s, start, tmp_path, hess=False,
                         resume=read_record(path))
        converged_at_minimum(mol, info, minimum, JUMP)
        assert_the_same_from(walker, s.at, whole.at, n)


@WALKERS
def test_a_walk_cut_twice_takes_the_same_steps(water, walker, tmp_path):
    """Cut after a refused step, resumed, refused a step again, cut again and
    resumed from the checkpoint the resumed walk wrote."""
    start, minimum = water
    whole = Spring(start, distances(minimum), refused_at=(4, REFUSED))
    _, info_ref, states = whole_walk(walker, whole, start, tmp_path,
                                     hess=False)
    # the Cartesian walker rejects a step of its own as well
    assert info_ref['rejected'] == (3 if walker == 'cartesian' else 2)
    path, n = next(s for s in states if s[1] > 6)
    first = Spring(start, distances(minimum), refused_at=(REFUSED - n,))
    _, _, later = whole_walk(walker, first, start, tmp_path, hess=False,
                             resume=read_record(path))
    assert_the_same_from(walker, first.at, whole.at, n)
    path, more = next(s for s in later if n + s[1] > REFUSED + 1)
    second = Spring(start, distances(minimum))
    _, info = walk(walker, second, start, tmp_path, hess=False,
                   resume=read_record(path))
    assert_the_same_from(walker, second.at, whole.at, n + more)
    assert info['cycles'] == info_ref['cycles']
    assert info['rejected'] == info_ref['rejected']


def test_a_refused_step_keeps_the_hessian_geometric_had(water, tmp_path,
                                                        monkeypatch):
    """The Hessian geomeTRIC is restarted on after a refused step is the one
    its optimizer held when it took that step."""
    import geometric.optimize
    start, minimum = water
    held, step = [], geometric.optimize.Optimizer.step

    def watched(self):
        held.append(self.IC.calcHessCart(self.X, self.G, self.H))
        return step(self)
    monkeypatch.setattr(geometric.optimize.Optimizer, 'step', watched)
    curvature, had = walks.GeometricWalk.curvature, []

    def asked(self):
        had.append(held[-1])
        return curvature(self)
    monkeypatch.setattr(walks.GeometricWalk, 'curvature', asked)
    started, settings = [], walks.GeometricWalk.run_settings

    def given(self):
        out = settings(self)
        started.append(out.get('hess_data'))
        return out
    monkeypatch.setattr(walks.GeometricWalk, 'run_settings', given)
    s = Spring(start, distances(minimum), refused_at=(REFUSED,))
    mol, info = walk('geometric', s, start, tmp_path, hess=False)
    converged_at_minimum(mol, info, minimum, 0.0)
    assert info['rejected'] == 1
    # written by geomeTRIC with ten decimals
    assert np.abs(np.array(started[-1]) - had[0]).max() < 1e-8
    assert started[0] is None


def a_state(water, tmp_path):
    """A walk's state after its fifth accepted step, and the walk."""
    start, minimum = water
    whole = Spring(start, distances(minimum))
    _, _, states = whole_walk('geometric', whole, start, tmp_path, hess=False)
    path, n = states[5]
    return read_record(path), whole, n


def other(change):
    def apply(state):
        run = dict(state['run'])
        change(state, run)
        return dict(state, run=run)
    return apply


#: states whose points are not the resumed walk's
FOREIGN = {
    'none held': lambda state: {k: v for k, v in state.items() if k != 'run'},
    'other atoms': other(lambda s, r: r.update(atoms=['S', 'H', 'H'])),
    'more atoms': other(lambda s, r: r.update(
        coords=np.hstack([r['coords']] * 2))),
    'other coordinates': other(lambda s, r: r.update(coordsys='dlc')),
    'another end': other(lambda s, r: r.update(
        coords=r['coords'][:-1], energy=r['energy'][:-1],
        gradient=r['gradient'][:-1])),
    'another force': other(lambda s, r: r.update(
        gradient=r['gradient'] + 1e-9)),
}


@pytest.mark.parametrize('case', list(FOREIGN))
def test_points_of_another_walk_are_not_repeated(water, case, tmp_path):
    """The walk starts a new run at the last accepted geometry, as from a
    checkpoint written before the points were kept, and says so."""
    start, minimum = water
    state, whole, n = a_state(water, tmp_path)
    assert len(run_of_state(state, start, 'tric')) == n
    foreign = FOREIGN[case](state)
    assert run_of_state(foreign, start, 'tric') is None
    s = Spring(start, distances(minimum))
    mol, info = walk('geometric', s, start, tmp_path, hess=False,
                     resume=foreign)
    converged_at_minimum(mol, info, minimum, 0.0)
    assert info['resume']['geometric_restarted'] is True
    # its first step is the starting guess's, not the whole walk's
    assert not np.allclose(s.at[0], whole.at[n], atol=1e-6)


@pytest.mark.parametrize('off,repeats', [(0.1 * WALK_REPEAT_TOL_BOHR, True),
                                         (1e3 * WALK_REPEAT_TOL_BOHR, False)])
def test_a_run_geometric_does_not_take_again(water, off, repeats, tmp_path):
    """A held geometry that is not the one geomeTRIC asks for: within the
    round-off of another machine it is that one; further away the walk warns
    and starts a new run at the last accepted geometry."""
    start, minimum = water
    state, whole, n = a_state(water, tmp_path)
    state['run']['coords'][2, 0] += off
    s = Spring(start, distances(minimum))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        mol, info = walks.optimize_geometric(
            s, start, verbose=False, nudge=0, resume=state,
            conv={'opt_grad_max': 1e-6, 'grad_rms': 1e-6, 'step_max': 1e-5,
                  'step_rms': 1e-5}, workdir=str(tmp_path))
    converged_at_minimum(mol, info, minimum, 0.0)
    warned = [w for w in caught if w.category is WalkNotRepeated]
    assert bool(warned) is not repeats
    assert info['resume']['geometric_restarted'] is not repeats
    if repeats:
        assert np.abs(s.at[0] - whole.at[n]).max() < 10 * off


def test_a_walk_resumed_with_looser_thresholds_evaluates(water, tmp_path):
    """geomeTRIC calls the held points converged: no minimum is returned that
    the restored surface was not evaluated near."""
    start, minimum = water
    whole = Spring(start, distances(minimum))
    _, _, states = whole_walk('geometric', whole, start, tmp_path, hess=False)
    state = read_record(states[-1][0])
    s = Spring(start, distances(minimum))
    with pytest.warns(WalkNotRepeated):
        _, info = walks.optimize_geometric(
            s, start, verbose=False, nudge=0, resume=state,
            conv={'opt_grad_max': 1.0, 'grad_rms': 1.0, 'step_max': 1.0,
                  'step_rms': 1.0}, workdir=str(tmp_path))
    assert s.at and info['resume']['geometric_restarted'] is True


@pytest.mark.parametrize('call', [1, 2])
def test_a_numerical_failure_on_the_held_points_starts_a_new_run(
        water, call, tmp_path, monkeypatch):
    """The run got past them before: the walk goes on, with a warning."""
    start, minimum = water
    state, _, _ = a_state(water, tmp_path)
    calls, held_point = [], walks.held_point

    def failing(points, coords):
        calls.append(coords)
        if len(calls) == call:
            raise np.linalg.LinAlgError('singular')
        return held_point(points, coords)
    monkeypatch.setattr(walks, 'held_point', failing)
    s = Spring(start, distances(minimum))
    with pytest.warns(WalkNotRepeated, match='singular'):
        mol, info = walks.optimize_geometric(
            s, start, verbose=False, nudge=0, resume=state,
            workdir=str(tmp_path))
    assert info['converged'] and s.at
    assert info['resume']['geometric_restarted'] is True


@pytest.mark.parametrize('hess', [False, True], ids=['guess', 'given'])
def test_a_hessian_that_cannot_be_read_off_is_not_called_carried(
        water, hess, tmp_path, monkeypatch):
    """The run is not repeated at a rebuild: the new one starts on the
    Hessian the last one started on, and the event and a warning say so."""
    start, minimum = water
    held_engine = walks.held_engine
    monkeypatch.setattr(walks, 'held_engine', lambda molecule, mol, points: (
        held_engine(molecule, mol, [(x + 1e-3, e, g) for x, e, g in points])))
    s, flags = seam(water), []
    with collecting(flags):
        mol, info = walk('geometric', s, start, tmp_path, hess=hess)
    converged_at_minimum(mol, info, minimum, JUMP)
    event, = info['convention_refreezes']
    assert event['trust_carried'] is True
    assert event['hessian_carried'] is False
    assert [f['flag'] for f in flags
            if f['flag'].startswith('walk_')] == ['walk_steps_not_repeated']


def test_every_rank_repeats_the_run(water, tmp_path):
    """Two ranks, each with its own copy of the state."""
    start, minimum = water
    state, whole, n = a_state(water, tmp_path)

    def one_rank(comm):
        rank = comm.Get_rank()
        work = tmp_path / f'rank{rank}'
        work.mkdir()
        s = Spring(start, distances(minimum))
        mol, info = walk('geometric', s, start, work, hess=False,
                         resume=dict(state))
        return s.at, mol.atom_coords(), info['resume']
    for at, _, resumed in run_simulated(one_rank, 2):
        assert_the_same_from('geometric', at, whole.at, n)
        assert resumed['geometric_restarted'] is False
