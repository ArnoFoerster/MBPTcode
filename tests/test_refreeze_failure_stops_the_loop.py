"""The refreeze loop stops as an SCF that does not converge, and resumes at
its next pass.

WHAT BREAKS IF THIS FAILS. The refreeze loop walks on frozen conventions,
rebuilds them at the minimum, measures the drift there and walks again while
the drift is above REFREEZE_TOL_MEV, at most REFREEZE_MAX_PASSES times. A
rebuild that raised at the minimum (conventions that cannot be matched
there, a root lost there) left `relax` with the exception: every rank
aborted, the minimum of the converged walk was never stored, and a relaunch
walked the same surface again to fail the same way. Now:

- a pass that raises one of REBUILD_FAILURES ends the loop not converged:
  the minimum of the pass before is returned with its record, `refreeze`
  'not converged', `refreeze_failed` naming the pass and the exception, and
  the flag 'refreeze_not_converged' warned about (RefreezeNotConverged);
  anything else (a defect, or a refused input) still leaves the walk;
- every minimum is checkpointed before the rebuild that follows it
  (`minimum_state`, `rebuild` True), and a resume from that state starts the
  next pass at the minimum, evaluating nothing of the walk before;
- a state inside a pass keeps the surface of the minimum before it
  (`minimum_surface`), so a resumed pass that fails returns that minimum on
  its own surface; it used to return it on the rebuilt one;
- under scheme B `Run.walk` hands such a state to the walk instead of
  starting a new walk from its geometry.

A first walk whose start fails to evaluate is still a reported status.
The failure tests expect the status, not the toy's exception, and the resume
tests expect a state with `rebuild`.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto

from src.Base.geometry.point_group import PointGroupNotHeld
from src.Base.step_failed import StepFailed
from src.SingleReference.GW.qp_states import CurveCrossesGap
from src.SingleReference.GW.real_screening import ResidueRefused
from src.gradients.solvated_surface import SolvatedSurface
from src.photophysics import stages
from src.photophysics.records import shown, walk_fields
from src.properties.excitations import WalkNotRelaxed, relaxation_flags
from src.properties.optimize import HAVE_GEOMETRIC, RefreezeNotConverged, relax

#: Ha/Bohr^2 and Bohr: the toy bond's stiffness and minimum, and how far
#: each rebuild moves the minimum (a drift of k MOVE^2 / 2 = 0.54 meV).
STIFFNESS = 0.4
R_E = 2.2
MOVE = 0.01
#: The message the broken rebuild raises with, to find it again.
MESSAGE = 'the frozen conventions cannot be matched at this geometry'

ENGINES = pytest.mark.parametrize('engine', ['cartesian', 'geometric'])


class LostRoot(StepFailed):
    """Stands in for a root lost at the rebuilt surface's first evaluation."""


class HarmonicBond:
    """E = k (r - r_e)^2 / 2 in the bond length; each `refreeze` moves r_e
    out by MOVE, and raises `breaks` (an exception class) on rebuilds from
    `breaks_from` on; `broken` raises it on every evaluation. `calls` counts
    the evaluations of every surface the toy built, by rebuild."""

    def __init__(self, mol, r_e=R_E, breaks=None, breaks_from=1, built=0,
                 calls=None, broken=False):
        self.mol0, self.r_e, self.breaks = mol, r_e, breaks
        self.breaks_from, self.built, self.broken = breaks_from, built, broken
        self.calls = [] if calls is None else calls

    def mean_field(self, mol=None, mf=None):
        return (self.mol0 if mol is None else mol), mf

    def total_gradient(self, mol=None, mf=None):
        if self.broken:
            raise LostRoot(MESSAGE)
        mol = self.mol0 if mol is None else mol
        self.calls.append(self.built)
        d = mol.atom_coords()[1] - mol.atom_coords()[0]
        r = float(np.linalg.norm(d))
        grad = np.zeros((mol.natm, 3))
        grad[1] = STIFFNESS * (r - self.r_e) * d / r
        grad[0] = -grad[1]
        return grad, 0.5 * STIFFNESS * (r - self.r_e) ** 2, {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def refreeze(self, mol):
        built = self.built + 1
        if self.breaks is not None and built >= self.breaks_from:
            raise self.breaks(MESSAGE)
        return type(self)(mol, self.r_e + MOVE, self.breaks, self.breaks_from,
                          built, self.calls)

    def label(self):
        return 'harmonic bond toy'

    def identity(self):
        return None


@pytest.fixture
def n2():
    return gto.M(atom='N 0 0 0; N 0 0 2.0', unit='Bohr', basis='sto-3g',
                 verbose=0)


def _relax(engine, surface, mol, **kw):
    if engine == 'geometric' and not HAVE_GEOMETRIC:
        pytest.skip('geomeTRIC is not installed')
    return relax(surface, mol, engine=engine, verbose=False, nudge=0,
                 refreeze=1, **kw)


def _bond(mol):
    return float(np.linalg.norm(mol.atom_coords()[1] - mol.atom_coords()[0]))


@ENGINES
@pytest.mark.parametrize('breaks', [np.linalg.LinAlgError, LostRoot,
                                    CurveCrossesGap, ResidueRefused])
def test_a_rebuild_that_raises_keeps_the_first_minimum(engine, breaks, n2):
    """The first pass's rebuild raises: the first walk's minimum comes back,
    not converged, the exception named in the record and the flag. The two
    refusals the minimum's geometry alone can bring on (an outside curve
    across the gap, a residue the backend cannot serve) count among them."""
    with pytest.warns(RefreezeNotConverged, match='pass 1 of the refreeze'):
        mol, info = _relax(engine, HarmonicBond(n2, breaks=breaks), n2)
    assert _bond(mol) == pytest.approx(R_E, abs=1e-3)
    assert info['converged'] and info['refreeze'] == 'not converged'
    assert info['refreeze_converged'] is False
    assert info['refreeze_failed'] == {
        'pass': 1, 'reason': f'{breaks.__name__}: {MESSAGE}'}
    assert info['refreeze_info'] == {
        'converged': False, 'status': f'{breaks.__name__}: {MESSAGE}'}
    assert info['refreeze_drift'] is None
    assert [f['flag'] for f in info['walk_flags']] == ['refreeze_not_converged']
    with pytest.warns(WalkNotRelaxed, match='pass 1 of the refreeze loop'):
        flags = relaxation_flags('t1', info)
    assert flags == {'refreeze_not_converged':
                     f'pass 1 failed: {breaks.__name__}: {MESSAGE}'}


@ENGINES
def test_a_later_pass_that_raises_keeps_the_minimum_before(engine, n2,
                                                           monkeypatch):
    """The second pass's rebuild raises: the first pass's minimum and drift
    stand, the record says pass 2, and its last walk is the pass that failed,
    not the converged walk of pass 1."""
    monkeypatch.setattr('src.properties.optimize.REFREEZE_TOL_MEV', 0.1)
    with pytest.warns(RefreezeNotConverged, match='minimum of pass 1 is kept'):
        mol, info = _relax(engine, HarmonicBond(n2, breaks=LostRoot,
                                                breaks_from=2), n2)
    assert _bond(mol) == pytest.approx(R_E + MOVE, abs=1e-3)
    assert info['refreeze_failed']['pass'] == 2
    assert [p['pass'] for p in info['refreeze_passes']] == [1]
    assert info['refreeze_drift_meV'] == info['refreeze_passes'][0]['drift_meV']
    assert info['converged'] is True
    last = walk_fields(info)['last_walk']
    assert last['converged'] is False
    assert last['status'] == f'LostRoot: {MESSAGE}'


def test_an_error_that_is_no_numerical_failure_leaves_the_walk(n2):
    """Only REBUILD_FAILURES stop the loop; a defect still raises."""
    with pytest.raises(KeyError):
        _relax('cartesian', HarmonicBond(n2, breaks=KeyError), n2)


@ENGINES
@pytest.mark.parametrize('refusal', [ValueError, PointGroupNotHeld])
def test_a_refusal_in_a_rebuild_leaves_the_walk(engine, refusal, n2):
    """A refused input (a ValueError, or the start's point group, read once
    before the walk) raised by a rebuild is no numerical outcome: it leaves
    the walk instead of a flagged minimum."""
    with pytest.raises(refusal, match=MESSAGE):
        _relax(engine, HarmonicBond(n2, breaks=refusal), n2)


@ENGINES
def test_a_first_walk_that_does_not_evaluate_is_reported(engine, n2):
    """A start that fails on the first surface stays a reported status."""
    _, info = _relax(engine, HarmonicBond(n2, broken=True), n2)
    assert info['converged'] is False
    assert info['status'] == f'LostRoot: {MESSAGE}'


@ENGINES
def test_the_minimum_is_stored_before_the_rebuild(engine, n2):
    """The state before the failing rebuild holds the first minimum, its
    energy and record, and the pass it starts."""
    states = []
    with pytest.warns(RefreezeNotConverged):
        mol, info = _relax(engine, HarmonicBond(n2, breaks=LostRoot), n2,
                           checkpoint=states.append)
    held = states[-1]
    assert held['rebuild'] and held['pass'] == 1
    assert np.array_equal(held['minimum'], mol.atom_coords())
    assert held['energy'] == held['first_walk']['energy'] == info['energy']


@ENGINES
def test_a_resume_at_a_stored_minimum_walks_only_the_next_pass(engine, n2):
    """A relaunch from the state between the passes reaches the minimum and
    drift of the uninterrupted loop, evaluating nothing of the first walk."""
    states = []
    want_mol, want = _relax(engine, HarmonicBond(n2), n2,
                            checkpoint=states.append)
    held = next(s for s in states if s.get('rebuild'))
    toy = HarmonicBond(n2)
    got_mol, got = _relax(engine, toy, n2, resume=held)
    assert 0 not in toy.calls
    assert got['resume'] == {'pass': 1, 'at_minimum': True,
                             'evaluations_reused': len(want['history'])}
    assert got_mol.atom_coords() == pytest.approx(want_mol.atom_coords(),
                                                  abs=1e-10)
    assert got['refreeze_drift'] == want['refreeze_drift']
    assert got['refreeze'] == want['refreeze'] == 'measured'


class RecordedBond(HarmonicBond):
    """The toy with a record it takes in itself, as a solvated surface does;
    with `lose_rebuilt` a surface it was rebuilt to raises on every
    evaluation."""
    lose_rebuilt = False

    def to_record(self):
        return {'class': f'{type(self).__module__}:{type(self).__qualname__}',
                'r_e': float(self.r_e), 'built': int(self.built)}

    def restore(self, record):
        self.r_e, self.built = record['r_e'], record['built']
        return self

    def unevaluated_twin(self):
        out = type(self)(self.mol0)
        out.lose_rebuilt = self.lose_rebuilt
        return out

    def total_gradient(self, mol=None, mf=None):
        if self.lose_rebuilt and self.built:
            raise LostRoot(MESSAGE)
        return super().total_gradient(mol, mf)


def _state_inside_pass_1(engine, mol):
    """The first state of the walk on the rebuilt surface."""
    states = []
    _relax(engine, RecordedBond(mol), mol, checkpoint=states.append)
    return next(s for s in states if s['pass'] == 1 and not s.get('rebuild'))


@ENGINES
def test_a_resumed_pass_that_fails_returns_the_minimum_on_its_surface(engine,
                                                                      n2):
    """A relaunch inside pass 1 whose walk does not converge returns the first
    minimum on the surface it is a minimum of (r_e = R_E), as in one launch;
    returned on the rebuilt one (R_E + MOVE) a force there would not vanish."""
    held = _state_inside_pass_1(engine, n2)
    toy = RecordedBond(n2)
    toy.lose_rebuilt = True
    with pytest.warns(RefreezeNotConverged, match='minimum of pass 0 is kept'):
        mol, info = _relax(engine, toy, n2, resume=held)
    assert np.array_equal(mol.atom_coords(), held['minimum'])
    assert info['refreeze_failed']['pass'] == 1
    assert info['final_surface'].r_e == R_E
    assert info['final_surface'].built == 0
    assert np.abs(info['final_surface'].total_gradient(mol)[0]).max() < 1e-3
    assert info['converged'] is True


@ENGINES
def test_a_resumed_pass_without_the_minimums_surface_is_not_converged(engine,
                                                                      n2):
    """A state written before states kept that surface: the minimum comes back
    on the rebuilt surface, and says that it is no minimum of it."""
    held = _state_inside_pass_1(engine, n2)
    held = {k: v for k, v in held.items()
            if k not in ('minimum_surface', 'minimum_identity')}
    toy = RecordedBond(n2)
    toy.lose_rebuilt = True
    with pytest.warns(RefreezeNotConverged, match='it is no minimum'):
        mol, info = _relax(engine, toy, n2, resume=held)
    assert np.array_equal(mol.atom_coords(), held['minimum'])
    assert info['final_surface'].built == 1
    assert info['converged'] is False
    assert info['refreeze_converged'] is False
    assert 'could not be restored' in info['status']
    assert [f['flag'] for f in info['walk_flags']] == ['refreeze_not_converged']


@pytest.mark.parametrize('history, stored', [([], False), ([{'e': -1.0}], True)])
def test_a_walk_whose_start_did_not_evaluate_is_not_stored(history, stored):
    """There is no walk to keep. Its closing log line has no residual to
    print."""
    assert shown(None, '.2e') == 'none'
    assert shown(3e-3, '.2e') == '3.00e-03'
    kept = []
    info = {'converged': False, 'history': history, 'status': 'LinAlgError'}
    run = SimpleNamespace(
        walk=lambda *a, **kw: ('mol', info, 0, 'surface'),
        flag_unrelaxed=lambda stage, info: None,
        write_walked=lambda *a: kept.append(a))
    out = stages.walked_minimum(run, 's1', 'surface', 'start', None)
    assert out == ('mol', info, 0, 'surface')
    assert bool(kept) is stored


def test_a_solvated_surface_gives_a_twin_with_state_models_of_its_own(n2):
    """`make_state` keeps the first model it built, so a copy that shared it
    stood on the other surface's chain at its second evaluation."""
    def make_state():
        first = []

        def build(mol, field):
            if not first:
                first.append(object())
            return first[0]
        return build

    def surface():
        return SolvatedSurface(n2, None, make_state(), rebuild=surface)
    walked = surface()
    twin = walked.unevaluated_twin()
    assert twin.make_state(n2, None) is not walked.make_state(n2, None)
    assert twin.flags is walked.flags and twin.loop_log is walked.loop_log
    assert twin.last is None
    assert SolvatedSurface(n2, None, make_state()).unevaluated_twin() is None


def test_a_resume_at_a_stored_minimum_that_fails_again_stops(n2):
    """The rebuild raises again on the relaunch: the stored minimum comes
    back flagged, nothing walked."""
    states = []
    with pytest.warns(RefreezeNotConverged):
        _relax('cartesian', HarmonicBond(n2, breaks=LostRoot), n2,
               checkpoint=states.append)
    toy = HarmonicBond(n2, breaks=LostRoot)
    with pytest.warns(RefreezeNotConverged, match='pass 1 of the refreeze'):
        mol, info = _relax('cartesian', toy, n2, resume=states[-1])
    assert toy.calls == []
    assert np.array_equal(mol.atom_coords(), states[-1]['minimum'])
    assert info['refreeze_failed']['pass'] == 1


def test_scheme_b_hands_a_stored_minimum_to_the_walk(n2, monkeypatch):
    """Under scheme B a recordless walk state starts a new walk from its
    geometry, but a state between two passes reaches the walk as it is."""
    seen = []

    def relax_(surface, mol, resume=None, nudge=None, **kw):
        seen.append((resume, nudge))
        return mol, {'history': []}
    monkeypatch.setattr(stages, 'relax', relax_)
    run = SimpleNamespace(
        declaration=SimpleNamespace(scheme_b=True, policies=SimpleNamespace(
            nudge_bohr=0.02, engine='cartesian', refreeze=True,
            hold_point_group=False)),
        molecule_at=lambda coords: n2, store=SimpleNamespace(root_rank=True))
    walk_state = {'pass': 1, 'coords': n2.atom_coords(), 'energy': 0.0,
                  'history': [], 'hessian': None, 'surface': None}
    between = dict(walk_state, rebuild=True, minimum=n2.atom_coords())
    for state in (walk_state, between):
        stages.Run.walk(run, HarmonicBond(n2), n2, resume=state)
    assert seen[0] == (None, 0.0)
    assert seen[1] == (between, 0.02)
