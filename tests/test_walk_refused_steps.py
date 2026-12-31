"""How long the next step of a walk is after a step its frozen orbital groups
refused (`properties.optimize.refreeze_walk`), Cartesian walker and geomeTRIC.

A refused step is repeated at its length once, on conventions rebuilt at the
last accepted geometry; refused again before any step is accepted, it is
retried at WALK_STEP_SHRINK times the length. Two cases once cost a full
evaluation each and shortened nothing:

  - the refusal names only an edge of the explicit set that mixed with an
    orbital outside (`ConventionsLost.links`), and the surface was frozen at
    the last accepted geometry itself: the rebuild holds the groups that
    refused (`rebuild_repeats`). The step is shortened at once, nothing is
    rebuilt or evaluated again;
  - the rebuild moved the energy, which starts a new round: the count of
    refusals went back to zero, and the next refusal was answered with the
    full length again.

The surfaces are harmonic springs in the interatomic distances of water.
`EdgeSpring` refuses with the real conventions and answers `rebuild_repeats`
as a solvated surface does; `TiesTwice` refuses twice in a row as ties and
moves its energy at each rebuild. That a rebuild of a solvated GW-BSE surface
does hold the groups that refused is `test_solvated_rebuild_repeats`.

Run: python -m pytest -q tests/test_walk_refused_steps.py
"""
import types
import warnings

import numpy as np
import pytest
from pyscf import gto

import src.gradients.gwbse.conventions as conventions
from src.Base.geometry.body_frame import centred, kabsch_rotation
from src.Base.geometry.geometry import molecule_at
from src.Base.numerics.constants import (GEOMETRIC_START_TOL, HARTREE_TO_MEV,
                                         REFREEZE_TOL_MEV,
                                         WALK_CONVENTION_REFREEZES_MAX,
                                         WALK_ROUND_CARRY_MEV,
                                         WALK_STEP_SHRINK)
from src.Base.step_failed import StepFailed
from src.Base.utils.record_io import read_record, write_record
from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.solvated_surface import SolvatedSurface
from src.properties import optimize as walks
from src.properties.optimize import optimize, optimize_geometric
from tests.test_frozen_conventions import frozen, rotation
from tests.test_geometric_step_failed_retry import DISPLACEMENT, distances
from tests.test_walk_convention_budget import RefusesTwice

#: the explicit set, its edge and the orbital outside it mixes with
EXPLICIT, EDGE, OUTSIDE, MIX, NORB = (1, 2, 3, 5, 6, 7), 7, 8, 0.46, 10
#: of the length of the first step a surface refuses, what it still accepts:
#: the full length is refused again, WALK_STEP_SHRINK times it is not
REACH = 0.6
#: rebuilds of one walk: more than any case here needs, far fewer than a walk
#: makes that answers every refusal with one
REBUILDS_MAX = 10
#: Bohr and Ha: the walks end at the minimum within these
SAME_DISTANCE, SAME_ENERGY = 2e-3, 1e-6
#: meV: a new round that carries its radius, and one that starts afresh
CARRIED, AFRESH = 0.5 * WALK_ROUND_CARRY_MEV, 3.0 * WALK_ROUND_CARRY_MEV

WALKERS = pytest.mark.parametrize('walker', ['cartesian', 'geometric'])


def step_between(a, b):
    """Bohr: the length of the step from `a` to `b`, rigid motion taken out."""
    a, b = (np.asarray(x, float).reshape(-1, 3) for x in (a, b))
    return float(np.linalg.norm(centred(b) @ kabsch_rotation(a, b).T
                                - centred(a)))


def spring_force(coords, target):
    """(dE/dR, E) of E = sum_ij (r_ij - r*_ij)^2 / 2."""
    r = distances(coords)
    i, j = np.triu_indices(len(coords), 1)
    pull = ((r - target) / r)[:, None] * (coords[i] - coords[j])
    grad = np.zeros_like(coords)
    np.add.at(grad, i, pull)
    np.add.at(grad, j, -pull)
    return grad, 0.5 * float(((r - target) ** 2).sum())


class EdgeSpring:
    """The spring whose explicit orbital EDGE mixes with OUTSIDE at the
    geometry the walk reaches after `accepts` steps: a step from there longer
    than REACH times the first one tried on this surface is refused, naming
    the edge link alone. Each rebuild lifts the energy by `lift` (Ha). `seen`,
    one for a walk and its rebuilds: the accepted steps, the lengths of the
    steps refused and passed at that geometry, the rebuilds and the
    evaluations at each surface's own geometry. A walk that rebuilds without
    end fails at REBUILDS_MAX."""

    #: the share of the first step tried that a surface still accepts
    share = REACH

    def __init__(self, mol, target, accepts, lift=0.0, generation=0,
                 seen=None):
        self.mol0, self.target, self.accepts = mol, target, accepts
        self.lift, self.generation = lift, generation
        self.seen = seen if seen is not None else dict(
            steps=0, refused=[], passed=[], rebuilds=0, at_own=0)
        self.reach = None
        self.conv = frozen(explicit=EXPLICIT, norb=NORB)
        self.conv.key_mol = mol
        # a solvated surface answers for the chain of its model
        chain = types.SimpleNamespace(
            mol0=mol, conventions=self.conv, qp_beyond_reach='outside',
            residue_route='sop', qp_low_weight_outside=False, qp_select=None)
        chain.rebuild_repeats = types.MethodType(
            ExcitedStateChain.rebuild_repeats, chain)
        self._surface_key = chain

    rebuild_repeats = SolvatedSurface.rebuild_repeats

    def identity(self):
        return None

    @staticmethod
    def _mf():
        return types.SimpleNamespace(mo_coeff=np.eye(NORB))

    def commit(self, mol):
        if step_between(self.conv.key_mol.atom_coords(),
                        mol.atom_coords()) > GEOMETRIC_START_TOL:
            self.seen['steps'] += 1
        self.mixing = 0.0
        self.conv.commit(mol, self._mf())

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        coords = np.asarray(mol.atom_coords(), float)
        step = step_between(self.conv.key_mol.atom_coords(), coords)
        if step_between(self.mol0.atom_coords(),
                        coords) <= GEOMETRIC_START_TOL:
            self.seen['at_own'] += 1
        self.mixing = 0.0
        if (step > GEOMETRIC_START_TOL
                and self.seen['steps'] == self.accepts):
            if self.reach is None:
                self.reach = self.share * step
            far = step > self.reach
            self.seen['refused' if far else 'passed'].append(step)
            self.mixing = MIX if far else 0.0
        self.conv.at(mol, self._mf())
        grad, e = spring_force(coords, self.target)
        return grad, e + self.generation * self.lift, {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def refreeze(self, mol, mf=None):
        self.seen['rebuilds'] += 1
        if self.seen['rebuilds'] > REBUILDS_MAX:
            pytest.fail(f'rebuilt {REBUILDS_MAX} times, refused every time')
        return type(self)(mol, self.target, self.accepts, self.lift,
                          self.generation + 1, self.seen)


@pytest.fixture
def water(monkeypatch):
    """(start, minimum coordinates); the overlap of two geometries rotates
    EDGE into OUTSIDE by what the spring in `current` set for the step."""
    minimum = gto.M(atom='O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11',
                    unit='Bohr', basis='sto-3g', verbose=0)
    start = minimum.copy()
    start.set_geom_(minimum.atom_coords() + 2.0 * DISPLACEMENT, unit='Bohr')
    start.build(False, False)
    current = {}
    evaluate = EdgeSpring.total_gradient

    def evaluated(self, mol=None, mf=None):
        current['surface'] = self
        return evaluate(self, mol, mf)
    monkeypatch.setattr(EdgeSpring, 'total_gradient', evaluated)
    monkeypatch.setattr(
        conventions, 'body_overlap',
        lambda *a: rotation(NORB, EDGE, OUTSIDE, current['surface'].mixing))
    return start, minimum.atom_coords()


def walk(walker, surface, start, tmp_path, **kw):
    warnings.simplefilter('ignore')
    if walker == 'cartesian':
        return optimize(surface, start, verbose=False, nudge=0, **kw)
    pytest.importorskip('geometric')
    work = tmp_path / f'walk{len(list(tmp_path.iterdir()))}'
    work.mkdir()
    return optimize_geometric(surface, start, verbose=False, nudge=0,
                              workdir=str(work), **kw)


def at_minimum(mol, info, minimum, lift=0.0):
    assert info['converged'], info['status']
    assert np.abs(distances(mol.atom_coords()) - distances(minimum)).max() \
        < SAME_DISTANCE
    assert abs(info['energy'] - lift) < SAME_ENERGY


def is_a_quarter(walker, short, long):
    """The Cartesian walker's step is its radius; geomeTRIC's stays within
    it, near it: shortened once, not twice."""
    if walker == 'cartesian':
        return short == pytest.approx(WALK_STEP_SHRINK * long, rel=0.05)
    return 0.5 < short / (WALK_STEP_SHRINK * long) < 1.2


def kept(paths, tmp_path):
    """A checkpoint callback that writes each state to a file of its own."""
    def checkpoint(state):
        path = tmp_path / f'state{len(paths)}.json'
        write_record(path, state)
        paths.append(path)
    return checkpoint


# ------------------------------------------- a rebuild that would repeat
@WALKERS
def test_a_refusal_where_the_surface_was_frozen_shortens_at_once(
        water, walker, tmp_path):
    start, minimum = water
    s = EdgeSpring(start, distances(minimum), accepts=0)
    mol, info = walk(walker, s, start, tmp_path)
    at_minimum(mol, info, minimum)
    seen = s.seen
    assert seen['rebuilds'] == 0 and info['convention_refreezes'] == []
    assert info['final_surface'] is s
    assert len(seen['refused']) == 1 and info['rejected'] >= 1
    assert is_a_quarter(walker, seen['passed'][0], seen['refused'][0])
    # neither the start nor the refused step was evaluated twice
    assert seen['at_own'] == 1
    # the link of a refusal that rebuilt nothing is not kept
    assert s.conv.absorbed_links is None


class RefusesEveryLength(EdgeSpring):
    share = 0.0


@WALKERS
def test_a_step_refused_at_every_length_ends_the_walk(water, walker,
                                                      tmp_path):
    """The walk gives up at its smallest radius, on the surface it stood on,
    and says so; it does not go on rebuilding."""
    start, minimum = water
    s = RefusesEveryLength(start, distances(minimum), accepts=0)
    _, info = walk(walker, s, start, tmp_path)
    assert not info['converged']
    assert 'trust radius collapsed' in info['status']
    assert s.seen['rebuilds'] == 0 and info['final_surface'] is s


@pytest.mark.parametrize('lift', [0.0, CARRIED, AFRESH])
@WALKERS
def test_a_walk_that_moved_on_rebuilds_once(water, walker, lift, tmp_path):
    """Refused after an accepted step: the surface was frozen elsewhere and is
    rebuilt, the step is repeated and refused, and now the surface was frozen
    here: a shorter step, no second rebuild, whether or not the first one
    moved the energy (above WALK_ROUND_CARRY_MEV the round starts on the
    walk's starting radius)."""
    start, minimum = water
    lift /= HARTREE_TO_MEV
    s = EdgeSpring(start, distances(minimum), accepts=1, lift=lift)
    mol, info = walk(walker, s, start, tmp_path)
    at_minimum(mol, info, minimum, lift)
    seen = s.seen
    assert seen['rebuilds'] == 1 and len(info['convention_refreezes']) == 1
    assert info['rounds'] == (2 if lift else 1)
    assert len(seen['refused']) == 2
    assert is_a_quarter(walker, seen['passed'][0], seen['refused'][1])


@WALKERS
def test_a_resumed_walk_shortens_where_it_was_refused(water, walker,
                                                      tmp_path):
    """Stopped right after the rebuild: the checkpoint holds one refusal, the
    walk taken up again repeats the step once, and shortens it as the walk
    never stopped."""
    start, minimum = water
    paths = []
    s = EdgeSpring(start, distances(minimum), accepts=1)
    _, whole = walk(walker, s, start, tmp_path,
                    checkpoint=kept(paths, tmp_path))
    state = next(st for st in map(read_record, paths)
                 if st['convention_refreezes'])
    assert state['refrozen_here'] == 1
    here = molecule_at(start, state['coords'])
    again = EdgeSpring(here, distances(minimum), accepts=1, generation=1,
                       seen=dict(steps=1, refused=[], passed=[], rebuilds=0,
                                 at_own=0))
    mol, info = walk(walker, again, start, tmp_path, resume=state)
    at_minimum(mol, info, minimum)
    assert again.seen['rebuilds'] == 0
    assert again.seen['refused'] == pytest.approx(s.seen['refused'][1:],
                                                  rel=1e-6)
    assert again.seen['passed'][0] == pytest.approx(s.seen['passed'][0],
                                                    rel=1e-6)


class FreezesWhereEvaluated(EdgeSpring):
    """The spring as a solvated surface is rebuilt: `refreeze` freezes at the
    next geometry evaluated, whatever geometry it is given, and nothing is
    refused from there."""

    fresh = False

    def total_gradient(self, mol=None, mf=None):
        if self.fresh:
            self.__init__(mol, self.target, -1, seen=self.seen)
            self.fresh = False
        return super().total_gradient(mol, mf)

    def refreeze(self, mol, mf=None):
        self.seen['rebuilds'] += 1
        out = FreezesWhereEvaluated(mol, self.target, -1, seen=self.seen)
        out.fresh = True
        return out


@WALKERS
def test_a_refusal_at_the_start_is_rebuilt(water, walker, tmp_path):
    """A surface frozen elsewhere refuses the walk's first evaluation: its
    rebuild freezes at the start, so it is made, though the surface was frozen
    at the keys the event is recorded at."""
    start, minimum = water
    keys = molecule_at(start, minimum)
    s = FreezesWhereEvaluated(keys, distances(minimum), accepts=0)
    mol, info = walk(walker, s, start, tmp_path)
    at_minimum(mol, info, minimum)
    assert len(s.seen['refused']) == 1 and s.seen['rebuilds'] == 1
    event, = info['convention_refreezes']
    assert event['cycle'] == 0 and event['e_before'] is None


# --------------------------------------- a rebuild that moves the energy
class TiesTwice(RefusesTwice):
    """`RefusesTwice` whose k-th rebuild moves the energy by `jumps[k]`
    (meV); `lengths` (Bohr), one list for every generation: the steps
    refused."""

    def __init__(self, mol, target, jumps, generation=0, lengths=None):
        super().__init__(mol, target, generation)
        self.jumps = jumps
        self.lift = sum(jumps[:generation]) / HARTREE_TO_MEV
        self.lengths = [] if lengths is None else lengths

    def total_gradient(self, mol=None, mf=None):
        try:
            return super().total_gradient(mol, mf)
        except ConventionsLost:
            self.lengths.append(step_between(self.mol0.atom_coords(),
                                             mol.atom_coords()))
            raise

    def refreeze(self, mol, mf=None):
        return TiesTwice(mol, self.target, self.jumps, self.generation + 1,
                         self.lengths)


JUMPS = [(CARRIED, 0.0), (CARRIED, CARRIED), (AFRESH, 0.0), (AFRESH, AFRESH)]


@pytest.mark.parametrize('jumps', JUMPS)
@WALKERS
def test_the_count_of_refusals_outlives_a_jump(water, walker, jumps,
                                               tmp_path):
    """Two refusals at one geometry, the first rebuild moving the energy: the
    second is answered with a shorter step, in the same walk and in one
    stopped between the two."""
    assert REFREEZE_TOL_MEV < CARRIED < WALK_ROUND_CARRY_MEV < AFRESH
    assert 1 + len(jumps) < WALK_CONVENTION_REFREEZES_MAX
    start, minimum = water
    target, lift = distances(minimum), sum(jumps) / HARTREE_TO_MEV
    paths = []
    s = TiesTwice(start, target, jumps)
    mol, info = walk(walker, s, start, tmp_path,
                     checkpoint=kept(paths, tmp_path))
    at_minimum(mol, info, minimum, lift)
    first, second = info['convention_refreezes']
    assert first['round'] == 2 and info['rounds'] == 1 + np.count_nonzero(jumps)
    assert len(s.lengths) == 2
    assert second['trust'] == pytest.approx(WALK_STEP_SHRINK * s.lengths[1],
                                            rel=1e-6)

    state = next(st for st in map(read_record, paths)
                 if len(st['convention_refreezes']) == 1)
    assert state['refrozen_here'] == 1 and state['rounds'] == 2
    resumed = TiesTwice(start, target, jumps, generation=1)
    mol, again = walk(walker, resumed, start, tmp_path, resume=state)
    at_minimum(mol, again, minimum, lift)
    assert again['convention_refreezes'][1]['trust'] == pytest.approx(
        second['trust'], rel=1e-6)


# ------------------------------------------------- what a chain answers
def chain(**kw):
    at = np.zeros((2, 3))
    held = types.SimpleNamespace(absorbed=kw.pop('absorbed', ()),
                                 qp_every=kw.pop('qp_every', None),
                                 qp_as_named=kw.pop('qp_as_named', None))
    out = types.SimpleNamespace(
        mol0=types.SimpleNamespace(atom_coords=lambda: at), conventions=held,
        **{'qp_beyond_reach': 'outside', 'residue_route': 'sop',
           'qp_low_weight_outside': False, 'qp_select': None, **kw})
    return out


def shifted(by):
    return types.SimpleNamespace(atom_coords=lambda: np.full((2, 3), by))


@pytest.mark.parametrize('settings, repeats, repeats_unknown', [
    # a named set, no group absorbed: nothing sends the edge out
    ({}, True, True),
    # a link beside an absorbed group reaches the cut of the pole condition
    ({'absorbed': ((5, 6),)}, False, False),
    # ... which another setting does not make
    ({'absorbed': ((5, 6),), 'qp_beyond_reach': 'explicit'}, True, True),
    ({'absorbed': ((5, 6),), 'residue_route': 'explicit'}, True, True),
    ({'absorbed': ((5, 6),), 'qp_every': True}, True, True),
    # ... or not for a set declared by name on a continued self-energy
    ({'absorbed': ((5, 6),), 'qp_as_named': True}, True, True),
    # an admitted set: the low-weight cut, where the rebuild is told
    ({'qp_low_weight_outside': True}, False, True),
    ({'qp_low_weight_outside': True, 'qp_select': 'adaptive'}, True, True),
])
def test_what_a_chain_answers(settings, repeats, repeats_unknown):
    c = chain(**settings)
    ask = ExcitedStateChain.rebuild_repeats
    assert ask(c, shifted(0.0)) is repeats
    assert ask(c, shifted(0.1 * GEOMETRIC_START_TOL)) is repeats
    assert ask(c, shifted(0.0), recovers=False) is repeats_unknown
    # frozen elsewhere: the rebuild decides afresh
    assert ask(c, shifted(10 * GEOMETRIC_START_TOL)) is False


def test_which_refusals_ask():
    """An orbital to take into a group changes the groups wherever the surface
    was frozen; a surface that cannot answer is rebuilt; another failure is
    not asked about."""
    def lost(mixing, links, conventions=object()):
        return ConventionsLost('planted', mixing=mixing, links=links,
                               conventions=conventions)
    asked = types.SimpleNamespace(rebuild_repeats=lambda mol: True)
    link = [((EDGE,), (OUTSIDE,))]
    assert walks.rebuild_repeats(asked, None, lost((), link)) is True
    assert not walks.rebuild_repeats(asked, None,
                                     lost([((5, 6), (7,))], link))
    assert not walks.rebuild_repeats(asked, None, lost((), ()))
    assert not walks.rebuild_repeats(asked, None, lost((), link, None))
    assert not walks.rebuild_repeats(asked, None, StepFailed('another'))
    assert not walks.rebuild_repeats(types.SimpleNamespace(), None,
                                     lost((), link))
