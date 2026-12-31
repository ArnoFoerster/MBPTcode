"""The budget of convention refreezes of a walk (`properties.optimize`,
`refreeze_walk`).

A refreeze that grows a set which only grows along a walk (orbitals absorbed
into a group, as switched pairs at a tie are, or a quasiparticle newly
pinned) and that moves the energy at the last accepted geometry within
REFREEZE_TOL_MEV is free: it does not count against
WALK_CONVENTION_REFREEZES_MAX. Symmetric molecules in diffuse bases meet one
tie after another along a walk (each degenerate pair split by the start
nudge rotates through 50/50 somewhere), and a budget that counted them ended
such walks in a collapsed trust radius, a tie refusing at every radius.

The surface is a harmonic spring in the interatomic distances of water. Each
surface accepts the first trial geometry it sees away from its own and
refuses the second, a fixed number of surfaces in a row; its refreeze is the
next surface, lifted by a given energy:

  - five ties in a row, each lift within REFREEZE_TOL_MEV, are five free
    refreezes and the walk converges, past a budget of three (both walkers);
  - refusals that grow nothing (a pole model refitted, which counts) past
    the budget are ordinary rejected steps; refusing at every radius, they
    collapse the trust radius, and the status says the budget was used;
  - a tie whose lift is past REFREEZE_TOL_MEV counts, starts a round, and
    rounds that keep jumping still end the walk as before;
  - a walk stopped between two refreezes at one accepted geometry and resumed
    shrinks its trust radius at the second one, as the uninterrupted walk.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

import src.properties.optimize as optimize_module
from src.Base.numerics.constants import (HARTREE_TO_MEV, REFREEZE_TOL_MEV,
                                         WALK_STEP_SHRINK)
from src.Base.utils.record_io import read_record, write_record
from src.Base.step_failed import QuasiparticleModelLost
from src.gradients.gwbse.conventions import ConventionsLost
from src.properties.optimize import optimize, optimize_geometric
from tests.test_geometric_step_failed_retry import DISPLACEMENT, distances

#: Bohr and Ha: the walks agree with the minimum within these
SAME_DISTANCE, SAME_ENERGY = 2e-3, 1e-6
#: meV: a lift within REFREEZE_TOL_MEV, and one past it
SMALL, LARGE = 0.2 * REFREEZE_TOL_MEV, 10.0 * REFREEZE_TOL_MEV


class Absorbing:
    """The conventions a tie refuses with: absorbing always grows."""

    def __init__(self):
        self.absorbed = ()

    def absorb(self, mixing, links=()):
        self.absorbed = tuple(self.absorbed) + tuple(
            tuple(u) + tuple(q) for u, q in mixing)
        return True


class RefusingSpring:
    """E = sum_ij (r_ij - r*_ij)^2 / 2 + lift. The `generation`-th surface
    refuses the second geometry it sees away from its own while
    `generation` < `refusals`; `kind` 'tie' refuses as a switched pair at a
    tie, 'model' as a pole model lost; its refreeze is the next generation,
    lifted by `lift_mev`."""

    def __init__(self, mol, target, refusals, kind, lift_mev,
                 generation=0, lift=0.0):
        self.mol0, self.target = mol, target
        self.refusals, self.kind, self.lift_mev = refusals, kind, lift_mev
        self.generation, self.lift = generation, lift
        self.seen = []
        self.refused = 0

    def identity(self):
        return None

    def commit(self, mol):
        pass

    def _refuse(self):
        self.refused += 1
        if self.kind == 'tie':
            raise ConventionsLost(
                'switched pairs at a tie join a group: slots 7 and 8',
                mixing=[((7 + 2 * self.generation,),
                         (8 + 2 * self.generation,))],
                conventions=Absorbing(), ties=[(7, 8)])
        raise QuasiparticleModelLost('the pole model lost quasiparticle 7')

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        coords = np.asarray(mol.atom_coords())
        if not np.allclose(coords, self.mol0.atom_coords(), rtol=0,
                           atol=1e-10):
            if not any(np.allclose(coords, c, rtol=0, atol=1e-10)
                       for c in self.seen):
                self.seen.append(coords.copy())
            if (self.generation < self.refusals and len(self.seen) >= 2
                    and not np.allclose(coords, self.seen[0], rtol=0,
                                        atol=1e-10)):
                self._refuse()
        r = distances(coords)
        i, j = np.triu_indices(len(coords), 1)
        pull = ((r - self.target) / r)[:, None] * (coords[i] - coords[j])
        grad = np.zeros_like(coords)
        np.add.at(grad, i, pull)
        np.add.at(grad, j, -pull)
        return grad, 0.5 * float(((r - self.target) ** 2).sum()) + self.lift, {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def refreeze(self, mol, mf=None):
        return RefusingSpring(mol, self.target, self.refusals, self.kind,
                              self.lift_mev, self.generation + 1,
                              self.lift + self.lift_mev / HARTREE_TO_MEV)


@pytest.fixture
def water():
    minimum = gto.M(atom='O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11',
                    unit='Bohr', basis='sto-3g', verbose=0)
    start = minimum.copy()
    start.set_geom_(minimum.atom_coords() + DISPLACEMENT, unit='Bohr')
    start.build(False, False)
    return start, minimum.atom_coords()


def run(walker, surface, start, tmp_path):
    warnings.simplefilter('ignore')
    if walker == 'cartesian':
        return optimize(surface, start, verbose=False, nudge=0)
    pytest.importorskip('geometric')
    workdir = tmp_path / 'walk'
    workdir.mkdir(parents=True, exist_ok=True)
    return optimize_geometric(surface, start, verbose=False, nudge=0,
                              workdir=str(workdir))


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_ties_within_the_tolerance_are_free_past_the_budget(
        water, walker, tmp_path, monkeypatch):
    monkeypatch.setattr(optimize_module, 'WALK_CONVENTION_REFREEZES_MAX', 3)
    start, minimum = water
    s = RefusingSpring(start, distances(minimum), 5, 'tie', SMALL)
    mol, info = run(walker, s, start, tmp_path)
    assert info['converged'], info['status']
    events = info['convention_refreezes']
    assert len(events) == 5
    assert all(e['refrozen'] and e['counted'] is False for e in events)
    assert all(e['round'] is None for e in events) and info['rounds'] == 1
    assert info['final_surface'].generation == 5
    assert np.abs(distances(mol.atom_coords())
                  - distances(minimum)).max() < SAME_DISTANCE
    assert abs(info['energy'] - 5 * SMALL / HARTREE_TO_MEV) < SAME_ENERGY


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_counted_refusals_past_the_budget_name_it_when_the_radius_collapses(
        water, walker, tmp_path, monkeypatch):
    monkeypatch.setattr(optimize_module, 'WALK_CONVENTION_REFREEZES_MAX', 2)
    start, minimum = water
    s = RefusingSpring(start, distances(minimum), 10 ** 6, 'model', 0.0)
    mol, info = run(walker, s, start, tmp_path)
    assert not info['converged']
    events = info['convention_refreezes']
    assert len(events) == 2 and all(e['counted'] for e in events)
    assert info['status'].startswith('trust radius collapsed')
    assert ('counted convention refreezes used '
            'WALK_CONVENTION_REFREEZES_MAX = 2') in info['status']


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_tie_past_the_tolerance_counts_and_starts_a_round(
        water, walker, tmp_path, monkeypatch):
    monkeypatch.setattr(optimize_module, 'WALK_CONVENTION_REFREEZES_MAX', 2)
    start, minimum = water
    s = RefusingSpring(start, distances(minimum), 3, 'tie', LARGE)
    mol, info = run(walker, s, start, tmp_path)
    assert not info['converged']
    assert info['status'].startswith('convention refreeze failed: the rounds ')
    events = info['convention_refreezes']
    assert events[0]['counted'] and events[0]['round'] == 2
    assert events[-1]['failed'].startswith('RefreezeRoundsExhausted: ')


class RefusesTwice(RefusingSpring):
    """The spring whose first two generations refuse every geometry but their
    own, as ties; the third walks to the minimum. No energy lift."""

    def __init__(self, mol, target, generation=0):
        super().__init__(mol, target, 0, 'tie', 0.0, generation)

    def total_gradient(self, mol=None, mf=None):
        at = self.mol0 if mol is None else mol
        if self.generation < 2 and not np.allclose(
                at.atom_coords(), self.mol0.atom_coords(), rtol=0,
                atol=1e-10):
            self._refuse()
        return super().total_gradient(mol, mf)

    def refreeze(self, mol, mf=None):
        return RefusesTwice(mol, self.target, self.generation + 1)


@pytest.mark.filterwarnings('ignore')
def test_a_walk_resumed_between_two_refreezes_keeps_the_shrunk_radius(
        water, tmp_path):
    start, minimum = water
    target = distances(minimum)
    paths = []

    def checkpoint(state):
        path = tmp_path / f'{len(paths)}.json'
        write_record(path, state)
        paths.append(path)

    _, whole = optimize(RefusesTwice(start, target), start, verbose=False,
                        nudge=0, checkpoint=checkpoint)
    assert whole['converged'], whole['status']
    first, second = [e['trust'] for e in whole['convention_refreezes']]
    assert second == WALK_STEP_SHRINK * first

    # stopped right after the first refreeze's checkpoint; the spring writes
    # no record, so the relaunch hands over the surface of that refreeze
    state = next(s for s in map(read_record, paths)
                 if len(s['convention_refreezes']) == 1)
    _, again = optimize(RefusesTwice(start, target, generation=1), start,
                        verbose=False, nudge=0, resume=state)

    assert again['converged'], again['status']
    assert [e['trust'] for e in again['convention_refreezes']] == [
        first, second]
    assert [h['trust'] for h in again['history']] == [
        h['trust'] for h in whole['history']]


def test_events_recorded_before_the_rule_count():
    assert optimize_module.counted_refreezes(
        [{'cycle': 1}, {'cycle': 2, 'counted': False}, {'counted': True}]) == 2
