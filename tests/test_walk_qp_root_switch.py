"""A walk across a quasiparticle switch (`properties.optimize`).

Along a walk the root finder keeps the quasiparticle where it has passed
from the followed root to another one through an avoided crossing
(`Solvers.qp_equation.find_qp_root`, the named flag 'qp_root_switched').
The surface steps there, so the walk treats a trial geometry that switched
as a convention event: it pins the new branch (`pin_qp_switches`: followed
from there without a switch), evaluates its last accepted geometry on it,
and goes on on the same radius when the energy there moved by at most
REFREEZE_TOL_MEV, else starts a new ROUND (the walk's starting radius and
Hessian); `convention_refreezes` records the event with its switches.

The surface is a harmonic spring in the interatomic distances of water. Its
first O-H distance below the seam is the far side of the crossing, where the
quasiparticle has passed to the other branch: E there is the spring plus
`step` and the evaluation flags the switch, until the branch is pinned;
pinned, E is the spring plus `step` everywhere. The walk starts on the near
side and its minimum lies on the far one.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import HARTREE_TO_MEV, REFREEZE_TOL_MEV
from src.properties.optimize import optimize, optimize_geometric
from tests.test_geometric_step_failed_retry import DISPLACEMENT, distances

#: Bohr and Ha: the walks agree with the minimum within these
SAME_DISTANCE, SAME_ENERGY = 2e-3, 1e-6


class SwitchingSpring:
    """E = sum_ij (r_ij - r*_ij)^2 / 2 + `step` past the seam (or
    everywhere once pinned); an unpinned evaluation past the seam raises the
    named flag 'qp_root_switched'."""

    def __init__(self, mol, target, seam, step):
        self.mol0, self.target, self.seam, self.step = mol, target, seam, step
        self.pinned, self.pins = False, 0

    def identity(self):
        return None

    def far(self, mol):
        return distances(mol.atom_coords())[0] < self.seam

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        coords = mol.atom_coords()
        r = distances(coords)
        i, j = np.triu_indices(len(coords), 1)
        pull = ((r - self.target) / r)[:, None] * (coords[i] - coords[j])
        grad = np.zeros_like(coords)
        np.add.at(grad, i, pull)
        np.add.at(grad, j, -pull)
        e = 0.5 * float(((r - self.target) ** 2).sum())
        if self.pinned or self.far(mol):
            e += self.step
        if not self.pinned and self.far(mol):
            flag('qp_root_switched', f'quasiparticle 5 switched at {r[0]!r}',
                 RuntimeWarning)
        return grad, e, {}

    def total_energy(self, mol=None, mf=None):
        return self.total_gradient(mol)[1]

    def pin_qp_switches(self, mol):
        if self.pinned or not self.far(mol):
            return []
        self.pinned, self.pins = True, self.pins + 1
        return [{'orbital': 5, 'left_root': -0.40, 'left_z': 0.04,
                 'root': -0.39, 'z': 0.93, 'jump_meV': 272.1,
                 'surface': {'spin': 'singlet', 'state': 0, 'tda': True}}]

    def refreeze(self, mol, mf=None):
        raise AssertionError('a switch refreezes no convention')


@pytest.fixture
def water():
    """(start, minimum geometry): the start displaced from the minimum."""
    minimum = gto.M(atom='O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11',
                    unit='Bohr', basis='sto-3g', verbose=0)
    start = minimum.copy()
    start.set_geom_(minimum.atom_coords() + DISPLACEMENT, unit='Bohr')
    start.build(False, False)
    return start, minimum.atom_coords()


def surface(water, step_mev):
    start, minimum = water
    r_start = distances(start.atom_coords())[0]
    r_min = distances(minimum)[0]
    assert r_start > r_min                 # the walk crosses the seam
    return SwitchingSpring(start, distances(minimum), 0.5 * (r_start + r_min),
                           step_mev / HARTREE_TO_MEV)


def run(walker, s, start, tmp_path):
    warnings.simplefilter('ignore')
    if walker == 'cartesian':
        return optimize(s, start, verbose=False, nudge=0)
    pytest.importorskip('geometric')
    workdir = tmp_path / 'walk'
    workdir.mkdir(parents=True)
    return optimize_geometric(s, start, verbose=False, nudge=0,
                              workdir=str(workdir))


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_switch_above_the_tolerance_starts_a_round(water, walker, tmp_path):
    """A 30 meV step: one event, the branch pinned once, a second round,
    the minimum reached on the pinned branch."""
    s = surface(water, 10 * REFREEZE_TOL_MEV)
    mol, info = run(walker, s, water[0], tmp_path)
    assert info['converged'], info['status']
    assert s.pins == 1
    events = info['convention_refreezes']
    assert len(events) == 1 and info['rounds'] == 2
    ev = events[0]
    assert ev['status'].startswith('QPRootSwitched: ')
    assert ev['absorbed'] == [] and ev['round'] == 2
    assert ev['jump_meV'] == pytest.approx(10 * REFREEZE_TOL_MEV)
    assert ev['qp_switches'][0]['orbital'] == 5
    assert ev['qp_switches'][0]['left_z'] < 0.5 < ev['qp_switches'][0]['z']
    assert np.abs(distances(mol.atom_coords()) - distances(water[1])).max() \
        < SAME_DISTANCE
    assert abs(info['energy'] - s.step) < SAME_ENERGY


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_switch_within_the_tolerance_keeps_the_round(water, walker,
                                                       tmp_path):
    """A step below REFREEZE_TOL_MEV: the event is recorded, no new round."""
    s = surface(water, 0.1 * REFREEZE_TOL_MEV)
    mol, info = run(walker, s, water[0], tmp_path)
    assert info['converged'], info['status']
    events = info['convention_refreezes']
    assert len(events) == 1 and info['rounds'] == 1
    assert events[0]['round'] is None and events[0]['qp_switches']
    assert abs(info['energy'] - s.step) < SAME_ENERGY


def test_an_evaluation_outside_a_walk_raises_nothing(water):
    """Only a walk refuses a switched trial: the surface itself returns the
    energy on the quasiparticle, flagged."""
    s = surface(water, 30.0)
    far = water[0].copy()
    far.set_geom_(water[1], unit='Bohr')
    far.build(False, False)
    with pytest.warns(RuntimeWarning, match='switched'):
        _, e, _ = s.total_gradient(far)
    assert e == pytest.approx(s.step)
