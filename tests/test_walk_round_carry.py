"""A new round of a walk carries the Hessian and radius the walk has built
when the rebuilt surface moved the energy within WALK_ROUND_CARRY_MEV, and
starts afresh above it, or when the first step on the carried round is
rejected (`properties.optimize`, `walk_round_carry`).

WHAT BREAKS IF THIS FAILS. A refreeze round that throws the BFGS Hessian away
makes the walk learn the curvature of a surface whose curvature barely moved
again, a step an hour on a large solvated emitter; one that keeps a Hessian
the new surface does not share takes a step the surface refuses, or a
resumed walk decides differently from the uninterrupted one.

The surface is a harmonic spring of unequal stiffness in the three distances
of water (so the starting Hessian is wrong and the walk has to learn it),
with a seam near its minimum: the walk crosses it late, the quasiparticle
switch is pinned (`pin_qp_switches`), and the pinned surface is the spring
plus `step`; the refusing toy raises `StepFailed` at the first trial step
after the pin, once. Both walkers are tested: the Cartesian one carries its
Hessian and radius, geomeTRIC's carries its radius and starts on the Hessian
learned from the accepted steps (BFGS on their secant pairs) where the walk
has a starting Hessian to learn from.

Every check ASSERTS: pytest discards a returned verdict.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

import src.properties.optimize as optimize_module
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (HARTREE_TO_MEV, REFREEZE_TOL_MEV,
                                         WALK_ROUND_CARRY_MEV)
from src.properties.optimize import StepFailed, optimize, optimize_geometric
from tests.test_geometric_step_failed_retry import DISPLACEMENT, distances

#: Bohr and Ha: two walks end at one minimum within these
SAME_DISTANCE, SAME_ENERGY = 2e-3, 1e-6
STIFFNESS = np.array([0.2, 1.0, 3.0])
#: how far the start is from the minimum, in the displacement the other walk
#: tests use, and where along it the seam lies (from the minimum)
SCALE, SEAM_FRACTION = 4.0, 0.1
TIGHT = {'opt_grad_max': 1e-6, 'grad_rms': 1e-6, 'step_max': 1e-5,
         'step_rms': 1e-5}


class SeamSpring:
    """E = sum_ij k_ij (r_ij - r*_ij)^2 / 2, plus `step` once the first
    distance is below the seam (flagged 'qp_root_switched' until pinned).
    `refuses`: once pinned, the second evaluation (the first trial after the
    rebuilt surface's at the last accepted geometry) raises `StepFailed`."""

    def __init__(self, mol, target, seam, step, refuses=False, pinned=False):
        self.mol0, self.target, self.seam = mol, target, seam
        self.step, self.refuses, self.pinned = step, refuses, pinned
        self.pins = 0
        # a surface pinned at its start is resumed: its first evaluation
        # after the pin is behind it
        self.since_pin = 1 if pinned else 0

    def identity(self):
        return None

    def far(self, mol):
        return distances(mol.atom_coords())[0] < self.seam

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        if self.pinned and self.refuses:
            self.since_pin += 1
            if self.since_pin == 2:
                raise StepFailed('the first trial after the pin is refused')
        coords = mol.atom_coords()
        r = distances(coords)
        i, j = np.triu_indices(len(coords), 1)
        d = r - self.target
        e = 0.5 * float((STIFFNESS * d ** 2).sum())
        if self.pinned or self.far(mol):
            e += self.step
        pull = ((STIFFNESS * d) / r)[:, None] * (coords[i] - coords[j])
        grad = np.zeros_like(coords)
        np.add.at(grad, i, pull)
        np.add.at(grad, j, -pull)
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
    """(start, minimum coordinates): the start well away from the minimum."""
    minimum = gto.M(atom='O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11',
                    unit='Bohr', basis='sto-3g', verbose=0)
    start = minimum.copy()
    start.set_geom_(minimum.atom_coords() + SCALE * DISPLACEMENT, unit='Bohr')
    start.build(False, False)
    return start, minimum.atom_coords()


def spring(water, step_mev, refuses=False, pinned=False):
    start, minimum = water
    r_start, r_min = distances(start.atom_coords())[0], distances(minimum)[0]
    assert r_start > r_min
    return SeamSpring(start, distances(minimum),
                      r_min + SEAM_FRACTION * (r_start - r_min),
                      step_mev / HARTREE_TO_MEV, refuses, pinned)


WALKERS = pytest.mark.parametrize('walker', ['cartesian', 'geometric'])


def walk(walker, s, start, tmp_path, hess=True, **kw):
    """The walker on `s`; geomeTRIC on a starting Hessian of 0.5 (the
    Cartesian one's own guess) unless `hess` is False."""
    warnings.simplefilter('ignore')
    if walker == 'cartesian':
        return optimize(s, start, verbose=False, nudge=0, conv=TIGHT, **kw)
    pytest.importorskip('geometric')
    work = tmp_path / f'walk{len(list(tmp_path.iterdir()))}'
    work.mkdir()
    return optimize_geometric(
        s, start, verbose=False, nudge=0, conv=TIGHT, workdir=str(work),
        hess_init=0.5 * np.eye(9) if hess else None, **kw)


def converged_at_minimum(mol, info, minimum, step_mev):
    assert info['converged'], info['status']
    assert np.abs(distances(mol.atom_coords()) - distances(minimum)).max() \
        < SAME_DISTANCE
    assert abs(info['energy'] - step_mev / HARTREE_TO_MEV) < SAME_ENERGY


def test_the_constant_lies_above_the_tolerance_and_below_a_state_change():
    assert 3 * REFREEZE_TOL_MEV < WALK_ROUND_CARRY_MEV < 100.0


@WALKERS
def test_a_small_jump_carries_and_saves_steps(water, walker, tmp_path,
                                              monkeypatch):
    """A 10 meV jump (above REFREEZE_TOL_MEV, within WALK_ROUND_CARRY_MEV):
    the round carries, the walk ends in fewer cycles than the same walk with
    the carry off, at the same minimum."""
    step = 10.0
    assert REFREEZE_TOL_MEV < step <= WALK_ROUND_CARRY_MEV
    mol, info = walk(walker, spring(water, step), water[0], tmp_path)
    converged_at_minimum(mol, info, water[1], step)
    event, = info['convention_refreezes']
    assert info['rounds'] == 2 and event['round'] == 2
    assert event['hessian_carried'] is True and event['trust_carried'] is True
    assert 'carry_reset' not in event
    monkeypatch.setattr(optimize_module, 'WALK_ROUND_CARRY_MEV', 0.0)
    mol0, info0 = walk(walker, spring(water, step), water[0], tmp_path)
    converged_at_minimum(mol0, info0, water[1], step)
    event0 = info0['convention_refreezes'][0]
    assert event0['hessian_carried'] is False
    assert event0['trust_carried'] is False
    print(f'{walker}: cycles carried {info["cycles"]}, reset {info0["cycles"]}')
    assert info['cycles'] < info0['cycles']
    # one geometry up to rigid motion, which geomeTRIC is free to make
    assert np.abs(distances(mol.atom_coords())
                  - distances(mol0.atom_coords())).max() < SAME_DISTANCE


def test_geometric_without_a_starting_hessian_carries_its_radius(water,
                                                                 tmp_path):
    """geomeTRIC's own guess is not ours to learn from: the radius carries,
    the Hessian cannot, and the event says which."""
    mol, info = walk('geometric', spring(water, 10.0), water[0], tmp_path,
                     hess=False)
    converged_at_minimum(mol, info, water[1], 10.0)
    event, = info['convention_refreezes']
    assert event['trust_carried'] is True
    assert event['hessian_carried'] is False


@WALKERS
def test_a_large_jump_starts_afresh(water, walker, tmp_path):
    step = 3 * WALK_ROUND_CARRY_MEV
    mol, info = walk(walker, spring(water, step), water[0], tmp_path)
    converged_at_minimum(mol, info, water[1], step)
    event, = info['convention_refreezes']
    assert event['round'] == 2 and event['hessian_carried'] is False
    assert event['trust_carried'] is False
    assert 'carry_reset' not in event


@WALKERS
def test_a_jump_within_the_tolerance_starts_no_round(water, walker, tmp_path):
    mol, info = walk(walker, spring(water, 0.1 * REFREEZE_TOL_MEV), water[0],
                     tmp_path)
    event, = info['convention_refreezes']
    assert info['rounds'] == 1 and event['round'] is None
    assert event['hessian_carried'] is None and event['trust_carried'] is None


@WALKERS
def test_a_rejected_first_step_after_a_carry_resets(water, walker, tmp_path):
    """The surface refuses the first trial step after the pin: the walk goes
    back to its starting Hessian, the event says so, and the walk converges
    at the minimum all the same."""
    step = 10.0
    states = []
    mol, info = walk(walker, spring(water, step, refuses=True), water[0],
                     tmp_path, checkpoint=states.append)
    converged_at_minimum(mol, info, water[1], step)
    event = info['convention_refreezes'][0]
    assert event['round'] == 2
    assert event['hessian_carried'] is False
    assert event['trust_carried'] is False
    assert 'was rejected' in event['carry_reset']
    # the carry was taken up (probation in the checkpoint after the event),
    # and dropped by the end of the walk
    assert any(st['carry_probation'] for st in states)
    assert not states[-1]['carry_probation']


@WALKERS
def test_a_resumed_walk_decides_as_the_uninterrupted_one(water, walker,
                                                         tmp_path):
    """Resumed from the checkpoint written at the start of a carried round
    (probation on), the walk ends as the uninterrupted one did: the same
    rounds and events, the same minimum (Cartesian: the same cycles too;
    geomeTRIC's run is a new one); likewise for the refusing toy, where the
    resumed walk resets exactly as the uninterrupted one."""
    for refuses in (False, True):
        step = 10.0
        states = []
        mol_ref, info_ref = walk(
            walker, spring(water, step, refuses), water[0], tmp_path,
            checkpoint=lambda st: states.append(dict(
                st, convention_refreezes=[
                    dict(e) for e in st['convention_refreezes']])))
        state = next(st for st in states if st['carry_probation'])
        assert state['rounds'] == 2
        mol, info = walk(walker, spring(water, step, refuses, pinned=True),
                         water[0], tmp_path, resume=state)
        converged_at_minimum(mol, info, water[1], step)
        if walker == 'cartesian':
            assert info['cycles'] == info_ref['cycles']
        for done in (info, info_ref):
            assert ('carry_reset' in done['convention_refreezes'][0]) \
                == refuses
        assert info['rounds'] == info_ref['rounds'] == 2
        assert [e['hessian_carried'] for e in info['convention_refreezes']] \
            == [e['hessian_carried'] for e in info_ref['convention_refreezes']]
        assert np.abs(distances(mol.atom_coords())
                      - distances(mol_ref.atom_coords())).max() < SAME_DISTANCE
        assert abs(info['energy'] - info_ref['energy']) < SAME_ENERGY
