"""A walk that follows its state by the anchor stays on the state it started
on through a crossing that step-to-step following passes onto another state.

`StateFollower.tracked_root` with `track='overlap'` matches each geometry
against the last committed one: a state that turns into another in small
steps keeps a large overlap at every step, and the walk ends on the other
state. With `track='anchor'` the overlap with the state chosen at the first
evaluation decides, and the step overlap is only logged.

The Casida step is planted, as in `test_root_following_refusal`: the roots are
rotations of two columns of one orthogonal matrix at one geometry, so each
overlap is a cosine and the test reads the decision, not a solver. Where the
anchor cannot tell two roots apart (within ROOT_ANCHOR_MARGIN_MIN), the step
overlap picks among them.
"""
import types

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import ROOT_ANCHOR_MARGIN_MIN
from src.Base.numerics.numerics import Numerics
from src.gradients.evaluation import GeometryCache
from src.gradients.gwbse.conventions import FrozenConventions
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.state_following import CasidaSolution
from tests.molecules import WATER_AT_ORIGIN

#: Roots solved at every step.
NROOTS = 3
#: The angle (degrees) the two lowest states turn into each other per step:
#: each step overlap is cos(STEP_DEGREES), far above every bar, and no step
#: lands on the 45-degree tie.
STEP_DEGREES = 18.0


@pytest.fixture(scope='module')
def mean_field():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    mf.kernel()
    return mol, mf


@pytest.fixture(scope='module')
def basis(mean_field):
    """An orthonormal basis of the pair space."""
    mol, _ = mean_field
    nocc = mol.nelectron // 2
    n_ov = nocc * (mol.nao - nocc)
    q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((n_ov, n_ov)))
    return q


def follower(mol, track):
    """A following chain with nothing built but what following reads."""
    chain = ExcitedStateChain.__new__(ExcitedStateChain)
    chain.settings = Numerics()
    chain.conventions = FrozenConventions()
    chain.track, chain.state, chain.nroots = track, 0, NROOTS
    chain.nocc = mol.nelectron // 2
    chain.followed = chain.anchor = None
    chain.evaluations, chain.selection_owner = GeometryCache(), object()
    chain.follow_log, chain.follow_coords = [], []
    chain.timer = None
    return chain


def turned(basis, degrees):
    """Three roots: the first two columns turned into each other by
    `degrees`, in energy order, and the third column."""
    a = np.radians(degrees)
    lower = np.cos(a) * basis[:, 0] + np.sin(a) * basis[:, 1]
    upper = -np.sin(a) * basis[:, 0] + np.cos(a) * basis[:, 1]
    return np.stack([lower, upper, basis[:, 2]], axis=1)


def step(chain, mol, mf, x):
    """One evaluation on the roots `x` (Y = 0, energies 0, 1, ...), then its
    commit: the matched state becomes what the next step is matched
    against."""
    shared = types.SimpleNamespace(mol=mol, mf=mf)
    solution = CasidaSolution(np.arange(x.shape[1], dtype=float), x,
                              np.zeros_like(x), {})
    root, _ = chain.follower.tracked_root(mol, mf, shared, solution)
    chain.followed = chain.evaluations.get(mol).followed[chain.selection_owner]
    return root


def walk(track, mean_field, basis, angles):
    mol, mf = mean_field
    chain = follower(mol, track)
    roots = [step(chain, mol, mf, turned(basis, a)) for a in angles]
    return chain, roots


#: The lower state turns into the upper one over five steps.
ANGLES = [k * STEP_DEGREES for k in range(6)]


def test_step_following_passes_onto_the_other_state(mean_field, basis):
    chain, roots = walk('overlap', mean_field, basis, ANGLES)
    # every step overlap is cos(18 deg): the lower root is followed throughout,
    # and at 90 deg the lower root IS the other state
    assert roots == [0] * len(ANGLES)
    assert chain.follow_log[-1]['anchor'] < 1e-10
    assert all('rule' not in s for s in chain.follow_log)


def test_the_anchor_keeps_the_state_it_started_on(mean_field, basis):
    chain, roots = walk('anchor', mean_field, basis, ANGLES)
    # past 45 deg the upper root holds more of the starting state
    assert roots == [0 if a < 45 else 1 for a in ANGLES]
    last = chain.follow_log[-1]
    assert last['rule'] == 'anchor'
    assert last['anchor'] == pytest.approx(1.0, abs=1e-10)
    assert last['weight'] == last['anchor']
    switched = [s for s in chain.follow_log[1:] if 'step_best' in s]
    # where the anchor overrides the step, the step's own best is logged
    assert [s['index'] for s in switched] == [1]
    assert switched[0]['step_best'] == 0


def test_a_small_anchor_margin_is_flagged(mean_field, basis):
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    step(chain, mol, mf, turned(basis, 0.0))
    near = 45.0 - np.degrees(ROOT_ANCHOR_MARGIN_MIN) / 4
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='started on'):
        step(chain, mol, mf, turned(basis, near))
    assert [f['flag'] for f in flags] == ['anchor_margin_small']
    assert chain.follow_log[-1]['mixed'] is True
    assert chain.follow_log[-1]['margin'] < ROOT_ANCHOR_MARGIN_MIN


def test_roots_the_anchor_cannot_tell_apart_are_told_by_the_step(
        mean_field, basis):
    """Around 45 degrees both roots hold the starting state about evenly:
    the walk stays on the branch it is on rather than alternating."""
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='started on'):
        chain, roots = walk('anchor', mean_field, basis, [0, 40, 50, 40, 50])
    # the anchor alone would take the upper root at 50 degrees
    assert roots == [0] * 5
    assert [s.get('anchor_best') for s in chain.follow_log[1:]] == \
        [None, 1, None, 1]
    assert all(s['mixed'] for s in chain.follow_log[1:])
    assert {f['flag'] for f in flags} == {'anchor_margin_small'}


def test_the_overlap_mode_logs_what_it_logged(mean_field, basis):
    chain, _ = walk('overlap', mean_field, basis, ANGLES[:2])
    assert set(chain.follow_log[-1]) == {'index', 'weight', 'margin',
                                         'anchor', 'omega', 'identity'}


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
