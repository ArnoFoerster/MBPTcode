"""A walk that follows its state by the anchor follows the adiabatic root
while it keeps the start state through a gradual mixing (at least
ROOT_PAIR_OVERLAP_MIN of it); at an abrupt crossing it takes the anchor's
root; below the floor it drops to a lower anchor root, or refuses an upper
one with the remedies.

`StateFollower.tracked_root` with `track='overlap'` matches each geometry
against the last committed one: a state that turns into another in small
steps keeps a large overlap at every step, and the walk ends on the other
state without a word. With `track='anchor'` the overlap with the state chosen
at the first evaluation is what tells. Through a gradual mixing (an avoided
crossing passed in small steps) the adiabatic root is smooth and is the
surface a minimum search can optimize; the diabatic hop onto the upper root
would be a jump up in energy, which no trust-region walk crosses. So the
anchor mode stays on the root that continues the step while that root holds
ROOT_PAIR_OVERLAP_MIN of the start state, and refuses the jump up once it
holds less. Where the character changes abruptly between two steps (a true
crossing), no root continues the step, and the anchor takes its root: a walk
in small steps still cannot ratchet onto another state.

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
from src.Base.numerics.constants import (ROOT_ANCHOR_MARGIN_MIN,
                                         ROOT_FOLLOW_WEIGHT_MIN,
                                         ROOT_PAIR_OVERLAP_MIN)
from src.gradients.gwbse.state_following import (CasidaSolution,
                                                 RootFollowingLost)
from tests.molecules import WATER_AT_ORIGIN
from tests.chain_standin import chain_standin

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
    return chain_standin(track=track, state=0, nroots=NROOTS,
                         nocc=mol.nelectron // 2)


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


def test_the_anchor_follows_a_gradual_mixing_adiabatically(mean_field, basis):
    """The two roots turn into each other 18 degrees a step: every step is
    continued by the lower root (cos 18), which holds cos(angle) of the start
    state. It is followed while that is ROOT_PAIR_OVERLAP_MIN or more (72
    degrees: 0.31), and at 90 degrees, where it holds none and the start
    state is the upper root, the jump up is refused with the remedies."""
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='spread'):
        roots = [step(chain, mol, mf, turned(basis, a)) for a in ANGLES[:-1]]
    assert roots == [0] * (len(ANGLES) - 1)
    assert np.cos(np.radians(ANGLES[-2])) >= ROOT_PAIR_OVERLAP_MIN
    kept = [s for s in chain.follow_log[1:] if s.get('pair_kept')]
    # past 45 degrees the upper root holds more of the start state
    assert [s['anchor_best'] for s in kept] == [1, 1]
    assert 'pair_followed' in {f['flag'] for f in flags}
    with pytest.raises(RootFollowingLost, match='--hold-point-group'):
        step(chain, mol, mf, turned(basis, ANGLES[-1]))


def test_the_anchor_takes_its_root_at_an_abrupt_crossing(mean_field, basis):
    """Between two steps the character changes abruptly: no root continues
    the last step (best step overlap below ROOT_FOLLOW_WEIGHT_MIN), and the
    anchor takes the root holding the start state, above the others in
    energy, as before -- a walk cannot ratchet onto another state."""
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    step(chain, mol, mf, turned(basis, 0))
    n = basis.shape[1]
    b = basis
    # the walk is on a root of mixed character, beside the start state b0
    last = (0.4 * b[:, 1] + 0.4 * b[:, 2] + np.sqrt(0.68) * b[:, 4])[:, None]
    chain.follower.hand_over(((mol, mf.mo_coeff, last, np.zeros((n, 1))),
                              chain.anchor))
    roots = np.stack([0.45 * b[:, 1] + np.sqrt(1 - 0.45 ** 2) * b[:, 3],
                      b[:, 0], b[:, 2]], axis=1)
    step_overlaps = np.abs(last[:, 0] @ roots)
    assert step_overlaps.max() < ROOT_FOLLOW_WEIGHT_MIN
    assert step(chain, mol, mf, roots) == 1
    entry = chain.follow_log[-1]
    assert entry['anchor'] == pytest.approx(1.0)
    assert 'pair_kept' not in entry and entry['step_best'] == 2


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
                                         'anchor', 'omega', 'identity',
                                         'character'}


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
