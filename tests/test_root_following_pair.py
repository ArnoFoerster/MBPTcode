"""A walk whose start state is spread over a pair of roots stays on the
adiabatic root it is on: the anchor's band edge must not throw it onto
the other root of the pair at a trial step.

`StateFollower.tracked_root` with `track='anchor'` takes, among the roots
whose overlap with the start state is within ROOT_ANCHOR_MARGIN_MIN of the
largest (the band), the one most like the last committed step, and out of
the band the anchor's best root. Where the start state is spread over two
roots (overlaps about 0.6 and 0.8) and the walk descends on the root with the
smaller share, the anchor margin hovers at the band's edge: a committed step
just inside holds the lower root, a trial just outside jumps to the upper
one, whose overlap with the committed state is about 0, the energy rises by
the pair's gap, the step is rejected and the trust radius collapses. The
root that plainly continues the last step is now kept in the band while it
holds ROOT_PAIR_OVERLAP_MIN of the start state; below that the anchor
decides as before. In a band, the start state's weight in the band's roots
together (`pair_weight`) is what the refusal reads, not one root's share.

The Casida step is planted as in `test_root_following_band_rank`: two roots
are two columns of one orthogonal matrix turned into each other, energies 0
and 1, so each overlap is a cosine and the test reads the decision.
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
                                                 RootFollowingLost,
                                                 transition_character)
from src.gradients.surface import character_text, tracking_text
from tests.molecules import WATER_AT_ORIGIN
from tests.chain_standin import chain_standin

NROOTS = 3


@pytest.fixture(scope='module')
def mean_field():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    mf.kernel()
    return mol, mf


@pytest.fixture(scope='module')
def basis(mean_field):
    mol, _ = mean_field
    nocc = mol.nelectron // 2
    n_ov = nocc * (mol.nao - nocc)
    q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((n_ov, n_ov)))
    return q


def follower(mol):
    return chain_standin(track='anchor', state=0, nroots=NROOTS,
                         nocc=mol.nelectron // 2)


def turned(basis, degrees):
    """The lower root cos t b0 + sin t b1 and the upper one turned by 90
    degrees: the start state b0 is the lower root at 0 degrees."""
    a = np.radians(degrees)
    lower = np.cos(a) * basis[:, 0] + np.sin(a) * basis[:, 1]
    upper = -np.sin(a) * basis[:, 0] + np.cos(a) * basis[:, 1]
    return np.stack([lower, upper, basis[:, 2]], axis=1)


def evaluate(chain, mol, mf, x, commit):
    """One evaluation on the roots `x` (energies 0, 1, ...): (root, its
    energy); committed like an accepted step, or left as a trial."""
    shared = types.SimpleNamespace(mol=mol, mf=mf)
    solution = CasidaSolution(np.arange(x.shape[1], dtype=float), x,
                              np.zeros_like(x), {})
    root, held = chain.follower.tracked_root(mol, mf, shared, solution)
    if commit:
        chain.follower.commit(mol)
    return root, float(held.omega[root])


#: committed steps of 10 degrees or less: the start state's share in the
#: lower root falls from 1 to cos 52 = 0.62, the upper's rises to 0.79
#: (margin 0.17, inside the band)
WALK = [0, 10, 20, 30, 40, 48, 52]
#: trials from 52 degrees just past the band's edge (margins 0.22 to 0.36):
#: the lower root continues the step at cos 2..8 degrees, the upper at sin
TRIALS = [54, 56, 60]


def walked(mean_field, basis):
    mol, mf = mean_field
    chain = follower(mol)
    with pytest.warns(RuntimeWarning):
        roots = [evaluate(chain, mol, mf, turned(basis, a), True)[0]
                 for a in WALK]
    assert roots == [0] * len(WALK)
    assert chain.follow_log[-1]['margin'] < ROOT_ANCHOR_MARGIN_MIN
    return chain


def test_a_trial_past_the_band_edge_stays_on_the_pair_root(mean_field, basis):
    mol, mf = mean_field
    chain = walked(mean_field, basis)
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning, match='spread'):
        got = [evaluate(chain, mol, mf, turned(basis, a), False)
               for a in TRIALS]
    # one adiabatic root: the energy does not jump by the pair's gap
    assert got == [(0, 0.0)] * len(TRIALS)
    assert 'pair_followed' in {f['flag'] for f in flags}
    for entry, a in zip(chain.follow_log[-len(TRIALS):], TRIALS):
        assert entry['pair_kept'] and entry['band'] == 'held'
        assert entry['anchor'] == pytest.approx(np.cos(np.radians(a)))
        assert entry['pair_weight'] == pytest.approx(1.0)
        assert entry['margin'] > ROOT_ANCHOR_MARGIN_MIN


def test_the_band_rule_alone_jumps_across_the_edge(mean_field, basis,
                                                   monkeypatch):
    """The mutant without the pair (no root counts as continuing the step,
    the rule before) jumps to the upper root at every trial past the edge:
    the energy is not one function of the geometry, which no trust-region
    walk converges on."""
    import src.gradients.gwbse.state_following as following
    monkeypatch.setattr(following, 'ROOT_FOLLOW_MARGIN_MIN', 2.0)
    mol, mf = mean_field
    chain = walked(mean_field, basis)
    got = [evaluate(chain, mol, mf, turned(basis, a), False)
           for a in TRIALS]
    assert got == [(1, 1.0)] * len(TRIALS)
    assert all(e['step'] < 0.15 for e in chain.follow_log[-len(TRIALS):])


def test_a_root_that_lost_the_start_state_is_refused_upward(mean_field,
                                                           basis):
    """Below ROOT_PAIR_OVERLAP_MIN the continuing root no longer holds the
    start state. The anchor's root above it is a jump up, refused with both
    roots and the remedies named; nothing is logged for the refused step."""
    mol, mf = mean_field
    chain = walked(mean_field, basis)
    far = np.degrees(np.arccos(ROOT_PAIR_OVERLAP_MIN)) + 2.0
    before = len(chain.follow_log)
    with pytest.raises(RootFollowingLost, match='hold-point-group'):
        evaluate(chain, mol, mf, turned(basis, far), False)
    assert len(chain.follow_log) == before


def test_a_root_that_lost_the_start_state_drops_downward(mean_field, basis):
    """The same loss with the anchor's root BELOW the continuing one: the jump
    goes down, which a walk accepts, and the anchor takes its root as
    before."""
    mol, mf = mean_field
    chain = walked(mean_field, basis)
    far = np.degrees(np.arccos(ROOT_PAIR_OVERLAP_MIN)) + 2.0
    # the start state's root is now the lower one (energy 0)
    root, omega = evaluate(chain, mol, mf, turned(basis, far)[:, [1, 0, 2]],
                           False)
    assert (root, omega) == (0, 0.0)
    entry = chain.follow_log[-1]
    assert 'pair_kept' not in entry and entry['band'] == 'left'


def householder(first_row):
    """An orthogonal matrix whose first row is `first_row` (unit length)."""
    a = np.asarray(first_row, float)
    v = np.zeros_like(a)
    v[0] = 1.0
    v = v - a
    return np.eye(len(a)) - 2.0 * np.outer(v, v) / (v @ v)


def test_a_band_that_holds_the_start_state_is_not_refused(mean_field, basis):
    """In a band the walk is refused only when its roots together lose the
    start state: a root holding 0.47 of it beside two holding 0.60 and 0.65
    is a band of weight 1, not a lost state (the refusal reads the pair's
    summed weight, not the 0.47 alone)."""
    mol, mf = mean_field
    n = basis.shape[1]
    share = np.array([0.47, 0.60])
    share = np.append(share, np.sqrt(1.0 - share @ share))
    rot = np.eye(n)
    rot[:3, :3] = householder(share)
    roots = basis @ rot
    assert np.abs(basis[:, 0] @ roots[:, 0]) < ROOT_FOLLOW_WEIGHT_MIN
    chain = follower(mol)
    evaluate(chain, mol, mf, basis[:, :NROOTS], True)
    # the walk is on the root holding 0.47 (its last step was that root)
    chain.follower.hand_over(((mol, mf.mo_coeff, roots[:, [0]],
                               np.zeros((n, 1))), chain.anchor))
    with pytest.warns(RuntimeWarning):
        root, _ = evaluate(chain, mol, mf, roots, False)
    assert root == 0
    entry = chain.follow_log[-1]
    assert entry['anchor'] == pytest.approx(0.47)
    assert entry['weight'] == pytest.approx(1.0)
    assert entry['pair_weight'] == pytest.approx(1.0)


def test_each_entry_names_the_character_and_prints(mean_field, basis):
    mol, mf = mean_field
    nocc = mol.nelectron // 2
    nvir = mol.nao - nocc
    x = np.zeros((nocc, nvir))
    x[nocc - 2, 1] = np.sqrt(0.7)
    x[nocc - 1, 0] = np.sqrt(0.3)
    assert transition_character(x.ravel(), None, nocc, leading=2) == [
        [-1, 1, 0.7], [0, 0, 0.3]]
    assert character_text({'character': [[-1, 1, 0.7], [0, 0, 0.3]]}) == \
        'H-1->L+1 0.70, H->L 0.30'
    chain = walked(mean_field, basis)
    entry = chain.follow_log[-1]
    assert len(entry['character']) == 3
    assert sum(w for _, _, w in entry['character']) <= 1.0 + 1e-12
    text = tracking_text(entry)
    assert text.startswith('root 0  step ') and 'anchor 0.616' in text
    assert 'band held' in text


def test_a_walk_resumed_at_the_band_edge_chooses_as_the_uninterrupted(
        mean_field, basis, tmp_path):
    """The pair rule reads only the committed state, the anchor and the band
    rank, which a walk's checkpoint holds (`following_record`, written and
    read back as a record): a walk resumed after its last committed step
    makes the same choices past the band's edge, entry for entry and bit for
    bit."""
    from src.Base.utils.record_io import read_record, write_record
    mol, mf = mean_field
    through = walked(mean_field, basis)
    held = walked(mean_field, basis)
    write_record(tmp_path / 'following.json', held.following_record())
    resumed = follower(mol)
    resumed.adopt_following(read_record(tmp_path / 'following.json'), mol)
    assert resumed.anchor_follow == held.anchor_follow
    chosen = {}
    for name, chain in (('through', through), ('resumed', resumed)):
        with pytest.warns(RuntimeWarning, match='spread'):
            chosen[name] = [evaluate(chain, mol, mf, turned(basis, a), a == 56)
                            for a in TRIALS + [58]]
    assert chosen['resumed'] == chosen['through'] == [(0, 0.0)] * 4
    tail = len(TRIALS) + 1
    assert resumed.follow_log[-tail:] == through.follow_log[-tail:]
    assert np.array_equal(resumed.followed[2], through.followed[2])
    assert resumed.anchor_follow == through.anchor_follow
