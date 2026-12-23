"""Inside the anchor's band a walk keeps the energy rank it entered on, and in
a walk held in a point group the followed root keeps its irrep.

`StateFollower.tracked_root` with `track='anchor'` takes, among the roots the
anchor cannot tell apart (within ROOT_ANCHOR_MARGIN_MIN), the one most like
the last committed step. Across a narrow avoided crossing the state's
character passes from one root to the other within a fraction of a step, so
"most like the last step" hops between the two energy surfaces and the
energy a walk sees is not one function of the geometry. Inside the band the
rank the walk entered on is held: one adiabatic root, flagged
'rank_held_in_band' where the hold decided.

The Casida step is planted as in `test_root_following_anchor`: two roots are
two columns of one orthogonal matrix turned into each other. A turn of 90
degrees between two evaluations inside the band is the character passing in
less than a step: the step overlap then points to the other rank. The
mutant without the hold alternates between the two roots; the test fails
on it.

The irrep guard reads the root's transition density under the held group's
own operations (`transition_characters`): water in C2v, a root on one
occupied-virtual pair of known irreps.
"""
import types

import numpy as np
import pytest
from pyscf import gto, scf, symm

from src.Base.geometry.point_group import (held_point_group, holding,
                                           transition_characters)
from src.Base.numerical_flags import collecting
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.state_following import (CasidaSolution,
                                                 IrrepChanged, StateFollower)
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


def follower(mol, track):
    return chain_standin(track=track, state=0, nroots=NROOTS,
                         nocc=mol.nelectron // 2)


def turned(basis, degrees):
    a = np.radians(degrees)
    lower = np.cos(a) * basis[:, 0] + np.sin(a) * basis[:, 1]
    upper = -np.sin(a) * basis[:, 0] + np.cos(a) * basis[:, 1]
    return np.stack([lower, upper, basis[:, 2]], axis=1)


def step(chain, mol, mf, x):
    """One evaluation on the roots `x` (energies 0, 1, ...), then its commit."""
    shared = types.SimpleNamespace(mol=mol, mf=mf)
    solution = CasidaSolution(np.arange(x.shape[1], dtype=float), x,
                              np.zeros_like(x), {})
    root, _ = chain.follower.tracked_root(mol, mf, shared, solution)
    chain.follower.commit(mol)
    return root


#: in the band from 40 degrees on (cos 40 and sin 40 differ by 0.12); each
#: later turn of 90 degrees passes the character between the two roots
#: within one evaluation
FLIPS = [0, 40, 130, 40, 130, 40]


def test_the_rank_entered_on_is_held_in_the_band(mean_field, basis):
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    flags = []
    with collecting(flags), pytest.warns(RuntimeWarning):
        roots = [step(chain, mol, mf, turned(basis, a)) for a in FLIPS]
    assert roots == [0] * len(FLIPS), 'one adiabatic root throughout'
    log = chain.follow_log
    assert log[1]['band'] == 'entered' and log[1]['held_rank'] == 0
    assert [e['band'] for e in log[2:]] == ['held'] * 4
    assert 'rank_held_in_band' in {f['flag'] for f in flags}
    assert all('crossings' in e for e in log[1:])


def test_the_mutant_without_the_hold_alternates(mean_field, basis,
                                                monkeypatch):
    mol, mf = mean_field
    monkeypatch.setattr(StateFollower, '_band_rank',
                        lambda self, mol, mf, match, index: (index, {}))
    chain = follower(mol, 'anchor')
    with pytest.warns(RuntimeWarning):
        roots = [step(chain, mol, mf, turned(basis, a)) for a in FLIPS]
    assert roots != [0] * len(FLIPS), 'without the hold the step flips ranks'
    assert roots == [0, 0, 1, 0, 1, 0]


def test_copies_follow_on_their_own(mean_field, basis):
    """A copy (a spin view, a root, a walk's surface) holds its own band
    rank, crossings and irrep: a band entered on one leaves the other's
    rank unset."""
    import copy
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    step(chain, mol, mf, turned(basis, 0))
    step(chain, mol, mf, turned(basis, 10))
    other = copy.copy(chain)
    step(chain, mol, mf, turned(basis, 40))
    assert chain.anchor_follow['rank'] is not None
    assert other.anchor_follow['rank'] is None
    assert other.anchor_follow is not chain.anchor_follow


def test_a_band_that_swaps_a_member_is_entered_anew(mean_field, basis):
    """The rank is held while the band keeps the same roots: the same
    count of other roots is another band."""
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    step(chain, mol, mf, turned(basis, 0))
    step(chain, mol, mf, turned(basis, 40))
    assert chain.anchor_follow['rank'] == (0, [0, 1])
    x = turned(basis, 40)
    # the same two characters, now roots 0 and 2 (root 1 is the third state)
    step(chain, mol, mf, x[:, [0, 2, 1]])
    assert chain.follow_log[-1]['band'] == 'entered'
    assert chain.anchor_follow['rank'] == (0, [0, 2])


def test_a_crossing_out_of_the_band_is_counted(mean_field, basis):
    """Out of the band the anchor takes the state across a crossing passed
    between two evaluations, where the step's best is the other root (at
    60 degrees from 20 the step keeps cos 40 on the lower root, the anchor
    sin 60 on the upper): counted per round."""
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    roots = [step(chain, mol, mf, turned(basis, a)) for a in (0, 20, 60)]
    assert roots == [0, 0, 1]
    assert [e['crossings'] for e in chain.follow_log[1:]] == [0, 1]
    chain.follower.hand_over((chain.followed, chain.anchor))
    assert chain.anchor_follow['crossings'] == 0, 'a new round counts anew'


def pair(mol, mf, occ_irrep, vir_irrep):
    """A root on one occupied-virtual pair of the named orbital irreps."""
    sym = mol.copy()
    sym.symmetry = True
    sym.build(False, False)
    names = symm.label_orb_symm(sym, sym.irrep_name, sym.symm_orb, mf.mo_coeff)
    nocc = mol.nelectron // 2
    i = max(k for k in range(nocc) if names[k] == occ_irrep)
    a = min(k for k in range(nocc, mol.nao) if names[k] == vir_irrep)
    x = np.zeros((nocc, mol.nao - nocc))
    x[i, a - nocc] = 1.0
    return x.reshape(-1, 1), sym.groupname


def test_a_held_root_keeps_its_irrep(mean_field):
    mol, mf = mean_field
    hold = held_point_group(mol)
    x_b, group = pair(mol, mf, 'B1', 'A1')
    chars, purity = transition_characters(hold, mol, mf.mo_coeff,
                                          mol.nelectron // 2, x_b)
    assert purity > 0.999
    assert hold.irrep_name(chars) == 'B1' and group == hold.group == 'C2v'
    x_a, _ = pair(mol, mf, 'A1', 'A1')
    chain = follower(mol, 'anchor')
    with holding(hold):
        step(chain, mol, mf, np.hstack([x_b, x_a, pair(mol, mf, 'B2', 'A1')[0]]))
        assert chain.follow_log[0]['irrep'] == 'B1'
        # the followed root mixes the A1 pair in (the anchor still takes it)
        mixed = 0.85 * x_b + np.sqrt(1 - 0.85 ** 2) * x_a
        other = -np.sqrt(1 - 0.85 ** 2) * x_b + 0.85 * x_a
        third = pair(mol, mf, 'B2', 'A1')[0]
        with pytest.raises(IrrepChanged, match='started on B1'):
            step(chain, mol, mf, np.hstack([mixed, other, third]))
        # the evaluation that refused is in the log
        assert len(chain.follow_log) == 2 == len(chain.follow_coords)
        assert chain.follow_log[-1]['irrep_purity'] < 0.9


@pytest.mark.parametrize('track', ['overlap', 'anchor'])
def test_a_spin_view_labels_its_own_irrep(mean_field, monkeypatch, track):
    """The other spin's view of a surface whose held walk set an irrep and a
    band starts with neither: its first evaluation sets its own."""
    mol, mf = mean_field
    b1, a1, b2 = (pair(mol, mf, irrep, 'A1')[0] for irrep in ('B1', 'A1', 'B2'))
    # the planted chain froze no conventions, which a view asks for
    monkeypatch.setattr(ExcitedStateChain, 'conventions_frozen', True)
    singlet = follower(mol, track)
    singlet.spin = 'singlet'
    with holding(held_point_group(mol)):
        step(singlet, mol, mf, np.hstack([b1, a1, b2]))
        triplet = singlet.spin_view('triplet')
        assert triplet.anchor_follow is None
        step(triplet, mol, mf, np.hstack([a1, b1, b2]))
        step(singlet, mol, mf, np.hstack([b1, a1, b2]))
    assert triplet.follow_log[-1]['irrep'] == 'A1'
    assert [e['irrep'] for e in singlet.follow_log] == ['B1', 'B1']


def test_outside_a_held_walk_no_irrep_is_logged(mean_field, basis):
    mol, mf = mean_field
    chain = follower(mol, 'anchor')
    step(chain, mol, mf, turned(basis, 0))
    step(chain, mol, mf, turned(basis, 10))
    assert all('irrep' not in e for e in chain.follow_log)
