"""The working sets the force's reverse pass and the off-diagonal window count
before they allocate (`reverse_working_set_gb`, `window_working_set_gb`,
`require_working_set_fits`), on model data: no molecule.

- the window's amplitudes are counted to the byte of what `attach_amplitudes`
  builds, and its contractions as the list and its stack of the pairs a tape
  does not hold;
- one held frequency of the reverse pass is its factors and one slice, the
  subspace's blocks and the chain batch are counted where a step uses them
  (never more than tile_gb, QP_CHAIN_BATCH_GB);
- a step that does not fit is refused before it runs, naming its parts and
  counts, and the counts go to the run's log once either way;
- the window's contractions made in blocks of pairs (`pair_contraction_blocks`)
  give the one-call amplitudes, elements and force bit for bit.
"""
import numpy as np
import pytest

from src.Base import progress
from src.Base.numerics.constants import BYTES_PER_GB, QP_CHAIN_BATCH_GB
from src.gradients.gwbse.qp_space_time import (pair_blocks,
                                               require_working_set_fits,
                                               reverse_working_set_gb)
from src.gradients.gwbse.qp_window import (allocate_amplitudes,
                                           attach_amplitudes, build_units,
                                           cross_pairs, fill_amplitudes,
                                           window_working_set_gb)

NORB, NOCC, NFREQ, NPOLES = 9, 3, 10, 4


class _Grid:
    """A frequency grid as the estimates read it: one row a frequency."""
    cosft_wt = np.zeros((NFREQ, 1))


GRID = _Grid()
LONE = (1, 2, 3, 6, 7)
GROUP = (4, 5)


class Group:
    def __init__(self, orbitals, h, poles):
        self.orbitals, self.h, self.poles = orbitals, h, poles


def window_model(seed=3):
    rng = np.random.default_rng(seed)
    eps = np.sort(rng.uniform(-1.0, 1.0, NORB))
    eps[NOCC:] += 0.3
    nu = np.linspace(0.05, 3.0, NFREQ)
    poles_of = {p: np.sort(rng.uniform(0.3, 2.0, NPOLES)) for p in LONE}
    roots = {p: float(eps[p]) for p in LONE}
    group = Group(GROUP, np.diag([0.35, 0.55]),
                  np.sort(rng.uniform(0.3, 2.0, NPOLES)))
    units = build_units(set(LONE) | set(GROUP), [group], poles_of, roots,
                        eps, NOCC, nu)
    pairs = cross_pairs([u.orbitals for u in units], NOCC)
    wc = {ab: rng.normal(size=(NFREQ, NORB)) for ab in pairs}
    return units, pairs, wc


def test_window_amplitudes_counted_to_the_byte():
    units, pairs, wc = window_model()
    parts = window_working_set_gb(units, pairs, len(pairs), GRID, NORB, NOCC)
    attach_amplitudes(units, wc, NOCC)
    built = sum(u.amp.nbytes for u in units)
    assert built > 0
    assert parts['amplitudes'] * BYTES_PER_GB == pytest.approx(built, rel=1e-12)
    # the list of the computed pairs and its stack, (nfreq, norb) each
    assert parts['contractions'] * BYTES_PER_GB == pytest.approx(
        2 * len(pairs) * NFREQ * NORB * 8, rel=1e-12)
    held = window_working_set_gb(units, pairs, 0, GRID, NORB, NOCC)
    assert held['contractions'] == 0.0


def test_switched_amplitudes_counted_to_the_byte():
    """A subset of the cross pairs (the switched pairs' partners) is counted
    to the byte of what `attach_amplitudes` builds on it."""
    units, pairs, wc = window_model()
    lone = [u.orbitals for u in units if len(u.orbitals) == 1
            and u.orbitals[0] >= NOCC]
    group = [u.orbitals for u in units if len(u.orbitals) > 1][0]
    partners = {group: {lone[0][0], lone[1][0]}, lone[0]: set(group),
                lone[1]: set(group)}
    parts = window_working_set_gb(units, pairs, 0, GRID, NORB, NOCC,
                                  partners=partners)
    attach_amplitudes(units, wc, NOCC, partners=partners)
    built = sum(u.amp.nbytes for u in units)
    assert built > 0
    assert parts['amplitudes'] * BYTES_PER_GB == pytest.approx(built, rel=1e-12)


def test_reverse_held_frequency_is_its_factors_and_one_slice():
    naux, norb, widest = 300, 120, 7
    parts = reverse_working_set_gb(naux, norb, widest, 1, 0, 0.0, 1, norb)
    # chi0, its factor and chi0_bar, and the passing state's slice: the
    # subspace's terms are taken by blocks (`close`), not held a frequency
    assert parts['held frequencies'] * BYTES_PER_GB == pytest.approx(
        (3 * naux * naux + naux * norb) * 8, rel=1e-12)
    three = reverse_working_set_gb(naux, norb, widest, 3, 0, 0.0, 1, norb)
    assert three['held frequencies'] == pytest.approx(
        3 * parts['held frequencies'], rel=1e-12)


def test_reverse_budgets_counted_where_used():
    slice_gb = 300 * 120 * 8 / BYTES_PER_GB
    small = reverse_working_set_gb(300, 120, 7, 1, 5, 0.25, 2, 120)
    # (5 + held) (naux, block, widest) arrays, block at most the orbitals
    assert small['subspace blocks'] == pytest.approx((5 + 1) * 7 * slice_gb)
    narrow = reverse_working_set_gb(300, 120, 7, 1, 5, 0.25, 2, 10)
    assert narrow['subspace blocks'] == pytest.approx(
        (5 + 1) * 7 * 300 * 10 * 8 / BYTES_PER_GB)
    assert small['chain batch'] == pytest.approx(2 * 8 * slice_gb)
    assert small['accumulators'] == pytest.approx(5 * slice_gb + 0.25)
    assert reverse_working_set_gb(300, 120, 0, 1, 0, 0.0, 2, 120)[
        'subspace blocks'] == 0.0
    # the block a 4 GB budget gives 250 states of naux 8000 in `close`'s
    # 5 + held buffers (`subspace_blocks`)
    block = int(4e9 / ((5 + 1) * 8 * 8000 * 250))
    big = reverse_working_set_gb(8000, 2700, 250, 1, 40, 2.0, 330, block)
    assert big['subspace blocks'] <= 4.0
    assert big['chain batch'] == QP_CHAIN_BATCH_GB


def test_refused_before_it_runs_and_logged_once():
    lines = []
    with progress.reporting(lines.append):
        need = require_working_set_fits(
            'force reverse pass', {'a': 0.5, 'b': 0.25}, {'states': 3},
            max_memory=1e9)
        assert need == pytest.approx(0.75)
        with pytest.raises(MemoryError, match=r'force reverse pass needs '
                           r'about 0\.75 GB a rank \(a 0\.5, b 0\.25; '
                           r'states 3\)'):
            require_working_set_fits(
                'force reverse pass', {'a': 0.5, 'b': 0.25}, {'states': 3},
                max_memory=1.0)
    assert [line.startswith('force reverse pass: about 0.75 GB a rank')
            for line in lines] == [True, True]


def test_amplitudes_filled_in_blocks_are_the_whole_fill():
    units, pairs, wc = window_model()
    whole = [u.amp.copy() for u in attach_amplitudes(units, wc, NOCC)]
    units, pairs, wc = window_model()
    allocate_amplitudes(units, NOCC)
    order = np.random.default_rng(5).permutation(len(pairs))
    for block in np.array_split(order, 4):
        fill_amplitudes(units, {pairs[n]: wc[pairs[n]] for n in block})
    for u, a in zip(units, whole):
        np.testing.assert_array_equal(u.amp, a)


def test_pair_blocks_keep_a_member_whole_and_cover_every_pair():
    pairs = [(i, j) for j in range(6) for i in range(j)] * 1
    blocks = pair_blocks(pairs, 1.0, 3.0)
    assert sorted(n for b in blocks for n in b) == list(range(len(pairs)))
    owner = {}
    for k, b in enumerate(blocks):
        for n in b:
            assert owner.setdefault(pairs[n][1], k) == k
    assert len(blocks) > 1
    assert pair_blocks([], 1.0, 3.0) == []


def test_window_made_in_blocks_is_the_whole_window(monkeypatch):
    """The off-diagonal window's elements and the force through them, with
    the pair contractions made one right member a block, are the one-block
    ones bit for bit (formaldehyde, the window test's chain)."""
    from pyscf import gto
    from tests.test_qp_hamiltonian import BASIS, FORMALDEHYDE, rhf
    from tests.test_qp_offdiagonal_window import chain, coupling
    # one SCF for both chains: two SCFs need not share their last bits
    # (pyscf sizes its density-fitting blocks by the memory left)
    mf = rhf(gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0))

    def the_scf(mol):
        return mf
    ch = chain(factory=the_scf)
    om, grad = ch.excitation(), ch.excitation_gradient()[0]
    h = coupling(ch).h.copy()
    import src.gradients.gwbse.qp_space_time as qst
    made = []
    real = qst.pair_blocks

    def one_member_a_block(pairs, per, block_gb):
        out = real(pairs, 1.0, 1e-9)
        made.append(len(out))
        return out
    monkeypatch.setattr(qst, 'pair_blocks', one_member_a_block)
    ch = chain(factory=the_scf)
    assert ch.excitation() == om
    np.testing.assert_array_equal(coupling(ch).h, h)
    np.testing.assert_array_equal(ch.excitation_gradient()[0], grad)
    assert made and max(made) > 1
