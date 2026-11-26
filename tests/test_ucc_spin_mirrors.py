"""The spin-flip mirrors of the restricted UCC amplitudes, without a molecule or generated code.

A closed-shell amplitude t_n is antisymmetric within its virtual and its occupied labels, conserves M_s and is
invariant under exchanging alpha and beta. Only the blocks with at least as many alpha as beta virtual labels are
solved; spin_flip_mirrors and fill_mirrors rebuild the others as transposes of the solved ones. At n = 2 every mirror
is a plain slice (identity axes), so n = 3 and 4 are the ranks where a wrong axis map would show.
"""
from itertools import product

import numpy as np
import pytest

from src.SingleReference.CC.ucc.cache import same_spin_groups, spin_blocks
from src.SingleReference.CC.ucc.ucc import antisymmetrize, fill_mirrors, spin_flip_mirrors

#: spatial virtual and occupied orbitals of the random amplitude
NV, NO = 3, 3
#: round-off of the projections that build the random amplitude (its entries are O(1))
ROUNDOFF = 1e-12


def closed_shell_amplitude(n, rng):
    """A random spin-orbital t_n(a.., i..), alpha before beta in each space, that is antisymmetric, conserves M_s and
    is invariant under the spin flip."""
    x = rng.standard_normal([2 * NV] * n + [2 * NO] * n)
    alpha_v = np.arange(2 * NV) < NV
    alpha_o = np.arange(2 * NO) < NO
    for idx in product(*([range(2)] * (2 * n))):
        # idx: spin of every label (0 alpha, 1 beta); keep the blocks with as many alpha virtual as alpha occupied
        if idx[:n].count(0) != idx[n:].count(0):
            sl = tuple(np.flatnonzero(alpha_v if s == 0 else ~alpha_v) if k < n
                       else np.flatnonzero(alpha_o if s == 0 else ~alpha_o) for k, s in enumerate(idx))
            x[np.ix_(*sl)] = 0.0
    flip = [np.roll(np.arange(2 * NV), NV)] * n + [np.roll(np.arange(2 * NO), NO)] * n
    x = x + x[np.ix_(*flip)]
    return antisymmetrize(x)


def stored_block(t, n, pattern):
    """The spin block of pattern (alpha 'a', beta 'b'; n virtual then n occupied labels) of a spin-orbital t_n."""
    sl = [slice(0, NV) if s == 'a' else slice(NV, 2 * NV) for s in pattern[:n]]
    sl += [slice(0, NO) if s == 'a' else slice(NO, 2 * NO) for s in pattern[n:]]
    return t[tuple(sl)]


@pytest.mark.parametrize('n', [2, 3, 4])
def test_fill_mirrors_rebuilds_every_block(n):
    t = closed_shell_amplitude(n, np.random.default_rng(n))
    amp_blocks = [(n, p, same_spin_groups(p, n)) for p in spin_blocks(n, n, False)]
    solved, mirrors = spin_flip_mirrors(amp_blocks)
    blocks = [stored_block(t, n, p) for _, p, _ in amp_blocks]
    out = fill_mirrors(len(amp_blocks), solved, mirrors, [blocks[i] for i in solved])
    assert set(solved) | set(mirrors) == set(range(len(amp_blocks)))
    assert all(np.max(np.abs(b)) > 0 for b in blocks)
    for b, o in zip(blocks, out):
        assert np.max(np.abs(b - o)) < ROUNDOFF
    nontrivial = [(j, i) for j, (i, axes) in mirrors.items() if list(axes) != sorted(axes)]
    assert bool(nontrivial) == (n > 2)
    for j, i in nontrivial:
        # the axis map matters: the source block itself is not the mirror
        assert np.max(np.abs(blocks[i] - blocks[j])) > 1e3 * ROUNDOFF
