"""The off-diagonal window by column blocks over the ranks (`qp_space_time`
`WindowColumns`): a rank holds its blocks' rows of the amplitudes and its
blocks' columns of the pairs' adjoints, and every sum over the columns is
added a block at a time in block order.

- on model data the elements, the adjoints on the contractions, the
  eigenvalues and each unit's H are the same bits on 1, 2 and 4 simulated
  ranks (`gather_rows` hands each rank its frequencies' rows);
- the force through the window over 2 and 4 simulated ranks is the one-rank
  force to the layout bar of the window tests (formaldehyde, the window
  test's chain, an SCF of its own on each rank).

Run: python -m pytest tests/test_qp_window_columns.py
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, lib

from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.gwbse.qp_window import (WindowCoupling, attach_amplitudes,
                                           build_units, cross_pairs)
from src.gradients.gwbse.qp_space_time import WindowColumns, gather_rows
from tests.test_qp_window import (ETA, GROUP, LONE, NFREQ, NOCC, NORB, Group,
                                  model)

SIZES = [2, 4]
#: Ha and Ha/Bohr: the window tests' layout bar
LAYOUT_TOL = 1e-9


def window_on(comm):
    eps, nu, poles_of, roots, group, _, _, wc, static = model()
    units = build_units(set(LONE) | set(GROUP), [group], poles_of, roots,
                        eps, NOCC, nu, cols=WindowColumns(NORB, comm))
    pairs = cross_pairs([u.orbitals for u in units], NOCC)
    attach_amplitudes(units, wc, NOCC)
    c = WindowCoupling(tuple(sorted(set(LONE) | set(GROUP))), units,
                       [(a, b, a, b) for a, b in pairs], ETA)
    el = c.elements(static)
    rng = np.random.default_rng(3)
    h_bar = rng.normal(size=(NORB, NORB))
    h_bar = h_bar + h_bar.T
    wc_bar, eps_bar, seeds, lam = c.backward(h_bar, eps, NOCC)
    gather_rows(list(wc_bar.values()), range(NFREQ), comm)
    wc_bar = {ab: np.array([w[k] for k in range(NFREQ)])
              for ab, w in wc_bar.items()}
    return el, wc_bar, eps_bar, seeds, lam


@pytest.mark.parametrize('size', SIZES)
def test_the_window_is_the_same_bits_over_ranks(size):
    el, wc_bar, eps_bar, seeds, lam = window_on(None)
    for got in run_simulated(window_on, size):
        assert got[0] == el
        assert got[1].keys() == wc_bar.keys()
        for ab in wc_bar:
            np.testing.assert_array_equal(got[1][ab], wc_bar[ab])
        np.testing.assert_array_equal(got[2], eps_bar)
        for s, t in zip(got[3], seeds):
            np.testing.assert_array_equal(s, t)
        np.testing.assert_array_equal(got[4], lam)


@pytest.mark.parametrize('size', SIZES)
def test_the_force_through_the_window_over_ranks(size):
    from tests.test_qp_hamiltonian import BASIS, FORMALDEHYDE, rhf
    from tests.test_qp_offdiagonal_window import chain
    warnings.simplefilter('ignore')
    mf = rhf(gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0))

    def the_scf(mol):
        return mf
    serial = chain(factory=the_scf).excitation_gradient()[0]

    def rank(comm):
        # each rank its own SCF, as the window tests' layout gate: an SCF
        # object is not shared between threads
        own = rhf(gto.M(atom=FORMALDEHYDE, basis=BASIS, verbose=0))
        return chain(factory=lambda mol: own).excitation_gradient()[0]
    threads = lib.num_threads()
    lib.num_threads(1)
    try:
        results = run_simulated(rank, size)
    finally:
        lib.num_threads(threads)
    for grad in results:
        assert np.abs(grad - serial).max() < LAYOUT_TOL
