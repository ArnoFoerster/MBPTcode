"""The quasiparticle-Hamiltonian pairs' reverse pass solves each paired state
once a frequency on its pass and once a frequency and orbital block when its
subspace closes (`QPSetPass._reverse_group`, `close`).

Every held frequency's [1 - chi0(i.nu)]^-1 is applied once per state of the
reverse pass's active set, and a subspace of g states adds g solves of its
slices' columns a block: g solves of whole slices a frequency, not g + g(g + 1)
for pair by pair, and no solve kept whole. A subspace's terms at one frequency,
its states' own and its pairs', are taken at once (`subspace_terms_backward`,
by blocks `subspace_block`), the sum of the terms one by one to round-off.

Formaldehyde/cc-pVDZ (C 0.1 Bohr out of plane), Hartree-Fock, SOP on orbitals
4-17 with the quasiparticle Hamiltonian on: the subspace (12, 13), as in
tests/test_qp_hamiltonian.py.

Run: python -m pytest tests/test_qp_pairs_reuse_solves.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                '..')))
import src.gradients.gwbse.qp_space_time as qp_space_time
from src.gradients.gwbse.contour_deformation_adjoint import (
    integral_term_backward, pair_term_backward, subspace_terms_backward)
from tests.test_qp_hamiltonian import PAIR, chain


def test_each_state_solves_once_per_frequency(monkeypatch):
    solves, active = [], []
    factorize, group = qp_space_time.screening_solver, \
        qp_space_time.QPSetPass._reverse_group

    def counted_solver(eps_mat):
        solve, n = factorize(eps_mat), len(solves)
        solves.append(0)

        def counted(b, **kw):
            solves[n] += 1
            return solve(b, **kw)
        return counted

    def recorded(self, *a, **kw):
        active.append(len(self.active))
        return group(self, *a, **kw)
    blocks, cut = [], qp_space_time.subspace_blocks

    def counted_blocks(*a, **kw):
        out = cut(*a, **kw)
        blocks.append(len(out))
        return out
    monkeypatch.setattr(qp_space_time, 'subspace_blocks', counted_blocks)
    monkeypatch.setattr(qp_space_time, 'screening_solver', counted_solver)
    monkeypatch.setattr(qp_space_time.QPSetPass, '_reverse_group', recorded)
    ch = chain(qp_hamiltonian=True)
    grad = ch.excitation_gradient()[0]
    assert ch.resolved.qp_subspaces[1] == (PAIR,)
    assert np.isfinite(grad).all()
    assert solves and set(active) == {active[0]}, (solves, active)
    # each unpaired state once a frequency on its pass; a paired state is not
    # solved there: its subspace solves all its states' columns of each
    # orbital block in one call when it closes
    assert blocks and set(blocks) == {blocks[0]}, blocks
    assert set(solves) == {active[0] - len(PAIR) + blocks[0]}, (
        set(solves), active[0], blocks)


def test_the_subspace_terms_are_the_sum_of_the_terms():
    """Every orbital block size, a pair (i, i) included: the slices' and
    chi0's adjoints of the states' own terms and of the pairs, at once, are
    their sums one by one."""
    rng = np.random.default_rng(7)
    naux, norb, states = 30, 9, (2, 5, 6)
    B = {s: rng.standard_normal((naux, norb)) for s in states}
    W = {s: rng.standard_normal((naux, norb)) for s in states}
    own = {s: rng.standard_normal(norb) for s in states}
    pairs = [(i, j, rng.standard_normal(norb))
             for a, i in enumerate(states) for j in states[a:]]
    bars = {s: integral_term_backward(B[s], W[s], own[s])[0] for s in states}
    chi0 = sum(integral_term_backward(B[s], W[s], own[s])[2] for s in states)
    for i, j, g in pairs:
        bi, bj, cb = pair_term_backward(B[i], B[j], W[i], W[j], g)
        bars[i] = bars[i] + bi
        bars[j] = bars[j] + bj
        chi0 = chi0 + cb
    one_orbital = 8 * 3 * naux * len(states) / 1e9
    for block_gb in (one_orbital, 4 * one_orbital, 1.0):
        at_once, chi0_at_once = subspace_terms_backward(B, W, own, pairs,
                                                        block_gb)
        for s in states:
            assert np.allclose(at_once[s], bars[s], rtol=1e-13, atol=1e-13)
        assert np.allclose(chi0_at_once, chi0, rtol=1e-13, atol=1e-13)
        assert np.array_equal(chi0_at_once, chi0_at_once.T)
