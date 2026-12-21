"""The set solve's frequency pass takes only the pair contractions the
quasiparticle Hamiltonian reads (`QuasiparticleSet._forward_pairs`).

WHAT BREAKS IF THIS FAILS. A refreeze absorbs the orbitals a group mixed with
into one matching unit (`ExcitedStateChain.absorb_groups`); the subspace it
leaves can hold a whole band (ACRXTN + 1 mCP in scheme B: 133 virtuals, 8,778
pairs), while the Hamiltonian couples the window's groups alone (`qp_coupled`:
about 1,100 of them). The frequency pass took every pair of the subspace, on
every forward and every reverse of the loop: one single-thread contraction a
pair and frequency, and 4.2 GB a rank on the tape, for numbers nothing read.
Taking the pairs `grouped_hamiltonian` forms changes no number: each wc_ij is
its own contraction on member j's solve, and a pair another reader asks for
that the tape lacks (a switched pair) is taken on the same solve by
`pair_contractions`.

Formaldehyde/cc-pVDZ, DF Hartree-Fock, set 4-17 (`test_qp_hamiltonian`):
absorbing (9, 12, 13) matches the unit 9-13 (10 pairs) and couples (12, 13)
alone. The chain's S1 energy and its force are the same bits with the pairs
the Hamiltonian reads as with every pair of the subspace, and the pass takes
1 pair instead of 10, before the freeze (the window's candidate groups) and
after it (the coupled groups).
"""
import numpy as np

import src.gradients.gwbse.qp_set as qp_set
import src.gradients.gwbse.qp_space_time as qst
from src.gradients.gwbse.qp_set import QuasiparticleSet
from tests.test_qp_hamiltonian import PAIR, chain


def every_subspace_pair(self, eps, states):
    """`_forward_pairs` as it was: every pair of the frozen subspaces, or
    before the freeze of the subspaces the groups are cut from."""
    key = tuple(int(p) for p in self.chain.resolved.qp_set)
    if not self.chain.qp_hamiltonian or tuple(int(p) for p in states) != key:
        return ()
    pos = {p: i for i, p in enumerate(key)}
    frozen = self.chain.resolved.qp_subspaces
    subspaces = (frozen[1] if frozen is not None and frozen[0] == key
                 else self._window_subspaces(key, eps))
    return [(pos[p], pos[q]) for b in subspaces
            for a, p in enumerate(b) for q in b[a + 1:]]


def run(monkeypatch, old):
    """(Omega, dOmega/dR, wc_pairs counts of every whole-set solve) of the
    absorbed chain, with the old or the new pair list."""
    counts = []
    real = qst.qp_set_gradient

    def counting(*a, **k):
        counts.append(len(k.get('wc_pairs') or ()))
        return real(*a, **k)
    with monkeypatch.context() as m:
        m.setattr(qp_set, 'qp_set_gradient', counting)
        if old:
            m.setattr(QuasiparticleSet, '_forward_pairs', every_subspace_pair)
        ch = chain(qp_hamiltonian=True)
        ch.absorb_groups(((9, 12, 13),))
        omega = ch.excitation()
        grad = np.asarray(ch.excitation_gradient()[0])
    assert ch.resolved.qp_subspaces[1] == ((9, 10, 11, 12, 13),)
    assert ch.resolved.qp_coupled == (PAIR,)
    return omega, grad, counts


def test_the_pairs_read_give_the_same_bits(monkeypatch):
    omega_old, grad_old, n_old = run(monkeypatch, old=True)
    omega, grad, n = run(monkeypatch, old=False)
    assert omega == omega_old, (omega, omega_old)
    assert np.array_equal(grad, grad_old), np.abs(grad - grad_old).max()
    # the forward before the freeze and the reverse after it: 10 pairs then 1
    assert n_old and set(n_old) == {10}, n_old
    assert len(n) == len(n_old) and set(n) == {1}, n


def test_the_candidates_hold_every_coupled_pair():
    """Before the freeze the pass takes the window's groups cut from each
    subspace: every group the freeze can couple lies inside one of them."""
    ch = chain(qp_hamiltonian=True)
    ch.absorb_groups(((9, 12, 13),))
    ch.excitation()
    key = tuple(int(p) for p in ch.resolved.qp_set)
    eps = np.asarray(ch.mf0.mo_energy)
    candidates = ch.quasiparticles._coupled_candidates(key, eps)
    for g in ch.resolved.qp_coupled:
        assert any(set(g) <= set(c) for c in candidates), (g, candidates)
    assert candidates == [PAIR]
