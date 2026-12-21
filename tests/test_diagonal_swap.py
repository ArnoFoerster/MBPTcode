"""Two explicit quasiparticles that mix with each other in a set solved
without the quasiparticle Hamiltonian (the diagonal scheme D,
`--no-qp-hamiltonian`), `gradients.gwbse.conventions`.

Walks in the diagonal scheme on aug-cc-pVDZ (nitrosomethane, explicit 23
and 24 at 0.67 of each other's span; propynal, 25 and 26 at 0.56) ended the
first excited singlet's stage on a `ConventionsLost` that named no partner:
a diagonal set holds no quasiparticle-Hamiltonian group to absorb a mixed
pair into, so no refreeze matches it. The following T1 stage rebuilt the
ground-state geometry's chain at the singlet walk's stopping point
(`ExcitedStateChain.refreeze`), which matched the conventions orbital by
orbital, raised the same refusal and stopped the run with a traceback.

  * the refusal names the pair (`ConventionsLost.diagonal_swap`) and the
    remedy, the quasiparticle Hamiltonian, which makes such a pair one group
    matched by its span; a mix with an outside orbital, or in a set with
    groups (where the partner is absorbed), is no diagonal swap;
  * a rebuild reads the explicit set's membership, which such a mix leaves
    as it was: `FrozenConventions.set_at` and `rebuild` match the set as one
    span per side of the gap there, and refuse every other mix as before.

Planted conventions (`test_frozen_conventions.frozen`): ten orbitals, four
occupied, explicit 1-3 and 5-6, the rest one shift per side.
"""
import types

import numpy as np
import pytest

import src.gradients.gwbse.conventions as conventions
from src.gradients.gwbse.conventions import ConventionsLost
from tests.test_frozen_conventions import frozen, rotation

NORB, EXPLICIT = 10, (1, 2, 3, 5, 6)
#: the weight each of the pair takes of the other: propynal's 25 and 26
MIX = 0.44


def at(monkeypatch, t):
    """A stand-in geometry whose orbitals overlap the keys by `t`."""
    monkeypatch.setattr(conventions, 'body_overlap', lambda *a: t)
    mol = types.SimpleNamespace(atom_coords=lambda: np.ones((1, 3)))
    mf = types.SimpleNamespace(mo_coeff=np.eye(NORB))
    return mol, mf


def test_a_mixed_explicit_pair_names_the_remedy(monkeypatch):
    c = frozen(explicit=EXPLICIT, norb=NORB)
    mol, mf = at(monkeypatch, rotation(NORB, 5, 6, MIX))
    with pytest.raises(ConventionsLost) as lost:
        c.at(mol, mf)
    assert lost.value.mixing == ()
    assert lost.value.diagonal_swap == (5, 6)
    assert 'Explicit orbitals [5, 6]' in str(lost.value)
    assert 'quasiparticle Hamiltonian' in str(lost.value)


def test_a_mix_with_an_outside_orbital_is_no_diagonal_swap(monkeypatch):
    c = frozen(explicit=EXPLICIT, norb=NORB)
    mol, mf = at(monkeypatch, rotation(NORB, 6, 7, MIX))
    with pytest.raises(ConventionsLost) as lost:
        c.at(mol, mf)
    assert lost.value.diagonal_swap == ()
    with pytest.raises(ConventionsLost):
        c.set_at(mol, mf)
    with pytest.raises(ConventionsLost):
        c.rebuild(mol, mf)


def test_with_groups_the_partner_is_absorbed_instead(monkeypatch):
    c = frozen(groups=((1, 2),), explicit=EXPLICIT, norb=NORB)
    mol, mf = at(monkeypatch, rotation(NORB, 5, 6, MIX))
    with pytest.raises(ConventionsLost) as lost:
        c.at(mol, mf)
    assert lost.value.diagonal_swap == ()
    assert lost.value.mixing == (((5,), (6,)), ((6,), (5,)))


def test_a_rebuild_reads_the_set_through_one_span(monkeypatch):
    c = frozen(explicit=EXPLICIT, norb=NORB)
    c.window = EXPLICIT
    mol, mf = at(monkeypatch, rotation(NORB, 5, 6, MIX))
    view = c.set_at(mol, mf)
    assert sorted(int(p) for p in view.qp_set) == list(EXPLICIT)
    carried = c.rebuild(mol, mf)
    assert carried['explicit'] == EXPLICIT and carried['window'] == EXPLICIT
    # the same orbitals swapped whole are matched one by one, as before
    swapped = rotation(NORB, 5, 6, 1.0 - 1e-3)
    mol, mf = at(monkeypatch, swapped)
    assert c.at(mol, mf).index(5) == 6
