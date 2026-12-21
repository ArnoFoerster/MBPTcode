"""An explicit orbital at the edge of a set with no quasiparticle-Hamiltonian
group that rotates into an orbital outside the set (aniline_sapp S1, A_sw,
def2-TZVPP).

Orbital 43 had left the set without a quasiparticle; at the walk's minimum
explicit orbital 42 rotated into it (0.54 / 0.46 within 1.1e-2 bohr). With no
group to absorb into, the refusal named nothing, `convention_refreeze` had
nothing to rebuild, and every step of the refreeze pass was refused at the
same edge until its trust radius collapsed.

  - the refusal keeps the edge link (explicit 42, outside 43) though it names
    no unit to absorb into (`ConventionsLost.links`, `_edge_to_outside`);
  - `absorb` takes the link alone, and `convention_refreeze` rebuilds on it,
    once: the same link again grows nothing and is no refreeze;
  - at the rebuild the edge leaves with its partner, which is no member
    (`linked_edges_leave`), so the pair mixes inside the outside unit;
  - two explicit orbitals that mix, or a set with groups, are as before.
"""
import types

import numpy as np
import pytest

from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.gwbse.qp_set import linked_edges_leave
from src.properties.optimize import convention_refreeze, grows_finite_set
from tests.test_frozen_conventions import displaced, frozen, rotation

EXPLICIT = (1, 2, 3, 5, 6, 7)
EDGE, OUTSIDE = 7, 8
MIX = 0.46


def refused(monkeypatch, conventions, p=EDGE, q=OUTSIDE):
    with pytest.raises(ConventionsLost) as lost:
        conventions.at(*displaced(monkeypatch, rotation(10, p, q, MIX)))
    return lost.value


def test_the_refusal_keeps_the_edge_link(monkeypatch):
    lost = refused(monkeypatch, frozen(explicit=EXPLICIT))
    assert lost.mixing == ()
    assert [(tuple(e), tuple(q)) for e, q in lost.links] == [((EDGE,),
                                                              (OUTSIDE,))]


def test_the_link_alone_refreezes_once(monkeypatch):
    c = frozen(explicit=EXPLICIT)
    lost = refused(monkeypatch, c)
    rebuilt = object()
    surface = types.SimpleNamespace(refreeze=lambda mol: rebuilt)
    assert grows_finite_set(lost, [])
    assert convention_refreeze(surface, None, lost) is rebuilt
    assert c.absorbed_links == (((EDGE,), (OUTSIDE,)),)
    # the same link again grows nothing: no rebuild that would refuse again
    assert convention_refreeze(surface, None, refused(monkeypatch, c)) is None


def test_the_edge_leaves_with_its_partner():
    eps = np.linspace(-1.0, 1.0, 10)
    cut, left = linked_edges_leave(set(), list(EXPLICIT), [],
                                   [({EDGE}, {OUTSIDE})], eps, 4)
    assert cut == {EDGE} and left == {EDGE: OUTSIDE}


def test_two_explicit_orbitals_keep_no_link(monkeypatch):
    lost = refused(monkeypatch, frozen(explicit=EXPLICIT), p=6, q=7)
    assert lost.mixing == () and lost.links == ()


def test_a_set_with_groups_absorbs_as_before(monkeypatch):
    lost = refused(monkeypatch, frozen(groups=((6, 7),), explicit=EXPLICIT))
    assert dict(lost.mixing)[(6, 7)] == (OUTSIDE,)
