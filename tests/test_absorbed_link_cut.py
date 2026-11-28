"""A frozen group that mixed on a walk with an orbital the reference cut will
not admit (aniline_sapp S1, LRC-wPBEh, def2-TZVPP).

The walk refused a step where explicit orbital 47, the edge of group
[25-47], mixed with outside orbital 48. The refreeze absorbed [25..49], but
the refrozen reference's pole condition sent 48 and 49 out again. The group
holds the LUMO 25, so it was no unit there, and only 48 and 49 left. That
rebuilt exactly the partition that refused, and the walk collapsed its trust
radius at the same edge.

  - the refusal names the slots of the unit that mixed beside their partners
    (`ConventionsLost.links`), `absorb` keeps them (`absorbed_links`) and a
    record carries them;
  - where the reference cut takes a partner, its edge leaves with it, one
    way, and the window rule closes the cut (`linked_edges_leave`,
    `QuasiparticleSet.demote_beyond_reach`): the aniline cut becomes
    [47, 48, 49], group [25..46], flagged 'qp_absorbed_link_left'; the LUMO
    never leaves;
  - a walk whose refreeze rebuilds the units that refused ends at once, not
    converged, flagged 'convention_refreeze_reproduced_refusal', with no
    rejected step (Cartesian walker and geomeTRIC alike).
"""
import types
import warnings

import numpy as np
import pytest

import src.gradients.gwbse.conventions as conventions
import src.gradients.gwbse.qp_set as qp_set
from src.gradients.gwbse.conventions import ConventionsLost, FrozenConventions
from src.gradients.gwbse.qp_set import (QuasiparticleSet, frontier_kept,
                                        grown_with_groups, linked_edges_leave)
from tests.test_frozen_conventions import frozen, rotation
from tests.test_walk_convention_events import (EXPLICIT, GROUP, MIX, NORB,
                                               PARTNER, CrossingSpring, run,
                                               spring, water)  # noqa: F401

#: aniline: HOMO 24, LUMO 25; the absorbed group and the pole cut of that walk
NOCC, ABSORBED, CUT = 25, set(range(25, 50)), {48, 49}
EPS = np.linspace(-1.0, 2.0, 60)
MEMBERS = list(range(0, 50))


def aniline_cut(links):
    whole = grown_with_groups(CUT, MEMBERS, [ABSORBED], EPS, NOCC)
    kept = frontier_kept(whole, MEMBERS, NOCC, EPS)
    out = grown_with_groups(CUT, MEMBERS, [ABSORBED], EPS, NOCC, kept=kept)
    return linked_edges_leave(out, MEMBERS, [ABSORBED], links, EPS, NOCC,
                              kept=kept), kept


# ------------------------------------------------------- the reference cut
def test_absorbed_pair_not_split_by_reference_cut():
    (out, left), kept = aniline_cut([({47}, {48})])
    explicit = set(MEMBERS) - set(out)
    assert kept == {25}
    assert (47 in explicit) == (48 in explicit), sorted(out)
    assert sorted(out) == [47, 48, 49] and left == {47: 48}
    assert explicit & ABSORBED == set(range(25, 47))


def test_without_links_the_cut_is_the_one_it_was():
    (out, left), _ = aniline_cut([])
    assert sorted(out) == [48, 49] and left == {}


def test_a_link_with_its_partner_kept_moves_nothing():
    (out, left), _ = aniline_cut([({30}, {31})])
    assert sorted(out) == [48, 49] and left == {}


def test_the_frontier_never_leaves_by_a_link():
    (out, left), _ = aniline_cut([({25, 47}, {48})])
    assert 25 not in out and 47 in out and set(left) == {47}


def test_demote_beyond_reach_takes_the_edge_with_its_partner(monkeypatch):
    """The cut as the chain's reference takes it: the pole condition's
    window cut stubbed to [48, 49], the conventions holding the absorbed
    group and its link."""
    monkeypatch.setattr(qp_set, 'window_cut',
                        lambda *a, **k: [(48, None), (49, None)])
    reopened = {}
    conv = types.SimpleNamespace(
        absorbed=(tuple(sorted(ABSORBED)),), group_promoted={},
        carried_subspaces=(), absorbed_links=(((47,), (48,)),),
        reopen=lambda view, keep: reopened.update(keep=list(keep)))
    view = types.SimpleNamespace(qp_set=np.array(MEMBERS),
                                 index=lambda s: int(s))
    chain = types.SimpleNamespace(
        qp_beyond_reach='outside', residue_route='sop', resolved=view,
        conventions=conv, nocc=NOCC, outside_scissor='curve')
    fake = types.SimpleNamespace(
        chain=chain, qp_kw=lambda: {'scissor': None, 'w0': None,
                                    'sop_poles': None})
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter('always')
        out = QuasiparticleSet.demote_beyond_reach(fake, EPS)
    assert list(out) == [47, 48, 49]
    assert reopened['keep'] == list(range(0, 47))
    text = ' '.join(str(w.message) for w in got)
    assert 'explicit orbital(s) [47] mixed on the walk' in text


# ------------------------------------------------------ the refusal's links
def test_a_mix_names_the_slot_that_mixed(monkeypatch):
    c = frozen(groups=(GROUP,), explicit=EXPLICIT, norb=NORB)
    mol = types.SimpleNamespace(atom_coords=lambda: np.ones((1, 3)))
    mf = types.SimpleNamespace(mo_coeff=np.eye(NORB))
    monkeypatch.setattr(conventions, 'body_overlap',
                        lambda *a: rotation(NORB, 6, 7, MIX))
    with pytest.raises(ConventionsLost) as exc:
        c.at(mol, mf)
    assert exc.value.mixing == ((GROUP, (7,)),)
    assert exc.value.links == (((6,), (7,)),)
    assert c.absorb(exc.value.mixing, exc.value.links)
    assert c.absorbed_links == (((6,), (7,)),)
    assert c.links_at_keys() == (((6,), (7,)),)
    assert not c.absorb(exc.value.mixing, exc.value.links)
    # a record carries the links; one written before them reads None
    record = dict(c.to_record(), key_coords=None)   # no molecule to rebuild
    again = FrozenConventions.from_record(record, mol)
    assert again.absorbed_links == (((6,), (7,)),)
    record.pop('absorbed_links')
    assert FrozenConventions.from_record(record, mol).absorbed_links is None
    assert 'absorbed_links' not in frozen().to_record()


@pytest.mark.parametrize('inner', [0.0, 0.3, 0.45, 0.5])
def test_a_leak_spread_by_a_rotation_inside_the_group_names_its_slots(
        monkeypatch, inner):
    """Slot 6 mixes with outside orbital 7 (0.35) after slots 5 and 6
    rotated into each other inside the group by `inner`: from 0.45 on no
    slot's largest overlap is the weak orbital (the aniline walk, where
    the link was empty and the edge never left). The slots holding the leak
    are named, and every one of them is in the group."""
    c = frozen(groups=((4, 5, 6),), explicit=(1, 2, 3, 4, 5, 6), norb=NORB)
    t = rotation(NORB, 5, 6, inner) @ rotation(NORB, 6, 7, 0.35)
    monkeypatch.setattr(conventions, 'body_overlap', lambda *a: t)
    with pytest.raises(ConventionsLost) as exc:
        c.at(types.SimpleNamespace(atom_coords=lambda: np.ones((1, 3))),
             types.SimpleNamespace(mo_coeff=np.eye(NORB)))
    assert exc.value.mixing == (((4, 5, 6), (7,)),)
    (edges, partners), = exc.value.links
    assert partners == (7,) and 6 in edges and set(edges) <= {5, 6}
    assert (5 in edges) == (inner >= 0.3)


def test_a_new_link_on_an_absorbed_pair_grows_the_absorption():
    c = frozen(groups=(GROUP,), explicit=EXPLICIT, norb=NORB)
    assert c.absorb((((5, 6), (7,)),))
    assert not c.absorb((((5, 6), (7,)),))
    assert c.absorb((((5, 6), (7,)),), (((6,), (7,)),))


# -------------------------------------------- a refreeze that undoes itself
class UndoingSpring(CrossingSpring):
    """A spring whose refreeze rebuilds the conventions that refused, as the
    aniline reference cut did: what was absorbed is recorded and nothing else
    changes."""

    @property
    def conventions(self):
        return self.conv

    def refreeze(self, mol, mf=None):
        out = UndoingSpring(mol, self.target, self.mixing, self.holder,
                            refrozen=self.refrozen + 1)
        out.conv.absorbed = self.conv.absorbed_at_keys()
        return out


@pytest.mark.parametrize('walker', ['cartesian', 'geometric'])
def test_a_refreeze_that_rebuilds_the_refusal_ends_the_walk(
        water, walker, tmp_path, monkeypatch):
    if walker == 'geometric':
        pytest.importorskip('geometric')
    import src.properties.optimize as optimize_module
    flagged, flag = [], optimize_module.flag
    monkeypatch.setattr(optimize_module, 'flag',
                        lambda name, *a, **k: (flagged.append(name),
                                               flag(name, *a, **k))[1])
    start, minimum, holder = water
    s = UndoingSpring(start, spring(water, MIX).target, MIX, holder)
    _, info = run(walker, s, start, tmp_path)
    assert not info['converged']
    assert 'are the ones that refused' in info['status']
    assert 'RefreezeReproducedRefusal' in info['status']
    events = info['convention_refreezes']
    assert len(events) == 1 and events[0]['refrozen'] is False
    assert info['final_surface'] is s
    assert info['rejected'] == 0
    assert flagged.count('convention_refreeze_reproduced_refusal') == 1


# ------------------------------------- the composed --ground rpa surface
def composed_with(conv):
    """An `RPABSESurface` (E_0^dRPA + Omega) whose excited half holds
    `conv`, as a refreeze of the composed surface leaves it."""
    from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
    surface = object.__new__(RPABSESurface)
    surface.excited = types.SimpleNamespace(conventions=conv)
    return surface


@pytest.mark.parametrize('undone', [True, False])
def test_the_composed_surface_is_judged_by_its_excited_half(undone):
    # a walk on --ground rpa reads the rebuilt conventions off the composed
    # surface's excited half (`driven_chain`), as a dft walk reads them off
    # its chain: the refusal that the rebuild reproduced is seen there
    from src.properties.optimize import reproduces_refusal
    old = frozen(groups=(GROUP,), explicit=EXPLICIT, norb=NORB)
    exc = ConventionsLost('refused', mixing=(((5, 6), (7,)),),
                          conventions=old)
    # rebuilt with the units that refused, or with the partner in the group
    grown = GROUP + (PARTNER,)
    new = (frozen(groups=(GROUP,), explicit=EXPLICIT, norb=NORB) if undone
           else frozen(groups=(grown,), explicit=EXPLICIT + (PARTNER,),
                       norb=NORB))
    assert reproduces_refusal(exc, composed_with(new)) is undone
