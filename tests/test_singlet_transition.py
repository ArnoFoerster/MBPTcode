"""A scheme-B singlet can be chosen by its character, a named transition,
instead of by its index (--singlet-transition; state_model.transition_anchor,
GWBSEState's transition, Declaration.singlet_transition).

WHAT BREAKS IF THIS FAILS. A vertical takes its state by index (--singlet n):
whatever is n-th in S0's equilibrium charges. For para-nitroaniline
(perpendicular) and NPO/benzene in water, scheme B's S2 is a local state
while A''s S2 is the charge-transfer state, which is B's S3, so B - A'
compared two different states (a fixed --singlet 3 worked around it). Now a
named transition (HOMO-k -> LUMO+l, weighted sums allowed) is handed to the
chain as the state its first evaluation is matched against
(`StateFollower.hand_over`): the root that overlaps it most is taken, below
ROOT_FOLLOW_WEIGHT_MIN the choice is refused (`RootFollowingLost`), and the
model records the index it picked.

1. The spec: 'H-k:L+l', '*w' weights, sums by commas or repetition; malformed
   or out-of-range specs are refused.
2. The real matcher (`tracked_root`) on planted Casida roots of known
   character (water STO-3G, as test_root_following_band_rank plants them):
   the index takes root 0, 'H-1:L' takes root 1; a sum takes the root of
   that mixture; a transition no root carries is refused.
3. GWBSEState hands the anchor to its first chain, refuses a chain that
   follows nothing, and records the root picked.
4. The declaration refuses it outside scheme B and leaves its identity as it
   was where it is not set.
5. From the command line to the built model: `--singlet-transition` parsed
   once, held by the declaration, and handed by the run's own scheme-B states
   to the first chain as the anchor, and a chain rebuilt in the loop keeps
   the state it held. The record of such a run:
   tests/test_singlet_transition_vertical.py.

Run: python -m pytest -q tests/test_singlet_transition.py
"""
import types
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf

from src.gradients.gwbse.state_following import (CasidaSolution,
                                                 RootFollowingLost)
from src.gradients.gwbse.state_model import (GWBSEState, parse_transition,
                                             transition_anchor)
from tests.molecules import WATER_AT_ORIGIN
from tests.chain_standin import chain_standin


@pytest.fixture(scope='module')
def mean_field():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    mf.kernel()
    return mol, mf


def chain_of(mol, track='overlap', state=0):
    return chain_standin(track=track, state=state, nroots=3,
                         nocc=mol.nelectron // 2)


def unit(mol, *pairs):
    """The amplitude vector of HOMO-k -> LUMO+l pairs (k, l, w)."""
    nocc = mol.nelectron // 2
    nvir = mol.nao - nocc
    x = np.zeros(nocc * nvir)
    for k, l, w in pairs:
        x[(nocc - 1 - k) * nvir + l] += w
    return x / np.linalg.norm(x)


def roots(mol):
    """Three planted roots: H->L, H-1->L (a little H->L mixed in), H->L+1."""
    r0 = unit(mol, (0, 0, 1.0))
    r1 = unit(mol, (1, 0, 0.98), (0, 0, 0.05))
    r1 -= (r1 @ r0) * r0
    r1 /= np.linalg.norm(r1)
    r2 = unit(mol, (0, 1, 1.0))
    return np.stack([r0, r1, r2], axis=1)


def pick(mol, mf, transition=None, x=None, widen=False):
    chain = chain_of(mol)
    if transition is not None:
        chain.follower.hand_over(transition_anchor(mol, mf, transition))
    x = roots(mol) if x is None else x
    shared = types.SimpleNamespace(mol=mol, mf=mf)
    solution = CasidaSolution(np.arange(x.shape[1], dtype=float), x,
                              np.zeros_like(x), {})
    root, _ = chain.follower.tracked_root(mol, mf, shared, solution, widen=widen)
    return root


def test_the_spec_is_read_and_refused_where_malformed():
    assert parse_transition('H-1:L') == ((1, 0, 1.0),)
    assert parse_transition(['H:L', 'H-1:L+2*0.5']) == ((0, 0, 1.0), (1, 2, 0.5))
    assert parse_transition('H:L,H-1:L') == ((0, 0, 1.0), (1, 0, 1.0))
    for bad in ('HOMO-1:LUMO', 'H-1L', '', 'L:H'):
        with pytest.raises(ValueError):
            parse_transition(bad)


def test_the_anchor_is_the_named_amplitudes(mean_field):
    mol, mf = mean_field
    followed, anchor = transition_anchor(mol, mf, ((1, 0, 1.0),))
    assert followed is anchor
    x = followed[2][:, 0]
    assert np.allclose(x, unit(mol, (1, 0, 1.0))) and not followed[3].any()
    with pytest.raises(ValueError, match='outside the orbitals'):
        transition_anchor(mol, mf, ((40, 0, 1.0),))


def test_the_index_takes_root_0_and_the_transition_its_state(mean_field):
    """Before the option only the index existed: root 0 here."""
    mol, mf = mean_field
    assert pick(mol, mf) == 0
    assert pick(mol, mf, ((1, 0, 1.0),)) == 1
    assert pick(mol, mf, ((0, 1, 1.0),)) == 2


def test_a_weighted_sum_takes_the_root_of_that_mixture(mean_field):
    mol, mf = mean_field
    a = unit(mol, (0, 0, 1.0), (1, 0, 1.0))
    b = unit(mol, (0, 0, 1.0), (1, 0, -1.0))
    x = np.stack([b, a, unit(mol, (0, 1, 1.0))], axis=1)
    assert pick(mol, mf, parse_transition('H:L,H-1:L'), x=x) == 1


def test_a_transition_no_root_carries_is_refused(mean_field):
    mol, mf = mean_field
    with pytest.raises(RootFollowingLost):
        pick(mol, mf, ((2, 1, 1.0),))


def model(transition, track='overlap'):
    held = []
    chain = SimpleNamespace(
        followed=None, track=track, absorb_groups=lambda groups, **kw: None,
        follower=SimpleNamespace(hand_over=held.append))
    m = GWBSEState.__new__(GWBSEState)
    m.mol = gto.M(atom=WATER_AT_ORIGIN, basis='sto-3g', verbose=0)
    m.spin, m.state, m.bse_tda, m.environment = 'singlet', 0, True, None
    m.chain, m._owns_chain, m._handover, m._pivot_floor = None, True, None, None
    m._absorbed, m._tied, m._links = (), (), ()
    m._transition = transition
    m.build_chain = lambda *a, **k: chain
    return m, held


def test_the_model_hands_its_first_chain_the_anchor(mean_field):
    _, mf = mean_field
    m, held = model(((1, 0, 1.0),))
    GWBSEState._chain(m, mf)
    assert len(held) == 1 and np.allclose(held[0][0][2][:, 0],
                                          unit(m.mol, (1, 0, 1.0)))
    m, _ = model(((1, 0, 1.0),), track=None)
    with pytest.raises(ValueError, match='root followed'):
        GWBSEState._chain(m, mf)


def test_the_declaration_refuses_it_outside_scheme_b_and_keeps_the_identity():
    from dataclasses import replace
    from tests.photophysics_cases import declaration
    d = declaration()
    assert d.singlet_transition is None
    assert replace(d, singlet_transition=None).identity() == d.identity()
    from src.photophysics.declaration import DeclarationRefused
    with pytest.raises(DeclarationRefused, match='singlet_transition'):
        replace(d, singlet_transition=((1, 0, 1.0),))


@pytest.mark.parametrize('given, parsed', [
    (('H-1:L',), ((1, 0, 1.0),)),
    (('H:L', 'H-1:L+1*0.5'), ((0, 0, 1.0), (1, 1, 0.5)))])
def test_the_command_line_option_reaches_the_first_chain(tmp_path, given,
                                                         parsed):
    """The option through the declaration and the run's scheme-B states to the
    anchor the model's first chain is handed; the triplet keeps its index."""
    from tests.photophysics_cases import SCHEME_B_RUN, WATER_AUG, run_of
    options = [o for g in given for o in ('--singlet-transition', g)]
    # a basis with a JK fitting set, which the run's own mean field needs
    run = run_of(tmp_path, *SCHEME_B_RUN, *WATER_AUG, '--basis', 'cc-pvdz',
                 *options)
    mol = run.mol_in
    mf = scf.RHF(mol).run()
    assert run.declaration.singlet_transition == parsed
    _, make_state, _ = run.loop
    field = SimpleNamespace(transition_environment=lambda: None)
    state = make_state('singlet')(mol, field)
    held = []
    state.build_chain = lambda *a, **k: SimpleNamespace(
        followed=None, track='overlap', absorb_groups=lambda groups, **kw: None,
        follower=SimpleNamespace(hand_over=held.append))
    state._chain(mf)
    (followed, anchor), = held
    assert followed is anchor
    assert np.allclose(followed[2][:, 0], unit(mol, *parsed))
    assert make_state('triplet')(mol, field)._transition is None


@pytest.mark.parametrize('rebuild', ['loop', 'walk'])
@pytest.mark.parametrize('chosen', [('--singlet-transition', 'H-1:L'),
                                    ('--singlet', '2'),
                                    ('--singlet', '2', '--residues',
                                     'linearized', '--no-qp-hamiltonian')])
def test_a_rebuilt_chain_keeps_the_state_and_not_its_index(
        tmp_path, monkeypatch, chosen, rebuild):
    """A state named by its transition or by its index, on the run's own chain
    builder with planted roots: the chain built after a refreeze, by a loop at
    the same nuclei or by a walk, follows the state the first one held by
    overlap, where two roots stand in the other order in the charges it is
    built in."""
    from src.gradients.gwbse.conventions import ConventionsLost
    from src.photophysics import chain as built
    from tests.photophysics_cases import SCHEME_B_RUN, WATER_AUG, run_of
    monkeypatch.setattr(built, 'surface_of', lambda spec, excitation, m, *a, **k:
                        chain_of(m, state=excitation.root - 1))
    monkeypatch.setattr(built, 'driven_chain', lambda surface: surface)
    # the stand-in resolves no quasiparticle set for the run to carry
    monkeypatch.setattr(built.CarriedQPSet, 'hold', lambda self, held: None)
    run = run_of(tmp_path, *SCHEME_B_RUN, *WATER_AUG, '--basis', 'cc-pvdz',
                 *chosen)
    mol = run.mol_in
    mf = scf.RHF(mol).run()
    state = run.loop[1]('singlet')(
        mol, SimpleNamespace(transition_environment=lambda: None))

    def taken(chain, x):
        solution = CasidaSolution(np.arange(x.shape[1], dtype=float), x,
                                  np.zeros_like(x), {})
        return chain.follower.tracked_root(
            mol, mf, SimpleNamespace(mol=mol, mf=mf), solution, widen=False)[0]
    x = roots(mol)
    first = state._chain(mf)
    assert taken(first, x) == 1
    if rebuild == 'walk':
        state = state.refrozen(mol)
    else:
        assert state.refreeze_here(ConventionsLost(
            'lost', mixing=(), conventions=first.conventions))['refrozen']
    rebuilt = state._chain(mf)
    assert rebuilt is not first
    assert taken(rebuilt, x[:, [1, 0, 2]]) == 0
