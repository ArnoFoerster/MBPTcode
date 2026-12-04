"""The solvation loop rebuilds a surface it cannot read at one geometry
(src.environments.solvation_loop, "A surface lost at one geometry").

WHAT BREAKS IF THIS FAILS. A GW-BSE state model freezes its orbital
conventions on its first call, in S0's equilibrium charges; the loop then
hands it the mean field of the state's own charges at the same nuclei. Where
that reaction field mixes near-degenerate orbitals across frozen units (a
charge-transfer state's field moving donor and acceptor levels), the chain
refuses (`ConventionsLost`), the loop let it through, and every rank aborted
with no record. Now the loops of `vertical_energies` (and a solvated
surface's at its first geometry) call the model's `refreeze_here(exc)`:

- rebuilt: the cycle is evaluated again in the same charges, the loop's G
  test starts again (two cycles on the rebuilt surface), the event is in
  `refreezes` and flagged 'solvation_loop_refrozen' (SolvationRefrozen);
- not rebuildable, or the rebuilt surface raising again: the loop ends at
  its last cycle, not converged, flagged 'solvation_loop_refreeze_failed',
  its events recorded; nothing is raised;
- an exception the model does not know (refreeze_here None), a model with
  no refreeze_here, or a loop not asked to refreeze: raised as before;
- refreeze with a checkpoint is refused.

`GWBSEState.refreeze_here` absorbs the orbitals the refusal names into the
frozen conventions, drops the chain for the next call to build afresh with
them in one group, and answers None for any other exception. A refusal it
can absorb nothing from -- one naming no partner (a set with no
quasiparticle-Hamiltonian groups, scheme D: acrolein and para-nitroaniline
in water, whose emission loops stopped there) or one whose orbitals are
already one group -- drops the chain all the same, the groups carried and
none added ('grew' False).

The toy: one site, q = -k d; one state of energy E0 + q d whose surface is
frozen in the charges of the call that builds it and refuses any call whose
charges differ from those by more than `reach`; each rebuild moves E0 by
JUMP. Before the fix the loop raised the toy's refusal.

Run: python -m pytest -q tests/test_solvation_loop_refreeze.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.Base.step_failed import StepFailed
from src.environments import solvation_loop as sl
from src.gradients.gwbse.conventions import ConventionsLost, FrozenConventions
from src.gradients.gwbse.state_model import GWBSEState

from test_solvation_loop_starts import Field, Result

NUMERICS = Numerics()
#: Hartree: how far each rebuild moves the toy state's energy.
JUMP = 1e-3


class Lost(StepFailed):
    """The toy surface cannot be read in these charges."""


class Frozen:
    """One state (E0, d) in the charges of h, frozen at the charges of its
    first call (module docstring). rebuilds: how many refreezes succeed
    (None: all); broken: the rebuilt surface refuses at once too."""

    def __init__(self, d=0.5, reach=0.05, rebuilds=None, broken=False):
        self.d, self.reach, self.rebuilds = d, reach, rebuilds
        self.broken, self.frozen_at, self.built = broken, None, 0
        self.numerics = NUMERICS

    def __call__(self, h, e):
        q = float(h[0, 0])
        if self.broken and self.built:
            raise Lost('the rebuilt surface refuses too')
        if self.frozen_at is None:
            self.frozen_at = q
        elif abs(q - self.frozen_at) > self.reach:
            raise Lost(f'frozen at {self.frozen_at:.4f}, asked at {q:.4f}')
        return Result(self.built * JUMP + q * self.d + e,
                      np.array([[self.d]]))

    def refreeze_here(self, exc):
        if not isinstance(exc, Lost):
            return None
        if self.rebuilds is not None and self.built >= self.rebuilds:
            return {'refrozen': False, 'reason': 'nothing to absorb'}
        self.built += 1
        self.frozen_at = None
        return {'refrozen': True, 'absorbed': [[1, 2]]}


def loop(model, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = sl.equilibrate(model, Field(), q0=np.array([-0.02]), **kw)
    return r, [x for x in w if issubclass(x.category, sl.SolvationRefrozen)]


def names(r):
    return [f['flag'] for f in r.flags]


def test_a_lost_surface_is_rebuilt_and_the_loop_converges_there():
    model = Frozen()
    r, warned = loop(model, refreeze=True)
    assert r.converged and model.built >= 1
    # the fixed point of the rebuilt surface: q = -d, G = JUMP*built - d^2/2
    assert r.q[0] == pytest.approx(-0.5, abs=1e-6)
    assert r.energy == pytest.approx(model.built * JUMP - 0.125, abs=1e-8)
    events = r.refreezes
    assert len(events) == model.built and all(e['refrozen'] for e in events)
    assert events[0]['absorbed'] == [[1, 2]] and events[0]['cycle'] >= 2
    assert 'Lost: frozen at' in events[0]['lost']
    assert names(r).count('solvation_loop_refrozen') == len(events)
    assert len(warned) == len(events)
    # G is tested again from the rebuild on: two cycles on the last surface
    last = events[-1]['cycle']
    assert r.history[-1][0] >= last + 1


def test_a_surface_that_cannot_be_rebuilt_ends_the_loop_flagged():
    r, warned = loop(Frozen(rebuilds=0), refreeze=True)
    assert not r.converged and np.isfinite(r.energy)
    assert r.refreezes[0]['refrozen'] is False
    assert r.refreezes[0]['reason'] == 'nothing to absorb'
    assert names(r) == ['solvation_loop_refreeze_failed'] and len(warned) == 1
    # the last cycle that evaluated: the first, at the start charges
    assert r.q[0] == pytest.approx(-0.02) and len(r.history) == 1


def test_a_rebuilt_surface_that_raises_again_ends_the_loop_flagged():
    r, _ = loop(Frozen(broken=True), refreeze=True)
    assert not r.converged and np.isfinite(r.energy)
    event = r.refreezes[0]
    assert event['refrozen'] is False and event['failed'].startswith('Lost:')
    assert names(r) == ['solvation_loop_refreeze_failed']


def test_without_refreeze_the_loss_is_raised():
    with pytest.raises(Lost):
        loop(Frozen())


def test_an_exception_the_model_does_not_know_is_raised():
    class Other(Frozen):
        def refreeze_here(self, exc):
            return None
    with pytest.raises(Lost):
        loop(Other(), refreeze=True)

    class NoRebuild:
        """A model with no refreeze_here."""
        numerics = NUMERICS

        def __init__(self):
            self.inner = Frozen()

        def __call__(self, h, e):
            return self.inner(h, e)
    with pytest.raises(Lost):
        loop(NoRebuild(), refreeze=True)


def test_refreeze_with_a_checkpoint_is_refused(tmp_path):
    with pytest.raises(ValueError, match='keeps no checkpoint'):
        sl.equilibrate(Frozen(), Field(), q0=np.array([-0.02]), refreeze=True,
                       checkpoint=str(tmp_path / 'loop.json'))


def test_vertical_energies_rebuild_the_states_surface():
    """The equilibrium loop of the state (and its non-equilibrium loop)
    rebuild; the vertical's result says so by loop. Before the fix the
    toy's refusal left vertical_energies."""
    class Ground:
        numerics = NUMERICS

        def __call__(self, h, e):
            return Result(float(h[0, 0]) * 0.1 + e, np.array([[0.1]]))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v = sl.vertical_energies(Ground, Frozen, Field(), numerics=NUMERICS)
    assert v['converged'] and v['refreezes']['eq_state']
    assert all(e['refrozen'] for e in v['refreezes']['eq_state'])
    assert 'solvation_loop_refrozen' in v['flags']['eq_state']
    assert 'eq_ground' not in v['refreezes']


def gwbse_model(chain):
    """A singlet GWBSEState with `chain` after its first call, built
    without a mean field (refreeze_here reads none)."""
    model = GWBSEState.__new__(GWBSEState)
    model.mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    model.spin, model.state, model.chain = 'singlet', 1, chain
    model._owns_chain, model._handover, model._absorbed = False, None, ()
    model._first, model._last = (np.zeros(1), 0.0), 'x'
    # E_0 is E_KS: no dRPA ground chain to drop with the excited one
    model.ground, model.ground_chain, model._owns_ground = 'dft', None, True
    return model


def test_the_gwbse_model_absorbs_and_drops_its_chain():
    conventions = FrozenConventions()
    chain = SimpleNamespace(conventions=conventions,
                            follower=SimpleNamespace(following=lambda: None))
    model = gwbse_model(chain)
    exc = ConventionsLost('lost', mixing=[((4,), (2, 3))],
                          conventions=conventions)
    event = model.refreeze_here(exc)
    assert event == {'refrozen': True, 'grew': True, 'absorbed': [[2, 3, 4]]}
    assert conventions.absorbed == ((2, 3, 4),)
    assert model.chain is None and model._absorbed == ((2, 3, 4),)
    assert model._first is None and model._last is None and model.state == 1
    assert model._owns_chain
    assert model.freezes_on_first_call
    # the same refusal again grows nothing: rebuilt all the same, the group
    # carried and none added
    model.chain = chain
    again = model.refreeze_here(exc)
    assert again == {'refrozen': True, 'grew': False, 'absorbed': [[2, 3, 4]]}
    assert model.chain is None and model._absorbed == ((2, 3, 4),)
    # a refusal naming no partner (scheme D): rebuilt, nothing added
    model.chain = chain
    bare = ConventionsLost('lost', mixing=(), conventions=conventions)
    assert model.refreeze_here(bare) == {'refrozen': True, 'grew': False,
                                         'absorbed': [[2, 3, 4]]}
    assert model.chain is None
    # not a convention event, or no chain yet: not the model's to answer
    assert model.refreeze_here(Lost('x')) is None
    model.chain = None
    assert model.refreeze_here(exc) is None


class Key:
    """The toy surface: frozen at the charges of its first call, at most
    `reach` from them; `built` rebuilds behind it."""

    def __init__(self, built=0, reach=0.05):
        self.built, self.reach, self.frozen_at = built, reach, None


class OnSurface:
    """A toy state model on a surface fixed by its `Key` (`surface_key`),
    moved with `at` as a GW-BSE model is, rebuilding the key in place where
    a call cannot read it (`refreeze_here`)."""

    lr_environment = None
    numerics = NUMERICS

    def __init__(self, key=None, d=0.5):
        self.chain, self.d = key, d

    @property
    def surface_key(self):
        return self.chain

    @property
    def freezes_on_first_call(self):
        return self.chain is None

    def at(self, mol, make_scf=None, env=None):
        return OnSurface(self.chain, self.d)

    def __call__(self, h, e):
        q = float(h[0, 0])
        if self.chain is None:
            self.chain = Key()
        if self.chain.frozen_at is None:
            self.chain.frozen_at = q
        elif abs(q - self.chain.frozen_at) > self.chain.reach:
            raise Lost(f'frozen at {self.chain.frozen_at:.4f}, asked at {q:.4f}')
        return Result(self.chain.built * JUMP + q * self.d + e,
                      np.array([[self.d]]))

    def refreeze_here(self, exc):
        if not isinstance(exc, Lost):
            return None
        self.chain = Key(self.chain.built + 1, self.chain.reach)
        return {'refrozen': True, 'absorbed': [[1, 2]]}


class Ground:
    numerics = NUMERICS

    def __call__(self, h, e):
        return Result(float(h[0, 0]) * 0.1 + e, np.array([[0.1]]))


def walk_surface():
    """A solvated surface whose first model is built once and moved, as
    `state_specific.gwbse_states` builds a walk's."""
    from src.gradients.solvated_surface import SolvatedSurface
    first = []

    def make_state(m, field):
        if first:
            return first[0].at(m)
        first.append(OnSurface())
        return first[0]
    return SolvatedSurface(H2, lambda m: Field(), make_state,
                           make_ground=lambda m, f: Ground(),
                           numerics=NUMERICS), first


H2 = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
H2_MOVED = gto.M(atom='H 0 0 0; H 0 0 0.76', basis='sto-3g', verbose=0)


def test_a_walks_first_evaluation_rebuilds_its_surface_there():
    """The walk's first loop (at R0, S1's own field) loses the surface
    frozen in S0's charges: rebuilt there, flagged in the surface's log, and
    every later geometry stands on the rebuilt surface (its surface_key).
    Before the fix the first evaluation raised."""
    surf, first = walk_surface()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e0 = surf.total_energy(H2)
    r = surf.last['result']
    assert r.converged and r.refreezes and first[0].chain.built >= 1
    assert e0 == pytest.approx(first[0].chain.built * JUMP - 0.125, abs=1e-8)
    assert 'solvation_loop_refrozen' in surf.flags_at(H2)
    assert surf._surface_key is first[0].chain
    # the next geometry: the moved model on the rebuilt surface, not refused
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        surf.total_energy(H2_MOVED)
    assert surf.last['state'].surface_key is first[0].chain
    assert not surf.last['result'].refreezes


def test_a_later_geometry_leaves_the_loss_to_the_walker():
    """Past the surface's first geometry a lost surface is the walker's
    (`optimize.convention_refreeze`): raised, not rebuilt in the loop."""
    surf, first = walk_surface()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        surf.total_energy(H2)
    first[0].chain.frozen_at += 1.0
    with pytest.raises(Lost):
        surf.total_energy(H2_MOVED)


def test_the_gwbse_model_takes_groups_in_at_its_first_chain():
    """`absorbed` of a new GWBSEState are the groups its first chain takes
    in (what a walk from R0 starts with after the vertical rebuilt there)."""
    from pyscf import scf

    def make_scf(m):
        mf = scf.RHF(m)
        mf.conv_tol_grad = 1e-10
        return mf
    model = GWBSEState(H2, make_scf, 'singlet', numerics=NUMERICS,
                       absorbed=[[3, 4], (6, 7, 8)])
    assert model._absorbed == ((3, 4), (6, 7, 8))
    assert GWBSEState(H2, make_scf, 'singlet', numerics=NUMERICS)._absorbed == ()


def test_the_s1_walk_from_r0_starts_from_the_verticals_groups():
    """`Run.vert_absorbed`: the groups every refrozen loop of the state's
    vertical absorbed at R0, overlapping ones merged; nothing for another
    state, another geometry, or a vert without refreezes."""
    from src.photophysics.stages import Run
    record = {'loop_refreezes': {'S1': {
        'eq_state': [{'refrozen': True, 'absorbed': [[102, 103, 104]]},
                     {'refrozen': False, 'reason': 'x'}],
        'neq_state': [{'refrozen': True,
                       'absorbed': [[104, 105], [117, 118]]}]}}}
    run = SimpleNamespace(mol0=H2, store=SimpleNamespace(has=lambda n: True),
                          read=lambda n: record)
    assert Run.vert_absorbed(run, ('singlet', 0), H2) == (
        (102, 103, 104, 105), (117, 118))
    assert Run.vert_absorbed(run, ('triplet', 0), H2) == ()
    assert Run.vert_absorbed(run, ('singlet', 0), H2_MOVED) == ()
    run.read = lambda n: {}
    assert Run.vert_absorbed(run, ('singlet', 0), H2) == ()
