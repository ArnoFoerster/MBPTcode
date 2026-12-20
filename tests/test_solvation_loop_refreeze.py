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
- a loop with a checkpoint keeps its events and the model's rebuilt surface
  in it, so a loop stopped before or after a rebuild and resumed is the
  uninterrupted one, its events and flags included; `vertical_energies`
  takes a checkpoint per loop and a relaunch iterates no finished loop
  again. Before, refreeze with a checkpoint was refused, and a vertical's
  loops kept none.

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
JUMP. The loop does not raise the toy's refusal.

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

from src.Base.factorization.separable_ri import UnrepresentedOrbitals
from src.Base.numerics.numerics import Numerics
from src.Base.stability_record import record_min_eig_amb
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


def test_a_rebuild_refused_for_unrepresented_orbitals_ends_the_loop_flagged():
    """The rebuilt surface's factors miss an orbital density and cannot grow
    (`UnrepresentedOrbitals`, not a `StepFailed`): the loop ends at its last
    cycle with a record, as for a rebuilt surface that raises again."""
    class Unrepresented(Frozen):
        def __call__(self, h, e):
            if self.built:
                raise UnrepresentedOrbitals('missed', [3], np.full(8, 0.1))
            return super().__call__(h, e)

    r, _ = loop(Unrepresented(), refreeze=True)
    assert not r.converged and np.isfinite(r.energy)
    event = r.refreezes[0]
    assert event['refrozen'] is False
    assert event['failed'].startswith('UnrepresentedOrbitals:')
    assert names(r) == ['solvation_loop_refreeze_failed']


def test_the_history_carries_min_eig_amb_of_each_cycle():
    """The lowest min eig(A - B) of a cycle's BSE solves (Ha) is the fourth
    entry of its history row; None where the cycle measured none."""
    class Measuring(Frozen):
        def __call__(self, h, e):
            out = super().__call__(h, e)
            record_min_eig_amb(0.30 + float(h[0, 0]))
            record_min_eig_amb(0.25)
            return out

    r, _ = loop(Measuring(), refreeze=True)
    assert r.converged and len(r.history) > 2
    assert all(len(row) == 4 for row in r.history)
    # the first cycle's charges are -0.02: min(0.25, 0.28)
    assert r.history[0][3] == pytest.approx(0.25)
    assert all(row[3] <= 0.25 for row in r.history)
    plain, _ = loop(Frozen(), refreeze=True)
    assert [row[3] for row in plain.history] == [None] * len(plain.history)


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


#: The nuclei a toy checkpoint is keyed by.
TOY_MOL = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)


class Kept(Frozen):
    """The toy with a checkpoint: where its surface froze and how often it
    was rebuilt."""

    mol = TOY_MOL

    def checkpoint(self):
        return {'frozen_at': self.frozen_at, 'built': self.built}

    def restore(self, saved):
        self.frozen_at, self.built = saved['frozen_at'], int(saved['built'])

    def identity(self):
        return {'model': 'toy', 'd': self.d, 'reach': self.reach}


class KeptField(Field):
    def identity(self):
        return {'medium': 'toy'}


class Stop(Exception):
    """The stand-in for a job killed at its walltime."""


def stopped_at(n, seen=None):
    """A loop log that stops the run as cycle n is logged (before its
    checkpoint is written: the relaunch starts at cycle n)."""
    def log(text):
        if seen is not None:
            seen.append(text)
        if text.startswith('solvation cycle ') and int(
                text.split()[2].rstrip(':')) == n:
            raise Stop
    return log


def kept_loop(model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sl.equilibrate(model, KeptField(), q0=np.array([-0.02]),
                              refreeze=True, **kw)


@pytest.mark.parametrize('when', ['before', 'after'])
def test_a_loop_stopped_around_a_rebuild_resumes_on_its_surface(tmp_path, when):
    whole_model = Kept()
    whole = kept_loop(whole_model)
    rebuilt = whole.refreezes[0]['cycle']
    # stopped as the rebuild's cycle starts, or the cycle after it
    stop = rebuilt if when == 'before' else rebuilt + 1
    path = str(tmp_path / 'loop.json')
    with pytest.raises(Stop):
        kept_loop(Kept(), checkpoint=path, log=stopped_at(stop))
    resumed_model = Kept()
    seen = []
    part = kept_loop(resumed_model, checkpoint=path, log=stopped_at(0, seen))
    # the relaunch starts at the cycle it stopped in, on the surface the
    # stopped loop stood on
    assert seen[0].startswith(f'solvation cycle {stop}:')
    assert part.history == whole.history
    assert part.refreezes == whole.refreezes
    assert names(part) == names(whole)
    assert part.energy == whole.energy and np.array_equal(part.q, whole.q)
    assert part.converged and resumed_model.built == whole_model.built


def test_vertical_energies_resume_by_loop(tmp_path):
    """Stopped in the non-equilibrium loop of the state, a relaunch solves
    the finished loops (S0's and the state's equilibrium) once each in
    their last charges and resumes the stopped one at its cycle."""
    class Ground:
        numerics = NUMERICS
        mol = TOY_MOL

        def __call__(self, h, e):
            return Result(float(h[0, 0]) * 0.1 + e, np.array([[0.1]]))

        def checkpoint(self):
            return {}

        def restore(self, saved):
            pass

        def identity(self):
            return {'model': 'toy ground'}

    calls = []

    class Counted(Ground):
        def __call__(self, h, e):
            calls.append(1)
            return super().__call__(h, e)

    def run(log=None):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return sl.vertical_energies(
                Counted, Kept, KeptField(), numerics=NUMERICS, log=log,
                checkpoint_of=lambda loop: str(tmp_path / f'{loop}.json'))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        whole = sl.vertical_energies(Ground, Kept, KeptField(),
                                     numerics=NUMERICS)
    n_eq = len(whole['loops']['eq_ground'].history)
    n_x = len(whole['loops']['eq_state'].history)
    n_neq = len(whole['loops']['neq_state'].history)
    assert n_eq >= 2 and n_x > 2 and n_neq > 2
    # stopped in the second cycle of the state's non-equilibrium loop
    lines = []

    def stop(text):
        lines.append(text)
        if len(lines) == n_eq + n_x + 2:
            raise Stop
    with pytest.raises(Stop):
        run(stop)
    calls.clear()
    again = run()
    for loop in ('eq_ground', 'eq_state', 'neq_state', 'neq_ground'):
        assert again['loops'][loop].history == whole['loops'][loop].history
    assert again['G'] == whole['G'] and again['refreezes'] == whole['refreezes']
    assert again['flags'] == whole['flags']
    # S0's: S0's equilibrium loop, finished, solved once in its last
    # charges; its loop in the state's slow charges, not reached before the
    # stop, runs whole: its gas-phase start and every cycle
    n_neq0 = len(whole['loops']['neq_ground'].history)
    assert len(calls) == 1 + (1 + n_neq0)


def test_vertical_energies_rebuild_the_states_surface():
    """The equilibrium loop of the state (and its non-equilibrium loop)
    rebuild; the vertical's result says so by loop, and the toy's refusal
    does not leave vertical_energies."""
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
    The first evaluation does not raise."""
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
