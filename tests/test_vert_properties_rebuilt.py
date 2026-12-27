"""The scheme-B vertical's properties in S0's equilibrium charges, on a chain
that can be read there (`photophysics.state_specific.properties_in_s0_charges`,
`photophysics.stages.scheme_b_vertical`).

WHAT BREAKS IF THIS FAILS. The vertical evaluates every property (oscillator
strengths, spin-orbit, couplings) of ONE singlet chain at S0's equilibrium
mean field. That chain is the equilibrium loop's, frozen in the singlet's
own charges. Where S0's reaction field mixes orbitals across its frozen
units, the evaluation raised `ConventionsLost` outside every loop. Nothing
answered it, and every rank aborted with no vert record after about 10 h of
loops (TPA-Ph2CN toluene S1; ACRXTN mCP S1). The
non-equilibrium loop of the same state meets that field in its first cycle,
so the loss is certain once it fires there. Now the surface is rebuilt ONCE
at R0 in S0's equilibrium charges, and the properties are evaluated on that
chain. The record names the chain ('props_chain'), keeps the event under
loop_refreezes[S1]['props'] (read by `Run.vert_absorbed`) and flags
'vert_properties_refrozen'. A second loss raises and names both. Without a
loss nothing changes: the same chain, the same mean field, one evaluation.

The toy has one site, and each state model's chain is frozen at the charges
of its first call. It refuses (a real `ConventionsLost`) any mean field more
than `reach` from those charges. The singlet's own charges lie far from S0's,
so its equilibrium loop refreezes. Its chain then ends frozen near the
singlet's charges, and S0's mean field cannot read it: the fatal path of the
runs.

Run: python -m pytest -q tests/test_vert_properties_rebuilt.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.conventions import ConventionsLost, FrozenConventions
from src.photophysics import stages, state_specific
from src.photophysics.state_specific import (PROPS_ON_EQ_STATE, PROPS_REBUILT,
                                             properties_in_s0_charges)

from test_solvation_loop_starts import Field, Result

NUMERICS = Numerics()
H2 = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
#: a charge the toy's frozen chain still reads
REACH = 0.05
#: the orbitals each toy refusal names: unit slot 4 mixed with 2 and 3
MIXING = [((4,), (2, 3))]


class Chain:
    """Conventions frozen at the charge `frozen_at` (the toy's mean field
    is its charge)."""

    def __init__(self, frozen_at, absorbed=()):
        self.frozen_at, self.conventions = frozen_at, FrozenConventions()
        if absorbed:
            self.conventions.absorb([(g[-1:], g[:-1]) for g in absorbed])

    def read(self, mf):
        if abs(mf.q - self.frozen_at) > REACH:
            raise ConventionsLost(
                f'frozen at {self.frozen_at:.4f}, read at {mf.q:.4f}',
                mixing=MIXING, conventions=self.conventions)
        return self


class Ground:
    """S0: a small density, no chain."""

    numerics = NUMERICS

    def __call__(self, h, e):
        q = float(h[0, 0])
        self.mf = SimpleNamespace(q=q)
        return Result(0.1 * q + e, np.array([[0.1]]))


class State:
    """The singlet: its chain is built at the charges of its first call
    and read in every later one (`GWBSEState`'s first call, `at`,
    `refreeze_here` and `refrozen`, in miniature)."""

    numerics = NUMERICS
    lr_environment = None

    def __init__(self, chain=None, absorbed=(), log=None):
        self.chain, self.absorbed, self.mf = chain, tuple(absorbed), None
        self.log = [] if log is None else log

    @property
    def freezes_on_first_call(self):
        return self.chain is None

    def __call__(self, h, e):
        q = float(h[0, 0])
        self.mf = SimpleNamespace(q=q)
        if self.chain is None:
            self.chain = Chain(q, self.absorbed)
            self.log.append(('built', q))
        self.chain.read(self.mf)
        return Result(0.2 + 1.0 * q + e, np.array([[1.0]]))

    def at(self):
        return State(self.chain, log=self.log)

    def refreeze_here(self, exc):
        if not isinstance(exc, ConventionsLost) or self.chain is None:
            return None
        if not exc.conventions.absorb(exc.mixing):
            return {'refrozen': False,
                    'reason': 'absorbing the orbitals it names grows no group'}
        self.absorbed = exc.conventions.absorbed_at_keys()
        self.chain = None
        return {'refrozen': True,
                'absorbed': [list(g) for g in self.absorbed]}

    def refrozen(self, mol, lr_environment=None):
        self.log.append(('refrozen', mol is not None))
        return State(absorbed=self.chain.conventions.absorbed_at_keys(),
                     log=self.log)


def make_state(log):
    def builder(kind, check_roots=False):
        first = []

        def build(m, field):
            if kind == 'S0':
                return Ground()
            if first:
                return first[0].at()
            first.append(State(log=log))
            return first[0]
        return build
    return builder


def singlet_vertical(log):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return state_specific.vertical(lambda m: Field(), make_state(log),
                                       'singlet', H2, {'numerics': NUMERICS})


def reading(calls):
    """evaluate(chain, mf) of the toy: the chain read at mf, every call
    kept."""
    def evaluate(chain, mf):
        calls.append((chain, mf))
        return ('ev', chain.read(mf).frozen_at, mf.q)
    return evaluate


def test_the_fatal_path_is_reproduced_and_answered():
    """The singlet's loops refreeze, and its equilibrium chain cannot be read
    at S0's mean field: the bare evaluation of before raises. Now the surface
    is rebuilt once there and the properties are read on it."""
    log = []
    r = singlet_vertical(log)
    assert r['refreezes'], 'the toy must refreeze in its loops'
    # reading the chain directly raises (it would abort every rank)
    with pytest.raises(ConventionsLost):
        r['state'].chain.read(r['ground'].mf)
    calls, flags = [], []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ev, which, event = properties_in_s0_charges(r, H2, reading(calls))
    assert which == PROPS_REBUILT
    assert len(calls) == 2 and calls[0][0] is r['state'].chain
    s0_q = float(r['loops']['eq_ground'].q[0])
    # frozen in S0's equilibrium charges, read at that model's mean field
    assert ev == ('ev', pytest.approx(s0_q), pytest.approx(s0_q))
    assert calls[1][0] is not r['state'].chain
    assert log.count(('refrozen', True)) == 1
    assert event['refrozen'] is True and event['lost'].startswith(
        'ConventionsLost: frozen at')
    assert [2, 3, 4] in event['absorbed']
    assert [f['flag'] for f in flags] == ['vert_properties_refrozen']


def test_without_a_loss_nothing_changes():
    """A chain that reads S0's mean field: one evaluation, on that chain at
    S0's equilibrium mean field, no rebuild, no flag, no event."""
    log = []
    r = singlet_vertical(log)
    # the chain frozen where S0's charges are read (no loss)
    r['state'].chain.frozen_at = float(r['ground'].mf.q)
    built = list(log)
    calls, flags = [], []
    with collecting(flags):
        ev, which, event = properties_in_s0_charges(r, H2, reading(calls))
    assert which == PROPS_ON_EQ_STATE and event is None and flags == []
    assert calls == [(r['state'].chain, r['ground'].mf)]
    assert ev == reading([])(r['state'].chain, r['ground'].mf)
    assert log == built


def test_a_second_loss_raises_naming_both():
    """One rebuild only: a rebuilt chain that cannot be read either raises,
    and the message names both refusals."""
    r = singlet_vertical([])

    def never(chain, mf):
        raise ConventionsLost(f'refused at {mf.q:.4f}', mixing=MIXING,
                              conventions=chain.conventions)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ConventionsLost) as got:
            properties_in_s0_charges(r, H2, never)
    text = str(got.value)
    assert text.count('refused at') == 2
    assert 'equilibrium chain cannot be read there' in text
    assert 'rebuilt there once cannot be read either' in text


def test_another_failure_is_not_caught():
    """Only a convention loss is answered."""
    r = singlet_vertical([])

    def broken(chain, mf):
        raise RuntimeError('not a convention event')
    with pytest.raises(RuntimeError):
        properties_in_s0_charges(r, H2, broken)


class Manifold:
    """The vertical's manifold on a toy chain: its evaluation reads the
    chain at the mean field asked."""

    def __init__(self, chain_):
        self.chain_ = chain_
        self.chain = SimpleNamespace(realization=SimpleNamespace(qp_states='x'))
        self.driven = SimpleNamespace(
            resolved=SimpleNamespace(qp_partition=None))

    def evaluate(self, mol, mf, couplings=(), elements=None):
        return ('ev', self.chain_.read(mf).frozen_at, mf.q)


def vertical_run(store):
    d = SimpleNamespace(policies=SimpleNamespace(properties='energies'),
                        n_states=2, numerics=NUMERICS, solvent_scheme='b',
                        solvation='toluene', kernel='bse-tda')
    return SimpleNamespace(
        declaration=d, reusable=lambda name: False, mol0=H2,
        loop=(lambda m: Field(), make_state([]), {'numerics': NUMERICS}),
        manifold=lambda *keys, chain=None: Manifold(chain),
        s_key=('singlet', 0), t_key=('triplet', 0), couplings=(),
        write=store.__setitem__, read=store.__getitem__,
        store=SimpleNamespace(has=lambda name: name in store),
        # no loop checkpoints: the loops run as on a stage without them
        loop_checkpoints=lambda prefix: None,
        drop_loop_checkpoints=lambda prefix: None)


@pytest.fixture
def quiet_stage(monkeypatch):
    """`scheme_b_vertical` with its property tables and reports stubbed:
    the test reads the wiring, not the spectrum."""
    for name, value in (
            ('geometry_properties', lambda ev, *a, **k: {'ev': list(ev)}),
            ('free_energies', lambda props, anchors, e0: props),
            ('qp_bookkeeping', lambda *a: {}),
            ('frame_turning_record', lambda *a: None),
            ('spectrum_symmetry', lambda ev: None),
            ('report_properties', lambda *a: None),
            ('report_symmetry', lambda *a: None),
            ('log', lambda *a: None)):
        monkeypatch.setattr(stages, name, value)
    monkeypatch.setattr(stages.chain, 'factor_layout', lambda man: None)
    warnings.simplefilter('ignore')


def test_the_vert_record_says_which_chain(quiet_stage):
    """Through `scheme_b_vertical`: the property evaluation does not
    raise out of the stage: the record is written, names the rebuilt
    chain, keeps the event under the singlet's 'props' and flags it; the S1
    walk from R0 takes in its groups (`Run.vert_absorbed`)."""
    store = {}
    run = vertical_run(store)
    record = stages.scheme_b_vertical(run)
    assert record['props_chain'] == PROPS_REBUILT
    props = record['loop_refreezes']['S1']['props']
    assert len(props) == 1 and props[0]['refrozen']
    assert record['numerical_flags']['vert_properties_refrozen'] == [
        'S1 properties']
    assert (2, 3, 4) in stages.Run.vert_absorbed(run, ('singlet', 0), H2)
    # the properties are the rebuilt chain's, in S0's equilibrium charges
    tag, frozen_at, read_at = record['props']['ev']
    assert frozen_at == pytest.approx(read_at)
