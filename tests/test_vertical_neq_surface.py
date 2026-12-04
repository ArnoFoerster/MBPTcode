"""A vertical's non-equilibrium loop starts on the surface the equilibrium
loop started on, not on one that loop rebuilt in the state's own charges
(src.photophysics.state_specific.vertical, src.environments.solvation_loop
.vertical_energies).

WHAT BREAKS IF THIS FAILS. The two loops of a state in `vertical` share one
surface: the non-equilibrium loop's model is the equilibrium loop's moved to
the same nuclei (`GWBSEState.at`), which shares its chain. Where the
equilibrium loop rebuilt that chain in the state's own charges
(`GWBSEState.refreeze_here`), the non-equilibrium loop started there
too: its first cycle, in S0's equilibrium charges like the equilibrium
loop's first cycle, stood on a surface frozen in other charges.
Para-nitroaniline S2 in water (cc-pVDZ, G0W0-BSE, scheme-b-noneq): the
first cycles were 10.5 mHa (285 meV) apart and the absorption
moved by -149 meV with no flag. Now:

- no rebuild: the non-equilibrium model is the moved one, sharing the chain
  (as before);
- a rebuild: the non-equilibrium loop gets a surface of its own, frozen in
  its first charges, and both first cycles agree;
- any two first cycles further apart than VERTICAL_LOOPS_START_AGREE are
  warned about and flagged 'vertical_loops_start_apart'.

The toy: one site (test_solvation_loop_starts.Field, q = -k d). A chain
freezes at the charges of its first call; its state's energy is
E0 + C * q_frozen + q d + e, so one state in the same charges differs between
two chains frozen in different charges. A model's first chain refuses charges
further than REACH from where it froze (the equilibrium loop leaves S0's
charges); a rebuilt chain reads every charge. Models are built as
`state_specific.gwbse_states` builds them: the first, then the first moved
(`at`), sharing its chain.

Run: python -m pytest -q tests/test_vertical_neq_surface.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.numerics.constants import VERTICAL_LOOPS_START_AGREE
from src.Base.numerics.numerics import Numerics
from src.Base.step_failed import StepFailed
from src.environments import solvation_loop as sl
from src.photophysics import state_specific

from test_solvation_loop_starts import Field, Result

NUMERICS = Numerics()
#: Hartree per unit of the charges a chain froze in.
C = 1e-3
#: How far from its frozen charges a model's first chain reads.
REACH = 0.05
D_GROUND, D_STATE = 0.1, 0.5


class Lost(StepFailed):
    """The toy chain cannot be read in these charges."""


class Chain:
    def __init__(self, q, reach):
        self.q, self.reach = q, reach


class State:
    """The toy state model (module docstring)."""
    numerics = NUMERICS

    def __init__(self, chain=None):
        self.chain = chain
        self.rebuilds = 0

    def __call__(self, h, e):
        q = float(h[0, 0])
        if self.chain is None:
            self.chain = Chain(q, REACH if not self.rebuilds else np.inf)
        elif abs(q - self.chain.q) > self.chain.reach:
            raise Lost(f'frozen at {self.chain.q:.3f}, asked at {q:.3f}')
        return Result(C * self.chain.q + q * D_STATE + e, np.array([[D_STATE]]))

    def at(self):
        return State(self.chain)

    def refreeze_here(self, exc):
        if not isinstance(exc, Lost):
            return None
        self.chain = None
        self.rebuilds += 1
        return {'refrozen': True, 'absorbed': []}


class Ground:
    numerics = NUMERICS

    def __call__(self, h, e):
        return Result(float(h[0, 0]) * D_GROUND + e, np.array([[D_GROUND]]))


def make_state(kind):
    """`gwbse_states`' shape: the first model, then the first moved."""
    first = []

    def build(m, field):
        if kind == 'S0':
            return Ground()
        if first:
            return first[0].at()
        first.append(State())
        return first[0]
    return build


def vertical(**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = state_specific.vertical(lambda m: Field(), make_state, 'singlet',
                                    None, dict(numerics=NUMERICS), **kw)
    return r, w


def first_g(r, loop):
    return r['loops'][loop].history[0][1]


def test_the_equilibrium_loop_rebuilds_the_shared_surface():
    """The case: the state's own charges lie beyond the first chain's reach."""
    r, _ = vertical()
    assert r['models']['eq_state'].rebuilds == 1
    assert r['refreezes']['eq_state']


def test_both_loops_start_on_one_surface_after_a_rebuild():
    """Before the fix the non-equilibrium loop's first cycle stood on the
    chain rebuilt in the state's charges: C x (that charge - S0's) apart."""
    r, w = vertical()
    eq, neq = first_g(r, 'eq_state'), first_g(r, 'neq_state')
    assert abs(neq - eq) <= VERTICAL_LOOPS_START_AGREE, (eq, neq)
    assert r['models']['neq_state'].chain is not r['models']['eq_state'].chain
    assert 'vertical_loops_start_apart' not in r['flags'].get('neq_state', [])
    assert not [x for x in w if 'vertical_loops_start_apart' in str(x.message)]


def test_without_a_rebuild_the_loops_share_the_surface():
    global REACH
    held = REACH
    REACH = np.inf
    try:
        r, _ = vertical()
    finally:
        REACH = held
    assert r['models']['eq_state'].rebuilds == 0
    assert r['models']['neq_state'].chain is r['models']['eq_state'].chain
    assert first_g(r, 'neq_state') == first_g(r, 'eq_state')


def test_loops_that_start_apart_are_flagged():
    """vertical_energies' own guard: a non-equilibrium model on a surface
    frozen elsewhere (the defect, reproduced by hand) is flagged."""
    elsewhere = State(Chain(-0.5, np.inf))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        v = sl.vertical_energies(Ground, State, Field(), numerics=NUMERICS,
                                 make_neq_state=lambda: elsewhere)
    assert 'vertical_loops_start_apart' in v['flags']['neq_state']
    assert any(issubclass(x.category, sl.SolvationRefrozen)
               and 'stand on different surfaces' in str(x.message) for x in w)
