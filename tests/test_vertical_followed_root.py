"""A vertical records, for each loop of the state, the root it was asked for
and the root its model follows at the end (src.photophysics.state_specific
.vertical's `followed_root`, the vert record's 'followed_root').

WHAT BREAKS IF THIS FAILS. A state followed by overlap keeps its character
through a loop, but the loop's charges can reorder the roots: a
charge-transfer pair 3 meV apart in S0's charges (benzene-TCNE S2 in water,
cc-pVDZ, G0W0-BSE, scheme-b-noneq) swapped order in the state's own fast
charges, the bright state asked for as root 1 ending as root 0, and nothing
in the record said so. The energy is that state's (its character holds); the
index it ends at is recorded, with no warning:

- a loop whose roots cross: [1, 0];
- a loop whose roots keep their order: [1, 1];
- a model that follows nothing (no `followed_index`): no entry;
- `GWBSEState.followed_index` reads its chain's follow log at its nuclei.

The toy: one site (test_solvation_loop_starts.Field, q = -k d); two states
(E_k + q d_k), the followed one of larger d; asked as root 1, it is root 0
wherever it lies lower.

Run: python -m pytest -q tests/test_vertical_followed_root.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.state_model import GWBSEState
from src.photophysics import state_specific
from src.photophysics.stages import _followed_roots

from test_solvation_loop_starts import Field, Result

NUMERICS = Numerics()
#: (E, d): the other state, then the followed one (more polar).
OTHER, FOLLOWED = (0.10, 0.1), (0.16, 0.6)


class Ground:
    numerics = NUMERICS

    def __call__(self, h, e):
        return Result(float(h[0, 0]) * 0.1 + e, np.array([[0.1]]))


class State:
    """The followed state of the toy pair (module docstring)."""
    numerics = NUMERICS

    def __init__(self, followed=FOLLOWED):
        self.followed, self.state, self.q = followed, 1, None
        self.seen = []

    def __call__(self, h, e):
        self.q = float(h[0, 0])
        self.seen.append(State.followed_index(self))
        E, d = self.followed
        return Result(E + self.q * d + e, np.array([[d]]))

    def _energy(self, s):
        return s[0] + self.q * s[1]

    def followed_index(self):
        return 0 if self._energy(self.followed) < self._energy(OTHER) else 1

    def at(self):
        return State(self.followed)


def make_state(followed):
    def maker(kind):
        first = []

        def build(m, field):
            if kind == 'S0':
                return Ground()
            if first:
                return first[0].at()
            first.append(State(followed))
            return first[0]
        return build
    return maker


def vertical(followed=FOLLOWED):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return state_specific.vertical(lambda m: Field(), make_state(followed),
                                       'singlet', None, dict(numerics=NUMERICS))


def test_roots_that_cross_in_the_loop_are_recorded():
    """Before the fix the vertical's result held no such entry."""
    r = vertical()
    # root 1 in S0's charges, root 0 in the state's own
    assert r['models']['eq_state'].seen[0] == 1
    assert r['models']['neq_state'].seen[0] == 1
    assert r['followed_root'] == {'eq_state': [1, 0], 'neq_state': [1, 0]}


def test_roots_that_keep_their_order_are_recorded_as_asked():
    r = vertical(followed=(0.2, 0.15))
    assert r['followed_root'] == {'eq_state': [1, 1], 'neq_state': [1, 1]}


def test_a_model_that_follows_nothing_records_nothing():
    class Plain(State):
        followed_index = None
    def maker(kind):
        def build(m, field):
            return Ground() if kind == 'S0' else Plain()
        return build
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = state_specific.vertical(lambda m: Field(), maker, 'singlet', None,
                                    dict(numerics=NUMERICS))
    assert r['followed_root'] == {}


def test_the_record_holds_it_by_state():
    r = {'singlet': {'followed_root': {'neq_state': [1, 0]}},
         'triplet': {'followed_root': {}}}
    got = _followed_roots(r, (('singlet', 2), ('triplet', 1)))
    assert list(got) == ['followed_root']
    assert list(got['followed_root'].values()) == [{'neq_state': [1, 0]}]
    assert _followed_roots({'singlet': {}, 'triplet': {}},
                           (('singlet', 2), ('triplet', 1))) == {}


def test_the_gwbse_model_reads_its_chains_follow_log():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    model = GWBSEState.__new__(GWBSEState)
    model.mol, model.spin, model.state = mol, 'singlet', 1
    coords = mol.atom_coords()
    model.chain = SimpleNamespace(
        state=1, follow_log=[{'index': 1}, {'index': 0}],
        follow_coords=[coords + 0.3, coords])
    assert model.followed_index() == 0
    model.chain = None
    assert model.followed_index() is None
