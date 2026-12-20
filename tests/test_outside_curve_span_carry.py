"""A refreeze loop carries the outside curve's layout through probes that rotate
inside their knot's span.

WHAT BROKE. From pass 2 the refreeze loop keeps the outside curve's structure
(`Base.curve_layout`) only where each probe kept CONVENTION_SPAN_MIN of the
orbital it was matched to over the walk (`FrozenConventions.outside_identity`).
Probes come in near-degenerate pairs (thiophosgene's Cl 2p, occupied 7/8,
9/10, 11/12; virtual 85/86, 107/108; BHLYP BSE-TDA@G0W0 A_sw def2-TZVPP)
that rotate into each other along a walk: each slot kept 0.0-0.2 of its own
orbital, so every pass laid the curve out afresh, two layouts took turns and
the drift alternated (+20.5, -30.7, +37.1, -33.9 meV). A knot is the mean
eps and median correction of its probes, which a rotation inside the knot's
span leaves as it was. The identity is now the weight each probe's orbital
holds in the span of its unit (`conventions.outside_probe_units`: the probes
of its knot, or the probes dropped for its reason).

Synthetic: six orbitals, a virtual curve with knots {1, 2} and {3} and probes
4, 5 dropped as satellites; the keys' orbitals rotated by a matrix written
here.
  * a pair inside one knot rotated by 45 degrees (and swapped) keeps its span:
    carried from pass 2, where each slot's own weight (0.5, 0) would not;
  * the dropped pair rotated into each other: carried;
  * a probe rotated into another knot's probe loses the span: decided afresh,
    flagged 'outside_curve_layout_redecided';
  * the least weight over the committed steps is kept.

Run: python -m pytest -q tests/test_outside_curve_span_carry.py
"""
import warnings
from types import SimpleNamespace

import numpy as np

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import CONVENTION_SPAN_MIN
from src.SingleReference.GW.qp_states import OutsideCurve
from src.gradients.gwbse.conventions import (FrozenConventions,
                                             ResolvedConventions,
                                             outside_probe_units)

NORB = 6
SATELLITE = 'a satellite: Z_AC 0.1 below QP_WINDOW_Z_MIN = 0.6'


def curve():
    probes = {1: {'eps': 1.0, 'ac': -0.1, 'z': 0.9, 'used': True},
              2: {'eps': 1.0, 'ac': -0.1, 'z': 0.9, 'used': True},
              3: {'eps': 2.0, 'ac': -0.2, 'z': 0.9, 'used': True},
              4: {'eps': 3.0, 'ac': -0.3, 'z': 0.1, 'dropped': SATELLITE},
              5: {'eps': 3.0, 'ac': -0.3, 'z': 0.1, 'dropped': SATELLITE}}
    return OutsideCurve(side='virtual', members=(1, 2, 3, 4, 5), anchor=0,
                        knots=((0.0, -0.05), (1.0, -0.1), (2.0, -0.2)),
                        probes=probes, bins=((1, 2), (3,)), decided_at=1)


def rotation(i, j, degrees, n=NORB):
    """The orthogonal matrix that turns orbitals i and j into each other."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    u = np.eye(n)
    u[[i, i, j, j], [i, j, i, j]] = c, -s, s, c
    return u


def view_of(t, perm=None):
    """The view of a step whose overlaps <key slot | orbital here> are `t`,
    slots matched by `perm` (the identity by default)."""
    stub = SimpleNamespace(key_mo=np.zeros((NORB, NORB)))
    return ResolvedConventions(stub, perm, {}, own=None if perm is None else
                               t[np.arange(NORB), perm] ** 2, weight=t ** 2)


def walked(*steps):
    """The conventions after committing each step (`track_outside_identity`),
    as a stand-in with the stored curve."""
    c = SimpleNamespace(outside_curve={'virtual': curve()},
                        outside_identity=None)
    for t, perm in steps:
        FrozenConventions.track_outside_identity(c, view_of(t, perm))
    return c


def layout(conventions):
    """The layout pass 2 hands the rebuild, and the flags raised."""
    with collecting([]) as flags, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = FrozenConventions.curve_layout_at(
            conventions, SimpleNamespace(outside_curve={'virtual': curve()}),
            2)
    return out, [f['flag'] for f in flags]


def test_the_units_are_the_knots_and_the_drop_reasons():
    assert outside_probe_units(curve()) == [(1, 2), (3,), (4, 5)]


def test_a_pair_rotating_inside_its_knot_is_carried():
    t = rotation(1, 2, 45.0) @ rotation(4, 5, 30.0)
    swapped = np.array([0, 2, 1, 3, 4, 5])
    c = walked((t, None), (rotation(1, 2, 90.0), swapped))
    assert all(w > 1 - 1e-12 for w in c.outside_identity.values())
    # the slots' own weights would not have carried it
    assert (t ** 2)[1, 1] < CONVENTION_SPAN_MIN
    out, flags = layout(c)
    assert 'virtual' in out['sides'] and not flags
    assert out['sides']['virtual']['bins'] == ((1, 2), (3,))


def test_a_probe_rotating_into_another_knot_is_decided_afresh():
    c = walked((rotation(2, 3, 40.0), None))
    assert c.outside_identity[2] < CONVENTION_SPAN_MIN
    assert c.outside_identity[3] < CONVENTION_SPAN_MIN
    out, flags = layout(c)
    assert out['sides'] == {}
    assert flags == ['outside_curve_layout_redecided']


def test_the_least_weight_over_the_walk_is_kept():
    c = walked((rotation(2, 3, 40.0), None), (np.eye(NORB), None))
    assert c.outside_identity[3] < CONVENTION_SPAN_MIN
    c = walked((rotation(2, 3, 20.0), None))
    assert CONVENTION_SPAN_MIN < c.outside_identity[3] < 1.0
    out, flags = layout(c)
    assert 'virtual' in out['sides'] and not flags
