"""The clocked stages of a force cover its wall (`timing.CLOCKED_STAGES`,
`timing.NESTING`): on the driver's gas route (`Run.reference` with a force)
every clocked stage is announced at its start and end, a stage that runs
inside another runs inside one `NESTING` declares as its parent, no two
stages overlap without one holding the other, and the outermost stages
together leave at most UNCOVERED_FRACTION of the force's wall unclocked.

Water/cc-pVDZ on an ISDF-K mean field and ISDF factors (400 pivoted
AO-product points each): the reference SCF, the forward, the Casida solve,
the reverse pass and the mean field's force all run, as on a production
gas force.

Run: pytest tests/test_stage_walls_cover.py
"""
import os
import sys
import tempfile
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.Base.utils import timing
from tests.molecules import WATER_AT_ORIGIN_COARSE
from tests.photophysics_cases import declaration, run_at_r0

#: The most of the force's wall the outermost stages may leave unclocked:
#: the Python between stages (building the chain and the manifold, the
#: seeds' bookkeeping), a few per cent on water, far less at scale.
UNCOVERED_FRACTION = 0.1

ARGS = ('--system', 'water', '--atom', WATER_AT_ORIGIN_COARSE,
        '--basis', 'cc-pvdz', '--scf', 'isdf', '--scf-grid', 'G3',
        '--isdf-test-set', 'ao_products', '--pivot-points', '400',
        '--scf-pivot-points', '400', '--qp-states', 'admitted',
        '--outside-scissor', 'curve')


@pytest.fixture(scope='module')
def force_clocks():
    """([(key, start, end)] of every clocked stage run, the force's
    (start, end), its walls)."""
    warnings.simplefilter('ignore')
    run = run_at_r0(tempfile.mkdtemp(), declaration(*ARGS))
    spans, opened = [], {}

    def say(text):
        now = time.perf_counter()
        key = text.split(' ')[0]
        if ' started' in text:
            opened.setdefault(key, []).append(now)
        else:
            spans.append((key, opened[key].pop(), now))
    timing.reset_stage_walls()
    timing.announce_stages(say, timing.CLOCKED_STAGES)
    try:
        t0 = time.perf_counter()
        run.reference(gradients=(run.s_key,))
        t1 = time.perf_counter()
    finally:
        timing.announce_stages(None, ())
    assert not any(opened.values()), opened
    return sorted(spans, key=lambda s: (s[1], -s[2])), (t0, t1), \
        timing.stage_walls()


def holders(span, spans):
    """The spans that hold `span`, innermost last; never one of its own key
    (a stage of a key open already is the outer one's, so two of one key
    only follow each other)."""
    key, a, b = span
    return [s for s in spans
            if s[0] != key and s[1] <= a and b <= s[2]]


def test_every_stage_that_ran_was_announced(force_clocks):
    spans, _, walls = force_clocks
    ran = {k for k, v in walls.items() if v > 0.0}
    assert ran == {k for k, _, _ in spans}
    for key in ('reference_scf', 'forward', 't_casida', 'excitation_gradient',
                't_qp_backward', 't_xc_chain', 't_orbital', 't_multiplier',
                't_fit', 'mean_field_force'):
        assert key in ran, key


def test_a_stage_inside_another_is_declared_inside_it(force_clocks):
    spans = force_clocks[0]
    for span in spans:
        inner = holders(span, spans)
        if inner:
            parent = inner[-1][0]
            assert span[0] in timing.NESTING.get(parent, ()), (span[0], parent)


def test_no_two_stages_overlap_unless_one_holds_the_other(force_clocks):
    spans = force_clocks[0]
    for i, (k, a, b) in enumerate(spans):
        for k2, a2, b2 in spans[i + 1:]:
            if a2 >= b:
                break
            assert b2 <= b, (k, k2)


def test_the_outermost_stages_cover_the_force(force_clocks):
    spans, (t0, t1), _ = force_clocks
    outer = [s for s in spans if not holders(s, spans)]
    clocked = sum(b - a for _, a, b in outer)
    assert all(t0 <= a and b <= t1 for _, a, b in outer)
    assert (t1 - t0) - clocked <= UNCOVERED_FRACTION * (t1 - t0), (
        t1 - t0, clocked, [k for k, _, _ in outer])


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
