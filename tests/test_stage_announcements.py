"""A driver hears the stages it asked for as they start and end.

`timing.announce_stages` hands every `stage` whose key it names to a callback
(the photophysics driver's progress log, `stages.PROGRESS_STAGES`), whether or
not a timer records the stage, so a long excited-state evaluation is no longer
silent between a stage's first and last line. A key not named stays silent, a
timer still accumulates, a stage that raises announces its start and not an
end, and None stops the announcements.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from src.Base.utils.timing import announce_stages, stage
from src.photophysics import stages as photophysics_stages


@pytest.fixture
def heard():
    lines = []
    announce_stages(lines.append, ('t_qp', 'loop_scf'))
    yield lines
    announce_stages(None, ())


def test_an_announced_stage_starts_and_ends(heard):
    timer = {}
    with stage(timer, 't_qp'):
        pass
    with stage(None, 'loop_scf'):
        pass
    assert [line.split(',')[0] for line in heard] == [
        't_qp started', 't_qp done', 'loop_scf started', 'loop_scf done']
    assert heard[1].endswith(' s') and timer['t_qp'] >= 0.0


def test_a_key_not_named_is_silent_and_still_timed(heard):
    timer = {}
    with stage(timer, 't_casida'):
        pass
    with stage(None, 't_casida'):
        pass
    assert heard == [] and 't_casida' in timer


def test_a_stage_that_raises_announces_no_end(heard):
    with pytest.raises(RuntimeError):
        with stage(None, 't_qp'):
            raise RuntimeError('planted')
    assert heard == ['t_qp started']


def test_none_stops_the_announcements():
    lines = []
    announce_stages(lines.append, ('t_qp',))
    announce_stages(None, ())
    with stage(None, 't_qp'):
        pass
    assert lines == []


def test_the_driver_announces_every_clocked_stage():
    """Every wall a record carries has its start and done lines in the log."""
    from src.Base.utils import timing
    assert tuple(photophysics_stages.PROGRESS_STAGES) == timing.CLOCKED_STAGES


def test_a_stage_inside_one_of_its_own_key_counts_once():
    """A clock around a function that clocks itself under the same key adds
    the seconds once and announces once; the inner one's own timer still
    gets its seconds."""
    from src.Base.utils import timing
    lines, inner = [], {}
    timing.reset_stage_walls()
    announce_stages(lines.append, ('t_scf',))
    try:
        with stage(None, 't_scf'):
            with stage(inner, 't_scf'):
                pass
    finally:
        announce_stages(None, ())
    assert [x.split(',')[0] for x in lines] == ['t_scf started', 't_scf done']
    assert 0.0 <= inner['t_scf'] <= timing.stage_walls()['t_scf']
    # closed again: the next stage of that key clocks on its own
    assert 't_scf' not in timing._OPEN


def test_every_announced_stage_is_clocked():
    from src.Base.utils import timing
    assert set(photophysics_stages.PROGRESS_STAGES) <= set(timing.CLOCKED_STAGES)
