"""Progress lines of the long stages of a run: where a run is, so a phase of
hours never leaves its log silent.

A stage (an SCF, the quasiparticle solve, the Casida step, a force) is
entered with `stage(name)` and reports its cycle with `Stage.tick`, or with
`Stage.report`, which also prints a line. Nothing is printed while a stage is
short: a heartbeat thread prints a line for the innermost stage once it has
run PROGRESS_FIRST_SECONDS, then after PROGRESS_EVERY_SECONDS, each later line
after PROGRESS_GROWTH times the wait before it (at most
PROGRESS_LONGEST_SECONDS), for as long as the stage runs, and one line when
such a stage ends. Each line names where the run is (the labels of the
enclosing `where` blocks: the stage of the run, the refreeze pass, the loop
cycle), the stage, its cycle and the wall time since it began:

    [14:03:11] progress t1 / refreeze pass 1 / loop cycle 3: scf cycle 14,
               412 s (|g| 3.2e-06)

Lines go to the sink a run installs with `reporting(sink)` (the photophysics
stages print them to the run's log); with none installed nothing is printed.
The heartbeat reads plain Python state and calls nothing else (no MPI), so a
caller decides once, on its main thread, whether this rank prints at all.
Logging only: no number a stage computes is read or changed here.
"""
import contextlib
import threading
import time

from src.Base.numerics.constants import (PROGRESS_EVERY_SECONDS,
                                         PROGRESS_FIRST_SECONDS,
                                         PROGRESS_GROWTH,
                                         PROGRESS_LONGEST_SECONDS,
                                         PROGRESS_POLL_SECONDS)

_STAGES = []
_WHERE = []
_STATE = {'sink': None, 'thread': None, 'stop': None}


class Stage:
    """One stage being run: its name, start, cycle and what it last
    reported (`tick`), and the lines printed for it."""

    def __init__(self, name, detail=''):
        self.name, self.detail = name, detail
        self.start = time.perf_counter()
        self.cycle, self.text = None, ''
        self.lines, self.last = 0, None

    def tick(self, cycle, text=''):
        """The stage reached `cycle`; `text` what it reports there."""
        self.cycle, self.text = cycle, text

    def report(self, cycle, text=''):
        """`tick`, and a line at once where the stage has run
        PROGRESS_FIRST_SECONDS: for the few long cycles of a stage that each
        deserve one. The next heartbeat line waits from there."""
        self.tick(cycle, text)
        sink, now = _STATE['sink'], time.perf_counter()
        if sink is not None and now - self.start >= PROGRESS_FIRST_SECONDS:
            sink(self.line(now))
            self.lines, self.last = max(1, self.lines), now

    def line(self, now, end=False):
        where = ' / '.join(text for _, text in _WHERE)
        head = f'progress {where}: ' if where else 'progress: '
        cycle = '' if self.cycle is None else f' cycle {self.cycle}'
        state = 'done after' if end else 'running for'
        info = f' ({self.text})' if self.text else ''
        detail = f' {self.detail}' if self.detail else ''
        return (f'{head}{self.name}{detail}{cycle}, {state} '
                f'{now - self.start:.0f} s{info}')


@contextlib.contextmanager
def stage(name, detail=''):
    """Run the block as stage `name` (module docstring); yields its
    `Stage`."""
    s = Stage(name, detail)
    _STAGES.append(s)
    try:
        yield s
    finally:
        _STAGES.remove(s)
        sink = _STATE['sink']
        if sink is not None and s.lines:
            sink(s.line(time.perf_counter(), end=True))


@contextlib.contextmanager
def where(label, key=None):
    """The block runs at `label` (a stage of the run, a refreeze pass, a loop
    cycle), named in every progress line inside it. key: a label of the same
    key already named (a pass inside the pass before it) is replaced for the
    block instead of nested."""
    for item in _WHERE:
        if key is not None and item[0] == key:
            held = item[1]
            item[1] = str(label)
            try:
                yield
            finally:
                item[1] = held
            return
    _WHERE.append([key, str(label)])
    try:
        yield
    finally:
        _WHERE.pop()


def tick(name, cycle, text=''):
    """The innermost stage, where it is `name`, reached `cycle`
    (`Stage.tick`); nothing otherwise."""
    if _STAGES and _STAGES[-1].name == name:
        _STAGES[-1].tick(cycle, text)


def note(text):
    """One line to the run's sink now, where one is installed (a count a
    stage sizes itself by, once); nothing otherwise."""
    sink = _STATE['sink']
    if sink is not None:
        sink(text)


def due(s, now):
    """Whether stage `s` prints a heartbeat line at `now`: the first after
    PROGRESS_FIRST_SECONDS, then each after the wait that grew from
    PROGRESS_EVERY_SECONDS by PROGRESS_GROWTH a line, up to
    PROGRESS_LONGEST_SECONDS."""
    if s.last is None:
        return now - s.start >= PROGRESS_FIRST_SECONDS
    wait = min(PROGRESS_EVERY_SECONDS * PROGRESS_GROWTH ** max(0, s.lines - 1),
               PROGRESS_LONGEST_SECONDS)
    return now - s.last >= wait


def beat():
    """One heartbeat: a line for the innermost stage, where one is due."""
    sink = _STATE['sink']
    if sink is None or not _STAGES:
        return
    s = _STAGES[-1]
    now = time.perf_counter()
    if due(s, now):
        sink(s.line(now))
        s.lines += 1
        s.last = now


def _run(stop):
    while not stop.wait(PROGRESS_POLL_SECONDS):
        try:
            beat()
        except Exception:
            # a progress line never stops the run
            pass


@contextlib.contextmanager
def reporting(sink):
    """Print progress lines to `sink` (a callable of one string) inside the
    block; None prints nothing (a rank that does not log). The heartbeat
    thread runs while the block does."""
    if sink is None or _STATE['sink'] is not None:
        yield
        return
    stop = threading.Event()
    thread = threading.Thread(target=_run, args=(stop,), daemon=True,
                              name='progress')
    _STATE.update(sink=sink, thread=thread, stop=stop)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2 * PROGRESS_POLL_SECONDS)
        _STATE.update(sink=None, thread=None, stop=None)
