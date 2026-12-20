"""The lowest eigenvalue of (A - B) of a Casida solve, kept where a caller asks.

A BSE solve that checks the stability of its reference (`probe`) measures
min eig(A - B) in Ha and logs it as one line (`record_min_eig_amb`). Where
that check is off, the value costs one more diagonalisation, dense, or one
more matrix-free Davidson on the block action; a solvation loop asks for it
(`measured_min_eig_amb`) and keeps the lowest value of each cycle in its
history, so a cycle whose reference nears the instability shows before a solve
refuses it.
"""
import contextlib
import contextvars

from src.Base import progress

_SINK = contextvars.ContextVar('min_eig_amb_sink', default=None)


@contextlib.contextmanager
def measured_min_eig_amb(sink):
    """Within the block every Casida solve measures min eig(A - B) whether or
    not its probe is on, and appends it to the list `sink`."""
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


def measuring():
    """Whether a `measured_min_eig_amb` block is in flight."""
    return _SINK.get() is not None


def record_min_eig_amb(value):
    """Log min eig(A - B) = value (Ha), one line, and append it to the
    enclosing block's list, if there is one."""
    progress.note(f'BSE solve: min eig(A-B) = {value:.6f} Ha')
    sink = _SINK.get()
    if sink is not None:
        sink.append(float(value))
