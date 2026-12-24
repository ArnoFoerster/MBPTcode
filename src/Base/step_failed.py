"""The one failure a geometry walk answers with a shorter step.

An evaluation at a trial geometry can fail because the step carried a solve
off the branch it was frozen on: the quasiparticle root finder loses its root, the
Casida problem loses positive-definiteness or its Davidson stops short of the
residual a force needs, or the followed state leaves the solved roots. Each is
a statement about the distance from the last accepted geometry, so the walk
rejects the step and retries it shorter. Every other exception -- a
NotImplementedError, a MemoryError, a ValueError of a setting, a bug -- is
not about the step and leaves the walk.

A convention event (`gradients.gwbse.conventions.ConventionsLost` naming
orbitals to absorb) is answered only where a caller rebuilds the surface on
it: a walk's trial step and a solvation loop that refreezes declare that with
`convention_events_handled()`; elsewhere (a finite-difference Hessian, a bare
evaluation) a code that could raise one for a choice it may also just warn
about warns instead (`convention_events_answered`).
"""
import contextlib
import contextvars

_HANDLED = contextvars.ContextVar('convention_events_handled', default=False)


@contextlib.contextmanager
def convention_events_handled(on=True):
    """Inside the block a convention event is answered by a rebuilt surface
    (the caller absorbs it); on False leaves an enclosing declaration as it
    is."""
    token = _HANDLED.set(True) if on else None
    try:
        yield
    finally:
        if token is not None:
            _HANDLED.reset(token)


def convention_events_answered():
    """Whether an enclosing caller answers a convention event
    (`convention_events_handled`)."""
    return _HANDLED.get()


class StepFailed(RuntimeError):
    """An evaluation that failed because the trial geometry is too far from
    the last accepted one; the only exception a walk catches."""


def event_content(exc):
    """What a caller decides by when it answers `exc`, as plain integers: the
    orbitals a convention event mixed, linked, tied, switched or lost; None for
    an error that names none. Two ranks with the same class and another content
    would rebuild different surfaces (`mpi_grid.agreed`)."""
    def plain(x):
        if isinstance(x, (list, tuple, set, frozenset)):
            return tuple(plain(y) for y in (sorted(x) if isinstance(
                x, (set, frozenset)) else x))
        return int(x)
    content = []
    for name in ('mixing', 'links', 'ties', 'diagonal_swap'):
        if getattr(exc, name, None):
            content.append((name, plain(getattr(exc, name))))
    for name in ('lost', 'switches', 'entries'):
        held = getattr(exc, name, None)
        if held:
            content.append((name, tuple(sorted(
                int(e.get('orbital', -1)) for e in held))))
    return tuple(content) or None


class DavidsonRefusal(StepFailed):
    """Roots a caller differentiates left above the residual it needs: their
    eigenvectors, and every derivative read off them, are wrong by it."""


class DavidsonNotConverged(DavidsonRefusal):
    """Roots a Davidson left above its residual tolerance: `roots` their
    indices, `residuals` their |r| recomputed from the returned vectors,
    `tol` the tolerance they missed."""

    def __init__(self, message, roots, residuals, tol):
        super().__init__(message)
        self.roots = [int(k) for k in roots]
        self.residuals = [float(r) for r in residuals]
        self.tol = float(tol)


class QuasiparticleModelLost(StepFailed):
    """A displaced geometry where a followed quasiparticle has no root of
    weight in the frozen pole model: the root the solve would keep has pole
    strength at or below qp.sop_refit_z_min and no root of the orbital has
    more than QP_WINDOW_Z_MIN, so the model, fitted at its reference and
    frozen, has lost the quasiparticle there (an exact G0W0 self-energy's
    roots carry weights summing to one). `entries`: per orbital, the branch
    log's record (`QuasiparticleSet._log_qp_branches`). A walk refreezes at
    its last accepted geometry, or at its start where nothing is accepted yet
    (`start_refreeze`), where the pole model is fitted afresh
    (`convention_refreeze`); a solvation loop rebuilds its state model at
    these nuclei (`refreeze_here`); anything else refuses by this name."""

    conventions = None

    def __init__(self, message, entries=()):
        super().__init__(message)
        self.entries = [dict(e) for e in entries]
