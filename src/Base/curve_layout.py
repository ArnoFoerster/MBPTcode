"""Which pass of a refreeze loop a rebuild of the frozen conventions is, and
so whether it keeps the outside curve's structure (`GW.qp_states.OutsideCurve`:
which probe orbitals make each knot, and which probes are dropped).

The outside curve is fitted at every rebuild from its probes' corrections,
binned by their distance from the window edge, each bin's median the knot,
a probe whose root is a satellite dropped. Bins, medians and drops are
discrete: a rebuild a hundredth of a Bohr away can move a knot by tenths of
an eV, so a refreeze loop that rebuilds every pass has no fixed point
(oxalyl fluoride's first excited singlet, dRPA@PBE0 TDA def2-TZVPP: drift -56.7, +11.3, -8.2,
+9.0 meV over four passes, the first virtual knot moving 0.31 eV between
two passes 8e-3 Bohr apart).

The ISDF fits are discrete the same way: the post-SCF factorization's pivoted
points (chosen by count or threshold), and the ISDF-K mean field's pivoted
points, frames and AO-pair layout. Each is frozen at a reference and carried
rigidly along a walk (the body frame), and a refreeze that re-pivots them at a
geometry a few thousandths of a Bohr away moves the energy by the fit's
selection, not by the geometry. On the ISDF arms that alone made the loop
alternate (thioformaldehyde 1A2, BHLYP BSE-TDA@G0W0 aug-cc-pVTZ: +145, +7,
-103, +137 meV at pivot threshold 3e-5, and the same size from 1e-4 to 1e-6;
its density-fitted arm -0.04 meV in one pass). Replayed at one geometry
(thiophosgene 1A1, def2-TZVPP, threshold 1e-5: a fifth pass from the fourth's
surface), the drift was -47.0 meV, of which -46.5 meV the ISDF-K mean field's
pivots taken again, -0.6 meV the factorization's, and +0.1 meV every other
convention, the outside curve redecided among them. So from pass 2 a rebuild also
holds the fits of the surface it is rebuilt from (`fit_is_held`): the
factorization by its record (`FrozenFactorization.held_at`), the mean field
on the same frames, points and pair layout (`held_scf_fit`). Pass 1 still
pivots afresh at the first walk's minimum, which the walk may have left by a
tenth of a Bohr.

Each pass rebuilds inside `curve_layout_carried(npass)`. Pass 1 lays the
curve out afresh, as every rebuild outside the loop does. From pass 2 the
rebuilt curve keeps the structure of the curve it is rebuilt from, its
probes matched at the new geometry, and only the knots' values are this
geometry's, so the drift goes with the walk's shift. A carried structure
that no longer holds (a probe matched below CONVENTION_SPAN_MIN, a probe
now a satellite or no quasiparticle, a probe set that changed) is decided
afresh at that pass, flagged 'outside_curve_layout_redecided', and carried
from there. Each curve records the pass that decided its structure
(`OutsideCurve.decided_at`).
"""
import contextlib
import contextvars

_PASS = contextvars.ContextVar('refreeze_pass', default=None)


@contextlib.contextmanager
def curve_layout_carried(npass):
    """Inside the block a rebuild is pass `npass` of a refreeze loop: from
    pass 2 its outside curve keeps the structure of the curve it is rebuilt
    from."""
    token = _PASS.set(int(npass))
    try:
        yield
    finally:
        _PASS.reset(token)


def refreeze_pass_number():
    """The refreeze-loop pass an enclosing rebuild is (`curve_layout_carried`),
    or None outside the loop."""
    return _PASS.get()


def curve_layout_is_carried():
    """Whether an enclosing rebuild keeps the outside curve's structure: a
    refreeze loop's pass 2 or later."""
    npass = _PASS.get()
    return npass is not None and npass > 1


def fit_is_held():
    """Whether an enclosing rebuild keeps the ISDF fits of the surface it is
    rebuilt from (the factorization's and the ISDF-K mean field's points,
    frames and pair layout): a refreeze loop's pass 2 or later, as for the
    curve layout."""
    return curve_layout_is_carried()
