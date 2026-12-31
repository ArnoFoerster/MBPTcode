"""Geometry optimization on any `PotentialEnergySurface`.

A Cartesian trust-region quasi-Newton method with no dependency, geomeTRIC's
internal coordinates when they are installed, and the mean-field ground-state
relaxation the vibronic quantities are defined about.

THE FROZEN CONVENTIONS AND A MOVING GEOMETRY. A cubic chain fixes five discrete
choices at a reference geometry -- the quasiparticle set, the frame
orientation, the interpolation pair layout, the Newton branch and the residue
backend -- because each is a discontinuity in the surface otherwise. An
optimizer moves far enough that the *layout* chosen at the start is no longer
the one the fit would choose at the end. Both cannot be had at once: refreezing
each step makes every step's gradient exact for its own surface and makes the
ENERGY discontinuous between steps, which is fatal to a line search or a BFGS
history.

So both optimizers freeze and keep it for a whole walk, which makes each walk
one smooth surface, and refreeze in an OUTER LOOP: `surface.refreeze` at the
converged geometry R* rebuilds the conventions this geometry would choose,
the drift E_new(R*) - E_old(R*) is measured there, at one geometry, and the
state is relaxed again on the rebuilt surface (`refreeze_pass`). A drift
within REFREEZE_TOL_MEV ends the loop; above it the next pass refreezes at
the new minimum. A fixed-point iteration of a geometry and a discrete
convention set has no guarantee of converging: a convention laid out afresh
at every rebuild steps however close the geometries (the outside curve's
knots, binned and medianed over probes, moved tenths of an eV between two
passes 8e-3 Bohr apart, and the drift swung in sign over every pass), so
from the second pass the rebuild keeps the outside curves' structure,
which probe orbitals make each knot and which are dropped
(`Base.curve_layout`), and only their values are the new minimum's; one
that no longer holds is decided afresh at that pass and carried from there. The loop stops after REFREEZE_MAX_PASSES; a drift still above the tolerance is a numerical event
(the policy: refuse inputs, warn numerics): warned about
(RefreezeNotConverged), the last pass's geometry kept, the record flagged.
A pass whose rebuild or walk raises a numerical failure (REBUILD_FAILURES),
or whose walk ends without an evaluation, stops the loop the same way, with the minimum of the pass before kept. Each
minimum is checkpointed before the rebuild that follows it
(`minimum_state`), so a relaunch takes the loop up at the next pass.

A CONVENTION EVENT IS NOT A STEP TOO LONG. A trial step refused because a
frozen orbital group mixed with orbitals outside it (`ConventionsLost` naming
them, `mixing`) fails at every radius near a crossing, so shrinking the step
only collapses the radius. The walk instead refreezes the conventions at the
last accepted geometry with those orbitals absorbed into the group
(`convention_refreeze`), evaluates there on the rebuilt surface and retries
the step at the same radius (WALK_STEP_SHRINK times it when that retry is
refused again before any step is accepted, whether or not the rebuild moved
the energy); `convention_refreezes` in the
record lists each event. A refusal that names no orbital to take into a group,
only an edge that mixed with one outside (`ConventionsLost.links`), on a
surface frozen at the last accepted geometry itself, is not refrozen where the
rebuild would hold the groups that refused (`rebuild_repeats`): it is an
ordinary rejected step, retried at WALK_STEP_SHRINK times the radius. Factors
on a default ISDF pivot count that miss an orbital density at a trial
geometry (`PivotsShort`) are such an event too: the refreeze pivots a grown count at the last accepted geometry
(`pivot_points` in the event). A rebuilt surface whose energy at the last accepted
geometry moves by more than REFREEZE_TOL_MEV from the surface it was rebuilt
from is a new surface, not the old one continued: the walk starts a new ROUND
there, the event recording the round it starts and the jump (`round`,
`jump_meV`), and the minimum returned is the last round's (`rounds` in the
record counts them). A round whose jump is within WALK_ROUND_CARRY_MEV
carries the Hessian and trust radius the walk has built (`hessian_carried`
True in the event) instead of starting again on the walk's starting ones:
the curvature of a surface whose conventions moved a few tens of meV is the
curvature it had. A carry is on probation until the first step on the new
round is accepted; if that step is rejected the walk goes back to the
walk's starting radius and Hessian (`hessian_carried` False, `carry_reset`
in the event), as a round whose jump is larger does at once, but never to a
longer radius than the one a step refused with `ConventionsLost` was shortened
to.
geomeTRIC's walker carries its radius the same way (the one of the step the
event refused) and starts the new run on the approximate Hessian geomeTRIC had
at the last accepted geometry (`GeometricWalk.curvature`; `hessian_carried`
False where no step was accepted before the event on a walk without a starting
Hessian). The round count and the events come back from a checkpoint with what
a resumed walk needs of its Hessian: the Cartesian walk's own, and the points
of the geomeTRIC run in flight. A refreeze that
grows a set which only grows along the walk (orbitals absorbed into a
group, a quasiparticle newly pinned) and moves the energy within
REFREEZE_TOL_MEV is free; every other one counts (`counted` in its event),
and past WALK_CONVENTION_REFREEZES_MAX counted ones a refusal that would
count is an ordinary rejected step, named in the status if the radius then
collapses. A symmetric molecule in a diffuse basis meets one tie of a
switched pair after another (each degenerate pair the start nudge split
turns through 50/50 somewhere along the walk); the free ones end because
the absorbed set is finite. At most WALK_CONVENTION_REFREEZES_MAX rounds:
a jump past them
(`RefreezeRoundsExhausted`), or a rebuilt surface that does not evaluate at
the geometry it was rebuilt at (a `StepFailed` there, as a `ConventionsLost`
of conventions that do not match their own geometry), or one that matches the
orbitals there into the very units that refused (`RefreezeReproducedRefusal`:
the rebuild undid the absorption, flagged
'convention_refreeze_reproduced_refusal'), ends the walk on every
rank as a record, not converged, its status 'convention refreeze failed: ...',
the event in `convention_refreezes` with `refrozen` False; the walk and its
checkpoint stay on the surface of the last accepted step. Two orbitals that merely swapped order are matched to their new indices
and raise nothing (`gradients.conventions`).

A QUASIPARTICLE SWITCH IS A CONVENTION EVENT TOO. A trial geometry where a
followed quasiparticle root lost its weight to another root, which the
solve kept instead (the named flag 'qp_root_switched'), steps the surface
there: a BFGS update or a line search across it is not one surface. The
walk pins the new branches (`pin_qp_switches`: followed from there without
a switch), refuses the trial (`QPRootSwitched`), evaluates the last
accepted geometry on them and goes on exactly as after a convention
refreeze: the same radius within REFREEZE_TOL_MEV, a new ROUND beyond it;
the event is in `convention_refreezes` with its switches (`qp_switches`).
A surface that pins nothing (one that follows no branch it can pin, the
quasi-boson's) keeps the switched evaluation as it is, flagged, as does a
walk's first evaluation, which has no accepted geometry to go back to.
So does the evaluation of a rebuilt surface at the geometry it was rebuilt
at, where its new root is a quasiparticle: the switch is made inside that
evaluation (a scheme-B solvation loop moves its charges at fixed nuclei, and
a branch frozen in its first cycle's charges can turn satellite by its
last), the solve keeps the quasiparticle, and the walk follows it from
there; the event's `qp_switches_at_refreeze` holds each (slot, roots and Z
before and after, the move), flagged 'qp_root_switched_at_refreeze'. A new
root there that is no quasiparticle ends the walk as a refreeze that does
not evaluate, as before.
A pin holds a weak quasiparticle, not a satellite: a pinned root at or
below SOP_QP_REFIT_Z_MIN beside a quasiparticle is switched all the same,
flagged, and the walk, which pinned that orbital already, keeps it.

A QUASIPARTICLE LOST IS A CONVENTION EVENT TOO. A trial geometry where a
followed branch has gone and no root of the orbital is a quasiparticle (the
named flag 'qp_branch_lost_to_curve'), a pole of the frozen model having
annihilated the root, is never walked on a satellite: the walk records the
orbitals (`lose_qp_branches`), refuses the trial (`QPBranchLost`) and
refreezes at the last accepted geometry, where each leaves the explicit set
for the outside treatment, one way (`convention_refreeze`), and goes on as
after any convention refreeze; the event is in `convention_refreezes` with
the orbitals lost (`qp_lost`). At the walk's first evaluation, which has no
accepted geometry to go back to, the root stands, flagged. A
quasiparticle-Hamiltonian group that fails at a trial geometry (its Newton
short of self-consistency, or an eigenvalue across the gap: the named flag
'qp_group_unconverged_demoted'; an eigenvector without a quasiparticle:
'qp_group_weak_demoted') is lost the same way, every member of it. A branch
the rebuilt surface loses at the accepted geometry itself, in its evaluation
there (a switch pinned at the trial whose new root is no quasiparticle back
at the accepted geometry), is the same event's concern and does not end the
walk: the orbital leaves the set there too, the surface is rebuilt and
evaluated again inside the event, on its budget
(`evaluate_refrozen_chained`); the event lists those orbitals
(`qp_lost_at_refreeze`), flagged 'qp_branch_lost_at_refreeze'.

ONE WALK, HOWEVER MANY RANKS. Inside `with distributed(comm):` every rank runs
the walk below, and every evaluation goes through `surface.evaluate`, which
locks the geometry to rank 0's on the way in and the energy, force and
diagnostics on the way out. Every decision -- the step, the convergence test,
the trust radius, whether a step was rejected, where the refreeze happens --
is therefore taken on every rank from the same numbers, and the walk's result
is locked to rank 0's once more at the end, so every rank returns one geometry
and one record. A numerical error is shared the same way (`mpi_grid.agreed`):
one that only some ranks raised ends the walk on all of them, its record kept
(`RanksDisagree`, one of WALK_NUMERICAL_EVENTS). Outside a distributed region
every lockstep is a no-op and the walk is bit for bit the serial one.
"""
import inspect
import os
import tempfile
import traceback
from dataclasses import dataclass, replace

import numpy as np
from pyscf import grad  # noqa: F401  registers mf.Gradients/nuc_grad_method

try:  # optional: only `optimize_geometric` needs geomeTRIC
    from geometric.engine import Engine
    from geometric.errors import GeomOptNotConvergedError
    from geometric.molecule import Molecule as GeoMolecule
    from geometric.optimize import run_optimizer
    HAVE_GEOMETRIC = True
except ImportError:
    HAVE_GEOMETRIC = False

from src.Base import progress
from src.Base.curve_layout import curve_layout_carried
from src.Base.geometry.body_frame import aligned_displacement, centred, kabsch_rotation
from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import (BFGS_CURVATURE_FLOOR, BOHR_TO_ANGSTROM,
                                         GEOM_OPT_CONV,
                                         HOLD_POINT_GROUP_TOL_BOHR,
                                         GEOMETRIC_START_TOL, HARTREE_TO_EV,
                                         HARTREE_TO_MEV, REFREEZE_MAX_PASSES,
                                         REFREEZE_TOL_MEV,
                                         SADDLE_CURVATURE_TOL,
                                         SADDLE_ESCAPE_STEP_BOHR, START_NUDGE_BOHR,
                                         START_NUDGE_SEED,
                                         WALK_CONVENTION_REFREEZES_MAX,
                                         WALK_REPEAT_TOL_BOHR,
                                         WALK_ROUND_CARRY_MEV,
                                         WALK_STEP_SHRINK,
                                         WALK_TRUST_CUT, WALK_TRUST_CUT_RATIO,
                                         WALK_TRUST_GROW,
                                         WALK_TRUST_GROW_RATIO,
                                         WALK_TRUST_MIN_BOHR)
from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.Base.geometry.geometry import molecule_at
from src.Base.utils.record_io import record_class, record_hash
from src.Base.factorization.isdf_jk import interpolated_exchange
from src.Base.numerics.numerics import (Numerics, require_same_identity,
                                        required_numerics, surface_numerics)
from src.Base.step_failed import (QuasiparticleModelLost, StepFailed,
                                  convention_events_handled)
from src.Base.utils.parallel.mpi_grid import agreed, lockstep
from src.Base.geometry.point_group import held, holding
from src.gradients.mean_field_surface import MeanFieldSurface, mean_field_force
from src.gradients.surface_identity import force_identity
from src.gradients.surface import (NUMERICAL_FAILURES, adopt_admitted,
                                   admitted_of, evaluate, lockstep_geometry,
                                   refrozen_at)
from src.gradients.surface import (commit, confirm, driven_chain,
                                   followed_spin, protocol_member,
                                   provides, tracking_text, unwrapped)
from src.gradients.gwbse.conventions import ConventionsLost, recovering_refusal
from src.gradients.rpa.factor_chain import PivotsShort
from src.Solvers.qp_equation import quasiparticle_weight


class NonFiniteEvaluation(StepFailed):
    """A surface returned a NaN or infinite energy or force at a geometry (a
    root its solve did not return: the surface's flags say which). Raised
    inside the walkers only, so the walk rejects the step and retries it
    shorter as for any StepFailed; the surface itself returns the NaN,
    flagged."""


class QPRootSwitched(StepFailed):
    """A trial geometry of a walk where a followed quasiparticle root lost
    its weight to another root, which the solve kept (the named flag
    'qp_root_switched'): the new branches are pinned and the walk evaluates
    its last accepted geometry on them (module docstring). Raised by
    `walk_evaluate`; `mol` the trial geometry, `messages` the flags',
    `switches` the switches pinned (`pin_qp_switches`)."""

    conventions = None

    def __init__(self, mol, messages, switches):
        self.mol, self.messages = mol, list(messages)
        self.switches = list(switches)
        super().__init__('a quasiparticle root switched at this geometry: '
                         + '; '.join(self.messages))


class ReferenceCrossed(StepFailed):
    """A geometry of a singlet walk where the followed excitation energy
    Omega is below zero: the state lies under the ground state the surface
    stands on, which past an S1/S0 crossing is no longer the lowest state,
    and a single-reference excited state there describes nothing the walk
    asked for. Raised by `walk_evaluate` on every walk whose followed spin
    is not 'triplet' (`followed_spin`). Both walkers end the walk on it (no
    shorter step is tried), its status naming it and its record keeping
    `reference_crossed`: the geometry (Bohr) and Omega (Ha) there. A
    single evaluation is only warned about ('reference_crossed',
    `gradients.surface.evaluate`); so is a triplet walk below zero
    (`TripletBelowReference`)."""

    conventions = None

    def __init__(self, mol, omega):
        self.mol, self.omega = mol, float(omega)
        super().__init__(
            f'the followed excitation energy is {self.omega:.6f} Ha '
            f'({self.omega * HARTREE_TO_EV:+.4f} eV), below the ground '
            f'state it stands on: the walk has crossed the reference (an '
            f'S1/S0 crossing), where a single-reference excited state '
            f'describes nothing it was asked for; the walk ends here')

    def record(self):
        """{'coords' (Bohr), 'omega' (Ha)} of the geometry crossed."""
        return {'coords': np.asarray(self.mol.atom_coords(), float).tolist(),
                'omega': self.omega}


def _below_zero(omega):
    """Whether `omega` is one finite excitation energy below zero."""
    return (omega is not None and np.ndim(omega) == 0
            and bool(np.isfinite(omega)) and float(omega) < 0.0)


class TripletBelowReference:
    """The lowest followed Omega below zero a triplet walk evaluated, and
    where. A triplet below the closed-shell ground state it is an excitation
    of (a ground-state triplet carbene, ozone's lowest triplet near its own
    minimum) is a state of that molecule, so the walk goes on to its minimum
    (`walk_evaluate` raises `ReferenceCrossed` for every other spin). The
    first such geometry is warned about and flagged
    'triplet_below_reference' in the walk's `walk_flags`; the record keeps
    `triplet_below_reference`: {'coords' (Bohr), 'omega' (Ha)} of the lowest
    Omega the walk evaluated. Each evaluation is flagged
    'reference_crossed' as well (`gradients.surface.evaluate`)."""

    def __init__(self):
        self.lowest = None
        self.flags = []

    def note(self, mol, d):
        """Take the evaluation `d` (diagnostics) at `mol` into account."""
        omega = d.get('omega') if isinstance(d, dict) else None
        if not _below_zero(omega):
            return
        omega = float(omega)
        if self.lowest is None:
            flag('triplet_below_reference',
                 f'the followed triplet lies {omega:.6f} Ha '
                 f'({omega * HARTREE_TO_EV:+.4f} eV) below the closed-shell '
                 f'ground state it stands on; a triplet below that state is '
                 f'a state of the molecule, so the walk goes on, and the '
                 f'lowest such Omega and its geometry are recorded',
                 RuntimeWarning, into=self.flags)
        if self.lowest is None or omega < self.lowest['omega']:
            self.lowest = {
                'coords': np.asarray(mol.atom_coords(), float).tolist(),
                'omega': omega}

    def into(self, info):
        """Write the record's `triplet_below_reference` and its flag into
        the walk's record `info`; nothing where the walk stayed above
        zero."""
        if self.lowest is None:
            return info
        info['triplet_below_reference'] = dict(self.lowest)
        info['walk_flags'] = list(info.get('walk_flags') or []) + self.flags
        return info


def carry_triplet_below_reference(info, walked):
    """The refrozen walk's `triplet_below_reference` (`walked`) taken onto
    the record `info` of the walk it continues: the lower Omega of the two,
    and the flag once."""
    theirs = walked.get('triplet_below_reference')
    if theirs is None:
        return
    ours = info.get('triplet_below_reference')
    if ours is None:
        info['walk_flags'] = list(info.get('walk_flags') or []) + [
            f for f in walked.get('walk_flags') or []
            if f['flag'] == 'triplet_below_reference']
    if ours is None or theirs['omega'] < ours['omega']:
        info['triplet_below_reference'] = dict(theirs)


class QPBranchLost(StepFailed):
    """A trial geometry of a walk where a followed quasiparticle branch has
    gone with no quasiparticle left (the named flag
    'qp_branch_lost_to_curve'): the orbitals are recorded and the walk
    refreezes at its last accepted geometry with each outside the explicit
    set (module docstring). Raised by `walk_evaluate`; `mol` the trial
    geometry, `messages` the flags', `lost` the branches recorded
    (`lose_qp_branches`)."""

    conventions = None

    def __init__(self, mol, messages, lost):
        self.mol, self.messages = mol, list(messages)
        self.lost = list(lost)
        super().__init__('a quasiparticle branch was lost at this geometry: '
                         + '; '.join(self.messages))


class RefreezeRoundsExhausted(StepFailed):
    """A convention refreeze that moves the energy at the geometry it was
    rebuilt at by more than REFREEZE_TOL_MEV on a walk that has walked
    WALK_CONVENTION_REFREEZES_MAX rounds already: the rounds do not settle.
    Raised by the convention refreeze inside the walkers only, which end the
    walk on it, flagged (`refreeze_failed_status`)."""

    def __init__(self, e_before, e_after, rounds):
        self.e_before, self.e_after = float(e_before), float(e_after)
        jump = (self.e_after - self.e_before) * HARTREE_TO_MEV
        super().__init__(
            f'the rebuilt surface moves the energy at the geometry it was '
            f'rebuilt at by {jump:+.1f} meV ({self.e_before:.10f} -> '
            f'{self.e_after:.10f} Ha), above REFREEZE_TOL_MEV = '
            f'{REFREEZE_TOL_MEV} meV, after {rounds} rounds '
            f'(WALK_CONVENTION_REFREEZES_MAX = {WALK_CONVENTION_REFREEZES_MAX})')


class RefreezeReproducedRefusal(StepFailed):
    """A convention refreeze for a `ConventionsLost` whose rebuilt surface
    matches the orbitals at the last accepted geometry into exactly the
    units that refused (`FrozenConventions.partition_at_keys`): the
    absorption was undone where the surface was rebuilt, so every step past
    the crossing refuses at the same edge again and only collapses the trust
    radius. A surface that says beforehand that its rebuild would do so
    (`rebuild_repeats`) is not rebuilt, and the walk tries a shorter step.
    Raised by the convention refreeze inside the walkers only,
    which end the walk on it, flagged 'convention_refreeze_reproduced_refusal'
    (`refreeze_failed_status`)."""

    def __init__(self, refused, e_after):
        self.e_after = float(e_after)
        super().__init__(
            f'the conventions rebuilt at the last accepted geometry hold the '
            f'units that refused ({refused})')


def reproduces_refusal(exc, surface):
    """Whether `surface`, rebuilt for the `ConventionsLost` `exc` and
    evaluated at the geometry it was rebuilt at, matches the orbitals there
    into the very units `exc.conventions` did: both keyed at that geometry,
    compared as (kind, orbital indices) per unit. A tie of a switched pair
    (`ConventionsLost.ties`) moves no unit, its chain being one: there the
    rebuild reproduces the refusal where a tied pair is not in one group of
    the rebuilt conventions (`holds_together`). False for any other event,
    or a surface whose driven half keeps no anchored conventions."""
    if not isinstance(exc, ConventionsLost) or exc.conventions is None:
        return False
    old = exc.conventions
    new = getattr(driven_chain(unwrapped(surface)), 'conventions', None)
    if (new is None or new is old or not getattr(new, 'anchored', False)
            or not hasattr(new, 'partition_at_keys')
            or not hasattr(old, 'partition_at_keys')):
        return False
    ties = getattr(exc, 'ties', ())
    if ties and hasattr(new, 'holds_together'):
        pairs = [old.at_keys(pq) for pq in ties]
        return lockstep(not new.holds_together(pairs))
    return lockstep(bool(new.partition_at_keys() == old.partition_at_keys()))


def refreeze_round(e_before, e_after, rounds):
    """The jump (meV) of a surface rebuilt at a geometry, its energy there
    `e_after` against `e_before` on the surface it was rebuilt from, when it
    starts a new round of the walk (above REFREEZE_TOL_MEV), else None;
    `RefreezeRoundsExhausted` when the walk has walked `rounds` =
    WALK_CONVENTION_REFREEZES_MAX rounds already."""
    jump = (float(e_after) - float(e_before)) * HARTREE_TO_MEV
    if abs(jump) <= REFREEZE_TOL_MEV:
        return None
    if rounds >= WALK_CONVENTION_REFREEZES_MAX:
        raise RefreezeRoundsExhausted(e_before, e_after, rounds)
    return jump


#: The flags that, raised anywhere in an evaluation a walk goes on with, its
#: step's history entry names ('flags', `step_flags`): a solvation loop that
#: did not converge (the state's, S0's or a response's; the second one names
#: the force taken on it), switched orbitals at a tie that are left apart, and
#: a continued self-energy read next to a weak pole of its continuation.
#: 'qp_switched_pair_grouped_unavailable' may be raised once for a surface,
#: where the pair is first left apart: later steps on it need not name it.
STEP_FLAGS = frozenset({'solvation_loop_not_converged',
                        'solvation_force_on_unconverged_loop',
                        'loop_response_not_converged',
                        'qp_tied_pair_diagonal',
                        'qp_switched_pair_grouped_unavailable',
                        'qp_weak_pole'})


def step_flags(diags):
    """{'flags': names} for the history entry of an evaluation whose
    diagnostics name any of `STEP_FLAGS`, else {}."""
    names = diags.get('step_flags')
    return {'flags': list(names)} if names else {}


def walk_evaluate(surface, mol, trial=True, stood=None):
    """`_walk_evaluate` with one outcome on every rank (`mpi_grid.agreed`):
    the convention events are read off each rank's own flags."""
    return agreed(_walk_evaluate, surface, mol, trial, stood,
                  events=NUMERICAL_FAILURES)


def _walk_evaluate(surface, mol, trial=True, stood=None):
    """surface.evaluate for a walk: a non-finite energy or force is a
    rejected step (NonFiniteEvaluation); a quasiparticle switch at a `trial`
    geometry that the surface pins is a convention event (`QPRootSwitched`),
    one it cannot pin, or at the walk's first geometry, stands, flagged; so
    is a branch lost with no quasiparticle (`QPBranchLost`).
    stood: a list, at the geometry a surface was rebuilt at
    (`refreeze_walk`), the evaluation of the rebuilt surface there: a switch
    whose every new root is a quasiparticle (`quasiparticle_weight`) stands
    there, as at a walk's first geometry, since there is no accepted
    geometry to go back to; its entries (`qp_switches_at`) are appended to
    `stood` and flagged 'qp_root_switched_at_refreeze'. A new root that is
    no quasiparticle, or a switch the surface cannot name, is refused as at
    any trial; a branch lost is refused all the same.
    A followed Omega below zero ends the walk (`ReferenceCrossed`) unless
    the surface follows a triplet (`followed_spin`), whose evaluation is
    returned as it is for the walker to record (`TripletBelowReference`).
    In a walk held in a point group (`holding`) the force is its totally
    symmetric part, so no step leaves the group.
    An evaluation taken with one of `STEP_FLAGS` raised names it in its
    diagnostics ('step_flags')."""
    raised = []
    # a trial step answers a convention event by a refreeze
    # (`convention_refreeze`)
    with collecting(raised), convention_events_handled(trial):
        g, e, d = evaluate(surface, mol)
    raised = gathered(raised)
    lost = [f['message'] for f in raised
            if f['flag'] in ('qp_branch_lost_to_curve',
                             'qp_group_unconverged_demoted',
                             'qp_group_weak_demoted')]
    if lost and trial:
        recorded = protocol_member(surface, 'lose_qp_branches')(mol)
        if recorded:
            raise QPBranchLost(mol, lost, recorded)
    switched = [f['message'] for f in raised
                if f['flag'] == 'qp_root_switched']
    if switched and trial and stood is not None:
        entries = protocol_member(surface, 'qp_switches_at')(mol)
        if entries and all(e.get('quasiparticle', quasiparticle_weight(e['z']))
                           for e in entries):
            flag('qp_root_switched_at_refreeze',
                 'the surface rebuilt at the last accepted geometry switched '
                 'quasiparticle roots there, in its own evaluation; each new '
                 'root is a quasiparticle, so the switch stands and is '
                 'followed from here: ' + '; '.join(
                     f"slot {e['orbital']}: {e['left_root']:.10f} Ha "
                     f"(Z {e['left_z']:.4f}) -> {e['root']:.10f} Ha "
                     f"(Z {e['z']:.4f}), {e['jump_meV']:+.1f} meV"
                     for e in entries),
                 RuntimeWarning)
            stood.extend(entries)
            switched = []
    if switched and trial:
        pinned = protocol_member(surface, 'pin_qp_switches')(mol)
        if pinned:
            raise QPRootSwitched(mol, switched, pinned)
    omega = d.get('omega') if isinstance(d, dict) else None
    if _below_zero(omega) and followed_spin(surface) != 'triplet':
        # below the ground state: the walk ends, it is not retried shorter;
        # a triplet there goes on (`TripletBelowReference`)
        raise ReferenceCrossed(mol, omega)
    if not (np.isfinite(e) and np.isfinite(g).all()):
        names = protocol_member(surface, 'flags_at')(mol)
        raise NonFiniteEvaluation(
            f'the surface returned energy {e} and a force with '
            f'{int((~np.isfinite(g)).sum())} non-finite entries'
            + (f' (flags {", ".join(names)})' if names else ''))
    hold = held()
    if hold is not None:
        g = hold.project(g).reshape(np.shape(g))
    named = sorted({f['flag'] for f in raised} & STEP_FLAGS)
    if named and isinstance(d, dict):
        d = dict(d, step_flags=named)
    return g, e, d


def translation_rotation_basis(coords, masses=None):
    """Orthonormal basis of the 6 (5 if linear) rigid-body directions.

    Not projected out, they are null directions of the gradient along which
    the BFGS inverse Hessian blows up and the molecule drifts and spins. Mass
    weighting is optional because the projector only has to span the same
    subspace.
    """
    n = len(coords)
    m = np.ones(n) if masses is None else np.asarray(masses, float)
    c = coords - (m[:, None] * coords).sum(0) / m.sum()
    v = np.zeros((6, n, 3))
    for k in range(3):
        v[k, :, k] = 1.0
    v[3, :, 1], v[3, :, 2] = -c[:, 2], c[:, 1]
    v[4, :, 2], v[4, :, 0] = -c[:, 0], c[:, 2]
    v[5, :, 0], v[5, :, 1] = -c[:, 1], c[:, 0]
    v = v.reshape(6, 3 * n)
    # Gram-Schmidt, dropping the rotation that vanishes for a linear molecule.
    out = []
    for row in v:
        for q in out:
            row = row - (row @ q) * q
        nrm = np.linalg.norm(row)
        if nrm > 1e-8:
            out.append(row / nrm)
    return np.array(out)


def bfgs_update(hess, dx, dg):
    """`hess` after the BFGS update by the secant pair (`dx`, `dg`), a new
    array; `hess` itself where the pair's curvature dg.dx is below
    BFGS_CURVATURE_FLOOR of |dx||dg| (the update would leave the matrix
    indefinite). The one update of the Cartesian walker's Hessian and of the
    Hessian a geomeTRIC walk learns."""
    sy = dg @ dx
    if sy <= BFGS_CURVATURE_FLOOR * np.linalg.norm(dx) * np.linalg.norm(dg):
        return hess
    hdx = hess @ dx
    return hess + (np.outer(dg, dg) / sy - np.outer(hdx, hdx) / (dx @ hdx))


def adapted_trust(trust, ratio, trust_max, trust_min):
    """The trust radius after an accepted step whose actual-to-predicted
    energy `ratio` is given: grown by WALK_TRUST_GROW (to `trust_max`) above
    WALK_TRUST_GROW_RATIO, cut by WALK_TRUST_CUT below WALK_TRUST_CUT_RATIO,
    kept between; never below `trust_min`."""
    if ratio > WALK_TRUST_GROW_RATIO:
        trust = min(trust * WALK_TRUST_GROW, trust_max)
    elif ratio < WALK_TRUST_CUT_RATIO:
        trust = trust * WALK_TRUST_CUT
    return max(trust, trust_min)


def _rfo_step(hess, grad, trust, proj):
    """Rational-function step, projected and trust-radius limited.

    RFO rather than plain Newton because the Hessian is only approximate early
    on and a Newton step through a small or negative eigenvalue is enormous;
    the augmented eigenproblem shifts it automatically.
    """
    h = proj.T @ hess @ proj
    g = proj.T @ grad
    n = len(g)
    aug = np.zeros((n + 1, n + 1))
    aug[:n, :n], aug[:n, n], aug[n, :n] = h, g, g
    w, v = np.linalg.eigh(0.5 * (aug + aug.T))
    vec = v[:, 0]
    if abs(vec[n]) < 1e-10:                       # degenerate: fall back to SD
        step = -g
    else:
        step = vec[:n] / vec[n]
    nrm = np.linalg.norm(step)
    if nrm > trust:
        step *= trust / nrm
    return proj @ step


def cartesian_hessian(hess, natm):
    """A Hessian as (3N, 3N) in Ha/Bohr^2, from that shape or pyscf's
    (natm, natm, 3, 3)."""
    h = np.asarray(hess, float)
    if h.ndim == 4:
        h = h.transpose(0, 2, 1, 3)
    return h.reshape(3 * natm, 3 * natm)


def internal_modes(hess, coords):
    """(curvatures ascending, Ha/Bohr^2; their unit Cartesian modes as
    columns) of a Cartesian Hessian in the internal space at `coords`, the
    rigid-body directions projected out."""
    coords = np.asarray(coords, float).reshape(-1, 3)
    n3 = 3 * len(coords)
    h = cartesian_hessian(hess, len(coords))
    tr = translation_rotation_basis(coords)
    w, v = np.linalg.eigh(np.eye(n3) - tr.T @ tr)
    q = v[:, w > 0.5]
    lam, u = np.linalg.eigh(q.T @ (0.5 * (h + h.T)) @ q)
    return lam, q @ u


def walk_resolution(grad, hess, coords):
    """How much energy a walk leaves undetermined where it stopped.

    dE_walk = 1/2 g^T H^-1 g: the energy between the walk's last point and
    the minimum of its own quadratic model, from its last gradient g (Ha/Bohr)
    and the approximate Hessian H it ended with (Ha/Bohr^2), both Cartesian,
    taken in the internal space (the rigid-body directions projected out).
    A diagnostic of the walk alone; the refreeze drift is measured at one
    geometry and does not read it.

    Only the positive-definite part of H is a quadratic model. Where H has a
    non-positive internal mode the estimate is the safe bound 1/2 |g|^2 /
    lambda_min, every gradient component at the softest positive curvature,
    and `bound` says so; with no positive curvature at all there is no
    estimate (`de_meV` None).

    Returns {'de_meV', 'bound', 'nonpositive_modes', 'softest_curvature'}
    ('quadratic' or 'safe bound', the count of internal modes with curvature
    <= 0, the smallest positive one in Ha/Bohr^2), or None without a Hessian.
    """
    if hess is None or grad is None:
        return None
    lam, modes = internal_modes(hess, coords)
    c = modes.T @ np.asarray(grad, float).ravel()
    positive = lam > 1e-12 * max(1.0, float(np.abs(lam).max()))
    nonpositive = int((~positive).sum())
    if not positive.any():
        return {'de_meV': None, 'bound': 'no positive curvature',
                'nonpositive_modes': nonpositive, 'softest_curvature': None}
    softest = float(lam[positive].min())
    if nonpositive:
        de, bound = 0.5 * float(c @ c) / softest, 'safe bound'
    else:
        de, bound = 0.5 * float((c ** 2 / lam).sum()), 'quadratic'
    return {'de_meV': de * HARTREE_TO_MEV, 'bound': bound,
            'nonpositive_modes': nonpositive, 'softest_curvature': softest}


def resolved_conv(conv):
    """GEOM_OPT_CONV with a caller's overrides. The force threshold is
    `opt_grad_max`, the residual at the converged geometry the convergence
    test compares against; a name GEOM_OPT_CONV does not hold is refused."""
    asked = dict(conv or {})
    unknown = sorted(set(asked) - set(GEOM_OPT_CONV))
    if unknown:
        raise ValueError(f'conv names {unknown}, which are no convergence '
                         f'thresholds of the walk ({sorted(GEOM_OPT_CONV)})')
    return dict(GEOM_OPT_CONV, **asked)


def rank_zero_walk(mol_opt, info):
    """(mol, info) of a finished walk, rank 0's on every rank.

    Every rank took its steps from the same evaluated numbers, but the
    optimizer's own arithmetic (the `eigh` of the augmented RFO matrix, the
    BFGS update) is not guaranteed bitwise across ranks, so the result is
    locked.
    """
    return lockstep_geometry(mol_opt), lockstep(info)


def with_final_surface(surface, mol_opt, info):
    """`rank_zero_walk`'s (geometry, record) with `info['final_surface']`, the
    surface the walk ended on: `surface` itself, or the last refrozen one.

    Every rank built its own copy of that surface in lockstep, so it is kept
    beside the record and not broadcast with it.
    """
    final = info.pop('final_surface', surface)
    mol_opt, info = rank_zero_walk(mol_opt, info)
    info['final_surface'] = final
    return mol_opt, info


def nudge_vector(coords, amplitude=START_NUDGE_BOHR, seed=START_NUDGE_SEED):
    """(natm, 3) Bohr: a seeded random displacement with rigid motion
    projected out, its largest atomic displacement `amplitude`; zero where
    the geometry has no internal coordinate.

    Rank 0's bits on every rank, so every rank starts its walk at one
    geometry.
    """
    coords = np.asarray(coords, float).reshape(-1, 3)
    raw = np.random.default_rng(seed).standard_normal(coords.size)
    tr = translation_rotation_basis(coords)
    d = (raw - tr.T @ (tr @ raw)).reshape(-1, 3)
    largest = float(np.linalg.norm(d, axis=1).max())
    if amplitude == 0.0 or largest <= 1e-8 * np.sqrt(coords.size):
        return np.zeros_like(coords)
    return lockstep(d * (amplitude / largest))


def start_nudge(surface, mol, nudge=None, hold=None):
    """(the geometry a walk starts at, the record of how it was moved).

    An exactly rotation-invariant surface keeps the point group of the walk's
    start, so a walk from a symmetric geometry can only reach the symmetric
    stationary point, a saddle where the state breaks the symmetry. An
    excited-state walk therefore starts `nudge_vector` away from `mol`.

    nudge: the largest atomic displacement in Bohr; None is
        START_NUDGE_BOHR on an excited-state surface (one that provides the
        `excitation` ingredient) and
        0 on a ground-state one, 0 starts exactly at `mol`.

    The record keeps the amplitude, the seed, the displacement (natm, 3) in
    Bohr and its root-mean-square atomic displacement.

    hold: a `HeldPointGroup` the walk is held in: `mol` is symmetrized onto
        it and the nudge is its totally symmetric part, rescaled to the
        amplitude, so the start keeps the group (none where that part
        vanishes). The record names the group.
    """
    amplitude = (float(nudge) if nudge is not None
                 else START_NUDGE_BOHR if provides(surface, 'excitation') else 0.0)
    if hold is not None:
        mol = molecule_at(mol, hold.symmetrize(mol.atom_coords()))
    d = nudge_vector(mol.atom_coords(), amplitude)
    if hold is not None and d.any():
        d = symmetric_nudge(hold, mol.atom_coords(), d, amplitude)
    record = {'amplitude_bohr': amplitude, 'seed': START_NUDGE_SEED,
              'norm': 'largest atomic displacement',
              'displacement_bohr': d,
              'rms_bohr': float(np.sqrt((d ** 2).sum(axis=1).mean()))}
    if hold is not None:
        record['held_point_group'] = hold.record()
    if not d.any():
        record.update(amplitude_bohr=0.0, seed=None, displacement_bohr=None)
        return mol, record
    return molecule_at(mol, mol.atom_coords() + d), record


def resumed_nudge(nudge, resume):
    """The nudge a walk applies: `nudge`, or 0 for a walk taken up from a
    checkpoint `resume`, which goes on from its stored geometry
    (`resume['coords']`) and so never moves its start."""
    return nudge if resume is None else 0.0


def symmetric_nudge(hold, coords, d, amplitude):
    """(natm, 3) Bohr: the totally symmetric part of the nudge `d` in `hold`,
    rigid motion projected out, rescaled to `amplitude` on its largest atom;
    zero where nothing of it is left."""
    s = hold.project(d).ravel()
    tr = translation_rotation_basis(np.asarray(coords, float))
    s = (s - tr.T @ (tr @ s)).reshape(-1, 3)
    largest = float(np.linalg.norm(s, axis=1).max())
    if largest <= 1e-8 * np.sqrt(s.size):
        return np.zeros_like(s)
    return lockstep(s * (amplitude / largest))


def saddle_test(hessian, coords, tol=SADDLE_CURVATURE_TOL):
    """Whether a minimum's Hessian marks a saddle: its lowest internal
    curvature (Ha/Bohr^2, rigid motion projected out) below `tol`.

    Returns {'saddle', 'lowest_curvature', 'negative_modes' (curvatures
    below `tol`), 'tolerance', 'mode' (natm, 3), the unit Cartesian mode of
    the lowest curvature}.
    """
    coords = np.asarray(coords, float).reshape(-1, 3)
    lam, modes = internal_modes(hessian, coords)
    return {'saddle': bool(lam[0] < tol),
            'lowest_curvature': float(lam[0]),
            'negative_modes': int((lam < tol).sum()), 'tolerance': float(tol),
            'mode': modes[:, 0].reshape(coords.shape)}


def escape_saddle(surface, mol, hessian, walk, hessian_at,
                  step=SADDLE_ESCAPE_STEP_BOHR, tol=SADDLE_CURVATURE_TOL,
                  cache_dir=None, begun=None):
    """(minimum, the re-walk's record or None, its Hessian, the check's
    record) after the saddle test of a walk's minimum `mol` on `surface`.

    A minimum whose Hessian passes `saddle_test` is returned as it is. A
    saddle is left along its lowest mode by `step` Bohr: both directions are
    evaluated (at a stationary point the cubic term decides which is
    downhill), `walk(surface, start) -> (mol, info)` relaxes from the lower,
    on `info['final_surface']` where the walk names one, and
    `hessian_at(surface, mol)` is the Hessian at the new minimum, which is
    tested again. A second saddle is reported and not left: the check stops.
    cache_dir: the first Hessian's force cache (`surface_hessian`); the
    second Hessian keeps its forces in its own subdirectory 'second',
    `hessian_at(surface, mol, cache_dir=...)`. begun: the start (Bohr) of an
    escape walk an earlier launch began; where it is one of the two displaced
    starts it is the one taken: the two sides of a symmetric saddle have one
    energy, and its last digits would choose anew.

    The record: 'first' and 'second' (`saddle_test` of each Hessian), 'status'
    ('minimum', 'escaped', 'escape walk failed: ...' or 'second saddle:
    stopped'), and after an escape 'step_bohr', the 'direction' taken (+1 or
    -1 along the first mode), 'energies' at both displaced starts and the
    re-walk's 'energy_drop' (Hartree, saddle minus new minimum).
    """
    first = saddle_test(hessian, mol.atom_coords(), tol)
    record = {'first': first, 'second': None, 'status': 'minimum'}
    if not first['saddle']:
        return mol, None, hessian, record
    x = mol.atom_coords()
    starts = [molecule_at(mol, x + sign * step * first['mode'])
              for sign in (+1, -1)]
    energies = [float(lockstep(surface.total_energy(lockstep_geometry(m))))
                for m in starts]
    k = int(np.argmin(energies))
    if begun is not None:
        k = next((i for i, m in enumerate(starts)
                  if np.array_equal(m.atom_coords(), begun)), k)
    at_saddle = float(lockstep(surface.total_energy(lockstep_geometry(mol))))
    moved, info = walk(surface, starts[k])
    record.update(step_bohr=float(step), direction=(+1, -1)[k],
                  energies=energies, energy_at_saddle=at_saddle)
    if not info.get('converged'):
        record['status'] = f'escape walk failed: {info.get("status")}'
        return moved, info, None, record
    record['energy_drop'] = at_saddle - float(info['energy'])
    final = info.get('final_surface', surface)
    hess = (hessian_at(final, moved) if cache_dir is None else
            hessian_at(final, moved,
                       cache_dir=os.path.join(cache_dir, 'second')))
    second = saddle_test(hess, moved.atom_coords(), tol)
    record['second'] = second
    record['status'] = ('second saddle: stopped' if second['saddle']
                        else 'escaped')
    return moved, info, hess, record


def walk_numerics(surface, numerics=None):
    """The `WalkNumerics` a walk on `surface` takes: `numerics.walk` where
    given, else the surface's own `Numerics` (`surface_numerics`), else the
    defaults. A `numerics` beside a surface that holds one may differ from it
    in its walk section only (`derived_walk` makes it); any other difference
    is refused, the surface's energies standing on its own."""
    held = surface_numerics(surface)
    if numerics is None:
        return (held or Numerics()).walk
    if held is not None:
        require_same_identity(held.identity(),
                              replace(numerics, walk=held.walk).identity(),
                              'the walk against its surface')
    return numerics.walk


def derived_walk(of, reason, **walk):
    """The `Numerics` of a walk with the `walk` fields changed (max_cycle,
    trust, trust_max, trust_min, ...): `of`'s own -- a `Numerics`, or the one
    a surface holds (`surface_numerics`), the defaults for none -- derived
    with `reason`, unchanged where nothing differs."""
    base = of if isinstance(of, Numerics) else (
        None if of is None else surface_numerics(of))
    base = Numerics() if base is None else base
    changes = {k: v for k, v in walk.items() if getattr(base.walk, k) != v}
    return base.derive(reason, walk=changes) if changes else base


def optimize(surface, mol=None, hess_init=None, conv=None, refreeze=0,
             verbose=True, nudge=None, checkpoint=None, resume=None,
             numerics=None, hold=None):
    """Relax `surface`'s state. Returns (mol, info).

    numerics: the walk's settings (`walk_numerics`: max_cycle, trust,
        trust_max, trust_min of `Numerics.walk`); None walks on the
        surface's own `Numerics` (the defaults where it holds none). Beside a
        surface that holds one it may differ from it in its walk section
        only.

    nudge: the walk starts `start_nudge(surface, mol, nudge)` away from
        `mol`: by default START_NUDGE_BOHR on an excited-state surface, so a
        symmetric start can reach a symmetry-broken minimum; 0 starts
        exactly at `mol`. `info['start_nudge']` records it. The refreeze
        passes start at the previous minimum and are not nudged, and a walk
        taken up from `resume` goes on from its stored geometry, not nudged
        (`resumed_nudge`).

    hold: a `HeldPointGroup` (`Base.geometry.point_group`) the walk is held in,
        or None: the start is symmetrized onto it, the nudge and every force
        are projected onto its totally symmetric displacements, the refreeze
        passes included (`holding`), and `info['held_point_group']` records
        the group and the largest asymmetry of the geometry the walk ends at.

    A trust-region quasi-Newton method: RFO step, BFGS Hessian, translations
    and rotations projected out, and steps that turn out badly -- or whose
    evaluation raises `StepFailed` -- are REJECTED and retried smaller rather
    than merely followed by a smaller radius. Any other exception an
    evaluation raises is not about the step and leaves the walk.

    `trust` starts at 0.1 Bohr rather than the 0.3 a ground-state optimizer
    would use: the first step is taken on a guessed Hessian, and a longer one
    can carry a quasiparticle root past where the frozen Newton seed finds it.
    Without rejection an excited-state surface can walk into nonsense (on
    water's dissociative S1, oscillation at the maximum radius until the
    Casida problem loses positive-definiteness).

    hess_init: an initial Cartesian Hessian, or None for a scaled identity.
        Passing the ground-state analytic Hessian (`normal_modes` builds one
        anyway for the Huang-Rhys factors) typically halves the cycle count:
        the excited surface has similar curvature to the ground one, which is
        what a quasi-Newton method needs and cannot guess. Another walk's
        final `info['hessian']` -- the singlet's at its minimum, for the
        triplet started there -- is the same kind of guess.

    `info['hessian']` is the BFGS Hessian the walk ended with, (3N, 3N) in
    Ha/Bohr^2, the refrozen walk's after a refreeze.
    refreeze: 1 runs the refreeze loop: rebuild the frozen conventions at
        the converged geometry (`surface.refreeze`), measure the drift there,
        relax on the rebuilt surface, and again while the drift is above
        REFREEZE_TOL_MEV, at most REFREEZE_MAX_PASSES passes
        (`refreeze_pass`; refused beyond). 0 reports the single-surface
        minimum with the drift unmeasured and marks the record
        `refreeze: 'not measured'` (`refreeze_asked`); a first pass that did
        not converge is marked 'not measured: the first pass did not
        converge'. Both leave `refreeze_drift` and `refreeze_shift` null.
        `info['final_surface']` is the surface the last walk ran on, where
        the reported energy belongs, and `converged`, `status`, `cycles` and
        `opt_grad_max` are that walk's.

    `info['opt_grad_max']` is max |dE/dR| at the converged geometry R*, the
    residual the convergence test was applied to -- not the driving force at
    the input geometry R0, which is what `grad_max` means wherever a gradient
    is reported at a fixed geometry (a history entry's `grad_max` is the
    largest component of the force at that entry's geometry).

    conv: thresholds overriding GEOM_OPT_CONV (`resolved_conv`). Its force
        entry is `opt_grad_max`.

    A state that stops existing along the path -- dissociative, or a reference
    that goes singlet/triplet unstable, each a `StepFailed` at every radius --
    is reported as `info['status']`, not raised: the geometries up to that
    point are still the useful output.

    The start and every accepted step are committed to the surface's root
    following (`surface.commit`); a rejected step never is.

    A converged walk asks the surface to confirm its minimum
    (`surface.confirm`: an ADC(2) model runs the fold's full completeness
    check there). A flag back (a state crossed below the one followed) marks
    the walk not converged: `converged` False, `status` saying so, the flags
    in `info['walk_flags']`, and no refreeze (`confirmed_minimum`).

    checkpoint: `checkpoint(state)` after the start and every accepted
        step of either pass, `state` the walk at that point (`walk_state`);
        resume: such a state, read back, from which the walk goes on instead
        of starting at `mol` (in the refrozen pass, `resumed_refreeze`), on
        the surface rebuilt from its record (`restored_surface`), taking the
        steps the uninterrupted walk would have taken to the bit.
        `info['resume']` says which pass it resumed in and how many
        evaluations it reused.

    Under ranks every rank runs this walk on evaluations locked to rank 0's
    (`surface.evaluate`), and every rank comes back holding rank 0's geometry
    and record.
    """
    walk = walk_numerics(surface, numerics)
    max_cycle, trust = walk.max_cycle, walk.trust
    trust_max, trust_min = walk.trust_max, walk.trust_min
    mol = surface.mol0 if mol is None else mol
    refreeze = refreeze_asked(refreeze)
    start, nudged = start_nudge(surface, mol, resumed_nudge(nudge, resume),
                                hold)
    with holding(hold):
        mol_opt, info = with_final_surface(surface, *_trust_region_walk(
            surface, start, max_cycle, trust, trust_max, trust_min, hess_init,
            conv, refreeze, verbose, checkpoint=checkpoint, resume=resume))
    info['start_nudge'] = nudged
    held_record(info, hold, mol_opt)
    return mol_opt, info


def held_coordinates(coords):
    """(3 natm,) Bohr: `coords` symmetrized onto the group the walk in flight
    is held in (`held`), or `coords` as they are in a walk held in none.

    geomeTRIC steps in its own internal coordinates, whose back-transformation
    does not keep a point group: a held walk handed only the totally
    symmetric force still drifts off the group (formaldehyde in C2v, by
    0.04 Bohr on a Hartree-Fock surface). Evaluated at the symmetrized point
    P x, the walk minimizes E(P x), whose gradient P g(P x) is the projected
    force it is handed, so every evaluated geometry, and the minimum, is in
    the group."""
    hold = held()
    if hold is None:
        return coords
    return hold.symmetrize(coords).ravel()


class HeldWalkLeftGroup(RuntimeWarning):
    """A walk held in a point group ended further than
    HOLD_POINT_GROUP_TOL_BOHR from it (flag 'held_walk_left_group')."""


def held_record(info, hold, mol_opt):
    """`info['held_point_group']`: the group a held walk was held in and the
    largest asymmetry of its last geometry (Bohr); nothing for a walk held in
    none. An asymmetry above HOLD_POINT_GROUP_TOL_BOHR is warned about
    (`HeldWalkLeftGroup`) and named in `info['walk_flags']`
    ('held_walk_left_group'): the walk ended outside the group it was held
    in, and its geometry is not the group's stationary point."""
    if hold is None:
        return
    asymmetry = hold.asymmetry(mol_opt.atom_coords())
    info['held_point_group'] = dict(hold.record(), asymmetry_bohr=asymmetry)
    if asymmetry > HOLD_POINT_GROUP_TOL_BOHR:
        walk_flags = list(info.get('walk_flags') or [])
        flag('held_walk_left_group',
             f'a walk held in {hold.group} ended {asymmetry:.2e} Bohr off '
             f'the group, above HOLD_POINT_GROUP_TOL_BOHR = '
             f'{HOLD_POINT_GROUP_TOL_BOHR:.0e} Bohr: its geometry is not the '
             f"group's stationary point", HeldWalkLeftGroup, into=walk_flags)
        info['walk_flags'] = walk_flags


def forget_frames(exc):
    """Clear the frames an event a walk answers was raised through, its
    causes' included. They hold the arrays of the evaluation that raised it,
    which would stand beside those of the rebuilt surface's."""
    while exc is not None:
        traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__


def rebuild_repeats(surface, mol, exc):
    """Whether `surface`, rebuilt at the last accepted geometry `mol` for
    `exc`, would hold the conventions that refused: a `ConventionsLost` that
    names edge links alone, no orbital to take into a group, and the answer of
    the surface's driven half (`ExcitedStateChain.rebuild_repeats`,
    `SolvatedSurface.rebuild_repeats`), one on every rank. False for any other
    event, and for a surface that gives no answer: it is rebuilt.

    Asked for a step only (`refreeze_walk`). A refusal at the walk's start
    (`start_refreeze`) is refrozen without the question: a solvated surface
    freezes at the next geometry evaluated, the start, and not at the keys."""
    if (not isinstance(exc, ConventionsLost) or exc.conventions is None
            or exc.mixing or not getattr(exc, 'links', ())):
        return False
    ask = getattr(driven_chain(unwrapped(surface)), 'rebuild_repeats', None)
    return ask is not None and lockstep(bool(ask(mol)))


def convention_refreeze(surface, mol, exc):
    """`surface` refrozen at the accepted geometry `mol` with the orbitals a
    `ConventionsLost` at a trial geometry names absorbed into their group
    (`FrozenConventions.absorb`), or on the grown pivot count a `PivotsShort`
    asks for (`FrozenFactorization.ask_more_points`), or with the pole model
    fitted afresh there for a `QuasiparticleModelLost`, or None: another
    failure, a refusal naming no partner and no edge link, or one whose
    absorption or growth grows nothing, where the rebuild would be the
    conventions that refused. The frames of `exc` are cleared first
    (`forget_frames`)."""
    forget_frames(exc)
    if isinstance(exc, QPRootSwitched):
        # the same surface, the switched branches pinned at the trial
        return surface if exc.switches else None
    if isinstance(exc, QPBranchLost):
        # the lost orbitals leave the set at the accepted geometry
        return refrozen_at(surface, mol) if exc.lost else None
    if isinstance(exc, QuasiparticleModelLost):
        # the pole model fitted afresh at the accepted geometry
        return refrozen_at(surface, mol)
    if isinstance(exc, PivotsShort):
        if not exc.factorization.ask_more_points(exc):
            return None
        return refrozen_at(surface, mol)
    if not isinstance(exc, ConventionsLost) or exc.conventions is None:
        return None
    links = getattr(exc, 'links', ())
    if not (exc.mixing or links) or not exc.conventions.absorb(
            exc.mixing, links):
        # a refusal naming no partner and no edge link, or one whose
        # absorption grows nothing: the rebuild would refuse again. Links
        # alone (a set with no group to absorb into) still refreeze: the edge
        # leaves with its partner (`qp_set.linked_edges_leave`)
        return None
    # the recovery refreeze resolves the unit that was refused
    with recovering_refusal(exc):
        return refrozen_at(surface, mol)


def start_refreeze(walk, exc):
    """Before anything is accepted, `walk.surface` refrozen for a convention
    event at the walk's start, its event recorded in
    `walk.convention_refreezes` (no energy before it): True, and the start
    is evaluated again; False for another failure, a refreeze that grows
    nothing or whose rebuild raises (REBUILD_FAILURES, in its event), or a
    walk past WALK_CONVENTION_REFREEZES_MAX events.

    A `PivotsShort` is refrozen at the start `walk.mol` on the grown pivot
    count it asks for, a `QuasiparticleModelLost` with the self-energy model
    built afresh there. A `ConventionsLost` naming partners (a frozen group
    mixed with orbitals outside it between the keys' geometry and a nudged
    or displaced start) is refrozen where its keys are, with those orbitals
    absorbed into the group: `absorbed` is in the keys' indices, and the
    start is then matched against the group that holds them. A walk held
    in a point group is not refrozen at keys further than
    HOLD_POINT_GROUP_TOL_BOHR from it."""
    if (not isinstance(exc, (PivotsShort, ConventionsLost,
                             QuasiparticleModelLost))
            or counted_refreezes(walk.convention_refreezes)
            >= WALK_CONVENTION_REFREEZES_MAX):
        return False
    lost = isinstance(exc, ConventionsLost)
    if lost and getattr(exc.conventions, 'key_mol', None) is None:
        return False
    at = exc.conventions.key_mol if lost else walk.mol
    hold = held()
    if hold is not None and hold.asymmetry(at.atom_coords()) > \
            HOLD_POINT_GROUP_TOL_BOHR:
        # a held walk is refrozen only where its group holds
        return False
    try:
        rebuilt = convention_refreeze(walk.surface, at, exc)
    except REBUILD_FAILURES as failed:
        # the start fails with what it raised; the event says why no surface
        # could be rebuilt for it
        walk.convention_refreezes.append(
            convention_event(0, exc, None, None, None, failed))
        if isinstance(failed, WALK_NUMERICAL_EVENTS):
            numerical_event_status(failed)
        return False
    if rebuilt is None:
        return False
    walk.surface = rebuilt
    walk.convention_refreezes.append(
        convention_event(0, exc, None, None, None))
    if getattr(walk, 'verbose', False):
        how = ('with the orbitals it names absorbed at the keys\' geometry'
               if lost else 'with the self-energy model built afresh'
               if isinstance(exc, QuasiparticleModelLost) else
               f'on {exc.factorization.pivot_request} pivoted points')
        print(f'  [opt   0] {walk.convention_refreezes[-1]["status"]}: '
              f'refrozen at the start {how}', flush=True)
    return True


def round_carries(jump):
    """Whether a round started by `jump` (meV) keeps the Hessian and radius
    the walk has built: its size is within WALK_ROUND_CARRY_MEV."""
    return abs(jump) <= WALK_ROUND_CARRY_MEV


def convention_event(cycle, exc, trust, e_before, e_after, failed=None,
                     starts=None, stood=(), carried=None, counted=True,
                     chained=()):
    """The record of one convention refreeze of a walk; `failed`, the
    error of a rebuild that raised or of a rebuilt surface that did not
    evaluate (REBUILD_FAILURES, e_after None), or the `StepFailed` of one
    whose jump ended the rounds (`RefreezeRoundsExhausted`, e_after its
    energy); `starts`, the round a jump started (`refreeze_round`), else
    None; e_before None at the walk's start (`start_refreeze`); `carried`,
    what that round kept of the walk's Hessian and radius
    (`hessian_carried`, `trust_carried`; None for an event that started
    none); `counted`, whether the event counts against
    WALK_CONVENTION_REFREEZES_MAX (`refreeze_walk`); `chained`, the
    `QPBranchLost`s the rebuilt surface raised at the geometry it was
    rebuilt at, each answered inside the event (`evaluate_refrozen_chained`),
    listed as `qp_lost_at_refreeze`."""
    carried = carried or {}
    # a geomeTRIC round restarts on geomeTRIC's own radius: None
    switches = getattr(exc, 'switches', None)
    conventions = getattr(exc, 'conventions', None)
    out = {'cycle': int(cycle),
           'trust': None if trust is None else float(trust),
           'absorbed': ([] if conventions is None else
                        [list(g) for g in conventions.absorbed]),
           'e_before': None if e_before is None else float(e_before),
           'e_after': None if e_after is None else float(e_after),
           'jump_meV': (None if e_after is None or e_before is None else
                        (float(e_after) - float(e_before)) * HARTREE_TO_MEV),
           'round': starts,
           'hessian_carried': carried.get('hessian_carried'),
           'trust_carried': carried.get('trust_carried'),
           'status': f'{type(exc).__name__}: {exc}', 'refrozen': failed is None,
           'counted': bool(counted)}
    lost = getattr(exc, 'lost', None)
    if lost is not None:
        out['qp_lost'] = [{k: e.get(k) for k in ('orbital', 'root', 'z')}
                          for e in lost]
    if chained:
        out['qp_lost_at_refreeze'] = [
            {k: e.get(k) for k in ('orbital', 'root', 'z')}
            for lost_there in chained for e in lost_there.lost]
    if switches is not None:
        out['qp_switches'] = [
            {k: e.get(k) for k in ('orbital', 'left_root', 'left_z', 'root',
                                   'z', 'jump_meV', 'surface')}
            for e in switches]
    if isinstance(exc, PivotsShort):
        # the count the refreeze asked for, beside the one that refused
        out['pivot_points'] = {'refused': int(exc.factorization.M),
                               'asked': exc.factorization.pivot_request}
    if stood:
        # the switches the rebuilt surface made at the geometry it was
        # rebuilt at, which stood there (`walk_evaluate`)
        out['qp_switches_at_refreeze'] = [
            {k: e.get(k) for k in ('orbital', 'left_root', 'left_z', 'root',
                                   'z', 'jump_meV', 'surface')}
            for e in stood]
    if failed is not None:
        out['failed'] = f'{type(failed).__name__}: {failed}'
    return out


def refreeze_failed_status(failed):
    """The status of a walk ended by a rebuilt surface that does not evaluate
    at the geometry it was rebuilt at, or whose jump there ended the rounds."""
    if isinstance(failed, RefreezeRoundsExhausted):
        return (f'convention refreeze failed: the rounds on the conventions '
                f'refrozen at the last accepted geometry do not settle '
                f'({type(failed).__name__}: {failed})')
    if isinstance(failed, RefreezeReproducedRefusal):
        return (f'convention refreeze failed: the conventions refrozen at the '
                f'last accepted geometry are the ones that refused '
                f'({type(failed).__name__}: {failed})')
    return (f'convention refreeze failed: the conventions refrozen at the last '
            f'accepted geometry do not evaluate there '
            f'({type(failed).__name__}: {failed})')


def counted_refreezes(events):
    """How many of a walk's convention events count against
    WALK_CONVENTION_REFREEZES_MAX: all but the free ones (`counted` False in
    the event, `refreeze_walk`); an event recorded before the rule, with no
    `counted`, counts."""
    return sum(1 for e in events if e.get('counted', True))


def grows_finite_set(exc, events):
    """Whether the refreeze for `exc` grows a set that only grows along a
    walk and is finite, so that refreezes of it cannot repeat without end: a
    `ConventionsLost` (its refreeze happens only where `absorb` grew the
    absorbed orbitals or their edge links, `convention_refreeze`), or a
    `QPRootSwitched` that pins an orbital no earlier event of the walk
    (`events`) pinned."""
    if isinstance(exc, ConventionsLost):
        return exc.conventions is not None and bool(
            exc.mixing or getattr(exc, 'links', ()))
    if isinstance(exc, QPRootSwitched):
        pinned = {s.get('orbital') for e in events
                  for s in (e.get('qp_switches') or ())}
        return any(s.get('orbital') not in pinned
                   for s in (exc.switches or ()))
    return False


def budget_spent_note(events):
    """The words a walk's status carries once a convention refusal was taken
    as an ordinary rejected step because the budget was used."""
    return (f'its {counted_refreezes(events)} counted convention refreezes '
            f'used WALK_CONVENTION_REFREEZES_MAX = '
            f'{WALK_CONVENTION_REFREEZES_MAX}, so the refusal was taken as '
            f'an ordinary rejected step')


def evaluate_refrozen_chained(walk, mol, chained):
    """`walk.evaluate_refrozen(mol)` of the rebuilt `walk.surface` at the
    accepted geometry `mol`. A branch that surface loses at `mol` itself
    (`QPBranchLost`: no root of the orbital is a quasiparticle there, as for
    a switch pinned at the trial whose new root is a satellite back at
    `mol`) is answered inside the same convention event, not by ending the
    walk: the orbital leaves the explicit set at `mol`
    (`convention_refreeze`), and the surface so rebuilt is evaluated there
    again. Each loss records only orbitals not lost before
    (`lose_qp_branches`), so the chain ends. Each loss answered is appended
    to `chained` and flagged 'qp_branch_lost_at_refreeze'; a loss that
    rebuilds nothing is raised (the refreeze does not evaluate)."""
    while True:
        try:
            return walk.evaluate_refrozen(mol)
        except QPBranchLost as lost:
            walk.drop_refrozen()
            again = convention_refreeze(walk.surface, mol, lost)
            if again is None:
                raise
            chained.append(lost)
            flag('qp_branch_lost_at_refreeze',
                 f'the surface rebuilt at the last accepted geometry lost '
                 f'quasiparticle branch(es) '
                 f'{[e.get("orbital") for e in lost.lost]} there: each '
                 f'leaves the explicit set at that geometry and the surface '
                 f'is rebuilt again inside the same event ({lost})',
                 RuntimeWarning, stacklevel=3)
            walk.surface = again


def end_at_refreeze(walk, exc, failed, radius, e_before, chained=None):
    """The refreeze for `exc` raised `failed` (REBUILD_FAILURES), in the
    rebuild or in the evaluation of the rebuilt surface: the walk stays where
    it was on the old surface and ends there, not converged, the event in its
    record. A failure that is no `StepFailed` is flagged as in a step
    (`numerical_event_status`). True, for `refreeze_walk`."""
    walk.convention_refreezes.append(convention_event(
        walk.event_cycle(), exc, radius, e_before,
        getattr(failed, 'e_after', None), failed, chained=chained))
    if isinstance(failed, WALK_NUMERICAL_EVENTS):
        numerical_event_status(failed)
    walk.refreeze_failure = refreeze_failed_status(failed)
    walk.say(walk.refreeze_failure)
    return True


def refreeze_walk(walk, exc, mol, e_before):
    """The one convention refreeze of both walkers: after a trial refused by a
    convention event `exc`, the walk on the conventions refrozen at the last
    accepted geometry `mol` (`convention_refreeze`), evaluated there against
    its energy `e_before` on the old surface.

    The radius kept is the walker's (`refreeze_radius`: the one it had, or
    shrunk when no step was accepted since the last refreeze, which
    `refrozen_here` counts through a jump too); an energy that
    jumps there starts a new round (`refreeze_round`), on the walk's starting radius and
    Hessian or, within WALK_ROUND_CARRY_MEV, on the ones it has built, and
    never on more than the shrunk radius. A
    refreeze that grows a finite set (`grows_finite_set`) and moves the energy
    there within REFREEZE_TOL_MEV is free; every other one is counted
    (`counted` in its event). False when `exc` is no such event, or when the
    walk has used WALK_CONVENTION_REFREEZES_MAX counted ones and this one
    would be counted too (`budget_spent` then says so, and the walker's
    status names it if the radius collapses): an ordinary rejected step. Else
    True; a rebuild that raises a numerical failure (REBUILD_FAILURES), a
    rebuilt surface that does not evaluate there, a jump past the rounds, or
    one that holds the very units that refused (`reproduces_refusal`), leaves
    the walk where it was on the old surface with `refreeze_failure` the status that ends it (module docstring).

    The walker provides `surface`, `rounds`, `refrozen_here`,
    `convention_refreezes`, `refreeze_failure`, `save` and: `refreeze_radius()`;
    `evaluate_refrozen(mol)` -> the energy at `mol` on the new surface;
    `drop_refrozen()`, undoing that evaluation; `adopt_refrozen(mol, radius,
    jump)` -> (the radius it walks on from there, what the round carried:
    {'hessian_carried', 'trust_carried'}, both None where `jump` is None); `event_cycle()`; `say(text)`.
    """
    spent = counted_refreezes(walk.convention_refreezes) >= \
        WALK_CONVENTION_REFREEZES_MAX
    growing = grows_finite_set(exc, walk.convention_refreezes)
    if spent and not growing:
        walk.budget_spent = budget_spent_note(walk.convention_refreezes)
        return False
    if rebuild_repeats(walk.surface, mol, exc):
        # a rejected step; the links are not recorded, the surface stays, and
        # the budget has no part in it
        walk.budget_spent = None
        forget_frames(exc)
        return False
    try:
        rebuilt = convention_refreeze(walk.surface, mol, exc)
    except REBUILD_FAILURES as failed:
        return end_at_refreeze(walk, exc, failed, walk.refreeze_radius(),
                               e_before)
    if rebuilt is None:
        return False
    radius = walk.refreeze_radius()
    old, walk.surface = walk.surface, rebuilt
    # the evaluation of the rebuilt surface at `mol` lets a switch to a
    # quasiparticle stand there (`walk_evaluate`, stood)
    walk.stood = stood = []
    chained = []
    try:
        try:
            e_after = evaluate_refrozen_chained(walk, mol, chained)
        finally:
            walk.stood = None
        if reproduces_refusal(exc, walk.surface):
            refused = RefreezeReproducedRefusal(exc, e_after)
            flag('convention_refreeze_reproduced_refusal',
                 f'{refused}; the walk ends here, not converged, instead of '
                 f'collapsing its trust radius at the same edge',
                 RuntimeWarning, stacklevel=2)
            raise refused
        jump = refreeze_round(e_before, e_after, walk.rounds)
        counted = not (growing and jump is None)
        if spent and counted:
            # past the budget only a refreeze that is free stands
            walk.surface = old
            walk.drop_refrozen()
            walk.budget_spent = budget_spent_note(walk.convention_refreezes)
            return False
    except REBUILD_FAILURES as failed:
        # every rank raised it (`mpi_grid.agreed`)
        walk.surface = old
        walk.drop_refrozen()
        return end_at_refreeze(walk, exc, failed, radius, e_before, chained)
    walk.refrozen_here += 1
    if jump is not None:
        walk.rounds += 1
    radius, carried = walk.adopt_refrozen(mol, radius, jump)
    walk.convention_refreezes.append(convention_event(
        walk.event_cycle(), exc, radius, e_before, e_after,
        starts=None if jump is None else walk.rounds, stood=stood,
        carried=carried, counted=counted, chained=chained))
    how = (f'trust kept {radius:.3e} Bohr' if jump is None else
           f'{jump:+.1f} meV: round {walk.rounds} from there, on the '
           + ('trust and Hessian it had built' if carried['hessian_carried']
              else 'trust it had built' if carried['trust_carried'] else
              'walk\'s starting trust and Hessian'))
    walk.say(f'conventions refrozen at the last accepted geometry, orbitals '
             f'{walk.convention_refreezes[-1]["absorbed"]} absorbed; '
             f'E {e_before:.10f} -> {e_after:.10f}, {how}')
    walk.save()
    return True


def refrozen_walker(walk, **fixed):
    """`walk_again(surface, mol, hessian, checkpoint, resume)` for the refreeze
    pass: `walk` run as a refrozen walk on `fixed`, from the given Hessian."""
    def walk_again(s, m, h, checkpoint=None, resume=None):
        return walk(s, m, hess_init=h, refrozen=True, checkpoint=checkpoint,
                    resume=resume, **fixed)
    return walk_again


@dataclass
class Trial:
    """One trial step of the Cartesian walk: its evaluation (`failed` holds
    the `StepFailed` message instead, `exc` the exception), the
    model-predicted energy change and the actual-to-predicted ratio."""
    failed: object
    exc: object
    g: object
    e: object
    d: object
    m: object
    pred: float
    ratio: float


class CartesianWalk:
    """The state of one Cartesian trust-region walk: the geometry, energy,
    projected gradient and BFGS Hessian at the last accepted point, the
    trust radius and the rejection count, and the record of the cycles."""

    def __init__(self, surface, mol, hess_init, trust, trust_max, trust_min,
                 refrozen, checkpoint):
        self.surface, self.mol = surface, mol
        self.trust, self.trust_max, self.trust_min = trust, trust_max, trust_min
        self.refrozen, self.checkpoint = refrozen, checkpoint
        n3 = 3 * mol.natm
        self.hess = (np.eye(n3) * 0.5 if hess_init is None
                     else np.asarray(hess_init, float).reshape(n3, n3).copy())
        # the radius and Hessian a round starts on (`refreeze_walk`)
        self.trust0, self.hess0 = trust, self.hess.copy()
        self.rounds = 1
        # a round that carried its Hessian, until its first step is accepted
        # (`reject_step` then takes the walk back to the round's start)
        self.probation = False
        self.hold_frame(mol.atom_coords())
        self.history, self.converged, self.status = [], False, 'ok'
        self.rejected = 0
        self.convention_refreezes = []
        # convention refreezes since the last accepted step, and the status of
        # a refreeze whose rebuilt surface did not evaluate (`refreeze_walk`)
        self.refrozen_here = 0
        self.refreeze_failure = None
        # set when a convention refusal past the budget was taken as an
        # ordinary rejected step (`refreeze_walk`)
        self.budget_spent = None
        # where the walk crossed the reference (`ReferenceCrossed`)
        self.reference_crossed = None
        # the lowest Omega below zero of a triplet walk
        self.below = TripletBelowReference()

    def hold_frame(self, coords):
        """Project rigid motion out of the walk at the geometry `coords`
        (natm, 3) Bohr: the walk's start, held over all its steps."""
        self.frame = np.array(coords, float).reshape(-1, 3)
        tr = translation_rotation_basis(self.frame)
        self.proj = np.eye(self.frame.size) - tr.T @ tr

    def at(self, xvec, trial=True):
        """(projected gradient, energy, diagnostics, molecule) at `xvec`;
        trial False for the walk's first geometry (`walk_evaluate`)."""
        m = molecule_at(self.mol, xvec)
        g, e, d = walk_evaluate(self.surface, m, trial,
                                stood=getattr(self, 'stood', None))
        self.below.note(m, d)
        return self.proj @ g.ravel(), e, d, m

    def save(self):
        """The checkpoint of the walk as it stands."""
        if self.checkpoint is not None:
            self.checkpoint(walk_state(
                self.surface, 1 if self.refrozen else 0, 'internal',
                self.m_cur.atom_coords(), self.e, self.g, self.diags,
                self.hess, self.history, trust=self.trust,
                rejected=self.rejected, rounds=self.rounds,
                convention_refreezes=list(self.convention_refreezes),
                carry_probation=self.probation, start_hessian=self.hess0,
                start_trust=self.trust0, frame_coords=self.frame,
                refrozen_here=self.refrozen_here))

    def start_or_resume(self, resume):
        """Evaluate the start, or take the walk up as it stood after its last
        accepted step (no evaluation). Returns the record of a start that
        fails to evaluate, else None."""
        if resume is not None:
            self.x = np.asarray(resume['coords'], float).ravel().copy()
            self.g = np.asarray(resume['gradient'], float)
            self.e = resume['energy']
            self.diags = {'omega': resume['omega'],
                          'step_flags': resume.get('step_flags')}
            self.hess = resume['hessian'].copy()
            self.trust, self.rejected = resume['trust'], resume['rejected']
            self.history = list(resume['history'])
            # a relaunch is not nudged (`resumed_nudge`), so its start is not
            # the one the stopped walk projected rigid motion out at
            if resume.get('frame_coords') is not None:
                self.hold_frame(resume['frame_coords'])
            # the rounds walked, and the starting radius and Hessian a
            # rejected carry goes back to (states written before they were kept hold none)
            self.rounds = resume.get('rounds', 1)
            self.convention_refreezes = list(
                resume.get('convention_refreezes') or [])
            self.probation = bool(resume.get('carry_probation', False))
            self.refrozen_here = resume.get('refrozen_here', 0)
            if resume.get('start_hessian') is not None:
                self.hess0 = np.asarray(resume['start_hessian'], float).copy()
                self.trust0 = resume['start_trust']
            self.m_cur = molecule_at(self.mol, self.x)
            return None
        self.x = self.mol.atom_coords().ravel().copy()
        while True:
            try:
                self.g, self.e, self.diags, self.m_cur = self.at(self.x,
                                                                 False)
                break
            except StepFailed as exc:
                # a convention event at the start: refrozen before any step
                # (`start_refreeze`)
                if start_refreeze(self, exc):
                    continue
                # a refrozen surface that does not evaluate at the minimum of
                # the surface it was rebuilt from is broken, not a walk that
                # went nowhere
                if self.refrozen and not isinstance(exc, ReferenceCrossed):
                    raise
                out = {'converged': False, 'cycles': 0, 'history': [],
                       'status': f'{type(exc).__name__}: {exc}',
                       'convention_refreezes':
                           list(self.convention_refreezes)}
                if isinstance(exc, ReferenceCrossed):
                    out['reference_crossed'] = exc.record()
                return out
            except WALK_NUMERICAL_EVENTS as exc:
                if self.refrozen:
                    raise           # `_refreeze_pass` keeps its minimum
                return {'converged': False, 'cycles': 0, 'history': [],
                        'status': numerical_event_status(exc),
                        'convention_refreezes':
                            list(self.convention_refreezes)}
        commit(self.surface, self.m_cur)
        self.save()
        return None

    def plan_step(self, cycle, verbose):
        """The RFO step of this cycle; its cycle is recorded and reported."""
        g, e, trust = self.g, self.e, self.trust
        self.gmax, self.grms = np.abs(g).max(), np.sqrt((g ** 2).mean())
        step = _rfo_step(self.hess, g, trust, self.proj)
        self.smax = np.abs(step).max()
        self.srms = np.sqrt((step ** 2).mean())
        # `omega` is None on a ground-state surface, which has no excitation.
        omega = self.diags.get('omega')
        self.history.append({'cycle': cycle, 'e': e, 'omega': omega,
                             'grad_max': self.gmax, 'grad_rms': self.grms,
                             'step_max': self.smax, 'trust': trust,
                             'rejected': self.rejected,
                             **step_flags(self.diags)})
        if verbose:
            om_txt = ('' if omega is None
                      else f'  Om = {omega * HARTREE_TO_EV:8.4f} eV')
            print(f'  [opt {cycle:3d}] E = {e:.10f}{om_txt}  '
                  f'|g|max {self.gmax:.2e} rms {self.grms:.2e}  '
                  f'step {self.smax:.2e}  trust {trust:.3f}', flush=True)
        return step

    def has_converged(self, conv):
        """Whether the gradient and the planned step are within `conv`."""
        return bool(self.gmax < conv['opt_grad_max']
                    and self.grms < conv['grad_rms']
                    and self.smax < conv['step_max']
                    and self.srms < conv['step_rms'])

    def take_step(self, step):
        """Evaluate the trial geometry `x + step` as a `Trial`."""
        pred = self.g @ step + 0.5 * step @ (self.hess @ step)
        failed = error = g_new = e_new = d_new = m_new = None
        try:
            g_new, e_new, d_new, m_new = self.at(self.x + step)
        except StepFailed as exc:
            # a root lost, a Casida problem broken or a followed state gone at
            # the trial geometry: the step was too long, and only a radius
            # that collapses is a real failure
            failed, error = f'{type(exc).__name__}: {exc}', exc
        except WALK_NUMERICAL_EVENTS as exc:
            # no shorter step helps: the walk ends (`descend`)
            return Trial(None, exc, None, None, None, None, pred, 0.0)
        ratio = 0.0 if failed else (
            (e_new - self.e) / pred if abs(pred) > 1e-14 else 0.0)
        return Trial(failed, error, g_new, e_new, d_new, m_new, pred, ratio)

    # the walker's half of `refreeze_walk`
    def refreeze_radius(self):
        return (max(self.trust * WALK_STEP_SHRINK, self.trust_min)
                if self.refrozen_here else self.trust)

    def evaluate_refrozen(self, mol):
        self.refrozen_point = self.at(self.x)
        return self.refrozen_point[1]

    def drop_refrozen(self):
        self.refrozen_point = None

    def adopt_refrozen(self, mol, radius, jump):
        self.g, self.e, self.diags, self.m_cur = self.refrozen_point
        self.refrozen_point = None
        carried = {}
        if jump is None:
            self.trust = radius
        else:
            kept = self.probation = round_carries(jump)
            carried = {'hessian_carried': kept, 'trust_carried': kept}
            if kept:
                self.trust = radius
            else:
                self.trust, self.hess = self.trust0, self.hess0.copy()
                if self.refrozen_here > 1:
                    # refused before on this geometry: a shorter step
                    self.trust = min(self.trust, radius)
        commit(self.surface, self.m_cur)
        return self.trust, carried

    def event_cycle(self):
        return self.history[-1]['cycle']

    def say(self, text):
        if self.verbose:
            print(f'  [opt {self.event_cycle():3d}] {text}', flush=True)

    def is_rejected(self, trial):
        """A failed evaluation, or an energy rise against a predicted fall."""
        return bool(trial.failed
                    or (trial.e > self.e and trial.pred < 0))

    def reject_step(self, trial):
        """Shrink the radius after a rejected step; True when it has
        collapsed below `trust_min` and the walk ends."""
        self.trust *= WALK_STEP_SHRINK
        self.rejected += 1
        if self.probation:
            shrunk = self.trust
            self.drop_carry()
            if isinstance(trial.exc, ConventionsLost):
                # the step the conventions refused is not tried again
                self.trust = min(self.trust, shrunk)
        if self.trust < self.trust_min:
            failed = trial.failed
            self.status = (
                f'trust radius collapsed at {self.trust:.1e} Bohr; '
                + (f'the state stopped evaluating ({failed})'
                   if failed else
                   'the surface is not locally quadratic here (a '
                   'crossing, or a state losing its identity)')
                + (f'; {self.budget_spent}'
                   if failed and self.budget_spent else ''))
            return True
        self.history[-1]['rejected'] = self.rejected
        return False

    def drop_carry(self):
        """The first step of a round that carried its Hessian was rejected:
        the walk goes back to its starting radius and Hessian, and the event
        of the round says so."""
        self.probation = False
        self.trust, self.hess = self.trust0, self.hess0.copy()
        event = next(e for e in reversed(self.convention_refreezes)
                     if e['round'] is not None)
        event['hessian_carried'] = event['trust_carried'] = False
        event['carry_reset'] = (f'the first step of round {self.rounds} was '
                                f'rejected at cycle {self.event_cycle()}')

    def accept_step(self, step, trial):
        """BFGS-update the Hessian, adapt the radius, move, commit, save."""
        self.hess = bfgs_update(self.hess, step, trial.g - self.g)
        self.trust = adapted_trust(self.trust, trial.ratio, self.trust_max,
                                   self.trust_min)
        self.x, self.g, self.e = self.x + step, trial.g, trial.e
        self.diags, self.m_cur = trial.d, trial.m
        self.refrozen_here = 0
        self.probation = False
        commit(self.surface, self.m_cur)
        self.save()

    def descend(self, budget, conv, verbose):
        """Cycle until converged, the radius collapses, a convention
        refreeze fails or the budget ends: that of this launch, so a walk
        that ran out of steps goes on when it is taken up again."""
        self.verbose = verbose
        done = len(self.history)
        for cycle in range(done, done + budget):
            step = self.plan_step(cycle, verbose)
            if self.has_converged(conv):
                self.converged = True
                break
            trial = self.take_step(step)
            if isinstance(trial.exc, WALK_NUMERICAL_EVENTS):
                self.status = numerical_event_status(trial.exc)
                break
            if isinstance(trial.exc, ReferenceCrossed):
                self.reference_crossed = trial.exc.record()
                self.status = f'ReferenceCrossed: {trial.exc}'
                break
            if trial.failed and refreeze_walk(self, trial.exc, self.m_cur,
                                              self.e):
                if self.refreeze_failure is not None:
                    self.status = self.refreeze_failure
                    break
                continue
            if self.is_rejected(trial):
                if self.reject_step(trial):
                    break
                continue
            self.accept_step(step, trial)
        if self.status == 'ok' and not self.converged:
            # Exhausting the cycle budget is not a clean finish: the last
            # geometry is not a minimum.
            self.status = (f'max_cycle ({budget}) reached without '
                           f'convergence')

    def record(self, resume):
        """The walk's record, `final_surface` on a walk that is not refrozen."""
        residual = float(np.abs(self.g).max())
        info = {'converged': self.converged, 'cycles': len(self.history),
                'history': self.history, 'energy': self.e,
                'omega': self.diags.get('omega'),
                'opt_grad_max': residual,
                'rejected': self.rejected, 'status': self.status,
                'convention_refreezes': list(self.convention_refreezes),
                'rounds': self.rounds, 'optimizer': 'internal', 'hessian': self.hess.copy(),
                'walk_resolution': (walk_resolution(
                    self.g, self.hess, self.m_cur.atom_coords())
                    if self.converged else None)}
        if self.reference_crossed is not None:
            info['reference_crossed'] = self.reference_crossed
        self.below.into(info)
        if resume is not None:
            info['resume'] = {'pass': 1 if self.refrozen else 0,
                              'evaluations_reused': len(resume['history'])}
        # the surface walked, which a resumed walk rebuilt from its record
        # and a convention event refroze
        info['final_surface'] = self.surface
        return info


def confirmed_minimum(surface, mol, info):
    """`info` of a walk converged at `mol`, marked not converged when the
    surface does not confirm that minimum (gradients.surface.confirm):
    `converged` False, `status` naming the flags, which go to `walk_flags`."""
    flags = confirm(surface, mol)
    if flags:
        names = sorted({f['flag'] for f in flags})
        info.update(converged=False,
                    status=f'converged geometry not confirmed ({", ".join(names)})')
        info['walk_flags'] = list(info.get('walk_flags') or []) + flags
    return info


def finish_walk(info, refreeze):
    """`info` marked with why its refreeze drift is null (never measured)."""
    # a refreeze asked for on a run that never converged had no minimum to
    # refreeze at, which is not the same as one that ran and found nothing
    info.update(refreeze_drift=None, refreeze_shift=None,
                refreeze=('not measured' if not refreeze else
                          'not measured: the first pass did not converge'))
    return info


def _trust_region_walk(surface, mol, max_cycle, trust, trust_max, trust_min,
                       hess_init, conv, refreeze, verbose, refrozen=False,
                       checkpoint=None, resume=None):
    """The method `optimize` documents; a `refrozen` walk raises when its start
    fails to evaluate, and every walk raises what is not a `StepFailed`."""
    conv = resolved_conv(conv)
    # a refrozen walk is a new surface and starts at the constructor's radius
    walk_again = refrozen_walker(
        _trust_region_walk, max_cycle=max_cycle, trust=trust,
        trust_max=trust_max, trust_min=trust_min, conv=conv, refreeze=0,
        verbose=verbose)
    if resume is not None and not refrozen:
        before = surface_of_minimum(surface, resume)
        surface = restored_surface(surface, resume['surface'],
                                   resume.get('identity'))
        if resume['pass'] >= 1:
            return resumed_refreeze(walk_again, surface, mol, resume,
                                    verbose, checkpoint, before)
    walk = CartesianWalk(surface, mol, hess_init, trust, trust_max,
                         trust_min, refrozen, checkpoint)
    failed_start = walk.start_or_resume(resume)
    if failed_start is not None:
        return mol, failed_start
    walk.descend(max_cycle, conv, verbose)
    info = walk.record(resume)
    if walk.converged:
        info = confirmed_minimum(walk.surface, walk.m_cur, info)
    if refreeze and info['converged']:
        return refreeze_pass(walk_again, walk.surface, walk.m_cur, info,
                             verbose, checkpoint=checkpoint)
    return walk.m_cur, finish_walk(info, refreeze)


# ---------------------------------------------------------------------------
# geomeTRIC: internal coordinates, when it is installed
# ---------------------------------------------------------------------------

def optimize_geometric(surface, mol=None, converge='GAU', coordsys='tric',
                       refreeze=0, verbose=True, workdir=None, hess_init=None,
                       nudge=None, checkpoint=None, resume=None, conv=None,
                       numerics=None, hold=None):
    """Relax `surface`'s state through geomeTRIC. Returns (mol, info).

    nudge: the symmetry-breaking start, as in `optimize` (`start_nudge`).
    hold: the point group the walk is held in, as in `optimize`.

    numerics: the walk's settings as in `optimize` (`walk_numerics`):
        geomeTRIC takes at most `max_cycle` steps and ends a walk whose
        trust radius falls below `trust_min`; its trust radius is its own.
    converge: geomeTRIC's convergence set; conv: thresholds overriding it,
        named as in GEOM_OPT_CONV (`geometric_criteria`).

    Preferred over `optimize` beyond a handful of atoms: the Cartesian
    optimizer's step count grows with the system because Cartesians couple
    every internal degree of freedom to every other, while geomeTRIC's TRIC
    coordinates (bonds, angles, torsions plus rigid-body fragments) need far
    fewer cycles, each of which is a full BSE@GW gradient.

    It is an optional dependency and not in the environment by default:

        pip install --no-deps --target <dir> geometric   # numpy/scipy already present
        PYTHONPATH=<dir> python ...

    `--no-deps` matters: a plain install pulls numpy 2.x, which shadows the
    environment's 1.23 and breaks the compiled pyscf against it.

    geomeTRIC is imported, never vendored: its licence is BSD 3-clause with an
    added clause (no inclusion in machine-learning training datasets), and
    redistributing its source would take on the notice obligation and that
    restriction, while depending on it imposes nothing. Hence the import guard
    and the dependency-free Cartesian `optimize` fallback.

    The engine reports `surface.total_gradient` through `surface.evaluate`,
    so the optimization runs on one smooth surface, and `refreeze` measures
    its drift from the one the fit would choose at the end.

    refreeze: 0 or 1, exactly as `optimize` (`refreeze_pass`).

    `info['opt_grad_max']` is max |dE/dR| at the converged geometry R*, the
    residual, and not the driving force at R0 that `grad_max` means elsewhere.

    hess_init: a starting Cartesian Hessian in Ha/Bohr^2 (geomeTRIC's
        `hess_data`, transformed to its internal coordinates), or None for
        geomeTRIC's own guess; another walk's `info['hessian']` is one.
        `info['hessian']` is the approximate Cartesian Hessian geomeTRIC
        ends with (`write_cart_hess`), the refrozen walk's after a refreeze,
        and None after a walk that did not converge (geomeTRIC writes none
        then); a refrozen walk starts from the Hessian the walk before it
        ended with, as the Cartesian optimizer's does.

    A trial step whose evaluation raises `StepFailed` is REJECTED and retried
    shorter, as in `optimize`: geomeTRIC is restarted at the last accepted
    geometry, its first point that geometry's stored energy and force (no
    evaluation), on the approximate Hessian it had there
    (`GeometricWalk.curvature`) and with a trust radius of WALK_STEP_SHRINK
    times the failed step (the norm of its superposed 3N-vector, in Bohr;
    geomeTRIC's own radius is the per-atom RMS in Angstrom, converted). A
    radius below `trust_min` ends the walk with status 'trust radius
    collapsed'. `info['rejected']` counts the rejected steps, each history
    entry the count when it was evaluated, and `info['retries']` holds each
    rejection's failed step, new radius and message. geomeTRIC's own rejection
    of a poor step is its business and is not counted. The iteration budget
    `max_cycle` is shared by the restarts: each gets what the accepted steps
    before it left.

    A walk that does not converge is a record, not an exception, as in
    `optimize`: geomeTRIC's iteration cap (`GeomOptNotConvergedError`) comes
    back as `converged` False with status 'maxiter (N) reached without
    convergence', a start that fails to evaluate as `converged` False with
    its message. The geometry and energy are then the last ones evaluated,
    which is not a minimum, and no refreeze follows. Every other exception,
    of an evaluation or of the driver, leaves the walk.
    Each walk -- the first and every refrozen pass -- writes its files under
    its own prefix in `workdir` (a fresh temporary directory when None).

    checkpoint, resume: as in `optimize`. geomeTRIC keeps its
    internal-coordinate Hessian, radius and step history to itself, so the
    checkpoint holds the points of the geomeTRIC run in flight (geometry,
    energy and force of every evaluation since its start), and a resumed walk
    has geomeTRIC take that run again on them, without an evaluation: it
    stands where the stopped walk stood and takes the steps that one would
    have taken. A checkpoint without the points (an older one), or with those
    of another molecule or other coordinates, starts a NEW run from the last
    accepted geometry, on the Hessian the stopped run started on; so does a
    geomeTRIC that asks for other geometries than the run did (`converge`
    changed, or another version), with a warning (`WalkNotRepeated`).
    `info['resume']['geometric_restarted']` says whether it was a new run.

    Under ranks every rank runs geomeTRIC on evaluations locked to rank 0's
    (`surface.evaluate`, in the engine's `calc_new` callback), and every rank
    comes back holding rank 0's geometry and record. geomeTRIC's files then go
    to one `workdir` from every rank, so give each rank its own there or leave
    it None, which makes a fresh directory per call.
    """
    # Probed before the walk starts, so a missing package raises before any
    # geometry is evaluated rather than partway through.
    geometric_engine()
    mol = surface.mol0 if mol is None else mol
    refreeze = refreeze_asked(refreeze)
    walk = walk_numerics(surface, numerics)
    criteria = geometric_criteria(converge, conv)
    start, nudged = start_nudge(surface, mol, resumed_nudge(nudge, resume),
                                hold)
    with holding(hold):
        mol_opt, info = with_final_surface(surface, *_geometric_walk(
            surface, start, walk.max_cycle, criteria, coordsys, refreeze,
            verbose, workdir, hess_init, checkpoint=checkpoint, resume=resume,
            trust_min=walk.trust_min))
    info['start_nudge'] = nudged
    held_record(info, hold, mol_opt)
    return mol_opt, info


def geometric_criteria(converge, conv=None):
    """geomeTRIC's convergence keywords: the set `converge`, with the
    thresholds `conv` names (as in GEOM_OPT_CONV, `resolved_conv`; forces in
    Ha/Bohr, steps in Bohr, which geomeTRIC measures in Angstrom) in place of
    the set's own."""
    criteria = {'convergence_set': converge}
    if conv is None:
        return criteria
    asked = resolved_conv(conv)
    criteria.update(convergence_gmax=asked['opt_grad_max'],
                    convergence_grms=asked['grad_rms'],
                    convergence_dmax=asked['step_max'] * BOHR_TO_ANGSTROM,
                    convergence_drms=asked['step_rms'] * BOHR_TO_ANGSTROM)
    return criteria


def geometric_engine():
    """geomeTRIC's engine base, molecule, driver and the error its driver
    raises at the iteration cap, or a refusal naming the dependency-free
    alternative."""
    if not HAVE_GEOMETRIC:
        raise ImportError(
            'geomeTRIC is not importable; use `optimize` for the '
            'dependency-free Cartesian optimizer, or install geomeTRIC as in '
            '`optimize_geometric`\'s docstring.')
    return Engine, GeoMolecule, run_optimizer, GeomOptNotConvergedError


class WalkNotRepeated(RuntimeWarning):
    """geomeTRIC did not take the steps a checkpoint holds: the resumed walk
    goes on as a new run from the last accepted geometry."""


class NotRepeated(Exception):
    """geomeTRIC, given the points of a run again, asked for another
    geometry than the run did, or ended on them."""


def run_record(mol, coordsys, points):
    """What a checkpoint keeps of the geomeTRIC run in flight: its atoms, its
    coordinates and its points (`GeometricWalk.points`), as arrays."""
    x, e, g = zip(*points)
    return {'atoms': [mol.atom_pure_symbol(i) for i in range(mol.natm)],
            'coordsys': coordsys, 'coords': np.array(x, float),
            'energy': np.array(e, float), 'gradient': np.array(g, float)}


def run_of_state(state, mol, coordsys):
    """The points of the run `state` was written in (`run_record`), or None
    where it holds none, or one that is not this walk's: other atoms, other
    coordinates, or an end that is not the last accepted point of `state`."""
    run = state.get('run')
    if (run is None or run['coordsys'] != coordsys or list(run['atoms']) != [
            mol.atom_pure_symbol(i) for i in range(mol.natm)]):
        return None
    x, e, g = (np.asarray(run[k], float) for k in
               ('coords', 'energy', 'gradient'))
    if (x.shape != (len(e), 3 * mol.natm) or g.shape != x.shape
            or not len(e) or e[-1] != state['energy']
            or not np.array_equal(x[-1], np.ravel(state['coords']))
            or not np.array_equal(g[-1], np.ravel(state['gradient']))):
        return None
    return list(zip(x, e.tolist(), g))


def held_point(points, coords):
    """The next of `points` (taken off the list), at which geomeTRIC asks for
    `coords`; `NotRepeated` where they are further apart than
    WALK_REPEAT_TOL_BOHR on rank 0."""
    apart = lockstep(float(np.abs(np.ravel(coords) - points[0][0]).max()))
    if apart > WALK_REPEAT_TOL_BOHR:
        raise NotRepeated(f'geomeTRIC asked for a geometry {apart:.1e} Bohr '
                          'from the one the checkpoint holds')
    return points.pop(0)


class HessianList(list):
    """The rows of a Hessian. geomeTRIC prints every keyword it is given into
    its log; this one by its size, not by its 9 natm^2 numbers."""

    def __str__(self):
        return f'{len(self)} x {len(self)}, Ha/Bohr^2'


def geometric_molecule(GeoMolecule, mol):
    """geomeTRIC's molecule at the geometry of `mol`."""
    gm = GeoMolecule()
    gm.elem = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    gm.xyzs = [np.asarray(mol.atom_coords()) * BOHR_TO_ANGSTROM]
    gm.build_topology()
    return gm


def held_engine(GeoMolecule, mol, points):
    """A geomeTRIC engine at `mol` that answers from `points` alone."""
    left = list(points)

    class _Held(Engine):
        def calc_new(self, coords, dirname):
            _, e, g = held_point(left, held_coordinates(np.ravel(coords)))
            return {'energy': float(e), 'gradient': np.array(g)}

    return _Held(geometric_molecule(GeoMolecule, mol))


class GeometricWalk:
    """The state of one geomeTRIC walk: what its engine evaluated (`trace`,
    `visited`, `last_gradient`), the last accepted point a rejected step is
    retried from, the points of the run in flight (`points`), and the trust
    radius, the Hessian and the rejections of the restarts."""

    def __init__(self, surface, mol, resume, refrozen, checkpoint, verbose,
                 trust_min, coordsys):
        self.surface, self.mol, self.coordsys = surface, mol, coordsys
        self.refrozen, self.checkpoint = refrozen, checkpoint
        self.verbose, self.trust_min = verbose, trust_min
        self.trace = [] if resume is None else list(resume['history'])
        # the molecules `trace` was evaluated at: where a walk that did
        # not converge stopped
        self.visited = []
        # the gradient of the last evaluation, which is the converged
        # geometry's
        self.last_gradient = []
        # the geomeTRIC run in flight, [(coordinates (3 natm,) Bohr, energy,
        # gradient)] in the order it asked: the points it was given
        # (`points`), and those held for it, which it is given before it
        # evaluates (`replay`): the last accepted one after a rejected step
        # or a rebuild, the whole run so far in a resumed walk (`repeat_run`)
        self.points, self.replay = [], []
        # ... how many of them end at the last accepted geometry, and whether
        # the last one given was held
        self.accepted_points, self.repeating = 0, False
        # a resumed walk repeated the steps of the run it was stopped in
        self.repeated = False
        # (molecule, energy, gradient) at the last accepted geometry, where a
        # rejected step is retried from
        self.accepted = []
        # the trial geometry whose evaluation raised `StepFailed`
        self.failed_at = []
        # Bohr, the radius the current geomeTRIC run starts on (None: its own)
        self.radius = None if resume is None else resume.get('trust')
        # ... and the radius a round starts on (`refreeze_walk`)
        self.radius0, self.rounds = self.radius, 1
        # the Hessian the current run starts on, and the walk's starting one
        # (None: geomeTRIC's own guess)
        self.hess_given = self.hess_start = None
        # a round that carried, until its first step is accepted
        self.probation = False
        self.resume_state = resume
        if resume is not None:
            self.radius0 = resume.get('start_trust', self.radius)
            self.rounds = resume.get('rounds', 1)
            self.probation = bool(resume.get('carry_probation', False))
        self.rejected = 0 if resume is None else resume.get('rejected', 0)
        self.retries = []
        self.steps = []
        self.convention_refreezes = ([] if resume is None else list(
            resume.get('convention_refreezes') or []))
        # convention refreezes since the last accepted step, and the status of
        # a refreeze whose rebuilt surface did not evaluate
        self.refrozen_here = (0 if resume is None
                              else resume.get('refrozen_here', 0))
        self.refreeze_failure = None
        # set when a convention refusal past the budget was taken as an
        # ordinary rejected step (`refreeze_walk`)
        self.budget_spent = None
        # where the walk crossed the reference (`ReferenceCrossed`)
        self.reference_crossed = None
        # the lowest Omega below zero of a triplet walk
        self.below = TripletBelowReference()

    def save(self):
        """The checkpoint of the walk as it stands."""
        if self.checkpoint is not None:
            self.checkpoint(walk_state(
                self.surface, 1 if self.refrozen else 0, 'geometric',
                self.visited[-1].atom_coords(), self.trace[-1]['e'],
                self.last_gradient[0], {'omega': self.trace[-1]['omega']},
                None, self.trace, trust=self.radius,
                rejected=self.rejected, rounds=self.rounds,
                convention_refreezes=list(self.convention_refreezes),
                carry_probation=self.probation, start_trust=self.radius0,
                start_hessian=self.hess_start, given_hessian=self.hess_given,
                refrozen_here=self.refrozen_here,
                run=run_record(self.mol, self.coordsys,
                               self.points + self.replay)))

    def start_hessians(self, hess_init):
        """Set the Hessians of this walk from `hess_init` (Ha/Bohr^2, None
        for geomeTRIC's own guess), or from the state a resumed walk
        holds."""
        held = self.resume_state or {}

        def pick(key, default):
            h = held.get(key)
            h = default if h is None else h
            return (None if h is None else
                    np.array(h, float).reshape(3 * self.mol.natm, -1))
        self.hess_start = pick('start_hessian', hess_init)
        self.hess_given = pick('given_hessian', hess_init)

    def hold(self, points):
        """The next run is given `points` before it evaluates. The last of
        them is the last accepted geometry, where the walk stands from now
        on."""
        x, e, g = points[-1]
        mol = molecule_at(self.mol, x)
        self.points, self.replay = [], list(points)
        self.visited.append(mol)
        self.last_gradient[:] = [g]
        self.accepted[:] = [mol, e, g]

    def repeat_run(self):
        """Hold for geomeTRIC what a resumed walk is started from: the run it
        was stopped in, whose steps geomeTRIC then takes again on the held
        points and arrives at the Hessian, the radius and the coordinates it
        had; or the last accepted point alone, where the checkpoint holds no
        run or one of another walk (`run_of_state`)."""
        state = self.resume_state
        if state is None:
            return
        points = run_of_state(state, self.mol, self.coordsys)
        self.repeated = points is not None
        self.hold(points or [(np.asarray(state['coords'], float).ravel(),
                              state['energy'],
                              np.asarray(state['gradient'], float))])

    def restart_here(self):
        """The next run starts at the last accepted geometry, its first point
        held."""
        mol, e, g = self.accepted
        self.hold([(np.asarray(mol.atom_coords(), float).ravel(), e, g)])

    def not_repeated(self, why):
        """geomeTRIC did not take the held run again: the walk goes on from
        its last accepted geometry, on nothing before it."""
        flag('walk_steps_not_repeated', f'{why}: the walk goes on from its '
             'last accepted geometry as a new geomeTRIC run', WalkNotRepeated)
        self.repeated = False
        self.restart_here()

    def curvature(self):
        """(3 natm, 3 natm) Ha/Bohr^2: the approximate Hessian geomeTRIC held
        at the last accepted geometry, or the one the run started on where it
        has accepted no step. geomeTRIC hands out its Hessian only when a run
        ends (`write_cart_hess`), so the run is repeated on its points and
        ended there; nothing is evaluated. Where geomeTRIC would have built
        its coordinates anew at that geometry, it is the Hessian in the old
        ones. None, with a warning, where the run was not repeated."""
        points = self.points[:self.accepted_points]
        if len(points) < 2:
            return self.hess_given
        _, GeoMolecule, run_optimizer, _ = geometric_engine()
        start = molecule_at(self.mol, points[0][0])
        prefix = f'{self.prefix}_curvature'
        try:
            # one iteration a point after the first, and reaching the last is
            # how this run is meant to end ('maxiter' in `converge`)
            agreed(run_optimizer, events=NUMERICAL_FAILURES + (NotRepeated,),
                   customengine=held_engine(GeoMolecule, start, points),
                   maxiter=len(points) - 1, converge=['maxiter'], input='es',
                   prefix=prefix, write_cart_hess=f'{prefix}.txt',
                   **self.criteria, **self.run_settings())
        except WALK_NUMERICAL_EVENTS + (NotRepeated,) as exc:
            flag('walk_steps_not_repeated', f'{exc}: the next geomeTRIC run '
                 'starts on the Hessian this one started on',
                 WalkNotRepeated)
            return None
        return lockstep(np.loadtxt(f'{prefix}.txt'))

    def run_settings(self):
        """geomeTRIC's keywords that decide the steps of the current run: its
        coordinates, the Hessian and the radius it starts on."""
        # geomeTRIC tests `hess_data` for truth, which an array refuses; a
        # nested list in Ha/Bohr^2 is its documented form, and the frequency
        # analysis it would run on a given Hessian is not wanted
        given = ({} if self.hess_given is None else
                 {'hess_data': HessianList(self.hess_given.tolist()),
                  'frequency': False})
        # geomeTRIC's trust radius is the per-atom RMS step in Angstrom
        trust = ({} if self.radius is None else
                 {'trust': (self.radius / np.sqrt(self.mol.natm)
                            * BOHR_TO_ANGSTROM)})
        return {'coordsys': self.coordsys, 'check': 0, **given, **trust}

    def engine(self, Engine, GeoMolecule):
        """The geomeTRIC engine that evaluates this walk's surface."""
        walk = self

        class _Surface(Engine):
            def __init__(self, here):
                super().__init__(geometric_molecule(GeoMolecule, here))
                self.start = np.asarray(here.atom_coords(), float).ravel()

            def save_guess_files(self, dirname):
                # geomeTRIC's hook on an accepted step, whose geometry is the
                # last one evaluated
                walk.accept_last()

            def calc_new(self, coords, dirname):
                coords = np.asarray(coords, float).ravel()
                if np.abs(coords - self.start).max() < GEOMETRIC_START_TOL:
                    coords = self.start
                else:
                    coords = held_coordinates(coords)
                return walk.evaluate_at(coords)

        return _Surface

    def accept_last(self):
        """geomeTRIC accepted its last evaluated geometry: commit and save;
        a held one was accepted before."""
        if self.repeating:
            return
        self.accepted_points = len(self.points)
        self.probation = False
        commit(self.surface, self.visited[-1])
        self.accepted[:] = [self.visited[-1], self.trace[-1]['e'],
                            self.last_gradient[0]]
        self.refrozen_here = 0
        self.steps.append(len(self.trace))
        self.save()

    def held_at(self, coords):
        """geomeTRIC's energy and gradient at `coords` from the next held
        point (`held_point`)."""
        point = held_point(self.replay, coords)
        self.points.append(point)
        self.accepted_points, self.repeating = len(self.points), True
        return {'energy': float(point[1]), 'gradient': point[2]}

    def evaluate_at(self, coords):
        """geomeTRIC's energy and gradient at `coords`: a held point's on a
        restart, else an evaluation that is traced."""
        if self.replay:
            return self.held_at(coords)
        surface, verbose, trace = self.surface, self.verbose, self.trace
        m = molecule_at(self.mol, coords)
        logged = len(protocol_member(surface, 'follow_log') or [])
        try:
            g, e, d = walk_evaluate(surface, m, trial=bool(self.visited),
                                    stood=getattr(self, 'stood', None))
        except StepFailed:
            self.failed_at[:] = [coords]
            raise
        self.below.note(m, d)
        omega = d.get('omega')
        self.visited.append(m)
        self.last_gradient[:] = [np.asarray(g, float).ravel()]
        self.points.append((np.array(coords, float), float(e),
                            self.last_gradient[0]))
        self.repeating = False
        first = not self.visited[:-1]
        if first:
            self.accepted_points = 1
            commit(surface, m)
            self.accepted[:] = [m, e, self.last_gradient[0]]
        trace.append({'e': float(e),
                      'omega': None if omega is None else float(omega),
                      'grad_max': float(np.abs(g).max()),
                      'rejected': self.rejected, **step_flags(d)})
        if verbose:
            om_txt = ('' if omega is None
                      else f'  Om = {omega * HARTREE_TO_EV:8.4f} eV')
            print(f'  [geomeTRIC {len(trace):3d}] E = {e:.10f}{om_txt}  '
                  f'|g|max {np.abs(g).max():.2e}', flush=True)
            follow_log = protocol_member(surface, 'follow_log') or []
            if len(follow_log) > logged:
                # the state this evaluation followed, and how it was told
                print(f'  [geomeTRIC {len(trace):3d}] tracked '
                      f'{tracking_text(follow_log[-1])}', flush=True)
        if first:
            self.save()
        return {'energy': float(e), 'gradient': np.asarray(g).ravel()}

    def failed_step(self):
        """Bohr: the length of the trial step that raised `StepFailed`, rigid
        motion taken out."""
        base = self.accepted[0].atom_coords()
        trial = self.failed_at[0].reshape(-1, 3)
        q = kabsch_rotation(base, trial)
        return float(np.linalg.norm(centred(trial) @ q.T - centred(base)))

    # the walker's half of `refreeze_walk`
    def refreeze_radius(self):
        return self.failed_step() * (WALK_STEP_SHRINK if self.refrozen_here
                                     else 1.0)

    def evaluate_refrozen(self, mol):
        self.refrozen_from = (len(self.trace), len(self.visited),
                              len(self.points), list(self.last_gradient))
        self.evaluate_at(np.asarray(mol.atom_coords(), float).ravel())
        return self.trace[-1]['e']

    def drop_refrozen(self):
        traced, visited, given, gradient = self.refrozen_from
        del self.trace[traced:], self.visited[visited:], self.points[given:]
        self.last_gradient[:] = gradient

    def adopt_refrozen(self, mol, radius, jump):
        carried = {}
        kept = jump is None or round_carries(jump)
        # the Hessian the walk had at the last accepted geometry, on the
        # surface before the rebuild: a guess for the rebuilt one
        learned = self.curvature() if kept else None
        if jump is not None:
            self.probation = kept
            # the radius a round carries is the one geomeTRIC was walking
            # on (the refused step's, `refreeze_radius`)
            carried = {'trust_carried': kept,
                       'hessian_carried': learned is not None}
        if not kept:
            # refused before on this geometry: a shorter step
            shorter = self.refrozen_here > 1
            radius = (self.radius0 if not shorter else
                      radius if self.radius0 is None else
                      min(self.radius0, radius))
        if learned is not None:
            self.hess_given = learned
        elif not kept:
            self.hess_given = self.hess_start
        self.radius = radius
        self.visited[-1] = mol
        commit(self.surface, mol)
        self.accepted[:] = [mol, self.trace[-1]['e'], self.last_gradient[0]]
        self.restart_here()
        return self.radius, carried

    def event_cycle(self):
        return len(self.trace)

    def say(self, text):
        if self.verbose:
            print(f'  [geomeTRIC] {text}', flush=True)

    def reject_step(self, status):
        """Rejection of the trial step that raised `StepFailed`: geomeTRIC is
        to be restarted shorter at the last accepted geometry. Returns None
        then, else the status of a collapsed radius."""
        # a trial step too long for the frozen branch: rejected, and retried
        # shorter from the last accepted geometry
        step = self.failed_step()
        radius = WALK_STEP_SHRINK * step
        # the curvature learned up to the last accepted geometry stays, as in
        # the Cartesian walk; read off before the radius of the run changes
        learned = (self.curvature() if radius >= self.trust_min
                   and not self.probation else None)
        if learned is not None:
            self.hess_given = learned
        self.radius = radius
        if self.probation:
            # a carried round whose first step is refused goes back to the
            # walk's starting Hessian (the radius is the shrunk one)
            self.probation = False
            self.hess_given = self.hess_start
            event = next(e for e in reversed(self.convention_refreezes)
                         if e['round'] is not None)
            event['hessian_carried'] = event['trust_carried'] = False
            event['carry_reset'] = (f'the first step of round {self.rounds} '
                                    f'was rejected at cycle {len(self.trace)}')
        self.rejected += 1
        self.retries.append({'cycle': len(self.trace), 'step_bohr': step,
                             'trust_bohr': radius, 'status': status})
        if self.verbose:
            print(f'  [geomeTRIC] step of {step:.3e} Bohr rejected '
                  f'({status}); restarting at the last accepted '
                  f'geometry, trust {radius:.3e} Bohr', flush=True)
        if radius >= self.trust_min:
            self.restart_here()
            return None
        return (f'trust radius collapsed at {radius:.1e} Bohr; '
                f'the state stopped evaluating ({status})'
                + (f'; {self.budget_spent}' if self.budget_spent else ''))

    def run(self, tag, tmp, maxiter, converge, hess_init):
        """Run geomeTRIC, restarting after each rejected step; `converge`
        holds its convergence keywords (`geometric_criteria`). Returns
        (converged, status)."""
        Engine, GeoMolecule, run_optimizer, NotConverged = geometric_engine()
        engine = self.engine(Engine, GeoMolecule)
        # the approximate Cartesian Hessian geomeTRIC ends with, written here
        self.hess_out = os.path.join(tmp, f'{tag}_final_hessian.txt')
        self.criteria = converge
        self.start_hessians(hess_init)
        self.repeat_run()
        while True:
            here = (self.mol if not self.replay else
                    molecule_at(self.mol, self.replay[0][0]))
            self.failed_at.clear()
            rejected = self.rejected
            prefix = tag if not rejected else f'{tag}_retry{rejected}'
            self.prefix = os.path.join(tmp, prefix)
            held = len(self.replay)
            budget = maxiter - len(self.steps)
            if budget < 1:
                return False, f'maxiter ({maxiter}) reached without convergence'
            try:
                # geomeTRIC's own arithmetic runs on every rank too; held
                # points after the first are iterations it has made before
                agreed(run_optimizer,
                       events=NUMERICAL_FAILURES + (NotRepeated,),
                       customengine=engine(here),
                       maxiter=budget + max(0, held - 1),
                       **self.criteria, input=tag, prefix=self.prefix,
                       write_cart_hess=self.hess_out, **self.run_settings())
                if held > 1 and self.repeating:
                    raise NotRepeated('geomeTRIC ended the walk on the held '
                                      'points')
            except NotRepeated as exc:
                self.not_repeated(exc)
                continue
            except NotConverged:
                # geomeTRIC raises at its iteration cap rather than returning;
                # the walk up to there is still the output, as `optimize`'s is
                return False, f'maxiter ({maxiter}) reached without convergence'
            except WALK_NUMERICAL_EVENTS as exc:
                if held > 1 and lockstep(float(len(self.replay))):
                    # on points the run got past before
                    self.not_repeated(numerical_event_status(exc))
                    continue
                if self.refrozen and not self.trace:
                    # a rebuilt surface that does not evaluate at the minimum
                    # it was rebuilt at: `_refreeze_pass` keeps that minimum
                    raise
                return False, numerical_event_status(exc)
            except StepFailed as exc:
                if isinstance(exc, ReferenceCrossed):
                    # below the ground state: the walk ends, no shorter step
                    self.reference_crossed = exc.record()
                    return False, f'ReferenceCrossed: {exc}'
                # a refrozen surface that does not evaluate at the minimum of
                # the surface it was rebuilt from is broken, not a walk that
                # went nowhere
                if not self.accepted and start_refreeze(self, exc):
                    continue
                if self.refrozen and not self.trace:
                    raise
                status = f'{type(exc).__name__}: {exc}'
                if (self.failed_at and self.accepted
                        and refreeze_walk(self, exc, *self.accepted[:2])):
                    if self.refreeze_failure is not None:
                        return False, self.refreeze_failure
                    continue
                if self.failed_at and self.accepted:
                    collapsed = self.reject_step(status)
                    if collapsed is None:
                        continue
                    status = collapsed
                return False, status
            return True, 'ok'

    def unevaluated_record(self, status, coordsys, refreeze):
        """The record of a walk that evaluated nothing."""
        return {'converged': False, 'cycles': 0, 'history': [],
                'status': status, 'engine': 'geometric',
                'optimizer': 'geometric', 'coordsys': coordsys,
                'hessian': None, 'rejected': self.rejected,
                'retries': self.retries, 'refreeze_drift': None,
                'refreeze_shift': None,
                'convention_refreezes': list(self.convention_refreezes),
                'refreeze': ('not measured' if not refreeze else
                             'not measured: the first pass did not '
                             'converge')}

    def record(self, converged, status, coordsys, resume):
        """The walk's record; its geometry is the last one evaluated."""
        trace, visited = self.trace, self.visited
        residual = trace[-1]['grad_max']
        hessian = (np.loadtxt(self.hess_out)
                   if converged and os.path.exists(self.hess_out) else None)
        info = {'converged': converged, 'cycles': len(trace),
                'history': trace, 'energy': trace[-1]['e'],
                'omega': trace[-1]['omega'],
                'opt_grad_max': residual,
                'status': status, 'engine': 'geometric',
                'optimizer': 'geometric', 'coordsys': coordsys,
                'hessian': hessian, 'rejected': self.rejected,
                'retries': self.retries,
                'convention_refreezes': list(self.convention_refreezes),
                'rounds': self.rounds,
                'walk_resolution': (walk_resolution(
                    self.last_gradient[0], hessian, visited[-1].atom_coords())
                    if converged and hessian is not None else None)}
        if self.reference_crossed is not None:
            info['reference_crossed'] = self.reference_crossed
        self.below.into(info)
        if resume is not None:
            info['resume'] = {'pass': 1 if self.refrozen else 0,
                              'evaluations_reused': len(resume['history']),
                              'geometric_restarted': not self.repeated}
        # the surface walked, which a convention event may have refrozen
        info['final_surface'] = self.surface
        return info


def _geometric_walk(surface, mol, maxiter, converge, coordsys, refreeze,
                    verbose, workdir, hess_init=None, tag='es', refrozen=False,
                    checkpoint=None, resume=None,
                    trust_min=WALK_TRUST_MIN_BOHR):
    """The engine `optimize_geometric` documents; `tag` prefixes this walk's
    files in `workdir`, and a `refrozen` walk raises when its start fails to
    evaluate."""
    geometric_engine()
    # geomeTRIC's files go under an absolute prefix rather than a chdir: the
    # working directory belongs to the process, which the rank threads of
    # `run_simulated` share.
    tmp = workdir or tempfile.mkdtemp(prefix='esopt_')
    walk_again = refrozen_walker(
        _geometric_walk, maxiter=maxiter, converge=converge,
        coordsys=coordsys, refreeze=0, verbose=verbose, workdir=tmp,
        tag=f'{tag}_refreeze', trust_min=trust_min)
    if resume is not None and not refrozen:
        before = surface_of_minimum(surface, resume)
        surface = restored_surface(surface, resume['surface'],
                                   resume.get('identity'))
        if resume['pass'] >= 1:
            return resumed_refreeze(walk_again, surface, mol, resume,
                                    verbose, checkpoint, before)
    if resume is not None:
        mol = molecule_at(mol, resume['coords'])
    walk = GeometricWalk(surface, mol, resume, refrozen, checkpoint, verbose,
                         trust_min, coordsys)
    converged, status = walk.run(tag, tmp, maxiter, converge, hess_init)
    if not walk.trace:
        info = walk.unevaluated_record(status, coordsys, refreeze)
        if walk.reference_crossed is not None:
            info['reference_crossed'] = walk.reference_crossed
        return mol, info
    # the converged geometry is the last one evaluated: the molecule itself,
    # not its Angstrom round trip, so every later question about it reads
    # the evaluation held there
    mol_opt = walk.visited[-1]
    if converged:
        # geomeTRIC stops on convergence before its accepted-step hook
        commit(walk.surface, mol_opt)
    info = walk.record(converged, status, coordsys, resume)
    if converged:
        info = confirmed_minimum(walk.surface, mol_opt, info)
    if refreeze and info['converged']:
        return refreeze_pass(walk_again, walk.surface, mol_opt, info, verbose,
                             checkpoint=checkpoint)
    return mol_opt, finish_walk(info, refreeze)


#: What a single walk's record says about that walk alone: after a refreeze
#: these are the last walk's, the one whose geometry is returned.
WALK_FLAGS = ('converged', 'status', 'cycles', 'opt_grad_max', 'rejected',
              'convention_refreezes', 'rounds',
              'walk_resolution')


class RefreezeNotConverged(RuntimeWarning):
    """The conventions rebuilt at a minimum still move its energy by more
    than REFREEZE_TOL_MEV after REFREEZE_MAX_PASSES, a refrozen walk did
    not converge, or a pass raised (REBUILD_FAILURES) or gave no evaluation: the geometry
    and record are kept, flagged (`refreeze_pass`)."""


#: The numerical failures that end the refreeze loop as not converged when
#: a pass's rebuild or walk raises one: a root or convention lost at the
#: minimum, a singular solve, and the two refusals the geometry alone can
#: bring on, an outside curve that crosses the gap at the minimum's
#: eigenvalues (CurveCrossesGap) and a residue the backend cannot serve
#: there (ResidueRefused). Anything else leaves the walk, a refused input (a
#: ValueError such as PointGroupNotHeld, read once at the start) among them.
REBUILD_FAILURES = NUMERICAL_FAILURES

#: The members of REBUILD_FAILURES that are no `StepFailed`: raised by a step
#: of an ordinary walk they are numerical events too. A shorter step would not
#: help (they belong to the geometry), so the walk ends as not converged, with
#: its record, and the event is flagged (`walk_numerical_event`).
WALK_NUMERICAL_EVENTS = tuple(c for c in REBUILD_FAILURES
                              if c is not StepFailed)


def numerical_event_status(exc):
    """The status of a walk that a numerical event ended, flagged."""
    status = f'{type(exc).__name__}: {exc}'
    flag('walk_numerical_event',
         f'a step of the walk raised a numerical event ({status}); the walk '
         'ends as not converged and its record is kept', RuntimeWarning,
         stacklevel=3)
    return status


def refreeze_asked(refreeze):
    """`refreeze` as 0 or 1, refusing a count of passes: the loop's passes
    are decided by the drift, at most REFREEZE_MAX_PASSES."""
    if refreeze not in (0, 1):
        raise ValueError(
            f'refreeze={refreeze!r}: a relaxation runs the refreeze loop (1) '
            f'or does not refreeze (0); the drift decides how many passes, at '
            f'most REFREEZE_MAX_PASSES = {REFREEZE_MAX_PASSES}')
    return int(refreeze)


def refreeze_growth(surface):
    """What the refreeze that built `surface` did to an adaptive explicit
    set (the chain's `qp_growth`: the states carried from the surface before
    and the states added), or None for a surface without one."""
    return protocol_member(driven_chain(unwrapped(surface)), 'qp_growth')


def resolved_de(info):
    """A walk record's dE_walk in meV (`walk_resolution`), or None."""
    res = info.get('walk_resolution')
    return None if res is None else res.get('de_meV')


def refreeze_pass(walk, surface, mol, info, verbose, checkpoint=None,
                  resume=None, rebuilt=None, npass=1):
    """`_refreeze_pass`, its progress lines naming the pass
    (`Base.progress`)."""
    with progress.where(f'refreeze pass {npass}', key='refreeze'):
        return _refreeze_pass(walk, surface, mol, info, verbose,
                              checkpoint=checkpoint, resume=resume,
                              rebuilt=rebuilt, npass=npass)


def _refreeze_pass(walk, surface, mol, info, verbose, checkpoint=None,
                   resume=None, rebuilt=None, npass=1):
    """(geometry, record) after rebuilding the frozen conventions at the
    minimum `mol` and relaxing on the rebuilt surface
    (`walk(surface, mol, hessian)`, starting at `mol` unnudged, with
    `checkpoint` and `resume` keywords where they are given), pass `npass`
    of the refreeze loop.

    checkpoint: the walk's, handed to the refrozen walk with the first
    walk's record, its minimum and the surface it is a minimum of
    (`minimum_surface`, `minimum_identity`) added to every state, so a
    relaunch resumes in this pass (`resumed_refreeze`); resume, rebuilt: such
    a state and the surface rebuilt from its record, which then stand in for
    the rebuild. `surface` None: a resumed state whose minimum's surface
    could not be restored (`minimum_without_surface`).

    From pass 2 the rebuild keeps the layout of the outside curves of
    `surface` (`Base.curve_layout`); pass 1 lays them out afresh.

    THE DRIFT IS MEASURED AT ONE GEOMETRY. `refreeze_drift` = E_new(R*) -
    E_old(R*) in Hartree (`refreeze_drift_meV` in meV): the rebuilt surface's
    first evaluation, at R*, minus the old surface's last, at the same R*. It
    holds the change of the conventions alone; the walk that follows is
    descent on one surface and is not in it. |drift| <= REFREEZE_TOL_MEV sets
    `refreeze_converged`, ends the loop, and the drift is the minimum's error
    bar. Above it, a converged walk is refrozen again at its own minimum, the
    next pass; after REFREEZE_MAX_PASSES, or when the pass raised one of
    REBUILD_FAILURES or its walk ended without an evaluation
    (`refreeze_pass_lost`: then the minimum of the pass before, its record, and
    `refreeze_failed` = {'pass', 'reason'}), the last pass's geometry and
    this record are returned with a warning (`RefreezeNotConverged`),
    `refreeze` = 'not converged' and the flag 'refreeze_not_converged' in
    `walk_flags` ({'flag', 'message'} each; the policy: refuse inputs, warn
    numerics). A pass whose walk did not converge leaves the minimum of the
    pass before standing, on its own surface and with its own convergence,
    the failed walk in `refreeze_info`, `refreeze_failed` naming it and the
    flag 'refreeze_pass_failed' (`refreeze_pass_failed`; with
    'refreeze_not_converged' too where its drift is above the tolerance).
    `refreeze_passes` lists every pass that evaluated its minimum: its drift,
    shift and whether its walk converged.

    `refreeze_shift` is how far the walk on the rebuilt surface moved the
    geometry, the largest atomic move once its minimum is superposed on R*
    (`body_frame.aligned_displacement`: the surface is invariant to rigid
    motion, which an internal-coordinate walk is free to make);
    `refreeze_rigid_shift` keeps the raw Cartesian move; both are the last
    pass's. `refreeze_denergy`
    is E_new(R*_new) - E_old(R*), drift and descent together, kept as a
    record and deciding nothing. `refreeze_qp_growth` is what the rebuild
    did to an adaptive explicit set (`refreeze_growth`, grow-only).

    THE RECORD DESCRIBES THE WALK WHOSE GEOMETRY IT RETURNS. `converged`,
    `status`, `cycles`, `opt_grad_max` (and `rejected`,
    `walk_resolution`) are the refrozen walk's where that walk converged
    (else the walk before stands, above); the
    first walk's are kept as `first_walk_converged`, ... `history` stays the
    first walk's, the one that starts at the input geometry; the refrozen
    walk's is in `refreeze_info`, which is the last pass's also where that
    pass failed. `energy`, `omega` and `hessian` are the
    rebuilt surface's, which is `final_surface`.
    """
    first_de = resolved_de(info)
    first = {k: v for k, v in info.items() if k != 'final_surface'}
    if checkpoint is not None and resume is None:
        checkpoint(minimum_state(surface, mol, first, npass))
    # a walk that is not checkpointed is called as `walk(surface, mol, h)`
    kw = {} if resume is None else {'resume': resume}
    if checkpoint is not None:
        held = {'pass': npass, 'first_walk': first,
                'minimum': np.array(mol.atom_coords())}
        if surface is not None:
            held.update(minimum_surface=surface_record(surface),
                        minimum_identity=surface_identity(surface))
        else:
            # resumed without that surface: its record stays with the walk
            held.update({k: resume[k] for k in ('minimum_surface',
                                                'minimum_identity')
                         if k in resume})
        kw['checkpoint'] = lambda state: checkpoint(dict(state) | held)

    def rebuild_and_walk(rebuilt):
        if rebuilt is None:
            # past the first pass the outside curves keep their layout, so
            # the drift goes with the walk's shift (`Base.curve_layout`)
            with curve_layout_carried(npass):
                rebuilt = refrozen_at(surface, mol)
        return rebuilt, *walk(rebuilt, mol, info['hessian'], **kw)
    try:
        rebuilt, moved, walked = agreed(rebuild_and_walk, rebuilt,
                                        events=REBUILD_FAILURES)
    except REBUILD_FAILURES as exc:
        walked = {'converged': False, 'status': f'{type(exc).__name__}: {exc}'}
        return mol, refreeze_pass_lost(info, walked, surface, npass, first_de,
                                       'raised')
    if not walked.get('history'):
        # the walk ended before its first evaluation counted (the state below
        # the reference on the rebuilt surface): no drift was measured
        return mol, refreeze_pass_lost(info, walked, surface, npass, first_de,
                                       'gave no evaluation')
    # the surface the refrozen walk ended on, which a convention event of
    # its own may have refrozen again
    rebuilt = walked.pop('final_surface', rebuilt)
    carry_triplet_below_reference(info, walked)
    drift = float(walked['history'][0]['e'] - info['energy'])
    drift_mev = drift * HARTREE_TO_MEV
    shift = aligned_displacement(mol.atom_coords(), moved.atom_coords())
    rigid = float(np.abs(moved.atom_coords() - mol.atom_coords()).max())
    growth = refreeze_growth(rebuilt)
    if verbose:
        added = ('' if growth is None else
                 f', explicit states added {growth["added"]}')
        print(f'  [refreeze {npass}] drift at the minimum {drift_mev:+.4f} '
              f'meV; the '
              f'walk on the rebuilt surface moved {shift:.2e} Bohr superposed '
              f'({rigid:.2e} raw){added}', flush=True)
    passes = list(info.get('refreeze_passes') or []) + [{
        'pass': npass, 'drift_meV': drift_mev, 'shift': shift,
        'converged': bool(walked.get('converged'))}]
    if not walked.get('converged'):
        return mol, refreeze_pass_failed(
            info, walked, surface, npass, passes, first_de,
            dict(refreeze_drift=drift, refreeze_drift_meV=drift_mev,
                 refreeze_shift=shift, refreeze_rigid_shift=rigid,
                 refreeze_qp_growth=growth))
    flags = [key for key in WALK_FLAGS if key in walked]
    for key in flags:
        info.setdefault(f'first_walk_{key}', info.get(key))
    info.update({key: walked[key] for key in flags})
    info.update(refreeze_drift=drift, refreeze_drift_meV=drift_mev,
                refreeze_converged=bool(abs(drift_mev) <= REFREEZE_TOL_MEV),
                refreeze_shift=shift, refreeze_rigid_shift=rigid,
                refreeze_denergy=float(walked['energy'] - info['energy']),
                refreeze_qp_growth=growth, refreeze_passes=passes,
                refreeze_info=walked, energy=walked['energy'],
                omega=walked['omega'], refreeze='measured',
                hessian=walked['hessian'], final_surface=rebuilt)
    if 'resume' in walked:
        info['resume'] = dict(walked['resume'], evaluations_reused=(
            walked['resume']['evaluations_reused'] + len(first['history'])))
    info.setdefault('first_walk_de_meV', first_de)
    if info['refreeze_converged']:
        return moved, info
    if npass < REFREEZE_MAX_PASSES:
        return refreeze_pass(walk, rebuilt, moved, info, verbose,
                             checkpoint=checkpoint, npass=npass + 1)
    why = f'after {npass} passes (REFREEZE_MAX_PASSES)'
    return moved, not_converged(info, (
        f'the conventions rebuilt at the minimum move its energy by '
        f'{drift_mev:+.3f} meV, above REFREEZE_TOL_MEV = {REFREEZE_TOL_MEV} '
        f'meV, {why}: the geometry of the last pass is kept and flagged'))


def refreeze_pass_lost(info, walked, surface, npass, first_de, event):
    """`info` of a refreeze loop whose pass `npass` left no walk to read: the
    rebuild or the walk raised, or the walk ended with an empty history
    (`event` says which, the status of `walked` why). As with an SCF that
    does not converge, the minimum of the pass before stands on `surface`,
    the surface it is a minimum of, flagged 'refreeze_not_converged'
    (`not_converged`). `walked`, the failed walk's record, is kept in
    `refreeze_info` as `refreeze_pass_failed` keeps its; of a pass that
    raised it holds `converged` False and the error as `status`."""
    reason = str(walked.get('status'))
    info.setdefault('refreeze_drift', None)
    info.setdefault('refreeze_drift_meV', None)
    info.setdefault('refreeze_shift', None)
    info.update(refreeze_converged=False, refreeze_info=walked,
                final_surface=surface,
                refreeze_failed={'pass': npass, 'reason': reason})
    info.setdefault('first_walk_de_meV', first_de)
    return not_converged(info, (
        f'pass {npass} of the refreeze loop {event} ({reason}): '
        f'the minimum of pass {npass - 1} is kept and flagged'))


def refreeze_pass_failed(info, walked, surface, npass, passes, first_de,
                         measured):
    """`info` of a refreeze loop whose pass `npass` walked on the rebuilt
    surface without converging: the minimum of the pass before stands, on
    `surface`, the surface it is a minimum of, with that walk's convergence
    and flags (THE RECORD DESCRIBES THE WALK WHOSE GEOMETRY IT RETURNS); the
    failed walk is kept in `refreeze_info`, `refreeze_failed` = {'pass',
    'reason'} names it, and the flag 'refreeze_pass_failed' (with
    'refreeze_not_converged' too where the drift is above REFREEZE_TOL_MEV)
    says so. `measured`: the pass's drift, shift and growth."""
    reason = (f'the walk of pass {npass} on the rebuilt surface did not '
              f'converge ({walked.get("status")})')
    converged = bool(abs(measured['refreeze_drift_meV']) <= REFREEZE_TOL_MEV)
    info.update(measured, refreeze_converged=converged,
                refreeze_passes=passes, refreeze_info=walked,
                refreeze='measured', final_surface=surface,
                refreeze_failed={'pass': npass, 'reason': reason})
    info.setdefault('first_walk_de_meV', first_de)
    walk_flags = list(info.get('walk_flags') or [])
    flag('refreeze_pass_failed',
         f'{reason}: the minimum of pass {npass - 1} is kept, on the surface '
         f'it is a minimum of, with its own convergence; the drift at it is '
         f'{measured["refreeze_drift_meV"]:+.3f} meV',
         RefreezeNotConverged, into=walk_flags)
    info['walk_flags'] = walk_flags
    if not converged:
        return not_converged(info, (
            f'the conventions rebuilt at the minimum move its energy by '
            f'{measured["refreeze_drift_meV"]:+.3f} meV, above '
            f'REFREEZE_TOL_MEV = {REFREEZE_TOL_MEV} meV, and {reason}'))
    return info


def not_converged(info, text):
    """`info` of a refreeze loop that stops unconverged: `refreeze` 'not
    converged' and the flag 'refreeze_not_converged' saying `text` in its
    `walk_flags`, warned about (RefreezeNotConverged)."""
    info['refreeze'] = 'not converged'
    walk_flags = list(info.get('walk_flags') or [])
    flag('refreeze_not_converged', text, RefreezeNotConverged, into=walk_flags)
    info['walk_flags'] = walk_flags
    return info


def minimum_state(surface, mol, record, npass):
    """The checkpoint of the refreeze loop between two passes, written before
    pass `npass` rebuilds the conventions: the minimum of the pass before
    (`minimum`, also `coords`), its energy, Hessian and history, the record
    so far (`first_walk`) and `surface`, the surface it is a minimum of
    (`walk_state`'s record and identity); `rebuild` True marks it."""
    coords = np.array(mol.atom_coords(), float)
    return {'pass': npass, 'rebuild': True, 'engine': record.get('engine'),
            'coords': coords, 'minimum': coords, 'energy': record['energy'],
            'omega': record.get('omega'), 'hessian': record.get('hessian'),
            'history': list(record.get('history') or []),
            'first_walk': record, 'surface': surface_record(surface),
            'identity': surface_identity(surface)}


def surface_of_minimum(surface, state):
    """The surface the minimum of a state written inside a refreeze pass
    belongs to (`minimum_surface`), rebuilt on `surface`'s declaration; None
    where the state holds none, or where `surface` takes a record in itself and
    cannot give a second surface to take this one
    (`SolvatedSurface.unevaluated_twin`)."""
    record = state.get('minimum_surface')
    if record is None:
        return None
    if hasattr(surface, 'restore'):
        twin = getattr(surface, 'unevaluated_twin', None)
        surface = None if twin is None else twin()
        if surface is None:
            return None
    return restored_surface(surface, record, state.get('minimum_identity'))


def minimum_without_surface(info, rebuilt, npass):
    """`info` of a resumed pass that failed, where the surface its minimum
    belongs to could not be restored (`surface_of_minimum`). The only surface
    at hand is the rebuilt one, of which that geometry is no minimum: it is
    returned with it, `converged` False, flagged 'refreeze_not_converged' in
    place of the flags that say the minimum stands."""
    info.update(final_surface=rebuilt, converged=False,
                refreeze_converged=False,
                status=f'pass {npass} of the refreeze loop failed after a '
                       'resume, and the surface of the minimum before it '
                       'could not be restored from the checkpoint',
                walk_flags=[f for f in info.get('walk_flags') or []
                            if f['flag'] not in ('refreeze_pass_failed',
                                                 'refreeze_not_converged')])
    return not_converged(info, (
        f'{info["status"]}: the geometry is returned on the rebuilt surface, '
        f'of which it is no minimum'))


def resumed_refreeze(walk, rebuilt, mol, resume, verbose, checkpoint,
                     before=None):
    """`refreeze_pass` taken up from a state of its refrozen walk: the first
    walk's record and minimum from the state, the rebuilt surface from its
    record (`rebuilt`), and the refrozen walk from where it stood. A state
    with no surface record (a surface that writes none) rebuilds the
    conventions at the minimum again. A state written between two passes
    (`minimum_state`) starts its pass: `rebuilt` is then the surface of the
    minimum, rebuilt at it, and nothing before is walked again.

    before: the surface of the state's minimum (`surface_of_minimum`), on
    which that minimum comes back when the resumed walk does not converge, as
    in one launch."""
    minimum = molecule_at(mol, resume['minimum'])
    info = dict(resume['first_walk'])
    if resume.get('rebuild'):
        info['resume'] = {'pass': int(resume['pass']), 'at_minimum': True,
                          'evaluations_reused': len(resume['history'])}
        return refreeze_pass(walk, rebuilt, minimum, info, verbose,
                             checkpoint=checkpoint, npass=int(resume['pass']))
    npass = int(resume['pass'])
    if resume['surface'] is None:
        # the conventions are rebuilt at the minimum again, from its surface
        return refreeze_pass(walk, rebuilt if before is None else before,
                             minimum, info, verbose,
                             checkpoint=checkpoint, resume=resume, npass=npass)
    out, info = refreeze_pass(walk, before, minimum, info, verbose,
                              checkpoint=checkpoint, resume=resume,
                              rebuilt=rebuilt, npass=npass)
    if info['final_surface'] is None:
        info = minimum_without_surface(info, rebuilt, npass)
    return out, info


def walk_state(surface, stage, engine, coords, energy, gradient, diags,
               hessian, history, **extra):
    """What a walk checkpoint holds after an accepted step: the pass
    (0 the first walk, k the walk of the refreeze loop's k-th pass), the
    engine, the
    geometry (Bohr), energy, projected gradient and excitation energy there,
    the optimizer's Hessian (None where the engine keeps its own), the
    history, the engine's own state (`extra`: the trust radius and the
    rejected count), the surface's record (`surface_record`) and the hash
    of what its forces are forces of (`surface_identity`), which a resume
    checks the restored surface against. The flags of the evaluation there
    (`STEP_FLAGS`) are kept where it raised any: the Cartesian walk writes
    its history entry in the cycle after."""
    names = diags.get('step_flags')
    return dict(extra) | ({'step_flags': list(names)} if names else {}) | {
        'pass': stage, 'engine': engine,
        'coords': np.array(coords, float).reshape(-1, 3),
        'energy': energy, 'gradient': np.array(gradient, float),
        'omega': diags.get('omega'),
        'hessian': None if hessian is None else np.array(hessian, float),
        'history': list(history), 'surface': surface_record(surface),
        'identity': surface_identity(surface)}


def surface_identity(surface):
    """sha256 of `force_identity(surface)`, or None for a surface that
    freezes nothing."""
    identity = force_identity(surface)
    return None if identity is None else record_hash(identity)


def surface_record(surface):
    """The record of `surface` a checkpoint keeps (`to_record`): a chain's,
    or a composed surface's with both halves (`ComposedSurface`); None for
    a surface that writes none. Restored, it is the surface the force
    identity (`surface_identity.force_identity`) was taken of."""
    if not provides(surface, 'to_record'):
        return None
    return surface.to_record()


def surface_from_record(record, mol, scf_factory, environment=None, mf=None,
                        admitted=None):
    """The surface `surface_record` wrote, rebuilt by its class's
    `from_record` on `mol`'s basis with the declaration's factory and
    environment. admitted: whether its quasiparticle set is an admitted one,
    taken only where the record is older than the records that keep it
    (`adopt_admitted`)."""
    return adopt_admitted(record_class(record['class']).from_record(
        record, mol, scf_factory, environment=environment, mf=mf), admitted)


def restored_surface(surface, record, identity=None):
    """`surface` rebuilt from `record` on its own factory and environment;
    `surface` itself where there is no record or it is that record's.

    identity: the `surface_identity` the checkpoint stamped, if any; a
    surface rebuilt to another one is refused, since the walk would go on
    with forces of a surface it never took a step on."""
    if record is None:
        return surface
    own = surface_record(surface)
    if own is not None and record_hash(own) == record_hash(record):
        return surface
    if hasattr(surface, 'restore') and record.get('class') == (
            f'{type(surface).__module__}:{type(surface).__qualname__}'):
        # a surface that takes its own record in itself (a solvated surface's
        # loop and followed root), before its first evaluation; it checks the
        # declaration the record was written under at that evaluation
        out = surface.restore(record)
    else:
        out = surface_from_record(
            record, surface.mol0, surface.scf_factory,
            environment=getattr(driven_chain(surface), 'environment', None),
            admitted=admitted_of(surface))
    if identity is not None and surface_identity(out) != identity:
        raise RuntimeError(
            'the surface rebuilt from the checkpoint is not the one the walk '
            'stood on (its force identity differs): resume with the '
            'declaration the checkpoint was written under')
    return out


def relax(surface, mol=None, engine='auto', **kw):
    """Relax a state, preferring internal coordinates when available.

    engine: 'geometric', 'cartesian', or 'auto' (geomeTRIC if importable; a
    walk taken up from `resume` goes on in the engine it was walked in).
    Either starts an excited-state walk nudged off `mol` unless `nudge=0`
    (`start_nudge`).

    `refreeze` reaches either optimizer: both measure the drift of the frozen
    conventions the same way, so which engine ran does not change what the
    number means. Which one did run is in `info['optimizer']`, written by the
    engine itself and passed through untouched -- the record has to say which
    method produced the geometry, because the two converge to different
    residuals on the same minimum.

    Both engines take the walk's settings (`numerics`, `conv`, `refreeze`,
    `hess_init`, `nudge`, `checkpoint`, `resume`, `verbose`). With 'auto' the
    caller does not know which engine runs: the Cartesian fallback drops
    what only places geomeTRIC's own files and coordinates (`coordsys`,
    `workdir`) and refuses by name any other keyword it does not take
    (`engine_keywords`). A named engine takes `kw` as it is.
    """
    auto = 'geometric' if HAVE_GEOMETRIC else 'cartesian'
    if engine == 'auto' and kw.get('resume') is not None:
        auto = kw['resume'].get('engine', auto)
        if auto == 'geometric' and not HAVE_GEOMETRIC:
            raise ImportError('the stored walk was walked with geomeTRIC, which '
                              'cannot be imported here: install it to go on '
                              'with that walk')
    if engine == 'cartesian':
        mol_opt, info = optimize(surface, mol, **kw)
    elif engine == 'geometric':
        mol_opt, info = optimize_geometric(surface, mol, **kw)
    elif auto == 'geometric':
        mol_opt, info = optimize_geometric(
            surface, mol, **engine_keywords(optimize_geometric, kw))
    else:
        mol_opt, info = optimize(surface, mol, **engine_keywords(optimize, kw))
    info.setdefault('optimizer', engine)
    return mol_opt, info


#: The keywords of `optimize_geometric` that only steer geomeTRIC itself
#: (which coordinates it steps in, where its files go): the Cartesian
#: fallback of `relax(engine='auto')` drops them.
GEOMETRIC_ONLY = frozenset({'coordsys', 'workdir'})


def engine_keywords(walker, kw):
    """The keywords of `kw` for `walker`: a keyword it does not take is
    refused by name rather than dropped, except geomeTRIC's own
    (`GEOMETRIC_ONLY`) on the Cartesian optimizer."""
    taken = set(inspect.signature(walker).parameters)
    if walker is optimize:
        kw = {k: v for k, v in kw.items() if k not in GEOMETRIC_ONLY}
    unknown = sorted(set(kw) - taken)
    if unknown:
        raise TypeError(f'relax: {walker.__name__} takes no {unknown}')
    return dict(kw)


def relax_ground_state(mol, scf_factory, engine='auto', verbose=False,
                       converge=None, environment=None, numerics=None):
    """Relax the mean-field ground state. Returns (mol, mf).

    numerics: the run's `Numerics`, which every SCF of the relaxation is
    converged on; the relaxation takes at most `walk.ground_max_cycle` steps,
    and the Cartesian trust region starts at `walk.ground_trust` (a ground
    state carries no quasiparticle root, so its first step may be as long as
    a ground-state optimizer takes).

    The vibronic quantities are defined about this geometry, not the input
    one: Huang-Rhys factors expand both surfaces in the ground state's normal
    modes, which are modes only at a stationary point, and a reorganization
    energy from a non-stationary reference includes the ground state's own
    relaxation (on formaldehyde/cc-pVDZ the unrelaxed input moves the total
    Huang-Rhys factor from 1.278 to 0.896).

    environment: what the ground state stands in, None for the gas phase. The
    gas phase relaxes the factory's own mean field, through pyscf's geomopt
    drivers where they are installed. An environment relaxes the mean field
    `MeanFieldSurface` builds in it (PCM at eps_static for a continuum)
    through this package's optimizers, since pyscf's drivers step on the
    factory's bare SCF: geomeTRIC's internal coordinates when it is
    importable and `engine` is not 'cartesian', else the Cartesian trust
    region. The mean field returned is that surface's own at the minimum.

    A relaxation that stops before converging returns where it stopped, with
    a warning (`UnconvergedRelaxation`); `mf.relaxation` is its record flag
    (`relaxation_flag`) on every route, converged or not.
    """
    numerics = required_numerics(numerics, 'relax_ground_state')
    walk = numerics.walk
    maxsteps = walk.ground_max_cycle
    walk_on = derived_walk(numerics, 'a mean-field ground state relaxes at its '
                           'own step cap and trust radius', max_cycle=maxsteps,
                           trust=walk.ground_trust)
    if environment is not None:
        surface = MeanFieldSurface(mol, scf_factory, environment=environment,
                                   numerics=numerics)
        opt, info, name = None, None, 'cartesian'
        if engine != 'cartesian':
            try:
                opt, info = optimize_geometric(
                    surface, mol, numerics=walk_on,
                    converge='GAU' if converge is None else converge,
                    verbose=verbose)
                name = 'geometric'
            except ImportError as exc:
                if verbose:
                    print(f'{exc}; using the Cartesian trust-region optimizer')
        if info is None:
            opt, info = optimize(surface, mol, verbose=verbose, numerics=walk_on)
        final = info.get('final_surface', surface).mean_field(opt)[1]
        final.relaxation = relaxation_flag(info, name)
        return opt, final
    mf = scf_factory(mol)
    # pyscf's scanner resets this mean field at each geometry, and its ISDF-K
    # fit then keeps the start's pair layout (`ISDFJK.reset`)
    if interpolated_exchange(mf):
        mf.with_df.pair_layout = scf_pair_layout(mf)
    tried = []
    for name, mod in (('geometric', 'geometric_solver'),
                      ('pyberny', 'berny_solver')):
        if engine == 'cartesian':
            break
        try:
            solver = __import__(f'pyscf.geomopt.{mod}', fromlist=[mod])
        except ImportError as exc:
            # geomeTRIC needs numpy, scipy, networkx and six; a --no-deps
            # install that forgets one fails like an absent package.
            tried.append(f'{name} ({exc})')
            continue
        kw = {} if converge is None else {'convergence_set': converge}
        # `kernel`, not `optimize`: `optimize` drops the converged flag
        converged, opt = solver.kernel(mf, maxsteps=maxsteps, **kw)
        final = scf_factory(opt)
        final.relaxation = relaxation_flag({
            'converged': bool(converged), 'cycles': None,
            'status': 'converged' if converged else f'stopped at maxsteps '
                                                    f'{maxsteps}',
            'opt_grad_max': ground_state_residual_force(final)}, name)
        return opt, final
    # Neither external optimizer is installed: fall back to the Cartesian
    # trust-region method, which needs nothing outside src/.
    if verbose:
        print(f'no external optimizer ({"; ".join(tried)}); using the '
              f'Cartesian trust-region optimizer')
    opt, info = optimize(MeanFieldSurface(mol, scf_factory, numerics=numerics), mol,
                         verbose=verbose, numerics=walk_on)
    final = scf_factory(opt)
    final.relaxation = relaxation_flag(info, 'cartesian')
    return opt, final


class UnconvergedRelaxation(RuntimeWarning):
    """A ground-state relaxation that stopped before converging: every
    vibronic quantity built on its geometry is about a non-stationary point
    and carries the record flag (`relaxation_flag`)."""


def relaxation_flag(info, engine):
    """The record flag of a ground-state relaxation: relaxation_converged,
    opt_grad_max (max |dE/dR| where it stopped, Ha/Bohr), cycles, status and
    engine; warns (`UnconvergedRelaxation`) where it did not converge."""
    record = {'relaxation_converged': bool(info.get('converged')),
              'opt_grad_max': info.get('opt_grad_max'),
              'cycles': info.get('cycles'), 'status': info.get('status'),
              'engine': engine}
    if not record['relaxation_converged']:
        residual = record['opt_grad_max']
        flag(
            'relaxation_not_converged',
            f'the ground-state relaxation ({engine}) stopped without '
            f'converging after {record["cycles"]} cycles ({record["status"]}; '
            f'max |dE/dR| = '
            f'{float("nan") if residual is None else residual:.2e} Ha/Bohr); '
            f'every vibronic quantity built on this geometry is about a '
            f'non-stationary point (flag relaxation_converged=False)',
            UnconvergedRelaxation, stacklevel=3)
    return record


def ground_state_residual_force(mf):
    """max |dE_0/dR| -- how far the reference is from its own minimum.

    A number worth printing next to any Huang-Rhys spectrum: it is the size of
    the term the harmonic expansion is pretending is zero. The force is
    `mean_field_force`'s, grid response included.
    """
    return float(np.abs(mean_field_force(mf)).max())
