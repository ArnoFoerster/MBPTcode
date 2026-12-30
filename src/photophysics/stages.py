"""The stages of a TADF run on the production BSE@GW chain, each a function
of a `Run` that returns its record, and `run_tadf`, which runs them in order.

    ground_minimum   s0    the ground-state minimum R0 of the declared
                           ground state, E_KS of the mean field or
                           E_HF + E_c^dRPA (in PCM at eps_static in a
                           solvent); with
                           policies.r0 'input' the input geometry as it is,
                           recorded with no SCF, and taken by any later stage
                           without being asked for; under
                           policies.s0_saddle_check its Hessian there, and a
                           saddle left along its negative mode
    ground_modes     hess  the S0 Hessian at R0 and its normal modes:
                           pyscf's analytic Hessian of a density-fitted twin,
                           the declared ground state's own analytic one, or
                           central differences of its force (the mean
                           field's or E_HF + E_c^dRPA's, on
                           `hessian_numerics`)
    vertical         vert  ONE shared evaluation at R0
                           (`StateManifold.evaluate`): both spectra, the
                           oscillator strengths, and with a zero nudge the
                           S1 force, the S1 walk's first point; the
                           spin-orbit table, d(S0,S1), d(S1,S2), d(T1,T2)
                           and the spin-vibronic derivatives at R0 only
                           under policies.vert_derivatives (no rate reads
                           them), withheld and marked otherwise
    point_energies   point scheme B only, named with --stages alone: the
                           settled equilibrium loops at R0 of the states of
                           policies.point_states (S0's, then each excited
                           state's from S0's charges), G_eq each, with no
                           other loop, property, force or Hessian
    s1_minimum       s1    the S1 walk from R0 (or from the far start), then
                           one shared evaluation at its minimum
    t1_minimum       t1    the T1 walk from the S1 minimum, started on the S1
                           walk's final Hessian (or from R0, or from the T1
                           far start), then one evaluation there; its record
                           takes the adiabatic S1, T1 and dE_ST, each with
                           the flags it stands on (`adiabatic`)
    excited_modes    hess_s1, hess_t1
                           named with --stages alone: the analytic Hessians
                           of S1 and T1 at their minima, each on the surface
                           its walk ended on; the TADF table then carries
                           the Duschinsky block (`duschinsky_rates`) on them
    uisc.vib         vib   the UISC model's promoting-mode derivatives at
                           the S1 and T1 minima (`uisc`)
    rates            rate  the rate table off the records: the declared
                           rate model (`rate_models`, `uisc`)

Each stage is skipped when its record is in the store under this
declaration's stamp. The physics of each policy is written on its field in
`declaration.Policies`; how the stages carry it:

    nudge        every excited walk starts displaced: the frozen surface is
                 invariant to rigid motion, so an unnudged walk keeps the
                 point group of its start; refreeze passes are not nudged
    far start    the S1 walk starts on a chain built at the start
                 (`Run.started_at`), its own reference (R0's conventions
                 refrozen by orbital identity do not carry that far); its
                 record is
                 's1_start_chain', from which a later T1 rebuild starts;
                 under scheme B on a loop surface built at the start
    T1 far start the T1 walk starts at its own geometry
                 (`Policies.t1_far_start`), on a chain built there in the
                 same way ('t1_start_chain'), under scheme B on a loop
                 surface there; no S1 walk is needed
    refreeze     the conventions frozen at R0 are rebuilt at each minimum
                 and the walk goes again while the drift exceeds
                 REFREEZE_TOL_MEV (at most REFREEZE_MAX_PASSES); a drift
                 still above it is warned about and flagged
                 ('refreeze_not_converged')
    adaptive     the set selected at R0 is in vert; each refreeze selects
                 again out of R0's candidates, grow-only
    step refusal a walk step is shortened only for a StepFailed; root
                 following matches against the last accepted geometry

WHAT A RELAUNCH REUSES, inside the s1 and t1 stages, coarsest first:

    <stage>_walked     the converged walk and the surface it ended on; the
                       relaunch rebuilds that surface from its record (one
                       SCF at its reference) and goes on at the saddle check
    <stage>_progress   the walk after its last accepted step, in either pass;
                       the relaunch resumes there on the surface rebuilt from
                       its record
    hess_<stage>/      each displaced force of the saddle check's Hessian
    <stage>_escape_progress   the saddle check's escape walk, as above

A WALK THAT DID NOT CONVERGE IS WALKED AGAIN. Its stage record (or its
'<stage>_walked') is flagged 'walk_not_converged', or 'refreeze_not_converged'
for a refreeze loop that ended above REFREEZE_TOL_MEV, and the run carried on
from where it stopped; a relaunch that asks for the stage again sets that stage
and every stage built on its minimum aside (`walk_again`: s0 takes every
stage, s1 takes t1, vib and rate, t1 takes vib and rate) into
unconverged/<stage>-<time>/, and the stage walks again from its start, as the
solvated driver does (solvated.py, `_drop_unconverged`). A far start's
chain ('s1_start_chain') is the far start's and stays. A walk that ran out of
steps on its way down is flagged 'walk_budget_exhausted_descending' instead
(`excitations.still_descending`): a relaunch sets its stage aside but keeps
'<stage>_progress' and geomeTRIC's files, and resumes the walk from its
checkpoint with a fresh budget.

Under ranks (`with distributed(comm):` around `run_tadf`) every rank runs
the stages in lockstep and rank 0 writes; no stage takes a communicator.

NUMERICAL FLAGS (the policy: refuse inputs, warn numerics). A
numerical event does not stop the run: it is warned about and named in the
stage record's `numerical_flags` ({flag: what it says}, empty when clean):
'walk_not_converged', 'walk_budget_exhausted_descending' and
'refreeze_not_converged' of a walk (`relaxation_flags`),
'saddle_check' where the saddle check did not end on a minimum,
'hessian_asymmetric' where one of its finite-difference Hessians was,
'scf_not_converged' (the count of SCFs the stage built that stopped short),
'scf_grad_floor' (each loop SCF accepted at the floor of its orbital
gradient, with the record's `scf_grad_floor`: how many, the largest |g|),
'isdf_df_check_failed' (vert, s1, t1), and every named flag a solver inside
the stage raised (`numerical_flags.flag`), with its messages. The rate table gathers them under
`numerical_flags` by stage, beside its own ('fc_integrand_not_decayed'), so
every rate, adiabatic energy and dE_ST built on a flagged step says so.

THE S0 HESSIAN (hess) is the declared ground state's own analytic Hessian on
the s0 walk's surface (gas phase), the analytic Hessian of a density-fitted
twin, the central differences of the declared ground state's force (E_KS: the mean
field's, on `hessian_numerics`; E_HF + E_c^dRPA: the s0 walk's surface,
`Run.ground_surface`, its mean fields on `hessian_numerics`, or in the
scheme-B loop on the run's numerics (`displaced_numerics`); pyscf has no
Hessian of it, so the analytic-df route is refused for it), or an external file
(`Policies.external_hessian`, an ORCA .hess, read as data by
`duschinsky.read_orca_hessian`): its content must be the declared one and
its geometry R0's, each atom within EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR, else
the stage is refused; under a ground state other than E_KS an external file
(of a functional, at the minimum of another energy) is taken as given,
warned about and flagged 'hess_ground_mismatch'. Every Huang-Rhys factor, reorganization energy and
Franck-Condon sum of the rate table stands on these modes.

SCHEME B (`Declaration.solvent_scheme` 'scheme-b-eq' or 'scheme-b-noneq',
each also '-bare', `solvent_vocabulary.SOLVENT_SCHEMES`): every state stands in
the self-consistent state-specific loop of the continuum
(`src.environments.solvation_loop`), each GW-BSE state model on the declared
chain (`chain` module docstring, `state_specific`), a singlet with the
linear-response term at eps_inf (without it under '-bare': the BSE exchange
on the bare interaction); the walks run on G_eq, or under scheme-b-noneq the
excited ones on G_neq(X | S0) with S0's slow charges at every geometry
(`SolvatedSurface`, its force with the response of S0's loop), with the
policies above (nudge, refreeze, saddle check, engine), each walk's loops
to the declared tolerances or tied to its gradient (--loop-tolerance
gradient-tied, `SolvatedSurface`; every gradient's loop is in the record's
`loop_log`). The stages:

    s0     the walk of G_eq(S0): the declared ground state (E_KS, or
           E_HF + E_c^dRPA of the bare interaction on the orbitals in the
           charges, `state_model`) self-consistent with its own relaxed
           density in the continuum at eps_static
    hess   as in the other schemes on E_KS (the two computed routes stand on
           PCM at eps_static, the same ground state); on the dRPA ground state
           the central differences of the force of G_eq(S0), the surface the
           s0 walk relaxed, on the run's Numerics
    vert   at R0, ONE shared evaluation of every property in S0's
           equilibrium charges (R0's derivatives as above), and the absorption of the singlet and the
           triplet followed, G_neq(X | S0) - G_eq(S0), each on a chain built
           at R0 (`state_specific.vertical`). Where the triplet's
           equilibrium loop, run from S0's charges and from the singlet's
           (--loop-starts multi), found a lower solution than S0's charges
           lead to, the record keeps its charges (`start_charges`)
    s1,t1  the walk of G_eq(X) (G_neq(X | S0) out of equilibrium), started
           from the charges the vertical kept for X where it kept any
           (`Run.kept_start`; flagged 'walk_start_non_default', and the
           emission's equilibrium loop starts from the walk's charges too), its
           saddle check, the loop again at the minimum on the surface the
           last walk ran on, ONE shared evaluation of every property in the
           charges X stands in there, and the emission G_eq(X) - G_neq(S0 |
           X) on a chain built at the minimum; its G there against the walk's
           is `walk_vs_vertical`. At the T1 minimum also T2 and T3, each in a
           loop of its own in the slow charges T1 stands in
           (`triplets_above`). On the full BSE a triplet walk that stops at
           the instability gives way to the full-BSE single point at the
           declared Tamm-Dancoff T1 minimum (`tda_single_point`), flagged
    rate   the TADF table off these records

THE ONE-SHOT SCHEME (`solvent_scheme` 'one-shot-ss',
`gradients.gwbse.one_shot_solvation`) shares S0 on the reference's own energy,
the medium, the chain and the walks' policies with scheme-b-eq. An excited
state has no loop: it is solved once in S0's equilibrium charges, and the
reaction field of its unrelaxed density difference is added in the solute's
screened response. On the dRPA ground state the charges are still those of the
reference's density, S0 walks G_0 = G_ref + E_0 - E_ref there, and an excited
state's energies hold the cross term of E_0 - E_ref in the charges the
excitation moves them to. The stages are
s0, s1 and t1 (`refuse_one_shot_stages`). A minimum's record holds G there
('G_eq'), S0's ('G_eq_S0'), the emission, the scheme's energies ('one_shot')
and the properties in S0's equilibrium charges; it takes no vertical loop and
no triplet above (`one_shot_minimum`).

WHICH DENSITY EACH PROPERTY SEES (scheme B). A property is taken in the
reaction field of ONE state, held fixed: at R0 the equilibrium charges of S0,
at the S1 (T1) minimum those of S1 (T1), each the loop's converged answer to
that state's orbital-relaxed density (slow and fast parts at eps_static). In
those charges the mean field is converged again and the chain (the walked
surface's at a minimum, the singlet vertical's at R0) gives every root of
both spins, the oscillator strengths and transition dipoles of the BSE
vectors there (the singlets' linear response at eps_inf), the spin-orbit
table, d(S0,S1), d(S1,S2), d(T1,T2) and the second-order spin-vibronic
derivative. The charges do not follow the nuclei in these derivatives: the
reaction field is an external potential held fixed, its own nuclear
derivative left out, so the couplings are those of the molecule in a frozen
reaction field.

THE ENERGIES (scheme B) are free energies (`free_energies`). At R0 (both
schemes), e0 = G_eq(S0), the singlet and the triplet followed sit at e0 plus
their absorption and every other root at the followed state of its spin plus
its splitting from it in S0's charges. At a minimum of X:

    scheme-b-eq     the solvent relaxed around X: energy[X] = G_eq(X) (the
                    loop at the minimum on the walk's last surface); e0 and
                    the emission stand on the vertical chain built there
                    (e0 = its G_eq(X) - emission, G_neq(S0 | X)), omega =
                    energy less the walk-vs-vertical gap, so omega[X] is the
                    emission and e0 carries no gap; the properties in X's
                    equilibrium charges
    scheme-b-noneq  the solvent left in S0's equilibrium: energy[X] =
                    G_neq(X | S0) at the minimum of that surface (the loop
                    there on the walk's last surface, record 'G_neq') and
                    e0 = G_eq(S0) of S0's loop there ('G_eq_S0'), so omega[X]
                    is the absorption there; the properties in the charges
                    of that non-equilibrium loop (S0's slow charges, X's
                    fast ones)

every other root at energy[X] plus its splitting from X in the property
charges. Adiabatic energies are then differences of these energies at each
state's minimum, as the solvated driver's (`solvated`) for 'eq'. The
records keep the evaluation's own numbers under props['field_e0'] and
props['field_omega'].

A scheme-B surface writes its record into the walk's checkpoint
(`SolvatedSurface.to_record`: its frozen chain, the orbitals that chain was
built on, its SCF fit frames and what the loop carries), and the walk state
keeps the run's SCF guess: a relaunch resumes the walk of
'<stage>_progress' where it stood, on the surface it stood on
(`Run.scheme_b_restored`), and goes on from a converged '<stage>_walked' on
the surface it ended on. A checkpoint or stored walk without that record
(written before) is refused by name, unless the launch asks for conventions
frozen afresh where it resumes (--fresh-conventions-on-resume): a new walk
from the last accepted geometry on a surface built there, flagged
'walk_resumed_on_fresh_conventions', the record holding `restarted_from`. A
state written between two refreeze passes rebuilds at the minimum, as the
refreeze does. Scheme B refuses what the loop does
not run (`declaration.SCHEME_B_REFUSES`): a span cut, a far start, the DF acceptance check, a
Newton finish, a mean field converged above STATE_MODEL_SCF_GRAD_TOL, a
non-equilibrium relaxed state, the UISC model, and the adaptive
quasiparticle set, which its own chain selects.

Loop checkpoints (scheme B). The solvation loops inside a stage -- the
vertical's eight at R0, the point stage's, the emission loops and T2 and T3
at a minimum -- keep each a checkpoint after every cycle
(`solvation_loop.equilibrate`'s checkpoint, a rebuilt surface included):
'<prefix>_loop_<kind>_<loop>' in the store ('vert', 'point', '<stage>_vert'
for a minimum's), one per start where the equilibrium loop runs several,
under the stage's stamp, which '<prefix>_loops' holds (`Run.
loop_checkpoints`). A relaunch after a stop resumes the loop it stopped in
at its last cycle and solves each loop it had finished once more in its
converged charges; the checkpoints are removed once the stage's record is
written. A force taken directly on `loop_surface` (a driver outside the
stages) asks for its loop's under the prefix 'force' (`loop_surface`'s
checkpoint) and removes them itself.

ONE QUASIPARTICLE SET (scheme B). Each scheme-B surface builds a chain of its
own, and a set resolved on each one's spectrum (the admitted set is the pole
condition on the mean field) could differ between surfaces whose energies
the run combines. The run's first chain (R0, in S0's equilibrium charges)
resolves the set, and every later chain -- the other spin, the walks, their
refreezes, the evaluations at the minima, T2 and T3, a relaunch -- takes the
same orbitals matched by overlap, re-keyed along each walk's accepted steps
(`chain.CarriedQPSet`, kept in the store as 's0_qp_set'); an orbital that
mixes into the set is absorbed and flagged, and the set is never resolved
again.
"""
import functools
import gc
import hashlib
import pathlib
import shutil
import time
from dataclasses import asdict, dataclass, replace
from typing import Callable, NamedTuple

import numpy as np
from pyscf import df, gto

from src.Base import progress
from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.step_failed import StepFailed
from src.Base.numerics.constants import (CONTINUATION_ROUTE,
                                         EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR,
                                         HARTREE_TO_CM, HARTREE_TO_EV, HARTREE_TO_MEV,
                                         HESSIAN_SCF_GRAD_TOL, MB_PER_GB, PURITY_FLOOR,
                                         RESUMED_ENERGY_TOL)
from src.Base.declaration import Excitation
from src.Base.numerics.numerics import SolventNumerics
from src.environments.environment import equilibrium_environment
from src.Base.geometry.geometry import elements_of, molecule_at
from src.Base.orbital_spaces import occupied_count
from src.Base.pyscf.scf_convergence import (WarmStart, kept_in, restore_warm_start,
                                            warm_start_record)
from src.Base.factorization.separable_ri import (UnrepresentedOrbitals,
                                                 frame_turning_record, resolve_isdf_grid,
                                                 shell_tuple)
from src.Base.utils.record_compat import S0_MINIMUM, stamp_unless
from src.Base.utils.record_io import record_hash
from src.Base.utils.parallel.mpi_grid import (agreed, broadcast, current_comm,
                                              distributed, is_root, mpi_map, n_ranks)
from src.SingleReference.GW.qp_selection import AdaptivePartition
from src.SingleReference.BSE.solve import oscillator_strengths
from src.SingleReference.LinearResponse.casida import CasidaInstability
from src.SingleReference.LinearResponse.davidson import CasidaBreakdown
from src.gradients.gwbse.derivative_coupling import (analytic_coupling,
                                                     analytic_ground_coupling)
from src.gradients.gwbse.state_manifold import StateManifold
from src.photophysics import chain, df_check, rate_models, state_specific, uisc, walk_policy
from src.photophysics.declaration import (CONTINUATION_STAGES, ENERGY_STAGES,
                                          ONE_SHOT_STAGES, POINT_STATES,
                                          scf_fit_record)
from src.photophysics.rank_memory import (excited_step_estimate,
                                          require_excited_step_fits)
from src.photophysics.rates import adiabatic_energies
from src.photophysics.recipes import resolved_declaration
from src.photophysics.minimum import (GW_BSE, R0_SOC_WITHHELD, GroundModes,
                                      from_gw_bse_record, withheld_at_r0)
from src.Base.utils.timing import CLOCKED_STAGES, announce_stages
from src.photophysics.records import (StageRefused, flag_response, following,
                                      key_of, label, log, reference_force,
                                      refreeze_summary, require_one_response,
                                      response_fields,
                                      shown, stamped, walk_fields)
from src.photophysics.walks import (checked_minimum, read_restart,
                                    restart_from, restart_provenance,
                                    trajectory_entry, walk_progress)
from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.gwbse.diagnostics import qp_bookkeeping
from src.gradients.rpa.factor_chain import PivotsShort
from src.properties.characters import leading_pairs, spectrum_symmetry
from src.properties.duschinsky import read_orca_hessian
from src.properties.excitations import (WalkNotRelaxed, grid_record,
                                        relaxation_fields, relaxation_flags,
                                        surface_of)
from src.properties.hessian import (EQUILIBRIUM, FAST, REFERENCE_FRAMES,
                                    force_surface,
                                    numerical_hessian,
                                    require_hessian_counts, solvent_hessians,
                                    surface_hessian,
                                    translation_residual)
from src.Base.geometry.point_group import held_point_group
from src.properties.optimize import (relax, resolved_conv, saddle_test,
                                     surface_from_record, surface_record)
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.df_hessian_checkpoint import checkpointed_hessian
from src.environments import solvation_loop as sl
from src.environments.solvent_vocabulary import GAS
from src.gradients.solvated_surface import SolvatedSurface
from src.photophysics.store import StoreRefused
from src.photophysics import duschinsky_rates
from src.properties.spin_orbit import declared_operator, spin_orbit_couplings
from src.properties.spin_vibronic import (complete_derivatives, condon_element,
                                          element_requests, merge_scf_flags,
                                          spin_vibronic_coupling)
from src.gradients.surface import lockstep_geometry
from src.gradients.evaluation import geometry_hash
from src.gradients.surface import (NUMERICAL_FAILURES, character_text, followed_entry,
                                   followed_root,
                                   protocol_member, tracking_text)
from src.gradients.gwbse.surface_factory import (numerics_read_by,
                                                 reference_mean_field)
from src.properties.vibronic import (UNKNOWN, flag_ground_modes,
                                     ground_mode_check, ground_mode_words,
                                     normal_modes)

#: The stages in the order they run ('vib' is the UISC model's alone).
STAGE_ORDER = ('s0', 'hess', 'vert', 'point', 's1', 't1', 'hess_s1', 'hess_t1',
               'vib', 'rate')
#: The analytic Hessian stages of the excited states, each with the walk whose
#: minimum it stands on (`excited_modes`).
EXCITED_HESSIANS = {'hess_s1': 's1', 'hess_t1': 't1'}
#: The stages a run takes only where named (--stages): 'point', the
#: energy-only equilibrium loops at R0 (`point_energies`), and the
#: excited-state Hessians.
OPT_IN_STAGES = ('point',) + tuple(EXCITED_HESSIANS)
#: The parts of an excited-state evaluation the log announces as they start
#: and end (`timing.announce_stages`): every clocked stage
#: (`timing.CLOCKED_STAGES`), so each wall in a record has its start and done
#: lines in the log.
PROGRESS_STAGES = CLOCKED_STAGES
#: The stages whose geometry the ISDF-vs-DF acceptance check reads.
CHECKED_STAGES = ('vert', 's1', 't1')
#: The directory of a run where the analytic Hessian's parts are kept until
#: the hess record is written.
ANALYTIC_HESSIAN_PARTS = 'hess_parts'
#: The stages that read no triplet state: a run of these alone is not refused
#: for an unstable triplet Casida block at a geometry (`walked_spins`).
SINGLET_STAGES = ('s0', 'hess', 'vert', 'point', 's1', 'hess_s1')


def walked_spins(stages):
    """The spins a run of `stages` must solve at every geometry (the
    manifold's `required_spins`): the singlet alone where every stage is a
    singlet one (`SINGLET_STAGES`), whose evaluations then leave an unstable
    triplet block out, flagged, rather than refuse the singlet walk; None
    (every spin) otherwise."""
    return (frozenset({'singlet'}) if set(stages) <= set(SINGLET_STAGES)
            else None)


# ----------------------------------------------------------------- stamps
def scf_stamp(numerics):
    """The scf section a stamp holds: its record, the mean field's own fit
    (test_set, pivot_points) left out where undeclared (`stamp_unless`)."""
    record = numerics.to_record()['scf']
    for name in ('test_set', 'pivot_points', 'pivot_points_per_atom'):
        stamp_unless(record, name, record.get(name))
    return record


# the solvent fields of the loop's starts (SolventNumerics.loop_multi_start,
# loop_start_spread), its density (loop_density) and its rebuilt chains'
# quasiparticle roots (loop_qp_branch), the last two energy-only loops alone:
# they move the scheme-B vertical alone (`Stamps`)
LOOP_START_FIELDS = ('loop_multi_start', 'loop_start_spread', 'loop_density',
                     'loop_qp_branch')


def without_loop_starts(numerics):
    """`numerics` with the loop's start fields at their defaults: what every
    stamp but the vertical's is a function of, so every stamp written before
    the fields existed stays what it was."""
    default = SolventNumerics()
    return replace(numerics, solvent=replace(
        numerics.solvent, **{k: getattr(default, k) for k in LOOP_START_FIELDS}))


def restart_sha(d, stage):
    """The digest of the declaration's restart record where it restarts
    `stage`, else None (`Policies.restart_from`)."""
    r = getattr(d.policies, 'restart_from', None)
    return None if r is None or r.stage != stage else r.sha256()


#: The records of the S1 walk itself: the far start's chain, the walk's
#: progress and trajectory, and the converged walk. They are stamped without
#: the saddle check (`Stamps`); the escape walk ('s1_escape_*') and the s1
#: record, which the check makes, are stamped with it.
S1_WALK_RECORDS = ('s1_start_chain', 's1_progress', 's1_trajectory',
                   's1_walked')


def fast_response(d):
    """Whether the Hessian stages of the declaration `d` hold the solvent's
    slow charges for the vibrations: in the state-specific loop, where the run
    differentiates it itself."""
    return bool(d.scheme_b and d.policies.hessian in ('analytic', 'numerical'))


def displaced_numerics(d):
    """The Numerics of the mean fields under the displaced forces of the
    numerical S0 Hessian of the declaration `d`: `hessian_numerics`, but the
    run's own for a correlated ground state in the state-specific solvent
    loop, whose Hessian stays on the surface R0 was relaxed on, where the
    force at R0 is zero."""
    if d.scheme_b and chain.ground_row(d).cls is not MeanFieldSurface:
        return d.numerics
    return d.hessian_numerics


def flag_unused_hessian_grid(d):
    """Warn, and flag 'hessian_grid_not_applied', where the declared Hessian
    grid is another than the one the displaced forces stand on
    (`displaced_numerics`)."""
    used, declared = displaced_numerics(d).scf, d.hessian_numerics.scf
    if used.route != 'df' and used.grid_level != declared.grid_level:
        flag('hessian_grid_not_applied',
             f'the declared Hessian grid {declared.grid_level} is not applied: '
             f'the displaced forces of E_0 = {d.ground} in the solvent loop '
             f'stand on {used.grid_level}, the grid R0 was relaxed on, so that '
             f'R0 stays a stationary point', RuntimeWarning)


class Stamps:
    """What each stage's record is a function of, for one declaration at
    the input molecule: the declared fields the stage reads, each grid by its
    name AND content (`chain.grid_content`), and the span the run is solved
    in (the run's `span`). A record inside a stage (a
    walk's progress, its walked state, the far start's chain) carries its
    stage's stamp."""

    def __init__(self, declaration, mol, span):
        d, n = declaration, declaration.numerics
        mean_field = {'name': d.mean_field_name,
                      'grid': (None if n.scf.route == 'df' else
                               chain.grid_content(n.scf.grid_level, mol))}
        ground = {'system': (d.system.name, d.system.atom, d.system.basis),
                  'reference': d.reference, 'environment': d.environment,
                  'mean_field': mean_field,
                  'scf': scf_stamp(n),
                  'span': span}
        # each stamped only away from what its absence means
        # (record_compat.STAGE_STAMP_ABSENT)
        stamp_unless(ground, 'r0', d.policies.r0)
        stamp_unless(ground, 'restart_from', restart_sha(d, 's0'))
        # every later stage stands on the minimum the check leaves behind
        stamp_unless(ground, 's0_saddle_check', d.policies.s0_saddle_check)
        # R0 is the minimum of the declared E_0: a ground row with a chain
        # stamps the part of the Numerics it reads (E_KS stamps nothing new)
        row = chain.ground_row(d)
        stamp_unless(ground, 'ground_state',
                     None if row.cls is MeanFieldSurface else
                     {'ground': d.ground,
                      'numerics': numerics_read_by(row, n).identity()})
        stamp_unless(ground, 'solvent_scheme',
                     {'scheme': d.solvent_scheme,
                      'loop': {k: v for k, v in n.to_record()['solvent'].items()
                               if k not in LOOP_START_FIELDS}}
                     if d.scheme_b else None)
        # every stage after s0 is computed from the S0 minimum the store holds
        # (record_compat.S0_MINIMUM): a record of another minimum is refused
        hess = dict(ground, hessian=d.policies.hessian, s0_minimum=S0_MINIMUM)
        if d.policies.hessian == 'external':
            hess['external_hessian'] = d.policies.external_hessian.sha256
        if d.policies.hessian == 'numerical':
            h = displaced_numerics(d)
            hess.update(hessian_numerics=h.identity(),
                        hessian_grid=(None if h.scf.route == 'df' else
                                      chain.grid_content(h.scf.grid_level,
                                                         mol)),
                        # the displaced mean fields fit on R0's pair layout
                        # and place their points on R0's frames
                        fd_hessian={'pair_layout': 'reference',
                                    'frames': REFERENCE_FRAMES})
        response = FAST if fast_response(d) else EQUILIBRIUM
        stamp_unless(hess, 'solvent_response', response)
        partial = stamp_unless({}, 'properties', d.policies.properties)
        # the loop's starts move the vertical's triplet loop alone: stamped
        # there, where several are asked for, and left out of every stamp
        # the walks and later stages inherit
        realization = getattr(d, 'realization', 'isdf')
        partial = stamp_unless(partial, 'realization', realization)
        common = dict(ground, s0_minimum=S0_MINIMUM,
                      numerics=without_loop_starts(n).identity(),
                      **partial,
                      factors=(chain.grid_content(n.isdf.level, mol)
                               if realization == 'isdf' else None),
                      kernel=d.kernel, ground=d.ground,
                      qp_states=asdict(d.qp_states),
                      states=(d.singlet, d.triplet, d.n_states),
                      **stamp_unless({}, 'singlet_transition',
                                     None if d.singlet_transition is None
                                     else [list(t) for t in d.singlet_transition]))
        vert = dict(common, **({} if not n.solvent.loop_multi_start else
                               {'loop_starts': {
                                   'multi': True,
                                   'spread': n.solvent.loop_start_spread}}))
        vert = stamp_unless(vert, 'vert_derivatives',
                            d.policies.vert_derivatives)
        vert = stamp_unless(vert, 'loop_density', n.solvent.loop_density)
        vert = stamp_unless(vert, 'loop_qp_branch', n.solvent.loop_qp_branch)
        p = d.policies
        walk = dict(common, solvation=d.solvation, nudge_bohr=p.nudge_bohr,
                    refreeze=p.refreeze, saddle_check=p.saddle_check,
                    far_start=(None if p.far_start is None
                               else p.far_start.sha256()),
                    engine=p.engine, scf_warm_start=p.scf_warm_start,
                    scf_finish=p.scf_finish)
        walk = stamp_unless(walk, 'hold_point_group', p.hold_point_group)
        walk = stamp_unless(walk, 'restart_from', restart_sha(d, 's1'))
        # the T1 single point's geometry, for every stage that reads t1
        tda = ({} if p.tda_t1_minimum is None
               else {'tda_t1_minimum': p.tda_t1_minimum.sha256()})
        # where the T1 walk starts, for every stage that reads t1
        tda = stamp_unless(tda, 't1_start', p.t1_start)
        tda = stamp_unless(tda, 't1_far_start', (
            None if p.t1_far_start is None else p.t1_far_start.sha256()))
        t1 = stamp_unless(dict(walk, **tda), 'restart_from',
                          restart_sha(d, 't1') or restart_sha(d, 's1'))
        vib = dict(walk, hess=hess, rate_model=asdict(d.rate_model), **tda)
        rate = dict(vib, temperature=d.temperature,
                    lambda_env_ev=d.lambda_env_ev, df_check=p.df_check,
                    manifold_gaps=d.manifold_gaps)
        # the point stage's loops are the vertical's equilibrium legs, and
        # so are those of a force taken directly on a loop surface
        # the S1 walk itself (S1_WALK_RECORDS) is not a function of the
        # saddle check, which only reads its minimum: a store walked without
        # the check is checked from its walk (`rechecked`)
        s1_walk = {k: v for k, v in walk.items() if k != 'saddle_check'}
        # the excited states' Hessians stand on the walked surfaces; nothing
        # but the walk and the route enters them
        route = stamp_unless({'hessian': p.hessian}, 'solvent_response',
                             response)
        self.stamps = {'s0': ground, 'hess': hess, 'vert': vert,
                       'hess_s1': dict(walk, **route),
                       'hess_t1': dict(t1, **route),
                       'point': vert, 'force': vert, 's1': walk,
                       's1_walk': s1_walk,
                       't1': t1, 'vib': vib, 'rate': rate}

    def __call__(self, name):
        """The stamp of record `name`: a stage's, or the stage a record
        inside one belongs to ('s1_progress', 's1_escape_walked',
        'isdf_df_check_vert'); the S1 walk's own records
        (S1_WALK_RECORDS) carry the S1 stamp without the saddle check."""
        if name in S1_WALK_RECORDS:
            return self.stamps['s1_walk']
        if name in EXCITED_HESSIANS:
            return self.stamps[name]
        stage = name.replace('isdf_df_check_', '').split('_')[0]
        return self.stamps[stage]


# -------------------------------------------------------------- the run
class AcceptanceCheckCrashed(RuntimeError):
    """The ISDF-vs-DF acceptance check raised instead of returning a verdict
    (a defect or a failed machine, not a failed check): the run stops, and
    no verdict is recorded."""


class Run:
    """One run of `declaration` on `store`: the factories, the stamps, and
    the evaluations a later stage takes over from an earlier one in the same
    launch (the frozen chain, a first point). `max_memory` (MB) is a
    resource of the launch, not part of the declaration.

    The span, and with it the stamps and the factory, is chosen at first
    use (`span`): a run that stops before its first SCF (a dry run) probes
    nothing."""

    def __init__(self, declaration, store, max_memory, fresh_conventions=False):
        d = declaration
        #: A launch's opt-in to resume a scheme-B walk whose checkpoint keeps
        #: no surface record (written before scheme-B surfaces kept one) on
        #: conventions frozen afresh where it resumes (`refused_without_record`)
        self.fresh_conventions = bool(fresh_conventions)
        self.declaration, self.store = d, store
        self.max_memory = int(max_memory)
        self.mol_in = gto.M(atom=d.system.atom, basis=d.system.basis,
                            max_memory=self.max_memory, verbose=0)
        self.env = chain.continuum(d, self.mol_in)
        #: The `SCFHistory` of every mean field the factories built.
        self.histories = []
        #: The walks' last converged density, every optimization SCF's guess.
        self.warm_start = WarmStart() if d.policies.scf_warm_start else None
        self.spec = chain.chain_spec(d, self.env)
        # the relaxed states' declaration: in a continuum at equilibrium
        self.relaxed_env = (equilibrium_environment(self.env)
                            if self.env is not None
                            and d.policies.relaxed_solvation == 'equilibrium'
                            else self.env)
        self.relaxed_spec = (self.spec if self.relaxed_env is self.env
                             else chain.chain_spec(d, self.relaxed_env))
        self.frozen = None   # the relaxed chain whose conventions R0 froze
        # the adaptive partition once selected at R0 (or read back from
        # vert): every later chain of this run takes it as it is
        self.partition = None
        self.first = {}      # {stage: (manifold, evaluation[, mol])}
        self.mol0 = None
        # the root a named singlet transition picked (`s_key`)
        self._picked = None
        self.t_key = ('triplet', d.triplet - 1)
        self.states = (tuple(('singlet', i) for i in range(d.n_states))
                       + tuple(('triplet', j) for j in range(d.n_states)))
        #: The spins every evaluation must solve (`walked_spins`, set by
        #: `run_tadf` from its stages); None: every spin.
        self.required_spins = None

    @property
    def s_key(self):
        """The (spin, root) key of the run's singlet: the declared index, or,
        for a singlet named by its transition, the root the vertical's loops
        picked in S0's charges (`picked_singlet`), read back from the vert
        record by a relaunch; the declared index before the vertical."""
        named = self.declaration.singlet_transition is not None
        if named and self._picked is None and self.store.has('vert'):
            self._picked, = (key_of(name)[1] for name in
                             self.read('vert')['absorption_eV']
                             if key_of(name)[0] == 'singlet')
        return ('singlet', self.declaration.singlet - 1
                if self._picked is None else self._picked)

    def picked_singlet(self, root):
        """Take the zero-based `root` a named transition picked as the run's
        singlet: every later stage, label and property is that root's."""
        self._picked = int(root)

    @property
    def couplings(self):
        """The derivative couplings of the rates: each followed state with
        the root above it."""
        return following(*self.s_key), following(*self.t_key)

    # ---------------------------------------------------- span and stamps
    @functools.cached_property
    def span(self):
        """The span every SCF of the run is solved in (`chain.span_choice`),
        counted at the input geometry."""
        return chain.span_choice(self.declaration, self.mol_in)

    @functools.cached_property
    def stamp(self):
        """The run's `Stamps`, in its span."""
        return Stamps(self.declaration, self.mol_in, self.span)

    @functools.cached_property
    def factory(self):
        """The run's mean-field factory: its numerics, in its span,
        warm-started where the declaration says."""
        return self.mean_field_factory(self.declaration.numerics,
                                       warm_start=self.warm_start)

    @functools.cached_property
    def loop(self):
        """(make_field, make_state, loop_kw) of scheme B (module docstring):
        the continuum as the loop's medium (`chain.reaction_field`), the
        GW-BSE state models on the declared chain (`chain.DeclaredChain`),
        their mean field configured from the declaration and converged by
        each model in its charges, warm-started where the declaration says,
        and the loop's tolerances the declaration's Numerics; every loop logs
        each cycle."""
        d = self.declaration
        make_state = self.loop_states({'singlet': d.singlet - 1,
                                       'triplet': d.triplet - 1})
        # one log line per loop cycle (cycle, G, max|dq|, |dG|), so a loop
        # that stalls shows in the run's log within its first cycles
        return chain.reaction_field(d), make_state, {'numerics': d.numerics,
                                                     'log': log}

    @functools.cached_property
    def qp_carried(self):
        """The run's one quasiparticle set over its scheme-B surfaces
        (`chain.CarriedQPSet`), kept in the store as 's0_qp_set' and read
        back by a relaunch."""
        name = 's0_qp_set'

        def save(record):
            self.write(name, record)
        if self.reusable(name):
            return chain.CarriedQPSet.from_record(self.read(name), self.mol_in,
                                                  save=save)
        return chain.CarriedQPSet(save=save)

    def loop_states(self, roots, absorbed=None, scf_numerics=None):
        """`state_specific.gwbse_states` of scheme B (`loop`) with the
        zero-based `roots` of each spin; absorbed: {kind: orbital groups}
        the first model of that kind takes in. Every model's SCF keeps the
        run's count of orbitals (`span`): scheme B declares no cut, but pyscf
        drops the near-null overlap directions inside each SCF, and a count
        taken anew at each geometry changes along a walk where an eigenvalue
        crosses its threshold; the run counts that cut once, at its input
        geometry (`chain.span_choice`). scf_numerics: the mean fields'
        Numerics in place of the run's, their warm start then the models' own
        and not the run's."""
        d = self.declaration
        warm_start = self.warm_start
        if scf_numerics is not None and warm_start is not None:
            warm_start = WarmStart()
        make_scf = chain.mean_field_factory(
            d.reference, scf_numerics or d.numerics, self.max_memory,
            self.histories, finish=d.policies.scf_finish, warm_start=warm_start,
            span=((self.span['n_kept'], self.span['cut'])
                  + ((self.span['by'],) if 'by' in self.span else ())),
            converge=False)
        return state_specific.gwbse_states(
            make_scf, d.numerics, d.kernel == 'bse-tda', roots=roots,
            build_chain=chain.DeclaredChain(d, self.qp_carried),
            lr=d.scheme_b_lr,
            absorbed=absorbed, ground=d.ground,
            transitions=({} if d.singlet_transition is None
                         else {'singlet': d.singlet_transition}))

    def loop_surface(self, kind, mol, where, absorbed=(), checkpoint=None,
                     start_charges=None, scf_numerics=None):
        """The scheme-B surface of `kind` ('S0', 'singlet', 'triplet') whose
        first evaluation is at `mol`: G_eq, or for an excited state of a
        non-equilibrium scheme G_neq(X | S0), or in the one-shot scheme G of
        it, in the charges of the reference (module docstring); `where`
        names it in the log; absorbed: the orbital groups its first chain
        takes in (`vert_absorbed`); checkpoint: the path of the loop of its
        first evaluation, so a force taken directly on it resumes after a
        stop (`SolvatedSurface`, A loop checkpoint): the stamped path of
        `loop_checkpoints('force')('<kind>.eq_state')`, whose files the
        caller removes with `drop_loop_checkpoints('force')` once it holds
        the result; start_charges: the charges its first loop starts from,
        with the cavity sites they were found on ({'q', 'site_keys'},
        `kept_start`), None for S0's; scf_numerics: as
        `loop_states` takes it, a surface whose forces depend on none taken
        before it on another."""
        make_field, make_state, loop_kw = self.loop
        if absorbed or scf_numerics is not None:
            make_state = self.loop_states({'singlet': self.declaration.singlet - 1,
                                           'triplet': self.declaration.triplet - 1},
                                          {kind: absorbed} if absorbed else None,
                                          scf_numerics)
        noneq = self.declaration.scheme_b_noneq and kind != 'S0'
        one_shot = self.declaration.one_shot and (
            kind != 'S0' or self.declaration.ground == 'rpa')
        return SolvatedSurface(mol, make_field,
                               make_state(kind),
                               label=f'{kind} {self.declaration.environment}'
                                     f' ({where})',
                               make_ground=make_state('reference' if one_shot
                                                      else 'S0'), noneq=noneq,
                               one_shot=one_shot,
                               final_grad_max=resolved_conv(None)['opt_grad_max'],
                               checkpoint=checkpoint,
                               rebuild=lambda: self.loop_surface(
                                   kind, mol, where, absorbed,
                                   start_charges=start_charges,
                                   scf_numerics=scf_numerics),
                               **({} if start_charges is None else
                                  {'start_charges': start_charges['q'],
                                   'start_keys': start_charges['site_keys']}),
                               **loop_kw)

    def kept_start(self, stage):
        """{'start', 'q', 'site_keys'}: the charges the vertical's
        equilibrium loop of the state of `stage` ('s1', 't1') ended in at R0
        and the start that led there, where that is another solution than S0's
        charges lead to (the vert record's `start_charges`); the state's walk
        starts from them. None where the vertical found none, where the store
        holds no vert record of this declaration (one written before the
        charges were kept has none), for a walk of G_neq(X | S0), whose loop
        is another one, and for a walk that does not come from R0 (a far
        start, a restart, a T1 walk from such an S1 walk's minimum): the
        charges belong to R0's cavity."""
        d, p = self.declaration, self.declaration.policies
        far = (p.far_start is not None if stage == 's1'
               else p.t1_start == 'far')
        if (not d.scheme_b or d.scheme_b_noneq or far
                or getattr(p.restart_from, 'stage', None) == stage):
            return None
        if stage == 't1' and p.t1_start == 's1':
            built = (self.held('s1') or {}).get('chain_reference') or {}
            if built.get('built_at', 'R0') != 'R0':
                return None
        vert = self.held('vert') or {}
        return (vert.get('start_charges') or {}).get(
            label(self.s_key if stage == 's1' else self.t_key))

    def vert_absorbed(self, key, mol):
        """The orbital groups the vertical's loops of state `key` rebuilt its
        surface with at R0 (the vert record's `loop_refreezes`), merged where
        they overlap, for a walk whose first geometry is R0 (`mol`): a walk
        that starts there takes them in at once instead of finding the
        mixing again; () elsewhere, or with no such record."""
        if not self.store.has('vert') or not np.array_equal(
                np.asarray(mol.atom_coords()),
                np.asarray(self.mol0.atom_coords())):
            return ()
        loops = (self.read('vert').get('loop_refreezes') or {}).get(
            label(key), {})
        groups = [set(int(p) for p in g) for events in loops.values()
                  for e in events if e.get('refrozen') for g in e['absorbed']]
        merged = []
        for g in groups:
            for m in [m for m in merged if m & g]:
                merged.remove(m)
                g |= m
            merged.append(g)
        return tuple(tuple(sorted(g)) for g in sorted(merged, key=min))

    # ------------------------------------------------------------ helpers
    @property
    def fast_response(self):
        """`fast_response` of the run's declaration."""
        return fast_response(self.declaration)

    def ground_surface(self, mol, factory=None):
        """E_0's surface of the declaration at `mol`, the one the s0 walk
        relaxes: the declared ground state (`chain_spec`), so that R0 is the
        minimum of the E_0 the excited stages add Omega to. E_KS is the run's
        mean field on its own Numerics; a ground row with a chain (dRPA:
        E_HF + E_c^dRPA) on the part of the declaration's Numerics it reads,
        its grid resolved as the excited surfaces' ground half resolves it.
        factory: the mean fields' (the run's by default; the numerical
        Hessian's on `hessian_numerics`)."""
        d = self.declaration
        row = chain.ground_row(d)
        if row.cls is MeanFieldSurface:
            return MeanFieldSurface(mol, self.factory, environment=self.env,
                                    numerics=d.numerics)
        return surface_of(self.spec, None, mol, factory or self.factory)

    def mean_field_factory(self, numerics, warm_start=None, span=None):
        """`chain.mean_field_factory` of this run on `numerics` (the run's
        own, or one derived from it), with its finish, in `span` (n_kept,
        cut, by: `isdf_jk.span_confined`), by default the run's own."""
        d = self.declaration
        if span is None:
            span = ((self.span['n_kept'], self.span['cut'])
                    + ((self.span['by'],) if 'by' in self.span else ()))
        return chain.mean_field_factory(
            d.reference, numerics, self.max_memory, self.histories,
            finish=d.policies.scf_finish, warm_start=warm_start, span=span)

    def stamp_hash(self, name):
        """One string naming what record `name` of this run is computed on."""
        return record_hash(self.store.resolved(self.stamp(name)))

    def write(self, name, record):
        """`record` under `name`, with the run's solvent scheme in it (every
        record names the scheme it was computed in). The run's
        quasiparticle set is kept first once its first chain has settled it
        (`chain.CarriedQPSet.settle`), so a relaunch past this record reads
        it."""
        if 'qp_carried' in self.__dict__:
            self.qp_carried.settle()
        record = dict(record, solvent_scheme=self.declaration.solvent_scheme)
        self.store.write(name, record, self.stamp(name))

    def flag(self, stage, **flags):
        """Merge `flags` into the `numerical_flags` of the stored record of
        `stage`."""
        held = dict(self.read(stage).get('numerical_flags') or {})
        held.update(flags)
        self.store.update(stage, self.stamp(stage), numerical_flags=held)

    def unconverged_scfs(self, since=0):
        """How many of the mean fields built from `histories[since]` on
        stopped short of convergence (their last SCF run)."""
        return sum(1 for h in self.histories[since:]
                   if getattr(h, 'not_converged', False)
                   or (h.runs and h.runs[-1].get('converged') is False))

    def floor_scfs(self, since=0):
        """The loop SCFs of the mean fields built from `histories[since]` on
        that were accepted at the floor of their orbital gradient
        (`scf_convergence.GradientFloorStop`): how many, and the largest |g|
        among them; None where there were none."""
        floors = [run['grad_floor'] for h in self.histories[since:]
                  for run in h.runs if run.get('grad_floor') is not None]
        if not floors:
            return None
        return {'scfs': len(floors), 'max_grad_norm': float(max(floors))}

    def isdf_exchange_checks(self, since=0):
        """The exchange guard over the ISDF-K mean fields built from
        `histories[since]` on: how many it checked, the largest |dE_x| (Ha)
        and the largest near-null overlap population; None where it checked
        none (`isdf_exchange_guard`)."""
        checks = [h.isdf_exchange for h in self.histories[since:]
                  if getattr(h, 'isdf_exchange', None)]
        if not checks:
            return None
        return {'scfs': len(checks),
                'max_abs_dE_x': max(abs(c['dE_x']) for c in checks),
                'max_null_population': max(c['null_population']
                                           for c in checks),
                'seconds': sum(c['seconds'] for c in checks),
                'df_on': sorted({c.get('df_on', 'serial') for c in checks})}

    def read(self, name):
        return self.store.read(name, self.stamp(name))

    def reusable(self, name):
        return self.store.reusable(name, self.stamp(name))

    def held(self, name):
        """The record `name` where the store holds it under this declaration,
        else None: for what a record adds to a stage that runs without it, so
        one of another declaration is left out (and named in the log), where
        `read` refuses the run."""
        if not self.store.has(name):
            return None
        try:
            return self.read(name)
        except StoreRefused:
            log(f'{self.store.path(name)} is another declaration\'s: left out')
            return None

    def loop_checkpoints(self, prefix):
        """checkpoint_of(loop) -> the path of the checkpoint of `loop`
        ('<kind>.<loop>', `state_specific.vertical`) among the loops of a
        stage (module docstring, Loop checkpoints): '<prefix>_loop_<kind>_
        <loop>' in the store, under the stamp of the stage `prefix` names
        ('vert', 'point', 's1_vert', 'force'), which '<prefix>_loops' holds.
        That record from another declaration refuses (`Store.read`); loop
        files found without it are set aside, never resumed."""
        held = f'{prefix}_loops'
        if self.store.has(held):
            self.read(held)
        else:
            stray = [n for n in self.store.names()
                     if n.startswith(f'{prefix}_loop_')]
            if stray:
                under = (f'unstamped/{prefix}-'
                         f'{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}')
                self.store.set_aside(stray, under)
                log(f'{prefix}: loop checkpoints with no {held} record set '
                    f'aside in {under}')
            self.write(held, {'prefix': prefix})

        def checkpoint_of(loop):
            return str(self.store.path(
                f'{prefix}_loop_{loop.replace(".", "_")}'))
        return checkpoint_of

    def loop_start(self, prefix, q):
        """The charges `q` a loop of `loop_checkpoints(prefix)` starts from,
        as the first launch had them ('<prefix>_loop_start'): a loop's
        checkpoint is resumed from the start it was written for alone, and a
        relaunch solves the surface once more, which returns `q` only within
        the loop's tolerance."""
        name = f'{prefix}_loop_start'
        if not self.store.has(name):
            self.write(name, {'q': np.array(q, float)})
        return np.array(self.read(name)['q'], float)

    def drop_loop_checkpoints(self, prefix):
        """Remove the loop checkpoints of `loop_checkpoints(prefix)` once
        the stage's record holds what they were for."""
        names = [n for n in self.store.names()
                 if n.startswith(f'{prefix}_loop_') or n == f'{prefix}_loops.json'
                 or n.startswith(f'{prefix}_loops.')]
        self.store.drop(names)

    def molecule_at(self, coords):
        """The run's molecule at `coords` (Bohr), one geometry on every
        rank."""
        return lockstep_geometry(molecule_at(self.mol_in, coords))

    def refuse_early(self, stages=None):
        """Every refusal that would otherwise arrive hours into the run,
        before the first SCF: a mean-field grid no table validates at the
        basis, a factor grid no table validates (`grid_record`), and, where
        the run takes the hess stage (`stages`, None: every stage), a
        finite-difference Hessian grid no table validates or that sits below
        ISDF_HESSIAN_MIN_GRID: a run without it builds no Hessian. The
        analytic Hessian stands on the run's own mean field, whose grid
        takes the same floor.
        Returns the factors' grid record."""
        d, mol = self.declaration, self.mol_in
        if d.numerics.scf.route == 'isdf':
            resolve_isdf_grid(d.numerics.scf.grid_level, mol.basis,
                              elements_of(mol),
                              auxbasis=chain.factor_auxbasis(mol))
        hessians = stages is None or {'hess', *EXCITED_HESSIANS} & set(stages)
        differentiated = {'numerical': d.hessian_numerics,
                          'analytic': d.numerics}.get(d.policies.hessian)
        if hessians and differentiated is not None and \
                differentiated.scf.route == 'isdf':
            counts, _ = resolve_isdf_grid(
                differentiated.scf.grid_level, mol.basis,
                elements_of(mol), auxbasis=chain.factor_auxbasis(mol))
            shells = shell_tuple(counts)
            require_hessian_counts(mol.basis,
                                   {el: shells for el in
                                    elements_of(mol)})
        return grid_record(self.spec, mol)

    def manifold_states(self, *keys):
        """The reported roots of both spins, plus `keys` and the roots above
        them."""
        out = list(self.states)
        for spin, root in keys:
            for k in following(spin, root):
                if k not in out:
                    out.append(k)
        return tuple(out)

    def reference(self, gradients=(), couplings=(), relaxed=True,
                  elements=None):
        """The chain at R0 and one evaluation there, which freezes the
        conventions every later evaluation reads: the relaxed states'
        declaration, or with relaxed=False the vertical one (they are one
        declaration in the gas phase)."""
        spec = self.relaxed_spec if relaxed else self.spec
        mol0 = self.mol0
        mf0 = reference_mean_field(mol0, self.factory, spec.environment,
                                   self.declaration.numerics)
        excited = self.excited_at(spec, mol0, mf0, self.selected_partition())
        man = StateManifold(excited, states=self.manifold_states(
            self.s_key, self.t_key), required_spins=self.required_spins)
        ev = man.evaluate(mol0, mf0, gradients=gradients, couplings=couplings,
                          elements=elements)
        self.partition = man.driven.resolved.qp_partition
        if spec is self.relaxed_spec:
            # the whole surface: a composed one keeps its ground-state half
            # (E_0^dRPA), which a walk rebuilt from it must carry
            self.frozen = man.chain
        return man, ev

    def excited_at(self, spec, mol, mf, partition=None):
        """The excited surface of `spec` with its reference at `mol` on the
        mean field `mf` there, on `partition` (R0's adaptive partition,
        `selected_partition`), or selecting its own where None. A partition
        selected on the vertical declaration whose candidates the relaxed
        one does not share (another spectrum in another reaction field) is
        not carried, and that declaration selects its own."""
        excitation = Excitation('singlet', root=self.declaration.singlet,
                                kernel=self.declaration.kernel)
        try:
            return surface_of(with_partition(spec, partition), excitation,
                              mol, self.factory, mf=mf)
        except ValueError as exc:
            if partition is None or 'belongs to its candidates' not in str(exc):
                raise
            log(f'the adaptive partition does not carry to this declaration '
                f'({exc}); it selects its own')
            return surface_of(spec, excitation, mol, self.factory, mf=mf)

    def started_at(self, mol, record='s1_start_chain'):
        """The manifold of the relaxed chain built AT the far start `mol`,
        which is its own reference: the relaxed declaration on its own mean
        field there, the window, the adaptive selection and every convention
        resolved at `mol` by one evaluation there, nothing taken from R0's
        chain. The chain's record is kept in `record`: 's1_start_chain' for
        the S1 walk's start, from which a later launch's T1 rebuild starts;
        't1_start_chain' for the T1 walk's own."""
        spec = self.relaxed_spec
        mf = reference_mean_field(mol, self.factory, spec.environment,
                                  self.declaration.numerics)
        # the whole surface: the manifold drives its excited half itself
        # (`StateManifold`); handing it that half alone dropped a composed
        # surface's ground state, and the walk followed Omega for E_0 + Omega
        man = self.manifold(self.s_key, self.t_key,
                            chain=self.excited_at(spec, mol, mf))
        man.evaluate(mol, mf)
        self.write(record, {
            'start_bohr': np.array(mol.atom_coords(), float),
            'surface': surface_record(man.chain)})
        return man

    def start_chain(self, mol):
        """The chain the far start built at `mol` (`started_at`), rebuilt
        from 's1_start_chain' (one SCF at the start, nothing derived again),
        or built there again where the record is missing or of another
        start."""
        if self.store.has('s1_start_chain'):
            held = self.read('s1_start_chain')
            if np.array_equal(held['start_bohr'], mol.atom_coords()):
                log(f'the S1 start\'s chain is rebuilt from '
                    f'{self.store.path("s1_start_chain")}')
                out = self.restored(held['surface'])
                if (self.declaration.ground == 'dft'
                        or getattr(type(out), 'DRIVEN_HALF', None) is not None):
                    return out
                # a record of the excited half alone, which far starts kept
                # before they handed the manifold the whole surface: it has
                # no E_0^dRPA, so the chain is built at the start again
                log('WARNING s1_start_chain holds the excited half without '
                    'its dRPA ground state; the S1 start\'s chain is built '
                    'there again')
                return self.started_at(mol).chain
        log('WARNING s1_start_chain is missing or of another start; the S1 '
            'start\'s chain is built there again')
        return self.started_at(mol).chain

    def selected_partition(self):
        """The adaptive partition this run selected at R0, in this launch or
        an earlier one (the vert record), or None."""
        if self.partition is None and self.store.has('vert'):
            stored = self.read('vert').get('qp_partition')
            if stored is not None:
                self.partition = AdaptivePartition.from_record(stored)
        return self.partition

    def posteriori(self, man, ev, key):
        """The adaptive set's check at a walk's minimum for the walked `key`,
        or None for another set."""
        chain_ = man.driven
        if chain_.resolved.qp_partition is None:
            return None
        return chain_.selection.posteriori_check(ev.mol, ev.mf, ev.spectrum, (key,))

    def soc_elements(self, s_key, t_key):
        """The `StateManifold.evaluate(elements=)` of a geometry whose
        properties read the spin-orbit derivatives of <S|H_SO|T> and
        <S|H_SO|T+1> (`geometry_properties`): their complete derivative's
        amplitude responses on the Tamm-Dancoff kernel, None on the full BSE
        (whose properties keep the two-path model, flagged)."""
        d = self.declaration
        if d.kernel != 'bse-tda':
            return None
        return element_requests(declared_operator(d.numerics),
                                soc_pairs(s_key, t_key))

    def minimum_requests(self, s_key, t_key):
        """(couplings, elements, all) of the evaluation at a walk's minimum:
        under policies.properties 'all' the couplings to the next singlet
        and triplet and the spin-orbit elements (`soc_elements`); under
        'energies' none, and the record keeps the energies, oscillator
        strengths and dipoles alone (`geometry_properties`)."""
        if self.declaration.policies.properties != 'all':
            return (), None, False
        return ((following(*s_key), following(*t_key)),
                self.soc_elements(s_key, t_key), True)

    def manifold(self, *keys, chain=None):
        """A fresh manifold over the reported roots and `keys`, its own
        root-following history, on `chain`'s conventions: by default the
        frozen relaxed chain's, R0's."""
        if chain is None:
            if self.frozen is None:
                self.reference()
            chain = self.frozen
        return StateManifold(chain, states=self.manifold_states(*keys),
                             required_spins=self.required_spins)

    def rebuilt_at(self, mol, qp_floor=None):
        """R0's relaxed chain with its conventions rebuilt at `mol`, the
        adaptive partition selected again there out of R0's candidates,
        grow-only from R0's explicit set and `qp_floor` (the explicit set of
        the surface the S1 walk ended on). R0 is not evaluated for it."""
        chain_ = self.frozen
        if chain_ is None:
            spec = self.relaxed_spec
            mf0 = reference_mean_field(self.mol0, self.factory,
                                       spec.environment,
                                       self.declaration.numerics)
            chain_ = self.excited_at(spec, self.mol0, mf0,
                                     self.selected_partition())
        if qp_floor is None:
            return chain_.refreeze(mol)
        return chain_.refreeze(mol, qp_floor=qp_floor)

    def rebuilt_for_t1(self, mol, qp_floor):
        """The chain a T1 walk in a later launch than the S1 walk starts on:
        the chain the S1 walk started from rebuilt at the S1 minimum `mol`,
        grow-only from `qp_floor` -- R0's (`rebuilt_at`), or with a far start
        the chain built at the start (`start_chain`)."""
        if self.declaration.policies.far_start is None:
            return self.rebuilt_at(mol, qp_floor)
        return self.start_chain(self.start_molecule()).refreeze(
            mol, qp_floor=qp_floor)

    def start_molecule(self, far=None, name='the far start'):
        """The geometry of the `FarStart` `far` (the S1 walk's by default),
        in the atom order of the input."""
        far = self.declaration.policies.far_start if far is None else far
        start = gto.M(atom=far.atom, basis=self.declaration.system.basis,
                      verbose=0)
        if start.natm != self.mol_in.natm:
            raise StageRefused(f'{name} has {start.natm} atoms, the '
                               f'system {self.mol_in.natm}')
        return self.molecule_at(start.atom_coords())

    def flag_unrelaxed(self, stage, info):
        """Warn about a walk whose last pass did not converge or whose
        refreeze drift stayed above REFREEZE_TOL_MEV, and name it in
        `info['numerical_flags']` (`relaxation_flags`), which the stage
        record carries; the stage goes on where the walk stopped (the policy:
        refuse inputs, warn numerics)."""
        flags = relaxation_flags(stage, info)
        info['numerical_flags'] = dict(info.get('numerical_flags') or {},
                                       **flags)
        return flags

    def walk(self, surface, mol, stage=None, hess_init=None, resume=None,
             nudge=None):
        """(minimum, info, the root the walk followed there, the surface the
        last walk ran on), refrozen at the minimum (`refreeze_pass`); a
        refused refreeze comes back as its record, `refreeze` 'refused',
        which `relaxation_flags` flags.

        Every accepted step is stored as '<stage>_progress', and `resume`,
        such a state read back, is where the walk goes on from; geomeTRIC's
        files go to geometric_<stage>/. A walk with no `stage` keeps no
        checkpoint. Under scheme B a state without a surface record starts
        a new walk from its geometry and Hessian, not nudged, on the surface
        handed in (built there, `resumable`), its progress kept under the
        first walk's start; its root is read at the minimum
        (`scheme_b_minimum`) and comes back None. A state written between two
        refreeze passes (`optimize.minimum_state`) is not walked again: the
        loop goes on at its next pass from that minimum. nudge: the start's
        nudge in Bohr, None for the declaration's (a restart from another
        store's record is not nudged, `restart_start`)."""
        d = self.declaration
        p = d.policies
        given = {} if hess_init is None else {'hess_init': hess_init}
        start = np.array(mol.atom_coords(), float)
        nudge, restarted = (p.nudge_bohr if nudge is None else nudge), None
        # a state between two refreeze passes takes the loop up at its next
        # pass, on the surface built at its minimum (`resumed_refreeze`)
        if d.scheme_b and resume is not None and resume.get('surface') is None \
                and not resume.get('rebuild'):
            mol, hessian, restarted = restart_from(resume, self.molecule_at)
            if hessian is not None:
                given['hess_init'] = hessian
            nudge, resume = 0.0, None
        if p.hold_point_group:
            # the group of the start, which the start is symmetrized onto
            given['hold'] = held_point_group(mol)
        if stage is not None and p.engine != 'cartesian':
            workdir = self.store.workdir(f'geometric_{stage}')
            # one geomeTRIC per rank: the others keep their files apart
            given['workdir'] = (str(workdir) if self.store.root_rank
                                else None)

        def checkpoint(state):
            # the run's SCF guess rides with the walk state, so a resumed
            # walk's next SCF starts from the density this one's would
            # the trajectory first: a step whose progress a kill cut off is
            # taken again on the resume, and recorded once
            self.append_trajectory(stage, state)
            self.write(f'{stage}_progress', {'start_bohr': start, 'state': dict(
                state, scf_warm_start=warm_start_record(self.warm_start))})
        # the view carries the evaluation's own root-following entries
        before = len(protocol_member(surface, 'follow_log') or [])
        mol_opt, info = relax(surface, mol, engine=p.engine,
                              verbose=self.store.root_rank,
                              refreeze=int(p.refreeze),
                              nudge=nudge,
                              checkpoint=None if stage is None
                              else checkpoint, resume=resume, **given)
        final = info.pop('final_surface', surface)
        if restarted is not None:
            info['restarted_from'] = restarted
        # one root-following entry per forward pass the first walk ran: one
        # fewer than its evaluations when the first point was handed over
        log_ = protocol_member(surface, 'follow_log') or []
        info['first_point_replayed'] = (len(log_) - before
                                        == len(info.get('history') or []) - 1)
        # the root is the last walk's, followed on its own surface at the
        # minimum it returned, not at a step it rejected after
        root = None if d.scheme_b else followed_root(final, mol_opt)
        entry = None if d.scheme_b else followed_entry(final, mol_opt)
        if entry is not None:
            # which state the walk ended on, by its overlaps and its character
            log(f'{stage or "walk"}: followed root {int(entry["index"])} at the '
                f'minimum: {tracking_text(entry)}; character '
                f'{character_text(entry) or "not recorded"}')
        return lockstep_geometry(mol_opt), info, root, final

    def progress(self, stage, start):
        """The walk state '<stage>_progress' holds for a walk from `start` on
        this declaration, or None (`walks.walk_progress`)."""
        name = f'{stage}_progress'
        return walk_progress(self.store, name, self.stamp(name), start)

    def restored(self, record):
        """The relaxed states' surface rebuilt from its record
        (`surface_from_record`): one SCF at its reference geometry, every
        frozen convention read back. A record older than the records that
        keep whether the set is an admitted one takes the declaration's
        (`adopt_admitted`): an admitted set where the run declares one."""
        return surface_from_record(
            record, self.mol_in, self.factory,
            environment=self.relaxed_spec.environment,
            admitted=self.declaration.qp_states.kind == 'admitted')

    def scheme_b_restored(self, stage, record, at, where, energy=None):
        """The scheme-B surface of `stage` built at `at` with `record` (a
        surface record a checkpoint kept, `SolvatedSurface.to_record`) taken
        in: the walk goes on on the conventions it froze. energy: the
        recorded one at `at`, which a record of an excited state on the
        dRPA ground state without its ground chain (written before it was
        kept) is compared with first (`compare_resumed`)."""
        def restored():
            return self.loop_surface(stage_kind(stage), at, where).restore(record)
        if (energy is not None and stage_kind(stage) != 'S0'
                and self.declaration.ground == 'rpa'
                and record.get('ground_half') is None):
            self.compare_resumed(stage, restored, at, float(energy))
        return restored()

    def compare_resumed(self, stage, restored, at, energy):
        """The energy at `at` of one more surface of the record a walk
        resumes from (`restored`; the walk's own is not evaluated here)
        against the recorded `energy`: logged, and a difference above
        RESUMED_ENERGY_TOL, or an evaluation that fails, warned about and
        flagged 'resumed_energy_moved'; the walk goes on either way. The
        run's SCF guess is left as it was."""
        guess = warm_start_record(self.warm_start)
        try:
            moved = agreed(lambda: restored().total_energy(at),
                           events=RESUME_FAILURES) - energy
            found = f'gives {moved:+.2e} Ha against'
        except RESUME_FAILURES as exc:
            moved = float('nan')
            found = f'does not evaluate ({type(exc).__name__}: {exc}) for'
        restore_warm_start(self.warm_start, guess)
        if guess is None and self.warm_start is not None:
            self.warm_start.dm = None
        # its mean fields hold whole fits, in reference cycles
        gc.collect()
        text = (f'{stage}: the restored surface {found} the energy recorded '
                f'at the geometry it resumes at (bar {RESUMED_ENERGY_TOL:.0e}'
                '); its record was written without the dRPA ground chain')
        log(text)
        if not abs(moved) <= RESUMED_ENERGY_TOL:
            flag('resumed_energy_moved', text, RuntimeWarning, stacklevel=4)

    def refused_without_record(self, stage, what):
        """A scheme-B `what` of `stage` that keeps no surface record (written
        before scheme-B surfaces kept one): refused, since a surface built
        where it resumes freezes its conventions there and the walk would go
        on on another surface; with the launch's `fresh_conventions` opt-in
        warned about, flagged 'walk_resumed_on_fresh_conventions' and
        allowed."""
        text = (f'{stage}: the {what} keeps no surface record, so a surface '
                f'built where it resumes would freeze its conventions there '
                f'(another surface than the walk stood on)')
        if not self.fresh_conventions:
            raise StageRefused(
                text + '; relaunch with --fresh-conventions-on-resume to go on '
                'on conventions frozen afresh (recorded and flagged), or set '
                'the stage aside to walk it again')
        flag('walk_resumed_on_fresh_conventions',
             text + '; going on on conventions frozen afresh there, as the '
             'launch asked (--fresh-conventions-on-resume)', RuntimeWarning,
             stacklevel=3)

    def append_trajectory(self, stage, state):
        """Append the accepted step `state` to '<stage>_trajectory', the
        walk's every accepted geometry keyed by its `geometry_hash`
        (`walks.trajectory_entry`), across refreeze passes and relaunches:
        a hash a warning names can be turned back into coordinates, and a
        restart can start from any recorded step (`--restart-from
        <record>@<hash>`)."""
        name = f'{stage}_trajectory'
        steps = (list(self.read(name)['steps']) if self.store.has(name)
                 else [])
        coords = np.asarray(state['coords'], float).reshape(-1, 3)
        npass = int(state.get('pass', 0))
        # a step taken again on a resume (its progress cut off) is recorded
        # once: the same pass and evaluation count
        done = len(state.get('history') or [])
        if any((e['pass'], e['evaluations']) == (npass, done) for e in steps):
            return
        entry = trajectory_entry(
            state, geometry_hash(self.molecule_at(coords)),
            sum(e['pass'] == npass for e in steps))
        self.write(name, {'steps': steps + [entry]})

    def restart_start(self, stage):
        """(molecule, optimizer Hessian or None, restarted_from) of a walk of
        `stage` restarted from another store's progress record
        (`Policies.restart_from`, `walks.restart_from`): its last accepted
        geometry and Hessian, or the recorded step its geometry hash names
        (`walks.trajectory_step`), the record named in `restarted_from`; None
        where the declaration restarts no walk of `stage`."""
        r = self.declaration.policies.restart_from
        if r is None or r.stage != stage:
            return None
        _, state, digest = read_restart(r.path, r.geometry_hash)
        mol, hessian, restarted = restart_from(state, self.molecule_at)
        # where it comes from, stated in the walk's record: the source
        # store, its commit, the stage and the step it restarts after
        source = {k: v for k, v in restart_provenance(r.path).items()
                  if k != 'atoms'}
        # the step restarted from (its pass and accepted steps) over the
        # record's latest, where '<record>@<hash>' names an earlier one
        restarted = dict(source, **restarted, sha256=digest,
                         **({} if r.geometry_hash is None else
                            {'geometry_hash': state['geometry_hash']}))
        where = ('last accepted geometry' if r.geometry_hash is None else
                 f'recorded geometry {state["geometry_hash"][:12]}')
        log(f'{stage}: restarting from {r.path} (sha256 {digest[:12]}): its '
            f'{where} after {restarted["accepted_steps"]} steps'
            + (', on its optimizer Hessian' if hessian is not None else '')
            + ', not nudged, on a surface built there')
        return mol, hessian, restarted

    def resumable(self, stage, start):
        """(surface, state) of a walk '<stage>_progress' resumes from
        `start`, the surface rebuilt from the state's record; None. The
        run's SCF guess is put back to the one the walk state kept."""
        state = self.progress(stage, start)
        if state is not None:
            restore_warm_start(self.warm_start, state.get('scf_warm_start'))
        if state is not None and state['surface'] is not None and \
                self.declaration.scheme_b:
            # a state between two passes holds the surface of the pass before,
            # which the refreeze pass rebuilds at its minimum, as in one launch
            at = self.molecule_at(np.asarray(state['coords'], float))
            log(f'{stage}: resuming the walk in pass {state["pass"]} after '
                f'{len(state["history"])} evaluations '
                f'({self.store.path(stage + "_progress")}), on the surface it '
                f'stood on'
                + (', its refreeze pass from the minimum'
                   if state.get('rebuild') else ''))
            return self.scheme_b_restored(stage, state['surface'], at,
                                          'resume', state['energy']), state
        if state is not None and state['surface'] is None and \
                self.declaration.scheme_b:
            at = self.molecule_at(np.asarray(state['coords'], float))
            if not state.get('rebuild'):
                self.refused_without_record(stage, 'walk checkpoint')
            if state.get('rebuild'):
                log(f'{stage}: refreeze pass {state["pass"]} from the stored '
                    f'minimum of the pass before '
                    f'({self.store.path(stage + "_progress")})')
            else:
                log(f'{stage}: a new walk from the last accepted geometry of '
                    f'pass {state["pass"]} after {len(state["history"])} '
                    f'evaluations ({self.store.path(stage + "_progress")}), '
                    f'on a surface built there')
            return self.loop_surface(stage_kind(stage), at, 'restart'), state
        if state is None or state['surface'] is None:
            return None
        log(f'{stage}: resuming the walk in pass {state["pass"]} after '
            f'{len(state["history"])} evaluations '
            f'({self.store.path(stage + "_progress")})')
        return self.restored(state['surface']), state

    def write_walked(self, stage, mol, info, root, final):
        """'<stage>_walked': the converged walk, its record, the root it
        followed and the surface it ended on, before anything else is done
        at its minimum, so a relaunch resumes there (`walked`)."""
        self.write(f'{stage}_walked', {
            'coords_bohr': np.array(mol.atom_coords(), float),
            'info': {k: v for k, v in info.items() if k != 'final_surface'},
            'root': None if root is None else int(root),
            'surface': surface_record(final)})

    def walked(self, stage):
        """(minimum, info, root, surface) of '<stage>_walked', the surface
        rebuilt from its record; None where there is none."""
        name = f'{stage}_walked'
        if not self.store.has(name):
            return None
        held = self.read(name)
        if held['surface'] is not None and self.declaration.scheme_b:
            mol = self.molecule_at(held['coords_bohr'])
            log(f'{stage}: the walk is stored ({self.store.path(name)}); '
                f'resuming at its minimum on the surface it ended on')
            return (mol, held['info'], held['root'],
                    self.scheme_b_restored(stage, held['surface'], mol,
                                           'minimum',
                                           held['info'].get('energy')))
        if held['surface'] is None and self.declaration.scheme_b:
            self.refused_without_record(stage, 'stored walk')
            mol = self.molecule_at(held['coords_bohr'])
            log(f'{stage}: the walk is stored ({self.store.path(name)}); '
                f'resuming at its minimum on a surface built there')
            return (mol, held['info'], held['root'],
                    self.loop_surface(stage_kind(stage), mol, 'minimum'))
        if held['surface'] is None:
            return None
        log(f'{stage}: the walk is stored ({self.store.path(name)}); resuming '
            f'at its minimum')
        return (self.molecule_at(held['coords_bohr']), held['info'],
                held['root'], self.restored(held['surface']))

    def saddle_checked(self, stage, mol, info, root, final, t0, relaxed=None):
        """(minimum, info, root, surface, record) after the saddle check:
        the state's Hessian at the walk's minimum on the surface it ended
        on, and a saddle left along its negative mode and walked again
        (`escape_saddle`). A check that does not end on a minimum (a second
        saddle, an escape walk that did not converge) is warned about and
        flagged ('saddle_check' in the escape walk's `numerical_flags`), and
        the stage goes on where the escape walk stopped; an asymmetric
        Hessian is flagged ('hessian_asymmetric') on whichever walk the stage
        keeps; a walk that did not
        relax is not checked (its 6N forces would test a point with a
        residual force). Without the policy (`Policies.saddle_check`, for s0
        `s0_saddle_check`) the walk's own, and no record. relaxed: the escape
        walk, called as `walk` is and returning what it returns (s0's:
        `ground_escape`); None for `walk`."""
        p = self.declaration.policies
        if not (p.s0_saddle_check if stage == 's0' else p.saddle_check):
            return mol, info, root, final, None
        name = stage.upper()
        flags = info.get('numerical_flags') or {}
        if (flags.get('walk_not_converged')
                or flags.get('walk_budget_exhausted_descending')
                or flags.get('tda_minimum_single_point')):
            log(f'{stage}: no saddle check, the walk did not relax')
            return mol, info, root, final, {
                'status': 'not run: the walk did not relax'}
        log(f'{stage}: {name} Hessian at its minimum, {6 * mol.natm} forces')
        walked_ = {}

        escape = f'{stage}_escape'

        def walk(surface, start):
            stored = (ground_walked(self, escape, surface) if stage == 's0'
                      else None)
            if stored is not None:
                moved, again, followed, last = stored
                walked_.update(root=followed, final=last)
                return moved, dict(again, final_surface=last)
            held = self.resumable(escape, start)
            if held is not None:
                surface = held[0]
            moved, again, followed, last = (relaxed or self.walk)(
                surface, start, escape,
                resume=None if held is None else held[1])
            walked_.update(root=followed, final=last)
            if stage == 's0' and again.get('converged'):
                # before its Hessian, whose forces belong to this geometry
                self.write_walked(escape, moved, again, followed, last)
            log(f'{stage}: {name} Hessian at the new minimum')
            return moved, dict(again, final_surface=last)

        begun = (self.read(f'{escape}_progress')['start_bohr']
                 if stage == 's0' and self.store.has(f'{escape}_progress')
                 else None)
        moved, again, record, flags = checked_minimum(
            final, mol, walk, stage, verbose=self.store.root_rank,
            cache_dir=self.store.workdir(f'hess_{stage}'),
            **({} if begun is None else {'begun': begun}))
        first = record['first']
        log(f'{stage}: {name} lowest internal curvature '
            f'{first["lowest_curvature"]:.3e} Ha/Bohr^2 (saddle below '
            f'{first["tolerance"]:.1e}): {record["status"]}', t0)
        if again is None:
            info = dict(info, numerical_flags=dict(
                info.get('numerical_flags') or {}, **flags))
            return mol, info, root, final, record
        again.pop('final_surface', None)
        record['saddle_walk'] = walk_fields(info)
        log(f'{stage}: left the saddle along {record["direction"]:+d} x its '
            f'mode, {record["step_bohr"]} Bohr; the new minimum lies '
            f'{record.get("energy_drop", float("nan")) * HARTREE_TO_MEV:.2f}'
            f' meV below it')
        # the policy: refuse inputs, warn numerics
        again['numerical_flags'] = flags
        # the surface of the new minimum, which its Hessian stage stands on
        # (S0's Hessian builds its own, and its escape walk is stored above)
        if stage != 's0' and start_evaluated(again):
            self.write_walked(f'{stage}_escape', moved, again, walked_['root'],
                              walked_['final'])
        return moved, again, walked_['root'], walked_['final'], record

    def analytic_df_hessian(self):
        """pyscf's analytic Hessian of the density-fitted twin at R0, on rank
        0, broadcast. Its parts are kept in the run's `ANALYTIC_HESSIAN_PARTS`
        as they finish, and a relaunch computes only the missing ones
        (`df_hessian_checkpoint`). The twin's numerics are the run's, derived: J and K
        fitted, its orbital gradient converged to the run's threshold or
        HESSIAN_SCF_GRAD_TOL, whichever is tighter; the run's own where they
        already are that (a density-fitted run at or above the ceiling)."""
        d = self.declaration
        # without the ISDF-K mean field's own fit, which a fitted twin has not
        scf = {'route': 'df', 'grid_level': None, 'test_set': None,
               'pivot_points': None, 'pivot_points_per_atom': None,
               'conv_tol_grad': min(d.numerics.scf.conv_tol_grad,
                                    HESSIAN_SCF_GRAD_TOL)}
        twin = (d.numerics
                if all(getattr(d.numerics.scf, k) == v for k, v in scf.items())
                else d.numerics.derive(
                    'the analytic Hessian of a density-fitted twin at R0',
                    scf=scf))

        def build():
            factory = self.mean_field_factory(twin)
            mf = chain.solvated(self.env, factory, twin)(self.mol0)
            from src.environments.pcm_derivatives import require_pyscf_pcm_hessian_fits
            require_pyscf_pcm_hessian_fits(mf)
            return checkpointed_hessian(
                mf, self.store.workdir(ANALYTIC_HESSIAN_PARTS),
                self.stamp_hash('hess'))
        comm, root = current_comm(), is_root()
        with distributed(None):
            hess = build() if root else None
        return broadcast(hess, comm)

    def external_hessian(self):
        """(Hessian (3N, 3N), info) of the declared external file at R0
        (module docstring): refused where its content is no longer the
        declared one, or its geometry is not R0's."""
        external = self.declaration.policies.external_hessian
        path = pathlib.Path(external.path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != external.sha256:
            raise StageRefused(f'{path} is not the file declared (sha256 '
                               f'{digest[:12]}, declared '
                               f'{external.sha256[:12]})')
        held = read_orca_hessian(str(path), self.mol0,
                                 source=f'external file {path.name}')
        offset = float(np.abs(held.mol.atom_coords()
                              - self.mol0.atom_coords()).max())
        if offset > EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR:
            raise StageRefused(
                f'{path} is the Hessian of another geometry: an atom lies '
                f'{offset:.2e} Bohr from R0 (bar '
                f'{EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR:.0e}); compute it at '
                f'R0, {self.store.path("s0.xyz")}')
        return (np.asarray(held.hessian, float),
                {'file': str(path), 'sha256': digest,
                 'max_offset_bohr': offset})

    def accept(self, stage):
        """With the DF acceptance check, the check of `stage`'s geometry
        (`df_check.check_stage`), run once on rank 0, its output kept as
        'isdf_df_check_<stage>' and its verdict written into the stage's
        record as `isdf_df_check`. A record that already holds one of the
        states it names (`df_check.checks_the_record`) is not checked
        again."""
        if not self.declaration.policies.df_check or \
                not self.store.has(stage):
            return
        record = self.read(stage)
        if record.get('isdf_df_check') is not None:
            if df_check.checks_the_record(record):
                return
            log(f'{stage}: its ISDF-vs-DF check is of another state than '
                f'the record names, and is made again')
        t0 = time.time()
        comm = current_comm()
        crash = None
        if is_root():
            with distributed(None):
                try:
                    result = df_check.check_stage(self, stage)
                    check = dict(result, output=f'isdf_df_check_{stage}')
                except Exception as exc:
                    # a check that failed returns its verdict; an exception is
                    # a defect or the machine, and every rank raises it below
                    result = check = None
                    crash = f'{type(exc).__name__}: {exc}'
        else:
            result = check = None
        result, check, crash = broadcast((result, check, crash), comm)
        if crash is not None:
            raise AcceptanceCheckCrashed(
                f'{stage}: the ISDF-vs-DF acceptance check stopped with {crash}; '
                f'it is not a verdict, nothing was recorded, and a relaunch '
                f'runs it again')
        if result is not None:
            self.write(f'isdf_df_check_{stage}', result)
        self.store.update(stage, self.stamp(stage), isdf_df_check=check)
        log(f'{stage}: ISDF-vs-DF acceptance {check["verdict"]}'
            + (f' ({check["reason"]})' if check.get('reason') else ''), t0)


def with_partition(spec, partition):
    """`spec` whose chain takes the frozen `partition` instead of
    selecting."""
    if partition is None:
        return spec
    return replace(spec, options=dict(spec.options, qp_partition=partition))


def stage_kind(stage):
    """The state a walked stage ('s0', 's1', 't1', 's1_escape', ...)
    relaxes: 'S0', 'singlet' or 'triplet'."""
    head = stage.split('_')[0]
    return 'S0' if head == 's0' else 'singlet' if head == 's1' else 'triplet'


def loop_flags(surface, mol):
    """{flag: [messages]} the scheme-B `surface` logged at the nuclei of
    `mol` (`SolvatedSurface.flags`): the loops', the state models' and the
    forces' numerical events there."""
    x = mol.atom_coords().tolist()
    out = {}
    for entry in surface.flags:
        if entry['coords'] == x:
            for name in entry['flags']:
                out.setdefault(name, [])
            for name, text in zip(entry['flags'], entry['messages']):
                out[name].append(text)
    return out


def free_energies(props, anchors, e0):
    """`props` with the scheme-B energies (module docstring): each root at
    the anchor of its spin, or at the one anchor, plus its splitting from it
    in the property field; omega against `e0`; the evaluation's own e0 and
    omega kept as field_e0 and field_omega. anchors: {label: G (Ha)}."""
    field_omega = dict(props['omega'])
    by_spin = {name[0]: name for name in anchors}
    energy = {}
    for name, w in field_omega.items():
        anchor = by_spin.get(name[0], next(iter(anchors)))
        energy[name] = float(anchors[anchor] + w - field_omega[anchor])
    return dict(props, e0=float(e0), energy=energy,
                omega={k: v - float(e0) for k, v in energy.items()},
                field_e0=props['e0'], field_omega=field_omega)


def merged_flags(*parts):
    """{flag: [what it says]} of several such maps, the lists joined."""
    out = {}
    for part in parts:
        for name, what in (part or {}).items():
            out.setdefault(name, []).extend(
                what if isinstance(what, list) else [what])
    return out


def flagged_loops(where, flags):
    """[{flag: [f'{where} {loop} loop']}, ...] of {loop: the names of its
    flags}, one map a loop and name for `merged_flags`, so that a flag of
    several loops names each of them."""
    return [{name: [f'{where} {loop} loop']}
            for loop, names in flags.items() for name in names]


# ------------------------------------------------------------ properties
def soc_pairs(s_key, t_key):
    """The two spin-orbit elements whose derivatives a geometry's
    properties hold: <S|H_SO|T> and <S|H_SO|T+1> (the T2 channel's)."""
    return ((s_key, t_key), (s_key, following(*t_key)[1]))


def geometry_properties(ev, s_key, t_key, n_states, derivatives=True,
                        spin_orbit=True, *, numerics):
    """Everything a rate needs at one geometry, off ONE evaluation: the
    energies of every reported root, the oscillator strengths and transition
    dipoles, the spin-orbit table, d(S0, S), d(S, S+1), d(T, T+1) and the
    derivative of <S|H_SO|T> and of <S|H_SO|T+1> (the T2 channel's,
    'soc_dv_up_cart'), with the couplings' `scf_flags` (empty when clean).

    The derivatives are complete ('soc_dv_model' 'complete',
    `spin_vibronic.complete_derivatives`) where the evaluation folded their
    amplitude responses (`Run.soc_elements`, the Tamm-Dancoff kernel), their
    four parts in 'soc_dv_parts' / 'soc_dv_up_parts' and the operator
    difference's steps in 'soc_dv_numerics'; the paths through S+1 and T+1
    (T for the T2 channel) stay in 'soc_dv_paths' / 'soc_dv_up_paths' as a
    breakdown. On the full BSE they are the two-path sums ('two-path'),
    warned about and flagged 'herzberg_teller_two_path'.

    derivatives=False (an evaluation with no adjoint, the continuation's):
    the energies, oscillator strengths, spin-orbit table and |V(S, T)|, and
    None for every derivative (d_ground, nac, soc_dv_cart, soc_dv_paths).
    spin_orbit=False (policies.properties 'energies', and R0 without
    policies.vert_derivatives, whose table no rate reads): the energies,
    oscillator strengths and dipoles, and None for the spin-orbit table, the
    Condon element and every derivative; derivatives must be False then.
    numerics: the run's `Numerics`, whose properties section names the
    spin-orbit operator (`spin_orbit.declared_operator`); the record names
    it ('soc_term'; a record without it holds the exact SOMF's table, the
    pass before the declaration existed).
    n_states: the roots of each spin in the tables, widened to the root above
    `s_key` and `t_key` where one lies higher (a singlet named by its
    transition, a walk that ends on another root): a rate reads both rows."""
    n_states = max(n_states, s_key[1] + 2, t_key[1] + 2)
    if spin_orbit is False and derivatives:
        raise ValueError('the derivative couplings read the spin-orbit pass')
    nocc = occupied_count(ev.mf)
    # a triplet block left out as unstable (`StateManifold(required_spins=)`):
    # the singlet's energies and dipoles, None for everything with a triplet
    unstable = {spin: (f'not evaluated: the {spin} Casida block is unstable '
                       f'here (a reference instability of the full BSE); no '
                       f'{spin} energies, no singlet-triplet gap and no '
                       f'spin-orbit couplings at this geometry ({why})')
                for spin, why in getattr(ev, 'unstable', {}).items()}
    singlet, triplet = ev.spectrum['singlet'], ev.spectrum.get('triplet')
    f_osc, dipole = oscillator_strengths(ev.mf, ev.mol, nocc, *singlet)
    soc = (spin_orbit_couplings(ev.mf, ev.mol, nocc, singlet, triplet,
                                nroots=n_states, numerics=numerics)
           if spin_orbit and triplet is not None else None)
    keys = list(ev.energy)
    common = {'coords_bohr': ev.mol.atom_coords(), 'e0': ev.e0,
              'energy': {label(k): float(ev.energy[k]) for k in keys},
              'omega': {label(k): float(ev.omega[k]) for k in keys},
              'root': {label(k): int(ev.root[k]) for k in keys},
              'emitter': label(s_key), 'reservoir': label(t_key),
              'f_osc': f_osc[:n_states], 'dipole': dipole[:n_states],
              'socme': None if soc is None else soc['socme'],
              'soc_term': None if soc is None else declared_operator(numerics),
              **({'unstable_spins': unstable} if unstable else {})}
    if soc is None:
        return dict(common, d_ground=None, nac=None, soc_v0=None,
                    soc_v0_vector=None, soc_dv_cart=None, soc_dv_paths=None,
                    soc_dv_up_cart=None, soc_dv_up_paths=None, scf_flags=[],
                    **NO_SOC_DV)
    if not derivatives:
        v0, v0_vector = condon_element(ev, soc['h_mo'], s_key, t_key)
        return dict(common, d_ground=None, nac=None, soc_v0=v0,
                    soc_v0_vector=v0_vector, soc_dv_cart=None,
                    soc_dv_paths=None, soc_dv_up_cart=None,
                    soc_dv_up_paths=None, scf_flags=[], **NO_SOC_DV)
    s_next, t_next = following(*s_key)[1], following(*t_key)[1]
    d01, diags = analytic_ground_coupling(None, s_key, evaluation=ev)
    # the couplings' mean-field flags (above scf_force_tol, warned about and
    # carried on), copied into the record
    scf = merge_scf_flags([], diags.get('scf_flags'))
    nac = {}
    for m, k in ((s_key, s_next), (t_key, t_next)):
        # one property among many: a pair below COUPLING_GAP_MIN is NaN and
        # flagged, and the record carries on (a rate refuses it there)
        nac[f'{label(m)}-{label(k)}'], diags = analytic_coupling(
            None, m, k, evaluation=ev, below_gap='undefined')
        merge_scf_flags(scf, diags.get('scf_flags'))
    pairs = soc_pairs(s_key, t_key)
    labels = getattr(ev, 'element_response', {})
    complete = (complete_derivatives(ev, pairs, numerics)
                if any(k[0] == 'soc_element' for k in labels) else None)
    if complete is None:
        flag('herzberg_teller_two_path',
             f'the spin-orbit derivatives at {label(s_key)} are the two-path '
             f'sums (through {label(s_next)} and {label(t_next)}): the '
             f'complete derivative is the Tamm-Dancoff element\'s, and this '
             f'evaluation folded none (full BSE); its Herzberg-Teller terms '
             f'are truncated', RuntimeWarning)
    kw = ({} if complete is None else
          {'direct': 'complete', 'numerics': numerics, 'complete': complete})
    sv = spin_vibronic_coupling(ev, soc['h_mo'], s_key, t_key,
                                singlet_paths=(s_next,),
                                triplet_paths=(t_next,),
                                below_gap='undefined', **kw)
    merge_scf_flags(scf, sv.get('scf_flags'))
    # the crossing with the triplet above, <S|H_SO|T+1>, through S+1 and T
    # (couplings already in the evaluation): the T2 channel's derivative
    up = spin_vibronic_coupling(ev, soc['h_mo'], s_key, t_next,
                                singlet_paths=(s_next,),
                                triplet_paths=(t_key,),
                                below_gap='undefined', **kw)
    merge_scf_flags(scf, up.get('scf_flags'))
    dv_fields = (dict(NO_SOC_DV, soc_dv_model='two-path') if complete is None else
                 {'soc_dv_model': 'complete', 'soc_dv_parts': sv['parts'],
                  'soc_dv_up_parts': up['parts'],
                  'soc_dv_numerics': {
                      'operator': sv['operator_numerics'],
                      'response': {f'{label(p[0])}-{label(p[1])}':
                                   {f'{side}{eta}': info for (side, eta), info
                                    in complete[p]['response'].items()}
                                   for p in pairs}}})
    return dict(common, d_ground=d01, nac=nac, soc_v0=sv['v0'],
                soc_v0_vector=sv['v0_vector'], soc_dv_cart=sv['dv_cart'],
                soc_dv_paths=sv['paths'], soc_dv_up_cart=up['dv_cart'],
                soc_dv_up_paths=up['paths'], scf_flags=scf, **dv_fields)


#: The derivative-model fields of `geometry_properties` where it holds no
#: complete derivative.
NO_SOC_DV = {'soc_dv_model': None, 'soc_dv_parts': None,
             'soc_dv_up_parts': None, 'soc_dv_numerics': None}


def report_symmetry(labels):
    """One log line per spin: the vert record's root irreps at R0 in the
    solver's order (`characters.spectrum_symmetry`), where R0 has a point
    group."""
    if labels is None:
        log('vert: R0 has no point-group symmetry; no root irreps recorded')
        return
    for spin in ('singlet', 'triplet'):
        if spin in labels:
            log(f'vert {spin} irreps in {labels["group"]}: ' + ', '.join(
                f'{r["irrep"]}' + ('' if r['purity'] >= PURITY_FLOOR else
                                   f'({r["purity"]:.2f})')
                for r in labels[spin]))


def report_properties(where, props):
    """The block a log reader wants at one geometry."""
    log(f'{where}: E_0 {props["e0"]:.9f} Ha')
    for name in sorted(props['omega']):
        log(f'    {name}  Omega '
            f'{props["omega"][name] * HARTREE_TO_EV:8.4f} eV  '
            f'E {props["energy"][name]:.9f} Ha  root {props["root"][name]}')
    log('    f ' + ' '.join(f'{x:.4f}' for x in props['f_osc']))
    for spin, why in (props.get('unstable_spins') or {}).items():
        log(f'    {spin}: {why}')
    if props['socme'] is None:
        log('    no spin-orbit table and no coupling (properties energies)')
        return
    soc = np.abs(np.asarray(props['socme'])) * HARTREE_TO_CM
    for i, row in enumerate(soc):
        log(f'    |<{"S0" if i == 0 else f"S{i}"}|H_SO|T_j>| / cm^-1 '
            + ' '.join(f'{x:9.4f}' for x in row))
    if props['soc_dv_cart'] is None:
        log(f'    |V({props["emitter"]},{props["reservoir"]})| '
            f'{props["soc_v0"] * HARTREE_TO_CM:.4f} cm^-1; no derivative '
            f'couplings (the continuation has no adjoint)')
        return
    log(f'    |V({props["emitter"]},{props["reservoir"]})| '
        f'{props["soc_v0"] * HARTREE_TO_CM:.4f} cm^-1, max |dV/dR| '
        f'{np.abs(props["soc_dv_cart"]).max() * HARTREE_TO_CM:.4f} '
        f'cm^-1/Bohr; max |d_0S| {np.abs(props["d_ground"]).max():.3e}; '
        + ', '.join(f'max |d {k}| {np.abs(v).max():.3e}'
                    for k, v in props['nac'].items()))
    for name, parts_key, total_key in (
            ('<S|H_SO|T>', 'soc_dv_parts', 'soc_dv_cart'),
            ('<S|H_SO|T+1>', 'soc_dv_up_parts', 'soc_dv_up_cart')):
        parts = props.get(parts_key)
        if not parts:
            continue
        held = {p: np.asarray(v, float) for p, v in parts.items()}
        residual = np.abs(sum(held.values())
                          - np.asarray(props[total_key], float)).max()
        log(f'    d{name}/dR ({props["soc_dv_model"]}), max |part| cm^-1/Bohr; '
            f'|sum of parts - total| {residual * HARTREE_TO_CM:.1e}')
        steps = (props.get('soc_dv_numerics') or {}).get('operator') or {}
        for p, v in held.items():
            term = steps.get(p[len('operator_'):]) if p.startswith('operator_') else None
            log(f'      {p:22s} {np.abs(v).max() * HARTREE_TO_CM:.6f}'
                + ('' if term is None else
                   f'  ({term["term"]}, Richardson {term["richardson_steps_bohr"]} Bohr, '
                   f'floor {term["floor_relative"]} of itself)'))


def surface_fields(manifold, mol, span):
    """The quasiparticle treatment of the surface a walk ended on: its
    bookkeeping and, for an adaptive set, the partition its refreeze
    selected; the run's `span` and the factors' residuals there."""
    partition = manifold.driven.resolved.qp_partition
    return {'qp_bookkeeping': qp_bookkeeping(manifold.chain, mol),
            'qp_partition': (None if partition is None
                             else partition.as_record()),
            **chain.span_fields(manifold, mol, span),
            # atoms whose covariant ISDF frame turns fast at this anchor
            'frame_turning': frame_turning_record(mol)}


# ---------------------------------------------------------------- stages
def ground_minimum(run):
    """s0: the ground-state minimum R0 of the declared ground state (E_KS of
    the mean field, or E_HF + E_c^dRPA: `Run.ground_surface`; under scheme B
    G_eq(S0) of the loop); sets `run.mol0`. Returns the record."""
    d = run.declaration
    if run.reusable('s0'):
        record = run.read('s0')
        run.mol0 = run.molecule_at(record['coords_bohr'])
        log(f's0 stored: {run.store.path("s0")}')
        return record
    t0 = time.time()
    if d.policies.r0 == 'input':
        return input_minimum(run, t0)
    # where the walk starts: the input geometry, or another store's record
    # (`restart_start`: its geometry and Hessian, a surface built there)
    restart = run.restart_start('s0')
    start = run.mol_in if restart is None else restart[0]
    where = ('R0' if restart is None else
             f'the restart record (sha256 {restart[2]["sha256"][:12]})')
    # its own progress, kept after every accepted step ('s0_progress'):
    # a relaunch resumes there (`Run.resumable`; a gas surface keeps no
    # record and is anchored again at the walk's start, below)
    # with the saddle check on, the converged walk is stored first
    # ('s0_walked'), and a relaunch goes on at the check
    walked = run.walked('s0') if d.scheme_b else None
    held = None if walked is not None else run.resumable('s0', start)
    state = run.progress('s0', start) if held is None else held[1]
    resume = state
    if walked is not None:
        surface = walked[3]
    elif held is not None:
        surface = held[0]
    elif d.scheme_b:
        surface = run.loop_surface('S0', start, where)
    else:
        surface = run.ground_surface(start)
        if state is not None:
            # the surface froze its fit's frames and pivots at the walk's
            # first SCF, at its start: evaluated there once, a rebuilt one
            # is that surface again before the walk goes on from the state
            restore_warm_start(run.warm_start, state.get('scf_warm_start'))
            surface.total_energy(start)
    if walked is None and state is not None:
        walked = ground_walked(run, 's0', surface)
    if walked is None:
        log(f's0: relaxing the ground state from {where}, {start.natm} atoms, '
            f'nao {start.nao_nr()}, E_0 {d.ground} on {d.reference}/'
            f'{start.basis} {d.mean_field_fit}, {d.environment} '
            f'({d.solvent_scheme})'
            + ('' if resume is None else
               f', resuming after {len(resume["history"])} evaluations'))
        mol, info = ground_walk(
            run, 's0', surface, start, resume,
            None if restart is None or resume is not None else restart[1])
        if restart is not None and resume is None:
            info['restarted_from'] = restart[2]
        final = info.get('final_surface', surface)
        if d.scheme_b:
            # the loops' and the state model's events at R0
            info['numerical_flags'] = merged_flags(
                info.get('numerical_flags'), loop_flags(final, mol))
        require_start_evaluated(info, where)
        # a walk that did not converge is flagged; R0 is where it stopped
        run.flag_unrelaxed('s0', info)
        if d.policies.s0_saddle_check:
            run.write_walked('s0', mol, info, None, final)
    else:
        mol, info, _, final = walked
    restarted_from = info.get('restarted_from')
    mol, info, _, final, saddle = run.saddle_checked(
        's0', mol, info, None, final, t0, functools.partial(ground_escape, run))
    require_start_evaluated(info, 'the start of its walk off the saddle')
    if saddle is not None and d.scheme_b:
        # an escape walk's record names its own events alone
        info = dict(info, numerical_flags=dict(
            loop_flags(final, mol), **(info.get('numerical_flags') or {})))
    run.mol0 = lockstep_geometry(mol)
    record = {'coords_bohr': run.mol0.atom_coords(),
              'e0_walk': info.get('energy'), 'seconds': time.time() - t0,
              **walk_fields(info), 'scf_fit': scf_fit_record(d.numerics),
              **({} if restarted_from is None else
                 {'restarted_from': restarted_from}),
              **({} if saddle is None else {'saddle_check': saddle})}
    if run.span.get('cut') is not None and not d.scheme_b:
        # the span at R0: its counts and the gap at the cut, which the force
        # of a span cut at every geometry divides by (`span_response_force`)
        at_r0 = final.mean_field(run.mol0)[1]
        record['span'] = dict(getattr(at_r0, 'span', None) or {})
    run.write('s0', record)
    run.store.write_xyz('s0.xyz', run.mol0,
                        f'S0 minimum {d.reference}/{run.mol0.basis} '
                        f'{d.environment}')
    log(f's0: E {shown(info.get("energy"), ".9f")} Ha, {info.get("cycles")} cycles, '
        f'residual {shown(info.get("opt_grad_max"), ".2e")}', t0)
    return run.read('s0')


def require_start_evaluated(info, where):
    """Refuse the s0 stage where the walk whose record is `info` did not
    evaluate its start, `where` (`start_evaluated`): no walk was made."""
    if not start_evaluated(info):
        raise StageRefused(
            f's0: the ground state did not evaluate at {where} '
            f'({info.get("status")}), so no walk was made from there and '
            f'there is no R0. None is stored; a relaunch makes that walk '
            f'again')


def ground_walked(run, stage, surface):
    """`Run.walked` of a ground-state walk ('s0', 's0_escape'): in the gas
    phase, where its record keeps no surface, on `surface`, the walk's own,
    built and anchored again by the caller."""
    if run.declaration.scheme_b:
        return run.walked(stage)
    name = f'{stage}_walked'
    if not run.store.has(name):
        return None
    log(f'{stage}: the walk is stored ({run.store.path(name)}); resuming at '
        f'its minimum')
    held = run.read(name)
    return run.molecule_at(held['coords_bohr']), held['info'], None, surface


def ground_walk(run, stage, surface, start, resume=None, hess_init=None):
    """(mol, info) of a ground-state walk on `surface` from `start`, not
    nudged ('s0', or its saddle check's 's0_escape'), every accepted step kept
    as '<stage>_progress', which `resume`, such a state, goes on from."""
    start_bohr = np.array(start.atom_coords(), float)

    def checkpoint(state):
        run.append_trajectory(stage, state)
        run.write(f'{stage}_progress', {'start_bohr': start_bohr, 'state': dict(
            state, scf_warm_start=warm_start_record(run.warm_start))})
    return relax(surface, start, engine=run.declaration.policies.engine,
                 verbose=run.store.root_rank, checkpoint=checkpoint,
                 resume=resume, nudge=0.0,
                 **({} if hess_init is None else {'hess_init': hess_init}))


def ground_escape(run, surface, start, stage, resume=None):
    """The walk off a ground-state saddle from `start` (`Run.saddle_checked`,
    in `Run.walk`'s shape: no root followed). A gas surface keeps no record in
    its progress: `surface`, the first walk's, goes on from the stored
    state."""
    if resume is None:
        resume = run.progress(stage, start)
    mol, info = ground_walk(run, stage, surface, start, resume)
    return mol, info, None, info.pop('final_surface', surface)


def input_minimum(run, t0):
    """s0 under policies.r0 'input': R0 is the input geometry as it is, with
    no SCF and no walk; the record holds it and says so."""
    d = run.declaration
    run.mol0 = lockstep_geometry(run.mol_in)
    record = {'coords_bohr': run.mol0.atom_coords(), 'r0': 'input',
              'e0_walk': None, 'seconds': time.time() - t0}
    run.write('s0', record)
    run.store.write_xyz('s0.xyz', run.mol0,
                        f'R0 = the input geometry, {d.reference}/'
                        f'{run.mol0.basis} {d.environment}, not relaxed')
    log(f's0: R0 is the input geometry ({run.mol_in.natm} atoms), not '
        f'relaxed', t0)
    return run.read('s0')


def ground_force(run):
    """What `ground_mode_check` judges R0 by: the force at R0 of the energy
    the hess stage's Hessian belongs to, one evaluation, where that energy
    stands in a medium; None in the gas phase, whose Hessian holds it, and
    UNKNOWN for an external file's. Displaced forces make it the force on
    their own grid (`displaced_numerics`), which is not zero where R0 was
    relaxed on another."""
    d = run.declaration
    route = d.policies.hessian
    if d.environment == GAS:
        return None
    if route == 'external':
        return UNKNOWN
    own = chain.ground_row(d).cls is not MeanFieldSurface
    numerics = displaced_numerics(d) if route == 'numerical' else None
    if run.fast_response:
        surface = run.loop_surface('S0', run.mol0, 'hess',
                                   scf_numerics=numerics)
    else:
        factory = (run.factory if numerics is None
                   else run.mean_field_factory(numerics))
        surface = (run.ground_surface(run.mol0, factory)
                   if own and numerics is not None else
                   MeanFieldSurface(run.mol0, factory, environment=run.env,
                                    numerics=numerics or d.numerics))
    return np.asarray(force_surface(surface).total_gradient(run.mol0)[0])


def ground_modes(run):
    """hess: the S0 Hessian at R0 and its normal modes. An imaginary mode at
    R0 is warned about and flagged 'hess_imaginary_at_r0'
    (`vibronic.flag_ground_modes`), and the Hessian kept: a rate built on it
    refuses the mode where its bath is built."""
    d = run.declaration
    if run.reusable('hess'):
        log('hess stored')
        return run.read('hess')
    t0 = time.time()
    route = d.policies.hessian
    info = {}
    on_mean_field = chain.ground_row(d).cls is MeanFieldSurface
    solvent = None
    if run.fast_response:
        # scheme B: the loop the s0 walk relaxed (`Run.loop_surface`), its
        # slow charges held for the modes
        scf_numerics = None if route == 'analytic' else displaced_numerics(d)
        if route == 'numerical':
            flag_unused_hessian_grid(d)
        how = ('the analytic Hessians' if route == 'analytic' else
               f'2 x {6 * run.mol0.natm} displaced forces, {n_ranks()} at a '
               f'time,')
        log(f'hess: {how} of S0 ({d.ground}, {d.solvent_scheme}) at R0, the '
            f'solvent in equilibrium and with its slow charges held')
        solvent = solvent_hessians(
            lambda: run.loop_surface('S0', run.mol0, 'hess',
                                     scf_numerics=scf_numerics), run.mol0,
            route=route, verbose=run.store.root_rank,
            map_fn=functools.partial(mpi_map, comm=current_comm()),
            cache_dir=(run.store.path('hess_forces') if route == 'numerical'
                       else None),
            # the surface's identity names no exchange grid
            identity={'stamp': run.stamp_hash('hess')})
        hess, info = solvent[FAST]
    elif route == 'analytic':
        log(f'hess: the analytic Hessian of E_0 ({d.ground}) at R0')
        hess = surface_hessian(run.ground_surface(run.mol0), run.mol0,
                               info=info, route='analytic')
    elif route == 'numerical' and not on_mean_field:
        # the force of the E_0 R0 minimizes, on the surface the walk took;
        # each displaced force kept as it is computed, read back on restart
        log(f'hess: {6 * run.mol0.natm} displaced forces of E_0 '
            f'({d.ground}) at R0')
        fd = run.mean_field_factory(d.hessian_numerics, warm_start=WarmStart())
        hess = surface_hessian(run.ground_surface(run.mol0, fd), run.mol0,
                               verbose=run.store.root_rank, info=info,
                               cache_dir=run.store.path('hess_forces'))
    elif route == 'numerical':
        # no warm start: a force must not depend on which forces ran before
        # it, or a resumed Hessian would differ from the uninterrupted one
        fd = run.mean_field_factory(d.hessian_numerics)
        # mpi_map is the builtin map outside a distribution
        map_fn = functools.partial(mpi_map, comm=current_comm())
        log(f'hess: {6 * run.mol0.natm} displaced forces on '
            f'{d.hessian_numerics.scf.grid_level}, {n_ranks()} at a time')
        hess = numerical_hessian(run.mol0, chain.solvated(run.env, fd,
                                                          d.hessian_numerics),
                                 map_fn=map_fn, verbose=run.store.root_rank,
                                 info=info,
                                 cache_dir=run.store.path('hess_forces'),
                                 identity={'stamp': run.stamp_hash('hess')})
    elif route == 'external':
        log(f'hess: the external Hessian {d.policies.external_hessian.path}')
        hess, info = run.external_hessian()
        if not on_mean_field:
            flag('hess_ground_mismatch',
                 f'the external Hessian is taken as given at R0, the minimum '
                 f'of E_0 = {d.ground}: its modes are those of the energy the '
                 f'file was computed on, whose force at R0 is not zero',
                 RuntimeWarning)
    else:
        log('hess: the analytic Hessian of a density-fitted twin at R0')
        hess = run.analytic_df_hessian()
    omega, modes, masses, _ = normal_modes(None, run.mol0, hess=hess)
    # one analysis decides and reports: the Eckart modes' count, their
    # curvatures and whether R0 is stationary (`ground_mode_check`), in a
    # solvent on the Hessian of the energy R0 minimizes
    judged = hess if solvent is None else solvent[EQUILIBRIUM][0]
    force = reference_force(solvent)
    saddle = ground_mode_check(
        judged, run.mol0.atom_coords(),
        *normal_modes(None, run.mol0, hess=judged)[:3],
        force=ground_force(run) if force is None else force)
    record = {'hess': np.asarray(hess), 'omega': omega, 'modes': modes,
              'masses': masses, 'route': route,
              'translation': translation_residual(hess), 'info': info,
              'saddle': saddle}
    if solvent is not None:
        record.update(response_fields(solvent))
        if route == 'numerical' and scf_numerics.scf.route != 'df':
            record['displaced_grid'] = scf_numerics.scf.grid_level
    elif d.environment != GAS:
        record['response'] = None if route == 'external' else EQUILIBRIUM
        flag_response(record['response'], 'hess')
    flag_ground_modes(saddle)
    run.write('hess', record)
    # the record holds the Hessian: the parts of an analytic one are spent
    run.store.on_root(lambda: shutil.rmtree(
        run.store.dir / ANALYTIC_HESSIAN_PARTS, ignore_errors=True))
    cm = np.sort(omega) * HARTREE_TO_CM
    log(f'hess: {route}, {len(omega)} modes, lowest '
        f'{cm[:3].round(1).tolist()} cm^-1, {ground_mode_words(saddle)}, '
        f'translation residual {record["translation"]:.2e}', t0)
    return run.read('hess')


def excited_modes(run, stage):
    """hess_s1 or hess_t1: the analytic Hessian of S1 or T1 at its walked
    minimum, on the surface the walk ended on, and its normal modes, in a
    solvent with the slow charges held. An imaginary mode is recorded (the
    Duschinsky block takes one soft mode at its modulus and refuses more), and
    whether the minimum is a saddle, off the equilibrium Hessian."""
    if run.reusable(stage):
        log(f'{stage} stored')
        return run.read(stage)
    walk = EXCITED_HESSIANS[stage]
    if not run.reusable(walk):
        raise StageRefused(f'{stage}: needs the {walk} stage')
    t0 = time.time()
    mol = run.molecule_at(run.read(walk)['props']['coords_bohr'])
    # the walk that ended at the stage's minimum: its first one, or the one
    # that left a saddle
    names = [n for n in (f'{walk}_escape', walk)
             if run.store.has(f'{n}_walked') and np.array_equal(
                 run.read(f'{n}_walked')['coords_bohr'], mol.atom_coords())]
    held = run.walked(names[0]) if names else None
    if held is None:
        raise StageRefused(f'{stage}: the store keeps no surface of the walk '
                           f'that ended at the {walk} minimum')
    surface = held[3]
    info = {}
    log(f'{stage}: the analytic Hessian of {walk.upper()} at its minimum')
    solvent = None
    if run.fast_response:
        solvent = solvent_hessians(lambda: surface, mol, route='analytic')
        hess, info = solvent[FAST]
    else:
        hess = surface_hessian(surface, mol, info=info, route='analytic')
    omega, modes, masses, _ = normal_modes(None, mol, hess=hess)
    judged = hess if solvent is None else solvent[EQUILIBRIUM][0]
    run.write(stage, {
        'hess': hess, 'omega': omega, 'modes': modes, 'masses': masses,
        'coords_bohr': np.asarray(mol.atom_coords(), float),
        'route': 'analytic', 'translation': info['translation'],
        'info': info, 'saddle': saddle_test(judged, mol.atom_coords()),
        **({} if solvent is None else response_fields(solvent))})
    log(f'{stage}: lowest '
        f'{(np.sort(omega) * HARTREE_TO_CM)[:3].round(1).tolist()} cm^-1', t0)
    return run.read(stage)


def vertical(run, walks_next=False):
    """vert: ONE shared evaluation at R0, the vertical spectrum and every
    coupling. With `walks_next` (the S1 walk follows in this launch from R0
    on the vertical declaration) and a zero nudge, the S1 force rides along
    as the walk's first point. Under scheme B `scheme_b_vertical`."""
    d = run.declaration
    if d.scheme_b:
        return scheme_b_vertical(run)
    shared = run.relaxed_spec is run.spec
    # the continuation has no adjoint: energies, oscillator strengths and the
    # spin-orbit table, and no derivative coupling (`geometry_properties`)
    spin_orbit = d.policies.properties == 'all'
    derivatives = (d.numerics.qp.residue_route != CONTINUATION_ROUTE
                   and spin_orbit)
    walks = (shared and walks_next and derivatives
             and d.policies.far_start is None and not run.reusable('s1'))
    # R0's own derivatives, which no rate reads, only where declared
    at_r0 = derivatives and d.policies.vert_derivatives
    # and R0's spin-orbit table, which no rate reads either: under the same
    # declaration
    soc_at_r0 = spin_orbit and d.policies.vert_derivatives
    want_force = walks and d.handover
    if run.reusable('vert') and not want_force:
        run.accept('vert')
        log('vert stored')
        return run.read('vert')
    t0 = time.time()
    man, ev = run.reference(gradients=(run.s_key,) if want_force else (),
                            couplings=run.couplings if at_r0 else (),
                            relaxed=shared,
                            elements=(run.soc_elements(run.s_key, run.t_key)
                                      if at_r0 else None))
    if walks:
        run.first['s1'] = (man, ev)
    if run.store.has('vert'):
        log('vert stored; R0 evaluated again for the S1 walk\'s first point',
            t0)
        return run.read('vert')
    props = geometry_properties(ev, run.s_key, run.t_key, d.n_states,
                                derivatives=at_r0,
                                spin_orbit=soc_at_r0, numerics=d.numerics)
    record = {'props': props, 'seconds': time.time() - t0,
              **withheld_at_r0(derivatives and not at_r0),
              **({'spin_orbit_withheld': R0_SOC_WITHHELD}
                 if spin_orbit and not soc_at_r0 else {}),
              'residues': d.numerics.qp.residue_route,
              'qp_states': man.chain.realization.qp_states,
              'qp_bookkeeping': qp_bookkeeping(man.chain, run.mol0),
              **chain.span_fields(man, run.mol0, run.span),
              'frame_turning': frame_turning_record(run.mol0),
              'qp_partition': (None if run.partition is None
                               else run.partition.as_record()),
              'factor_layout': chain.factor_layout(man),
              'root_symmetry': spectrum_symmetry(ev),
              'root_pairs': leading_pairs(ev),
              'method': GW_BSE, 'kernel': d.kernel, 'solvation': d.solvation}
    run.write('vert', record)
    report_properties('vert (R0)', props)
    report_symmetry(record['root_symmetry'])
    log('vert done', t0)
    run.accept('vert')
    return run.read('vert')


def _followed_roots(r, keys):
    """{'followed_root': {state: {loop: [asked, followed]}}} for the states
    of `keys` whose loops follow a root, {} for none."""
    got = {label(k): r[k[0]].get('followed_root') or {} for k in keys}
    got = {k: v for k, v in got.items() if v}
    return {'followed_root': got} if got else {}


def _start_charges(r, keys, spread):
    """{'start_charges': {state: {'start', 'q', 'site_keys'}}} for the states
    of `keys` whose equilibrium loop at R0 kept another solution than S0's
    charges lead to (`solvation_loop.on_other_solution`), {} for none: what
    the state's walk starts from (`Run.kept_start`)."""
    out = {}
    for k in keys:
        loop = r[k[0]]['loops']['eq_state']
        if sl.on_other_solution(loop, spread):
            out[label(k)] = {'start': loop.start, 'q': np.array(loop.q, float),
                             'site_keys': np.array(r[k[0]]['field'].site_keys())}
    return {'start_charges': out} if out else {}


def scheme_b_vertical(run):
    """vert under scheme B (module docstring): the absorption of the singlet
    and the triplet followed, each on a chain built at R0, and every property
    of ONE evaluation of the singlet's chain in S0's equilibrium charges."""
    d = run.declaration
    if run.reusable('vert'):
        log('vert stored')
        return run.read('vert')
    t0 = time.time()
    make_field, make_state, loop_kw = run.loop
    # every loop resumable after a stop (module docstring, Loop checkpoints)
    kept = run.loop_checkpoints('vert')
    # the triplet's equilibrium loop also starts from the singlet's charges
    # where the Numerics asks for several starts (solvation_loop.vertical_energies)
    r = {'singlet': state_specific.vertical(make_field, make_state, 'singlet',
                                            run.mol0, loop_kw,
                                            checkpoint_of=kept)}
    r['triplet'] = state_specific.vertical(
        make_field, make_state, 'triplet', run.mol0, loop_kw,
        starts={'partner': r['singlet']['loops']['eq_state'].q},
        checkpoint_of=kept)
    if getattr(d, 'singlet_transition', None) is not None:
        # picked at the loops' first evaluation, which stands in S0's
        # equilibrium charges as the properties below do
        picked = [m.picked for m in (r['singlet']['models']['eq_state'],
                                     r['singlet']['models']['neq_state'])
                  if m.picked is not None]
        if not picked:
            raise StageRefused('no loop of the vertical evaluated the singlet '
                               'its transition names: it has no root')
        run.picked_singlet(picked[0])

    # R0's own derivatives, which no rate reads, only where declared
    at_r0 = d.policies.properties == 'all' and d.policies.vert_derivatives

    def evaluated(chain_, mf):
        # the spectrum the record reports, in charges no loop's cycle solved in
        man_ = run.manifold(run.s_key, run.t_key, chain=chain_)
        return man_, man_.evaluate(
            run.mol0, mf,
            couplings=run.couplings if at_r0 else (),
            elements=(run.soc_elements(run.s_key, run.t_key)
                      if at_r0 else None))
    # the ground state's equilibrium loop ended in S0's converged charges;
    # a singlet chain that cannot be read there is rebuilt there once
    # a singlet whose equilibrium loop broke takes its non-equilibrium
    # loop's chain, or no properties (`properties_in_s0_charges`)
    got, props_chain, props_event = \
        state_specific.properties_in_s0_charges(r['singlet'], run.mol0,
                                                evaluated)
    man, ev = (None, None) if got is None else got
    rebuilt = props_chain == state_specific.PROPS_REBUILT
    if rebuilt:
        log("vert: the singlet's surface rebuilt once in S0's equilibrium "
            "charges for its properties (vert_properties_refrozen)")
    elif props_event is not None:
        log(f"vert: the singlet's equilibrium loop broke; its properties: "
            f"{props_chain}")
    refreezes = {label(k): dict(r[k[0]]['refreezes'])
                 for k in (run.s_key, run.t_key)}
    if rebuilt:
        refreezes[label(run.s_key)]['props'] = [props_event]
    e0 = r['singlet']['G']['eq_ground']
    props = None if ev is None else free_energies(
        geometry_properties(ev, run.s_key, run.t_key, d.n_states,
                            derivatives=at_r0, spin_orbit=at_r0,
                            numerics=d.numerics),
        {label(run.s_key): e0 + r['singlet']['absorption'],
         label(run.t_key): e0 + r['triplet']['absorption']}, e0)
    absorption_flags = {label(k): r[k[0]]['flags']
                        for k in (run.s_key, run.t_key)}
    partition = None if man is None else man.driven.resolved.qp_partition
    props_flag = {state_specific.PROPS_REBUILT: 'vert_properties_refrozen',
                  state_specific.PROPS_ON_NEQ_STATE: 'vert_properties_on_neq_chain',
                  state_specific.PROPS_NOT_EVALUATED:
                  'vert_properties_not_evaluated'}.get(props_chain)
    record = {'props': props, 'seconds': time.time() - t0,
              **withheld_at_r0(d.policies.properties == 'all' and not at_r0),
              # R0's spin-orbit table, which no rate reads, under the same
              # declaration as its derivatives
              **({'spin_orbit_withheld': R0_SOC_WITHHELD}
                 if d.policies.properties == 'all' and not at_r0 else {}),
              'solvent_scheme': d.solvent_scheme, 'solvation': d.solvation,
              'absorption_eV': {label(k): r[k[0]]['absorption'] * HARTREE_TO_EV
                                for k in (run.s_key, run.t_key)},
              'absorption_G': {label(k): r[k[0]]['G']
                               for k in (run.s_key, run.t_key)},
              'absorption_flags': absorption_flags,
              # the surfaces a loop rebuilt at R0 (solvation_loop, A surface
              # lost at one geometry), by state and loop
              **({} if not any(refreezes.values()) else
                 {'loop_refreezes': refreezes}),
              # the chain the properties were evaluated on
              # (`state_specific.properties_in_s0_charges`)
              'props_chain': props_chain,
              **({} if props_event is None or rebuilt else
                 {'props_event': props_event}),
              # each loop's [root asked for, root followed at its end]
              # (`state_specific.vertical`), by state
              **_followed_roots(r, (run.s_key, run.t_key)),
              **({} if r['triplet'].get('starts') is None else
                 {'loop_starts': {label(run.t_key):
                                  r['triplet']['starts']['eq_state']}}),
              **_start_charges(r, (run.s_key, run.t_key),
                               d.numerics.solvent.loop_start_spread),
              'qp_states': (None if man is None
                            else man.chain.realization.qp_states),
              'qp_bookkeeping': (None if man is None
                                 else qp_bookkeeping(man.chain, run.mol0)),
              'frame_turning': frame_turning_record(run.mol0),
              'qp_partition': (None if partition is None
                               else partition.as_record()),
              'factor_layout': None if man is None else chain.factor_layout(man),
              'root_symmetry': None if ev is None else spectrum_symmetry(ev),
              'numerical_flags': merged_flags(*(
                  part for where, flags in absorption_flags.items()
                  for part in flagged_loops(where, flags)),
                  *([{props_flag: [f'{label(run.s_key)} properties']}]
                    if props_flag is not None else [])),
              'method': GW_BSE, 'kernel': d.kernel}
    run.write('vert', record)
    run.drop_loop_checkpoints('vert')
    if props is not None:
        report_properties('vert (R0, in S0\'s equilibrium charges)', props)
        report_symmetry(record['root_symmetry'])
    log('vert: absorption ' + ', '.join(
        f'{k} {v:.4f} eV' for k, v in record['absorption_eV'].items()), t0)
    return run.read('vert')


def stored_stage(run, stage):
    """The record of `stage` where the store holds it under this
    declaration, after its acceptance check (`Run.accept`); else None."""
    if not run.reusable(stage):
        return None
    run.accept(stage)
    log(f'{stage} stored')
    record = run.read(stage)
    if 'start_charges_from' not in record and not (
            record.get('numerical_flags') or {}).get(
                'tda_minimum_single_point'):
        flag_kept_start_unused(run, stage)
    return record


def resume_point(run, stage, start, progress=True):
    """(walked, held) of `stage`: its stored converged walk (`Run.walked`)
    or, failing that and with `progress`, the walk state to resume from
    `start` (`Run.resumable`). Either one drops the evaluation an earlier
    stage handed over: the resumed walk does not start from it."""
    walked = run.walked(stage)
    held = None
    if walked is None and progress:
        held = run.resumable(stage, start)
    if walked is not None or held is not None:
        run.first.pop(stage, None)
    return walked, held


def start_evaluated(info):
    """Whether the walk whose record is `info` evaluated its start; a record
    that keeps no history counts as one that did."""
    return bool(info.get('converged') or info.get('history', True))


def walked_minimum(run, stage, surface, start, resume, hess_init=None,
                   restart=None):
    """(minimum, info, root, surface) of the walk of `stage` on `surface`
    from `start`, flagged where it did not relax (`Run.flag_unrelaxed`),
    and kept as '<stage>_walked', unless its start did not evaluate
    (`start_evaluated`). restart: `Run.restart_start`'s answer: a
    walk not resumed from its own progress starts on its Hessian, not
    nudged, and names the record in `restarted_from`."""
    nudge = None
    if restart is not None and resume is None:
        hess_init, nudge = (restart[1] if restart[1] is not None
                            else hess_init), 0.0
    # the nudge only where a restart sets it: every other walk is called
    # as before
    mol, info, root, final = run.walk(surface, start, stage,
                                      hess_init=hess_init, resume=resume,
                                      **({} if nudge is None else
                                         {'nudge': nudge}))
    if restart is not None and resume is None:
        info['restarted_from'] = restart[2]
    run.flag_unrelaxed(stage, info)
    if start_evaluated(info):
        run.write_walked(stage, mol, info, root, final)
    return mol, info, root, final


#: What an evaluation compared at a resume may fail with
#: (`Run.compare_resumed`).
RESUME_FAILURES = NUMERICAL_FAILURES + (UnrepresentedOrbitals,)

#: The refusals of a surface's frozen conventions at a point it cannot
#: read: what a walk that did not relax may leave at the point it stopped.
END_POINT_REFUSALS = (ConventionsLost, PivotsShort)

#: The flags of a walk that stopped short of its minimum (`relaxation_flags`).
UNRELAXED_FLAGS = ('walk_not_converged', 'walk_budget_exhausted_descending',
                   'refreeze_not_converged')


def walk_unrelaxed(info):
    """Whether the walk whose record is `info` stopped short of its minimum
    (`Run.flag_unrelaxed` named it)."""
    flags = info.get('numerical_flags') or {}
    return any(flags.get(name) is not None for name in UNRELAXED_FLAGS)


def finish_minimum(run, stage, walked, t0, extra):
    """The record of `stage` ('s1', 't1') at the walk's minimum: the
    saddle check, ONE shared evaluation on the surface the last walk ran
    on, every property there, the record written and accepted.
    `extra(info)` adds the stage's own fields. Under scheme B
    `scheme_b_minimum`.

    A walk that did not relax stops where its surface may no longer read
    its own conventions (the refusal that ended it). There an evaluation
    that raises such a refusal (`END_POINT_REFUSALS`) does not end the run:
    the stage stores the point the walk stopped at without its properties
    (`unevaluated_minimum`). After a relaxed walk the refusal raises as
    before.

    A scheme-B walk that started from the charges the vertical kept
    (`Run.kept_start`) is warned about and flagged 'walk_start_non_default',
    the start named in `start_charges_from`; one begun from S0's charges
    where the vertical has kept others since, `flag_kept_start_unused`."""
    if getattr(walked[3], 'kept_start', False):
        extra = on_kept_start(run, stage, extra)
    else:
        flag_kept_start_unused(run, stage)
    try:
        return evaluated_minimum(run, stage, walked, t0, extra)
    except END_POINT_REFUSALS as exc:
        if not walk_unrelaxed(walked[1]):
            raise
        return unevaluated_minimum(run, stage, walked, exc, t0, extra)


class WalkStartNonDefault(RuntimeWarning):
    """A walk that started from the solvent charges its vertical kept, on
    another solution of the loop than S0's charges lead to."""


def walk_start(run, stage):
    """The `Run.loop_surface` keywords of a new walk of `stage`: the charges
    its vertical kept (`Run.kept_start`), {} where it kept none."""
    kept = run.kept_start(stage)
    if kept is None:
        return {}
    log(f'{stage}: the walk starts from the solvent charges the vertical '
        f'kept (start {kept["start"]!r}), a lower solution of the loop than '
        f'S0\'s charges lead to')
    return {'start_charges': kept}


def on_kept_start(run, stage, extra):
    """`extra` of `finish_minimum` with `start_charges_from`, the start of the
    vertical's loop whose charges the walk of `stage` started from; warned
    about and flagged 'walk_start_non_default'."""
    start = (run.kept_start(stage) or {}).get('start')
    flag('walk_start_non_default',
         f'{stage}: the walk started from the solvent charges its vertical '
         f'kept at R0 (start {start!r}), a lower solution of the solvation '
         f'loop than S0\'s charges lead to; the minimum stands on that '
         f'branch', WalkStartNonDefault, stacklevel=3)
    return lambda info: dict(extra(info), start_charges_from=start)


def flag_kept_start_unused(run, stage):
    """Warn about and flag 'walk_start_upper_solution' a walk of `stage` that
    started from S0's charges (it was begun, or finished, before the vertical
    ran) where the vertical in the store kept those of a lower solution
    (`Run.kept_start`)."""
    kept = run.kept_start(stage)
    if kept is None:
        return
    flag('walk_start_upper_solution',
         f'{stage}: the walk started from S0\'s solvent charges, while its '
         f'vertical at R0 holds a lower solution of the solvation loop (start '
         f'{kept["start"]!r}): the minimum may stand on the upper branch. '
         f'Move the records of {stage} out of the store to walk it again from '
         f'the vertical\'s charges', WalkStartNonDefault, stacklevel=3)


def unevaluated_minimum(run, stage, walked, exc, t0, extra):
    """The record of `stage` at the point where a walk that did not relax
    stopped, whose evaluation raised `exc` (`END_POINT_REFUSALS`): the
    geometry, the root followed, the walk's fields and its energy, no
    properties; warned about and flagged 'end_point_not_evaluated' with the
    refusal named. A T1 walk can start from it; the rate table refuses it.
    A relaunch reuses it: drop the record to evaluate there again (the
    walk is kept as '<stage>_walked')."""
    d = run.declaration
    mol, info, root = walked[:3]
    refusal = f'{type(exc).__name__}: {exc}'
    text = (f'{stage}: the walk did not relax, and the evaluation at the '
            f'point it stopped refused ({refusal}); the stage stores that '
            f'point, flagged, with no properties')
    flag('end_point_not_evaluated', text, WalkNotRelaxed, stacklevel=2)
    fields = walk_fields(info)
    fields['numerical_flags'] = merged_flags(
        fields['numerical_flags'], {'end_point_not_evaluated': [refusal]})
    record = {'props': {'coords_bohr': np.array(mol.atom_coords(), float)},
              'end_point': 'not evaluated', 'end_point_refusal': refusal,
              'root_followed': None if root is None else int(root),
              'solvation': d.solvation, 'e_walk': info.get('energy'),
              'seconds': time.time() - t0, 'saddle_check': None,
              **extra(info), 'method': GW_BSE, 'kernel': d.kernel, **fields}
    run.write(stage, record)
    run.store.write_xyz(f'{stage}.xyz', mol, f'{stage.upper()}: where the walk '
                        f'stopped, not evaluated')
    log(text, t0)
    return run.read(stage)


def evaluated_minimum(run, stage, walked, t0, extra):
    """`finish_minimum` at a point the surface can read."""
    d = run.declaration
    if d.scheme_b:
        return scheme_b_minimum(run, stage, walked, t0, extra)
    mol, info, root, final, saddle = run.saddle_checked(stage, *walked, t0)
    singlet = stage == 's1'
    key = ('singlet' if singlet else 'triplet', root)
    s_key, t_key = (key, run.t_key) if singlet else (run.s_key, key)
    man = run.manifold(s_key, t_key, chain=final)
    couplings, elements, full = run.minimum_requests(s_key, t_key)
    # at the S1 minimum the T1 force starts the T1 walk
    ev = man.evaluate(mol, gradients=((run.t_key,) if singlet and d.handover
                                      else ()),
                      couplings=couplings, elements=elements)
    if singlet:
        run.first['t1'] = (man, ev, mol)
    props = geometry_properties(ev, s_key, t_key, d.n_states,
                                derivatives=full, spin_orbit=full,
                                numerics=d.numerics)
    record = {'props': props, 'root_followed': root,
              'solvation': d.solvation,
              'adaptive_posteriori': run.posteriori(man, ev, key),
              'factor_layout': chain.factor_layout(man),
              'e_walk': info.get('energy'), 'seconds': time.time() - t0,
              'saddle_check': saddle, **extra(info),
              'method': GW_BSE, 'kernel': d.kernel,
              **surface_fields(man, mol, run.span), **walk_fields(info)}
    run.write(stage, record)
    run.store.write_xyz(f'{stage}.xyz', mol, f'{label(key)} minimum')
    report_properties(f'{stage} minimum ({label(key)})', props)
    log(f'{stage}: {info.get("cycles")} cycles, residual '
        f'{shown(info.get("opt_grad_max"), ".2e")}'
        + (f', walk E {info.get("energy")} vs evaluation '
           f'{props["energy"][label(key)]}' if singlet else '')
        + f'; {refreeze_summary(record)}', t0)
    if record['numerical_flags']:
        log(f'{stage}: FLAGGED {record["numerical_flags"]}')
    run.accept(stage)
    return run.read(stage)


def equilibrium_minimum_props(props, name, g_walk, vertical_g, emission):
    """`free_energies` of the equilibrium scheme-B minimum with E_0 and the
    excitation energies on the vertical chain's surface, the one that holds
    the ground state there: e0 = G_eq(X) of that chain minus its emission,
    and each omega the energy on the walk's surface less the shift
    `g_walk - vertical_g` between the two surfaces, so omega of the walked
    state is the emission itself. The energies stay on the walk's surface
    (the adiabatic energies and gaps read them); the shift is the minimum's
    walk-against-vertical gap, which the record flags."""
    out = free_energies(props, {name: g_walk}, vertical_g - emission)
    shift = float(g_walk - vertical_g)
    out['omega'] = {k: v - shift for k, v in out['omega'].items()}
    return out


@dataclass(eq=False)
class LoopMinimum:
    """The minimum of a scheme-B walk after its saddle check: the geometry
    `mol`, the walk's `info` and `saddle` record, the surface `final` it ended
    on, evaluated there again (`energy`, Ha), the `kind` and `key` of the state
    and the `root` it follows, and in the charges it stands in the `manifold`
    on its chain and the properties `props` of its one evaluation."""

    mol: object
    info: dict
    saddle: object
    final: object
    energy: float
    kind: str
    key: tuple
    root: int
    manifold: object
    props: dict


def loop_minimum(run, stage, walked, t0):
    """The `LoopMinimum` of `stage`."""
    d = run.declaration
    mol, info, _, final, saddle = run.saddle_checked(stage, *walked, t0)
    kind = stage_kind(stage)
    g_walk = final.total_energy(mol)
    model = final.last['state']
    root = followed_root(model.chain, mol)
    key = (kind, root)
    s_key, t_key = (key, run.t_key) if kind == 'singlet' else (run.s_key, key)
    man = run.manifold(s_key, t_key, chain=model.chain)
    couplings, elements, full = run.minimum_requests(s_key, t_key)
    ev = man.evaluate(mol, model.mf, couplings=couplings, elements=elements)
    props = geometry_properties(ev, s_key, t_key, d.n_states,
                                derivatives=full, spin_orbit=full,
                                numerics=d.numerics)
    return LoopMinimum(mol, info, saddle, final, g_walk, kind, key, root, man,
                       props)


def loop_minimum_record(run, at, props, t0, extra):
    """The fields every scheme-B minimum's record has: `props` as the scheme
    finished them, the root, the walk, the surface's conventions and flags,
    each gradient's loop, and the stage's own `extra(info)`."""
    d, man = run.declaration, at.manifold
    partition = man.driven.resolved.qp_partition
    fields = walk_fields(at.info)
    fields['numerical_flags'] = merged_flags(fields['numerical_flags'],
                                             loop_flags(at.final, at.mol))
    return {'props': props, 'root_followed': at.root,
            'solvation': d.solvation, 'solvent_scheme': d.solvent_scheme,
            'qp_states': man.chain.realization.qp_states,
            'factor_layout': chain.factor_layout(man),
            'e_walk': at.info.get('energy'), 'seconds': time.time() - t0,
            'saddle_check': at.saddle, **extra(at.info),
            'method': GW_BSE, 'kernel': d.kernel,
            'qp_bookkeeping': qp_bookkeeping(man.chain, at.mol),
            'qp_partition': (None if partition is None
                             else partition.as_record()),
            'frame_turning': frame_turning_record(at.mol),
            'restarted_from': at.info.get('restarted_from'),
            # each gradient's loop: full, calibration or tied, its bar
            'loop_log': at.final.loop_log, **fields}


def one_shot_minimum(run, stage, walked, t0, extra):
    """`finish_minimum` in the one-shot scheme (module docstring): the
    scheme's energies of the state at the minimum come from the evaluation of
    the walk's surface there, the emission among them, and the properties from
    one evaluation in S0's charges, the ones the state was solved in."""
    d = run.declaration
    at = loop_minimum(run, stage, walked, t0)
    energies = at.final.last['result'].info
    # E_0 so that the state's omega is its emission, as the loop's minima
    props = equilibrium_minimum_props(at.props, label(at.key), at.energy,
                                      at.energy, energies['emission'])
    record = {**loop_minimum_record(run, at, props, t0, extra),
              'G_eq': at.energy, 'G_eq_S0': energies['G_0'],
              'emission_eV': energies['emission'] * HARTREE_TO_EV,
              'one_shot': energies}
    run.write(stage, record)
    run.store.write_xyz(f'{stage}.xyz', at.mol, f'{label(at.key)} minimum, '
                        f'{d.environment} {d.solvent_scheme}')
    report_properties(f'{stage} minimum ({label(at.key)}, in S0\'s '
                      f'equilibrium charges)', props)
    log(f'{stage}: {at.info.get("cycles")} cycles, residual '
        f'{shown(at.info.get("opt_grad_max"), ".2e")}, G {at.energy:.9f} Ha, '
        f'emission {record["emission_eV"]:.4f} eV'
        + (f', cross term {energies["cross"] * HARTREE_TO_MEV:.3f} meV'
           if 'cross' in energies else '')
        + f'; {refreeze_summary(record)}', t0)
    if record['numerical_flags']:
        log(f'{stage}: FLAGGED {record["numerical_flags"]}')
    return run.read(stage)


def scheme_b_minimum(run, stage, walked, t0, extra):
    """`finish_minimum` under scheme B (module docstring): the saddle check
    on the walk's surface, the loop again at the minimum on the surface the
    last walk ran on (G_eq of the state, its charges and the model whose
    chain followed it), the vertical energies on a chain built at the
    minimum, and ONE evaluation of every property in the charges the scheme
    takes (equilibrium: X's own; non-equilibrium: X in S0's slow charges,
    the walk's own surface). In the one-shot scheme `one_shot_minimum`."""
    d = run.declaration
    if d.one_shot:
        return one_shot_minimum(run, stage, walked, t0, extra)
    at = loop_minimum(run, stage, walked, t0)
    mol, info, final, kind = at.mol, at.info, at.final, at.kind
    g_walk, key = at.energy, at.key
    make_field, make_state, loop_kw = run.loop
    prefix = f'{stage}_vert'
    kept = run.loop_checkpoints(prefix)
    # a walk on a branch S0's charges do not lead to: the vertical's
    # equilibrium loop there starts from the walk's charges as well
    starts = ({'starts': {'walk': run.loop_start(
        prefix, final.last['result'].q)}}
        if getattr(final, 'kept_start', False) else {})
    r = state_specific.vertical(make_field, make_state, kind, mol, loop_kw,
                                checkpoint_of=kept, **starts)
    if d.scheme_b_noneq:
        # the walk's surface is G_neq(X | S0) (module docstring): X in S0's
        # slow charges, its properties in that loop's charges, e0 = G_eq(S0)
        # of the loop the surface ran at the minimum
        e0, vertical_g = final.last_ground['result'].energy, r['G']['neq_state']
    else:
        e0, vertical_g = None, r['G']['eq_state']
    # E_0 and the emission stand on one surface: the walk's own where the
    # ground state was its (non-equilibrium), the vertical chain's otherwise,
    # the other surface's difference being the flagged walk-vs-vertical gap
    props = (free_energies(at.props, {label(key): g_walk}, e0)
             if d.scheme_b_noneq else
             equilibrium_minimum_props(at.props, label(key), g_walk, vertical_g,
                                       r['emission']))
    refrozen = relaxation_fields(info).get('refreeze') in ('measured',
                                                           'not converged')
    gap, gap_flagged = state_specific.walk_vs_vertical(
        kind, g_walk, vertical_g, refrozen,
        d.numerics.solvent.loop_tol_energy)
    higher = ({} if kind != 'triplet' else
              triplets_above(run, mol, r, label(key), checkpoint_of=kept))
    record = loop_minimum_record(run, at, props, t0, extra)
    flags = merged_flags(
        record['numerical_flags'],
        *flagged_loops('vertical', {state: v['flags']
                                    for state, v in higher.items()}),
        *flagged_loops('vertical', r['flags']),
        {'walk_vs_vertical': [f'{gap:.2e} Ha']} if gap_flagged else {})
    record = {**record,
              # G_eq(X), or G_neq(X | S0) on a non-equilibrium walk with
              # G_eq(S0) of its ground loop there
              **({'G_eq': g_walk} if not d.scheme_b_noneq else
                 {'G_neq': g_walk, 'G_eq_S0': e0}),
              'emission_eV': r['emission'] * HARTREE_TO_EV,
              'emission_G': r['G'], 'emission_flags': r['flags'],
              **({} if not starts or r.get('starts') is None else
                 {'emission_loop_starts': r['starts']['eq_state']}),
              'walk_vs_vertical_G_Ha': gap,
              'walk_vs_vertical_flag': gap_flagged,
              'triplets_above': higher, 'numerical_flags': flags}
    run.write(stage, record)
    run.drop_loop_checkpoints(prefix)
    run.store.write_xyz(f'{stage}.xyz', mol, f'{label(key)} minimum, '
                        f'{d.environment} scheme B')
    report_properties(f'{stage} minimum ({label(key)}, in its equilibrium '
                      f'charges)', props)
    log(f'{stage}: {info.get("cycles")} cycles, residual '
        f'{shown(info.get("opt_grad_max"), ".2e")}, G_eq {g_walk:.9f} Ha, emission '
        f'{record["emission_eV"]:.4f} eV; {refreeze_summary(record)}', t0)
    if record['numerical_flags']:
        log(f'{stage}: FLAGGED {record["numerical_flags"]}')
    return run.read(stage)


def triplets_above(run, mol, r, t_label, checkpoint_of=None):
    """{'T<k>': ...} of the two triplets above the followed one at its
    minimum (T2 and T3 at the T1 minimum), each a loop of its own on a chain
    built there (`state_specific.in_slow_charges`) in the slow charges the
    followed triplet stands in: its own equilibrium's, or S0's under a
    non-equilibrium scheme. The vertical energy is G_neq(T<k> | ...) minus
    the followed triplet's G in the same charges on the vertical's chain
    built there (`state_specific.vertical`'s 'eq_state', or 'neq_state').

    Each state is a diagnostic of the minimum and fails alone. Its loop
    rebuilds a surface its charges make unreadable once
    (`state_specific.in_slow_charges`). A refusal of the frozen conventions
    that still escapes (`END_POINT_REFUSALS`), or a loop that ends with no
    energy, records that state as not evaluated ('evaluated' False, the
    refusal named), warned about and flagged 'triplet_above_not_evaluated',
    and the next state and the minimum's own record go on. checkpoint_of:
    the stage's loop checkpoints (module docstring, Loop checkpoints), each
    state's loop as 'above.T<k>'."""
    d = run.declaration
    loops, field = r['loops'], r['field']
    noneq = d.scheme_b_noneq
    slow = sl.slow_charges(field, (loops['eq_ground'] if noneq
                                   else loops['eq_state']).dm_eff)
    reference = r['G']['neq_state' if noneq else 'eq_state']
    q0 = loops['neq_state' if noneq else 'eq_state'].q
    out = {}
    for k in (d.triplet, d.triplet + 1):
        make_state = run.loop_states({'singlet': d.singlet - 1, 'triplet': k})
        name = f'T{k + 1}'
        try:
            res = state_specific.in_slow_charges(
                make_state, 'triplet', mol, field, slow, q0, run.loop[2],
                **({} if checkpoint_of is None else
                   {'checkpoint': checkpoint_of(f'above.{name}')}))
        except END_POINT_REFUSALS as exc:
            out[name] = triplet_not_evaluated(name, k, t_label,
                                              f'{type(exc).__name__}: {exc}')
            continue
        flags = sorted({f['flag'] for f in res.flags})
        if not np.isfinite(res.energy):
            out[name] = triplet_not_evaluated(
                name, k, t_label, 'its loop ended with no energy', flags,
                res.refreezes)
            continue
        out[name] = {'root': k + 1, 'G_neq': res.energy,
                     'vertical_eV': (res.energy - reference) * HARTREE_TO_EV,
                     'converged': bool(res.converged), 'evaluated': True,
                     'flags': flags,
                     **({'refreezes': res.refreezes} if res.refreezes
                        else {})}
        log(f'{name} at the {t_label} minimum: {out[name]["vertical_eV"]:.4f} eV '
            f'above {t_label} in its slow charges')
    return out


def triplet_not_evaluated(name, k, t_label, why, flags=(), refreezes=None):
    """The `triplets_above` entry of a state `name` (root k + 1) whose loop
    at the minimum could not be evaluated (`why`): no energy, the refusal
    named, warned about and flagged 'triplet_above_not_evaluated' beside
    its loop's own `flags`; the minimum's record goes on without it."""
    flag('triplet_above_not_evaluated',
         f'{name} at the {t_label} minimum was not evaluated ({why}); the '
         f'minimum\'s own record goes on without it and is flagged',
         RuntimeWarning, stacklevel=2)
    return {'root': k + 1, 'G_neq': None, 'vertical_eV': None,
            'converged': False, 'evaluated': False, 'refusal': why,
            'flags': sorted(set(flags) | {'triplet_above_not_evaluated'}),
            **({'refreezes': refreezes} if refreezes else {})}


def s1_minimum(run):
    """s1: the S1 walk from R0 (or from the far start, on a chain built
    there, under scheme B on a loop surface built there) and one shared
    evaluation at its minimum."""
    d = run.declaration
    far = d.policies.far_start
    stored = stored_stage(run, 's1')
    if stored is not None:
        return stored
    t0 = time.time()
    start, where = run.mol0, 'R0'
    if far is not None:
        start = run.start_molecule()
        where = f'the far start (sha256 {far.sha256()[:12]})'
    restart = run.restart_start('s1')
    if restart is not None:
        start = restart[0]
        where = f'the restart record (sha256 {restart[2]["sha256"][:12]})'
    walked, held = resume_point(run, 's1', start)
    if walked is None:
        if held is not None:
            surface, resume = held
        elif d.scheme_b:
            resume = None
            # the groups the vertical rebuilt S1's surface with at R0;
            # none at a far start, whose loop surface is built there
            surface = run.loop_surface(
                'singlet', start, where, run.vert_absorbed(run.s_key, start),
                **walk_start(run, 's1'))
        elif far is not None or restart is not None:
            # the start is its own reference: a chain built there
            resume = None
            run.first.pop('s1', None)
            surface = run.started_at(start).surface(run.s_key)
        else:
            resume = None
            if 's1' not in run.first:
                run.first['s1'] = run.reference(
                    gradients=(run.s_key,) if d.handover else ())
            man, ev = run.first.pop('s1')
            surface = man.surface(run.s_key, first_point=(
                ev if d.handover else None))
        log(f's1: relaxing {label(run.s_key)} from {where} on '
            f'{surface.label()}'
            + ('' if (d.handover and not d.scheme_b) or restart is not None
               or resume is not None
               else f', start nudged by {d.policies.nudge_bohr} Bohr'))
        # a restart only where one is set: the call stays as it was without
        walked = walked_minimum(run, 's1', surface, start, resume,
                                **({} if restart is None
                                   else {'restart': restart}))

    def extra(info):
        return {'hessian': info.get('hessian'),
                'far_start': (None if far is None else
                              {'atom': far.atom, 'sha256': far.sha256()}),
                # which reference the walked chain had; a later launch's T1
                # rebuild starts from the same one
                **({} if restart is None else
                   {'restart_from': {'record': restart[2]['record'],
                                     'sha256': restart[2]['sha256']}}),
                'chain_reference': (
                    {'built_at': 'R0'} if far is None and restart is None else
                    {'built_at': 'start',
                     'sha256': (far.sha256() if far is not None
                                else restart[2]['sha256']),
                     'record': (None if d.scheme_b
                                else 's1_start_chain')})}
    return finish_minimum(run, 's1', walked, t0, extra)


def t1_minimum(run):
    """t1: the T1 walk from the S1 minimum, started on the S1 walk's final
    Hessian, and one shared evaluation at its minimum; under
    `Policies.t1_start` 'r0' the T1 walk from R0 instead, and under 'far'
    from `Policies.t1_far_start` (`t1_from_start`). The record names where
    the walk started ('t1_start')."""
    d = run.declaration
    stored = stored_stage(run, 't1')
    if stored is not None:
        return stored
    if d.policies.t1_start in ('r0', 'far') or (
            d.policies.restart_from is not None
            and d.policies.restart_from.stage == 't1'):
        return t1_from_start(run)
    if not run.reusable('s1'):
        raise StageRefused('t1 walks from the S1 minimum: run s1 first')
    t0 = time.time()
    s1 = run.read('s1')
    mol_s1 = run.molecule_at(s1['props']['coords_bohr'])
    walked, held = resume_point(run, 't1', mol_s1,
                                progress='t1' not in run.first)
    if walked is None:
        if held is not None:
            surface, resume = held
        elif d.scheme_b:
            resume = None
            surface = run.loop_surface('triplet', mol_s1, 'the S1 minimum',
                                       **walk_start(run, 't1'))
        else:
            resume = None
            if 't1' not in run.first:
                s_key = ('singlet', int(s1['root_followed']))
                # grow-only: the S1 minimum's explicit set is carried
                floor = (s1.get('qp_partition') or {}).get('explicit')
                man1 = run.manifold(s_key, run.t_key,
                                    chain=run.rebuilt_for_t1(mol_s1, floor))
                ev1 = man1.evaluate(mol_s1, gradients=(
                    (run.t_key,) if d.handover else ()))
                run.first['t1'] = (man1, ev1, mol_s1)
            man1, ev1, mol_s1 = run.first.pop('t1')
            surface = man1.surface(run.t_key,
                                   first_point=ev1 if d.handover else None)
        hess_init = s1.get('hessian')
        log(f't1: relaxing {label(run.t_key)} from the S1 minimum'
            + ('' if hess_init is None else ' on the S1 walk\'s Hessian')
            + ('' if (d.handover and not d.scheme_b) or resume is not None
               else f', start nudged by {d.policies.nudge_bohr} Bohr'))
        try:
            walked = walked_minimum(run, 't1', surface, mol_s1, resume,
                                    hess_init=hess_init)
        except INSTABILITY_FAILURES as exc:
            # a refrozen pass that stops at the instability raises
            if d.policies.tda_t1_minimum is None:
                raise
            return tda_single_point(run, None, f'{type(exc).__name__}: {exc}',
                                    t0)
    if d.policies.tda_t1_minimum is not None and \
            stopped_at_instability(walked[1]):
        return tda_single_point(run, walked, walked[1]['status'], t0)
    if s1.get('end_point') == 'not evaluated':
        started_from_unevaluated(walked[1], s1)
    return finish_minimum(run, 't1', walked, t0,
                          lambda info: {'t1_start': {'from': 's1'}})


def ground_energy_flags(vert):
    """The names of the flags E_0 at R0 stands on in the `vert` record: under
    scheme B those of S0's equilibrium loop and of the SCFs, else the
    record's."""
    names = set(vert.get('numerical_flags') or {})
    if vert.get('absorption_flags') is None:
        return names
    names &= {'scf_not_converged', 'scf_grad_floor'}
    return names | {name for loops in vert['absorption_flags'].values()
                    for name in loops.get('eq_ground', ())}


def adiabatic(run):
    """The t1 record with `adiabatic`: the adiabatic S1 and T1 energies and
    dE_ST of the stored records (`rates.adiabatic_energies`, the rate table's),
    None where the store lacks a record one needs (no vert: no S1 and no T1
    energy; no s1, or a point stored with no properties: none of its own) or
    the record lacks its state (a spin its launch did not solve);
    `r0`, where the ground state's energy was taken (`Policies.r0`: under
    'input' the input geometry, no minimum); and `flags`: {number: {stage: the
    names of that record's flags}}, the stages each number stands on that
    carry any."""
    held = {name: run.held(name) for name in ('s0', 'vert', 's1')}
    held = {name: record for name, record in held.items() if record is not None}
    held['t1'] = run.read('t1')
    props = {name: (held.get(name) or {}).get('props') or {}
             for name in ('vert', 's1', 't1')}

    def energy(name, state):
        return (props[name].get('energy') or {}).get(props[name].get(state))
    out = adiabatic_energies(props['vert'].get('e0'), energy('s1', 'emitter'),
                             energy('t1', 'reservoir'))
    names = {name: set(record.get('numerical_flags') or {})
             for name, record in held.items()}
    if 'vert' in held:
        names['vert'] = ground_energy_flags(held['vert'])
    stands_on = {'S1_adiabatic_eV': ('s0', 'vert', 's1'),
                 'T1_adiabatic_eV': ('s0', 'vert', 't1'),
                 'dE_ST_adiabatic_eV': ('s1', 't1')}
    out['r0'] = run.declaration.policies.r0
    out['flags'] = {number: {name: sorted(names[name]) for name in on
                             if names.get(name)}
                    for number, on in stands_on.items()
                    if out[number] is not None}
    log('t1: ' + ', '.join(
        f'{number} {shown(out[number], ".4f")}' for number in stands_on)
        + ''.join(f'; {number} FLAGGED {flags}'
                  for number, flags in out['flags'].items() if flags))
    if held['t1'].get('adiabatic') == out:
        return held['t1']
    return run.store.update('t1', run.stamp('t1'), adiabatic=out)


def started_from_unevaluated(info, s1):
    """Name in the T1 walk's `info` (`numerical_flags`, which its record
    carries) that it started where the S1 walk stopped, a point stored with
    no properties (`unevaluated_minimum`), not at an S1 minimum: warned
    about and flagged 'start_from_unevaluated_end_point' with S1's
    refusal."""
    refusal = s1.get('end_point_refusal')
    flag('start_from_unevaluated_end_point',
         f't1: the walk started where the S1 walk stopped, a point stored '
         f'with no properties ({refusal}), not at an S1 minimum; its record '
         f'is flagged', WalkNotRelaxed, stacklevel=2)
    info['numerical_flags'] = dict(info.get('numerical_flags') or {},
                                   start_from_unevaluated_end_point=refusal)


def t1_from_start(run):
    """t1 under `Policies.t1_start` 'r0' or 'far': the T1 walk from R0, as
    the S1 walk starts there (nudged, on no prior Hessian; under scheme B on
    a loop surface with the groups the vertical's triplet loop absorbed), or
    from the geometry of `Policies.t1_far_start` on a chain built there, its
    own reference as the S1 walk's far start is ('t1_start_chain'; under
    scheme B a loop surface there), with no S1 walk, and one shared
    evaluation at its minimum. The same checkpoint, resume, refreeze and
    Tamm-Dancoff fallback as the walk from S1. The record names the start
    ('t1_start')."""
    d = run.declaration
    t0 = time.time()
    far = d.policies.t1_far_start
    start, where = run.mol0, 'R0'
    source = {'from': 'r0'}
    if far is not None:
        start = run.start_molecule(far, 'the T1 far start')
        where = f'the T1 far start (sha256 {far.sha256()[:12]})'
        source = {'from': 'far', 'atom': far.atom, 'sha256': far.sha256(),
                  'record': None if d.scheme_b else 't1_start_chain'}
    restart = run.restart_start('t1')
    if restart is not None:
        start = restart[0]
        where = f'the restart record (sha256 {restart[2]["sha256"][:12]})'
        source = {'from': 'restart', 'record': restart[2]['record'],
                  'sha256': restart[2]['sha256'],
                  'chain_record': None if d.scheme_b else 't1_start_chain'}
    walked, held = resume_point(run, 't1', start)
    if walked is None:
        if held is not None:
            surface, resume = held
        elif d.scheme_b:
            resume = None
            surface = run.loop_surface(
                'triplet', start, where,
                () if far is not None or restart is not None
                else run.vert_absorbed(run.t_key, start),
                **walk_start(run, 't1'))
        elif far is not None or restart is not None:
            # the start is its own reference: a chain built there
            resume = None
            surface = run.started_at(start, 't1_start_chain').surface(
                run.t_key)
        else:
            resume = None
            man, ev = run.reference(
                gradients=(run.t_key,) if d.handover else ())
            surface = man.surface(run.t_key, first_point=(
                ev if d.handover else None))
        log(f't1: relaxing {label(run.t_key)} from {where} on '
            f'{surface.label()}'
            + ('' if (d.handover and not d.scheme_b) or restart is not None
               or resume is not None
               else f', start nudged by {d.policies.nudge_bohr} Bohr'))
        try:
            walked = walked_minimum(run, 't1', surface, start, resume,
                                    **({} if restart is None
                                       else {'restart': restart}))
        except INSTABILITY_FAILURES as exc:
            if d.policies.tda_t1_minimum is None:
                raise
            return tda_single_point(run, None, f'{type(exc).__name__}: {exc}',
                                    t0)
    if d.policies.tda_t1_minimum is not None and \
            stopped_at_instability(walked[1]):
        return tda_single_point(run, walked, walked[1]['status'], t0)
    return finish_minimum(run, 't1', walked, t0,
                          lambda info: {'t1_start': source})


#: The failures of a full-BSE triplet at its instability (min eig(A - B) <= 0
#: or a projected (A - B) block not positive definite) that send a scheme-B
#: T1 stage to the single point at the Tamm-Dancoff minimum.
INSTABILITY_FAILURES = (CasidaInstability, CasidaBreakdown)


def stopped_at_instability(info):
    """Whether a walk ended unconverged because its state stopped evaluating
    at the full kernel's instability (`INSTABILITY_FAILURES`, named in its
    status)."""
    status = info.get('status') or ''
    names = {c.__name__ for c in INSTABILITY_FAILURES} | {
        c.__name__ for base in INSTABILITY_FAILURES
        for c in base.__subclasses__()}
    return (not info.get('converged')
            and any(f'{name}:' in status for name in names))


class PointStateFailed(RuntimeWarning):
    """A state of the point stage that broke in its own equilibrium loop:
    recorded with no energy, the next state goes on."""


#: The point stage's states and the loop model each is (`run.loop`).
POINT_KINDS = {'S0': 'S0', 'S1': 'singlet', 'T1': 'triplet'}


def point_loop(r, model=None, asked=None):
    """The point record's entry of one equilibrium loop `r`: G_eq, whether
    it converged, its cycles, its flags' names, the surfaces it rebuilt and,
    for a state that follows a root, [the root asked for, the root its model
    follows at the end] (zero-based; a root chosen by its transition: the
    index it picked)."""
    out = {'G_eq': float(r.energy), 'converged': bool(r.converged),
           'cycles': len(r.history),
           'flags': sorted({f['flag'] for f in r.flags}),
           'refrozen': len(getattr(r, 'refreezes', None) or [])}
    picked = getattr(model, 'picked', None)
    root = picked if picked is not None else asked
    at = getattr(model, 'followed_index', None)
    end = None if at is None or root is None else at()
    if end is not None:
        out['followed_root'] = [int(root), int(end)]
    return out


def point_energies(run):
    """point: the energy-only scheme-B equilibrium loops at R0 (the input
    geometry under r0 'input'), G_eq of each state of `point_states`
    (POINT_STATES, default all): S0's loop first, and each excited state's
    from S0's converged charges, every loop stopped once its G has settled
    (`equilibrate`'s settle) and rebuilding a surface its charges cannot
    read once (refreeze), as the vertical's equilibrium legs are
    (`solvation_loop.vertical_energies`), with no non-equilibrium loop, no
    property, force, coupling or Hessian. One record, 'point', under the
    vertical's stamp; a relaunch asking for further states adds them to it.
    A state that breaks in its own loop is recorded with no energy, warned
    about and flagged 'point_state_failed'."""
    d = run.declaration
    if not d.scheme_b:
        raise StageRefused('point: the energy-only equilibrium loops of '
                           f'scheme B; solvent scheme {d.solvent_scheme!r} '
                           'has none (the vertical gives its energies)')
    want = tuple(d.policies.point_states or POINT_STATES)
    held = run.read('point') if run.reusable('point') else None
    states = dict((held or {}).get('states') or {})
    missing = [s for s in want if s not in states]
    if not missing:
        log('point stored')
        return held
    t0 = time.time()
    make_field, make_state, loop_kw = run.loop
    mol = run.mol0
    field = make_field(mol)
    # every loop resumable after a stop (module docstring, Loop checkpoints)
    kept = run.loop_checkpoints('point')
    # S0's loop seeds every excited state's, and is run again for that
    # where only its own record is stored
    g0 = sl.equilibrate(make_state('S0')(mol, field), field, settle=True,
                        checkpoint=kept('S0'), **loop_kw)
    if 'S0' in missing:
        states['S0'] = point_loop(g0)
    for name in (s for s in missing if s != 'S0'):
        models = []

        def make():
            models.append(make_state(POINT_KINDS[name])(mol, field))
            return models[-1]
        try:
            r = sl.equilibrate_starts(make, field, None, q0=g0.q,
                                      refreeze=True, settle=True,
                                      checkpoint=kept(name), **loop_kw)
        except StepFailed as exc:
            text = (f'point: {name} broke in its own equilibrium loop '
                    f'({type(exc).__name__}: {exc}); recorded with no energy')
            flag('point_state_failed', text, PointStateFailed, stacklevel=2)
            states[name] = {'G_eq': None, 'converged': False,
                            'failed': f'{type(exc).__name__}: {exc}'}
            continue
        first = models[0] if models else None
        states[name] = point_loop(r, getattr(r, 'model', None) or first,
                                  asked=getattr(first, 'state', None))
    flags = merged_flags((held or {}).get('numerical_flags'), *(
        {f: [f'{name} loop'] for f in entry.get('flags', [])}
        for name, entry in states.items() if name in missing))
    record = {'states': states, 'coords_bohr': np.asarray(mol.atom_coords()),
              'solvent_scheme': d.solvent_scheme, 'solvation': d.solvation,
              'r0': d.policies.r0, 'method': GW_BSE, 'kernel': d.kernel,
              'seconds': float((held or {}).get('seconds', 0.0))
              + time.time() - t0, 'numerical_flags': flags}
    run.write('point', record)
    run.drop_loop_checkpoints('point')
    log('point: ' + ', '.join(
        f'{s} G_eq {e["G_eq"]:.9f} Ha' if e['G_eq'] is not None
        else f'{s} broke' for s, e in states.items()), t0)
    return run.read('point')


class TdaSinglePoint(RuntimeWarning):
    """A full-BSE T1 record taken as a single point at the Tamm-Dancoff T1
    minimum: its triplet walk stopped at the instability (flag
    'tda_minimum_single_point')."""


def tda_single_point(run, walked, reason, t0):
    """t1 of a scheme-B full-BSE run whose triplet walk stopped at the
    instability: the record of `scheme_b_minimum` at the declared
    Tamm-Dancoff T1 minimum (`Policies.tda_t1_minimum`), on a surface built
    there, not walked (no saddle check), warned about and flagged
    'tda_minimum_single_point', with why and where the walk stopped."""
    d = run.declaration
    tda = d.policies.tda_t1_minimum
    at = gto.M(atom=tda.atom, basis=d.system.basis, verbose=0)
    if at.natm != run.mol_in.natm:
        raise StageRefused(f'the Tamm-Dancoff T1 minimum has {at.natm} atoms, '
                           f'the system {run.mol_in.natm}')
    mol = run.molecule_at(at.atom_coords())
    text = (f't1: the full-BSE triplet walk stopped at the instability ({reason}); '
            f'T1 is the full-BSE single point at the Tamm-Dancoff T1 minimum '
            f'(sha256 {tda.sha256()[:12]})')
    flag('tda_minimum_single_point', text, TdaSinglePoint, stacklevel=2)
    log(text)
    walk = (None if walked is None else
            {'status': walked[1].get('status'), 'cycles': walked[1].get('cycles'),
             'coords_bohr': np.asarray(walked[0].atom_coords(), float)})
    fallback = {'reason': reason, 'at': 'tda_t1_minimum',
                'sha256': tda.sha256(), 'walk': walk}
    info = {'converged': False, 'cycles': 0, 'history': [], 'energy': None,
            'opt_grad_max': float('nan'), 'status': 'tda minimum single point',
            'numerical_flags': {'tda_minimum_single_point': [text]}}
    surface = run.loop_surface('triplet', mol, 'the Tamm-Dancoff T1 minimum')
    return scheme_b_minimum(run, 't1', (mol, info, None, surface), t0,
                            lambda _: {'tda_single_point': fallback})


# ------------------------------------------------------------ rate models
class AcceptanceCheckFailed(RuntimeWarning):
    """An ISDF-vs-DF acceptance check that failed at a stage whose record
    the rate table reads: the table is computed and flagged."""


class RateRules(NamedTuple):
    """What a rate model adds to the shared stages: its own stages (run
    before 'rate', whose records its table reads too), its table off the
    records and its log block."""
    own_stages: tuple
    table: Callable
    printer: Callable


def tadf_table(run, minima, _records):
    """The TADF table (`rate_models.tadf_rate_table`); the stage records are
    not read (the call shape of `uisc_table`)."""
    d = run.declaration
    return rate_models.tadf_rate_table(*minima, run.mol_in, d.temperature,
                                       d.lambda_env_ev, d.manifold_gaps)


def uisc_table(run, minima, records):
    """The UISC table on the vib record (`uisc.uisc_rate_table`)."""
    d = run.declaration
    return uisc.uisc_rate_table(*minima, records['vib'], run.mol_in,
                                d.temperature, d.lambda_env_ev, d.rate_model,
                                d.manifold_gaps)


def print_tadf_table(system, environment, table):
    """The TADF table's log block (`rate_models.print_rate_table`)."""
    rate_models.print_rate_table(f'{system}, {environment}', table)


#: The rules of each rate model, by its name.
RATE_RULES = {'tadf': RateRules((), tadf_table, print_tadf_table),
              'uisc': RateRules(('vib',), uisc_table, uisc.print_uisc_table)}
#: The stages one rate model or another adds.
MODEL_STAGES = tuple(s for r in RATE_RULES.values() for s in r.own_stages)


def own_hessians(run, records):
    """The run's analytic S0, S1 and T1 Hessians, each at its own minimum
    (`duschinsky_rates.ComputedHessians`), or None where the run holds no
    S1 or no T1 one or its S0 Hessian took another route."""
    if (run.declaration.policies.hessian != 'analytic'
            or not all(run.reusable(s) for s in EXCITED_HESSIANS)):
        return None
    held = {'S0': records['hess'], 'S1': run.read('hess_s1'),
            'T1': run.read('hess_t1')}
    require_one_response(held)
    return duschinsky_rates.ComputedHessians(
        {k: r['hess'] for k, r in held.items()},
        {'S0': run.mol0.atom_coords(), 'S1': held['S1']['coords_bohr'],
         'T1': held['T1']['coords_bohr']},
        'analytic Hessians of the BSE@GW surfaces the run walked',
        {k: record_hash(run.store.resolved(run.stamp(n)))
         for k, n in (('S0', 'hess'), ('S1', 'hess_s1'), ('T1', 'hess_t1'))})


def rates(run, t1_store=None, hessians=None):
    """rate: the declared rate model's table off the stored records
    (`RATE_RULES`). Refused where a record it reads is missing. A DF
    acceptance check that failed at a checked stage is warned about and
    flagged ('isdf_df_check_failed'); the table's `numerical_flags` holds
    every stage record's flags by stage, beside the table's own.

    t1_store: the `Store` of a T1 walked in a store of its own (from R0, in
    parallel with the S1 walk), named by the caller; the t1 record is read
    there (`t1_of_store`), every other record in the run's store. None reads
    them all in the run's store.

    hessians: declared excited-state Hessians
    (`duschinsky_rates.ExcitedHessians`): the table carries, under
    'duschinsky', ISC, RISC and k_IC on their Duschinsky baths beside its own
    (`duschinsky_rates.duschinsky_alongside`), whose flags join the table's
    under 'duschinsky'. The TADF table alone takes them. None takes the
    run's own analytic S1 and T1 Hessians where both are stored
    (`own_hessians`)."""
    d = run.declaration
    rules = RATE_RULES[d.rate_model.name]
    need = ('hess', 'vert', 's1', 't1') + rules.own_stages
    if (t1_store is not None or hessians is not None) and rules.own_stages:
        raise StageRefused(f'rate: the {d.rate_model.name} model reads '
                           f'{", ".join(rules.own_stages)} built on both '
                           f'minima in one store; a T1 store of its own and '
                           f'declared excited-state Hessians are read by the '
                           f'TADF table alone')
    here = [n for n in need if t1_store is None or n != 't1']
    missing = [n for n in here if not run.reusable(n)]
    if missing:
        raise StageRefused(f'rate: needs {", ".join(missing)}')
    records = {n: run.read(n) for n in here}
    if t1_store is not None:
        records['t1'] = t1_of_store(run, t1_store)
    unevaluated = [n for n, r in records.items()
                   if r.get('end_point') == 'not evaluated']
    if unevaluated:
        raise StageRefused(
            f'rate: {", ".join(unevaluated)} stored the point its walk '
            f'stopped at with no properties ('
            + '; '.join(f'{n}: {records[n]["end_point_refusal"]}'
                        for n in unevaluated) + ')')
    checks = {n: (records[n].get('isdf_df_check') or {}).get('verdict')
              for n in CHECKED_STAGES}
    failed = sorted(k for k, v in checks.items()
                    if v is not None and v != 'pass')
    if failed:
        # the policy: refuse inputs, warn numerics
        flag('isdf_df_check_failed',
             f'the ISDF-vs-DF acceptance check failed at '
             f'{", ".join(failed)} ({checks}); see '
             f'isdf_df_check_<stage> in {run.store.dir}. The rates '
             f'are computed and flagged', AcceptanceCheckFailed,
             stacklevel=2)
    minima = (GroundModes.from_record(records['hess']),
              from_gw_bse_record(records['vert'], 'R0'),
              from_gw_bse_record(records['s1'], 'S1'),
              from_gw_bse_record(records['t1'], 'T1'))
    table = rules.table(run, minima, records)
    table['isdf_df_check'] = checks
    table['solvent_scheme'] = d.solvent_scheme
    if t1_store is not None:
        table['t1_store'] = str(t1_store.dir)
    if hessians is None and t1_store is None and not rules.own_stages:
        hessians = own_hessians(run, records)
    if hessians is not None:
        try:
            table['duschinsky'] = duschinsky_rates.duschinsky_alongside(
                hessians, *minima[1:], run.mol_in, d.temperature,
                d.lambda_env_ev, d.manifold_gaps)
        except rate_models.RateRefused as why:
            # a Hessian that is not a minimum's (more than one soft imaginary
            # mode): the block is refused and the table stands
            table['duschinsky'] = {'refused': str(why)}
            log(f'rate: the Duschinsky block is refused: {why}')
    held = dict(records, s0=run.read('s0')) if run.reusable('s0') else records
    stage_flags = {n: dict(r.get('numerical_flags') or {})
                   for n, r in held.items()}
    for n in failed:
        stage_flags[n]['isdf_df_check_failed'] = checks[n]
    flags = {n: f for n, f in stage_flags.items() if f}
    if table.get('numerical_flags'):
        flags['rate'] = table['numerical_flags']
    if (table.get('duschinsky') or {}).get('numerical_flags'):
        flags['duschinsky'] = table['duschinsky']['numerical_flags']
    table['numerical_flags'] = flags
    run.write('rate', table)
    rules.printer(d.system.name, d.environment, table)
    return table


class T1StoreRefused(StageRefused):
    """A T1 store the rate table cannot read beside the run's own."""


#: The records whose provenance must name one commit for a table read
#: across two stores: the run's store's, then the T1 store's.
ONE_COMMIT_HERE = ('s0', 'hess', 'vert', 's1')
ONE_COMMIT_THERE = ('s0', 't1')


def t1_of_store(run, t1_store, here=ONE_COMMIT_HERE):
    """The t1 record of `t1_store` for the run's table, refused
    (`T1StoreRefused`) with the difference named unless the two stores are
    one run's: the T1 store holds s0 and t1 under this declaration's stamps
    (`Store.read` names a field that differs), its R0 is the run's R0 to the
    bit, and every record the table stands on (`ONE_COMMIT_HERE` of the
    run's store, `ONE_COMMIT_THERE` of the T1 store) names one commit, a
    clean one (no 'unknown', no '+dirty'). `here`: the run's records the
    commit check covers (before the Hessian exists, the others)."""
    where = f'the T1 store {t1_store.dir}'
    if t1_store.dir == run.store.dir:
        raise T1StoreRefused(f'{where} is the run\'s own store: name the '
                             f'store the T1 walk wrote')
    for name in ONE_COMMIT_THERE:
        if not t1_store.has(name):
            raise T1StoreRefused(f'rate: {where} holds no {name} record')
    try:
        s0_there = t1_store.read('s0', run.stamp('s0'))
    except StoreRefused as exc:
        raise T1StoreRefused(f'rate: {where} is another declaration\'s: '
                             f'{exc}') from exc
    s0_here = run.read('s0')
    x_here = np.asarray(s0_here['coords_bohr'], float)
    x_there = np.asarray(s0_there['coords_bohr'], float)
    if x_here.shape != x_there.shape or not np.array_equal(x_here, x_there):
        moved = (float(np.abs(x_here - x_there).max())
                 if x_here.shape == x_there.shape else 'another shape')
        raise T1StoreRefused(f'rate: {where} has another R0 than '
                             f'{run.store.dir} (largest difference {moved} '
                             f'Bohr): its T1 walk did not start from this '
                             f'run\'s ground state')
    # the T1 record is read once both stores hold one R0: a T1 walk of
    # another S0 minimum than its own store holds is refused there
    try:
        t1 = t1_store.read('t1', run.stamp('t1'))
    except StoreRefused as exc:
        raise T1StoreRefused(f'rate: {where} is another declaration\'s: '
                             f'{exc}') from exc
    commits = {f'{name} ({run.store.dir})':
               run.store.held(name)['provenance'].get('commit')
               for name in here}
    commits.update({f'{name} ({t1_store.dir})':
                    t1_store.held(name)['provenance'].get('commit')
                    for name in ONE_COMMIT_THERE})
    named = set(commits.values())
    if len(named) != 1 or any(c is None or c == 'unknown'
                              or str(c).endswith('+dirty') for c in named):
        raise T1StoreRefused(
            'rate: the records of one table name one clean commit; these '
            'name ' + ', '.join(f'{k}: {v}' for k, v in commits.items()))
    return t1


def vib(run):
    """vib: the UISC model's promoting-mode derivatives (`uisc.vib`);
    refused under a rate model that has no such stage."""
    if 'vib' not in RATE_RULES[run.declaration.rate_model.name].own_stages:
        raise StageRefused('vib is a stage of the UISC rate model; this run '
                           'declares the TADF table')
    return uisc.vib(run)


#: Each stage's function.
STAGES = {'s0': ground_minimum, 'hess': ground_modes, 'vert': vertical,
          'point': point_energies,
          's1': s1_minimum, 't1': t1_minimum,
          **{s: functools.partial(excited_modes, stage=s)
             for s in EXCITED_HESSIANS},
          'vib': vib, 'rate': rates}


def stages_of(model):
    """The stages of a run under rate model `model`, in order: the shared
    ones and the model's own (`RATE_RULES`)."""
    own = RATE_RULES[model.name].own_stages
    return tuple(s for s in STAGE_ORDER if s not in OPT_IN_STAGES
                 and (s not in MODEL_STAGES or s in own))


def factors_line(run, grid):
    """The header's factors: the ISDF level and its fit, or under a
    density-fitted realization the factor's auxiliary basis."""
    d = run.declaration
    if d.realization != 'isdf':
        return (f'factors density-fitted on '
                f'{chain.factor_auxbasis(run.mol_in)} (realization '
                f'{d.realization}, no ISDF grid)')
    isdf = d.numerics.isdf
    test_set = isdf.test_set_named(True)
    points = (f'{grid["grid_points_per_atom"]} points per atom'
              if test_set == 'duchemin_blase' else
              'the default count pivoted from its parent'
              if isdf.pivot_points is None else
              f'{isdf.pivot_points} points pivoted from its parent')
    return f'factors {isdf.level} ({points}, {test_set} fit)'


def describe_run(run, stages, grid):
    """The run's header line: system, chain, ranks, SCF, policies, stages
    and store; then what the store holds."""
    d, store = run.declaration, run.store
    log(f'{d.system.name}: {run.mol_in.natm} atoms, nao '
        f'{run.mol_in.nao_nr()}, {d.reference}/{run.mol_in.basis}, '
        f'{d.mean_field_fit}, {factors_line(run, grid)}, '
        f'{d.environment}, '
        f'kernel {d.kernel}, {n_ranks()} '
        f'rank(s), SCF {d.numerics.scf.conv_tol:.0e}/'
        f'{d.numerics.scf.conv_tol_grad:.0e}'
        f'{" warm-started" if d.policies.scf_warm_start else ""}, Hessian '
        f'{d.policies.hessian}, relaxed states {d.solvation}, stages '
        f'{",".join(stages)}, store {store.dir}')
    log('stored: ' + (', '.join(store.names()) or 'nothing'))


def flag_scfs(run, name, stage):
    """The record of `stage(run)`, with 'scf_not_converged' in its
    `numerical_flags` where SCFs it built stopped short (each warned about
    by `chain.mean_field_factory`), and every named flag the stage raised
    on any thread or rank (`numerical_flags.collecting`), as
    {flag: [its messages]}; a flag the stage already named in its record
    keeps what the stage wrote there (a walk's status, a drift, an
    asymmetry); where loop SCFs it ran were accepted at their gradient
    floor (flagged 'scf_grad_floor'), how many and the largest |g| among
    them as `scf_grad_floor` (`floor_scfs`); and where it built ISDF-K mean
    fields, the exchange guard's worst values over them as `isdf_exchange`
    (`isdf_exchange_checks`). The
    stage's long phases print where they are to the run's log
    (`Base.progress`), whoever drives the stages."""
    since = len(run.histories)
    raised = []
    with collecting(raised), kept_in(run.histories), \
            progress.reporting(progress_sink()), \
            progress.where(name, key='stage'):
        record = stage(run)
    short = run.unconverged_scfs(since)
    guarded = run.isdf_exchange_checks(since)
    floors = run.floor_scfs(since)
    named = {}
    for entry in gathered(raised):
        named.setdefault(entry['flag'], []).append(entry['message'])
    if name == 'rate' or not run.store.has(name):
        return record
    own = run.read(name).get('numerical_flags') or {}
    named = {k: v for k, v in named.items() if k not in own}
    if short:
        named['scf_not_converged'] = short
    if named:
        run.flag(name, **named)
        record = run.read(name)
    if guarded:
        record = run.store.update(name, run.stamp(name), isdf_exchange=guarded)
    if floors:
        record = run.store.update(name, run.stamp(name), scf_grad_floor=floors)
    return record


#: The stages built on the minimum of each walked stage: what a relaunch
#: walks again with it (`walk_again`).
BUILT_ON = {'s0': STAGE_ORDER,
            's1': ('s1', 't1', 'hess_s1', 'hess_t1', 'vib', 'rate'),
            't1': ('t1', 'hess_t1', 'vib', 'rate')}


def _walk_flags(run, stage):
    """The numerical flags of the stored walk of `stage`: its stage record's
    and its '<stage>_walked''s, read under this declaration's stamp (another
    refuses, `Store.read`), each where stored."""
    out = []
    for name in (stage, f'{stage}_walked'):
        if not run.store.has(name):
            continue
        record = run.read(name)
        if name != stage:
            record = record.get('info') or {}
        out.append(record.get('numerical_flags'))
    return out


def unconverged_walk(run, stage):
    """The status of the stored walk of `stage` that is walked again
    (`walk_policy.walk_verdict` AGAIN): flagged 'walk_not_converged', or
    'refreeze_not_converged' where the walks converged but the refreeze loop
    did not; None where none is stored or it converged."""
    verdict, status = walk_policy.walk_verdict(_walk_flags(run, stage))
    return status if verdict == walk_policy.AGAIN else None


def stage_files(store, stage):
    """The names in the store's directory that belong to `stage`: its
    record, every record inside it (walked, progress, the escape walk's),
    its acceptance check, its xyz, its saddle check's force cache and
    geomeTRIC's files; not a far start's chain."""
    out = []
    for name in store.names():
        stem = name.split('.')[0]
        if stem == f'{stage}_start_chain':
            continue
        if (stem == stage or stem.startswith(f'{stage}_')
                or stem in (f'isdf_df_check_{stage}', f'hess_{stage}')
                or stem.startswith(f'geometric_{stage}')):
            out.append(name)
    return out


def rechecked(run, stages):
    """Set aside, where `stages` asks for the S1 or T1 stage, the stored
    records of a walked stage computed under another saddle check alone,
    with every stage built on its minimum (`BUILT_ON`), so this launch
    checks again: the S1 walk's own records (S1_WALK_RECORDS) carry no
    saddle check and stay, so the S1 stage takes up its stored walk and
    checks its minimum, nothing walked again (a store seeded from a run
    without the check); a T1 walk is a function of the S1
    minimum the check may move, and walks again. Returns {stage: the names
    set aside}."""
    out = {}
    for stage in ('s1', 't1'):
        if stage not in stages:
            continue
        names = [n for n in (stage, f'{stage}_walked') if run.store.has(n)
                 and n not in S1_WALK_RECORDS]
        held = next((h[0] for h in (walk_policy.saddle_check_held(
            run.store, n, run.stamp(n)) for n in names) if h is not None), None)
        if held is None:
            continue
        # the S1 walk stays (its records and geomeTRIC's files); a T1 walk
        # goes whole
        walk = stage == 's1'
        aside = [n for s in BUILT_ON[stage] for n in stage_files(run.store, s)
                 if not (walk and (n.split('.')[0] in S1_WALK_RECORDS
                                   or n.startswith('geometric_s1')))]
        under = walk_policy.set_aside_under(stage, 'saddle_check')
        out[stage] = run.store.set_aside(aside, under)
        log(f'{stage}: the stored stage was computed with saddle_check '
            f'{held}, this declaration has '
            f'{run.declaration.policies.saddle_check}; checking again '
            f'from the stored walk, {", ".join(out[stage])} set aside in '
            f'{under}')
    return out


def escape_exhausted(run):
    """Whether the walk of s0 that ran out of steps is its saddle check's
    escape walk: the first walk, stored beside it, relaxed."""
    return (run.store.has('s0_walked') and walk_policy.walk_verdict(
        [(run.read('s0_walked').get('info') or {}).get('numerical_flags')])
        == (None, None))


def walk_again(run, stages):
    """Set aside each walked stage of `stages` whose stored walk did not
    converge, with every stage built on its minimum (`BUILT_ON`), so this
    launch walks it again from its start (module docstring); a walk that
    ran out of steps on its way down ('walk_budget_exhausted_descending')
    keeps its '<stage>_progress' and geomeTRIC's files, so this launch
    resumes it from its checkpoint with a fresh budget (`walk_policy`, the
    rule the method stages read too); where it was the escape walk of s0's
    saddle check, that one resumes, the first walk and its Hessian kept.
    Returns {stage: the names set
    aside}."""
    out = {}
    for stage in BUILT_ON:
        if stage not in stages:
            continue
        verdict, status = walk_policy.walk_verdict(_walk_flags(run, stage))
        if verdict is None:
            continue
        kept = walk_policy.kept_stems(
            stage, verdict, escaping=stage == 's0' and escape_exhausted(run))
        names = [n for s in BUILT_ON[stage] for n in stage_files(run.store, s)
                 if n.split('.')[0] not in kept]
        under = walk_policy.set_aside_under(stage)
        out[stage] = run.store.set_aside(names, under)
        if verdict == walk_policy.RESUME:
            log(f'{stage}: the stored walk ran out of steps on its way down; '
                f'resuming it from its checkpoint with a fresh budget, '
                f'{", ".join(out[stage])} set aside in {under}')
        else:
            log(f'{stage}: the stored walk did not converge ({status}); walking '
                f'it again, {", ".join(out[stage])} set aside in {under}')
    return out


def refuse_continuation_stages(declaration, stages):
    """Refuse, before any SCF, a stage the continuation cannot carry: every
    stage outside CONTINUATION_STAGES walks an excited state (with its saddle
    check) or reads a derivative, and the continuation has no adjoint."""
    if declaration.numerics.qp.residue_route != CONTINUATION_ROUTE:
        return
    refused = [s for s in stages if s not in CONTINUATION_STAGES]
    if refused:
        raise StageRefused(
            f'stages {refused} with residues {CONTINUATION_ROUTE!r}: the '
            'analytic continuation has no adjoint, so it gives the vertical '
            'energies alone; a walk, its saddle check, the promoting modes '
            f"and the rates need residues 'sop' (--stages "
            f'{",".join(CONTINUATION_STAGES)} on the continuation)')


def refuse_one_shot_stages(declaration, stages):
    """Refuse, before any SCF, a stage the one-shot scheme does not have
    (ONE_SHOT_STAGES)."""
    refused = [s for s in stages if s not in ONE_SHOT_STAGES]
    if declaration.one_shot and refused:
        raise StageRefused(
            f'stages {refused} with solvent_scheme '
            f'{declaration.solvent_scheme!r}: they take the excited states\' '
            'own loops or read their record; the scheme gives the walks and '
            f'the energies at their minima (--stages '
            f'{",".join(ONE_SHOT_STAGES)})')


def refuse_energy_stages(declaration, stages):
    """Refuse, before any SCF, a stage outside ENERGY_STAGES under
    policies.properties 'energies': the promoting modes and the rates read
    the spin-orbit table and the couplings that declaration does not
    compute; the walks keep their minima's energies without them."""
    if declaration.policies.properties == 'all':
        return
    refused = [s for s in stages if s not in ENERGY_STAGES]
    if refused:
        raise StageRefused(
            f'stages {refused} with --properties '
            f'{declaration.policies.properties}: they read the spin-orbit '
            f'table and the couplings it does not compute (--stages '
            f'{",".join(ENERGY_STAGES)}, or --properties all)')


def refuse_hessian_stages(declaration, stages):
    """Refuse, before any SCF, an excited-state Hessian stage the declared
    chain has no second derivative for: they are analytic alone, of the pole
    model, and the declaration names that route for S0 too."""
    asked = [s for s in stages if s in EXCITED_HESSIANS]
    if not asked:
        return
    if declaration.policies.hessian != 'analytic':
        raise StageRefused(f'stages {asked}: the S1 and T1 Hessians are '
                           f'analytic; declare --hessian analytic, so all '
                           f'three stand on one route')
    if declaration.scheme_b_noneq:
        raise StageRefused(f'stages {asked}: a state in the slow charges of '
                           f'S0 is not differentiated twice; take the '
                           f'equilibrium scheme')
    if declaration.numerics.qp.residue_route != 'sop':
        raise StageRefused(f'stages {asked}: the second derivative of the '
                           f'self-energy is that of its pole model '
                           f"(residues 'sop')")


def progress_sink():
    """Where the run's progress lines go (`Base.progress`): its log on rank 0
    of the distribution, decided here on the main thread; nowhere on every
    other rank."""
    return stamped if is_root() else None


def run_tadf(declaration, store, *, max_memory, stages=None, dry_run=False,
             fresh_conventions=False):
    """Every asked stage of `declaration` (all of its rate model's,
    `stages_of`, when None) in order on `store`, inside the caller's
    distribution; returns {stage: record}. The s0 record is read whenever a
    later stage needs R0. `max_memory` (MB) is a resource of the launch.
    `dry_run` builds the run, makes every early refusal and returns before
    the first SCF: a job's capability check. `fresh_conventions`: the
    launch's opt-in to resume a scheme-B walk from a checkpoint without a
    surface record (`Run.refused_without_record`).

    A run with a stage beyond s0 and vert takes the recipe its
    declaration names, or the walk recipe where it names none
    (`recipes.resolved_declaration`); 'none' takes every choice as given."""
    if stages is None:
        stages = stages_of(declaration.rate_model)
    unknown = set(stages) - set(STAGE_ORDER)
    if unknown:
        raise ValueError(f'stages {sorted(unknown)} not in {STAGE_ORDER}')
    declaration = resolved_declaration(declaration, stages)
    refuse_continuation_stages(declaration, stages)
    refuse_one_shot_stages(declaration, stages)
    refuse_energy_stages(declaration, stages)
    refuse_hessian_stages(declaration, stages)
    run = Run(declaration, store, max_memory,
              fresh_conventions=fresh_conventions)
    run.required_spins = walked_spins(stages)
    describe_run(run, stages, run.refuse_early(stages))
    if set(stages) & (set(CHECKED_STAGES) | {'point'}):
        step_memory(run)
    if dry_run:
        return {}
    out = {}
    # every excited-state step's parts in the log as they start and end
    announce_stages(log, PROGRESS_STAGES)
    try:
        with progress.reporting(progress_sink()):
            _run_stages(run, store, declaration, stages, out)
    finally:
        announce_stages(None, ())
    log(f'{declaration.system.name}: done; SCFs built {len(run.histories)}')
    return out


def step_memory(run):
    """Log what a rank holds through the run's excited-state step
    (`rank_memory.excited_step_estimate`) and refuse it, before the first
    SCF, where that exceeds max_memory. Returns the estimate, GB a rank."""
    mol = run.mol_in
    naux = df.make_auxmol(mol, chain.factor_auxbasis(mol)).nao_nr()
    comm = current_comm()
    nranks = 1 if comm is None else comm.Get_size()
    estimate = excited_step_estimate(
        mol.nao_nr(), naux, mol.natm, nranks,
        run.declaration.numerics,
        # a medium without a PCM surface (sites alone) counts as none here
        n_surf=getattr(run.env, 'ngrids', None),
        density_fitted=run.declaration.realization != 'isdf')
    total = require_excited_step_fits(estimate, run.max_memory, nranks)
    log(f'excited-state step: about {total:.3g} GB a rank over {nranks} '
        f'rank(s) (' + ', '.join(f'{k} {v:.3g}' for k, v in estimate.items())
        + f'; GB), max_memory {run.max_memory / MB_PER_GB:.3g} GB')
    return estimate


def _run_stages(run, store, declaration, stages, out):
    """`run_tadf`'s stages, in order, into `out`."""
    rechecked(run, stages)
    walk_again(run, stages)
    later = [s for s in stages if s != 's0']
    if ('s0' in stages or (later and store.has('s0'))
            or (later and declaration.policies.r0 == 'input')):
        out['s0'] = flag_scfs(run, 's0', ground_minimum)
    elif later:
        raise StageRefused('every later stage needs R0: run s0 first')
    for name in STAGE_ORDER[1:]:
        if name not in stages:
            continue
        log(f'===== {name} =====')
        if name == 'vert':
            out[name] = flag_scfs(run, name, functools.partial(
                vertical, walks_next='s1' in stages))
        else:
            out[name] = flag_scfs(run, name, STAGES[name])
        if name == 't1' and store.has('t1'):
            # after the stage's own flags are in its record
            out[name] = adiabatic(run)
