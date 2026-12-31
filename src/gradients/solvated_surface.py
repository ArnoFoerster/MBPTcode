"""An equilibrium-solvated state as a potential-energy surface
(src.gradients.surface.PotentialEnergySurface), for optimizations and walks.

The surface is G_eq of src.environments.solvation_loop: at every geometry a medium
(src.environments.reaction_field) and a state model (src.gradients.state_models,
src.gradients.adc.ee_state_model) are built by the caller's factories, the loop
equilibrates the state with its own relaxed density, and the force is
solvation_loop.force. A minimum of this surface is the solvated structure an
emission (solvation_loop.vertical_energies there) or an adiabatic energy
(differences of G_eq at each state's own minimum) is taken at.

    surface = SolvatedSurface(mol, make_field, make_state, label='S1 toluene')
    mol_min, info = optimize.relax(surface, mol, nudge=0)

make_field(mol) -> a ReactionField around mol; make_state(mol, field) -> a
fresh state model; make_ground(mol, field) -> a fresh S0 model of the same
method (None where the surface's model freezes nothing). Between geometries the surface carries the last converged
charges as the next loop's start, each on the cavity site it was found on
(`solvation_loop.carried`, by the field's site keys; a site the cavity gained
starts from S0's charge there: out of equilibrium from S0's loop at this
geometry, for a model that freezes its surface from an S0 loop run there,
from zero otherwise),
and an excited root by the overlap of its AO transition amplitudes
(state.y_follow, eeADC.ee_follow.FollowedRoot), so a walk stays on one state,
and an ADC(2) model's roots as the next geometry's fold start
(state.fold_start). Only these carry over (with the surface key and the flag
log below): `last` (mol, field, state model, loop result) holds the latest
geometry's evaluation, which commit, mean_field and refreeze read, and
`last_ground` (S0's model and loop out of equilibrium, below) the S0 loop the
force reads; both are dropped when the next geometry's evaluation starts, so
a walk holds one step's models at a time.
A loop that does not converge warns and returns its last cycle
(solvation_loop.SolvationNotConverged); every evaluation whose loop, state
model or force carried a numerical flag is logged in `flags` ({'coords':
Bohr, 'flags': names, 'messages': texts} per evaluation), and `flags_at(mol)`
returns the names logged at one geometry, so a record built on a walk's last
geometry says which caveats it stands on.

A state model whose surface is fixed by an object it carries (`surface_key`,
a GW-BSE model's chain: gradients.gwbse.state_model) is built in S0's
equilibrium charges (`solvation_loop`, "Frozen surfaces"): where its loop has
no charges to start from -- the first geometry, the first geometry of a
refrozen surface, a cavity that shares no site with the last one -- the
surface runs
S0's loop there first (`make_ground`, the same loop settings) and starts
from its charges; on a cavity that kept some sites and gained others, the
kept sites start from the carried charges and the gained ones from S0's
loop there, which stops at LOOP_FILL_Q where the model's surface is frozen
already (a surface still to be frozen is frozen in converged charges);
without make_ground the loop refuses a model whose first
call would freeze its surface. Such a model must stay on that one
surface: make_state then moves the first model
(`reference.at(mol, make_scf, field.transition_environment())`)
and a model on another surface is refused before its loop runs. The loop at
the surface's first geometry may rebuild the model's surface there, where
the loop's own charges no longer match what the first call froze
(`solvation_loop`, A surface lost at one geometry); the surface is the
rebuilt one from there on. The loops at later geometries do not: a walk's
refusal goes to the walker. The walkers'
accepted steps (gradients.surface.commit) reach the model's own
`commit(mol)`, which moves a chain's conventions and followed state there.
A walk's converged geometry (gradients.surface.confirm) is not confirmed where
the loop there did not converge ('solvation_loop_not_converged': its force
was taken on the loop's last cycle), and reaches the model's own
`confirm(mol)` (ADC(2): the fold's full completeness check there); the flags
are logged at that geometry and returned.

Refreeze (`refreeze(mol)`, the outer loop of `optimize.relax(...,
refreeze=1)`): a model on a surface of its own is rebuilt at `mol` by its
`refrozen(mol, lr_environment)` (a GW-BSE model: a fresh chain, built at
`mol` in S0's equilibrium charges there, exactly as the model of a
vertical energy there is), and the new surface moves that model to every
later geometry. A walk keeps the old surface, whose minimum stands where the
rebuilt one gives none, so the old one drops its working arrays first
(`release_work`), and the new one holds the old model only until its own is
built. It starts its first loop from S0's charges at `mol`, as a
vertical's loop does, and carries the followed root (ADC(2)'s `y_follow`) over.
A surface built on given start charges (`kept_start`: a branch of the loop
S0's charges do not lead to) starts it from its own last charges instead, or
the refrozen surface would fall back to the other branch. A surface whose model
carries no `surface_key` -- HF, MP2 and ADC(2), which freeze nothing (an
ADC(2) root followed by overlap is matched at every geometry, not frozen),
and the GW-BSE reference -- is its own refreeze.

Out of equilibrium (`noneq=True`, with make_ground(mol, field) -> the
ground state's model): the surface is G_neq(X | S0) of the loop, X in the
slow charges of S0's own equilibrium at every geometry. Each geometry runs
S0's equilibrium loop first (its charges warm-started from the last
geometry's, at the loop's full tolerances), then X's loop in S0's slow
charges (`solvation_loop.slow_charges`), started at a surface's first
geometry from S0's equilibrium charges; the force is
`solvation_loop.force_neq`, which carries the response of S0's loop. The
ground state's model freezes nothing, or on the dRPA ground state its ground
chain at its first geometry; a refreeze rebuilds X's model only.

The one-shot state-specific scheme (`one_shot=True`, with make_ground): the
surface is the free energy of `gradients.gwbse.one_shot_solvation`, a GW-BSE
state solved once in the equilibrium charges of S0 with the reaction field of
its unrelaxed density added, or on the dRPA ground state G_0 itself. S0 is
the reference on its own energy there (make_ground), whichever ground state the
state's model stands on. Each geometry runs its equilibrium loop as out of
equilibrium, at the loop's full tolerances (Omega is first order in the
charges), and no loop on the state: the model answers `one_shot(ground, field,
ground_loop, flags)`, the scheme's record, and `one_shot_force` of the same
arguments, (F, info). The evaluation's `last['result']` is S0's loop with G as
its energy and the record as its `info`, the force's under 'force'. Freezing,
following, refreezing and the checkpoint are those of every surface here.

A loop tied to the gradient. With `numerics.solvent.loop_force_fraction`
set (f, 1/3 in production) a geometry's loop stops at the first cycle whose
estimated force error is at most f times the current gradient (max |dG/dR|
of the last force this surface took), at least one cycle in
(`solvation_loop.equilibrate`'s stop), and only once that cycle's largest
charge change is at most LOOP_TIED_Q_FLOOR: an early stop leaves G dependent
on the loop's start charges, and above that floor by more than the energy
steps a walk compares near its minimum (a fixed offset at every trial of one
point, however short the step); the loop is then converged at that
criterion and its force is taken without a warning. The estimate is kappa
times `solvation_loop.residual_force`, the cycle's charge residual's direct
electrostatic force; kappa >= 1 is measured once per surface, at its first
gradient: that loop runs to the full tolerances and the force taken at its
first cycle against the converged one gives the ratio of the true error to
the estimate (the state's own response to the charges is in the first, not
in the second: 5-12 for an ADC(2) singlet, below 1 for Hartree-Fock). The
full tolerances (`loop_tol_q`, `loop_tol_energy`) hold for the first
gradient of every surface (a refreeze's too), for any force below
`final_grad_max` (the walk's convergence bar, so the gradient its final test
reads is a fully converged loop's), and again when the force a tied loop
gave is so much smaller than the gradient the loop was tied to that the
estimate exceeds f times it: the loop is then continued from its charges to
the bar of the new force (or the full tolerances below `final_grad_max`) and
the force taken again. Every gradient's loop is logged in `loop_log`
({'coords', 'mode' ('full', 'calibration' or 'tied'), 'cycles', 'bar',
'estimate', 'kappa', 'continued', 'densities'), a loop not tied to the gradient as
'full', one log for a walk and its refreezes. 'densities' says whether the
state's relaxed densities were evaluated at that gradient's call:
'not evaluated' for a gas step of a state that leaves them out (ADC2State,
`defer_densities`: no charges read them and its force builds its own), else
'evaluated'; an energy evaluation, which the walk drivers make at the
geometry the walk returns (converged or stopped at its step cap), always
evaluates them. A
finite-difference Hessian takes its forces on `untied()`, the same surface
with every loop to the full tolerances: a displaced force lies above
`final_grad_max` and a tied loop would let it miss by up to f of itself,
which the difference of two displaced forces does not cancel.

A loop checkpoint. `checkpoint=path` keeps the loop of the surface's FIRST
evaluation (`solvation_loop.equilibrate`'s checkpoint, written after every
cycle and resumed from when present), so a force taken directly on the
surface, whose one loop is the whole computation, survives a stop: a relaunch of
the same call resumes at the cycle it stopped in. The S0 loop that seeds or
(out of equilibrium) fixes the slow charges keeps its own beside it
(`solvation_loop.start_checkpoint(path, 'ground')`), so a relaunch solves
it once more in its converged charges and the state's loop starts from the
same charges to the bit. A checkpoint written for another loop (geometry,
cavity, state, start, tolerances) is refused, never resumed. Later
evaluations keep none, and a loop tied to the gradient (`loop_force_fraction`)
cannot keep one. The surface never removes the files: the caller that holds
the result does (`stages.Run.drop_loop_checkpoints`).

A checkpoint. A walk's checkpoint keeps this surface's record (`to_record`):
the frozen chain of the model it moves (`ExcitedStateChain.to_record`), the
orbitals of the mean field that chain was built on, the dRPA ground chain an
excited state stands on beside it (`ground_half`, frozen on the same mean
field), the ground chain of S0's own models with its orbitals where they
freeze one (`ground_surface`), the fit frames and pair layout of the models'
SCFs (`SurfaceFrames`), and what the loop carries from
one geometry to the next (the start charges with their site keys, the gradient
scale and kappa), whether the surface was built on given start charges
(`kept_start`), the followed root and the roots' fold start of an ADC(2)
model (`follow`).
A surface built afresh and handed that record (`restore`) takes all of it in
at its first evaluation, so a resumed walk goes on on the surface it stood
on, its conventions those frozen where the walk froze them, never decided
again where it resumes. A model without a frozen chain (HF, MP2, ADC(2))
writes the record without the chain: what the loop and the model carry from
one geometry to the next, so that a resumed walk is the uninterrupted walk.
It writes none before it has carried anything. The record keeps the hash of
the model's and the frozen chain's identities and of the medium
(`model_hash`), which is what the surface's `identity` names: a force cache
or a walk checkpoint tells the surface of one reference from another's by
it, and a surface handed a record answers the record's before its first
evaluation. A record written before the ground chains were kept is read too:
each missing one is built again at the reference it was frozen at and flagged
('ground_chain_not_recorded'). The recorded mean field answers one Fock matrix,
the check of its orbitals: over ranks its fit is divided as an SCF's is, and
dropped once the chains stand (`_recorded_chain`).
"""
import copy
import gc

import numpy as np

from src.Base.factorization.distributed_df import distributed_fock, release_distributed
from src.Base.factorization.isdf_jk import FrozenFrames, frozen_frames, frozen_pair_layout
from src.Base.geometry.geometry import molecule_at
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import LOOP_FILL_Q, LOOP_TIED_Q_FLOOR
from src.Base.numerics.numerics import required_numerics
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.utils.record_io import record_class, record_hash
from src.Base.utils.timing import stage as timed_stage
from src.environments import solvation_loop as sl
from src.environments.pcm_second_derivatives import HeldSlowCurvature
from src.gradients.reference_mean_field import recorded_scf_fit
from src.gradients.solvated_hessian import solvated_hessians
from src.gradients.surface import PotentialEnergySurface, adopt_admitted


class SolvatedSurface(PotentialEnergySurface):
    """See the module docstring. loop_kw go to solvation_loop.equilibrate;
    final_grad_max (Ha/Bohr): the walk's convergence bar on max |dG/dR|,
    required when the loop is tied to the gradient; make_ground(mol, field):
    the ground state's model (its loop seeds a frozen model's first loop);
    noneq: G_neq(X | S0) in place of G_eq, which needs make_ground;
    one_shot: the one-shot state-specific scheme in place of the state's loop,
    which needs make_ground too;
    start_charges: the first loop's start (a branch a loop from several starts
    chose, `solvation_loop.equilibrate_starts`); start_keys: the site keys
    they were found on (None: the sites of mol0's cavity), by which they are
    carried to the first geometry evaluated, a walk's start displaced from
    mol0 as a rule; None: the default start; checkpoint: a path, the loop checkpoint of the first evaluation (module
    docstring, A loop checkpoint); None: none."""

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'mean_field', 'to_record', 'hessian', 'hessians'})

    #: What the charges do in `hessian` (`solvated_hessian`): 'equilibrium', the
    #: derivative of this surface's force, or 'fast', the orientational
    #: charges held, for vibrational spectra.
    hessian_response = 'equilibrium'

    #: Whether this is a surface of G_fast (`held_slow`), and the slow charges
    #: it holds with their site keys, found at its first evaluation.
    holds_slow, _held_slow = False, None

    #: Whether that energy has the held charges' own term (`held_slow`).
    _slow_self_energy = True

    def __init__(self, mol0, make_field, make_state, label='solvated state',
                 make_ground=None, final_grad_max=None, noneq=False,
                 start_charges=None, start_keys=None, checkpoint=None,
                 rebuild=None, one_shot=False, **loop_kw):
        self.mol0 = mol0
        # () -> this surface as it was built, on state models of its own
        # (`unevaluated_twin`)
        self._rebuild = rebuild
        self._checkpoint = None if checkpoint is None else str(checkpoint)
        self.make_field, self.make_state = make_field, make_state
        self.make_ground = make_ground
        if noneq and make_ground is None:
            raise ValueError(f'{label}: a surface out of equilibrium needs '
                             'make_ground, the ground state\'s model')
        if one_shot and (noneq or make_ground is None):
            raise ValueError(f'{label}: the one-shot scheme stands in the '
                             "ground state's equilibrium charges: it needs "
                             'make_ground and has no non-equilibrium surface')
        self.noneq, self.one_shot = noneq, bool(one_shot)
        self._q_ground, self._q_ground_keys = None, None
        self.last_ground, self.last_slow = None, None
        self._label = label
        self.final_grad_max = final_grad_max
        self.loop_kw = loop_kw
        # the tie to the gradient (module docstring): max |F| of the last
        # force, kappa, and the first cycle's (estimate, force) it is measured on
        self._scale = None
        self._kappa = None
        self._probe = None
        self.loop_log = []
        self._q = None if start_charges is None else np.array(start_charges, float)
        # the site keys the carried charges stand on (None: mol0's own sites)
        self._q_keys = _keys(start_keys)
        #: Whether this surface was built on given start charges, whose branch
        #: a refreeze keeps (module docstring, Refreeze).
        self.kept_start = start_charges is not None
        self.y_follow = None
        # an ADC(2) model's last roots, the next geometry's fold start
        self.fold_start = None
        self.last = None
        # the state models of the last evaluation, a failed one's too, whose
        # arrays `release_work` drops
        self._models = []
        self._surface_key = None
        self.flags = []
        self._untied = False
        # inside total_gradient: the call is a step of a walk
        self._stepping = False
        # a record handed by `restore`, taken in at the first evaluation
        self._restoring = None
        # the dRPA ground chain the state stands on beside `_surface_key`,
        # and its models' SCF frames, which outlive a failed evaluation
        self._ground_half = None
        self._frames = None
        # the SCF frames of the ground state's models (`_ground_model`), the
        # chain they stand on (None where they freeze none), and what a
        # restored record hands them before their first SCF
        self._ground_frames = None
        self._ground_key = None
        self._ground_held = None
        # the followed root and fold start a restored record hands the model
        self._follow_held = None
    def _carried(self, mol, field, fill):
        """The carried charges on `field`'s sites (`solvation_loop.carried`),
        S0's charges `fill` on the sites the cavity gained. Start charges
        given with no site keys stand on mol0's cavity: they are taken as
        they are at mol0, and by its site keys anywhere else; those of another
        size are left out."""
        if self._q is None:
            return None
        if self._q_keys is None:
            here = np.array_equal(mol.atom_coords(), self.mol0.atom_coords())
            found_on = field if here else self.make_field(self.mol0)
            if self._q.size != found_on.nsites:
                return None
            if not here:
                self._q_keys = found_on.site_keys()
        return sl.carried(self._q, self._q_keys, field, fill=fill)

    def _gains_sites(self, field):
        """Whether `field`'s cavity has a site the carried charges were not
        found on."""
        if self._q_keys is None:
            return False
        return not np.isin(field.site_keys(), self._q_keys).all()

    def _log_flags(self, mol, flags):
        if flags:
            self.flags.append(dict(
                coords=mol.atom_coords().tolist(),
                flags=sorted({f['flag'] for f in flags}),
                messages=[f['message'] for f in flags]))

    def flags_at(self, mol):
        """The flag names logged at the nuclei of `mol` (module docstring)."""
        x = mol.atom_coords().tolist()
        return sorted({name for entry in self.flags if entry['coords'] == x
                       for name in entry['flags']})

    def untied(self):
        """A twin of this surface on which every loop runs to its full
        tolerances, for the forces of a finite-difference Hessian (module
        docstring). It shares this surface's flags and loop log; its charges,
        roots and gradient scale move on the twin alone."""
        twin = copy.copy(self)
        twin._untied = True
        return twin

    def _refuse_one_shot(self, what):
        """Refuse `what`, which reads the state's own loop, in the one-shot
        scheme: without this it would leave out the reaction field of the
        excitation, which that scheme adds outside the loop."""
        if self.one_shot:
            raise NotImplementedError(
                f'{self._label}: {what} of the one-shot state-specific scheme '
                'is not built, its reaction-field term has a force alone; '
                'take it in an equilibrium scheme-B loop')

    def held_slow(self, self_energy=True):
        """The untied twin of this surface on G_fast (`solvation_loop`, Held
        slow charges). Its first evaluation is the equilibrium loop, whose
        slow charges it holds from there on: G_fast and its force are G_eq's at
        that geometry. Its record keeps them.

        self_energy: False leaves the charges' own term out of the later
        evaluations (`solvation_loop.force_held_slow`), for finite
        differences, which add its curvature (`slow_self_hessian`)."""
        self._refuse_one_shot('the energy in held slow charges')
        if self.noneq:
            raise NotImplementedError(
                f'{self._label}: the slow charges held are those of the '
                "state's own equilibrium, not of S0's")
        twin = self.untied()
        twin.holds_slow, twin._held_slow = True, None
        twin._slow_self_energy = bool(self_energy)
        return twin

    def slow_self_hessian(self, mol):
        """(natm, natm, 3, 3), the second derivative of the held charges' own
        term at `mol`, the geometry they were found at."""
        if self.last is None or not np.array_equal(
                self.last['mol'].atom_coords(), mol.atom_coords()):
            self._solve(mol)
        return lockstep(HeldSlowCurvature(
            self.last['field'], self.last['result'].dm_eff).slow_self())

    def unevaluated_twin(self):
        """This surface as it was built, not yet evaluated, to take a record
        in beside this one (`restore`); None where it was built without
        `rebuild`. It has state models of its own: `make_state` keeps the first
        model it built and moves it, so two surfaces on one `make_state` cannot
        stand on two chains. It shares this surface's flags and loop log."""
        if self._rebuild is None:
            return None
        twin = self._rebuild()
        twin.flags, twin.loop_log = self.flags, self.loop_log
        return twin

    def _fraction(self, state):
        """f of the tie to the gradient, or None for a loop to its tolerances
        alone (module docstring)."""
        if self._untied:
            return None
        numerics = sl.loop_numerics(state, self.loop_kw.get('numerics'))
        f = required_numerics(numerics, 'the solvated surface').solvent.loop_force_fraction
        if f is not None and self.final_grad_max is None:
            raise ValueError(f'{self._label}: a loop tied to the gradient needs the '
                             "walk's convergence bar (final_grad_max), below which "
                             'every loop runs to its full tolerances')
        return f

    def _tied(self, field, bar, seen):
        """The stop criterion of a loop tied to `bar` (Ha/Bohr); `seen` holds
        the last estimate."""
        def stop(cycle, q, q_new, r):
            seen[:] = [self._kappa * sl.residual_force(field, r.dm_eff, q, q_new)]
            dq = float(np.max(np.abs(q_new - q))) if q.size else 0.0
            return seen[0] <= bar and dq <= LOOP_TIED_Q_FLOOR
        return stop

    def _calibrating(self, state, field):
        """A criterion that never stops, and at the first cycle keeps the
        estimate and the force taken there (module docstring)."""
        def stop(cycle, q, q_new, r):
            if cycle == 1:
                est = sl.residual_force(field, r.dm_eff, q, q_new)
                with timed_stage(None, 'loop_calibration_force'):
                    F = self._force(state, field, sl.LoopResult(
                        energy=r.energy, q=q, converged=True), None)
                self._probe = (est, F)
            return False
        return stop

    def _force(self, state, field, r, flags):
        """The force of this surface's G at the loop `r` of `state`."""
        if self.one_shot:
            F, info = state.one_shot_force(self.last_ground['state'], field,
                                           self.last_ground['result'], flags)
            r.info['force'] = info
            return F
        if self.holds_slow and self.last_slow is not None:
            return sl.force_held_slow(state, field, r, self.last_slow[0],
                                      flags, self._slow_self_energy)
        if not self.noneq:
            return sl.force(state, field, r, flags)
        return sl.force_neq(state, self.last_ground['state'], field, r,
                            self.last_ground['result'], flags,
                            self.loop_kw.get('numerics'))

    def _ground_loop(self, mol, field, checkpoint=None):
        """S0's equilibrium loop at `mol` (module docstring): (slow, q0 for
        X's loop at a surface's first geometry). checkpoint: its path."""
        model = self._ground_model(mol, field)
        q0 = sl.carried(self._q_ground, self._q_ground_keys, field)
        g = sl.equilibrate(model, field, q0=q0, **kept(checkpoint), **self.loop_kw)
        self._ground_key = getattr(model, 'surface_key', None)
        self._log_flags(mol, g.flags)
        self._q_ground, self._q_ground_keys = g.q, field.site_keys()
        self.last_ground = dict(state=model, result=g)
        return sl.slow_charges(field, g.dm_eff), g.q

    def _one_shot_loop(self, state, field):
        """S0's loop of this geometry as the evaluation's result, G of the
        one-shot scheme its energy (module docstring)."""
        if not hasattr(state, 'one_shot'):
            raise ValueError(f'{self._label}: the one-shot scheme is a GW-BSE '
                             f"state's; {type(state).__name__} has none")
        loop, flags = self.last_ground['result'], []
        record = state.one_shot(self.last_ground['state'], field, loop, flags)
        # S0's own flags are logged with its loop (`_ground_loop`)
        return sl.LoopResult(**dict(vars(loop), info=record, flags=flags,
                                    energy=record['equilibrium']['G']))

    def _solve(self, mol, calibrate=False):
        mol = self.mol0 if mol is None else mol
        # the last geometry's models and arrays are released before this one's
        # are built (module docstring)
        self._release_arrays()
        self.last, self.last_ground, self._models = None, None, []
        # an abandoned mean field is a reference cycle, and numpy-sized
        # garbage never wakes the cyclic collector
        gc.collect()
        # the first evaluation's loops alone keep a checkpoint
        path, self._checkpoint = self._checkpoint, None
        ground_path = sl.start_checkpoint(path, 'ground')
        field = self.make_field(mol)
        slow, q_ground = (self._ground_loop(mol, field, ground_path)
                          if self.noneq or self.one_shot else (None, None))
        if self._held_slow is not None:
            lost = []
            slow = sl.held_slow(field, sl.carried_slow(
                *self._held_slow, field, lost), self._slow_self_energy)
            self._log_flags(mol, lost)
        state = self.make_state(mol, field)
        self._models.append(state)
        if self._restoring is not None:
            self._take_in(state)
        self._frames = getattr(state, 'scf_frames', None)
        if self._follow_held is not None:
            self._carry_follow(state)
        key = getattr(state, 'surface_key', None)
        if self._surface_key is not None and key is not self._surface_key:
            raise ValueError(
                f'{self._label}: make_state returned a model on another surface '
                '(its surface_key is not the first geometry\'s): build the model '
                'once and move it, make_state = lambda m, f: reference.at(\n'
                'm, make_scf, f.transition_environment())')
        # a gradient's step in the gas phase: no charges read the state's
        # relaxed densities, so a state that can leave them out does
        # (ADC2State.defer_densities)
        deferred = bool(self._stepping and not field.nsites
                        and hasattr(state, 'defer_densities'))
        if deferred:
            state.defer_densities = True
        if self.y_follow is not None and hasattr(state, 'y_follow'):
            state.y_follow = self.y_follow
        if self.fold_start is not None and hasattr(state, 'fold_start'):
            state.fold_start = self.fold_start
        if self.one_shot:
            r, tie = self._one_shot_loop(state, field), None
        else:
            r, tie = self._state_loop(mol, field, state, slow, q_ground, path,
                                      ground_path, calibrate)
        self._log_flags(mol, r.flags)
        self._q, self._q_keys = r.q, field.site_keys()
        if self.holds_slow and self._held_slow is None:
            self._held_slow = (sl.slow_charges(field, r.dm_eff)[0],
                               field.site_keys())
        if getattr(state, 'y_follow', None) is not None:
            self.y_follow = state.y_follow
        if getattr(state, 'fold_start', None) is not None:
            self.fold_start = state.fold_start
        if self._surface_key is None:
            self._surface_key = getattr(state, 'surface_key', None)
            self._ground_half = getattr(state, 'ground_half', None)
        self.last = dict(mol=mol, field=field, state=state, result=r, tie=tie,
                         densities='not evaluated' if deferred else 'evaluated')
        # S0's model that only gave start charges goes
        self._models = [held['state'] for held in (self.last_ground, self.last)
                        if held is not None]
        return field, state, r

    def _state_loop(self, mol, field, state, slow, q_ground, path, ground_path,
                    calibrate):
        """(result, tie to the gradient) of the state's own loop at `mol`, in
        the slow charges `slow` of a surface out of equilibrium: its start, S0's
        loop where one seeds it, and its stop criterion (module docstring)."""
        q0 = self._carried(mol, field, q_ground)
        if q0 is None:
            q0 = q_ground
        gained = q_ground is None and q0 is not None and self._gains_sites(field)
        if (q0 is None or gained) and self.make_ground is not None and (
                getattr(state, 'freezes_on_first_call', False)
                or getattr(state, 'surface_key', None) is not None):
            # S0's equilibrium charges here (module docstring): the start, or
            # the start on the sites the cavity gained
            model = self._ground_model(mol, field)
            # start charges alone, on a surface frozen before: loosely; not
            # on an untied twin, whose every loop is full, and a loop that
            # keeps a checkpoint takes no criterion of its caller
            fills = (gained and ground_path is None and not self._untied
                     and not getattr(state, 'freezes_on_first_call', False))
            seed = sl.equilibrate(model, field, stop=_filled if fills else None,
                                  **kept(ground_path), **self.loop_kw)
            self._ground_key = getattr(model, 'surface_key', None)
            self._log_flags(mol, seed.flags)
            q0 = seed.q if q0 is None else self._carried(mol, field, seed.q)
        f = self._fraction(state)
        stop, tie = None, None
        if f is not None and self._kappa is None and calibrate:
            stop, tie = self._calibrating(state, field), dict(mode='calibration')
        elif f is not None and self._kappa is None:
            tie = dict(mode='full')
        elif f is not None:
            tied = self._scale is not None and self._scale >= self.final_grad_max
            bar = f * self._scale if tied else None
            seen = []
            stop = self._tied(field, bar, seen) if tied else None
            tie = dict(mode='tied' if tied else 'full', bar=bar, seen=seen,
                       fraction=f)
        if path is not None and stop is not None:
            raise ValueError(f'{self._label}: a loop tied to the gradient '
                             'keeps no checkpoint (its stop criterion would '
                             'not be known to a resumed loop): run it '
                             'without one or with loop_force_fraction None')
        # at the surface's first geometry its model may rebuild the surface
        # the loop's charges cannot read (solvation_loop, A surface lost at
        # one geometry); every later geometry stands on that one
        r = sl.equilibrate(state, field, slow=slow, q0=q0, stop=stop,
                           refreeze=self._surface_key is None,
                           **kept(path), **self.loop_kw)
        self.last_slow = slow
        return r, tie

    def total_energy(self, mol=None, mf=None):
        return self._solve(mol)[2].energy

    def total_gradient(self, mol=None, mf=None):
        self._stepping = True
        try:
            field, state, r = self._solve(mol, calibrate=True)
        finally:
            self._stepping = False
        flags = []
        F = self._force(state, field, r, flags)
        tie = self.last['tie']
        if tie is not None:
            r, F = self._tie_to(F, field, state, r, tie, flags)
        elif not self._untied:
            self._log_loop(r, {})
        self._log_flags(self.last['mol'], flags)
        if getattr(state, 'y_follow', None) is not None:
            self.y_follow = state.y_follow
        info = dict(r.info or {})
        diag = dict(cycles=len(r.history), polarization=r.polarization)
        if 'omega' in info:
            diag['omega'] = info['omega']
        if 'force' in info:
            diag['state_mixing'] = info['force']['mixing']
            # the one-shot scheme on a dRPA ground state, in Hartree
            diag.update({k: v for k, v in (
                ('cross', info.get('cross')),
                ('ground_polarization',
                 info['force'].get('ground_polarization'))) if v is not None})
        return F, r.energy, diag

    def hessian(self, mol=None, mf=None):
        """(d2G/dR dR (natm, natm, 3, 3), G_eq, diagnostics), analytic
        (`solvated_hessian`), on a loop run to its full tolerances;
        diagnostics['dipole_derivative'] gives infrared intensities. Refused out
        of equilibrium and in the one-shot scheme."""
        return self.hessians(mol, (self.hessian_response,))[
            self.hessian_response]

    def hessians(self, mol, responses):
        """{response: `hessian` with the charges answering so} at `mol`, off
        one loop and one response of the state."""
        if self.holds_slow:
            raise NotImplementedError(
                f'{self._label}: a surface in held slow charges has forces; '
                "its Hessian is the equilibrium surface's, response 'fast'")
        self._refuse_one_shot('the analytic Hessian')
        if self.noneq:
            raise NotImplementedError(
                f'{self._label}: the analytic Hessian is that of G_eq; the '
                'response of the ground state\'s slow charges is not '
                'differentiated twice')
        tied, self._untied = self._untied, True
        try:
            field, state, r = self._solve(mol)
        finally:
            self._untied = tied
        numerics = sl.loop_numerics(state, self.loop_kw.get('numerics'))
        out = solvated_hessians(state, field, r, numerics, responses)
        return {response: (hess, r.energy, diagnostics)
                for response, (hess, diagnostics) in out.items()}

    def _tie_to(self, F, field, state, r, tie, flags):
        """(result, force) of a geometry whose loop is tied to the gradient:
        kappa measured on a calibration loop, a tied loop continued where its
        estimate exceeds f times its own force or that force is below
        final_grad_max, and the gradient scale and the log updated (module
        docstring)."""
        g = float(np.max(np.abs(F)))
        if tie['mode'] == 'calibration' and self._probe is not None:
            est, F1 = self._probe
            self._probe = None
            miss = float(np.max(np.abs(F1 - F)))
            self._kappa = max(1.0, miss / est) if est > 0 else 1.0
            tie = dict(tie, kappa=self._kappa)
        elif tie['mode'] == 'tied' and r.stopped_early:
            final = g < self.final_grad_max
            est = tie['seen'][0]
            if final or est > tie['fraction'] * g:
                bar = None if final else tie['fraction'] * g
                seen = []
                stop = None if final else self._tied(field, bar, seen)
                again = sl.equilibrate(state, field, slow=self.last_slow,
                                       q0=r.q, stop=stop, **self.loop_kw)
                again.history = r.history + again.history
                r = again
                self._q = r.q
                self.last['result'] = r
                F = self._force(state, field, r, flags)
                g = float(np.max(np.abs(F)))
                tie = dict(tie, mode='tied' if stop else 'full', bar=bar,
                           seen=seen or tie['seen'], continued=True)
        self._scale = g
        self._log_loop(r, tie)
        return r, F

    def _log_loop(self, r, tie):
        """The `loop_log` entry of the gradient's loop r at the last geometry;
        tie: its tie to the gradient, empty for a loop not tied to it."""
        seen = tie.get('seen') or [None]
        self.loop_log.append(dict(
            coords=self.last['mol'].atom_coords().tolist(),
            mode=('calibration' if tie.get('mode') == 'calibration'
                  else 'tied' if r.stopped_early else 'full'),
            cycles=len(r.history), bar=tie.get('bar'),
            estimate=seen[-1] if r.stopped_early else None,
            kappa=self._kappa, continued=bool(tie.get('continued')),
            densities=self.last['densities']))

    def mean_field(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        if self.last is None or self.last['mol'] is not mol:
            self._solve(mol)
        st = self.last['state']
        hf = getattr(getattr(st, 'mp2', st), 'hf', st)
        return mol, hf.mf

    def commit(self, mol):
        """A walk accepted `mol` (gradients.surface.commit): the state model
        built last hears it (module docstring); one that follows nothing has
        no commit."""
        state = None if self.last is None else self.last['state']
        accept = getattr(state, 'commit', None)
        if accept is not None:
            accept(mol)

    def pin_qp_switches(self, mol):
        """The quasiparticle switches the state model built last made at
        `mol`, pinned (gradients.surface.pin_qp_switches); none for a model
        without them. The surface evaluates its next geometry afresh."""
        state = None if self.last is None else self.last['state']
        pin = getattr(state, 'pin_qp_switches', None)
        got = [] if pin is None else pin(mol)
        if got:
            self.last = None
        return got

    def qp_switches_at(self, mol):
        """The quasiparticle switches the state model built last made at
        `mol`, read only (gradients.surface.qp_switches_at); none for a model
        without them. The held evaluation stays."""
        state = None if self.last is None else self.last['state']
        read = getattr(state, 'qp_switches_at', None)
        return [] if read is None else read(mol)

    def lose_qp_branches(self, mol):
        """The followed branches the state model built last lost at `mol`,
        recorded (gradients.surface.lose_qp_branches); none for a model
        without them. The surface evaluates its next geometry afresh."""
        state = None if self.last is None else self.last['state']
        lose = getattr(state, 'lose_qp_branches', None)
        got = [] if lose is None else lose(mol)
        if got:
            self.last = None
        return got

    def confirm(self, mol):
        """Flags that the walk's converged geometry `mol` is not on the state
        followed (gradients.surface.confirm): 'solvation_loop_not_converged'
        (or 'solvation_loop_stopped') where the loop there did not converge,
        so its force was taken on the loop's last cycle, then the state
        model's `confirm(mol)` on its evaluation at `mol` (made again when
        the last evaluation was elsewhere, as for a walk resumed at its
        minimum), logged at `mol`; empty for a converged loop of a model
        without one."""
        if self.last is None or not np.allclose(
                self.last['mol'].atom_coords(), mol.atom_coords(), rtol=0, atol=1e-12):
            self._solve(mol)
        flags = []
        r = self.last['result']
        if not r.converged:
            # the force there was taken on the loop's last cycle, not on its
            # converged charges: that minimum is not one of G_eq
            flags.append(next(
                (f for f in r.flags if f['flag'] in (
                    'solvation_loop_not_converged', 'solvation_loop_stopped')),
                {'flag': 'solvation_loop_not_converged',
                 'message': f'{self._label}: the solvation loop at the walk\'s '
                            f'converged geometry did not converge'}))
        check = getattr(self.last['state'], 'confirm', None)
        if check is not None:
            flags += list(check(mol))
        self._log_flags(mol, flags)
        return flags

    def release_work(self):
        """Drop the arrays the last evaluation keeps for a further question
        at its geometry: the forward passes and factors of its state models
        (`GWBSEState.release_work`). `last`, the record and the identity stay
        as they are; a geometry asked again is evaluated again."""
        self._release_arrays()
        gc.collect()

    def _release_arrays(self):
        """`release_work` of every model of the last evaluation, whether it
        ended or was refused on the way (`_models`): the chains they share
        with the next geometry's hold the arrays."""
        for model in self._models:
            release = getattr(model, 'release_work', None)
            if release is not None:
                release()

    def refreeze(self, mol, mf=None):
        """This surface with its model's frozen conventions rebuilt at `mol`
        (module docstring); a surface not yet evaluated is evaluated at `mol`
        first, to learn which model it is on. This surface drops its working
        arrays (`release_work`). mf: not read; the loop converges its own
        mean field in its field."""
        if self.last is None:
            self._solve(mol)
        state = self.last['state']
        if getattr(state, 'surface_key', None) is None:
            return self
        self.release_work()
        make_scf, dressed = state.make_scf, state.lr_environment is not None
        # the model on this surface, let go once the new one is built from it
        old, built = [state], []

        def make_state(m, field):
            lr = field.transition_environment() if dressed else None
            if built:
                return built[0].at(m, make_scf, lr)
            built.append(old[0].refrozen(m, lr))
            old.clear()
            return built[0]
        out = SolvatedSurface(self.mol0, self.make_field, make_state,
                              label=self._label, make_ground=self.make_ground,
                              final_grad_max=self.final_grad_max,
                              noneq=self.noneq, one_shot=self.one_shot,
                              **self.loop_kw)
        if self.kept_start:
            out._q, out._q_keys, out.kept_start = self._q, self._q_keys, True
        out.y_follow = self.y_follow
        # a refreeze keeps S0's models, so a record of them not taken in yet
        # goes with them
        out._ground_held = self._ground_held
        # one flag and loop log for the walk and its refreezes (flags_at
        # reads both); kappa is measured again on the new surface
        out.flags = self.flags
        out.loop_log = self.loop_log
        return out

    def rebuild_repeats(self, mol):
        """Whether `refreeze(mol)`, for a refusal that names edge links alone,
        would freeze the model on the conventions that refused
        (`ExcitedStateChain.rebuild_repeats`). The new chain is built in the
        loop of the next evaluation, which does not know the refusal
        (`recovering_refusal`). False for a model without a frozen chain."""
        ask = getattr(self._surface_key, 'rebuild_repeats', None)
        return ask is not None and ask(mol, recovers=False)

    def to_record(self):
        """The record a walk's checkpoint keeps (module docstring, A
        checkpoint); None before the first evaluation, and for a model
        without a frozen chain that has carried nothing. A surface handed a
        record and not yet evaluated writes that record."""
        if self._restoring is not None:
            return self._restoring
        chain = self._surface_key
        chain = chain if hasattr(chain, 'to_record') else None
        state = None if self.last is None else self.last['state']
        frames = _frames_record(self._frames)
        follow = self._follow_record()
        if chain is None and frames is None and follow is None and self._q is None \
                and self._q_ground is None and self._scale is None \
                and self._kappa is None:
            return None
        # S0's models, or their record where none was built since a restore
        ground = self._ground_held or {
            'frames': _frames_record(self._ground_frames),
            'surface': (_chain_record(self._ground_key)
                        if hasattr(self._ground_key, 'to_record') else None)}
        record = {
            'class': f'{type(self).__module__}:{type(self).__qualname__}',
            'chain': None, 'chain_mean_field': None,
            'frames': frames,
            'ground_frames': ground['frames'],
            'ground_surface': ground['surface'],
            'loop': {'q': None if self._q is None else np.array(self._q, float),
                     'q_keys': _keys(self._q_keys),
                     'q_ground': (None if self._q_ground is None
                                  else np.array(self._q_ground, float)),
                     'q_ground_keys': _keys(self._q_ground_keys),
                     'scale': self._scale, 'kappa': self._kappa,
                     **({'kept_start': True} if self.kept_start else {})}}
        if follow is not None:
            record['follow'] = follow
        if self._held_slow is not None:
            q, keys = self._held_slow
            record['held_slow'] = {'q': np.array(q, float), 'keys': _keys(keys)}
        identify = getattr(state, 'identity', None)
        if chain is None and identify is not None:
            record['model_identity'] = record_hash(identify())
        model = self._model_hash()
        if model is not None:
            record['model_hash'] = model
        if chain is not None:
            record.update(_chain_record(chain))
            half = self._ground_half
            if half is not None:
                # frozen in the same call as the chain, on its mean field
                record['ground_half'] = {
                    'chain': half.to_record(),
                    'on_chain_factors': (half.factorization
                                         is chain.factorization)}
        return record

    def _follow_record(self):
        """What an ADC(2) model carries between geometries, as arrays and
        the nuclei they stand on (Bohr): the followed root's amplitude and
        the roots' fold start with its count of warm calls; None for a model
        that carries neither."""
        if self.y_follow is None and self.fold_start is None:
            return None
        y, fold = self.y_follow, self.fold_start
        return {'y_follow': None if y is None else {
                    'coords': np.array(y.mol.atom_coords(), float),
                    'T': np.array(y.T, float)},
                'fold_start': None if fold is None else {
                    'coords': np.array(fold[0].atom_coords(), float),
                    'T': np.array(fold[1], float), 'warm': int(fold[2])}}

    def restore(self, record):
        """Take `record` (`to_record` of the surface a walk stood on) in:
        the loop's carried values now, the chain and the SCF frames at the
        first evaluation (module docstring, A checkpoint). Refused on a
        surface already evaluated."""
        if self.last is not None or self._surface_key is not None:
            raise ValueError(f'{self._label}: a record is restored into a '
                             'surface before its first evaluation')
        held = record.get('held_slow')
        if self.holds_slow != (held is not None):
            raise ValueError(f'{self._label}: the record is one '
                             f'{"with" if held else "without"} held slow '
                             'charges, this surface is not')
        if held is not None:
            self._held_slow = np.array(held['q'], float), _keys(held['keys'])
        loop = record['loop']
        self._q = None if loop['q'] is None else np.array(loop['q'], float)
        self._q_keys = _keys(loop['q_keys'])
        self._q_ground = (None if loop['q_ground'] is None
                          else np.array(loop['q_ground'], float))
        self._q_ground_keys = _keys(loop['q_ground_keys'])
        self._scale, self._kappa = loop['scale'], loop['kappa']
        self.kept_start = bool(loop.get('kept_start', False))
        self._follow_held = record.get('follow')
        ground = {'frames': record.get('ground_frames'),
                  'surface': record.get('ground_surface')}
        self._ground_held = (ground if any(v is not None
                                           for v in ground.values()) else None)
        self._restoring = record
        return self

    def _ground_model(self, mol, field):
        """The ground state's model at `mol` (make_ground), its SCF on the
        frames its surface captured and on the chain it froze (a restored
        record's before its first SCF), kept for the record."""
        model = self.make_ground(mol, field)
        self._models.append(model)
        held, self._ground_held = self._ground_held, None
        if held is not None:
            _place_frames(model, held['frames'])
            if getattr(model, 'lacks_ground_chain', False):
                model.adopt_chain(self._held_ground_chain(model, held))
        self._ground_frames = getattr(model, 'scf_frames', None)
        self._ground_key = getattr(model, 'surface_key', None)
        return model

    def _held_ground_chain(self, model, held):
        """The chain S0's models of a restored surface stand on: the
        recorded one; for a record without it, the one a first call freezes
        where theirs did, at the reference of the recorded frames in no
        charges (here where the mean field has no frames), flagged."""
        if held['surface'] is not None:
            chain = _recorded_chain(held['surface'], model)
            release_distributed(chain.mf0)
            return chain
        frames = held['frames']['frames']
        mol = (model.mol if frames is None else
               molecule_at(model.mol, _frozen_frames(frames).reference))
        _flag_not_recorded(f'{self._label}: S0\'s', mol is not model.mol)
        field = self.make_field(mol)
        return model.ground_chain_frozen_at(
            mol, *field.operator(np.zeros(field.nsites)))

    def _carry_follow(self, state):
        """At the first evaluation of a restored surface: the recorded
        followed root and fold start become the surface's, on the nuclei
        they were taken at, and `_solve` hands them to the model."""
        held, self._follow_held = self._follow_held, None
        if held['y_follow'] is not None:
            y = held['y_follow']
            self.y_follow = state.followed_root(
                molecule_at(state.mol, y['coords']), y['T'])
        if held['fold_start'] is not None:
            f = held['fold_start']
            self.fold_start = (molecule_at(state.mol, f['coords']),
                               np.array(f['T'], float), int(f['warm']))

    @staticmethod
    def _same_declaration(record, state):
        """Refuse a record of a model without a frozen chain that was
        written under another declaration than the model built now (its
        `identity`): the walk would go on with forces of a surface it never
        took a step on."""
        held, identify = record.get('model_identity'), getattr(state, 'identity', None)
        if held is not None and identify is not None \
                and held != record_hash(identify()):
            raise RuntimeError(
                'the surface rebuilt from the checkpoint is not the one the walk '
                'stood on (its force identity differs): resume with the '
                'declaration the checkpoint was written under')

    def _take_in(self, state):
        """At the first evaluation of a restored surface: the recorded
        chain, rebuilt on the recorded orbitals of its mean field, becomes
        `state`'s (the model every later geometry moves), and the recorded
        SCF frames its mean fields'."""
        record = self._restoring
        self._same_declaration(record, state)
        _place_frames(state, record.get('frames'))
        held = record['chain']
        if held is None:
            self._restoring = None
            return
        chain = _recorded_chain(record, state)
        # a record older than the flag takes the replaced chain's: whether
        # its set is an admitted one (`adopt_admitted`)
        adopt_admitted(chain, getattr(getattr(state, 'chain', None),
                                      'qp_low_weight_outside', None))
        half = record.get('ground_half')
        if half is not None:
            own = half['chain']
            half = record_class(own['class']).from_record(
                own, state.mol, _no_scf, mf=chain.mf0,
                factorization=(chain.factorization if half['on_chain_factors']
                               else None))
        state.adopt_chain(chain, half)
        if getattr(state, 'lacks_ground_chain', False):
            _flag_not_recorded(f'{self._label}: the state\'s', True)
            state.rebuild_ground_half()
        # both halves have checked the mean field they share
        release_distributed(chain.mf0)
        self._surface_key = chain
        self._ground_half = getattr(state, 'ground_half', None)
        self._restoring = None

    def identity(self):
        """What a force of this surface is a force of (`surface_identity`):
        its class, whether it is out of equilibrium or of the one-shot
        scheme, and the hash of its model's identity with the frozen chain's
        (`_model_hash`). A surface
        handed a record answers that record's until its first evaluation, so
        a Hessian relaunched on its reference names its forces as the first
        run did. None before the first evaluation of a surface handed no
        record (or one written before records kept the hash): it has frozen
        nothing yet."""
        model = (self._model_hash() if self._restoring is None
                 else self._restoring.get('model_hash'))
        if model is None:
            return None
        held = ({} if self._held_slow is None else {'held_slow': record_hash(
            {'q': np.array(self._held_slow[0], float),
             'keys': _keys(self._held_slow[1]),
             'self_energy': self._slow_self_energy})})
        return {'class': f'{type(self).__module__}:{type(self).__qualname__}',
                'noneq': bool(self.noneq), 'model': model,
                **({'one_shot': True} if self.one_shot else {}), **held}

    def _model_hash(self):
        """sha256 of what the model computes (its `identity`), of the chain
        it froze (the chain's `identity`: conventions, grid, settings,
        environment, mean field) and of the medium the loop stands in (the
        field's `identity` without its sites, which move with the nuclei);
        None before the first evaluation."""
        if self.last is None:
            return None
        state, field = self.last['state'], self.last['field']
        identify = getattr(state, 'identity', None)
        chain = getattr(self._surface_key, 'identity', None)
        medium = getattr(field, 'identity', None)
        return record_hash({
            'model': None if identify is None else identify(),
            'chain': None if chain is None else chain(),
            'medium': None if medium is None else
            {k: v for k, v in medium().items() if k != 'sites'}})

    def label(self):
        return self._label


def _filled(cycle, q, q_new, r):
    """The criterion of an S0 loop that gives start charges alone
    (LOOP_FILL_Q)."""
    return float(np.max(np.abs(q_new - q))) <= LOOP_FILL_Q


def kept(path):
    """The checkpoint keyword of a loop: none without a path."""
    return {} if path is None else {'checkpoint': path}


def _keys(keys):
    """Site keys as a record keeps them (None stays None)."""
    return None if keys is None else np.array(keys, dtype=np.int64)


def _no_scf(mol):
    raise RuntimeError('a restored chain of a solvated surface is evaluated in '
                       'the mean fields its loop hands it')


def _chain_record(chain):
    """A frozen chain's record with the orbitals of the mean field it was
    built on (`_recorded_chain`)."""
    mf0 = chain.mf0
    return {'chain': chain.to_record(),
            'chain_mean_field': {
                'mo_coeff': np.array(mf0.mo_coeff, float),
                'mo_energy': np.array(mf0.mo_energy, float),
                'mo_occ': np.array(mf0.mo_occ, float),
                'e_tot': float(mf0.e_tot)}}


def _recorded_chain(record, state):
    """The chain a `_chain_record` holds, rebuilt in `state`'s environment
    on the recorded orbitals: no SCF is converged.

    The chain checks those orbitals with one Fock matrix. Over ranks the fit
    behind it is divided here, as an SCF's is, on the recorded frames, points
    and pair layout; without that every rank would fit it whole. The tiles stay on the mean field for a second chain built
    on it, and the caller drops them (`release_distributed`)."""
    held, orbitals = record['chain'], record['chain_mean_field']
    mf0 = state.make_scf(molecule_at(state.mol, held['mol0_coords']))
    mf0.mo_coeff = np.array(orbitals['mo_coeff'], float)
    mf0.mo_energy = np.array(orbitals['mo_energy'], float)
    mf0.mo_occ = np.array(orbitals['mo_occ'], float)
    mf0.e_tot = float(orbitals['e_tot'])
    mf0.converged = True
    frames, _ = recorded_scf_fit(held)
    with frozen_frames(frames), \
            frozen_pair_layout(None if frames is None else held.get('scf_layout')), \
            distributed_fock(mf0, numerics=state.numerics):
        pass
    return record_class(held['class']).from_record(
        held, state.mol, _no_scf, environment=state.environment, mf=mf0)


def _flag_not_recorded(whose, at_reference):
    """Name a dRPA ground chain a record was written without, built again.
    Whether the walk stood on it the record cannot say: one resumed before
    from such a record on a density-fitted mean field stood on a chain built
    where it resumed."""
    flag('ground_chain_not_recorded',
         f'{whose} dRPA ground chain is not in this record, written before '
         'records kept it: it is built again '
         + ('at the reference geometry it was first frozen at, up to '
            'near-tied pivots across machines (a walk already resumed once '
            'on a density-fitted mean field stood on another one)'
            if at_reference else
            'at this geometry, another surface than the recorded run\'s'),
         RuntimeWarning, stacklevel=3)


def _frames_record(frames):
    """The record of a model's `SurfaceFrames` (its fit frames, pivoted
    points and pair layout), None where nothing was captured."""
    if frames is None or not frames.captured:
        return None
    held = frames.frames
    return {'layout': frames.layout,
            'frames': None if held is None else held.to_record()}


def _frozen_frames(record):
    """The `FrozenFrames` a `_frames_record` holds. A record written before
    the frames kept their own record holds the arrays and the selection as a
    pair: it is read as the same record."""
    if 'convention' not in record:
        held = record['selection']
        record = dict(record, convention='reference-body-fixed',
                      selection=None if held is None else
                      {'pts_local': held[0], 'owner': held[1]})
    return FrozenFrames.from_record(record)


def _place_frames(model, record):
    """Put a `_frames_record` back on `model`'s `SurfaceFrames` before its
    first SCF, so every mean field of the surface is fitted on the frames
    the surface captured where it was first evaluated."""
    frames = getattr(model, 'scf_frames', None)
    if record is None or frames is None or frames.captured:
        return
    held = record['frames']
    held = None if held is None else _frozen_frames(held)
    frames.frames, frames.layout, frames.captured = held, record['layout'], True
    # the model built its mean field before the frames were handed back
    # (`HFState` places its fit at construction): place that one too
    reference = getattr(model, 'reference', None)
    mf = getattr(reference, 'mf', None)
    if mf is not None:
        frames.place(mf)
