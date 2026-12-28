"""The stages of a TADF run for a correlated wavefunction method given as a
plug-in (ADC(2), `method_plugins.ADC2Plugin`), with the
records, the store and the relaunch of the GW-BSE stages (`stages`).

    s0    the ground-state minimum R0 of the method's own ground state (E_MP2
          for ADC(2), E_CC2 for CC2): a walk of its force from the input
          geometry, its progress kept after every accepted step
    hess  the S0 Hessian at R0 and its normal modes: central differences of
          that same force, each displaced force kept as it is computed
          ('numerical'), or an ORCA .hess file ('external', taken as given,
          flagged 'hess_ground_mismatch'); an imaginary mode at R0 is
          warned about and flagged 'hess_imaginary_at_r0', the Hessian kept
    vert  ONE evaluation at R0: the method's `StateMinimum` (energies of both
          spins, the spin-orbit table, the transition dipoles); d(S0,S1) and
          the spin-vibronic derivatives there only under vert_derivatives (no
          rate reads them: the minima carry the rates' own), withheld and
          marked otherwise
    s1    the S1 walk from R0 (nudged off it), saddle-checked when declared,
          then ONE evaluation at its minimum
    t1    the T1 walk from the S1 minimum (nudged), then ONE evaluation there
    hess_s1, hess_t1
          the S1 and T1 Hessians at their minima, central differences of
          the method's own excited-state force (each displaced force kept),
          when the run declares excited_hessians: the rate table then carries
          ISC, RISC and k_IC on their Duschinsky baths beside it
          (`duschinsky_rates.ComputedHessians`)
    vib   the UISC model's promoting-mode derivatives (rate_model a
          `declaration.UiscModel`): at the S1 and the T1 minimum, |dV/dq| of
          the block |<S_i|H_SO|T_j>|^2 by central differences of V^2 along the
          promoting modes of largest Huang-Rhys weight (`uisc`'s protocol on
          the plug-in's `vib_point`), each displaced root matched to the
          centre's by the overlap of its singles in the orbitals carried
          between the two geometries; the dominant mode again at dq/2, and a
          slope whose Richardson estimate exceeds VIB_DQ_RICHARDSON_MAX, or a
          Condon |V| within VIB_SOC_NOISE_FACTOR of the operator's element
          noise (X2C ~1e-12 Ha), warned about and flagged
          'vib_derivative_noise', kept; the rate stage then reads the UISC table
          (`uisc.uisc_rate_table`). Under the TADF model the stage is
          refused by name
    rate  `rate_models.tadf_rate_table` off the stored records, every stage's
          numerical flags gathered under `numerical_flags`; with declared
          excited-state Hessians the Duschinsky block beside it

THE PLUG-IN (`MethodPlugin`) is all a method writes: its label, the settings
its records are a function of, its state models (S0, singlet, triplet: the
`SolvatedSurface` protocol, gas phase through `NoMedium`), and the
`StateMinimum` of one geometry. The driver core never names a method.

STORE AND RELAUNCH, as in `stages`: one directory, one record per stage
(`store.Store`), each under a stamp of what it is a function of (the
method's settings, the input geometry, the stage's own policies); another
stamp refuses. A stage whose record is held is not run again. Inside a walk
stage:

    <stage>_progress   the walk after its last accepted step; a relaunch
                       resumes a new walk there (`walks.restart_from`)
    <stage>_walked     the walk's minimum and its record, written before the
                       evaluation there: a relaunch evaluates again without
                       walking
    hess_forces/       each displaced force of the S0 Hessian; in a continuum
                       hess_forces_fast/ those in held slow charges

The saddle check runs at the end of the S1 and T1 walks and its verdict is in
'<stage>_walked' and the stage record, which carry it in their stamp; the
walk's progress does not (`WALK_PROGRESS`). A store whose S1 walk differs from
the declaration in the saddle check alone (a store seeded from a run without
the check) is taken up (`rechecked`): its minimum is checked where the walk
ended, nothing walked again, on the surface the walk ended on -- in a medium
'<stage>_walked' keeps that surface's record (`SolvatedSurface.to_record`: the
loop's carried charges, the followed root, the SCF frames), taken before the
check, and the check stands on it restored. A medium store written before
'<stage>_walked' kept it walks again, once. The T1 walk starts at the S1 minimum
the check may move, so a T1 stored under another check walks again. Both set
aside the stored stages built on that minimum into saddle_check/<stage>-<time>/.

A walk that did not converge is kept in its stage record, flagged
'walk_not_converged' (or 'walk_budget_exhausted_descending' where it ran out
of steps on its way down), and the run goes on from where it stopped; a
relaunch that asks for that stage again sets the stage and every stage built
on its minimum aside into unconverged/<stage>-<time>/ (s0 takes every stage,
s1 takes t1, the excited Hessians, vib and rate, t1 takes its Hessian, vib and
rate), as the GW-BSE stages do (`walk_policy`): a plain unconverged walk
starts again from its start, one that ran out of steps descending resumes from
its progress with a fresh budget. Every stage runs inside one flag collection
(`flagged`): the flags a stage raised anywhere beyond those it returned reach
its record, and with them the rate table.

IN A CONTINUUM (environment a medium of `src.environments.medium`) every
state stands in its equilibrium state-specific loop (`solvation_loop`), the
equilibrium analogue of the GW-BSE stages' scheme-b-eq: the walks run on
G_eq of their state (`SolvatedSurface`), the Hessians are taken twice, with
the slow charges of the minimum held for the vibrations and as those of G_eq
for whether it is a minimum (`properties.hessian.solvent_hessians`),
and each geometry's properties are ONE evaluation in a frozen reaction
field, that of one state's equilibrium charges (S0's at R0, the minimum's
own state's at S1 and T1), the field's own nuclear derivative left out, as
the GW-BSE stages and `ee_coupling` take it. How a singlet meets the medium
is the plug-in's arm (ADC(2): 'ss', the loop alone; 'ss+lr', the singlets'
linear-response term at eps_inf as well). The energies are free energies
(`stages.free_energies`): at R0 e0 = G_eq(S0) and S1, T1 at e0 plus their
absorption; at the minimum of X, energy[X] = G_eq(X) on the walk's surface
and e0 = G_eq(X) - emission (G_neq(S0 | X)); every other root at the anchor
of its spin plus its splitting from it in the property field (the field's
own numbers kept as provenance field_e0, field_omega). The scheme is
solvent_scheme:

    'eq'      the above (scheme-b-eq)
    'noneq'   the excited walks on G_neq(X | S0), X in S0's slow charges at
              every geometry (`SolvatedSurface` noneq), as scheme-b-noneq:
              at the X minimum energy[X] = G_neq(X | S0) on the walk's
              surface, e0 = G_eq(S0) there, the properties in that
              non-equilibrium loop's charges (S0's slow, X's fast); only for a
              plug-in whose S0 model has the response of its relaxed density
              (`MethodPlugin.noneq_walks`, `solvation_loop` loop_response;
              ADC(2)'s MP2 ground state by lambda differences of its loop's
              force, `MP2State.loop_response`); its Hessians are those of the
              walked surfaces, the slow charges following (flagged
              'hess_solvent_follows')

Several loop starts (the Numerics' solvent.loop_multi_start,
`solvation_loop.equilibrate_starts`): each vertical's equilibrium loop of S1
or T1 also starts from the other spin's equilibrium charges there, the
lowest converged G kept, every start in the record ('loop_starts'). At the
T1 minimum T2 and T3 each stand in a loop of their own in the slow charges T1
stands in (its own equilibrium's, or S0's under 'noneq'), their vertical
energies above T1 recorded as 'triplets_above' (`stages.triplets_above`).
The UISC model is refused in a continuum.
"""
import hashlib
import pathlib
import time
from dataclasses import asdict, replace
from functools import partial

import numpy as np

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import (EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR, HARTREE_TO_CM,
                                         HARTREE_TO_EV, SOC_REDO_ROOT_TOL, START_NUDGE_BOHR)
from src.Base.utils.parallel.mpi_grid import current_comm, mpi_map
from src.Base.geometry.geometry import molecule_at
from src.environments.medium import parse as parse_medium
from src.environments.reaction_field import ContinuumField, NoMedium
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_identity import align_roots, transported_overlap
from src.photophysics import duschinsky_rates, rate_models, state_specific, uisc, walk_policy
from src.environments import solvation_loop as sl
from src.photophysics.stages import free_energies
from src.photophysics.declaration import UiscModel
from src.photophysics.rate_models import aligned_minima
from src.properties.curvilinear import huang_rhys_curvilinear
from src.photophysics.minimum import (SOC_DERIVATIVE_FIELDS, SOC_OPERATOR_KEY, GroundModes,
                                      StateMinimum, withheld_at_r0)
from src.photophysics.store import commit as store_commit
from src.Base.utils.record_compat import S0_MINIMUM, stamp_unless
from src.Base.utils.record_io import record_hash
from src.photophysics.records import (StageRefused, flag_response, log,
                                      require_one_response, response_fields)
from src.photophysics.walks import (checked_minimum, progress_writer, restart_from,
                                    walk_progress)
from src.properties.duschinsky import read_orca_hessian
from src.properties.excitations import relaxation_fields, relaxation_flags
from src.properties.hessian import (EQUILIBRIUM, FAST, force_surface, solvent_hessians,
                                    surface_hessian, translation_residual)
from src.properties.optimize import relax, resolved_conv, saddle_test
from src.properties.vibronic import (UNKNOWN, flag_ground_modes,
                                     ground_mode_check, ground_mode_words,
                                     imaginary_modes, normal_modes)

#: The stages in the order they run.
STAGE_ORDER = ('s0', 'hess', 'vert', 's1', 't1', 'hess_s1', 'hess_t1', 'vib', 'rate')
#: The stages a run takes when none are named (the TADF model: no vib; the
#: excited Hessians where the run declares them, `MethodRun.default_stages`).
DEFAULT_STAGES = ('s0', 'hess', 'vert', 's1', 't1', 'rate')
#: The stages built on each walk's minimum, set aside with it when it walks again.
BUILT_ON = {'s0': STAGE_ORDER,
            's1': ('s1', 't1', 'hess_s1', 'hess_t1', 'vib', 'rate'),
            't1': ('t1', 'hess_t1', 'vib', 'rate')}
#: The walk progress records, which the saddle check at the end of a walk
#: never reads: stamped without it (`MethodRun.stamp`).
WALK_PROGRESS = ('s1_progress', 't1_progress')
#: The continuum schemes (module docstring).
SOLVENT_SCHEMES = ('eq', 'noneq')
#: The excited Hessian stages: (the state's kind, the walk stage of its minimum).
EXCITED_HESSIANS = {'hess_s1': ('singlet', 's1'), 'hess_t1': ('triplet', 't1')}
#: The S0 Hessian's routes.
HESSIAN_ROUTES = ('numerical', 'external')
#: The walk's convergence bar on the force (`relax`'s default).
WALK_GRAD_MAX = resolved_conv(None)['opt_grad_max']


class MethodPlugin:
    """What a method gives the stage driver (module docstring). Subclass and
    fill every method; `name` is the `StateMinimum.method` label its
    minima carry ('adc2', 'cc2').

    settings()             JSON-able dict: everything the method's numbers
                           are a function of (basis, fits, frozen core,
                           roots, tracking, its Numerics' identity), in
                           every stage's stamp
    make_state(kind, n_states, root=0)
                           kind 'S0', 'singlet' or 'triplet' -> build(mol,
                           field), the state model `SolvatedSurface` walks
                           (energy and force of that state at mol, in
                           `field`; an excited one root `root` of its spin,
                           the lowest by default, among n_states)
    vib_point(mol, n_states)   (the UISC model only)
                           {'socme': (n_states, n_states) |<S_i|H_SO|T_j>|,
                           'singles': {spin: (n_states, no nv) unit singles},
                           'mol', 'mo' (the MO coefficients), 'frozen',
                           'nocc'}: one displaced evaluation of the vib stage
    minimum(mol, where, n_states, field=None, charges=None, solvation='gas',
            derivatives=True)
                           the `StateMinimum` of the geometry mol (in a
                           continuum: in the frozen reaction field
                           field.operator(charges), solvation
                           'equilibrium'), where
                           'R0', 'S1' or 'T1', the n_states lowest roots of
                           each spin, emitter 'S1' and reservoir 'T1', with
                           the spin-orbit table and, with derivatives, every
                           derivative the method has (d_ground included);
                           the vert stage asks for none unless the run
                           declares vert_derivatives
    soc_derivatives(mol, n_states, emitter='S1', reservoir='T1')
                           (redo_soc_derivatives only) ({field: value} of
                           `minimum.SOC_DERIVATIVE_FIELDS`, provenance,
                           {label: omega}): those fields of `minimum` at mol
                           in the gas phase, and the roots they stand on
    numerics               the run's `Numerics` (its walk section every walk's)
    """
    name = None
    numerics = None
    #: whether the S0 model has loop_response (G_neq walks, module docstring)
    noneq_walks = False

    def settings(self):
        raise NotImplementedError

    def make_state(self, kind, n_states, root=0):
        raise NotImplementedError

    def loop_numerics(self, n_states):
        """The Numerics a solvent loop is handed for a run of n_states roots: the
        one object the state models of `make_state(kind, n_states)` hold
        (solvation_loop.loop_numerics refuses two)."""
        return self.numerics

    def minimum(self, mol, where, n_states, field=None, charges=None, solvation='gas',
                derivatives=True):
        raise NotImplementedError

    def soc_derivatives(self, mol, n_states, emitter='S1', reservoir='T1'):
        raise NotImplementedError


class MethodRun:
    """One run's state: the plug-in, the input molecule, the store and the
    policies. saddle_check: a saddle check at the S1 and T1 minima;
    hessian: 'numerical' or 'external' (an ORCA .hess path in
    external_hessian); n_states: the roots of each spin in every
    evaluation (at least 2: the spin-vibronic paths run through the next
    root); temperature K and lambda_env_ev eV (the surroundings' classical
    reorganization, the Franck-Condon line's broadening), required as the
    GW-BSE declaration requires them; manifold_gaps 'stacked' or
    'adiabatic': the rate table's; hessians: declared S0, S1 and T1 Hessian
    files (`duschinsky_rates.ExcitedHessians`, e.g. ORCA's, or FD of the
    method's forces written as such), the table then carrying ISC, RISC and
    k_IC on their Duschinsky baths under 'duschinsky', as the GW-BSE rate
    stage does; excited_hessians: the run computes the S1 and T1 Hessians
    itself (stages hess_s1 and hess_t1) and the table carries the
    Duschinsky block on them and its own S0 Hessian; rate_model: None (the
    TADF table) or a `declaration.UiscModel` (the vib stage and the UISC
    table); vert_derivatives: the vert stage also computes R0's derivatives
    (spin-orbit derivatives, d_ground), which no rate reads; off by default,
    their fields then None and refused by name (`StateMinimum.derivative`);
    redo_soc_derivatives: before the stages run, each held s1 and t1 among
    them whose spin-orbit derivatives took the single step of the whole
    operator (no SOC_OPERATOR_KEY in the minimum's provenance), or are
    ADC(2)'s two-path sums (`truncated_soc`), has them
    recomputed in full at its minimum, every other field kept
    (`redo_soc_derivatives`). Not part of any stamp: it changes no
    declaration, only brings a held record to the current derivative."""

    def __init__(self, plugin, mol, store, *, saddle_check, temperature, lambda_env_ev,
                 hessian='numerical', external_hessian=None, n_states=3,
                 manifold_gaps='stacked', environment='gas', hessians=None,
                 excited_hessians=False, rate_model=None, cavity=None,
                 solvent_scheme='eq', vert_derivatives=False, redo_soc_derivatives=False):
        self.environment = str(environment)
        self.medium = (None if self.environment == 'gas'
                       else parse_medium(self.environment, cavity))
        if solvent_scheme not in SOLVENT_SCHEMES:
            raise StageRefused(f'solvent_scheme={solvent_scheme!r}: one of {SOLVENT_SCHEMES}')
        if solvent_scheme != 'eq' and self.medium is None:
            raise StageRefused(f'solvent_scheme={solvent_scheme!r} in the gas phase: the '
                               f'gas phase has no solvent to be out of equilibrium')
        if solvent_scheme == 'noneq' and not getattr(plugin, 'noneq_walks', False):
            raise StageRefused(
                f'solvent_scheme=\'noneq\' with the {getattr(plugin, "name", plugin)!r} '
                f'plug-in: the force of G_neq(X | S0) needs the response of S0\'s relaxed '
                f'density to the nuclei (its loop_response), which its ground state does '
                f'not have; run \'eq\'')
        self.solvent_scheme = solvent_scheme
        if hessian not in HESSIAN_ROUTES:
            raise StageRefused(f'hessian={hessian!r}: one of {HESSIAN_ROUTES}')
        if (hessian == 'external') != (external_hessian is not None):
            raise StageRefused('the external Hessian route takes a file, and a file '
                               'only that route')
        if n_states < 2:
            raise StageRefused(f'n_states={n_states}: the spin-vibronic paths run '
                               f'through the second root of each spin')
        if not isinstance(plugin, MethodPlugin) or plugin.name is None:
            raise StageRefused(f'{plugin!r} is not a named MethodPlugin')
        self.plugin, self.mol0, self.store = plugin, mol, store
        self.saddle_check, self.hessian = bool(saddle_check), hessian
        self.external_hessian, self.n_states = external_hessian, int(n_states)
        self.temperature = float(temperature)
        self.lambda_env_ev, self.manifold_gaps = float(lambda_env_ev), manifold_gaps
        if hessians is not None and excited_hessians:
            raise StageRefused('declared Hessian files and the run\'s own excited '
                               'Hessians: one Duschinsky block, from one of them')
        self.hessians = hessians
        self.excited_hessians = bool(excited_hessians)
        if excited_hessians and hessian == 'external' and self.fast_response:
            raise StageRefused('an external S0 Hessian beside the run\'s own excited ones in a '
                               'continuum: these hold the solvent\'s slow charges, the file '
                               'does not say; take hessian=\'numerical\'')
        if rate_model is not None and not isinstance(rate_model, UiscModel):
            raise StageRefused(f'rate_model={rate_model!r}: None (the TADF table) or a '
                               f'UiscModel')
        if rate_model is not None and self.medium is not None:
            raise StageRefused('the UISC model in a continuum: its displaced points would '
                               'each need the property field of their minimum; the vib '
                               'stage runs in the gas phase')
        if rate_model is not None and (hessians is not None or excited_hessians):
            raise StageRefused('the UISC table carries no Duschinsky block: declare '
                               'excited Hessians under the TADF model')
        self.rate_model = rate_model
        self.vert_derivatives = bool(vert_derivatives)
        if redo_soc_derivatives and self.medium is not None:
            raise StageRefused('redo_soc_derivatives in a continuum: the minimum\'s '
                               'evaluation stands in its loop\'s frozen field, which '
                               'the redo does not rebuild; set the stage aside and run '
                               'it again')
        self.redo_soc_derivatives = bool(redo_soc_derivatives)

    @property
    def fast_response(self):
        """Whether the Hessians this run differentiates hold the solvent's slow
        charges: in its equilibrium loop (module docstring)."""
        return self.medium is not None and not self.noneq

    # ------------------------------------------------------------ stamps
    def stamp(self, stage):
        """What the record `stage` is a function of (module docstring)."""
        base = {'driver': 'method_stages', 'method': self.plugin.name,
                'settings': self.plugin.settings(),
                'elements': [self.mol0.atom_pure_symbol(i) for i in range(self.mol0.natm)],
                'input_bohr': np.asarray(self.mol0.atom_coords(), float).round(10).tolist(),
                'environment': (None if self.medium is None else self.medium.record()),
                'solvent_scheme': None if self.medium is None else self.solvent_scheme}
        own = {'s0': {},
               'hess': {'hessian': self.hessian,
                        'external_hessian': (None if self.external_hessian is None else
                                             hashlib.sha256(pathlib.Path(
                                                 self.external_hessian).read_bytes()).hexdigest())},
               'vert': stamp_unless({'n_states': self.n_states}, 'vert_derivatives',
                                    self.vert_derivatives),
               's1': {'n_states': self.n_states, 'saddle_check': self.saddle_check},
               't1': {'n_states': self.n_states, 'saddle_check': self.saddle_check},
               'hess_s1': {'n_states': self.n_states, 'saddle_check': self.saddle_check},
               'hess_t1': {'n_states': self.n_states, 'saddle_check': self.saddle_check},
               'vib': {'n_states': self.n_states, 'saddle_check': self.saddle_check,
                       'rate_model': (None if self.rate_model is None
                                      else asdict(self.rate_model))},
               'rate': {'temperature': self.temperature,
                        'lambda_env_ev': self.lambda_env_ev,
                        'manifold_gaps': self.manifold_gaps,
                        'hessians': (None if self.hessians is None
                                     else dict(self.hessians.sha256)),
                        'excited_hessians': self.excited_hessians,
                        'rate_model': (None if self.rate_model is None
                                       else asdict(self.rate_model))}}
        if self.fast_response:
            for name in EXCITED_HESSIANS:
                stamp_unless(own[name], 'solvent_response', FAST)
            if self.hessian == 'numerical':
                stamp_unless(own['hess'], 'solvent_response', FAST)
        # a stage's own records (<stage>_walked, <stage>_progress) carry its stamp
        walk = stage if stage in own else stage.rsplit('_', 1)[0]
        # every stage after s0 is computed from the S0 minimum the store holds
        # (record_compat.S0_MINIMUM): a record of another minimum is refused
        after = {} if walk == 's0' else {'s0_minimum': S0_MINIMUM}
        out = dict(base, stage=walk, **own.get(walk, {}), **after)
        if stage in WALK_PROGRESS:
            # the walk before its saddle check (`rechecked`)
            out.pop('saddle_check')
        return out

    def default_stages(self):
        """The stages a run takes when none are named."""
        extra = (tuple(EXCITED_HESSIANS) if self.excited_hessians else ()) + (
            ('vib',) if self.rate_model is not None else ())
        return DEFAULT_STAGES[:-1] + extra + DEFAULT_STAGES[-1:]

    def reusable(self, name):
        return self.store.reusable(name, self.stamp(name))

    def flag(self, stage, **flags):
        """Merge `flags` into the `numerical_flags` of the stored record of
        `stage`."""
        held = dict(self.read(stage).get('numerical_flags') or {})
        held.update(flags)
        self.store.update(stage, self.stamp(stage), numerical_flags=held)

    def read(self, name):
        return self.store.read(name, self.stamp(name))

    def write(self, name, record):
        self.store.write(name, record, self.stamp(name))

    def molecule(self, coords):
        return molecule_at(self.mol0, np.asarray(coords, float))

    def make_field(self, mol):
        """The medium at mol: NoMedium in the gas phase, else the
        continuum's reaction field there."""
        if self.medium is None:
            return NoMedium(mol)
        return ContinuumField.from_environment(self.medium.screening(mol))

    def make_state(self, kind):
        """`state_specific.vertical`'s make_state(kind): the plug-in's,
        on the run's n_states."""
        return self.plugin.make_state(kind, self.n_states)

    @property
    def noneq(self):
        return self.medium is not None and self.solvent_scheme == 'noneq'

    @property
    def loop_kw(self):
        return {'numerics': self.plugin.loop_numerics(self.n_states)}

    def surface(self, kind, mol):
        make = self.plugin.make_state
        return SolvatedSurface(mol, self.make_field, make(kind, self.n_states),
                               label=f'{kind} {self.environment}',
                               final_grad_max=WALK_GRAD_MAX,
                               make_ground=None if kind == 'S0' else make('S0', self.n_states),
                               noneq=self.noneq and kind != 'S0',
                               numerics=self.plugin.loop_numerics(self.n_states))

    # ------------------------------------------------------------- walks
    def walk(self, stage, kind, start, nudge):
        """(minimum molecule, walk record, flags) of the walk of `kind` from
        `start`, its progress kept, resumed where held, saddle-checked at
        the excited minima when declared."""
        t0 = time.time()
        name = f'{stage}_progress'
        stamp = self.stamp(name)
        first, restarted = {'checkpoint': progress_writer(self.store, name, stamp, start)}, None
        state = walk_progress(self.store, name, stamp, start)
        at = start
        if state is not None:
            at, first['hess_init'], restarted = restart_from(state, self.molecule)
            nudge = 0
        surf = self.surface(kind, start)

        def go(s, mol, nudge=0, **kw):
            return relax(s, mol, nudge=nudge, refreeze=0,
                         numerics=self.plugin.loop_numerics(self.n_states), **kw)
        m, info = go(surf, at, nudge, **first)
        final = info.get('final_surface', surf)
        # the surface the walk ended on, before the check moves its loop
        ended = None if self.medium is None else final.to_record()
        out = relaxation_fields(info)
        if restarted is not None:
            out['restarted_from'] = restarted
        flags = relaxation_flags(stage, info)
        if self.saddle_check and kind != 'S0' and out['converged']:
            m, again, chk, checked = checked_minimum(final, m, go, stage)
            out['saddle_check'] = {k: chk.get(k) for k in ('status', 'energy_drop',
                                                          'hessian_asymmetric')}
            flags = dict(flags, **checked) if again is None else checked
            if again is not None:
                out['first_walk'] = dict(out)
                out.update(relaxation_fields(again))
        out.update(coords_bohr=np.asarray(m.atom_coords(), float),
                   energy=float(final.total_energy(m)), wall_s=time.time() - t0)
        return m, out, flags, ended

    def walked(self, stage, kind, start, nudge):
        """The stage's walk: '<stage>_walked' when held, else walked and
        written with the record of the surface it ended on ('surface', in a
        medium; None in the gas phase); (molecule, walk record, flags)."""
        name = f'{stage}_walked'
        seed = self.__dict__.setdefault('_rechecked', {}).pop(stage, None)
        if seed is not None:
            m, out, flags = self.checked_seed(stage, kind, seed)
            self.write(name, {'walk': out, 'flags': flags, 'surface': seed.get('surface')})
            return m, out, flags
        if self.reusable(name):
            held = self.read(name)
            log(f'{stage}: walk stored')
            return self.molecule(held['walk']['coords_bohr']), held['walk'], held['flags']
        m, out, flags, ended = self.walk(stage, kind, start, nudge)
        self.write(name, {'walk': out, 'flags': {k: str(v) for k, v in flags.items()},
                          'surface': ended})
        if out['converged']:
            self.store.set_aside([n for n in self.store.names()
                                  if n.split('.')[0] == f'{stage}_progress'], 'finished')
        return m, out, {k: str(v) for k, v in flags.items()}

    def checked_seed(self, stage, kind, seed):
        """(molecule, walk record, flags) of a stored walk `seed` ({'walk',
        'flags'} of a '<stage>_walked' written under another saddle check):
        its minimum checked as this declaration asks, on the state's surface
        there (`walks.checked_minimum`), in a medium the one the walk ended
        on, restored from the seed's 'surface' record; the walk taken up, not
        walked again (`rechecked`)."""
        out = {k: v for k, v in seed['walk'].items()
               if k not in ('saddle_check', 'first_walk')}
        flags = {k: v for k, v in (seed.get('flags') or {}).items()
                 if not k.startswith(('saddle', f'{stage} escape'))}
        m = self.molecule(out['coords_bohr'])
        if self.saddle_check and out.get('converged'):
            surf = self.surface(kind, m)
            if self.medium is not None:
                surf.restore(seed['surface'])

            def go(s, mol, nudge=0, **kw):
                return relax(s, mol, nudge=nudge, refreeze=0,
                             numerics=self.plugin.loop_numerics(self.n_states), **kw)
            moved, again, chk, checked = checked_minimum(surf, m, go, stage)
            out['saddle_check'] = {k: chk.get(k) for k in (
                'status', 'energy_drop', 'hessian_asymmetric')}
            flags = (dict(flags, **checked) if again is None else checked)
            if again is not None:
                out['first_walk'] = dict(out)
                out.update(relaxation_fields(again))
                out.update(coords_bohr=np.asarray(moved.atom_coords(), float),
                           energy=float(surf.total_energy(moved)))
                m = moved
        out['rechecked_from'] = bool(seed['saddle_check'])
        return m, out, {k: str(v) for k, v in flags.items()}

    def rechecked(self, stages):
        """Set aside, where `stages` asks for the S1 or T1 stage, the stored
        stage records computed under another saddle check alone, with every
        stage built on that minimum (`BUILT_ON`), so this launch checks
        again: the S1 walk ('s1_walked') is held back and checked where it
        ended (`walked`, `checked_seed`), in a medium on the surface its
        record keeps; one written before the record kept it walks again, as
        a T1 walk does. Returns {stage: the names set aside}."""
        out = {}
        for stage in ('s1', 't1'):
            if stage not in stages:
                continue
            held, seed = None, None
            for n in (stage, f'{stage}_walked'):
                found = (walk_policy.saddle_check_held(self.store, n, self.stamp(n))
                         if self.store.has(n) else None)
                if found is None:
                    continue
                held, record = found
                if n == f'{stage}_walked':
                    seed = dict(record, saddle_check=held)
            if held is None:
                continue
            # in a medium the check stands on the surface the record keeps
            take_up = (stage == 's1' and seed is not None
                       and (self.medium is None or not self.saddle_check
                            or seed.get('surface') is not None))
            names = [n for n in self.store.names()
                     if n.split('.')[0] in BUILT_ON[stage] + tuple(
                         f'{s}_{k}' for s in BUILT_ON[stage]
                         for k in ('walked', 'trajectory', 'forces'))
                     or (not take_up and n.split('.')[0] == f'{stage}_progress')]
            under = walk_policy.set_aside_under(stage, 'saddle_check')
            out[stage] = self.store.set_aside(names, under)
            if take_up:
                self.__dict__.setdefault('_rechecked', {})[stage] = seed
            log(f'{stage}: the stored stage was computed with saddle_check '
                f'{held}, this declaration has {self.saddle_check}; '
                + ('checking again from the stored walk' if take_up else
                   'walking again')
                + f', {", ".join(out[stage])} set aside in {under}')
        return out

    def walk_again(self, stages):
        """Set aside each asked walk stage whose stored walk did not end on a
        minimum, with the stages built on its minimum, as `stages.walk_again`
        does (`walk_policy`: the same rule); returns {stage: the names set
        aside}."""
        out = {}
        for stage in ('s0', 's1', 't1'):
            if stage not in stages:
                continue
            held = [self.read(n).get('numerical_flags') if n == stage
                    else (self.read(n).get('flags') or {})
                    for n in (stage, f'{stage}_walked') if self.store.has(n)]
            verdict, status = walk_policy.walk_verdict(held)
            if verdict is None:
                continue
            kept = walk_policy.kept_stems(stage, verdict)
            # every stage built on the minimum, with its walk's records and
            # the forces of its Hessian
            built = BUILT_ON[stage]
            own = (tuple(f'{s}_walked' for s in built) + tuple(f'{s}_progress' for s in built)
                   + tuple(f'{s}_trajectory' for s in built)
                   + tuple(f'{s}_forces{end}' for s in built if s.startswith('hess')
                           for end in ('', '_fast')))
            names = [n for n in self.store.names()
                     if n.split('.')[0] in built + own and n.split('.')[0] not in kept]
            under = walk_policy.set_aside_under(stage)
            how = ('walking it again from its start' if verdict == walk_policy.AGAIN
                   else 'resuming it from its checkpoint with a fresh budget')
            log(f'{stage}: the stored walk did not end on a minimum '
                f'({status or "out of steps on its way down"}); '
                f'{", ".join(sorted(set(n.split(".")[0] for n in names)))} set aside into '
                f'{under}, {how}')
            out[stage] = self.store.set_aside(names, under)
        return out


# ------------------------------------------------------------------ stages
def ground_minimum(run):
    """s0: the method's ground-state minimum (module docstring)."""
    m, walk, flags = run.walked('s0', 'S0', run.mol0, 0)
    record = {'coords_bohr': walk['coords_bohr'], 'e0': walk['energy'], 'walk': walk,
              'numerical_flags': flags}
    run.write('s0', record)
    run.store.write_xyz('s0.xyz', m, f'{run.plugin.name} S0 minimum, E0 = {walk["energy"]:.10f}')
    log(f's0: E0 {walk["energy"]:.10f} Ha, converged {walk["converged"]}')
    return record


def ground_modes(run):
    """hess: the S0 Hessian at R0 and its normal modes (module docstring)."""
    t0 = time.time()
    mol = run.molecule(run.read('s0')['coords_bohr'])
    info, flags, solvent = {}, {}, None
    if run.hessian == 'numerical':
        log(f'hess: {6 * mol.natm} displaced forces of the {run.plugin.name} ground state at R0')
        hess, info, solvent, flags = _differentiated(run, 'hess', 'S0', mol)
    else:
        held = read_orca_hessian(str(run.external_hessian), mol,
                                 source=f'external file {run.external_hessian}')
        offset = float(np.abs(held.mol.atom_coords() - mol.atom_coords()).max())
        if offset > EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR:
            raise StageRefused(f'{run.external_hessian} is the Hessian of another geometry: '
                               f'an atom lies {offset:.2e} Bohr from R0; compute it at R0, '
                               f'{run.store.path("s0.xyz")}')
        hess = held.hessian
        info.update(external=str(run.external_hessian), max_offset_bohr=offset)
        msg = (f'the external Hessian {run.external_hessian} is taken as given at R0, the '
               f'minimum of the {run.plugin.name} ground state: its modes are those of the '
               f'energy the file was computed on')
        flag('hess_ground_mismatch', msg, RuntimeWarning)
        flags['hess_ground_mismatch'] = msg
    hess = np.asarray(hess, float)
    omega, modes, masses, _ = normal_modes(None, mol, hess=hess)
    # in a medium the Hessian's rotations do not hold the force
    force = None
    if run.medium is not None:
        force = (UNKNOWN if run.hessian != 'numerical' else np.asarray(
            force_surface(run.surface('S0', mol)).total_gradient(mol)[0]))
    judged = hess if solvent is None else solvent[EQUILIBRIUM][0]
    saddle = ground_mode_check(judged, mol.atom_coords(),
                               *normal_modes(None, mol, hess=judged)[:3], force=force)
    flags.update(flag_ground_modes(saddle))
    fields = _response(run, 'hess', solvent, flags, run.hessian == 'external')
    record = {'hess': hess, 'omega': omega, 'modes': modes, 'masses': masses,
              'route': run.hessian, 'translation': translation_residual(hess),
              'info': info, 'saddle': saddle, 'numerical_flags': flags, **fields}
    run.write('hess', record)
    log(f'hess: {run.hessian}, {len(omega)} modes, lowest '
        f'{(np.sort(omega) * HARTREE_TO_CM)[:3].round(1).tolist()} cm^-1, '
        f'{ground_mode_words(saddle)}', t0)
    return record


def _differentiated(run, stage, kind, mol):
    """(Hessian, info, `solvent_hessians` or None, flags) of `kind` at mol by
    central differences, the forces kept in <stage>_forces/: in a solvent whose
    slow charges are held the first is the one with them held."""
    got, solvent, info = [], None, {}
    cache = run.store.workdir(f'{stage}_forces')
    with collecting(got):
        if run.fast_response:
            solvent = solvent_hessians(lambda: run.surface(kind, mol), mol,
                                       verbose=run.store.root_rank, cache_dir=cache,
                                       map_fn=partial(mpi_map, comm=current_comm()))
            hess, info = solvent[FAST]
        else:
            hess = surface_hessian(run.surface(kind, mol), mol, verbose=run.store.root_rank,
                                   info=info, cache_dir=cache)
    return hess, info, solvent, {f['flag']: f['message'] for f in got}


def _response(run, stage, solvent, flags, external=False):
    """The record's fields on how the solvent answers the Hessian; one whose
    slow charges are not held is flagged into `flags`."""
    if run.medium is None:
        return {}
    if solvent is not None:
        return response_fields(solvent)
    response = None if external else EQUILIBRIUM
    flags.update(flag_response(response, stage))
    return {'response': response}


def _hessian_record(mol, hess, info, flags, judged):
    """A Hessian stage's record: the matrix, its normal modes and checks;
    judged: the Hessian that tells whether mol is a saddle."""
    hess = np.asarray(hess, float)
    omega, modes, masses, _ = normal_modes(None, mol, hess=hess)
    return {'hess': hess, 'omega': omega, 'modes': modes, 'masses': masses,
            'coords_bohr': np.asarray(mol.atom_coords(), float),
            'translation': translation_residual(hess), 'info': info,
            'saddle': saddle_test(judged, mol.atom_coords()), 'numerical_flags': flags,
            'imaginary': int(imaginary_modes(omega).size)}


def excited_hessian(run, stage):
    """hess_s1 or hess_t1: central differences of the method's own force
    of that state at its minimum, each displaced force kept in
    <stage>_forces/. An imaginary mode is recorded, not refused: the
    Duschinsky block takes one soft mode at its modulus and refuses more."""
    if not run.excited_hessians:
        raise StageRefused(f'{stage}: the run does not declare excited_hessians')
    kind, walk = EXCITED_HESSIANS[stage]
    t0 = time.time()
    mol = run.molecule(run.read(walk)['walk']['coords_bohr'])
    log(f'{stage}: {6 * mol.natm} displaced {kind} forces at the {walk.upper()} minimum')
    hess, info, solvent, flags = _differentiated(run, stage, kind, mol)
    fields = _response(run, stage, solvent, flags)
    judged = hess if solvent is None else solvent[EQUILIBRIUM][0]
    record = dict(_hessian_record(mol, hess, info, flags, judged), **fields)
    run.write(stage, record)
    log(f'{stage}: {record["imaginary"]} imaginary, lowest '
        f'{(np.sort(record["omega"]) * HARTREE_TO_CM)[:3].round(1).tolist()} cm^-1', t0)
    return record


def _evaluated(run, stage, mol, where, extra, field=None, free=None):
    """The stage record of ONE evaluation at mol: its `StateMinimum`, the
    walk, and the flags of both. field: (the medium, the charges) of the
    frozen reaction field the evaluation stands in, None in the gas phase;
    free: (anchors, e0) of its free energies."""
    # R0's own derivatives, which no rate reads, only where declared
    derivatives = stage != 'vert' or run.vert_derivatives
    got = []
    with collecting(got):
        if field is None:
            m = run.plugin.minimum(mol, where, run.n_states, derivatives=derivatives)
        else:
            m = run.plugin.minimum(mol, where, run.n_states, field=field[0],
                                   charges=field[1], solvation='equilibrium',
                                   derivatives=derivatives)
            m = _in_free_energies(m, *free)
    if not derivatives:
        m = replace(m, provenance=dict(m.provenance, **withheld_at_r0(True)))
    flags = dict(extra.get('numerical_flags') or {})
    flags.update({f['flag']: f['message'] for f in got})
    record = dict(extra, minimum=m.to_record(), numerical_flags=flags)
    run.write(stage, record)
    log(f'{stage}: E0 {m.e0:.8f}, S1 {m.omega["S1"] * 27.211386:.4f} eV, '
        f'T1 {m.omega["T1"] * 27.211386:.4f} eV, d_ground '
        f'{"none" if m.d_ground is None else f"{np.abs(m.d_ground).max():.3e}"}')
    return record


def _in_free_energies(m, anchors, e0):
    """The `StateMinimum` m with the free energies of the module docstring
    (`stages.free_energies` on its energies and excitation energies)."""
    props = free_energies({'omega': dict(m.omega), 'e0': m.e0}, anchors, e0)
    return replace(m, e0=props['e0'], energy=props['energy'], omega=props['omega'],
                   provenance=dict(m.provenance, field_e0=props['field_e0'],
                                   field_omega=props['field_omega']))


def _loop_flags(r, where):
    return {name: f'{where} {loop} loop' for loop, names in r['flags'].items()
            for name in names}


def vertical(run):
    """vert: ONE evaluation at R0; in a continuum in S0's equilibrium
    charges, S1 and T1 at their absorptions (module docstring)."""
    mol = run.molecule(run.read('s0')['coords_bohr'])
    if run.medium is None:
        return _evaluated(run, 'vert', mol, 'R0', {})
    r = {'singlet': state_specific.vertical(run.make_field, run.make_state, 'singlet', mol,
                                            run.loop_kw)}
    r['triplet'] = state_specific.vertical(
        run.make_field, run.make_state, 'triplet', mol, run.loop_kw,
        starts={'partner': r['singlet']['loops']['eq_state'].q})
    starts = {k: r[s]['starts']['eq_state'] for k, s in (('S1', 'singlet'), ('T1', 'triplet'))
              if r[s].get('starts') is not None}
    e0 = r['singlet']['G']['eq_ground']
    anchors = {'S1': e0 + r['singlet']['absorption'], 'T1': e0 + r['triplet']['absorption']}
    extra = {'absorption_eV': {k: r[s]['absorption'] * HARTREE_TO_EV
                               for k, s in (('S1', 'singlet'), ('T1', 'triplet'))},
             'absorption_G': {k: r[s]['G'] for k, s in (('S1', 'singlet'), ('T1', 'triplet'))},
             'numerical_flags': dict(_loop_flags(r['singlet'], 'S1 absorption'),
                                     **_loop_flags(r['triplet'], 'T1 absorption'))}
    if starts:
        extra['loop_starts'] = starts
    return _evaluated(run, 'vert', mol, 'R0', extra,
                      field=(r['singlet']['field'], r['singlet']['loops']['eq_ground'].q),
                      free=(anchors, e0))


def excited_minimum(run, stage):
    """s1 (from R0) or t1 (from the S1 minimum): the walk, then ONE
    evaluation at its minimum."""
    kind, start_from = {'s1': ('singlet', 's0'), 't1': ('triplet', 's1')}[stage]
    held = run.read(start_from)
    coords = held['coords_bohr'] if start_from == 's0' else held['walk']['coords_bohr']
    m, walk, flags = run.walked(stage, kind, run.molecule(coords), START_NUDGE_BOHR)
    if run.medium is None:
        return _evaluated(run, stage, m, stage.upper(),
                          {'walk': walk, 'numerical_flags': flags})
    # the minimum's vertical loops (the other spin's charges a further start
    # where the Numerics asks for several); G on the walk's surface
    r = state_specific.vertical(run.make_field, run.make_state, kind, m, run.loop_kw,
                                partner='triplet' if kind == 'singlet' else 'singlet')
    g_walk = float(walk['energy'])
    label = stage.upper()
    if run.noneq:
        # G_neq(X | S0): X in S0's slow charges, its properties in that
        # loop's charges, e0 = G_eq(S0) here
        e0, loop = r['G']['eq_ground'], 'neq_state'
        energies = {'G_neq': g_walk, 'G_eq_S0': e0}
    else:
        e0, loop = g_walk - r['emission'], 'eq_state'
        energies = {'G_eq': g_walk}
    gap = g_walk - r['G'][loop]
    flags = dict(flags, **_loop_flags(r, f'{label} emission'))
    extra = dict(energies, walk=walk, emission_eV=r['emission'] * HARTREE_TO_EV,
                 emission_G=r['G'], walk_vs_vertical_G_Ha=gap, numerical_flags=flags)
    if r.get('starts') is not None:
        extra['loop_starts'] = r['starts']['eq_state']
    if kind == 'triplet':
        extra['triplets_above'] = _triplets_above(run, m, r, label)
        for name, t in extra['triplets_above'].items():
            for f in t['flags']:
                flags.setdefault(f, f'{name} vertical loop')
    return _evaluated(run, stage, m, label, extra,
                      field=(r['field'], r['loops'][loop].q),
                      free=({label: g_walk}, e0))


def _triplets_above(run, mol, r, t_label):
    """{'T2': ..., 'T3': ...}: the two triplets above the followed one at
    its minimum, each a loop of its own in the slow charges the followed
    triplet stands in (its own equilibrium's, or S0's under 'noneq'), their
    vertical energy G_neq(Tk | ...) minus T1's G in the same charges
    (`stages.triplets_above`, on the plug-in's root k)."""
    loops, field = r['loops'], r['field']
    slow = sl.slow_charges(field, (loops['eq_ground'] if run.noneq
                                   else loops['eq_state']).dm_eff)
    reference = r['G']['neq_state' if run.noneq else 'eq_state']
    q0 = loops['neq_state' if run.noneq else 'eq_state'].q
    out = {}
    for k in (1, 2):
        if k >= run.n_states:
            break
        # only its energy is taken: it stops once its G has settled
        res = sl.equilibrate(run.plugin.make_state('triplet', run.n_states, root=k)(mol, field),
                             field, slow=slow, q0=q0, settle=True, **run.loop_kw)
        name = f'T{k + 1}'
        out[name] = {'root': k + 1, 'G_neq': float(res.energy),
                     'vertical_eV': (res.energy - reference) * HARTREE_TO_EV,
                     'converged': bool(res.converged),
                     'flags': sorted({f['flag'] for f in res.flags})}
        log(f'{name} at the {t_label} minimum: {out[name]["vertical_eV"]:.4f} eV above '
            f'{t_label} in its slow charges')
    return out


def _singles_match(p0, p):
    """((order, cosine) of the singlets, the same of the triplets): the
    displaced root `order[i]` is the centre's root i, by the one rule for the
    same state at another geometry (`state_identity.transported_overlap` of
    the unit singles in the active orbitals, `align_roots`)."""
    nf, nocc = p0['frozen'], p0['nocc']
    out = []
    for spin in ('singlet', 'triplet'):
        s = transported_overlap(
            (p0['mol'], p0['mo'][:, nf:]), (p['mol'], p['mo'][:, nf:]), nocc - nf,
            np.asarray(p0['singles'][spin]).T, None, np.asarray(p['singles'][spin]).T, None)
        order, _, _ = align_roots(s, s.shape[0] - 1)
        out.append((order, np.abs(s[1:, 1:])[np.arange(len(order)), order]))
    return tuple(out)


def vib(run):
    """vib: the UISC model's |dV/dq| along the promoting modes at the S1
    and T1 minima (module docstring), the record of `uisc.vib`'s keys, by
    `uisc.vib_crossings` on the plug-in's evaluation."""
    if run.rate_model is None:
        raise StageRefused('vib is a stage of the UISC rate model; this run declares the '
                           'TADF table')
    missing = [n for n in ('hess', 'vert', 's1', 't1') if not run.reusable(n)]
    if missing:
        raise StageRefused(f'vib: needs {", ".join(missing)}')
    t_all = time.time()
    model = run.rate_model
    modes = GroundModes.from_record(run.read('hess'))
    coords = [run.read('s0')['coords_bohr']] + [run.read(n)['walk']['coords_bohr']
                                                for n in ('s1', 't1')]
    mol_r0, (s1_geom, _), (t1_geom, _) = aligned_minima(run.mol0, *coords)
    centres = {'S1': run.molecule(s1_geom.atom_coords()),
               'T1': run.molecule(t1_geom.atom_coords())}
    s_k, _ = huang_rhys_curvilinear(mol_r0, centres['S1'], centres['T1'], modes.omega,
                                    modes.modes, modes.masses)
    picked = uisc.promoting_modes(s_k, modes.omega, model)
    log(f'vib: {len(picked)} promoting modes by Huang-Rhys weight, '
        f'{4 * len(picked) + 4} displaced {run.plugin.name} spectra')
    out = {'modes': np.array(picked, int), 'omega': modes.omega[picked],
           'huang_rhys': s_k[picked]}

    def solve(mol):
        point = run.plugin.vib_point(mol, run.n_states)
        return np.asarray(point['socme']), point

    derivative, flags = uisc.vib_crossings(
        centres, modes, picked, model, lambda crossing: (solve, _singles_match),
        run.plugin.numerics.properties.soc_one_electron)
    out.update(derivative, numerical_flags=flags, seconds=time.time() - t_all)
    run.write('vib', out)
    return out


def single_step_soc(record):
    """Whether a held s1/t1 record's minimum has spin-orbit derivatives
    that took the single step of the whole operator (`minimum.
    SOC_OPERATOR_KEY` absent)."""
    m = record['minimum']
    return (m.get('soc_dv_cart') is not None
            and SOC_OPERATOR_KEY not in (m.get('provenance') or {}))


def truncated_soc(record):
    """Whether a held ADC(2) s1/t1 record's spin-orbit derivatives are the
    two-path sums plus D (`minimum.StateMinimum.soc_dv_model` not
    'complete'): the rate stage reads them, labelled two-path."""
    m = record['minimum']
    return (m.get('method') == 'adc2' and m.get('soc_dv_cart') is not None
            and m.get('soc_dv_model') != 'complete')


def redo_soc_derivatives(run, stages):
    """The held s1 and t1 among `stages` whose spin-orbit derivatives took
    the single step (`single_step_soc`) or are the two-path sums
    (`truncated_soc`): the spectrum rebuilt at the
    record's minimum, its roots checked against the record's to
    SOC_REDO_ROOT_TOL, `minimum.SOC_DERIVATIVE_FIELDS` and their provenance
    replaced, every other field kept, the redo and its commit in the
    provenance ('soc_dv_redone'). The old records and a held rate table go
    under one soc_redone/<time>/ first (nothing is deleted). Returns the stages
    redone."""
    redone = []
    under = f'soc_redone/{time.strftime("%Y%m%dT%H%M%S")}'
    for stage in ('s1', 't1'):
        if stage not in stages or not run.reusable(stage):
            continue
        record = run.read(stage)
        if not (single_step_soc(record) or truncated_soc(record)):
            log(f'{stage}: spin-orbit derivatives already complete, nothing to redo')
            continue
        held = record['minimum']
        m = StateMinimum(**held)
        fields, provenance, omega = run.plugin.soc_derivatives(
            run.molecule(m.coords_bohr), run.n_states, m.emitter, m.reservoir)
        off = {k: abs(omega[k] - m.omega[k]) for k in m.omega}
        worst = max(off, key=off.get)
        if off[worst] > SOC_REDO_ROOT_TOL:
            raise StageRefused(
                f'{stage}: the spectrum rebuilt at the held minimum puts {worst} '
                f'{off[worst]:.2e} Ha from the record (bar {SOC_REDO_ROOT_TOL:.0e}): '
                f'another spectrum; set {stage} aside and run it again')
        run.store.set_aside([n for n in run.store.names()
                             if n.split('.')[0] in (stage, 'rate')], under)
        prov = dict(m.provenance, **provenance)
        prov['soc_dv_redone'] = {'commit': store_commit(), 'from': f'{under}/{stage}',
                                 'max_root_change_Ha': off[worst]}
        record = dict(record, minimum=replace(m, provenance=prov, **fields).to_record())
        run.write(stage, record)
        log(f'{stage}: spin-orbit derivatives redone, the old record in {under}')
        redone.append(stage)
    return redone


def rates(run):
    """rate: the TADF table off the records; every stage's numerical flags
    under the table's `numerical_flags`."""
    need = ('hess', 'vert', 's1', 't1') + (tuple(EXCITED_HESSIANS)
                                            if run.excited_hessians else ()) + (
        ('vib',) if run.rate_model is not None else ())
    missing = [n for n in need if not run.reusable(n)]
    if missing:
        raise StageRefused(f'rate: needs {", ".join(missing)}')
    records = {n: run.read(n) for n in need + ('s0',)}
    old = [n for n in ('s1', 't1') if single_step_soc(records[n])]
    if old:
        raise StageRefused(
            f'rate: {", ".join(old)} hold spin-orbit derivatives of one 1e-3 Bohr step of '
            f'the whole operator, inside the X2C noise; redo them at the held minima '
            f'(redo_soc_derivatives, --redo-soc-derivatives --stages {" ".join(old)} rate)')
    hessians = run.hessians
    if run.excited_hessians:
        held = {'S0': records['hess'], 'S1': records['hess_s1'], 'T1': records['hess_t1']}
        require_one_response(held)
        hessians = duschinsky_rates.ComputedHessians(
            {k: r['hess'] for k, r in held.items()},
            {'S0': records['s0']['coords_bohr'], 'S1': held['S1']['coords_bohr'],
             'T1': held['T1']['coords_bohr']},
            f'{run.plugin.name} central differences of its forces',
            {k: record_hash(run.store.resolved(run.stamp(n)))
             for k, n in (('S0', 'hess'), ('S1', 'hess_s1'), ('T1', 'hess_t1'))})
    minima = [StateMinimum(**records[n]['minimum']) for n in ('vert', 's1', 't1')]
    if run.rate_model is None:
        table = rate_models.tadf_rate_table(
            GroundModes.from_record(records['hess']), *minima, run.mol0, run.temperature,
            run.lambda_env_ev, run.manifold_gaps)
    else:
        table = uisc.uisc_rate_table(
            GroundModes.from_record(records['hess']), *minima, records['vib'], run.mol0,
            run.temperature, run.lambda_env_ev, run.rate_model, run.manifold_gaps)
    if hessians is not None:
        try:
            table['duschinsky'] = duschinsky_rates.duschinsky_alongside(
                hessians, *minima, run.mol0, run.temperature, run.lambda_env_ev,
                run.manifold_gaps)
        except rate_models.RateRefused as why:
            # a Hessian that is not a minimum's (more than one soft imaginary
            # mode): the block is refused and the table stands
            table['duschinsky'] = {'refused': str(why)}
            log(f'rate: the Duschinsky block is refused: {why}')
    flags = {n: dict(r.get('numerical_flags') or {}) for n, r in records.items()}
    flags = {n: f for n, f in flags.items() if f}
    if table.get('numerical_flags'):
        flags['rate'] = table['numerical_flags']
    if (table.get('duschinsky') or {}).get('numerical_flags'):
        flags['duschinsky'] = table['duschinsky']['numerical_flags']
    table['numerical_flags'] = flags
    table['plugin'] = run.plugin.name
    run.write('rate', table)
    rate_models.print_rate_table(f'{run.plugin.name}, {run.environment}', table)
    return table


STAGES = {'s0': ground_minimum, 'hess': ground_modes, 'vert': vertical,
          's1': lambda run: excited_minimum(run, 's1'),
          't1': lambda run: excited_minimum(run, 't1'),
          'hess_s1': lambda run: excited_hessian(run, 'hess_s1'),
          'hess_t1': lambda run: excited_hessian(run, 'hess_t1'), 'vib': vib, 'rate': rates}


def flagged(run, name, stage):
    """The record of `stage(run)` with every named flag the stage raised on
    any thread or rank (`numerical_flags.collecting`) in its
    `numerical_flags` as {flag: [its messages]}, as `stages.flag_scfs` does
    for the GW-BSE stages; a flag the record already names keeps what the
    stage wrote there (a walk's status, a vib noise text). The rate table
    gathers the records' flags."""
    raised = []
    with collecting(raised):
        record = stage(run)
    if name == 'rate' or not run.store.has(name):
        return record
    named = {}
    for entry in gathered(raised):
        named.setdefault(entry['flag'], []).append(entry['message'])
    own = run.read(name).get('numerical_flags') or {}
    named = {k: v for k, v in named.items() if k not in own}
    if named:
        run.flag(name, **named)
        record = run.read(name)
    return record


def run_stages(run, stages=None):
    """{stage: record} of the asked stages (default `DEFAULT_STAGES`) in
    order, each skipped where its record is held (module docstring)."""
    stages = run.default_stages() if stages is None else tuple(stages)
    unknown = [s for s in stages if s not in STAGE_ORDER]
    if unknown:
        raise StageRefused(f'stages {unknown}: the stages are {STAGE_ORDER}')
    run.rechecked(stages)
    run.walk_again(stages)
    if run.redo_soc_derivatives:
        redo_soc_derivatives(run, stages)
    out = {}
    for stage in STAGE_ORDER:
        if stage not in stages:
            continue
        if run.reusable(stage):
            log(f'{stage} stored')
            out[stage] = run.read(stage)
            continue
        out[stage] = flagged(run, stage, STAGES[stage])
    return out
