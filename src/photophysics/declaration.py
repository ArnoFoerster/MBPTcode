"""What a photophysics run is: `Declaration`, one frozen record.

A run of the TADF chain -- the ground-state minimum, its modes, the vertical
spectrum, the relaxed S1 and T1 and the rate table -- is a function of what is
declared here and of nothing else. The declaration holds

    system      the molecule (atoms in Angstrom) and its basis
    physics     E_0 and its functional, the environment and how a state is
                solvated in it (`solvent_scheme`), the BSE kernel,
                the states followed, the quasiparticle set, temperature and
                lambda_env, the rate model the records feed and the gap
                rule of its state manifold
    numerics    the ONE `Numerics` of the run: grids, tolerances, the BSE
                Davidson, the span cut, the walk; derived numerics (the
                finite-difference Hessian's) carry it as their parent
    policies    every choice of PROCEDURE that moves a number: the start
                nudge, the far start, the refreeze, the saddle check, the
                ISDF-vs-DF acceptance check, the Hessian route, how relaxed
                states are solvated, the SCF warm start, the walk engine

Every field is required. A physics policy has no default anywhere in this
package: a declaration that leaves one out is refused at construction, so
two runs cannot differ by a default nobody wrote down. Defaults belong to the
command line (`photophysics.cli`), which says what it fills in.

`identity()` is the sha256 of the whole declaration; `stages.Stamps` holds
what each stage's record is a function of (a stage that reads no policy is
not invalidated by changing it), and the checkpoint store refuses a record
whose stamp is not the one the reading declaration makes.
"""
import hashlib
import pathlib
from dataclasses import asdict, dataclass, fields
from typing import Optional

from pyscf.dft import libxc

from src.Base.numerics.constants import (CONTINUATION_ROUTE,
                                         ISDF_DEFAULT_TEST_SET,
                                         ISDF_DUCHEMIN_BLASE,
                                         ISDF_PIVOT_POINTS_PER_ATOM,
                                         ISDF_SCF_PIVOTS_PER_ATOM_PAST_NEON,
                                         ISDF_HEAVY_PIVOT_WEIGHT,
                                         RESIDUE_ROUTES_ALL,
                                         STATE_MODEL_SCF_GRAD_TOL,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.basis.basis_map import atom_elements, basis_keys
from src.Base.declaration import KERNELS, QPStates
from src.Base.numerics.numerics import Numerics, solvated_window_refusal
from src.environments.solvent_vocabulary import (GAS, ONE_SHOT,
                                                 SCHEME_B, SCHEME_B_BARE,
                                                 SOLVENT_SCHEMES)
from src.Base.utils.record_io import record_hash
from src.environments.medium import parse as parse_medium
from src.photophysics.rates import MANIFOLD_GAP_RULES
from src.photophysics.recipes import (CLOSED_REALIZATIONS, RECIPES,
                                      REALIZATIONS, SCF_OF_REALIZATION)

#: Where the relaxed states stand in a continuum.
RELAXED_SOLVATION = ('equilibrium', 'nonequilibrium')
#: The S0 Hessian's routes: the declared ground state's own analytic Hessian,
#: on the surface R0 was relaxed on; pyscf's analytic Hessian of a
#: density-fitted twin; central differences of the declared ground state's
#: force; or a Hessian computed elsewhere at R0 and read from its file
#: (`ExternalHessian`).
HESSIAN_ROUTES = ('analytic', 'analytic-df', 'numerical', 'external')
#: What the vertical stage and the walks' minima compute besides the
#: energies: 'all' (the oscillator strengths and transition dipoles, the
#: spin-orbit table, the Condon element and every derivative coupling a rate
#: reads) or 'energies' (the energies, oscillator strengths and transition
#: dipoles alone).
PROPERTY_SETS = ('all', 'energies')
#: The stages a run declaring properties 'energies' can take: the walks keep
#: the energies, oscillator strengths and dipoles at their minima; the rest
#: read the spin-orbit table and the couplings it does not compute.
ENERGY_STAGES = ('s0', 'hess', 'vert', 'point', 's1', 't1')
#: Where R0 comes from: the ground-state walk from the input geometry, or the
#: input geometry itself.
R0_ROUTES = ('walk', 'input')
#: Where the T1 walk starts: 's1' the S1 minimum, on the S1 walk's Hessian
#: (the s1 stage runs first); 'r0' R0, as the S1 walk does, with no S1 walk.
T1_STARTS = ('s1', 'r0', 'far')
#: The geometry optimizers (`properties.optimize.relax`).
ENGINES = ('auto', 'cartesian', 'geometric')
#: How each SCF is finished.
SCF_FINISH = ('diis', 'newton')
#: E_0 under the excited state: E_KS of the reference ('dft'), or
#: E_HF + E_c^dRPA on it ('rpa').
GROUNDS = ('dft', 'rpa')
#: E_0 a command line that names none stands on (`cli`, `solvated`); both
#: stay selectable, the other by name.
GROUND_DEFAULT = 'rpa'
#: How the self-energy reaches the real axis on the chain: the choices of the
#: one vocabulary (`RESIDUE_ROUTES_ALL`) a production run declares, the pole
#: model first (the default), then the explicit residues, the analytic
#: continuation (CONTINUATION_ROUTE), which has no adjoint and so serves the
#: energy stages alone (`CONTINUATION_STAGES`), and the two schemes that take
#: the self-energy at zero imaginary frequency and never reach the real axis
#: (ZERO_FREQUENCY_ROUTES), with their adjoint.
RESIDUES = ('sop', 'explicit', CONTINUATION_ROUTE) + ZERO_FREQUENCY_ROUTES
if not set(RESIDUES) <= set(RESIDUE_ROUTES_ALL):
    raise ImportError(f'declaration residues {RESIDUES} leave the one '
                      f'vocabulary {RESIDUE_ROUTES_ALL}')
#: The stages a run on the continuation can take: the ground state, its
#: Hessian and the vertical energies. Every other walks an excited state or
#: reads a derivative the continuation has no adjoint for.
CONTINUATION_STAGES = ('s0', 'hess', 'vert', 'point')
#: The stages of a run in the one-shot state-specific scheme: the walks and
#: the energies at their minima. The vertical and point stages take the loops
#: of the excited states, and the rates read the vertical's record.
ONE_SHOT_STAGES = ('s0', 's1', 't1')
#: The states the point stage evaluates (`stages.point_energies`): the
#: ground state, and the declared singlet and triplet.
POINT_STATES = ('S0', 'S1', 'T1')
#: The mean-field routes of the production chain.
SCF_ROUTES = ('isdf', 'df')
#: The fields that admit None ('Class.field'); every other is required.
OPTIONAL = ('Policies.far_start', 'Policies.t1_far_start',
            'Policies.restart_from', 'Policies.point_states',
            'Policies.span_kept',
            'Policies.external_hessian',
            'Policies.tda_t1_minimum', 'Declaration.hessian_numerics',
            'Declaration.recipe', 'Declaration.singlet_transition')


class DeclarationRefused(ValueError):
    """A declaration that leaves a field out or declares an impossible run."""


@dataclass(frozen=True)
class System:
    """The molecule: a name (the store's directory), the pyscf atom string
    in Angstrom, and the orbital basis: one name, or a per-element or
    per-atom map in the canonical form of `basis_map.molecule_basis` (every
    element, or every symbol and atom label, of the atom string named; no
    'default'), which every stamp carries whole with the labelled atoms."""
    name: str
    atom: str
    basis: object

    def __post_init__(self):
        if isinstance(self.basis, dict):
            labels = set(basis_keys(self.atom))
            keys = (labels,) if any('@' in k for k in labels) else \
                (set(atom_elements(self.atom)), labels)
            if set(self.basis) not in keys or not all(
                    isinstance(v, str) for v in self.basis.values()):
                raise DeclarationRefused(
                    f'a per-element or per-atom basis names a set for exactly '
                    f'the elements ({atom_elements(self.atom)}) or the symbols '
                    f'and labels ({sorted(labels)}) of the molecule, each by '
                    f'name: got {self.basis!r} (basis_map.molecule_basis '
                    f'builds it)')


@dataclass(frozen=True)
class FarStart:
    """A start of the S1 or the T1 walk away from R0: the geometry
    (Angstrom, the atom order of the input) as a pyscf atom string. The start
    is its own reference: its chain is built there (`stages.Run.started_at`),
    or under scheme B its loop surface."""
    atom: str

    def sha256(self):
        """The digest every record of a walk from this start carries
        (`record_hash` of the atom string)."""
        return record_hash(self.atom)


@dataclass(frozen=True)
class RestartRecord:
    """A walk restarted from another store's progress record: `stage`
    ('s0', 's1' or 't1') read off the record's name, `path` the record (a
    '<stage>_progress' JSON with its arrays beside it), `digest` the
    `record_hash` of the geometry and optimizer Hessian it holds. The leg
    starts at that geometry, on that Hessian, not nudged, on a surface built
    there (`walks.restart_from`, `stages.restart_start`). geometry_hash: a
    recorded step of that walk to restart from instead of its last one
    (`walks.trajectory_step`), None for the last."""
    path: str
    stage: str
    digest: str
    geometry_hash: Optional[str] = None

    def sha256(self):
        """The digest every record of a walk from this restart carries."""
        return self.digest


@dataclass(frozen=True)
class TdaMinimum:
    """The T1 minimum of the same run on the Tamm-Dancoff kernel (Angstrom,
    the atom order of the input, as a pyscf atom string): where a full-BSE
    scheme-B run takes its T1 single point when its own T1 walk stops at the
    triplet instability (`stages.t1_minimum`)."""
    atom: str

    def sha256(self):
        """The digest the record of a single point there carries."""
        return record_hash(self.atom)


@dataclass(frozen=True)
class ExternalHessian:
    """The S0 Hessian at R0 computed elsewhere: an ORCA .hess file
    (`properties.duschinsky.read_orca_hessian`), declared by its path and
    the sha256 of its content (`of`), which the hess stage checks again; its
    geometry must be R0's (`stages.ground_modes`)."""
    path: str
    sha256: str

    @classmethod
    def of(cls, path):
        """The declaration of the file at `path`, its content hashed now."""
        path = pathlib.Path(path).resolve()
        return cls(str(path), hashlib.sha256(path.read_bytes()).hexdigest())


@dataclass(frozen=True)
class Policies:
    """The procedural choices that move a number, each one explicit.

    nudge_bohr: the largest atomic displacement of the seeded
        symmetry-breaking start of every excited walk (`start_nudge`); 0
        starts each walk exactly at its geometry and hands it the evaluation
        there as its first point.
    far_start: a `FarStart` for the S1 walk, or None to walk from R0; under
        scheme B the walk starts on a loop surface built there.
    refreeze: rebuild the frozen conventions at each excited minimum and walk
        again while the drift exceeds REFREEZE_TOL_MEV (`refreeze_pass`).
    saddle_check: difference the state's force into its Hessian at each
        excited minimum and leave a saddle along its negative mode.
    s0_saddle_check: the same at the ground-state minimum the s0 stage walks
        to, before any stage is built on it; refused where that stage walks
        nothing (r0 'input'). Off by default: the hess stage flags a saddle
        there but stays on it.
    df_check: after vert, s1 and t1, the ISDF-vs-DF acceptance check at the
        stage's geometry (`df_check.check_stage`); the rate refuses a failed
        one.
    hessian: the S0 Hessian's route (HESSIAN_ROUTES).
    external_hessian: the `ExternalHessian` of the 'external' route, else
        None.
    tda_t1_minimum: a scheme-B full-BSE run's `TdaMinimum` (refused
        elsewhere): the T1 single point of a triplet walk stopped by the full
        kernel's instability; None leaves such a walk unrelaxed and flagged.
    relaxed_solvation: in a continuum, where the relaxed states and their
        walks stand (RELAXED_SOLVATION); the vertical stage is
        non-equilibrium either way.
    scf_warm_start: start each walk's SCF from the previous geometry's
        density.
    engine: the walk's optimizer (ENGINES).
    scf_finish: 'diis', or second-order steps at the end ('newton').
    properties: PROPERTY_SETS, what the vertical stage and the walks'
        minima compute besides the energies; 'energies' skips the spin-orbit
        table and every coupling (a vertical of a large cluster, where the
        spin-orbit pass dominates; a molecule whose couplings are refused).
    r0: R0_ROUTES, where R0 comes from: 'walk' relaxes the ground state from
        the input geometry (the s0 stage), 'input' takes the input geometry
        as it is (a frame of a film or a trajectory), with no SCF.
    t1_start: T1_STARTS, where the T1 walk starts: 's1' the S1 minimum,
        on the S1 walk's final Hessian; 'r0' R0, nudged as the S1 walk is,
        on no prior Hessian, and no S1 walk needed (a triplet's own
        relaxation from the ground-state structure); 'far' the geometry of
        `t1_far_start`, nudged, on no prior Hessian, and no S1 walk needed.
    t1_far_start: the `FarStart` of the T1 walk under t1_start 'far' (and
        only there), else None: a chain built at that geometry, or under
        scheme B a loop surface there, and the walk starting there.
    hold_point_group: hold every excited walk in the point group of its
        start (`Base.geometry.point_group`): the start symmetrized onto it, the
        nudge and the force projected onto its totally symmetric
        displacements, so a state keeps its irrep and states of other irreps
        cannot mix into it. For a state whose minimum keeps the group; one
        that distorts out of it ends on the symmetric saddle. Refused with
        the saddle check, whose escape leaves the group.
    vert_derivatives: whether the vertical stage at R0 also computes the
        spin-orbit table and the derivatives (the spin-orbit derivatives and
        the derivative couplings). No rate reads them: every rate takes its
        spin-orbit elements, Herzberg-Teller and internal conversion from
        the S1 and T1 minima. Off by default (the R0 record holds the
        spectrum, energies, oscillator strengths and dipoles, its table and
        derivatives withheld, `minimum.R0_SOC_WITHHELD`,
        `minimum.R0_DERIVATIVES_WITHHELD`); on for diagnostics.
    point_states: the states of POINT_STATES the point stage evaluates
        (energy-only scheme-B equilibrium loops at R0), None for all three.
    span_kept: the count of overlap eigenvectors every SCF of the run keeps
        under its cut (declared, or MBPTcode's own), in place of the count at
        the input geometry (`chain.span_choice`); None counts it there. Two
        runs whose energies are subtracted (an S0 walk and its excited
        partner started from different geometries) give the second the
        count the first recorded (its stamp's 'span' 'n_kept'), so both
        stand in one span.
    """
    nudge_bohr: float
    far_start: Optional[FarStart]
    refreeze: bool
    saddle_check: bool
    df_check: bool
    hessian: str
    relaxed_solvation: str
    scf_warm_start: bool
    engine: str
    scf_finish: str
    external_hessian: Optional[ExternalHessian]
    tda_t1_minimum: Optional[TdaMinimum]
    r0: str = 'walk'
    properties: str = 'all'
    t1_start: str = 's1'
    hold_point_group: bool = False
    t1_far_start: Optional[FarStart] = None
    vert_derivatives: bool = False
    restart_from: Optional[RestartRecord] = None
    point_states: Optional[tuple] = None
    span_kept: Optional[int] = None
    s0_saddle_check: bool = False


@dataclass(frozen=True)
class TadfModel:
    """The TADF rate table (`rate_models.tadf_rate_table`): every
    spin-orbit derivative analytic, from the minima's own evaluations."""
    name: str = 'tadf'


@dataclass(frozen=True)
class UiscModel:
    """The UISC protocol of Samanta, Kim, Coropceanu and Bredas, J. Am.
    Chem. Soc. 139, 4042 (2017), and ours one approximation at a time
    (`uisc`): |dV/dq| by finite differences of |V|^2 along the n_modes
    promoting modes of largest Huang-Rhys weight, `dq` (dimensionless) each
    way, over the lowest `s_block` singlets and `t_block` triplets at each
    crossing's initial minimum; `lambda_samanta` the reorganization energies
    (eV) their Sec. 2 scans with S = 0."""
    n_modes: int
    dq: float
    s_block: int
    t_block: int
    lambda_samanta: tuple
    name: str = 'uisc'


@dataclass(frozen=True)
class Declaration:
    """One run (module docstring). Every field is required.

    ground: GROUNDS, E_0 under the excited state.
    reference: the Kohn-Sham functional of the mean field and of E_0.
    environment: 'gas' or a continuum as `src.environments.medium.parse`
        reads it: a solvent of pyscf's SMD table, 'eps=EPS_S,n2=N2', or the
        older 'N2:EPS_STATIC', each optionally ',cavity=NAME'.
    solvent_scheme: SOLVENT_SCHEMES, how every state of the run stands in the
        environment: 'gas' in the gas phase and only there; in a continuum
        'scheme-a' or a scheme-B one (SCHEME_B). One scheme per run:
        every record holds it and a record of another scheme is refused.
    kernel: KERNELS. singlet, triplet: the emitting singlet and the triplet
        reservoir, 1 = lowest. n_states: the roots of each spin every
        evaluation reports, above both followed states.
    qp_states: the `QPStates` declaration of the explicit set; an adaptive
        set's targets are the followed singlet and triplet.
    rate_model: `TadfModel()` or a `UiscModel`.
    numerics: the run's `Numerics`; its scf route, mean-field grid, the
        factors' grid level, the BSE Davidson and the span cut are read from
        it. numerics.span.cut None solves every SCF in the full basis, where
        a molecule whose orbital densities the factors miss is refused (no
        cut is chosen by refusal); a declared cut solves it in the
        canonical span above that overlap eigenvalue, at the input geometry's
        count. hessian_numerics: the finite-difference Hessian's numerics,
        derived from `numerics` (`Numerics.derive`), or `numerics` itself
        where they already are the Hessian's; required for the numerical
        route and refused for the analytic one.
    temperature: K. lambda_env_ev: the classical reorganization of the
        surroundings, eV.
    manifold_gaps: MANIFOLD_GAP_RULES, the gaps of the rate table's state
        manifold (`rates.ManifoldGaps`): 'stacked', each state at its spin's
        adiabatic energy plus its vertical splitting at the crossing's
        initial minimum; 'adiabatic', each state at its own minimum, which
        the run relaxes for S1 and T1 only (the manifold then holds those
        two and is marked incomplete).
    recipe: the named recipe the run's choices were filled from
        (`recipes`), 'none' for the opt-out, or None where it names none
        (a run with a stage beyond s0 and vert then takes 'walk',
        `recipes.resolved_declaration`). It names how the choices were
        asked for, not a choice: the identity leaves it out.
    realization: REALIZATIONS, how the excited-state surface is realized:
        'isdf' the separable chain (the default); 'df' the density-fitted
        factor, chi0 summed in frequency; 'df_tau' the density-fitted factor,
        chi0 on the separable chain's time grid (the ISDF benchmark's). A
        density-fitted realization stands in the gas phase on a
        density-fitted mean field and fits in the basis's paired RI set; the
        identity leaves the default out.
    singlet_transition: ((k, l, w), ...) or None, the scheme-B singlet chosen
        by its character -- the root whose amplitudes overlap HOMO-k ->
        LUMO+l (weighted w) most at its first evaluation
        (`state_model.transition_anchor`) -- instead of by the index
        `singlet`; refused outside scheme B and without root following;
        None (the default) takes the index, and the identity leaves it out.
    """
    system: System
    ground: str
    reference: str
    environment: str
    solvent_scheme: str
    kernel: str
    singlet: int
    triplet: int
    n_states: int
    qp_states: QPStates
    numerics: Numerics
    hessian_numerics: Optional[Numerics]
    policies: Policies
    temperature: float
    lambda_env_ev: float
    rate_model: object
    manifold_gaps: str
    recipe: Optional[str] = None
    realization: str = 'isdf'
    singlet_transition: Optional[tuple] = None

    def __post_init__(self):
        refuse_missing(self)
        refuse_realization(self)
        if self.recipe is not None and self.recipe not in RECIPES:
            raise DeclarationRefused(f'recipe {self.recipe!r} not in '
                                     f'{tuple(RECIPES)}')
        refuse_choices(self)
        refuse_restart(self)
        refuse_point_states(self)
        if self.singlet_transition is not None and (self.one_shot
                                                    or not self.scheme_b):
            # the vertical stage picks it, which the one-shot scheme has not
            raise DeclarationRefused(
                'singlet_transition chooses the scheme-B singlet by its character; '
                f'solvent scheme {self.solvent_scheme!r} takes it by index')
        refuse_environment(self)
        refuse_states(self)
        refuse_grids(self)
        refuse_hessian_numerics(self)
        refuse_scheme(self)
        refuse_ground_hessian(self)

    # --------------------------------------------------------------- reads
    @property
    def gas(self):
        """Whether the run stands in the gas phase."""
        return self.environment == GAS

    @property
    def solvation(self):
        """What the relaxed states stand in: 'gas', or the continuum's
        mode."""
        return GAS if self.gas else self.policies.relaxed_solvation

    @property
    def scheme_b(self):
        """Whether every state stands in surface charges a loop outside the
        chain holds: the state's own, or in the one-shot scheme S0's."""
        return self.solvent_scheme in SCHEME_B

    @property
    def one_shot(self):
        """Whether an excited state is solved once in S0's charges, with no
        loop of its own (`solvent_vocabulary.ONE_SHOT`)."""
        return self.solvent_scheme == ONE_SHOT

    @property
    def scheme_b_noneq(self):
        """Whether the excited states walk and stand in S0's slow charges."""
        return SCHEME_B.get(self.solvent_scheme) == 'nonequilibrium'

    @property
    def scheme_b_lr(self):
        """Whether a scheme-B singlet carries the linear-response term."""
        return self.scheme_b and self.solvent_scheme not in SCHEME_B_BARE

    @property
    def environment_dir(self):
        """The environment as a directory name ('gas', 'toluene',
        '2.2_7.6')."""
        return self.environment.replace(':', '_')

    @property
    def handover(self):
        """Whether a walk starts where an evaluation already holds its force,
        which it takes as its first point; a nudged walk starts elsewhere."""
        return self.policies.nudge_bohr == 0.0

    @property
    def mean_field_name(self):
        """The mean field's route and, for ISDF-K, its grid and a declared
        fit (`scf_fit`): the test set and the pivoted points."""
        scf = self.numerics.scf
        if scf.route == 'df':
            return 'DF jkfit'
        fit = scf_fit(self.numerics)
        if fit is None:
            return f'ISDF-K {scf.grid_level}'
        test_set, points, per_atom = fit
        count = ('' if test_set != 'ao_products' else
                 ' on the default count of pivoted points' if points is None
                 and per_atom is None else
                 f' on {per_atom} pivoted points a atom' if points is None
                 else f' on {points} pivoted points')
        return f'ISDF-K {scf.grid_level}, {test_set} fit{count}'

    @property
    def mean_field_fit(self):
        """The mean field named for a log line, with the fit its ISDF-K
        exchange stands on (`scf_fit_text`); `mean_field_name` is the stamp's
        and stays as it is."""
        return scf_fit_text(self.numerics)

    def to_record(self):
        """The declaration as plain values (`record_io`), numerics by their
        own record."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out['system'] = asdict(self.system)
        out['policies'] = asdict(self.policies)
        out['qp_states'] = asdict(self.qp_states)
        out['rate_model'] = asdict(self.rate_model)
        out['numerics'] = self.numerics.to_record()
        out['hessian_numerics'] = (None if self.hessian_numerics is None
                                   else self.hessian_numerics.to_record())
        return out

    def identity(self):
        """sha256 of the whole declaration; the numerics by their identity
        (provenance is not a choice)."""
        out = self.to_record()
        out.pop('recipe')
        # the default realization leaves the identity what it was before
        # the field existed
        if out.get('realization') == 'isdf':
            out.pop('realization')
        # and a singlet taken by its index, the one before the field existed
        if out.get('singlet_transition') is None:
            out.pop('singlet_transition', None)
        # and a walk held in no point group, the one before the field existed
        if not out['policies'].get('hold_point_group'):
            out['policies'].pop('hold_point_group', None)
        # and no restart from another store's record
        if out['policies'].get('restart_from') is None:
            out['policies'].pop('restart_from', None)
        # and the point stage's states left at all of them
        if out['policies'].get('point_states') is None:
            out['policies'].pop('point_states', None)
        # and the span counted at the input geometry
        if out['policies'].get('span_kept') is None:
            out['policies'].pop('span_kept', None)
        # and a ground-state minimum no saddle check looks at
        if not out['policies'].get('s0_saddle_check'):
            out['policies'].pop('s0_saddle_check', None)
        out['numerics'] = self.numerics.identity()
        out['hessian_numerics'] = (None if self.hessian_numerics is None
                                   else self.hessian_numerics.identity())
        return record_hash(out)


def scf_fit(numerics):
    """(test_set, pivot_points, pivot_points_per_atom) the ISDF-K mean field
    is fitted on, or None for its level's tabulated fit (and for a
    density-fitted one): the mean field's own declaration
    (`ScfNumerics.test_set`, `pivot_points`, `pivot_points_per_atom`; the
    parent is the --scf-grid level's), a pivot count or a per-atom count
    alone meaning the AO-product fit. The factors' fit (`IsdfNumerics`)
    never reaches it."""
    scf = numerics.scf
    if scf.route != 'isdf' or (scf.test_set is None
                               and scf.pivot_points is None
                               and scf.pivot_points_per_atom is None):
        return None
    return (scf.test_set or ISDF_DEFAULT_TEST_SET, scf.pivot_points,
            scf.pivot_points_per_atom)


def scf_fit_record(numerics):
    """The mean field's fit as resolved, for a stage record's body (not its
    stamp, so no identity moves): route, grid level, the test set the
    ISDF-K exchange stands on (the level's tabulated 'duchemin_blase' where
    none is declared), the declared pivot count and per-atom count, and
    whether the pivoted fit came from a count given alone ('implied')."""
    scf = numerics.scf
    out = {'route': scf.route, 'grid_level': scf.grid_level,
           'test_set': None, 'pivot_points': None,
           'pivot_points_per_atom': None, 'implied': False}
    if scf.route != 'isdf':
        return out
    fit = scf_fit(numerics)
    if fit is None:
        out['test_set'] = ISDF_DUCHEMIN_BLASE
        return out
    out.update(test_set=fit[0], pivot_points=fit[1],
               pivot_points_per_atom=fit[2], implied=scf.test_set is None)
    return out


def scf_fit_text(numerics):
    """The mean field and its fit in words, for the header and the stage
    logs: the tabulated Duchemin-Blase grid of the level, or the
    ao_products pivoted fit with its count (or the per-atom rule it comes
    from), and where a pivot count given alone chose that fit, the flag that
    implied it."""
    rec = scf_fit_record(numerics)
    if rec['route'] != 'isdf':
        return 'DF jkfit'
    level = rec['grid_level']
    if rec['test_set'] == ISDF_DUCHEMIN_BLASE:
        return (f'ISDF-K {level} (SCF fit: tabulated Duchemin-Blase grid, '
                f'level {level})')
    points, per_atom = rec['pivot_points'], rec['pivot_points_per_atom']
    count = (f'{points} points' if points is not None else
             f'points by the per-atom rule, {per_atom} per atom'
             if per_atom is not None else
             f'points by the default rule, {ISDF_PIVOT_POINTS_PER_ATOM} per '
             f'atom, {ISDF_SCF_PIVOTS_PER_ATOM_PAST_NEON} with an atom past '
             f'neon, which counts {ISDF_HEAVY_PIVOT_WEIGHT}')
    implied = ''
    if rec['implied']:
        flag = ('--scf-pivot-points' if points is not None
                else '--scf-pivot-points-per-atom')
        implied = f'; implied by {flag}'
    return (f'ISDF-K {level} (SCF fit: {rec["test_set"]} pivoted fit, '
            f'{count}{implied})')


def refuse_missing(obj):
    """Refuse a declaration (or one of its parts) with a field left None
    where the field admits no None (OPTIONAL), or of the wrong kind."""
    parts = {'system': System, 'policies': Policies}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if value is None and f'{type(obj).__name__}.{f.name}' not in OPTIONAL:
            raise DeclarationRefused(
                f'{type(obj).__name__}.{f.name} is not declared: every field '
                f'is explicit, nothing defaults')
        if f.name in parts and not isinstance(value, parts[f.name]):
            raise DeclarationRefused(f'{f.name} is a {parts[f.name].__name__}')
        if f.name in parts:
            refuse_missing(value)
    if isinstance(obj, Declaration) and not isinstance(obj.numerics, Numerics):
        raise DeclarationRefused('numerics is the run\'s one Numerics')


def choose(name, value, allowed):
    """Refuse `value` of field `name` outside `allowed`."""
    if value not in allowed:
        raise DeclarationRefused(f'{name}={value!r} not in {allowed}')


def refuse_environment(d):
    """Refuse an environment that names no medium (`medium.parse`): an unknown
    solvent, a medium with only one of its two constants, an unknown cavity."""
    try:
        parse_medium(d.environment)
    except ValueError as err:
        raise DeclarationRefused(f'environment {d.environment!r}: {err}') from err


def _atom_lines(atom):
    """The atoms of a pyscf atom string, one entry each."""
    return [p for p in (s.strip() for s in str(atom).replace('\n', ';').split(';'))
            if p]


def refuse_restart(d):
    """Refuse a restart record that cannot start its leg: a stage other than
    s0/s1/t1, an S1 or T1 restart beside that walk's own far start, an S0
    restart where R0 is the input geometry (no S0 walk)."""
    r = d.policies.restart_from
    if r is None:
        return
    if r.stage not in ('s0', 's1', 't1'):
        raise DeclarationRefused(f'restart_from: a {r.stage!r} record; a walk '
                                 "restarts from an 's0', 's1' or 't1' progress record")
    if r.stage == 's1' and d.policies.far_start is not None:
        raise DeclarationRefused('restart_from an s1 record and far_start: the S1 '
                                 'walk starts at one of them')
    if r.stage == 't1' and d.policies.t1_far_start is not None:
        raise DeclarationRefused('restart_from a t1 record and t1_far_start: the '
                                 'T1 walk starts at one of them')
    from src.photophysics.walks import refuse_foreign_molecule
    try:
        refuse_foreign_molecule(r.path, d.system.atom,
                                len(_atom_lines(d.system.atom)))
    except ValueError as exc:
        raise DeclarationRefused(f'restart_from: {exc}') from exc
    if r.stage == 's0' and d.policies.r0 == 'input':
        raise DeclarationRefused("restart_from an s0 record under r0 'input': R0 is "
                                 'the input geometry and no S0 walk runs')


def refuse_point_states(d):
    """Refuse point states outside POINT_STATES, repeated or none, and
    any outside scheme B: the point stage's energies are its equilibrium
    loops."""
    states = d.policies.point_states
    if states is None:
        return
    states = tuple(states)
    if not states or len(set(states)) != len(states) or not set(states) <= set(
            POINT_STATES):
        raise DeclarationRefused(f'point_states {states!r}: one or more of '
                                 f'{POINT_STATES}, each once')
    if not d.scheme_b:
        raise DeclarationRefused(
            'point_states: the point stage evaluates scheme-B equilibrium '
            f'loops; solvent scheme {d.solvent_scheme!r} has none')


def refuse_choices(d):
    """Refuse a named choice outside its allowed values, and a part of the
    wrong kind."""
    p = d.policies
    choose('kernel', d.kernel, KERNELS)
    choose('ground', d.ground, GROUNDS)
    choose('numerics.qp.residue_route', d.numerics.qp.residue_route,
           RESIDUES)
    if not isinstance(d.qp_states, QPStates):
        raise DeclarationRefused('qp_states is a QPStates')
    if not isinstance(d.rate_model, (TadfModel, UiscModel)):
        raise DeclarationRefused('rate_model is a TadfModel or a UiscModel')
    choose('manifold_gaps', d.manifold_gaps, MANIFOLD_GAP_RULES)
    choose('policies.relaxed_solvation', p.relaxed_solvation,
           RELAXED_SOLVATION)
    choose('policies.hessian', p.hessian, HESSIAN_ROUTES)
    choose('policies.engine', p.engine, ENGINES)
    choose('policies.r0', p.r0, R0_ROUTES)
    choose('policies.t1_start', p.t1_start, T1_STARTS)
    if (p.t1_start == 'far') != (p.t1_far_start is not None):
        raise DeclarationRefused(
            f'policies.t1_start {p.t1_start!r} with '
            f'policies.t1_far_start {"set" if p.t1_far_start else "None"}: '
            f"the T1 walk starts at the geometry of t1_far_start under "
            f"t1_start 'far', and t1_far_start is read nowhere else")
    choose('policies.properties', p.properties, PROPERTY_SETS)
    choose('policies.scf_finish', p.scf_finish, SCF_FINISH)
    choose('solvent_scheme', d.solvent_scheme, SOLVENT_SCHEMES)
    choose('numerics.scf.route', d.numerics.scf.route, SCF_ROUTES)
    if d.numerics.qp.residue_route == CONTINUATION_ROUTE:
        if d.qp_states.kind == 'adaptive':
            raise DeclarationRefused(
                f'qp_states adaptive with residues {CONTINUATION_ROUTE!r}: the '
                'selection budgets the pole model against the continuation, '
                'which here solves the set itself; declare admitted, frontier, '
                'valence or all')
        if d.numerics.qp.hamiltonian:
            raise DeclarationRefused(
                f'numerics.qp.hamiltonian with residues {CONTINUATION_ROUTE!r}: '
                "the quasiparticle Hamiltonian's groups are solved on the pole "
                "model's poles, which the continuation does not build "
                '(--no-qp-hamiltonian)')
    unsolvated = solvated_window_refusal(d.numerics.qp)
    # the bare arms' charges act through the mean field alone
    bare = d.scheme_b and not d.scheme_b_lr
    if unsolvated is not None and not d.gas and not bare:
        raise DeclarationRefused(
            f'environment {d.environment!r}: {unsolvated}')
    cut = d.numerics.span.cut
    if cut is not None and not 0 < cut < 1:
        raise DeclarationRefused(
            f'numerics.span.cut={cut!r}: None (the full basis) or an overlap '
            f'eigenvalue between 0 and 1')
    if p.span_kept is not None and (
            isinstance(p.span_kept, bool) or int(p.span_kept) != p.span_kept
            or p.span_kept < 1):
        raise DeclarationRefused(
            f'policies.span_kept={p.span_kept!r}: a count of overlap '
            f'eigenvectors is a positive integer')
    if p.nudge_bohr < 0:
        raise DeclarationRefused(f'policies.nudge_bohr={p.nudge_bohr}: '
                                 'a displacement is not negative')
    if p.hold_point_group and p.saddle_check:
        raise DeclarationRefused(
            'policies.hold_point_group with the saddle check: a held walk '
            'cannot leave its point group along the negative mode the check '
            'escapes on; run the check without the hold')
    if p.s0_saddle_check and p.r0 == 'input':
        raise DeclarationRefused(
            "policies.s0_saddle_check with r0 'input': the check tests the "
            'minimum the s0 stage walks to, and the input geometry is taken '
            'as it is')


def refuse_states(d):
    """Refuse followed states the evaluations cannot reach: the adaptive
    set's targets, the Davidson's roots and the state above each followed
    one."""
    targets = (('singlet', d.singlet - 1), ('triplet', d.triplet - 1))
    if d.qp_states.kind == 'adaptive' and \
            tuple(d.qp_states.targets or ()) != targets:
        raise DeclarationRefused(
            f'the adaptive set holds its budget for the followed states '
            f'{targets}, not {d.qp_states.targets}')
    nroots = d.numerics.bse.nroots
    if nroots is None or d.n_states >= nroots:
        raise DeclarationRefused(
            f'n_states={d.n_states} must lie below numerics.bse.nroots'
            f'={nroots}: the Davidson refuses an unconverged root up to '
            f'the highest one read')
    if max(d.singlet, d.triplet) + 1 > d.n_states:
        raise DeclarationRefused(
            'n_states must include the state above the singlet and the '
            'triplet followed: the second-order coupling runs through it')
    if min(d.singlet, d.triplet) < 1:
        raise DeclarationRefused('singlet and triplet count from 1')


def refuse_realization(d):
    """Refuse a realization not in REALIZATIONS or closed
    (`recipes.CLOSED_REALIZATIONS`), and a density-fitted one outside the
    gas phase, on a
    mean field of another route than
    SCF_OF_REALIZATION names, fitted in another auxiliary basis than the
    basis's paired RI set, declaring an ISDF grid it would not read, or
    asking for the ISDF-vs-DF check."""
    if d.realization not in REALIZATIONS:
        raise DeclarationRefused(f'realization {d.realization!r} not in '
                                 f'{REALIZATIONS}')
    if d.realization in CLOSED_REALIZATIONS:
        raise DeclarationRefused(CLOSED_REALIZATIONS[d.realization])
    if d.numerics.qp.exact_poles and d.realization == 'isdf':
        raise DeclarationRefused(
            'numerics.qp.exact_poles is built on the density-fitted factor: '
            "take realization 'df_tau'")
    if d.realization == 'isdf':
        return
    if d.environment != GAS:
        raise DeclarationRefused(f'realization {d.realization!r} stands in '
                                 'the gas phase')
    want = SCF_OF_REALIZATION[d.realization]
    if d.numerics.scf.route != want:
        raise DeclarationRefused(
            f'realization {d.realization!r} stands on a {want!r} mean field; '
            f'numerics.scf.route is {d.numerics.scf.route!r}')
    if d.numerics.isdf.auxbasis is not None:
        raise DeclarationRefused(
            f'realization {d.realization!r} fits in the basis\'s paired RI '
            'set, the auxiliary basis the separable fit stands on; '
            'numerics.isdf.auxbasis names another')
    if d.numerics.isdf.level is not None:
        raise DeclarationRefused(
            f'realization {d.realization!r} reads the density-fitted factor '
            'and no ISDF grid; numerics.isdf.level names one')
    if d.policies.df_check:
        raise DeclarationRefused(
            f'policies.df_check checks the ISDF chain against density '
            f'fitting; realization {d.realization!r} is density-fitted')


def refuse_grids(d):
    """Refuse a factor grid (realization isdf) or an ISDF-K mean field not
    declared by its level."""
    if d.realization == 'isdf' and d.numerics.isdf.level is None:
        raise DeclarationRefused('numerics.isdf.level: the factors\' grid '
                                 'is declared by its level')
    if d.numerics.scf.route == 'isdf' and d.numerics.scf.grid_level is None:
        raise DeclarationRefused('numerics.scf.grid_level: an ISDF-K mean '
                                 'field is declared on a grid level')


def refuse_hessian_numerics(d):
    """Refuse Hessian numerics the route does not read, or that are neither
    the run's numerics nor derived from them, and an external Hessian file
    on another route or none on the external one."""
    external = d.policies.external_hessian
    if (d.policies.hessian == 'external') != (external is not None):
        raise DeclarationRefused(
            'policies.external_hessian is the file of the external Hessian '
            'route and of no other: declare both or neither')
    if external is not None and not isinstance(external, ExternalHessian):
        raise DeclarationRefused('policies.external_hessian is an '
                                 'ExternalHessian')
    if d.policies.hessian != 'numerical':
        if d.hessian_numerics is not None:
            raise DeclarationRefused('hessian_numerics is read by the '
                                     'numerical Hessian only')
        return
    h = d.hessian_numerics
    if h is None:
        raise DeclarationRefused(
            'the numerical Hessian needs hessian_numerics, derived from '
            'numerics (Numerics.derive) with its grid')
    if h.parent != d.numerics.identity() and \
            h.identity() != d.numerics.identity():
        raise DeclarationRefused(
            'hessian_numerics is neither numerics nor derived from them (its '
            'parent is not numerics.identity())')


def refuse_ground_hessian(d):
    """Refuse an analytic Hessian the declared ground state does not have:
    the density-fitted twin's is E_KS's alone, and the ground state's own
    ('analytic') covers the gas phase and the state-specific loop of the
    scheme-B environments, on an LDA, GGA or hybrid reference
    (`orbital_tangents.refuse_unsupported_mean_field`, asked here before the
    first SCF)."""
    if d.policies.hessian == 'analytic':
        if d.environment != GAS and not d.scheme_b:
            raise DeclarationRefused(
                f'policies.hessian analytic: the gas phase or a state-specific '
                f'loop (scheme B); the reaction field of {d.solvent_scheme} in '
                f'{d.environment} is not differentiated twice. Take the '
                f'numerical route or an external file')
        if (libxc.xc_type(d.reference) not in ('HF', 'LDA', 'GGA')
                or libxc.is_nlc(d.reference)):
            raise DeclarationRefused(
                f'policies.hessian analytic: the reference {d.reference!r} is '
                f'a meta-GGA or carries a VV10 kernel, which the second '
                f'derivative does not cover. Take the numerical route or an '
                f'external file')
    if d.policies.hessian == 'analytic-df' and d.ground != 'dft':
        raise DeclarationRefused(
            f'policies.hessian analytic-df: E_0 is {d.ground}, which has no '
            f'analytic Hessian in pyscf; take its own (--hessian analytic), '
            f'the numerical route (central differences of its force) or an '
            f'external file, or declare --ground dft')


#: What scheme B does not run, each with the reason (`refuse_scheme`).
SCHEME_B_REFUSES = (
    (lambda d: d.numerics.span.cut is not None,
     'numerics.span.cut: the loop solves every SCF in the full basis'),
    (lambda d: d.numerics.scf.conv_tol_grad > STATE_MODEL_SCF_GRAD_TOL,
     f'numerics.scf.conv_tol_grad: a state model\'s SCF converges to '
     f'{STATE_MODEL_SCF_GRAD_TOL:.0e} or tighter'),
    (lambda d: d.numerics.solvent.loop_tol_energy < d.numerics.scf.conv_tol,
     'numerics.solvent.loop_tol_energy: below the SCF\'s conv_tol the loop\'s G '
     'cannot settle and every loop runs to its cycle cap'),
    (lambda d: d.policies.df_check,
     'policies.df_check: scheme B has no density-fitted route to check '
     'against (its forces are gated against their own differences)'),
    (lambda d: d.policies.scf_finish != 'diis',
     'policies.scf_finish: the state model converges its SCF by DIIS'),
    (lambda d: d.policies.relaxed_solvation != SCHEME_B[d.solvent_scheme],
     'policies.relaxed_solvation: scheme-b-eq(-bare) and one-shot-ss declare '
     'the relaxed states in equilibrium, scheme-b-noneq(-bare) in '
     'non-equilibrium'),
    (lambda d: d.qp_states.kind == 'adaptive',
     'qp_states: the adaptive set is selected by its own chain, where each '
     'scheme-B surface (each vertical, each refreeze) builds one; the run '
     'carries one resolved set over its surfaces (chain.CarriedQPSet): '
     'declare admitted, valence or all'),
    (lambda d: not isinstance(d.rate_model, TadfModel),
     'rate_model: the UISC stage rebuilds chains outside the loop'),
    (lambda d: d.numerics.qp.residue_route == CONTINUATION_ROUTE,
     f'numerics.qp.residue_route: every loop cycle takes a relaxed density, '
     f'whose reverse pass {CONTINUATION_ROUTE!r} does not have'),
)


def refuse_scheme(d):
    """Refuse a solvent scheme that does not match the environment, and under
    scheme B every choice the loop does not run (SCHEME_B_REFUSES); a TDA T1
    minimum where it is not read."""
    if d.gas != (d.solvent_scheme == GAS):
        raise DeclarationRefused(
            f'solvent_scheme={d.solvent_scheme!r} in environment '
            f'{d.environment!r}: \'gas\' is the scheme of the gas phase, '
            f'and of it alone')
    if d.policies.tda_t1_minimum is not None and not (
            d.scheme_b and d.kernel == 'bse'):
        raise DeclarationRefused(
            'policies.tda_t1_minimum: the Tamm-Dancoff T1 minimum is the T1 '
            'single point of a scheme-B run on the full BSE whose triplet walk '
            'stops at the instability; no other run reads it')
    if not d.scheme_b:
        return
    for refused, why in SCHEME_B_REFUSES:
        if refused(d):
            raise DeclarationRefused(f'{d.solvent_scheme}: {why}')
