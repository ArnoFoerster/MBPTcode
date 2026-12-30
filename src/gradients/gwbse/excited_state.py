"""The excited-state potential-energy surface of the cubic BSE@GW gradient.

The gradient chain in `qp_space_time`/`bse_isdf`/`isdf_derivatives` returns
dOmega/dR, the derivative of an EXCITATION energy. A geometry optimization
needs the derivative of the excited state's TOTAL energy,

    E_ex(R) = E_0(R) + Omega(R),     dE_ex/dR = dE_0/dR + dOmega/dR

with E_0 the mean-field ground state, so the ground-state gradient is added
here and never inside the chain. That split matters for what comes after it:
in an ADIABATIC singlet-triplet gap the two states sit at DIFFERENT minima, so
E_0 does not cancel between them and has to be carried consistently.

THE FROZEN CONVENTIONS. The chain fixes its discrete choices at the
reference geometry -- the quasiparticle set, the Newton branch with the pole
guard it steps around and the seed it starts from, the pole model's
positions, the contour-deformation quadrature, the residue backend, the
degenerate blocks and quasiparticle-Hamiltonian groups, and the scissor the
orbitals OUTSIDE the set carry -- because each is a discontinuity in the
surface otherwise. They live in ONE object, `self.conventions`
(`gradients.gwbse.conventions.FrozenConventions`), keyed by orbital identity: each
forward resolves them at its geometry by orbital overlap, a near-degenerate
group by its span, and refuses where an orbital has left its unit; the
kernels read them as `self.resolved`, in that geometry's indices. The frame
orientation and the interpolation pair layout are the factorization's
(`FrozenFactorization`). `refreeze` rebuilds them at a new geometry with the
same settings, which is how the optimizer in `src/properties/optimize.py`
measures the drift of the surface it walked from the one the fit would
choose at the end.

THE SURROUNDINGS enter through the chain's `environment`
(`src.environments.environment`): a polarizable continuum dresses the auxiliary gauge,
and the static reaction field that dressing implies (Eq. (18)) enters the
quasiparticle equation; fixed point charges enter the mean field; the gas
phase does nothing. The energy sees the whole of an environment or none of
it. The force takes the adjoint of the dressing from the environment and
carries Eq. (18) through the factors it is built from, so a solvated force
is analytic, for a restricted reference and a molecule. An environment
without a derivative says so through `differentiable`, and the chain then
reports energies and refuses forces rather than returning the gas-phase
adjoints, which would be wrong by the whole reaction-field response while
looking reasonable.

THE CASIDA STEP is dense while the (A, B) pair fits in BSE_DENSE_MAX_GB --
every root, in a fixed order, the only form a finite-difference check should
difference -- and production's ISDF Davidson (`solve_casida_davidson`) above
it, for either spin and either kernel (`bse_tda`: a Hermitian Davidson on
the action's A half, Y = 0). The adjoint is matrix-free either way, on the
static W the Davidson solved with; 'explicit' contracts the eigenvectors
against the three-index blocks of `bse_cache`, built at the first reverse
call, so an energy never pays for them; 'grid' (`isdf_bse_adjoint`) reverses
the ISDF block action and forms no three-index block. The two agree to
rounding, not in the bits.

SLICED FACTORS (`sliced=True`, over more than one rank) reach every stage
as ONE `SlicedFactors`: the Davidson block action reads its rows, and the
static W, the quasiparticle solve, the BSE cache and adjoint, the chi0 adjoint
and the nuclear assembly each gather what they read whole once and drop it,
so between geometries a rank holds its grid rows alone and every number is
the whole layout's bit for bit; in a continuum the bare gauge Eq. (18)
needs beside the dressed one is laid out in the same rows (`gauge_factor`).
On the row fit (`fit='rows'`) the same stages read the rows the
fit itself built, never a whole fit: bitwise the same at every rank count,
and another realization -- and, where the pair screen drops a pair, another
estimator -- than the replicated fit's (`FrozenFactorization`).

ONE FORWARD, SEVERAL STATES. Everything `forward` computes before the Casida
step -- the factors, the static screening, the reaction field, the
quasiparticle set and its tape, the outside scissor -- reads neither the spin
nor the root (`shared_forward`, a `SharedForward`); `solve_casida` solves one
spin on it (a `CasidaSolution`), and `root_gradient`, `interstate_gradient_of`
and `fold_to_nuclei` carry a seed on the two back to the nuclei. `spin_view` is a shallow
copy of a chain whose conventions are frozen, with another spin and root, so
a singlet and a triplet, or several roots, are solved and differentiated on
the same objects (`src.gradients.gwbse.state_manifold.StateManifold.evaluate`).

THE ADAPTIVE EXPLICIT SET (`qp_select=QPStates('adaptive')`). `qp_window` is
then the admitted window, the candidates. At the first forward one
analytic-continuation GW over the window (`qp_selection`) decides which of
them are solved explicitly; every other candidate (a HOLE) borrows the
explicit shift of the solved orbital its frozen tier map names. The
continuation SELECTS only: the energy and the force read the explicit roots
and the frozen map, never an AC number, so the force is the adjoint of the
explicit set exactly as for any other set. The partition is checked against
the production eigenvectors at the reference geometry and frozen for the
walk (`qp_partition`); `refreeze` selects it again at the new geometry,
GROW-ONLY: the selection there starts from the set the last surface solved
(`qp_floor`), so a refreeze pass may add states to the explicit set and
never drops one (`qp_growth` names what each pass carried and added).

Everything computed FROM this surface -- geometry optimization, normal modes,
Huang-Rhys factors, adiabatic gaps, reorganization energies, rates -- lives in
`src/properties/` and knows only the `PotentialEnergySurface` protocol.
"""
import copy
from dataclasses import replace

import numpy as np

from src.Base.factorization.distributed_isdf_jk import (
    release_interaction_kernels)
from src.Base.factorization.factor_storage import whole_shape
from src.Base import progress
from src.Base.curve_layout import refreeze_pass_number
from src.Base.utils.timing import stage as timed_stage
from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import (CD_NFREQ, CONTINUATION_ROUTE,
                                         GEOMETRIC_START_TOL, KAPPA,
                                         ROOT_FOLLOW_MARGIN_MIN,
                                         ROOT_FOLLOW_WEIGHT_MIN,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.numerics.constants import (QP_MODE_A_RESUMED,
                                         QP_SINGLE_LEVEL_BLOCK_TOL)
from src.gradients.gwbse.qp_factors import is_density_fitted
from src.gradients.rpa.chain_settings import CarriedGrids, chain_setting
from src.gradients.gwbse.diagnostics import chain_diagnostics
from src.gradients.gwbse.excited_hessian import ExcitedStateHessian
from src.Base.numerics.numerics import (numerics_identity, require_same_identity,
                                        solvated_window_refusal, stamp_of)
from src.Base.declaration import Excitation, SurfacePhysics
from src.environments.environment import (dresses_interaction,
                                          environment_label)
from src.Base.environment_seam import attached_environment
from src.Base.utils.record_io import record_hash
from src.Base.geometry.geometry import molecule_at
from src.SingleReference.GW.qp_selection import contiguous_range, merged_blocks
from src.SingleReference.LinearResponse.casida import solver_choice
from src.SingleReference.LinearResponse.davidson import DavidsonWarmStart
from src.SingleReference.LinearResponse.rpa_energy import declared_ground_state
from src.SingleReference.LinearResponse.space_time import static_screening_grid
from src.Base.pyscf.pyscf_interface import xc_hybrid_coeff
from src.Base.orbital_spaces import get_occ_virt_indices
from src.gradients.evaluation import Evaluation, GeometryCache, geometry_hash
from src.gradients.surface import PotentialEnergySurface, composed_force
from src.gradients.surface_identity import chain_identity, force_identity
from src.gradients.reference_mean_field import recorded_scf_fit
from src.gradients.rpa.factor_chain import (FactorChain, FrozenFactorization,
                                            OrbitalCapture)
from src.gradients.gwbse.reaction_field_adjoint import (added_reaction_field_adjoint,
                                                        reaction_field_backward,
                                                        reaction_field_shift,
                                                        static_screenings)
from src.gradients.isdf_adjoint_pieces import GaugeAdjoint
from src.gradients.mean_field_response import relaxed_multiplier
from src.gradients.gwbse.static_correction import (qp_xc_correction_Y,
                                                   qp_xc_correction_skeleton)
from src.gradients.gwbse.conventions import (FrozenConventions, ResolvedConventions,
                                             level_entry, refusal_recovered)
from src.gradients.surface import followed_root
from src.gradients.gwbse.qp_space_time import qp_gradient_space_time
from src.SingleReference.GW.qp_solve import (add_reaction_field,
                                             static_exchange_diagonal)
from src.gradients.gwbse.adaptive_selection import QuasiparticleSelection
from src.gradients.gwbse.qp_set import (QPHamiltonian, QuasiparticleSet,
                                        pole_condition_cuts)
from src.gradients.gwbse.reverse_fold import (HeldReverse, ReversePass,
                                              negated_adjoint, riding_sums)
from src.gradients.gwbse.state_following import StateFollower
from src.gradients.gwbse.qp_continued import ContinuedGrid
from src.gradients.gwbse.qp_exact_poles import EXACT_POLES
from src.gradients.gwbse.qp_zero_frequency import ZeroFrequencyGrid


def refuse_continuation_choices(numerics):
    """Refuse what the continuation (residue_route CONTINUATION_ROUTE) does
    not carry: the quasiparticle Hamiltonian, whose groups are solved on the
    pole model's common poles, and the adaptive set, which budgets the pole
    model's cost against the continuation's own shifts."""
    qp = numerics.qp
    if qp.residue_route in ZERO_FREQUENCY_ROUTES and qp.select is not None:
        raise ValueError(
            f'residues={qp.residue_route!r} with an adaptive set: the '
            'Hamiltonian at zero imaginary frequency holds every orbital and '
            'selects none.')
    if qp.residue_route != CONTINUATION_ROUTE:
        return
    if qp.hamiltonian:
        raise ValueError(
            f"residues={CONTINUATION_ROUTE!r} with the quasiparticle "
            'Hamiltonian: its groups are solved on the pole model\'s common '
            'poles fitted to the contour\'s screening, which the continuation '
            "does not build; solve the set diagonally (QP_SCHEME_D, "
            "--no-qp-hamiltonian) or take residues='sop'.")
    if qp.select is not None:
        raise ValueError(
            f"residues={CONTINUATION_ROUTE!r} with an adaptive set: the "
            'selection budgets the pole model against the continuation, '
            'which here solves the set itself; declare the set by kind '
            "(admitted, frontier, valence or all).")


def refuse_offdiagonal_choices(numerics):
    """Refuse an off-diagonal window (qp.offdiagonal) on residues other
    than the pole model's: its elements Sigma^c_pq(mu) are taken on
    each orbital's frozen poles. The switched pairs (qp.switch) take the same
    elements, and couple the quasiparticle Hamiltonian's units: they are
    refused off the pole model, without qp.hamiltonian, and beside a
    window."""
    qp = numerics.qp
    if (qp.hamiltonian and qp.switch is None and qp.offdiagonal is None
            and qp.offdiagonal_at != QP_MODE_A_RESUMED
            and qp.residue_route != CONTINUATION_ROUTE):
        raise ValueError(
            'qp.hamiltonian without the switched pairs or an off-diagonal '
            'window (the groups alone) solved its groups with the elements '
            'at their roots, which is retired; with the elements at mid-gap '
            'it couples nothing. Take the switched pairs (qp.switch, the '
            'default A_sw), the window (qp.offdiagonal), or the diagonal '
            'scheme (qp.hamiltonian False)')
    if qp.offdiagonal is not None and qp.residue_route != 'sop':
        raise ValueError(
            f'qp.offdiagonal with residues={qp.residue_route!r}: the '
            'off-diagonal elements of Sigma^c are taken on the pole model; '
            "take residues='sop' (or qp.offdiagonal None, the diagonal "
            'route)')
    if qp.switch is None:
        return
    if qp.residue_route != 'sop':
        raise ValueError(
            f'qp.switch with residues={qp.residue_route!r}: the switched '
            'pairs take the off-diagonal elements of Sigma^c on the pole '
            "model; take residues='sop' (or qp.switch None, --no-qp-switch)")
    if not qp.hamiltonian:
        raise ValueError(
            'qp.switch without qp.hamiltonian: the switched pairs couple the '
            "units of the quasiparticle Hamiltonian; set qp.hamiltonian (or "
            'qp.switch None: the diagonal scheme is QP_SCHEME_D)')
    if qp.offdiagonal is not None:
        raise ValueError(
            'qp.switch with qp.offdiagonal: the window couples its pairs '
            'whole already; take one of the two (qp.switch None, '
            '--no-qp-switch)')


def refuse_solvated_window(chain, numerics):
    """Refuse a scheme that does not run in a continuum
    (`numerics.solvated_window_refusal`) where the chain's environment
    dresses the interaction; charges that act through the mean field alone
    pass."""
    why, mol = solvated_window_refusal(numerics.qp), chain.mol0
    if why is not None and dresses_interaction(chain.environment_at(mol),
                                               chain.auxmol(mol)):
        raise NotImplementedError(why)


#: The records `surface_of` stamps on the surface it returns, which
#: `ExcitedStateChain.to_record` keeps beside the chain's own.
STAMPED_RECORDS = ('numerics', 'realization')


class CoupledLevelEquilibrium(ValueError):
    """The equilibrium-solvent shift (`ExcitedStateChain.equilibrium_shift`,
    its gradient) of a level the BSE's one-body operator couples to other
    orbitals (`_coupled_level`): Eq. (18) is per orbital, and the level is an
    eigenvalue of the coupled block."""


class HandedOverPoint:
    """The `first_point` attribute of a surface: the `FirstPoint` it was
    handed, stamped on arrival with the hash of the conventions the surface
    holds then, which are the ones the handed-over force was evaluated on."""

    def __get__(self, surface, owner):
        if surface is None:
            return self
        return surface.__dict__.get('_first_point')

    def __set__(self, surface, point):
        # a force taken on other numerics is a force of another surface
        if point is not None:
            require_same_identity(stamp_of(point.result[-1]),
                                  numerics_identity(surface),
                                  'first point handed over')
        if point is not None and point.conventions is None:
            point = replace(point, conventions=conventions_hash(surface))
        surface.__dict__['_first_point'] = point


def dipole_change(mol, drho):
    """(3,) the dipole change -Tr[r drho] of an AO density difference `drho`
    (electrons negative), in atomic units."""
    return -np.einsum('xmn,mn->x', mol.intor('int1e_r'), drho)


def held_part(chain, name, cls):
    """The part `cls` of `chain` held under `name`, built on first use.

    A part holds its chain and no state of its own: everything it reads or
    writes is the chain's. A shallow copy of the chain (a spin view, a walk's
    surface) shares the cached part, whose chain is the original, so the part
    is rebuilt for the copy; what was set on the old part (a probe) carries
    over.
    """
    key = f'_part_{name}'
    part = chain.__dict__.get(key)
    if part is None or part.chain is not chain:
        built = cls(chain)
        if part is not None:
            built.__dict__.update({k: v for k, v in part.__dict__.items()
                                   if k != 'chain'})
        chain.__dict__[key] = part = built
    return part


class ExcitedStateChain(ExcitedStateHessian, FactorChain,
                        PotentialEnergySurface):
    """Frozen conventions, and the energy and gradient that follow from them.

    The physics are the arguments: spin, root (`state`, zero-based), kernel
    (`bse_tda`), environment and reference mean field. How the surface is
    computed is ONE `Numerics` (`numerics`, held as `settings`): the
    factorization, the grids, caps and tolerances, the explicit set,
    residues and scissor, the eigensolver, adjoint and root following;
    `refreeze` carries it. Drivers build the chain through
    `properties.excitations.SurfaceSpec`. `scf_factory(mol) -> mf` gives a
    displaced geometry its mean field, converged to an orbital gradient of
    ~1e-11 (`check_scf_quality`).

    The eigensolver 'auto' is production's memory rule (`bse.solver_choice`,
    `solver_used`): dense while the Casida pair (A, B) fits in
    BSE_DENSE_MAX_GB, matrix-free above it, so at finite-difference sizes it
    is the dense route and costs those cases neither a number nor an
    ordering. The two root adjoints (BSE_ADJOINTS) are one surface: 'explicit'
    contracts the three-index blocks of `bse_cache`, 'grid' closes over the
    ISDF grid (`isdf_bse_adjoint`); they agree to rounding.

    The default explicit set is the frontier half-width 2, widened over
    degenerate blocks. Every orbital outside it carries the frozen shift
    `calibrate_scissor` reads off the explicit roots at the reference
    geometry, a NUMBER, so the adjoint carries no term for it; 'curve'
    (`outside_scissor`) gives the orbitals beyond the window Delta(eps_p) of
    a frozen `OutsideCurve` instead, whose slope the adjoint carries. The
    inside scissor ('calibrate') is a different thing: a frozen shift for the
    set's states the pole model does not admit. An adaptive set (`qp_select`)
    is selected among the candidates at the first forward (module
    docstring); `qp_partition` is one an earlier stage froze.

    Under ranks (`with distributed(comm):`) every rank runs the chain whole
    and the kernels it calls divide the M^2 sweeps of the quasiparticle
    solve and of the static screening -- the tau points of proj(tau) and of
    the quasiparticle solve's adjoint, the contour-deformation frequencies,
    the rows of Zt in the Davidson block action -- and hand every rank the
    same bits, so the frozen conventions decided here are the same on all
    of them. Over ranks the static-W adjoint (`chi0_backward_rows`) and
    the quasiparticle reverse sweep run tile-major instead: every rank
    sweeps every tau point for its grid tiles and holds the factors'
    adjoints by those tiles alone (`adjoint_rows`).
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'conventions', 'diagnostics', 'energy',
                             'excitation', 'excited_states', 'hessian',
                             'mean_field', 'phase', 'physics', 'scf_flags', 'shared_forward',
                             'solver_used', 'spin', 'spin_view',
                             'state_specific_correction', 'to_record'})

    #: The root index (`surface.root_attribute`).
    ROOT_ATTR = 'state'

    READS_SLICED_FACTORS = True
    HOLDS_QP_SET = True

    first_point = HandedOverPoint()

    # The settings the kernels read, each one choice of the chain's
    # `Numerics` (`settings`), written by replacing it and nowhere
    # else (`chain_setting`): `track='overlap'` follows the STATE, None the
    # index; `scissor='calibrate'` freezes a shift for each set member the pole
    # condition excludes, from its root at the reference geometry
    # (uncalibrated, up to 7.5 meV and 3e-4 Ha/Bohr); `probe` takes min eig(A -
    # B) after every matrix-free full-BSE solve; `qp_hamiltonian` solves the
    # set's frozen groups as one quasiparticle Hamiltonian each;
    # `qp_offdiagonal` couples every orbital of an energy window (`qp_window`);
    # `qp_switch` couples the groups and lone orbitals by their gap
    # (`qp_switch`); `qp_ks_block` takes a Kohn-Sham near-degenerate pair at
    # one energy in mode B (`qp_ks_block`).
    ntau_gw = chain_setting('quadrature.ntau_gw')
    e_min_below_gap = chain_setting('quadrature.e_min_below_gap')
    n_poles = chain_setting('qp.n_poles')
    sop_stride = chain_setting('qp.sop_stride')
    sop_refit_z_min = chain_setting('qp.sop_refit_z_min')
    nroots = chain_setting('bse.nroots')
    bse_conv_tol = chain_setting('bse.conv_tol')
    probe = chain_setting('bse.probe')
    degeneracy_tol = chain_setting('qp.degeneracy_tol')
    tile_gb = chain_setting('layout.tile_gb')
    qp_window = chain_setting('qp.window')
    qp_select = chain_setting('qp.select')
    #: An admitted set (`QPStates(kind='admitted')`, set by the surface
    #: factory, or qp.window 'admitted', set by the chain): the reference
    #: moves out of it every orbital it finds no quasiparticle for
    #: (`QuasiparticleSet.demote_low_weight`); an explicit window or 'all' is
    #: solved as named.
    qp_low_weight_outside = False
    residue_route = chain_setting('qp.residue_route')
    scissor = chain_setting('qp.scissor')
    outside_scissor = chain_setting('qp.outside_scissor')
    qp_beyond_reach = chain_setting('qp.beyond_reach')
    qp_curve_core = chain_setting('qp.curve_core')
    qp_hamiltonian = chain_setting('qp.hamiltonian')
    qp_offdiagonal = chain_setting('qp.offdiagonal')
    qp_offdiagonal_eta = chain_setting('qp.offdiagonal_eta')
    qp_offdiagonal_at = chain_setting('qp.offdiagonal_at')

    @property
    def qp_groups(self):
        """Whether the quasiparticle Hamiltonian solves its groups to
        self-consistency: only a record written with the elements at the
        roots (the retired mode A) does. Mode B takes every member's own
        root on the diagonal and every coupling at mid-gap, inside a group
        as between two."""
        return (self.qp_hamiltonian
                and self.qp_offdiagonal_at == QP_MODE_A_RESUMED)
    qp_switch = chain_setting('qp.switch')
    qp_ks_block = chain_setting('qp.ks_block')
    solver = chain_setting('bse.solver')
    bse_adjoint = chain_setting('bse.adjoint')
    track = chain_setting('bse.track')

    def __init__(self, mol, scf_factory, spin='singlet', state=0, bse_tda=False,
                 environment=None, mf=None, numerics=None,
                 factorization=None, qp_partition=None, carried=None):
        # every choice as asked, held as `settings` and carried verbatim by
        # `refreeze`; not `numerics`/`realization`, which `surface_of` stamps
        # with its own resolved records on the surface it returns
        super().__init__(mol, scf_factory, numerics=numerics, mf=mf,
                         environment=environment, factorization=factorization)
        numerics = self.settings
        self.spin, self.state, self.bse_tda = spin, state, bse_tda
        # every discrete choice frozen at the reference geometry, keyed by
        # orbital identity (`FrozenConventions`)
        self.conventions = FrozenConventions(
            key_mol=self.mol0, key_mo=np.asarray(self.mf0.mo_coeff, float),
            nocc=self.nocc, outside_scissor=numerics.qp.outside_scissor)
        # the conventions in the indices of the geometry being evaluated
        self.resolved_view = None
        self.followed = None          # (mol, mo_coeff, X, Y) last committed
        self.anchor = None            # ... and of the first, for drift
        # what this chain computed at the last geometries (`Evaluation`),
        # with the state matched at each until one is committed
        self.evaluations = GeometryCache()
        self.follow_log = []
        # the anchored following's state beyond the committed root
        # (`StateFollower.tracked_root`): the energy rank held in the band,
        # the round's count of evaluations the anchor took off the step's
        # root, and the irrep held in a point group; None until anchored
        self.anchor_follow = None
        # each quasiparticle root kept on its branch while the largest weight
        # was elsewhere, by orbital and geometry
        # (`QuasiparticleSet._log_qp_branches`)
        self.qp_branch_log = []
        # the explicit orbitals (slots) whose pole fit lost its quasiparticle
        # in the reference's solve and which sit on the log-spaced start
        # poles (`QuasiparticleSet._refit_lost_quasiparticles`); cleared at
        # the start of each reference solve, read by `demote_edges` and
        # `refuse_fallback_roots`
        self.qp_refit_orbitals = set()
        # each quasiparticle-Hamiltonian group kept with Z outside (0, 1] or
        # carried on short of self-consistency, by group and geometry
        # (`QuasiparticleSet._log_qp_hamiltonian`)
        self.qp_hamiltonian_log = []
        # each matrix-free Casida solve whose roots the force reads were left
        # above read_tol or unconfirmed, kept as solved
        # (`StateFollower._flag_casida`)
        self.casida_log = []
        # each named flag a forward pass raised (`numerical_flags.flag`:
        # the screening's LU fallback, the vector fit's, ...), by geometry
        # (`StateFollower._log_flags`)
        self.numerical_flag_log = []
        # where each entry of `follow_log` was evaluated (`followed_root`)
        self.follow_coords = []
        self.is_ks = xc_hybrid_coeff(self.mf0)[0]
        # each Davidson's {'stats', 'timings'}, kept while a stage timer is set
        self.davidson_solves = []
        # the roots of the last geometry a walk committed, which the next
        # matrix-free Casida solve starts from (`StateFollower._casida`), shared with the
        # spin views; None solves every geometry cold
        self.davidson_warm_start = DavidsonWarmStart()
        # None: a set with a state on the quadrature takes CD_NFREQ and a
        # pole-model set CD_NFREQ_SOP (`fix_cd_grid`); a size asked for is a
        # floor under both
        carried = CarriedGrids() if carried is None else carried
        asked = (numerics.quadrature.nfreq_cd if carried.nfreq_cd is None
                 else carried.nfreq_cd)
        self.conventions.set_up(
            nfreq_cd_floor=0 if asked is None else int(asked),
            nfreq_cd=CD_NFREQ if asked is None else int(asked))

        eps = np.asarray(self.mf0.mo_energy, float)
        occ, virt = get_occ_virt_indices(eps, self.nocc)
        self.gap = eps[virt].min() - eps[occ].max()
        self.quasiparticles.build_cd_grid(self.conventions.nfreq_cd, eps)
        ntau_w = (numerics.quadrature.ntau_w if carried.ntau_w is None
                  else carried.ntau_w)
        self.w_grid = static_screening_grid(
            eps, self.nocc, ntau=None if ntau_w is None else int(ntau_w),
            tau_target=numerics.quadrature.tau_target)
        self.conventions.set_up(ntau_w=self.w_grid.ntau)
        points = numerics.qp.continued_points
        if points is not None:
            # the continued route's quadratures, on this reference spectrum
            self.conventions.set_up(qp_continued=ContinuedGrid.build(
                eps, self.nocc, numerics.quadrature, points))
        zero_frequency = numerics.qp.residue_route in ZERO_FREQUENCY_ROUTES
        if zero_frequency:
            # one Hamiltonian of every orbital: no orbital is solved on its
            # own, so none is held as explicit and matched along a walk
            self.conventions.set_up(zero_frequency=ZeroFrequencyGrid.build(
                eps, self.nocc, numerics.quadrature))
        self.conventions.set_up(
            qp_set=np.arange(0) if zero_frequency else
            self.quasiparticles.resolve_qp_set(
                eps, self.nocc, numerics.qp.window if carried.window is None
                else carried.window, numerics.qp.degeneracy_tol))
        self.conventions.set_up(
            window=tuple(int(p) for p in self.resolved.qp_set))
        if (self.sigma_source is not None
                and len(self.resolved.qp_set) == len(eps)):
            self.conventions.set_up(qp_every=True)
        if carried.window is None and isinstance(numerics.qp.window, str) \
                and numerics.qp.window == 'admitted':
            self.qp_low_weight_outside = True
        # A token per chain, renewed by every shallow copy (`__copy__`): what
        # owns the adaptive selection's working state, so a spin view never
        # refines the selection it shares, and the state matched in a held
        # evaluation, so copies sharing the cache never adopt each other's;
        # a freed chain's identity, reused by another object, claims neither.
        self.selection_owner = object()
        refuse_continuation_choices(numerics)
        refuse_offdiagonal_choices(numerics)
        refuse_solvated_window(self, numerics)
        self.selection.init_adaptive(numerics.qp.select, qp_partition)

    @property
    def follower(self):
        """The Casida step and the following of the state (`StateFollower`)."""
        return held_part(self, 'follower', StateFollower)

    def shared_forward(self, mol, mf):
        """`StateFollower.shared_forward`: one forward below the Casida step."""
        return self.follower.shared_forward(mol, mf)

    def commit(self, mol):
        """`StateFollower.commit`: a walk accepted `mol`."""
        return self.follower.commit(mol)

    def pin_qp_switches(self, mol):
        """The switches to the quasiparticle (`qp_branch_log` entries,
        `switched`) the evaluation at `mol` made and no pin holds yet, their
        branches pinned (`FrozenConventions.pin_qp_branch`): every later
        geometry follows the root kept at `mol`, without a switch. The
        evaluations held are dropped, so the walk's last accepted geometry is
        evaluated again on the pinned branch. [] where `mol` switched
        nothing."""
        here = geometry_hash(mol)
        pinned = self.conventions.qp_pinned
        new = [e for e in self.qp_branch_log
               if e.get('switched') and e['geometry'] == here
               and e['orbital'] not in pinned]
        got = self.conventions.pin_qp_branch(here, [e['orbital'] for e in new])
        new = [e for e in new if e['orbital'] in got]
        if new:
            self.evaluations.clear()
        return new

    def qp_switches_at(self, mol):
        """The switches to the quasiparticle (`qp_branch_log` entries,
        `switched`) the evaluation at `mol` made, as `pin_qp_switches` reads
        them, but nothing pinned and no evaluation dropped: a walk keeps the
        switch where it stands at the geometry the surface was rebuilt at
        (`properties.optimize.walk_evaluate`). [] where `mol` switched
        nothing."""
        here = geometry_hash(mol)
        return [dict(e) for e in self.qp_branch_log
                if e.get('switched') and e['geometry'] == here]

    def lose_qp_branches(self, mol):
        """The followed branches the evaluation at `mol` lost with no
        quasiparticle left there (`qp_branch_log` entries, `lost`) and no
        loss records yet, recorded (`FrozenConventions.lose_qp_branch`): a
        refreeze at the walk's last accepted geometry moves each orbital
        outside the set, and every later refreeze carries that. The
        evaluations held are dropped. [] where `mol` lost nothing."""
        here = geometry_hash(mol)
        new = [e for e in self.qp_branch_log
               if e.get('lost') and e['geometry'] == here]
        got = set(self.conventions.lose_qp_branch(
            [e['orbital'] for e in new]))
        new = [e for e in new if e['orbital'] in got]
        if new:
            self.evaluations.clear()
        return new

    @property
    def selection(self):
        """The adaptive selection of the explicit quasiparticle set
        (`QuasiparticleSelection`)."""
        return held_part(self, 'selection', QuasiparticleSelection)

    @property
    def qp_growth(self):
        """What a grow-only refreeze did to the explicit set
        (`QuasiparticleSelection.qp_growth`), which a walk's record reads."""
        return self.selection.qp_growth

    @property
    def quasiparticles(self):
        """The quasiparticle set (`QuasiparticleSet`): its frozen grid, its
        branches and groups, the subspace Hamiltonian and their seeds."""
        return held_part(self, 'quasiparticles', QuasiparticleSet)

    @property
    def reverse(self):
        """The reverse pass (`ReversePass`): the Casida-level adjoints carried
        back to the nuclei. Refused on the continuation, which has none
        (`require_adjoint`)."""
        self.require_adjoint()
        return held_part(self, 'reverse', ReversePass)

    def require_adjoint(self):
        """Refuse every reverse pass -- a force, a relaxed density, a
        derivative coupling -- of a chain whose quasiparticle energies are
        the analytic continuation's (residue_route CONTINUATION_ROUTE)."""
        if self.residue_route == CONTINUATION_ROUTE:
            raise NotImplementedError(
                f"residues={CONTINUATION_ROUTE!r} has no adjoint: the "
                'analytically continued quasiparticle energies are an energy '
                'at one geometry, and no reverse pass differentiates the Pade '
                'continuation. A force, a relaxed density, a derivative '
                "coupling, a walk or a saddle check needs residues='sop' (or "
                "'explicit').")

    @property
    def ntau_w(self):
        """The static W's tau count, frozen in the conventions."""
        return self.conventions.ntau_w

    @property
    def qp_continued(self):
        """The grids of the continued self-energy (`ContinuedGrid`), frozen in
        the conventions; None on every other route."""
        return self.conventions.qp_continued

    @property
    def sigma_source(self):
        """The self-energy that stands in for the pole model
        (`qp_elements`), None where the pole model is read."""
        return (EXACT_POLES if self.settings.qp.exact_poles
                else self.qp_continued)

    def keep_time_points(self, count):
        """Continue the self-energy on at least `count` time points, those
        of the surface this one replaces: the energies of the two are
        compared, and fewer points are another functional. Before the first
        forward."""
        if len(self.qp_continued.tau) < count:
            self.conventions.set_up(qp_continued=ContinuedGrid.build(
                self.mf0.mo_energy, self.nocc, self.settings.quadrature,
                self.settings.qp.continued_points, ntau_floor=int(count)))

    @property
    def resolved(self):
        """The frozen conventions in the orbital indices of the geometry
        evaluated last (`ResolvedConventions`), the stored ones before any:
        what every kernel of the forward and the reverse pass reads."""
        view = self.__dict__.get('resolved_view')
        return view if view is not None else self.conventions.live()

    def diagnostics(self, mol, mf=None, posteriori=False):
        """This chain's bookkeeping of its state at `mol`, the record fields
        beside the energies (`diagnostics.chain_diagnostics`)."""
        return chain_diagnostics(self, mol, mf, posteriori)

    def resolve_at(self, mol, mf):
        """Resolve the conventions at (mol, mf) for the passes that follow."""
        self.resolved_view = self.conventions.at(mol, mf)
        return self.resolved_view

    def __copy__(self):
        """A shallow copy that owns no selection and no match: every
        attribute shared by reference, its own `selection_owner`, and once the
        conventions are anchored its own keys (`keyed_copy`), so walking one
        copy (a spin view, a root, a walk's surface) re-keys no other; before
        that the copies share them whole, so what the first forward freezes
        is every copy's. The anchored following's state (`anchor_follow`:
        band rank, crossings, held irrep) is each copy's own, so one
        copy's band or irrep never steers another."""
        out = type(self).__new__(type(self))
        out.__dict__.update(self.__dict__)
        out.selection_owner = object()
        out.qp_refit_orbitals = set(self.qp_refit_orbitals)
        out.anchor_follow = copy.deepcopy(self.__dict__.get('anchor_follow'))
        if self.conventions.anchored:
            out.conventions = self.conventions.keyed_copy()
            view = self.__dict__.get('resolved_view')
            if view is not None:
                out.resolved_view = ResolvedConventions(out.conventions, view.perm,
                                              view.rotations, view.mol)
        return out

    def to_record(self):
        """Everything this surface froze, for `from_record`: the reference
        geometry, the physics, the `Numerics` as asked (and the records
        `surface_of` stamped), the factorization, the conventions, the screening's
        tau grid, the reference mean field's ISDF-K pair layout and the
        root-following state (the committed and the anchor eigenvectors with
        their orbitals, and the log), whether the set is an admitted one
        (`qp_low_weight_outside`), and the committed Davidson roots of the
        warm start (`DavidsonWarmStart.to_record`, None where it is off)."""
        warm = self.__dict__.get('davidson_warm_start')
        return {
            'class': f'{type(self).__module__}:{type(self).__qualname__}',
            'mol0_coords': np.array(self.mol0.atom_coords(), float),
            **self.settings_record(),
            'factorization': self.factorization.to_record(),
            'conventions': self.conventions.to_record(),
            'carried': self.carried_grids(
                tuple(int(p) for p in self.conventions.window)
                if carries_set(self.qp_window) else None),
            'ntau_w': self.ntau_w, 'w_grid': self.w_grid, 'gap': self.gap,
            'scf_layout': self.scf_layout(),
            'scf_frames': (None if self.scf_frames is None
                           else self.scf_frames.to_record()),
            **self.following_record(),
            'qp_branch_log': copy.deepcopy(self.qp_branch_log),
            'qp_hamiltonian_log': copy.deepcopy(self.qp_hamiltonian_log),
            # whether the set is an admitted one, which alone moves a failed
            # group, a weak group or a lost branch out: the record's
            # resolved window no longer says so
            'qp_low_weight_outside': bool(self.qp_low_weight_outside),
            'casida_log': copy.deepcopy(self.__dict__.get('casida_log', [])),
            'numerical_flag_log': copy.deepcopy(
                self.__dict__.get('numerical_flag_log', [])),
            # the committed roots the next Davidson starts from, so a chain
            # read back (a resumed walk) solves as this one would
            'davidson_warm_start': (None if warm is None
                                    else warm.to_record())}

    def following_record(self):
        """The root-following state a resumed walk decides by: the
        committed and the anchor eigenvectors with their orbitals and
        geometries, the log and where each entry was evaluated, and the
        anchored following's band rank and crossing count (`anchor_follow`,
        where the chain has one); `adopt_following` reads it back."""
        def followed(held):
            if held is None:
                return None
            mol, mo, xn, yn = held
            return (np.array(mol.atom_coords(), float), mo, xn, yn)
        return {'followed': followed(self.followed),
                'anchor': followed(self.anchor),
                'follow_log': copy.deepcopy(self.follow_log),
                'follow_coords': list(self.follow_coords),
                **({} if self.__dict__.get('anchor_follow') is None
                   else {'anchor_follow': copy.deepcopy(self.anchor_follow)})}

    def adopt_following(self, record, mol):
        """Take the root-following state of `record` (`following_record`),
        its geometries placed on the template molecule `mol`."""
        def followed(held):
            if held is None:
                return None
            coords, mo, xn, yn = held
            return (molecule_at(mol, coords), mo, xn, yn)
        self.followed = followed(record['followed'])
        self.anchor = followed(record['anchor'])
        self.follow_log = list(record['follow_log'])
        self.follow_coords = list(record['follow_coords'])
        self.anchor_follow = copy.deepcopy(record.get('anchor_follow'))

    def identity(self):
        """What a force of this chain is a force of, its frozen conventions
        included (`surface_identity.chain_identity`)."""
        return chain_identity(self, self.conventions)

    def settings_record(self):
        """The physics and the `Numerics` as asked, and the records
        `surface_of` stamped: what this chain was asked to compute, beside
        what it froze."""
        return {'spin': self.spin, 'state': int(self.state),
                'bse_tda': self.bse_tda,
                'settings': self.settings,
                'stamped': {k: self.__dict__[k] for k in STAMPED_RECORDS
                            if k in self.__dict__}}

    @classmethod
    def from_record(cls, record, mol, scf_factory, environment=None, mf=None,
                    factorization=None):
        """The surface `to_record` wrote, rebuilt without deriving any
        convention again: one SCF at its reference geometry (or `mf`, the
        mean field there), and every frozen choice read back.

        mol: the template molecule (basis, charge, spin) of the surface;
        scf_factory and environment: the declaration's, as `surface_of`
        hands them; factorization: the recorded one already read back by
        another half of a composed surface, which this chain shares.
        """
        mol0 = molecule_at(mol, record['mol0_coords'])
        # the reference SCF on the recorded frames, points and pair layout
        # (`recorded_scf_fit`): a resume pivots nothing again, also for a
        # surface a refreeze loop's pass 2 rebuilt on a held fit
        _, fit = recorded_scf_fit(record)
        with fit:
            chain = cls(mol0, scf_factory, spin=record['spin'],
                        state=record['state'], bse_tda=record['bse_tda'],
                        environment=environment, mf=mf,
                        numerics=record['settings'],
                        carried=record['carried'],
                        factorization=(FrozenFactorization.from_record(
                            record['factorization']) if factorization is None
                            else factorization))
        chain.__dict__.update(record['stamped'])
        if (chain.qp_continued is not None
                and 'qp_continued' not in record['conventions']):
            raise ValueError(
                'this record of a surface on the continued self-energy does '
                'not hold its time grid, which was sized at another accuracy; '
                'on the grid built now it is another surface: build it again')
        chain.conventions = FrozenConventions.from_record(
            dict(record['conventions'], ntau_w=record['ntau_w']), mol)
        chain.w_grid = record['w_grid']
        chain.gap = record['gap']
        chain.hold_scf_layout(record['scf_layout'])

        chain.adopt_following(record, mol)
        chain.qp_branch_log = list(record.get('qp_branch_log', []))
        chain.qp_hamiltonian_log = list(record.get('qp_hamiltonian_log', []))
        if 'qp_low_weight_outside' in record:
            chain.qp_low_weight_outside = bool(record['qp_low_weight_outside'])
        else:
            # a record written before it kept the flag: the caller that knows
            # the surface's declaration says (`adopt_admitted`)
            chain.qp_low_weight_unrecorded = True
        chain.casida_log = list(record.get('casida_log', []))
        chain.numerical_flag_log = list(record.get('numerical_flag_log', []))
        warm = record.get('davidson_warm_start', {})
        if warm is None or warm:
            chain.davidson_warm_start = (
                None if warm is None else
                DavidsonWarmStart.from_record(warm, mol))
        return chain

    # ------------------------------------------------------------ declaration
    @property
    def physics_ground_state(self):
        """E_0 = E_KS[xc], the mean field's OWN energy.

        `total_energy` is `mf.e_tot + Omega` and carries no correlation term of
        its own, so the functional under the state is the mean field's,
        whatever that mean field is: GroundState('dft', xc) for a Kohn-Sham
        factory and GroundState('dft', 'hf') for Hartree-Fock. The dRPA ground
        state of Toelle Eq. (15) is a DIFFERENT surface and is composed in
        `RPABSESurface`, which declares its own.
        """
        return declared_ground_state(self.mf0, 'dft')

    @property
    def physics_excitation(self):
        """The `Excitation` this chain's settings mean.

        Its spin, the kernel `bse_tda` selects, and the followed state counted
        from one -- `state` is a zero-based index into the energy-ordered
        manifold and `Excitation.root` is one-based. `qp` and `screening` are
        G0W0 and dRPA, which is the only pair this chain realizes.
        """
        return Excitation(spin=self.spin, root=self.state + 1,
                          kernel='bse-tda' if self.bse_tda else 'bse')

    @property
    def physics(self):
        """What this chain computes: E_KS + Omega, in its own environment.

        DECLARED HERE, not stamped from outside. A surface built through
        `potential_energy_surface` is CHECKED against this rather than labelled
        by it, so a dispatcher that built the chain with settings the caller
        did not ask for is a refusal instead of a mislabelled number.
        """
        return SurfacePhysics(self.physics_ground_state,
                              self.physics_excitation,
                              environment_label(self.environment))

    def solver_used(self, n_ov):
        """'dense' or 'davidson' for a pair space of n_ov, resolving 'auto'
        through production's ONE rule, `bse.solver_choice`.

        The rule is dense while the Casida pair (A, B) fits in
        BSE_DENSE_MAX_GB; `solver_choice`'s docstring is where it is stated and
        why the Tamm-Dancoff form is not exempt from it (the dense route builds
        both blocks either way).

        A Tamm-Dancoff problem above the rule goes matrix-free like the full
        one: `solve_casida_davidson(tda=True)` diagonalizes A alone. Triplets
        go through Davidson too -- kappa = 0 removes the bare-exchange term
        from the block action and nothing else changes.
        """
        if self.solver != 'auto':
            return self.solver
        return solver_choice(n_ov)

    def xc_chain(self, mf, weights, pending=None):
        """(Y_extra, skeleton) of sum_p w_p <p|Sigma_x - v_xc|p>, or (None,
        zero) on Hartree-Fock, where the operator vanishes identically.

        On a Kohn-Sham reference the static correction is part of the
        quasiparticle energy, so its dependence on the orbitals and on the
        nuclei is carried like any other: the Y piece before the multiplier
        solve, because it shares Lambda, and the skeleton in the assembly.

        The environment's static term has no channel here. In a continuum it
        is Eq. (18), whose adjoint reaches the nuclei through (eps, X, D) in
        the caller; adding the COHSEX operator's own adjoint would enter the
        reaction field twice. An environment that does not dress the
        interaction (gas phase, fixed charges) has no static term.

        pending: the open fit-adjoint window of the force the skeleton joins;
        its linear channels are then held there for the assembly
        (`qp_xc_correction_skeleton`), so `nuclear_gradient` must follow
        inside the same window.
        """
        if not self.is_ks:
            return None, np.zeros((mf.mol.natm, 3))
        y = qp_xc_correction_Y(mf, weights, self.nocc)
        if getattr(getattr(self, '_orbital_capture', None), 'density_only', False):
            # a relaxed density reads Y only; the skeleton is the force's
            return y, np.zeros((mf.mol.natm, 3))
        return y, qp_xc_correction_skeleton(mf, weights, self.nocc,
                                            pending=pending,
                                            numerics=self.settings)

    def xc_correction(self, mf, states, reaction_field=None):
        """<p|Sigma_x - v_xc|p> for `states`: production's static term,
        evaluated with THIS geometry's environment attached.

        reaction_field: this geometry's Eq. (18) array, or None in the gas
        phase. It is NOT part of the term: every quasiparticle equation here
        is G0W0, so the caller adds the shift to its roots after the solve
        (`add_reaction_field`), whole rather than Z x shift; handing it says
        that the caller does so.

        Computed on Hartree-Fock too, where it is round-off rather than an
        exact zero. The previous attachment is put back afterwards.
        """
        with attached_environment(mf, self.environment_at(mf.mol)):
            return static_exchange_diagonal(
                mf, mf.mol, states, exchange='mf',
                reaction_field_after_solve=reaction_field is not None)

    def factors_for(self, mol, mf):
        """(X_mo, D, eps, mu, auxmol, coords, X_ao, D_bare) at one geometry.

        D_bare is None in the gas phase; where it is not, it is what the
        self-energy screens with while D carries the cavity for the kernel.
        """
        x_mo, d, eps, auxmol, crd, x_ao = self.factors_at(mol, mf)
        mu = 0.5 * (eps[:self.nocc].max() + eps[self.nocc:].min())
        return (x_mo, d, eps, mu, auxmol, crd, x_ao,
                self.bare_factor(mol, auxmol, crd))

    def kernel_factors(self, shared):
        """(X_mo, D, W_aux) the BSE kernel on `shared` is built from, in one
        auxiliary gauge."""
        return shared.x_mo, shared.d, shared.w_aux

    def reaction_field(self, x_mo, d, d_bare, eps, screening=None):
        """(Eq. (18) on this geometry's factors, the static screening it was
        built from), or (None, None) in the gas phase.

        Built on the SAME axis as the BSE kernel's static W, so the two
        screenings a solvated run needs come off one grid -- and the dressed
        member IS the kernel's W, so a caller that already has it passes the
        pair rather than rebuilding chi0(0) in the dressed gauge twice.
        """
        if d_bare is None:
            return None, None
        if screening is None:
            screening = tuple(static_screenings(x_mo, (d, d_bare), eps,
                                                self.nocc, self.w_grid))
        return (reaction_field_shift(x_mo, d, d_bare, eps, self.nocc,
                                     grid=self.w_grid, screening=screening),
                screening)

    def release_work(self):
        """Drop the arrays kept for a further question at a geometry already
        evaluated: the forward passes with their unfinished reverse passes,
        and the factors of every geometry but the reference. The roots, the
        forces, the followed states and every frozen convention stay. A
        geometry asked again is evaluated again."""
        self.follower.release_forwards()
        self.factorization.release_displaced(self.mol0, None)

    def release_mean_field(self, mf):
        """Drop what this chain keeps for a further question on the mean
        field `mf`: the forward passes with their unfinished reverse passes,
        and its factor rows. The fits stay, and so does all `release_work`
        leaves."""
        self.follower.release_forwards()
        self.factorization.release_rows(mf)

    @property
    def conventions_frozen(self):
        """Whether everything a later forward reads is fixed: the
        contour-deformation quadrature sized and, outside the set, the
        scissor calibrated, both by the first forward. The zero-frequency
        routes have neither, and their grids are fixed at construction."""
        if self.residue_route in ZERO_FREQUENCY_ROUTES:
            return self.conventions.zero_frequency is not None
        view = self.resolved
        return (self.conventions.cd_sized and view.outside_shift is not None
                and (self.qp_select is None or view.qp_partition is not None))

    def spin_view(self, spin, state=None, track=None):
        """This chain with another spin and root, on the SAME frozen objects.

        A shallow copy, refused until `conventions_frozen`: the quadrature
        (`nu`, `wt`, `gw_grid`), `cd_sized` and `outside_shift` are REBOUND by
        the first forward, so a copy made earlier would size its own grid and
        read a tape built on another frequency axis. Made afterwards it shares
        every convention, the factorization, the environment and its cache by
        reference, and keeps its own root-following history (no state
        followed yet, no band, no held irrep: its first evaluation sets
        them) and its own record of the Davidsons it runs. `state` and `track` default to this
        chain's; the stage timer is shared.
        """
        if spin not in KAPPA:
            raise ValueError(f'spin={spin!r} not in {tuple(KAPPA)}')
        if not self.conventions_frozen:
            raise RuntimeError(
                'a spin view shares the conventions the first forward pass '
                'freezes (the contour-deformation grid, the outside scissor); '
                'evaluate the chain once before taking one')
        view = copy.copy(self)
        view.spin = spin
        view.state = self.state if state is None else int(state)
        view.track = self.track if track is None else track
        view.followed = view.anchor = view.anchor_follow = None
        view.evaluations = GeometryCache()
        view.follow_log = []
        view.follow_coords = []
        view.casida_log = []
        view.numerical_flag_log = []
        view.davidson_solves = []
        return view

    def spectrum(self, mol=None, mf=None):
        """Every excitation energy the Casida step returned, ascending, in Hartree."""
        mol, mf = self.mean_field(mol, mf)
        return self.follower.forward(mol, mf)[1].omega

    def excited_states(self, mol=None, mf=None):
        """(omega, X, Y, nocc): every root the Casida step solved at `mol`,
        not just `state` (the `excited_states` ingredient of
        `src.gradients.surface`)."""
        mol, mf = self.mean_field(mol, mf)
        solution = self.follower.forward(mol, mf)[1]
        return solution.omega, solution.x, solution.y, self.nocc

    def excitation(self, mol=None, mf=None):
        """Omega_state in Hartree."""
        return self.energy(mol, mf)[2]

    def energy(self, mol=None, mf=None):
        """(E_ex, E_0, Omega) in Hartree, with E_ex = E_0 + Omega."""
        mol, mf = self.mean_field(mol, mf)
        root, _, solution = self.follower.tracked(mol, mf)
        om = float(solution.omega[root])
        return mf.e_tot + om, mf.e_tot, om

    def excitation_gradient(self, mol=None, mf=None, riding=None):
        """(dOmega/dR, diagnostics). Nothing larger than three-index; taken
        once per geometry and root, and read back after that.

        After a relaxed density of the root on the same mean field and
        solution (a solvation loop's last cycle), the force finishes that
        reverse pass: its integrals, with the multiplier the density solved
        where the right-hand side is the same bits (`SolvedMultiplier`).

        riding: another target's adjoints on the same factorization and mean
        field (`RPAGroundStateChain.correlation_adjoints`), summed into this
        force's nuclear assembly, so the gradient returned is d(Omega +
        that target)/dR with ONE multiplier solve and one fit adjoint
        (`rpa_bse_surface.single_lagrangian_force`). Exact by linearity:
        everything after the adjoints is linear in them. Such a force is
        neither read from nor kept in the root's held forces."""
        with progress.stage('gradient'), timed_stage(None, 'excitation_gradient'):
            return self._excitation_gradient(mol, mf, riding)

    def _excitation_gradient(self, mol, mf, riding=None):
        """`excitation_gradient` inside its progress stage."""
        self.require_differentiable_environment()
        mol, mf = self.mean_field(mol, mf)
        self.require_scf_quality(mf, 'excitation_gradient')
        if riding is not None and riding.mf is not mf:
            raise ValueError('the riding adjoints were taken on another mean '
                             'field than this force')
        root, shared, solution = self.follower.tracked(mol, mf)
        # the reverse pass asks the mean field for no exchange: its ISDF-K
        # interaction rows (n_k^2 / ranks for each range-separation
        # operator) are let go and built again for the orbital response
        release_interaction_kernels(mf)
        held = self.follower.held(mol, mf)
        if (riding is None and held is not None
                and ('omega', root) in held.forces):
            return held.forces[('omega', root)]
        kept = None if held is None else held.reverse.pop(root, None)
        self._riding = riding
        try:
            if kept is not None and kept.solution is solution:
                # the quasiparticle tape the density kept is read no further
                shared.release()
                self._held_multiplier = kept.multiplier
                try:
                    out = self.reverse.integrals_gradient(shared, solution,
                                                          root, kept.state)
                finally:
                    self._held_multiplier = None
            else:
                out = self.reverse.root_gradient(shared, solution, root)
        finally:
            self._riding = None
        if held is not None and riding is None:
            held.forces[('omega', root)] = out
        return out

    def excitation_density(self, mol=None, mf=None, relaxed=True,
                           frozen_field=True):
        """The followed state's density difference in the AO basis, nao^2.

        relaxed=True: d Omega / d h, the orbital-relaxed (Lagrangian) density
        of the excitation energy, gamma + Lambda from the inputs the force
        hands its orbital branch (`relaxed_density_mo`), so that
        Tr[drho h] is the first-order change of Omega under any one-electron
        perturbation h. frozen_field=True solves the multiplier with the
        ground state's surface charges held (the state-specific convention);
        False lets the continuum respond, as the force's multiplier does. It
        costs one excitation gradient.

        relaxed=False: the amplitude density of the Casida vectors (norm
        |X|^2 - |Y|^2 = 1), dP_ab = sum_i (X_ia X_ib + Y_ia Y_ib) and
        dP_ij = -sum_a (X_ia X_ja + Y_ia Y_ja), trace zero.

        The relaxed density is a force's Lagrangian: a mean field a force
        would flag is warned about and flagged (`flag_scf_quality`).
        """
        mol, mf = self.mean_field(mol, mf)
        if relaxed:
            self.flag_scf_quality(mf, 'excitation_density(relaxed=True)')
        root, shared, solution = self.follower.tracked(mol, mf)
        C = np.asarray(mf.mo_coeff, float)
        nocc = self.nocc
        if not relaxed:
            nvir = C.shape[1] - nocc
            x = np.asarray(solution.x)[:, root].reshape(nocc, nvir)
            y = np.asarray(solution.y)[:, root].reshape(nocc, nvir)
            p_mo = np.zeros((C.shape[1],) * 2)
            p_mo[nocc:, nocc:] = x.T @ x + y.T @ y
            p_mo[:nocc, :nocc] = -(x @ x.T + y @ y.T)
            return C @ p_mo @ C.T
        # the reverse pass up to the orbital branch's inputs only: the
        # multiplier, collocation and fit branches past them are the force's
        state = self.reverse.root_state(shared, solution, root,
                                        release_tape=False)
        capture = OrbitalCapture(density_only=True)
        self._orbital_capture = capture
        try:
            self.reverse.integrals_gradient(shared, solution, root, state)
        finally:
            self._orbital_capture = None
        gammas = [np.diag(e) if e.ndim == 1 else e for e, _ in capture]
        gamma, solved = relaxed_multiplier(mf, sum(gammas), nocc,
                                           Y_extra=sum(y for _, y in capture),
                                           environment=not frozen_field,
                                           numerics=self.settings)
        held = self.follower.held(mol, mf)
        if held is not None:
            # a force on this solution finishes the pass (excitation_gradient)
            held.reverse[root] = HeldReverse(state, solution, solved)
        return C @ (gamma + solved.lam) @ C.T

    def state_specific_correction(self, mol=None, mf=None):
        """Scheme B's record at one geometry (`ClassicalStateSpecific`):
        omega_B, E_SS of the density the environment names, and E_B =
        omega_B + E_SS, in Hartree, with the density's dipole change.

        E_SS is taken in the optical continuum (vertical) or its static
        partner (equilibrium), as the environment declares. Refused on a
        medium with no classical state-specific term (`state_specific_term`
        None), whose excitation carries its state-specific part already.
        """
        mol, mf = self.mean_field(mol, mf)
        env = self.environment_at(mol)
        term = env.state_specific_term()
        if term is None:
            raise ValueError(
                f'this chain stands in {environment_label(env)}, which has no '
                f'classical state-specific term (state_specific_term); its '
                f'excitation carries its state-specific part already')
        omega = float(self.excitation(mol, mf))
        drho = self.excitation_density(mol, mf,
                                       relaxed=term.ss_density == 'relaxed')
        e_ss, _ = term.ss_continuum().state_specific_energy(mol, drho)
        dip = dipole_change(mol, drho)
        return {'omega_B': omega, 'E_SS': e_ss, 'E_B': omega + e_ss,
                'ss_density': term.ss_density,
                'ss_equilibrium': term.ss_equilibrium,
                'delta_dipole': dip.tolist()}

    def interstate_gradient(self, m, n, mol=None, mf=None):
        """(d<m|H|n>/dR, diagnostics) between two BSE roots, m != n.

        The numerator of the derivative coupling. The element itself vanishes
        -- H is diagonal in its own eigenbasis -- so this is the derivative of
        a zero, and it is not a gradient of anything: it depends on how the
        orbital basis moves, and only the CSF term of
        `src.gradients.gwbse.derivative_coupling` restores that gauge. Take the
        coupling from there rather than from this alone.

        Everything below the Casida step is the excitation gradient's own
        chain, so the orbital relaxation and the Pulay terms arrive with it.
        """
        self.require_differentiable_environment()
        mol, mf = self.mean_field(mol, mf)
        self.require_scf_quality(mf, 'interstate_gradient')
        return self.reverse.interstate_gradient_of(*self.follower.forward(mol, mf), m, n)

    def _refuse_split_ion(self, mol):
        """A charged state has no transition density, so its equilibrium is
        Eq. (18) at eps_static whole: the full object, not the split one."""
        if getattr(self.environment_at(mol), 'equilibrium', False) == 'split':
            raise ValueError(
                "a quasiparticle level in equilibrium is Eq. (18) at "
                "eps_static, which the full object gives: use "
                "equilibrium_environment(env, 'full')")

    def _coupled_level(self, orb, mol, mf):
        """(the orbital, the forward, (members, eigenvalue, eigenvector)) of
        orbital `orb`'s level at (mol, mf) where the one-body operator the
        BSE reads there (the forward's diag(eps_qp) + the quasiparticle Hamiltonian's
        elements: the switched pairs, the off-diagonal window, the groups)
        couples `orb` to other orbitals so that the eigenvalue of their block
        (`_chosen_level`) lies more than QP_SINGLE_LEVEL_BLOCK_TOL from
        `orb`'s own root; else (the orbital, None, None), and the single
        solve of that orbital stands, which describes the BSE's level there
        to within that tolerance. The orbital is `orb`, or the one outside
        the explicit set that the level followed sits on alone: its energy in
        the operator is the scissor's, the surface's is its own solve.

        WHICH LEVEL IS A MATTER OF THE PATH. The first evaluation, at the
        reference geometry or where a restored surface holds no level, takes
        the one in the place `orb`'s own root holds among its block's
        (`QPHamiltonian.level`). Every later one takes the level that
        continues the one of the last accepted geometry, the reference's
        before a step was accepted (`QPHamiltonian.level_like`):
        where two coupled roots cross, the eigenvalue in a given place changes
        its character, and the surface would step by up to twice the coupling.
        Two paths around a crossing can therefore end on different levels at
        one geometry; `chosen_at` in the conventions' `level_reference` names
        the geometry the path started from. A quasiparticle of the block that
        switches its root here changes the operator, and with it the energy
        of the level, not which level is followed.

        The forward's quasiparticle tape is let go where the single solve
        follows, which sweeps its own; a coupled level keeps it for its
        reverse pass."""
        couples = (self.qp_hamiltonian
                   or self.residue_route in ZERO_FREQUENCY_ROUTES)
        if couples:
            self._level_at_reference(orb, mol, mf)
        shared = self.shared_forward(mol, mf)
        qp_h = getattr(shared, 'qp_h', None)
        if not couples:
            shared.release()
            return orb, None, None
        if qp_h is None:
            # nothing is coupled at this geometry: every level is an
            # orbital's own, and the one followed may be another orbital's
            n = len(shared.eps_qp)
            qp_h = QPHamiltonian(np.zeros((n, n)), [], [])
        level, alone = self._chosen_level(qp_h, orb, shared.eps_qp, mol, mf)
        if alone is not None:
            shared.release()
            return alone, None, None
        return orb, shared, level

    def _level_at_reference(self, orb, mol, mf):
        """The level of `orb` chosen at the last accepted geometry (the
        reference's before a step was accepted) where the conventions hold
        none for it, or one carried over from another surface and not settled
        there yet, before one at another geometry is asked for: what the
        level at `mol` continues does not depend on which geometry asks
        first."""
        held = self.conventions
        key = held.key_mol if held.commits else self.mol0
        if key is None or np.array_equal(np.asarray(mol.atom_coords()),
                                         np.asarray(key.atom_coords())):
            return

        def choose(slot):
            at = (self.mean_field(key) if held.commits
                  else (self.mol0, self.mf0))
            index = (int(self.resolve_at(*at).index(slot)) if held.anchored
                     else slot)
            _, shared, _ = self._coupled_level(index, *at)
            if shared is not None:
                shared.release()

        if not held.anchored:
            choose(orb)
        slot = int(self.resolve_at(mol, mf).slot(orb))
        kept = (held.level_reference or {}).get(slot)
        if kept is None or kept.get('carried'):
            choose(slot)

    def _chosen_level(self, qp_h, orb, eps_qp, mol, mf):
        """((members, eigenvalue, eigenvector), the orbital whose single
        solve describes it or None) of `orb`'s level at (mol, mf), held for
        the next accepted step (`_coupled_level`)."""
        held = self.conventions
        view = self.resolve_at(mol, mf)
        follows = self.track is not None and (
            self.followed is not None
            or any(e.followed for e in self.evaluations.values()))
        if not follows and self.follower.held(mol, mf) is None:
            # what `commit` finds an accepted step by; a chain following a
            # state holds its own, which this must not push out
            self.evaluations.put(mol, Evaluation(mf))
        slot, here = int(view.slot(orb)), view.geometry
        reference = (held.level_reference or {}).get(slot)
        whole = self.residue_route in ZERO_FREQUENCY_ROUTES
        by_place = reference is None
        if by_place:
            found = qp_h.level(orb, eps_qp, self.nocc)
            if found is None:
                found = (np.array([orb]), float(eps_qp[orb]), np.ones(1))
        else:
            found, spectrum = qp_h.level_like(
                orb, eps_qp, self.nocc,
                held.level_vector(slot, mol, mf.mo_coeff))
            self._flag_unclear_level(orb, found[1], spectrum, here)
        members, value, v = found
        held.hold_level(view, orb, level_entry(
            view, members, v, here if by_place else reference['chosen_at']),
            mf.mo_coeff)
        q = int(members[np.argmax(v ** 2)])
        if q == orb:
            own = abs(value - float(eps_qp[orb])) <= QP_SINGLE_LEVEL_BLOCK_TOL
            alone = orb if own else None
        else:
            # another orbital's level at the same energy has another gradient
            explicit = view.qp_set is None or q in view.qp_set
            alone = q if len(members) == 1 and not explicit else None
        return found, None if whole else alone

    def _flag_unclear_level(self, orb, value, spectrum, here):
        """Name a level continued on an overlap that does not single it out:
        the levels at its energy `value` hold half of the reference or less,
        or one of another energy holds as much to within
        ROOT_FOLLOW_MARGIN_MIN. spectrum: (weight, energy) of every level."""
        same = [abs(e - value) <= QP_SINGLE_LEVEL_BLOCK_TOL
                for _, e in spectrum]
        weight = sum(w for (w, _), s in zip(spectrum, same) if s)
        second, other = max(((w, e) for (w, e), s in zip(spectrum, same)
                             if not s), default=(0.0, None))
        if weight > ROOT_FOLLOW_WEIGHT_MIN and (
                weight - second >= ROOT_FOLLOW_MARGIN_MIN):
            return
        beside = ('' if other is None else
                  f'; the next level, at {other:.10f} Ha, holds {second:.3f}')
        raised = []
        with collecting(raised):
            flag('qp_level_ambiguous',
                 f'the quasiparticle level of orbital {orb} at geometry '
                 f'{str(here)[:12]} is continued on a weak or shared overlap: '
                 f'the level kept, at {value:.10f} Ha, holds {weight:.3f} of '
                 f'the level at the last accepted geometry{beside}. The '
                 f'surface may have changed its state here; take shorter '
                 f'steps', RuntimeWarning, stacklevel=5)
        self.follower._log_flags(raised)

    def _coupled_level_gradient(self, shared, level, riding=None, sign=1.0):
        """(d lambda/dR, diagnostics) of a coupled level (`_coupled_level`):
        d lambda = sum_p v_p^2 d eps^QP_p + sum_pq v_p v_q dh_pq on the
        members, carried to the nuclei by the reverse pass every BSE root
        takes (`ReversePass.fold_to_nuclei`), with no kernel, screening or
        factor seed of its own.

        riding, sign: as `quasiparticle_gradient`'s. The pass is linear in
        its seeds, so `sign` times the level's join the riding adjoints as an
        excitation's do, and the sum is divided by `sign` (+1 or -1)."""
        if riding is not None and riding.mf is not shared.mf:
            raise ValueError('the riding adjoints were taken on another mean '
                             'field than this force')
        scale = 1.0 if riding is None else float(sign)
        members, value, v = level
        x_mo, d = shared.x_mo, shared.d
        eqp_bar = np.zeros(len(shared.eps))
        eqp_bar[members] = scale * v * v
        h_bar = (None if shared.qp_h is None
                 else scale * shared.qp_h.level_adjoint(members, v))
        if is_density_fitted(x_mo):
            x_bar, d_bar = np.zeros(np.shape(x_mo.B)), None
        else:
            # whole zeros: the reverse pass cuts them to its tiles
            x_bar = np.zeros(whole_shape(x_mo, 'X_mo'))
            d_bar = np.zeros(whole_shape(d, 'D'))
        w_bar = np.zeros(np.shape(shared.w_aux))
        self._riding = riding
        try:
            grad, diags = self.reverse.fold_to_nuclei(
                shared, eqp_bar, x_bar, d_bar, w_bar, h_bar=h_bar)
        finally:
            self._riding = None
        return scale * grad, dict(diags, qp_energy=value, qp_level_members=[
            int(p) for p in members], qp_level_weights=[
            float(c * c) for c in v], qp_route='coupled_level')

    def refuse_single_level_of_source(self):
        """Refuse one quasiparticle level, or its force, of a chain on a
        self-energy that stands in for the pole model: the single-state solve
        knows the pole model and the explicit residues alone, and the poles
        frozen for such a chain are the unfitted start of a fit."""
        if self.sigma_source is not None:
            raise NotImplementedError(
                f'a single quasiparticle level is not implemented on '
                f'{self.sigma_source.name}: it needs the pole '
                f'model. Excitation energies and '
                'their forces run on it.')

    def _slot_mean_field(self):
        """(mol, mf) of the last accepted geometry, the reference's before a
        step was accepted, with the orbitals in slot order, so the view there
        has every slot at its own index and a convention can be frozen."""
        if not self.conventions.commits:
            return self.mol0, self.mf0
        mol, mf = self.mean_field(self.conventions.key_mol)
        perm = self.resolve_at(mol, mf).perm
        if perm is None:
            return mol, mf
        ordered = copy.copy(mf)
        ordered.mo_coeff = np.asarray(mf.mo_coeff)[:, perm]
        ordered.mo_energy = np.asarray(mf.mo_energy)[perm]
        ordered.mo_occ = np.asarray(mf.mo_occ)[perm]
        return mol, ordered

    def level_carrier(self, orb, mol, mf):
        """(index, orbital, weight) of the level a surface declared at
        orbital `orb` of the reference geometry, at (mol, mf): the index its
        slot holds, which every method here takes as the orbital asked for,
        and the orbital that holds most of the level followed, with its
        squared weight. The two differ where orbitals that keep their slots
        as one unit have changed their order; the level goes on by overlap
        (`_coupled_level`). None where levels are not followed: no orbital is
        coupled on this chain."""
        if not (self.qp_hamiltonian
                or self.residue_route in ZERO_FREQUENCY_ROUTES):
            return None
        held = self.conventions
        if not held.anchored or (held.level_reference or {}).get(orb) is None:
            self.quasiparticle(orb - (self.nocc - 1),
                               *self._slot_mean_field())
        index = int(self.resolve_at(mol, mf).index(orb))
        vector = held.level_vector(orb, mol, mf.mo_coeff)
        orbital = int(np.argmax(vector ** 2))
        return index, orbital, float(vector[orbital] ** 2)

    def _quasiparticle_solve(self, offset, mol, mf, want_grad, at_keys=False):
        """(the route's output, its route_out, (X_mo, D, eps, auxmol, coords,
        D_bare, shift, screening)) of the orbital `offset` from the HOMO at
        (mol, mf), on the quadrature it needs (`QuasiparticleSet.
        level_quadrature`), repeated until its Newton branch is frozen: at the
        last accepted geometry first (the reference's before a step was
        accepted) where nothing of it is frozen yet, so its root and poles
        are that geometry's whichever geometry asks first, and in slot order
        (`_slot_mean_field`), the only one a convention is written in;
        at_keys: this is that solve.

        The static correction belongs in the forward as much as in the
        gradient: omitting it from one makes the two describe different
        functions, and a finite difference of one against a gradient of the
        other then looks exactly like a 10% gradient error.
        """
        self._refuse_split_ion(mol)
        self.follower.anchored_first(mol, lambda: self._quasiparticle_solve(
            offset, self.mol0, self.mf0, False))
        view = self.resolve_at(mol, mf)
        slot = int(view.slot(self.nocc - 1 + offset))
        held = self.conventions
        key = held.key_mol if held.commits else self.mol0
        if (not at_keys and slot not in held.qp_seeds
                and slot not in held.scissor_map
                and (view.perm is not None or not np.array_equal(
                    np.asarray(mol.atom_coords()),
                    np.asarray(key.atom_coords())))):
            self._quasiparticle_solve(slot - (self.nocc - 1),
                                      *self._slot_mean_field(), False,
                                      at_keys=True)
            self.resolve_at(mol, mf)
        x_mo, d, eps, mu, auxmol, crd, _, d_bare = self.factors_for(mol, mf)
        shift, screening = self.reaction_field(x_mo, d, d_bare, eps)
        orb = self.nocc - 1 + offset
        d_sigma = d if d_bare is None else d_bare
        self.quasiparticles.fix_cd_grid(self.resolved.qp_set, eps)
        gw_grid, nu, wt = self.quasiparticles.level_quadrature(orb)
        xc_orb = float(self.xc_correction(mf, [orb], shift)[0])
        while True:
            qp_out = {}
            with self.phase('t_qp_backward' if want_grad else 't_qp'):
                out = qp_gradient_space_time(
                    x_mo, d_sigma, eps, self.nocc, gw_grid, nu, wt, orb,
                    mu=mu, want_grad=want_grad,
                    xc_correction=xc_orb, route_out=qp_out, **self.quasiparticles.qp_kw())
            if not self.quasiparticles.freeze_qp_branch(qp_out, eps, xc_orb, [orb]):
                break
        # Eq. (18) whole, on the root solved without it
        out = (float(add_reaction_field(out[0], shift, orb)),) + tuple(out[1:])
        self.conventions.anchor(mol)
        return out, qp_out, (x_mo, d, eps, auxmol, crd, d_bare, shift,
                             screening)

    def quasiparticle(self, offset=0, mol=None, mf=None):
        """eps^QP for the orbital `offset` from the HOMO (0 = HOMO, +1 = LUMO)."""
        self.refuse_single_level_of_source()
        mol, mf = self.mean_field(mol, mf)
        self._refuse_split_ion(mol)
        orb, shared, level = self._coupled_level(self.nocc - 1 + offset, mol,
                                                 mf)
        if level is not None:
            shared.release()
            return level[1]
        return float(self._quasiparticle_solve(orb - (self.nocc - 1), mol, mf,
                                               False)[0][0])

    def quasiparticle_gradient(self, offset=0, mol=None, mf=None,
                               riding=None, sign=1.0):
        """(d eps^QP/dR, diagnostics) for one quasiparticle, its energy among
        the diagnostics (`qp_energy`).

        riding: another target's adjoints on the same factorization and mean
        field (`RPAGroundStateChain.correlation_adjoints`), summed into this
        assembly as in `excitation_gradient`, with the level entering that
        target's energy as `sign` * eps^QP: the gradient returned is then
        d(eps^QP + target / sign)/dR, one multiplier solve for both
        (`rpa_bse_surface.single_lagrangian_qp_force`).

        A separate entry point from `excitation_gradient` because it is a
        different physical quantity with a different chain: no BSE adjoint and
        no screening adjoint, one state rather than a whole set.
        """
        self.refuse_single_level_of_source()
        self.require_differentiable_environment()
        mol, mf = self.mean_field(mol, mf)
        self.require_scf_quality(mf, 'quasiparticle_gradient')
        self._refuse_split_ion(mol)
        orb, shared, level = self._coupled_level(self.nocc - 1 + offset, mol,
                                                 mf)
        if level is not None:
            return self._coupled_level_gradient(shared, level, riding=riding,
                                                sign=sign)
        (w_star, z_fac, eps_bar, x_bar, d_bar), qp_out, factors = \
            self._quasiparticle_solve(orb - (self.nocc - 1), mol, mf, True)
        x_mo, d, eps, auxmol, crd, d_bare, shift, screening = factors
        # THE CORRECTION CARRIES Z, NOT 1. The Newton condition is
        # w = eps_p + Delta_p + Sigma_c(w), so every term on the right is
        # renormalized by Z = [1 - dSigma_c/dw]^-1 on its way into dw --
        # including Delta_p. Weighting it by 1 instead leaves an error of
        # (1 - Z) times the correction's own gradient, which on a valence
        # quasiparticle is 10-20%: exactly the size seen on water/PBE0.
        # Eq. (18) is added to the root after the solve, so it rides at 1.
        w_corr = np.zeros(len(eps))
        w_corr[orb] = float(z_fac)
        w_env = np.zeros(len(eps))
        w_env[orb] = 1.0
        d_bar_bare = None
        if shift is not None:
            # Sigma screened bare, so the adjoint above is on the BARE factor;
            # the dressed one is reached only through Eq. (18).
            block = self.reverse.adjoint_rows(x_mo)
            d_bar_bare, d_bar = d_bar, self.zero_adjoint(d, block)
            if block is not None:
                x_bar = self.reverse.as_rows(x_bar, block)
                d_bar_bare = self.reverse.as_rows(d_bar_bare, block)
            with self.phase('t_reaction_field_backward'):
                eps_bar = added_reaction_field_adjoint(
                    eps_bar, x_bar, d_bar, d_bar_bare,
                    reaction_field_backward(
                        w_env, x_mo, d, d_bare, eps, self.nocc,
                        grid=self.w_grid, screening=screening, block=block))
        if riding is not None and riding.mf is not mf:
            raise ValueError('the riding adjoints were taken on another mean '
                             'field than this force')
        flip = riding is not None and sign < 0
        with self.one_fit_adjoint(mf) as pending:
            y_xc, g_xc = self.xc_chain(
                mf, -w_corr if flip else w_corr, pending=pending)
            if riding is not None:
                # E_0 - eps^QP = -(eps^QP - E_0): the level's adjoints turned
                # over, the riding ones added, the gradient turned back
                if flip:
                    eps_bar, x_bar, d_bar, d_bar_bare = (
                        negated_adjoint(a)
                        for a in (eps_bar, x_bar, d_bar, d_bar_bare))
                eps_bar, x_bar, d_bar, d_bar_bare, y_xc = riding_sums(
                    riding, x_mo, eps_bar, x_bar, d_bar, d_bar_bare, y_xc,
                    None, None, shift is not None)
            grad, diags = self.nuclear_gradient(mol, mf, auxmol, crd, x_mo,
                                                eps_bar, x_bar, d_bar,
                                                y_extra=y_xc, g_extra=g_xc,
                                                d_bar_bare=d_bar_bare)
            if flip:
                grad = -np.asarray(grad)
        # Z enters dw/dR and not w, so a route with Sigma's value right and
        # its slope wrong returns an exact energy with a wrong force. Without
        # Z in the record nothing says so.
        return grad, dict(diags, qp_energy=float(w_star), qp_z=float(z_fac),
                          qp_route=qp_out.get('residue_route'))

    def _equilibrium_pieces(self, mol, mf):
        """The factors and the three static screenings Delta eps^eq reads.

        The optical (dressed) and the static partner's gauge each screen the
        one chi0 in their own metric; the bare screening is shared by both
        Eq. (18) terms, and one chi0(0) sweep serves the three gauges.
        """
        if self.laid_out_in_rows():
            raise ValueError(
                "the equilibrium shift of a charged state reads its three "
                "gauges as whole factors; build the factorization unsliced "
                "with fit='replicated' for it")
        x_mo, d, eps, _, auxmol, crd, _, d_bare = self.factors_for(mol, mf)
        if d_bare is None:
            raise ValueError(
                'equilibrium solvation needs a continuum that dresses the '
                'interaction; this chain screens in the gas phase')
        partner, d_static = self.static_factor(mol, auxmol, crd)
        with self.phase('t_screening'):
            bare, dressed, dressed_static = static_screenings(
                x_mo, (d_bare, d, d_static), eps, self.nocc, self.w_grid)
            optical, relaxed = (dressed, bare), (dressed_static, bare)
        return (x_mo, d, d_static, d_bare, eps, auxmol, crd, partner, optical,
                relaxed)

    def _refuse_coupled_equilibrium(self, orb, mol, mf):
        """The orbital the level of `orb` is solved on (`_coupled_level`);
        refuses (`CoupledLevelEquilibrium`) the equilibrium shift of a
        coupled level: the level is an eigenvalue of a
        block of the BSE's one-body operator, and Eq. (18) is solved per
        orbital, with no element between two orbitals, so no shift of that
        eigenvalue follows from it."""
        alone, shared, level = self._coupled_level(orb, mol, mf)
        if level is None:
            return alone
        shared.release()
        members = [int(p) for p in level[0]]
        raise CoupledLevelEquilibrium(
            f'orbital {orb} is coupled to orbitals {members} in the one-body '
            f'operator the BSE reads at geometry {geometry_hash(mol)[:12]}, so '
            f'its level is an eigenvalue of their block; the equilibrium '
            f'shift (Eq. 18 at eps_static minus at eps_inf) is solved per '
            f'orbital, with no element between two orbitals, and gives no '
            f'shift of that eigenvalue. Refused; the diagonal scheme D '
            f'(--no-qp-hamiltonian) has no such coupling, and a '
            f'nonequilibrium solvent needs no shift')

    def equilibrium_shift(self, offset=0, mol=None, mf=None):
        """Delta eps^eq = Eq18_p(eps_s) - Eq18_p(eps_inf) on this chain's factors.

        The orbital `offset` from the HOMO, in Hartree: how much further the
        level moves once the solvent has relaxed around the charged state.
        The ion's energy E_0 -/+ eps^QP moves by -/+ this, <= 0. On the same
        factors and grid as the chain's own Eq. (18), so its gradient
        (`equilibrium_shift_gradient`) is of this number and not of the
        density-fitted one `calc_qp_energy(equilibrium=True)` adds.
        """
        mol, mf = self.mean_field(mol, mf)
        orb = self.nocc - 1 + offset
        (x_mo, d, d_static, d_bare, eps, _, _, _, optical,
         relaxed) = self._equilibrium_pieces(mol, mf)
        orb = self._refuse_coupled_equilibrium(orb, mol, mf)
        return float(
            reaction_field_shift(x_mo, d_static, d_bare, eps, self.nocc,
                                 grid=self.w_grid, screening=relaxed)[orb]
            - reaction_field_shift(x_mo, d, d_bare, eps, self.nocc,
                                   grid=self.w_grid, screening=optical)[orb])

    def equilibrium_shift_gradient(self, offset=0, mol=None, mf=None):
        """(d Delta eps^eq / dR, diagnostics) for the orbital `offset`.

        Two passes of the Eq. (18) adjoint, at the static partner and at the
        optical response, and their difference: the static one lands its D
        adjoint on the partner's metric, which carries the cavity's motion in
        the static response, the optical one on the chain's own dressed
        gauge, and both on the one bare factor they share.
        """
        self.require_differentiable_environment()
        mol, mf = self.mean_field(mol, mf)
        self.flag_scf_quality(mf, 'equilibrium_shift_gradient')
        (x_mo, d, d_static, d_bare, eps, auxmol, crd, partner, optical,
         relaxed) = self._equilibrium_pieces(mol, mf)
        orb = self._refuse_coupled_equilibrium(self.nocc - 1 + offset, mol, mf)
        weights = np.zeros(len(eps))
        weights[orb] = 1.0
        with self.phase('t_reaction_field_backward'):
            e_s, x_s, d_s, b_s = reaction_field_backward(
                weights, x_mo, d_static, d_bare, eps, self.nocc,
                grid=self.w_grid, screening=relaxed)
            e_o, x_o, d_o, b_o = reaction_field_backward(
                weights, x_mo, d, d_bare, eps, self.nocc, grid=self.w_grid,
                screening=optical)
        return self.nuclear_gradient(
            mol, mf, auxmol, crd, x_mo, e_s - e_o, x_s - x_o, -d_o,
            d_bar_bare=b_s - b_o,
            gauges=[GaugeAdjoint(d_s, partner)])

    def total_gradient(self, mol=None, mf=None):
        """(dE_ex/dR, E_ex, diagnostics) -- the quantity an optimizer steps on.

        The ground-state gradient is pyscf's own for whatever mean field the
        chain was handed, so a density-fitted reference gets the density-fitted
        gradient including its auxiliary-basis response.
        """
        replay = replayed_first_point(self, mol)
        if replay is not None:
            return replay
        mol, mf = self.mean_field(mol, mf)
        self.require_differentiable_environment()
        self.require_scf_quality(mf, 'total_gradient')
        root, shared, solution = self.follower.tracked(mol, mf)
        held = self.follower.held(mol, mf)
        if held is not None and ('total', root) in held.forces:
            return held.forces[('total', root)]
        # one fit adjoint for both: the mean field's exchange skeleton rides
        # the excitation's assembly, which is therefore taken here afresh
        with self.one_fit_adjoint(mf, mean_field=True):
            g_om, diags = self.reverse.root_gradient(shared, solution, root)
            g_0 = self.mean_field_gradient(mf)
        # the lowest root of the spin solved, for the reference-crossed
        # check (`surface.reference_crossed`)
        diags = dict(diags, omega_lowest=float(np.min(solution.omega)))
        out = composed_force((g_0, mf.e_tot, {}), (g_om, diags))
        if held is not None:
            held.forces[('total', root)] = out
        return out

    # ------------------------------------------- the potential-energy surface
    def total_energy(self, mol=None, mf=None):
        """E_ex = E_0 + Omega_state in Hartree: the surface, not the excitation."""
        return self.energy(mol, mf)[0]

    def _refrozen(self, mol, factorization, mf, walked, qp_floor):
        """The same surface with every frozen convention rebuilt at `mol`
        (`FactorChain.refreeze`).

        The factorization (layout, frames; radii given explicitly travel as
        the choice they are), the Newton branch, the poles, the scissor and
        both quadratures are re-derived from `mol` and its own mean field
        (`FrozenConventions.rebuild`), except that from a refreeze loop's
        pass 2 the factorization and the mean field's ISDF-K fit are held
        (`Base.curve_layout.fit_is_held`); the physics, the realization and the
        numerics travel verbatim -- the `Numerics` stays what was asked, its
        identity is the same before and after -- and the tau count and the
        contour-deformation size this chain grew to travel beside it
        (`carried_grids`), so only the geometry differs and the quadrature
        never steps back. A set given as orbital
        indices -- what a `QPStates` declaration resolved to -- or the
        admitted set travels as those ORBITALS, matched at `mol` by overlap,
        never re-resolved; 'all' is taken again at `mol`. The environment is the
        same object; it rebuilds itself around the atoms.

        With qp.beyond_reach 'outside' the set travels as this surface's own
        explicit set (and, with qp_floor, only what that floor still holds):
        an orbital a reference moved to the outside scissor never comes back.

        An adaptive set is selected again at `mol`, GROW-ONLY: the selection
        starts from this surface's explicit set and its own floor, so every
        state explicit here is explicit there and a walk's passes stand on
        one set once it stops growing (re-selected from scratch, formaldehyde
        T1's hole moved from orbital 5 at R0 to 10 at the S1 minimum and 11
        at T1's). qp_floor: more states to carry, the explicit set of a
        surface this chain was not refrozen from. The admitted window stays
        the outer bound.

        mf: the new reference mean field at `mol`, converged by the caller
        (a composed surface's ground half), else the chain converges its own.
        walked: the mean field at `mol` the walk evaluated this chain on,
        which the conventions are carried over on; else this chain's own
        (`mean_field`). A composed surface hands both, so its refreeze
        stands on one new SCF and the one the walk already converged.

        Orbitals a frozen group mixed with on the walk
        (`FrozenConventions.absorb`) join the explicit set and that group
        here, and every later refreeze carries them (`absorb_groups`).
        Orbitals whose followed branch a walk lost (`lose_qp_branches`) leave
        the set here and stay out, and so do the orbitals this surface's
        reference moved outside the set for want of a quasiparticle
        (`QuasiparticleSet.demote_low_weight`): they leave the carried window
        and floor, and the new reference moves them out again whatever holds
        them (`qp_cut_before`).
        """
        # the tracked index as the starting guess; a followed state is handed
        # over as its eigenvector below
        state = followed_root(self, mol)
        reselect = self.qp_select is not None
        _, walked = self.mean_field(mol, walked)
        view = self.conventions.set_at(mol, walked)
        carried = self.conventions.rebuild(mol, walked)
        floor = set(int(p) for p in (qp_floor or ()))
        if view.qp_partition is not None:
            floor |= set(carried['explicit'])
        if carried['floor'] is not None:
            floor |= set(carried['floor'])
        # one way: an orbital this reference cut is held by no floor
        cut = set(int(p) for p in carried['cut'])
        floor -= cut
        # an explicit or admitted set travels as the orbitals it names, in
        # the indices at `mol`; 'all' is taken again
        window = carried['window'] if carries_set(self.qp_window) else None
        if window is not None and self.qp_beyond_reach == 'outside':
            # one way: an orbital a surface moved out of the set to the
            # outside scissor (`QuasiparticleSet.demote_beyond_reach`) stays
            # out, here and, through qp_floor, on a rebuild from an earlier
            # surface; the set changes by that cut alone
            kept = set(int(p) for p in carried['explicit'])
            if qp_floor is not None and not reselect:
                kept &= set(int(p) for p in qp_floor)
            window = tuple(p for p in window if int(p) in kept)
        if window is not None and cut:
            window = tuple(p for p in window if int(p) not in cut)
        chain = type(self)(
            mol, self.scf_factory, spin=self.spin, state=state,
            bse_tda=self.bse_tda, mf=mf, environment=self.environment,
            numerics=self.settings, carried=self.carried_grids(window),
            factorization=factorization,
            qp_partition=None if reselect else view.qp_partition)
        if not reselect:
            chain.conventions.set_up(
                qp_selection=self.selection.selection_record())
        elif floor:
            chain.conventions.set_up(qp_floor=tuple(sorted(floor)))
        if self.conventions.zero_frequency is not None:
            chain.conventions.set_up(zero_frequency=ZeroFrequencyGrid.build(
                chain.mf0.mo_energy, chain.nocc, self.settings.quadrature,
                ntau_floor=len(self.conventions.zero_frequency.tau)))
        if self.qp_continued is not None:
            chain.keep_time_points(len(self.qp_continued.tau))
        # The shifts are not carried: this geometry calibrates its own, on its
        # own explicit roots. The old ones ride along only so the record can
        # say how far the frozen convention moved.
        chain.conventions.set_up(
            outside_shift_before=carried['outside_shift_before'],
            outside_curve_before=carried['outside_curve_before'])
        refused = refusal_recovered()
        if refused is not None and getattr(refused, 'links', None):
            # the recovery refreeze of a refusal resolves the unit refused:
            # its links, which `demote_low_weight` reads at the reference
            chain.conventions.set_up(qp_recovered_links=tuple(
                (tuple(sorted(view.index(p) for p in e)),
                 tuple(sorted(view.index(p) for p in q)))
                for e, q in refused.links))
        npass = refreeze_pass_number()
        if npass is not None:
            # a pass of the refreeze loop: from pass 2 the curves keep the
            # structure of this surface's (`Base.curve_layout`), and each
            # records the pass that decided it
            chain.conventions.set_up(
                outside_curve_layout=self.conventions.curve_layout_at(
                    view, npass))
        # THE FOLLOWED STATE, NOT ITS INDEX: the new surface's first
        # evaluation matches this one's committed eigenvector by overlap, so
        # at a near-degenerate pair it cannot start on the other state, and
        # its follow_log says how well the two surfaces' states agree.
        if self.follower.following() is not None:
            chain.follower.hand_over(self.follower.following())
        # and the level a quasiparticle surface stands on
        levels = self.conventions.levels_at(view, mol, chain.mf0.mo_coeff)
        if levels is not None:
            chain.conventions.set_up(level_reference=levels)
        # what shared a quasiparticle Hamiltonian here still does, and the
        # orbitals a group mixed with on the walk
        chain.conventions.set_up(carried_subspaces=carried['subspaces'])
        # the tied pairs and the edge links only where there are any: every
        # other call is the one it was before they were kept
        extra = {k: v for k, v in (('tied', carried['tied']),
                                   ('links', carried['links'])) if v}
        chain.absorb_groups(carried['absorbed'], **extra)
        chain.qp_low_weight_outside = self.qp_low_weight_outside
        if not self.conventions.qp_every:
            # an admitted set that holds every orbital keeps its own rules
            # (`surface_factory.potential_energy_surface`)
            chain.conventions.set_up(qp_every=None)
        if self.conventions.qp_as_named:
            chain.conventions.set_up(qp_as_named=True)
        if carried['lost']:
            # one way: an orbital whose branch a walk lost leaves the set at
            # the new reference (`QuasiparticleSet.demote_low_weight`)
            chain.conventions.set_up(qp_lost=carried['lost'])
        if carried['cut']:
            # one way: an orbital the reference moved out for want of a
            # quasiparticle stays out (`QuasiparticleSet.demote_low_weight`)
            chain.conventions.set_up(qp_cut_before=carried['cut'])
        return chain

    def rebuild_repeats(self, mol, recovers=True):
        """Whether a chain rebuilt at the nuclei of `mol` for a
        `ConventionsLost` that names edge links alone (`links`, no `mixing`)
        would hold the conventions of this one again: this chain was frozen
        at these nuclei (within GEOMETRIC_START_TOL), and nothing sends a
        linked edge out of the explicit set there. Two cuts can: that of the
        pole condition where it cuts this set (`pole_condition_cuts`), which
        reads the links carried beside an absorbed group (`absorb_groups`),
        and that of the orbitals without a quasiparticle
        (`demote_low_weight`), which reads the links of the refusal the
        rebuild recovers from. That cut never takes the HOMO or the LUMO
        (`frontier_kept`): where the edge is one of them the answer is False
        and the rebuild can still repeat, which `optimize.reproduces_refusal`
        finds after it. recovers: whether the rebuild knows that refusal, as
        `refreeze` does."""
        here = np.asarray(mol.atom_coords(), float)
        if np.abs(here - self.mol0.atom_coords()).max() > GEOMETRIC_START_TOL:
            return False
        beyond_reach = (bool(self.conventions.absorbed)
                        and pole_condition_cuts(self))
        low_weight = (recovers and self.qp_low_weight_outside
                      and self.qp_select is None)
        return not (beyond_reach or low_weight)

    def absorb_groups(self, groups, tied=(), links=()):
        """Before the first forward: each of `groups` (orbital tuples here)
        one quasiparticle-Hamiltonian group, its orbitals in the explicit set
        (an adaptive set's candidates and floor), joined with the groups
        carried, and kept as `absorbed` for every later refreeze; the orbitals
        a frozen group mixed with on a walk (`FrozenConventions.absorb`).

        Each group is taken as the whole energy window it spans here
        (`contiguous_range`): an orbital between a group and the partner it
        mixed with joins too, since a group is a contiguous window
        (`QuasiparticleSet._frozen_qp_subspaces`) and one left outside it
        between two members is matched as a unit of its own, which the next
        rotation inside the window refuses. A group reaching across the gap
        is taken as given. The orbitals this adds to the explicit set are kept
        as `absorbed_added`: no window couples them, however close they lie
        (`QuasiparticleSet._frozen_qp_subspaces`). links: the (edge orbitals,
        partners) each mixing named (`FrozenConventions.absorbed_links`),
        kept for the reference cut (`QuasiparticleSet.demote_beyond_reach`)."""
        groups = tuple(tuple(int(p) for p in g) for g in groups)
        if not groups:
            return
        nocc = self.nocc
        groups = tuple(
            contiguous_range(g) if len({p < nocc for p in g}) == 1 else g
            for g in groups)
        c = self.conventions
        members = {p for g in groups for p in g}
        before = set(int(p) for p in c.qp_set)
        joined = tuple(c.carried_subspaces) + groups
        c.set_up(
            absorbed_added=tuple(sorted(set(c.absorbed_added)
                                        | (members - before))),
            qp_set=np.asarray(sorted(before | members), int),
            carried_subspaces=tuple(
                b for b in merged_blocks(sorted({p for g in joined
                                                 for p in g}), joined)
                if len(b) > 1),
            absorbed=groups,
            tied=tuple(tuple(sorted(int(p) for p in g)) for g in tied) or None)
        if links:
            c.set_up(absorbed_links=tuple(sorted(
                (tuple(sorted(int(p) for p in e)),
                 tuple(sorted(int(p) for p in q))) for e, q in links)))
        if self.qp_select is not None:
            c.set_up(qp_floor=tuple(sorted(set(c.qp_floor or ()) | members)))

    def carried_grids(self, window=None):
        """The grids this chain resolved, which a refrozen or restored chain
        starts from: the tau count of W, the contour-deformation size it grew
        to (a floor) -- a refrozen chain never steps back to a quadrature
        found too coarse -- and the explicit set `window`, if any."""
        return CarriedGrids(ntau_w=int(self.ntau_w),
                            nfreq_cd=int(self.conventions.nfreq_cd),
                            window=window)

    def label(self):
        """The state and the method, for a log line or a relaxation record."""
        kernel = 'BSE(TDA)@GW' if self.bse_tda else 'BSE@GW'
        return (f'{kernel} {self.spin} state {self.state} / {self.basis} / '
                f'outside scissor / {self.environment!r}')


def carries_set(window):
    """Whether a chain's `qp.window` is a set its refreeze and restore carry
    as orbitals: explicit indices or 'admitted' (resolved once, at the
    reference); 'all' is every orbital wherever it is taken."""
    return np.ndim(window) == 1 or window == 'admitted'


def conventions_hash(surface):
    """sha256 of what a force of `surface` is a force of (`force_identity`):
    the conventions, grid, settings and environment of each of its halves."""
    return record_hash(force_identity(surface))


def replayed_first_point(surface, mol):
    """The result of the `FirstPoint` `surface` holds, if it answers `mol`
    and the surface's spin, root and conventions, else None; taken off the
    surface at the first call either way, since it is the start of a walk and
    a later visit to the same geometry is evaluated afresh. A point that does
    not answer is discarded with a warning: its force is evaluated again."""
    first = surface.__dict__.pop('_first_point', None)
    if first is None:
        return None
    mol = surface.mol0 if mol is None else mol
    differs = first.mismatch(mol, surface.spin, surface.state,
                             conventions_hash(surface))
    if not differs:
        return first.result
    flag('first_point_discarded',
        f'the first point handed to this surface ({first.spin} root '
        f'{first.state}) is discarded: it differs in {", ".join(differs)} '
        f'from the first force asked of it, which is evaluated afresh',
        UserWarning, stacklevel=1)
    return None
