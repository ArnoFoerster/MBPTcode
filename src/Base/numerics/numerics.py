"""Every numerical choice of a calculation, passed once: `Numerics`.

A grid, a count, a tolerance, a quadrature size, a route that changes the
bits -- each is decided ONCE, by the driver, into one immutable object, and
every product computed from it carries its identity (`Numerics.identity`).
Two products of different numerics are two answers to two questions; a seam
that combines them refuses. A task that genuinely needs other numerics (a
finite-difference Hessian on a finer grid) DERIVES them (`derive`): the child
records its parent's identity, what changed and why, so the difference is
written down where it happens and nowhere else.

What is NOT here: physics constants and the bars runs are judged by
(`src.Base.numerics.constants`), and the frozen RESULTS of a calculation at its
reference geometry (`gradients.gwbse.conventions.FrozenConventions`: the resolved
grids, the explicit set, the scissor), which are derived from these numerics
and the reference, not chosen.

The fields:

    isdf        the post-SCF interpolation grid and its fit, and the grid
                subspace of the space-time BSE drawn from it
    scf         the reference mean field's route and convergence, and of
                its orbital response (the CPHF / Z-vector solve)
    span        the canonical span cut of an augmented basis
    qp          which quasiparticle energies are solved, and how
    quadrature  the imaginary-time, frequency and contour grids
    bse         the Casida eigensolver and the root's adjoint
    solvent     the continuum, by label, the fold, and the self-consistent
                solvation loop's convergence
    walk        the geometry optimizer and the finite-difference steps
    layout      memory and tiling: recorded, not in the identity
    adc         the excitation-energy ADC solve of a state model
    properties  the spin-orbit operator of the properties pass
    downfolding the static environment self-energy of the RPA downfolding
    ucc         the unitary coupled-cluster ground state and cation roots

The excited-state chain and the composed surfaces hold one and read every
setting from it (`chain_settings.chain_setting`); the drivers build it
(`gradients.gwbse.surface_factory.excited_kwargs`). A section may be given as a dict of
its fields, `Numerics(bse={'solver': 'dense'})`, which the constructor turns
into the section's record.
"""
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from numbers import Integral
from typing import Optional, Tuple

from src.Base.numerics.constants import (BSE_ADJOINTS, BSE_DAVIDSON_CONV_TOL,
                                         BSE_DAVIDSON_NROOTS, BSE_FORCE_MAX_CYCLE,
                                         BSE_SOLVERS, CD_NTAU,
                                         DAVIDSON_GUESS_FACTOR,
                                         DEFAULT_BROADENING_ETA,
                                         DEFAULT_NPADE, DEFAULT_TAU_TARGET,
                                         DOWNFOLDING_CONTINUATION_MARGIN,
                                         DOWNFOLDING_POLE_MARGIN, DOWNFOLDING_SRG_S,
                                         EVGW_DAMPING, EVGW_DIIS_SIZE, EVGW_DIIS_START,
                                         EVGW_MAX_CYCLE, EVGW_TOL, IMAGFREQ_NFREQ, GW_DENSITY_NFREQ,
                                         FOV_MODES, FOV_VALENCE_WINDOW_HA, FOV_WINDOW_LEVELS,
                                         STATIC_UPDATES,
                                         GW_DENSITY_GRID, IMAGINARY_FREQUENCY_GRIDS,
                                         QSGW_BLOCK_ELEMS, QSGW_DIIS_SIZE, QSGW_DM_TOL,
                                         QSGW_MIXING_LAMBDA, QSGW_SRG_FLOW,
                                         GL_FREQUENCY_SCALE,
                                         DAVIDSON_PRECONDITIONER,
                                         DAVIDSON_PRECONDITIONERS,
                                         FIT_REALIZATIONS, ISDF_FIT_L_MAX_SECOND,
                                         ISDF_FIT_PAIR_TOL, ISDF_FIT_REGULARIZATION,
                                         ISDF_DEFAULT_TEST_SET, ISDF_TEST_SETS,
                                         NUCLEAR_FD_STEP,
                                         OUTSIDE_CURVE_CORE_HA,
                                         OUTSIDE_SCISSOR_MODES,
                                         QP_BEYOND_REACH_MODES,
                                         QP_DEGENERACY_TOL, QP_OFFDIAGONAL_CUT,
                                         QP_OFFDIAGONAL_ETA, QP_SWITCH,
                                         CONTINUATION_ROUTE,
                                         ROOT_FOLLOWING,
                                         RPA_ENERGY_NFREQ, RPA_ENERGY_NFREQ_MINIMAX,
                                         SCF_DIFFERENTIABLE_CONV_TOL,
                                         SCF_DIFFERENTIABLE_GRAD_TOL, SCF_MAX_CYCLE,
                                         SCF_PRELUDE_TOL,
                                         SOLVATION_LOOP_MAX_CYCLE,
                                         SOLVATION_LOOP_TOL_ENERGY,
                                         SOLVATION_LOOP_TOL_Q, LOOP_START_SPREAD,
                                         SOP_N_POLES, SOP_QP_REFIT_Z_MIN,
                                         ST_SUBSPACE_METRIC_TOL, ST_SUBSPACE_PRECISIONS,
                                         ST_SUBSPACE_PRUNE_TOL, ST_SUBSPACE_RATIO,
                                         ST_SUBSPACE_LAPLACE_NODES, ST_SUBSPACE_TAUS,
                                         WALK_MAX_CYCLE, WALK_TRUST_BOHR,
                                         WALK_TRUST_MAX_BOHR, WALK_TRUST_MIN_BOHR,
                                         XC_GRID_LEVEL)
from src.Base.numerics.constants import (WALK_GROUND_MAX_CYCLE, WALK_GROUND_TRUST_BOHR)
from src.Base.numerics.constants import EE_ADC_CONV_TOL, LOOP_SOLVER_TOL_FRACTION
from src.Base.numerics.constants import (UCC_CONV_TOL, UCC_DENSE_LIMIT, UCC_DIIS_SPACE, UCC_DYSON_ROW_LIMIT,
                                         UCC_FOLD_MAX_STEPS, UCC_FOLD_ROOT_TOL, UCC_FOLD_SIGMA_TOL,
                                         UCC_FOLD_WEIGHT_MIN, UCC_LOWDIN_FLOOR, UCC_MAX_CYCLE, UCC_ROOT_EIG_TOL,
                                         UCC_ROOT_MAX_CYCLE, UCC_ROOT_MAX_SUBSPACE, UCC_ROOT_RESIDUAL_TOL)
from src.Base.numerics.constants import SOC_ONE_ELECTRON_TERMS, SOC_TWO_ELECTRON_TERMS
from src.Base.numerics.constants import (SOC_OPERATOR_RICHARDSON_STEP,
                                         SOC_OPERATOR_RICHARDSON_STEP_X2C)
from src.Base.numerics.constants import (EIGH_DISTRIBUTE_MIN_DIM,
                                         SHARED_EIGENSOLVE_MIN_DIM)
from src.Base.numerics.constants import (ORBITAL_MULTIPLIER_MAX_ITER,
                                         ORBITAL_MULTIPLIER_RESIDUAL_TOL,
                                         ORBITAL_MULTIPLIER_TOL)
from src.Base.utils.choices import require_choice
from src.Base.utils.record_io import record_hash
from src.Base.utils.grids.grids import minimax_supported_sizes
from src.Base.utils.record_compat import (IDENTITY_AT_DEFAULT_OMITTED, IDENTITY_DROPPED_AT,
                                         IDENTITY_OMITTED_AT, NUMERICS_LATER_SECTIONS,
                                         NUMERICS_RETIRED, numerics_sections_as_read)


def _check_fit_points(test_set, pivot_points, section):
    """Refuse an ISDF fit's test_set outside ISDF_TEST_SETS, a pivot_points
    that is not a positive count, and pivoted points for the
    'duchemin_blase' fit, which on pivoted points binds the same spurious BSE
    root as on the tabulated grid on augmented bases. `section` prefixes the
    setting names in the message."""
    if test_set is not None and test_set not in ISDF_TEST_SETS:
        raise ValueError(f'{section}test_set={test_set!r} not in '
                         f'{ISDF_TEST_SETS}')
    if pivot_points is None:
        return
    if int(pivot_points) != pivot_points or pivot_points < 1:
        raise ValueError(f'{section}pivot_points={pivot_points!r}: a '
                         'positive point count')
    if test_set == 'duchemin_blase':
        raise ValueError(f"{section}pivot_points selects points for "
                         "test_set='ao_products', not 'duchemin_blase'")


@dataclass(frozen=True)
class IsdfSubspaceNumerics:
    """The grid subspace the space-time BSE is solved in
    (`LinearResponse.space_time_subspace`), drawn from the interpolation grid
    of the section it sits in.

    ratio: space-time vectors per orbital before the dependent ones are
        dropped (ST_SUBSPACE_RATIO): ratio n / len(taus) points of the grid,
        each at every tau; None takes every point of the grid (the complete
        span where the grid's pair products span the particle-hole space).
    taus: the imaginary times of the vectors, in units of 1 / (e_LUMO -
        e_HOMO) (ST_SUBSPACE_TAUS).
    prune_tol: the pivoted Cholesky factorization of the metric stops at this
        fraction of its largest diagonal (ST_SUBSPACE_PRUNE_TOL).
    metric_tol: eigenvectors of the kept metric below this fraction of its
        largest eigenvalue are left out of the orthonormal basis
        (ST_SUBSPACE_METRIC_TOL).
    precision: of the dressed three-index tensor and the exchange rows,
        'double' or 'single' (ST_SUBSPACE_PRECISIONS).
    laplace_nodes: the fewest exponential-sum nodes of the linearized
        density's pole denominators (ST_SUBSPACE_LAPLACE_NODES), at least 4;
        the sum takes the smallest tabulated minimax grid of at least this
        many that meets LAPLACE_SUM_TOL (`Base.utils.grids.exponential_sum`).
    """
    ratio: Optional[float] = ST_SUBSPACE_RATIO
    taus: Tuple[float, ...] = ST_SUBSPACE_TAUS
    prune_tol: float = ST_SUBSPACE_PRUNE_TOL
    metric_tol: float = ST_SUBSPACE_METRIC_TOL
    precision: str = 'double'
    laplace_nodes: int = ST_SUBSPACE_LAPLACE_NODES

    def __post_init__(self):
        if self.ratio is not None:
            if not float(self.ratio) > 0.0:
                raise ValueError(f'isdf subspace ratio={self.ratio!r}: vectors per '
                                 f'orbital above zero, or None for every grid point')
            object.__setattr__(self, 'ratio', float(self.ratio))
        taus = tuple(float(t) for t in self.taus)
        if not taus or min(taus) < 0.0 or len(set(taus)) != len(taus):
            raise ValueError(f'isdf subspace taus={self.taus!r}: distinct '
                             f'imaginary times, none below zero')
        object.__setattr__(self, 'taus', taus)
        for name in ('prune_tol', 'metric_tol'):
            value = float(getattr(self, name))
            if not 0.0 < value < 1.0:
                raise ValueError(f'isdf subspace {name}={getattr(self, name)!r}: a '
                                 f'fraction in (0, 1)')
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'precision', require_choice(
            self.precision, ST_SUBSPACE_PRECISIONS, 'isdf subspace precision'))
        if isinstance(self.laplace_nodes, bool) or int(self.laplace_nodes) != self.laplace_nodes \
                or int(self.laplace_nodes) < 4:
            raise ValueError(f'isdf subspace laplace_nodes={self.laplace_nodes!r}: an '
                             f'integer of at least 4')
        object.__setattr__(self, 'laplace_nodes', int(self.laplace_nodes))


@dataclass(frozen=True)
class IsdfNumerics:
    """The interpolation grid of the post-SCF factorization and its fit.

    level: a validated accuracy level ('G1', 'G2', 'G3', 'GH'), or None for
        explicit counts; counts: the shell counts it resolved to (or as
        given); radii: explicit per-element shell radii, None for the shipped
        table's; n_start: the radii recipe's multi-start count, None for no
        opinion (the single start where a chain builds its own
        factorization, a shared one's own otherwise); basis,
        auxbasis: the basis the grid is fitted in and its auxiliary basis,
        None for the mean field's and its '-ri' partner.
    l_max_second, pair_tol, regularization: the fit's test co-densities,
        pair screening and Tikhonov epsilon (`separable_ri`).
    fit: the fit's realization ('replicated' or 'rows'), which agree to
        rounding and no closer; None takes a given factorization's, else
        'replicated' (`FrozenFactorization`). Its tile edge and the layout
        over ranks are `LayoutNumerics`; the bound on the factors' orbital
        residual is a bar (ISDF_ORBITAL_RESIDUAL_TOL), not a choice.
    test_set: what the fit is trained on, one of ISDF_TEST_SETS:
        'duchemin_blase' (every AO times the low-l AOs plus the auxiliary
        functions) or 'ao_products' (every AO product in the Coulomb metric,
        `ao_product_fit`), which also represents the near-null AO
        combinations of an augmented basis. For the factors, None is
        'ao_products' (ISDF_DEFAULT_TEST_SET) wherever a grid is named -- a
        level, counts or radii -- and, handed a factorization without
        naming a grid, takes that one's (`test_set_named`); their
        'duchemin_blase' fit is reached only by naming it. The ISDF-K mean
        field (`isdf_jk.ISDFJK`) keeps 'duchemin_blase' unless a test set is
        named: pivoted points move smoothly along a walk only inside
        `isdf_jk.frozen_frames`. Both realizations of the fit realize
        either.
    pivot_points: the points of the 'ao_products' fit, hard-pivoted from
        the level's (or counts') atomic grid with every sub-shell's radii
        ISDF_PIVOT_PARENT_FACTOR times as dense, by the pivoted Cholesky
        factorization of its Gram matrix (`ao_product_fit.pivoted_points`);
        None takes `ao_product_fit.pivot_count` of the molecule and its
        parent, raised to the pivots per atom a named level carries
        (`ao_product_fit.level_pivot_floor`; explicit counts carry none).
        Refused beside test_set='duchemin_blase'. The identity
        leaves out test_set at 'duchemin_blase' (and with no grid named)
        and pivot_points at None: an identity without them is one at those
        values.
    runtime_radii: True declares a grid the shipped radii table holds no
        row for, re-optimized at run time (`runtime_atomic_radii`); False
        refuses one (`UntabulatedISDFGrid`). Not part of `identity`: where a
        row exists it changes nothing, and where none does the undeclared
        calculation does not exist, so it never tells two calculations
        apart; the grid itself is the factorization's radii_tag.
    subspace: the grid subspace of the space-time BSE drawn from this grid
        (`IsdfSubspaceNumerics`; a dict of its fields is read into one). The
        identity leaves it out at its defaults.
    """
    level: Optional[str] = None
    counts: Optional[object] = None
    radii: Optional[dict] = None
    n_start: Optional[int] = None
    basis: Optional[str] = None
    auxbasis: Optional[str] = None
    l_max_second: int = ISDF_FIT_L_MAX_SECOND
    pair_tol: float = ISDF_FIT_PAIR_TOL
    regularization: float = ISDF_FIT_REGULARIZATION
    fit: Optional[str] = None
    runtime_radii: bool = False
    test_set: Optional[str] = None
    pivot_points: Optional[int] = None
    subspace: IsdfSubspaceNumerics = field(default_factory=IsdfSubspaceNumerics)

    def __post_init__(self):
        if isinstance(self.subspace, dict):
            object.__setattr__(self, 'subspace', IsdfSubspaceNumerics(**self.subspace))
        if not isinstance(self.subspace, IsdfSubspaceNumerics):
            raise TypeError(f'isdf subspace is an IsdfSubspaceNumerics or a dict of '
                            f'its fields, not {type(self.subspace).__name__}')
        if self.fit is not None and self.fit not in FIT_REALIZATIONS:
            raise ValueError(f'fit={self.fit!r} not in {FIT_REALIZATIONS}')
        _check_fit_points(self.test_set, self.pivot_points, '')

    def grid_named(self):
        """Whether this section names an interpolation grid: a level,
        counts or radii."""
        return not (self.level is None and self.counts is None
                    and self.radii is None)

    def test_set_named(self, grid_named=None):
        """The test set this section asks for: its own, else
        ISDF_DEFAULT_TEST_SET where a grid is named (`grid_named`, this
        section's own where None), else None (no opinion)."""
        if self.test_set is not None:
            return self.test_set
        named = self.grid_named() if grid_named is None else grid_named
        return ISDF_DEFAULT_TEST_SET if named else None


@dataclass(frozen=True)
class ScfNumerics:
    """The reference mean field: its J/K route ('df', 'isdf', 'exact'), the
    route's auxiliary basis or ISDF-K grid level, pyscf's
    exchange-correlation grid level of a Kohn-Sham one (xc_grid,
    XC_GRID_LEVEL), and its convergence; and
    the orbital-response (Z-vector) solve of every relaxed density and every
    gradient (`src.Base.pyscf.cphf.solve`, which `src.gradients.multipliers`
    wraps): its lgmres tolerance (multiplier_tol), iteration ceiling
    (multiplier_max_iter) and the true residual it must reach
    (multiplier_residual_tol), each relative to max(1, |rhs|). On the
    ISDF-K route, its own fit apart from the factors': test_set (None, the
    level's tabulated fit; or one of ISDF_TEST_SETS) and pivot_points (the
    AO-product fit's points pivoted from the grid_level's parent; a count
    alone means 'ao_products'). prelude_tol: (conv_tol, conv_tol_grad) of a
    mean field converged only to start another, the gas-phase SCF whose
    density starts a continuum's (`distributed_df.scf_prelude`,
    SCF_PRELUDE_TOL); None converges it to conv_tol and conv_tol_grad."""
    route: Optional[str] = None
    auxbasis: Optional[str] = None
    grid_level: Optional[str] = None
    j_route: Optional[str] = None
    xc_grid: int = XC_GRID_LEVEL
    conv_tol: float = SCF_DIFFERENTIABLE_CONV_TOL
    conv_tol_grad: float = SCF_DIFFERENTIABLE_GRAD_TOL
    max_cycle: int = SCF_MAX_CYCLE
    multiplier_tol: float = ORBITAL_MULTIPLIER_TOL
    multiplier_max_iter: int = ORBITAL_MULTIPLIER_MAX_ITER
    multiplier_residual_tol: float = ORBITAL_MULTIPLIER_RESIDUAL_TOL
    test_set: Optional[str] = None
    pivot_points: Optional[int] = None
    prelude_tol: Optional[Tuple[float, float]] = SCF_PRELUDE_TOL

    def __post_init__(self):
        _check_fit_points(self.test_set, self.pivot_points, 'scf ')
        if self.prelude_tol is not None:
            tol = tuple(float(t) for t in self.prelude_tol)
            if len(tol) != 2 or min(tol) <= 0:
                raise ValueError(f'scf prelude_tol is (conv_tol, '
                                 f'conv_tol_grad), both positive; got '
                                 f'{self.prelude_tol!r}')
            object.__setattr__(self, 'prelude_tol', tol)
        if (self.test_set, self.pivot_points) != (None, None) and \
                self.route not in (None, 'isdf'):
            raise ValueError(f'scf test_set and pivot_points are the ISDF-K '
                             f'fit\'s; route {self.route!r} has none')


@dataclass(frozen=True)
class SpanNumerics:
    """The overlap eigenvalue below which an augmented basis is solved in the
    canonical span above it; None solves the full basis."""
    cut: Optional[float] = None


#: The named explicit sets of `QPNumerics.window`; any other is a sequence of
#: orbital indices.
QP_WINDOWS = ('admitted', 'all')

#: The diagonal quasiparticle scheme D, by name: every orbital of the set on
#: its own root, with no quasiparticle Hamiltonian and no switched pairs
#: (`QPNumerics(**QP_SCHEME_D)`, or `Numerics(qp={**QP_SCHEME_D, ...})`).
#: The default `QPNumerics` is A_sw; D runs only where it is named.
QP_SCHEME_D = {'hamiltonian': False, 'switch': None}


def qp_scheme_name(qp):
    """The quasiparticle scheme a `QPNumerics` runs, in words, for a log
    line: 'A_sw', 'A' (the groups alone), 'D' (diagonal), an off-diagonal
    window, or the continuation, which solves every member itself."""
    if qp.residue_route == CONTINUATION_ROUTE:
        return 'the continuation (every member of the set by its own Pade)'
    if qp.offdiagonal is not None:
        return (f'the off-diagonal window of {qp.offdiagonal:g} Ha'
                + (' with the groups' if qp.hamiltonian else ''))
    if qp.hamiltonian and qp.switch is not None:
        return ('A_sw' if tuple(qp.switch) == tuple(QP_SWITCH)
                else f'A_sw with the switch {tuple(qp.switch)} Ha')
    if qp.hamiltonian:
        return 'A (the groups, no switched pairs)'
    return 'D (diagonal)'


#: QPNumerics.curve_core omitted: decided from outside_scissor at construction
#: (OUTSIDE_CURVE_CORE_HA with the curve, None with the tiers).
CURVE_CORE_UNSET = 'unset'


@dataclass(frozen=True)
class QPNumerics:
    """Which quasiparticle energies are solved explicitly and how the rest
    are shifted, with ONE tolerance below which two orbitals are one
    degenerate block, for the window and the set's shared corrections alike.

    The defaults are the scheme A_sw, for every caller alike: the pole
    model's residues ('sop'), the near-degenerate groups solved as one
    quasiparticle Hamiltonian each (`hamiltonian`), and the switched pairs
    between them (`switch` QP_SWITCH). The diagonal scheme D (QP_SCHEME_D)
    runs only where it is named; the groups alone are `switch` None. A
    residue route that cannot carry a part of A_sw is refused until that
    part is named off: 'explicit' and 'laplace' with `switch`, the
    continuation with `hamiltonian`.

    window: the explicitly solved set -- 'admitted' (the pole condition
        resolved on the chain's reference spectrum, `QPStates()`), 'all', or
        the orbital indices a `QPStates` declaration resolved to; a
        half-width around the gap (the retired frontier set) is refused;
        select:
        QPStates('adaptive') to select the set out of those candidates at
        the first forward.
    residue_route: how the real-axis residues of Sigma^c are taken
        ('explicit', 'laplace', 'sop', or 'none' where there are none), or
        'pade' (CONTINUATION_ROUTE): the set's energies by the analytic
        continuation of Sigma^c(i.omega), with no residues and no adjoint.
    scissor: 'calibrate' freezes a shift for each set member the pole model
        does not admit, from its root at the reference geometry; None keeps
        those on the fallback route.
    outside_scissor: the shape of the frozen shift beyond the set
        (OUTSIDE_SCISSOR_MODES).
    beyond_reach: where a member the pole model does not admit at a fresh
        reference goes (QP_BEYOND_REACH_MODES): 'explicit' stays in the set
        on the explicit residues (or a calibrated shift, `scissor`);
        'outside' leaves the set for the frozen scissor beyond it, warned
        about and flagged, so nothing of the set is solved on the real axis.
    curve_core: an orbital energy (Ha), or None: with outside_scissor
        'curve', an orbital below it is a core level and no knot of the
        outside curve (a core level from a continuation route is not
        reliable data); it still carries the curve. Omitted, it is
        OUTSIDE_CURVE_CORE_HA with the curve and None with the tiers, decided
        here once from outside_scissor. None (or 'none') keeps every probe a
        knot; a record that names none reads None (`record_compat`). Pass it
        with outside_scissor when replacing that: a replace keeps the value
        decided for the old scissor.
    hamiltonian: solve the set's near-degenerate groups as one
        quasiparticle Hamiltonian each.
    offdiagonal: None, True (the window QP_OFFDIAGONAL_CUT, 20 eV), or an
        energy (Ha): couple every two orbitals on one side of the gap with
        |eps - mu| below it (mu mid-gap) by the off-diagonal elements of
        Sigma^c, broadened by `offdiagonal_eta` (Ha), each taken at the
        orbital's own root (its group's Hamiltonian in a group) or, outside
        the explicit set, at its scissored energy; the diagonal is
        unchanged. Residues 'sop' only: an orbital the pole model does not
        carry gets poles fitted to its own diagonal contraction for its
        off-diagonal elements, which hold within the cut and not beyond it;
        the orbitals the window leaves out, and fitted ones past the cut,
        are warned about ('qp_offdiagonal_window_cut').
    switch: None, or (Delta1, Delta2) in Ha (QP_SWITCH): with the
        quasiparticle Hamiltonian, every two units on one side of the gap (a
        group, or a lone orbital on the pole model) take the off-diagonal
        elements of `offdiagonal` scaled by s(Delta) of their quasiparticle
        gap, 1 below Delta1 and 0 above Delta2 (`qp_switch`); each orbital
        keeps its root (or its group's Hamiltonian) on the diagonal, and a
        pair with s > 0 is matched as one unit along a walk. Residues 'sop'
        only, not with `offdiagonal`.
    degeneracy_tol: orbitals closer than this are one block, of the frontier
        set and of the explicit set, where a block whose own corrections
        agree within the bar QP_BLOCK_CORRECTION_TOL shares one correction.
    n_poles, sop_stride: the pole model's poles and the column stride of
        their fit.
    sop_refit_z_min: at the reference, an orbital on the pole model whose
        freshly fitted poles give no root of pole strength above this keeps
        the log-spaced start poles instead, warned about and flagged
        'sop_qp_root_refit'.

    The quasiparticle problem of `calc_qp_energy` on a window, on every route
    (both 'none' is the route's own diagonal equation):
    f_ov: 'none' (the route's own orbitals and energies, Sigma_x - v_xc
        relative to G0) or 'rotated' (the energies e and orbitals C that
        diagonalize F[gamma] = h + J - K/2 of the mean field's density in
        its occupied and its virtual block; the static operator relative to
        G0 is their occupied-virtual block f_ov, and the density gains the
        singles term f_ia / (e_i - e_a)) (FOV_MODES).
    static_update: the density D of the static part F[D] of the Dyson
        equation F[D] + Sigma_c(w), solved on the window of F[D]'s
        eigenvectors (STATIC_UPDATES): 'none' (the reference's own),
        'dlin' (plus the linearized density -(G0 Sigma_c G0)(beta^-)) or
        'dyson' (D1 = -G1(beta^-), G1 the Dyson G of the reference's F and
        Sigma_c solved once on the imaginary axis).
    matrix_levels, matrix_valence: the window of the matrix equation, the
        eigenvectors of diag(e) + static, matrix_levels on either side of the
        gap, occupied ones only within matrix_valence (Ha) of the mid-gap.
    """
    window: object = 'admitted'
    select: Optional[object] = None
    residue_route: str = 'sop'
    scissor: Optional[str] = None
    outside_scissor: str = 'tiers'
    beyond_reach: str = 'explicit'
    curve_core: Optional[float] = CURVE_CORE_UNSET
    hamiltonian: bool = True
    offdiagonal: Optional[float] = None
    offdiagonal_eta: float = QP_OFFDIAGONAL_ETA
    switch: Optional[Tuple[float, float]] = QP_SWITCH
    degeneracy_tol: float = QP_DEGENERACY_TOL
    n_poles: int = SOP_N_POLES
    sop_stride: Optional[int] = None
    sop_refit_z_min: float = SOP_QP_REFIT_Z_MIN
    f_ov: str = 'none'
    static_update: str = 'none'
    matrix_levels: int = FOV_WINDOW_LEVELS
    matrix_valence: float = FOV_VALENCE_WINDOW_HA

    def __post_init__(self):
        window = self.window
        if isinstance(window, str):
            if window not in QP_WINDOWS:
                raise ValueError(f'qp window={window!r} not in {QP_WINDOWS}, '
                                 f'and not a sequence of orbital indices')
        elif not (isinstance(window, (list, tuple, range))
                  or getattr(window, 'ndim', None) == 1):
            raise ValueError(
                f'qp window={window!r}: a half-width around the gap is the '
                f"retired frontier set. The window is 'admitted' (the pole "
                f"condition at the reference, the default), 'all', or the "
                f'orbital indices of an explicit set')
        if not 0.0 <= self.sop_refit_z_min < 1.0:
            raise ValueError(
                f'qp sop_refit_z_min={self.sop_refit_z_min!r}: a pole strength '
                f'bound in [0, 1)')
        object.__setattr__(self, 'f_ov', require_choice(self.f_ov, FOV_MODES, 'qp f_ov'))
        object.__setattr__(self, 'static_update', require_choice(
            self.static_update, STATIC_UPDATES, 'qp static_update'))
        if not (isinstance(self.matrix_levels, Integral) and self.matrix_levels > 0):
            raise ValueError(f'qp matrix_levels={self.matrix_levels!r}: a '
                             f'positive number of levels')
        if not float(self.matrix_valence) > 0.0:
            raise ValueError(f'qp matrix_valence={self.matrix_valence!r}: an '
                             f'energy (Ha) above zero')
        object.__setattr__(self, 'matrix_valence', float(self.matrix_valence))
        if self.residue_route == 'auto':
            raise ValueError(
                "residue_route='auto' decides the residue backend per state at "
                'every geometry, so a walk could change it: name one '
                "('explicit', 'laplace' or 'sop')")
        if self.scissor not in (None, 'calibrate'):
            raise ValueError(
                f"scissor={self.scissor!r}: 'calibrate' or None. A fixed shift "
                'for the states the pole model excludes is refused: it costs '
                'up to 7.5 meV and 3e-4 Ha/Bohr where the calibrated one costs '
                'nothing')
        if self.outside_scissor not in OUTSIDE_SCISSOR_MODES:
            raise ValueError(f'outside_scissor={self.outside_scissor!r} not '
                             f'in {OUTSIDE_SCISSOR_MODES}')
        if self.beyond_reach not in QP_BEYOND_REACH_MODES:
            raise ValueError(f'qp beyond_reach={self.beyond_reach!r} not in '
                             f'{QP_BEYOND_REACH_MODES}')
        if self.select is not None and getattr(
                self.select, 'kind', None) != 'adaptive':
            raise ValueError(f"select is a QPStates(kind='adaptive'), not "
                             f'{self.select!r}')
        object.__setattr__(self, 'hamiltonian', bool(self.hamiltonian))
        if self.offdiagonal is False:
            object.__setattr__(self, 'offdiagonal', None)
        elif self.offdiagonal is True:
            object.__setattr__(self, 'offdiagonal', QP_OFFDIAGONAL_CUT)
        if self.offdiagonal is not None:
            if not float(self.offdiagonal) > 0.0:
                raise ValueError(f'qp offdiagonal is an energy window (Ha) '
                                 f'above zero, True (the 20 eV cut), or '
                                 f'None; got '
                                 f'{self.offdiagonal!r}')
            object.__setattr__(self, 'offdiagonal', float(self.offdiagonal))
        if isinstance(self.curve_core, str):
            if self.curve_core == CURVE_CORE_UNSET:
                core = (OUTSIDE_CURVE_CORE_HA if self.outside_scissor == 'curve'
                        else None)
            elif self.curve_core.lower() == 'none':
                core = None
            else:
                raise ValueError(f"qp curve_core is an orbital energy (Ha) "
                                 f"below zero, or None ('none'); got "
                                 f"{self.curve_core!r}")
            object.__setattr__(self, 'curve_core', core)
        if self.curve_core is not None:
            if not float(self.curve_core) < 0.0:
                raise ValueError(f'qp curve_core is an orbital energy (Ha) '
                                 f'below zero, or None; got '
                                 f'{self.curve_core!r}')
            object.__setattr__(self, 'curve_core', float(self.curve_core))
        if not float(self.offdiagonal_eta) > 0.0:
            raise ValueError(f'qp offdiagonal_eta is a broadening (Ha) above '
                             f'zero; got {self.offdiagonal_eta!r}')
        object.__setattr__(self, 'offdiagonal_eta', float(self.offdiagonal_eta))
        if self.switch is not None:
            d = tuple(float(x) for x in self.switch)
            if len(d) != 2 or not 0.0 < d[0] < d[1]:
                raise ValueError(f'qp switch is (Delta1, Delta2) in Ha with '
                                 f'0 < Delta1 < Delta2, or None; got '
                                 f'{self.switch!r}')
            object.__setattr__(self, 'switch', d)


@dataclass(frozen=True)
class QuadratureNumerics:
    """The grids: the self-energy's tau points (ntau_gw), the static W's
    (ntau_w, None for the minimax count of the gap), the contour's
    frequencies (nfreq_cd, None for the size the set needs, a floor when
    given), how far below the gap the tau axis is fitted, and the dRPA
    ground state's tau and frequency counts: None derives them from the
    excited state's; a value of their own comes only through `derive`.
    The space-time self-energy (`solve_qp_energy_space_time`)
    reads its own: `ntau_st` tau points and `nfreq_st` chi0 frequencies
    ('auto': sized from the spectrum), `npade` Pade points on the
    Gauss-Legendre grid of scale `w0_gl`; every 'auto' tau grid -- the
    self-energy's, the static W's (`ntau_w` None, `isdf_bse_factors`) -- is
    sized at the one minimax target `tau_target`."""
    ntau_gw: int = CD_NTAU
    ntau_w: Optional[int] = None
    nfreq_cd: Optional[int] = None
    e_min_below_gap: Optional[float] = None
    ntau_rpa: Optional[int] = None
    nfreq_rpa: Optional[int] = None
    tau_target: float = DEFAULT_TAU_TARGET
    ntau_st: object = 'auto'
    nfreq_st: object = 'auto'
    npade: int = DEFAULT_NPADE
    w0_gl: float = GL_FREQUENCY_SCALE


@dataclass(frozen=True)
class BSENumerics:
    """The Casida eigensolver (BSE_SOLVERS), its roots and residual, the
    Davidson's cycle cap, guess count per root and preconditioner, the
    (A - B) probe, the root's adjoint and how the state is followed. The
    Davidson's entry points (`solve_casida_davidson`, `solve_bse_isdf`,
    `solve_bse_df`, `solve_bse`) and the chain read the solver settings from
    here, so a stand-alone solve and the chain's converge to one residual.

    probe: the gradient chains' (A - B) probe (`excited_state`, the surface
        factory, the ISDF-vs-DF check). After every full-BSE matrix-free solve
        of a chain, True converges min eig(A - B) by the symmetric Davidson
        from 1/d and refuses the step (`UnstableReference`) when it is not
        positive; 'sign' only proves its sign, from the roots' span first,
        which cannot see a minimum in a pair irrep no root reaches; False
        skips it, only where asked for by name. The stand-alone drivers
        (`solve_bse`, `solve_bse_isdf`, `solve_bse_df`) do not read it: they
        probe only when called with `probe=True` or `'sign'`, since on a large
        DF run the probe can cost more than the solve. The dense solver
        refuses an indefinite (A - B) by its Cholesky whatever this says, and
        the Tamm-Dancoff kernel is not probed.
    adjoint: how the root's adjoint is formed (BSE_ADJOINTS); track: None
        follows the state's index, a mode of ROOT_FOLLOWING its Casida
        vector.
    """
    solver: str = 'auto'
    nroots: Optional[int] = BSE_DAVIDSON_NROOTS
    conv_tol: float = BSE_DAVIDSON_CONV_TOL
    max_cycle: int = BSE_FORCE_MAX_CYCLE
    guess_factor: int = DAVIDSON_GUESS_FACTOR
    preconditioner: str = DAVIDSON_PRECONDITIONER
    probe: object = True
    adjoint: str = 'explicit'
    track: Optional[str] = None

    def __post_init__(self):
        if self.solver not in BSE_SOLVERS:
            raise ValueError(f'solver={self.solver!r} not in {BSE_SOLVERS}')
        if self.adjoint not in BSE_ADJOINTS:
            raise ValueError(f'adjoint={self.adjoint!r} not in '
                             f'{BSE_ADJOINTS}')
        if self.track is not None and self.track not in ROOT_FOLLOWING:
            raise ValueError(f'track={self.track!r} not in {ROOT_FOLLOWING}')
        if self.preconditioner not in DAVIDSON_PRECONDITIONERS:
            raise ValueError(f'preconditioner={self.preconditioner!r} not in '
                             f'{DAVIDSON_PRECONDITIONERS}')


#: SolventNumerics.loop_density: the density a loop's excited state builds
#: its charges on.
LOOP_DENSITIES = ('relaxed', 'unrelaxed')


@dataclass(frozen=True)
class SolventNumerics:
    """How a continuum is computed: the cavity's scale and discretization,
    the reaction field's set, and whether the correlation energy folds it.
    None takes the environment's own. The continuum's PHYSICS (model, eps)
    is the environment's and is hashed through it. The self-consistent
    solvation loop (`src.environments.solvation_loop.equilibrate`) stops when the
    largest change of an induced charge is below loop_tol_q (e) and the
    change of G below loop_tol_energy (Ha), within loop_max_cycle cycles.
    loop_force_fraction: a walk's loop (`src.gradients.solvated_surface`)
    stops instead at the first cycle whose estimated force error is at most
    this fraction of the walk's current gradient; None runs every loop to
    its tolerances. loop_multi_start: a state's equilibrium loop runs from
    every start its caller has (the default charges and another state's
    converged ones, `solvation_loop.equilibrate_starts`) and keeps the lowest
    converged G; converged loops whose G spread more than loop_start_spread
    (Ha) are warned about and flagged. loop_density: the density an excited
    state's loop builds its charges on, 'relaxed' (dOmega/dh, the default) or
    'unrelaxed' (the Casida amplitude density, no orbital relaxation and so
    none through the quasiparticle equation); G is then not stationary in the
    charges, so 'unrelaxed' serves energy-only loops (a vertical's) and is
    refused by name for a loop whose force or charges seed a walk
    (`solvation_loop.equilibrate`, `GWBSEState.force`)."""
    cavity_scale: Optional[float] = None
    discretization: Optional[object] = None
    reaction_field: Optional[object] = None
    fold: bool = False
    loop_tol_q: float = SOLVATION_LOOP_TOL_Q
    loop_tol_energy: float = SOLVATION_LOOP_TOL_ENERGY
    loop_max_cycle: int = SOLVATION_LOOP_MAX_CYCLE
    loop_force_fraction: Optional[float] = None
    loop_multi_start: bool = False
    loop_start_spread: float = LOOP_START_SPREAD
    loop_density: str = 'relaxed'

    def __post_init__(self):
        if self.loop_density not in LOOP_DENSITIES:
            raise ValueError(f'loop_density={self.loop_density!r}: one of '
                             f'{LOOP_DENSITIES}')
        f = self.loop_force_fraction
        if f is not None and not 0.0 < f < 1.0:
            raise ValueError(f'loop_force_fraction={f}: a fraction of the gradient '
                             'in (0, 1), or None')
        if not self.loop_start_spread > 0.0:
            raise ValueError(f'loop_start_spread={self.loop_start_spread}: a positive '
                             'energy (Ha)')


@dataclass(frozen=True)
class WalkNumerics:
    """The geometry optimizer and the finite-difference steps; ground_*:
    the step cap and first trust radius of a mean-field ground state's own
    relaxation (`optimize.relax_ground_state`)."""
    max_cycle: int = WALK_MAX_CYCLE
    trust: float = WALK_TRUST_BOHR
    trust_max: float = WALK_TRUST_MAX_BOHR
    trust_min: float = WALK_TRUST_MIN_BOHR
    fd_step: float = NUCLEAR_FD_STEP
    ground_max_cycle: int = WALK_GROUND_MAX_CYCLE
    ground_trust: float = WALK_GROUND_TRUST_BOHR


@dataclass(frozen=True)
class LayoutNumerics:
    """Memory, tiling and devices: the working-set cap of the tiled
    intermediates, the row fit's tile edge, the factors cut over ranks, the
    ISDF-K Z mode and row block, the working set of the fit's blocked loops
    (`fit_gb`, ISDF_TILE_GB where None; its block edge moves the fit's last
    bits), the device of the folded operators' doubles and the static
    second-order kernel (`device`, 'cpu' or 'gpu'), the device of a dense
    symmetric eigensolve (`eigh_device`: 'auto' takes a visible GPU at or above
    `eigh_distribute_min`, 'cpu' never, 'gpu' always), and the dimension at or
    above which that eigensolve leaves the local LAPACK (`eigh_distribute_min`:
    ELPA over the ranks, or the GPU under 'auto'), and the dimension at or
    above which the eigensolves a distributed run shares among all its ranks
    (the auxiliary metric's factor, the ISDF metric root's decomposition, the
    SCF's generalized eigenproblem) go through ELPA (`shared_eigensolve_min`;
    None, the default, keeps them all serial). Recorded, and NOT in the
    identity: the bitwise gates fix them explicitly. sliced None takes a given
    factorization's, else the whole factors on every rank."""
    tile_gb: Optional[float] = None
    fit_block: Optional[int] = None
    fit_gb: Optional[float] = None
    sliced: Optional[bool] = None
    z_mode: Optional[str] = None
    block: Optional[int] = None
    device: str = 'cpu'
    eigh_device: str = 'auto'
    eigh_distribute_min: int = EIGH_DISTRIBUTE_MIN_DIM
    shared_eigensolve_min: Optional[int] = SHARED_EIGENSOLVE_MIN_DIM


@dataclass(frozen=True)
class EvGWNumerics:
    """The eigenvalue-self-consistent loop (`GW.evGW.evgw_eigenvalues`).

    tol: convergence on max |delta eps| over the tested orbitals, Hartree;
    max_cycle: cycles before the last iterate is returned, warned and
    flagged; diis_size: DIIS subspace, 0 for linear mixing by `damping`
    (eps <- (1 - d) eps_new + d eps_old); diis_start: the cycle DIIS starts on.
    """
    tol: float = EVGW_TOL
    max_cycle: int = EVGW_MAX_CYCLE
    diis_size: int = EVGW_DIIS_SIZE
    diis_start: int = EVGW_DIIS_START
    damping: float = EVGW_DAMPING


@dataclass(frozen=True)
class QsGWNumerics:
    """The quasiparticle-self-consistent loop (`GW.qsGW.qsgw_eigenvalues`).

    tol: HOMO/LUMO movement, Hartree; dm_tol: density change ||D' - D||_F /
    nmo; max_cycle; diis_size; mixing_lambda: the new Hamiltonian's weight in
    linear mixing; flow: the SRG flow parameter s, Hartree^-2; block_elems:
    the static self-energy builder's buffer size, in doubles; eta: the
    broadening of its denominators, Hartree.
    """
    tol: float = EVGW_TOL
    max_cycle: int = EVGW_MAX_CYCLE
    dm_tol: float = QSGW_DM_TOL
    diis_size: int = QSGW_DIIS_SIZE
    mixing_lambda: float = QSGW_MIXING_LAMBDA
    flow: float = QSGW_SRG_FLOW
    block_elems: int = QSGW_BLOCK_ELEMS
    eta: float = DEFAULT_BROADENING_ETA


@dataclass(frozen=True)
class ImagFreqNumerics:
    """The O(N^4) imaginary-frequency GW route (`GW.imaginary_axis`): nfreq
    points of its W(i omega) quadrature."""
    nfreq: int = IMAGFREQ_NFREQ


@dataclass(frozen=True)
class GWDensityNumerics:
    """The outer imaginary-frequency integral of the GW density matrix
    (`GW.density_matrix`): nfreq points of its quadrature on omega >= 0; grid,
    'minimax' (the default; a tabulated size, fitted to [gap/2, span] of the
    particle-hole window) or 'gauss_legendre' (scaled to the gap, any size);
    w0_gl, the Gauss-Legendre energy scale, Hartree, None for half the gap
    (Gauss-Legendre only: a minimax grid has no free scale).

    Refused when built, whichever mode later reads it: a grid outside
    IMAGINARY_FREQUENCY_GRIDS, a non-positive nfreq, a minimax size with no table, a
    non-positive w0_gl, and a w0_gl with grid='minimax'."""
    nfreq: int = GW_DENSITY_NFREQ
    grid: str = GW_DENSITY_GRID
    w0_gl: Optional[float] = None

    def __post_init__(self):
        if self.grid not in IMAGINARY_FREQUENCY_GRIDS:
            raise ValueError(f'grid={self.grid!r} not in {IMAGINARY_FREQUENCY_GRIDS}')
        if isinstance(self.nfreq, bool) or not isinstance(self.nfreq, Integral) \
                or self.nfreq <= 0:
            raise ValueError(f'nfreq={self.nfreq!r}: a positive number of points')
        if self.grid == 'minimax' and self.nfreq not in minimax_supported_sizes():
            raise ValueError(f'nfreq={self.nfreq} has no tabulated minimax grid; '
                             f'supported sizes: {minimax_supported_sizes()}')
        if self.w0_gl is not None:
            if self.grid == 'minimax':
                raise ValueError(f"w0_gl={self.w0_gl!r} is the Gauss-Legendre scale; a "
                                 "minimax grid is fitted to the particle-hole "
                                 "window and has none (grid='minimax')")
            if not self.w0_gl > 0:
                raise ValueError(f'w0_gl={self.w0_gl!r}: a positive energy, Hartree')


@dataclass(frozen=True)
class DownfoldingNumerics:
    """The static environment self-energy of the RPA downfolding
    (`EffectiveHamiltonian.Downfolding.methods.rpa.environment_self_energy`):
    srg_s, the SRG flow parameter s of sigma='srg', Hartree^-2, None for
    s = inf (Eq. 42, no damping); pole_margin, how close, in units of
    1/sqrt(2 s), an active orbital energy may come to the edge of the
    pole-free window before an undamped form warns, sigma='averaged' and 'srg'
    at srg_s = None (s = DOWNFOLDING_SRG_S when srg_s is None);
    continuation_margin, Hartree, the least such distance on the numerical
    routes (imagfrequency, space-time), where both forms are continued from
    the imaginary axis and warn within max(pole_margin/sqrt(2 s),
    continuation_margin). The margins decide the warning alone
    (SigmaNearPoleWarning); Sigma_bar is computed either way.

    Refused when built: srg_s that is not a finite positive number or None,
    and a negative pole_margin or continuation_margin."""
    srg_s: Optional[float] = DOWNFOLDING_SRG_S
    pole_margin: float = DOWNFOLDING_POLE_MARGIN
    continuation_margin: float = DOWNFOLDING_CONTINUATION_MARGIN

    def __post_init__(self):
        if self.srg_s is not None and not (math.isfinite(self.srg_s)
                                           and self.srg_s > 0):
            raise ValueError(f'srg_s={self.srg_s!r}: a finite positive flow '
                             'parameter, Hartree^-2, or None for s = inf')
        if not self.pole_margin >= 0:
            raise ValueError(f'pole_margin={self.pole_margin!r}: a '
                             'non-negative multiple of 1/sqrt(2 s)')
        if not self.continuation_margin >= 0:
            raise ValueError(f'continuation_margin='
                             f'{self.continuation_margin!r}: a non-negative '
                             'distance, Hartree')


@dataclass(frozen=True)
class ADCNumerics:
    """The excitation-energy ADC solve of a state model
    (`gradients.adc.ee_state_model.ADC2State`, `eeADC.solve.solve_ee_adc`):
    conv_tol, its eigenvalue tolerance, Hartree; residual_tol, the roots'
    residual, None for the bar of their energies alone (sqrt(conv_tol
    EE_FOLD_RESIDUAL_GAP), at least conv_tol: a root's error goes as its
    residual squared), set where a density is read off the roots
    (`Numerics.solved_for_the_loop`); dense_limit, the singles size below which
    the fold is solved densely (None: EE_FOLD_DENSE_LIMIT). Its RI tiles are
    `layout.tile_gb` (None: EE_RI_TILE_GB)."""
    conv_tol: float = EE_ADC_CONV_TOL
    residual_tol: Optional[float] = None
    dense_limit: Optional[int] = None


@dataclass(frozen=True)
class UCCNumerics:
    """The unitary coupled-cluster self-energy (`SingleReference.CC.ucc`):
    conv_tol, the projective ground state's max |residual|, Hartree, reached
    by quasi-Newton steps with a DIIS space of diis_space vectors within
    max_cycle iterations; root_residual_tol, a cation root's residual norm,
    and root_eig_tol, its eigenvalue change, Hartree, within root_max_cycle
    Davidson iterations on at most root_max_subspace trial vectors;
    dense_limit, the largest M_s sector of the cation space diagonalized
    densely instead (0: always Davidson). IP-UCC2 reads conv_tol and
    max_cycle for its singles (orbital-rotation) condition and root_eig_tol
    and root_max_cycle for its secant root search. The Dyson form reads the
    root fields for its Davidson and lowdin_floor, the smallest eigenvalue
    of its satellite metric 1 - S^T S used (a smaller one is raised to it
    and flagged), and refuses a system whose dense orbital-satellite rows
    would hold more than dyson_row_limit elements. The folded self-energy
    runs at most fold_max_steps Lanczos blocks and stops when its roots of
    weight above fold_weight_min move less than fold_root_tol and H_eff(i nu)
    less than fold_sigma_tol, Hartree."""
    conv_tol: float = UCC_CONV_TOL
    max_cycle: int = UCC_MAX_CYCLE
    diis_space: int = UCC_DIIS_SPACE
    root_residual_tol: float = UCC_ROOT_RESIDUAL_TOL
    root_eig_tol: float = UCC_ROOT_EIG_TOL
    root_max_cycle: int = UCC_ROOT_MAX_CYCLE
    root_max_subspace: int = UCC_ROOT_MAX_SUBSPACE
    dense_limit: int = UCC_DENSE_LIMIT
    lowdin_floor: float = UCC_LOWDIN_FLOOR
    dyson_row_limit: int = UCC_DYSON_ROW_LIMIT
    fold_max_steps: int = UCC_FOLD_MAX_STEPS
    fold_root_tol: float = UCC_FOLD_ROOT_TOL
    fold_sigma_tol: float = UCC_FOLD_SIGMA_TOL
    fold_weight_min: float = UCC_FOLD_WEIGHT_MIN

    def __post_init__(self):
        for name in ('conv_tol', 'root_residual_tol', 'root_eig_tol', 'fold_root_tol', 'fold_sigma_tol'):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive tolerance, Hartree')
        for name in ('max_cycle', 'diis_space', 'root_max_cycle', 'root_max_subspace', 'fold_max_steps',
                     'dyson_row_limit'):
            value = getattr(self, name)
            if not (isinstance(value, Integral) and not isinstance(value, bool) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive count')
        if not (isinstance(self.dense_limit, Integral) and not isinstance(self.dense_limit, bool)
                and self.dense_limit >= 0):
            raise ValueError(f'dense_limit={self.dense_limit!r}: a count, 0 or more')
        for name in ('lowdin_floor', 'fold_weight_min'):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and 0.0 < value < 1.0):
                raise ValueError(f'{name}={value!r}: a fraction between 0 and 1')


@dataclass(frozen=True)
class PropertiesNumerics:
    """The spin-orbit operator of the properties pass
    (`properties.spin_orbit`): soc_two_electron, its two-electron term, one
    of SOC_TWO_ELECTRON_TERMS ('ri-somf' the mean field fitted in
    soc_auxbasis, 'somf' the exact integral pass it approximates, 'amfi'
    one-centre blocks); soc_auxbasis, the fitting basis by name, None for the
    JK-fitting basis of the orbital basis (`jkfit_auxbasis`), named for
    'ri-somf' alone; soc_one_electron, its one-electron operator, one of
    SOC_ONE_ELECTRON_TERMS ('x2c' the exact two-component operator,
    'breit-pauli' its leading term). The fit's tiles are `layout.tile_gb`
    (None: SOMF_RI_TILE_GB). The section chooses how a property is evaluated, not
    the surface: it is recorded and not hashed (`IDENTITY_FIELDS`), and each
    record that holds a spin-orbit table names its term.

    soc_operator_step, soc_operator_step_x2c: the Bohr steps of the
    operator's Richardson difference inside a spin-orbit element's complete
    derivative (`spin_orbit.richardson_operator_derivative`): the
    two-electron, Breit-Pauli and Koseki terms on the first, the X2C
    one-electron term on the second (constants SOC_OPERATOR_RICHARDSON_STEP*,
    where their floors were measured). Fixed numerics, not a choice of the
    run: another step is taken only where it is named here."""
    soc_two_electron: str = 'ri-somf'
    soc_auxbasis: Optional[str] = None
    soc_one_electron: str = 'x2c'
    soc_operator_step: float = SOC_OPERATOR_RICHARDSON_STEP
    soc_operator_step_x2c: float = SOC_OPERATOR_RICHARDSON_STEP_X2C

    def __post_init__(self):
        for name in ('soc_operator_step', 'soc_operator_step_x2c'):
            h = getattr(self, name)
            if not (isinstance(h, (int, float)) and math.isfinite(h) and 0.0 < h < 0.5):
                raise ValueError(f'{name}={h!r}: a Bohr step in (0, 0.5)')
        if self.soc_one_electron not in SOC_ONE_ELECTRON_TERMS:
            raise ValueError(f'soc_one_electron={self.soc_one_electron!r}: '
                             f'one of {SOC_ONE_ELECTRON_TERMS}')
        if self.soc_two_electron not in SOC_TWO_ELECTRON_TERMS:
            raise ValueError(f'soc_two_electron={self.soc_two_electron!r}: '
                             f'one of {SOC_TWO_ELECTRON_TERMS}')
        if self.soc_auxbasis is not None and self.soc_two_electron != 'ri-somf':
            raise ValueError(
                f'soc_two_electron={self.soc_two_electron!r} with '
                f'soc_auxbasis={self.soc_auxbasis!r}: the fitting basis is '
                "named for 'ri-somf' alone")


#: The sections of `Numerics`, by field name.
SECTIONS = {'isdf': IsdfNumerics, 'scf': ScfNumerics, 'span': SpanNumerics,
            'qp': QPNumerics, 'quadrature': QuadratureNumerics,
            'bse': BSENumerics, 'solvent': SolventNumerics,
            'walk': WalkNumerics, 'layout': LayoutNumerics,
            'evgw': EvGWNumerics, 'qsgw': QsGWNumerics,
            'imagfreq': ImagFreqNumerics,
            'gwdensity': GWDensityNumerics, 'adc': ADCNumerics,
            'properties': PropertiesNumerics,
            'downfolding': DownfoldingNumerics, 'ucc': UCCNumerics}

#: The chain's flat setting names (the keywords a `SurfaceSpec` row and the
#: chain's attributes use) and the field of `Numerics` each one is.
FLAT_FIELDS = {
    'basis': 'isdf.basis', 'auxbasis': 'isdf.auxbasis',
    'counts': 'isdf.counts', 'n_start': 'isdf.n_start',
    'radii': 'isdf.radii', 'fit': 'isdf.fit',
    'test_set': 'isdf.test_set', 'pivot_points': 'isdf.pivot_points',
    'sliced': 'layout.sliced', 'fit_block': 'layout.fit_block',
    'tile_gb': 'layout.tile_gb',
    'ntau_gw': 'quadrature.ntau_gw', 'ntau_w': 'quadrature.ntau_w',
    'nfreq_cd': 'quadrature.nfreq_cd',
    'e_min_below_gap': 'quadrature.e_min_below_gap',
    'qp_window': 'qp.window', 'qp_select': 'qp.select',
    'residue_route': 'qp.residue_route', 'scissor': 'qp.scissor',
    'outside_scissor': 'qp.outside_scissor',
    'qp_beyond_reach': 'qp.beyond_reach',
    'qp_hamiltonian': 'qp.hamiltonian',
    'qp_offdiagonal': 'qp.offdiagonal',
    'qp_offdiagonal_eta': 'qp.offdiagonal_eta',
    'qp_switch': 'qp.switch',
    'degeneracy_tol': 'qp.degeneracy_tol', 'n_poles': 'qp.n_poles',
    'sop_stride': 'qp.sop_stride', 'sop_refit_z_min': 'qp.sop_refit_z_min',
    'solver': 'bse.solver', 'nroots': 'bse.nroots',
    'bse_conv_tol': 'bse.conv_tol', 'probe': 'bse.probe',
    'bse_adjoint': 'bse.adjoint', 'track': 'bse.track',
    'grid_accuracy': 'isdf.level', 'ntau_rpa': 'quadrature.ntau_rpa',
    'nfreq_rpa': 'quadrature.nfreq_rpa', 'fold': 'solvent.fold'}


class NumericsMismatch(ValueError):
    """Two products of different numerics met at a seam that combines them."""


def differing_fields(a, b):
    """['section.name', ...]: the choices, layout and provenance aside, in
    which two `Numerics` differ."""
    va, vb = a.values(), b.values()
    return [f'{section}.{name}' for section in IDENTITY_FIELDS
            for name in va[section] if va[section][name] != vb[section][name]]


def require_same_numerics(a, b, where):
    """Refuse two `Numerics` of different identity at `where`, naming the
    fields: two products of different numerics are two answers to two
    questions, and what combines them says neither."""
    if a.identity() != b.identity():
        raise NumericsMismatch(
            f'{where}: the two sides stand on different numerics '
            f'({", ".join(differing_fields(a, b))}); build both from one '
            'Numerics, or derive the other with a reason')


def require_same_identity(a, b, where):
    """Refuse two identity hashes that differ at `where`; a None is a
    product that carries none (a hand-built one) and is not refused."""
    if a is not None and b is not None and a != b:
        raise NumericsMismatch(
            f'{where}: the two products were computed on different numerics '
            f'(identity {a[:12]} against {b[:12]}); build both from one '
            'Numerics, or derive the other with a reason')


def require_same_section(a, b, section, where):
    """Refuse two `Numerics` whose `section` differs at `where`, naming the
    fields."""
    va, vb = a.values()[section], b.values()[section]
    differ = [f'{section}.{name}' for name in va if va[name] != vb[name]]
    if differ:
        raise NumericsMismatch(
            f'{where}: the two sides stand on different {section} numerics '
            f'({", ".join(differ)}); build both from one Numerics')


class Stamped(tuple):
    """A tuple result (a spectrum's (omega, X, Y)) that names the identity of
    the `Numerics` it was computed on, as `numerics_identity`."""

    def __new__(cls, values, numerics_identity):
        out = super().__new__(cls, values)
        out.numerics_identity = numerics_identity
        return out

    def __getnewargs__(self):
        return tuple(self), self.numerics_identity


#: Where a surface, a composed surface or a manifold holds its `Numerics`.
NUMERICS_HOLDERS = (None, 'chain', 'excited', 'ground')


def surface_numerics(surface):
    """The `Numerics` `surface` stands on (a chain, a composed surface -- both
    halves hold one object -- or a manifold); None for a surface that holds
    none (a dense one, a mean-field one)."""
    for name in NUMERICS_HOLDERS:
        part = surface if name is None else getattr(surface, name, None)
        held = getattr(part, '__dict__', {}).get('settings')
        if isinstance(held, Numerics):
            return held
    return None


def numerics_identity(surface):
    """The identity of `surface_numerics(surface)`; None where it holds none."""
    held = surface_numerics(surface)
    return None if held is None else held.identity()


def stamp_of(product):
    """The identity a product carries, None if it carries none."""
    if isinstance(product, dict):
        return product.get('numerics_identity')
    return getattr(product, 'numerics_identity', None)


def require_one_stamp(products, where):
    """Refuse products stamped with different identities at `where`."""
    held = [(p, stamp_of(p)) for p in products]
    stamps = [h for _, h in held if h is not None]
    for other in stamps[1:]:
        require_same_identity(stamps[0], other, where)


def rpa_quadrature(numerics, grid='gauss_legendre'):
    """(ntau, nfreq) of a dRPA correlation energy on `numerics`: its own
    counts where `derive` gave it some, else derived from the excited
    state's -- the static screening's tau count `ntau_w` (None:
    the minimax count of the gap, the same rule) and the energy integral's
    frequencies, the excited half having no frequency quadrature of that
    integrand: RPA_ENERGY_NFREQ on a Gauss-Legendre grid,
    RPA_ENERGY_NFREQ_MINIMAX on a minimax one (`grid='minimax'`), whose
    tables stop at 34."""
    q = numerics.quadrature
    if grid == 'minimax':
        nfreq = RPA_ENERGY_NFREQ_MINIMAX
    elif grid == 'gauss_legendre':
        nfreq = RPA_ENERGY_NFREQ
    else:
        raise ValueError(f"Unknown grid '{grid}'; choose 'minimax' or 'gauss_legendre'.")
    return (q.ntau_w if q.ntau_rpa is None else q.ntau_rpa,
            nfreq if q.nfreq_rpa is None else q.nfreq_rpa)


def numerics_or_default(numerics):
    """`numerics`, or every setting at its default where none is given."""
    return Numerics() if numerics is None else numerics


def required_numerics(numerics, where):
    """`numerics`, refused where None: `where` reads its settings off the
    run's one `Numerics`, and a solve on defaults the run did not declare
    would disagree with the identity it stamps."""
    if numerics is None:
        raise TypeError(f"{where} needs the run's Numerics; there are no "
                        f"defaults to fall back on")
    return numerics


#: The keywords of the ISDF forward (`space_time.separable_factors`, the BSE
#: and QP drivers built on it) and the `Numerics` field each one names.
ISDF_REQUEST_FIELDS = {k: FLAT_FIELDS[k] for k in (
    'auxbasis', 'radii', 'counts', 'n_start', 'grid_accuracy', 'fit', 'sliced',
    'fit_block')}

#: The same for the ISDF-K mean field (`isdf_jk.ISDFJK`, `isdf_jk.isdf_jk`).
ISDF_JK_REQUEST_FIELDS = {
    'auxbasis': 'scf.auxbasis', 'grid_accuracy': 'scf.grid_level',
    'j_route': 'scf.j_route', 'z_mode': 'layout.z_mode',
    'block': 'layout.block'}


def same_setting(a, b):
    """Whether two settings name one value: dicts key by key, arrays and
    sequences element by element."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_setting(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or hasattr(a, 'shape'):
        return (len(a) == len(b) if hasattr(b, '__len__') else False) and all(
            same_setting(x, y) for x, y in zip(a, b))
    return bool(a == b)


def requested(numerics, where, fields=ISDF_REQUEST_FIELDS, **given):
    """{keyword: value}: the settings a call stands on, one per keyword in
    `given`, each named by its field of `numerics` in `fields`.

    A keyword left None reads its field (None: every field at its default),
    so a Numerics passed alone keeps its grid; a keyword that names another
    value than a field `numerics` sets is refused, naming `where` -- one call
    cannot stand on two settings, and neither side may silently win.
    """
    held = numerics_or_default(numerics)
    out = {}
    for name, value in given.items():
        section, key = fields[name].split('.')
        field_value = getattr(getattr(held, section), key)
        if value is None:
            out[name] = field_value
            continue
        if field_value is not None and not same_setting(value, field_value):
            raise ValueError(
                f'{where}: {name}={value!r} and numerics.{section}.{key}='
                f'{field_value!r} name two settings; pass the Numerics alone, '
                f'or derive one with the value')
        out[name] = value
    return out


def numerics_of(choices):
    """The `Numerics` holding `choices`, a mapping of `FLAT_FIELDS` names to
    values, every other field at its default: what a driver that collected
    a row's keywords builds the chain's object from. A name that is no
    field is refused."""
    unknown = set(choices) - set(FLAT_FIELDS)
    if unknown:
        raise ValueError(f'no setting {sorted(unknown)} in Numerics')
    sections = {}
    for name, value in choices.items():
        section, key = FLAT_FIELDS[name].split('.')
        sections.setdefault(section, {})[key] = value
    return Numerics(**sections)


#: The sections the identity covers: all but `layout` and `properties`, which
#: are recorded and not hashed (how a calculation is laid out, and how a
#: property is evaluated on a surface, choose no surface).
IDENTITY_FIELDS = tuple(name for name in SECTIONS
                        if name not in ('layout', 'properties'))
# declarations that permit a calculation without changing any (the reason is
# at each field)
IDENTITY_EXCLUDED = (('isdf', 'runtime_radii'),)
def _plain(value):
    """A field's value as a record holds it: a section of fields as its dict."""
    return asdict(value) if is_dataclass(value) else value


@dataclass(frozen=True)
class Numerics:
    """Every numerical choice of one calculation (module docstring).

    parent, change, reason: where a derived object came from -- its parent's
    identity, the fields that changed ('section.name', old, new) and why --
    None on an object the driver built. A section given as a dict of its
    fields is built into its record here.
    """
    isdf: IsdfNumerics = field(default_factory=IsdfNumerics)
    scf: ScfNumerics = field(default_factory=ScfNumerics)
    span: SpanNumerics = field(default_factory=SpanNumerics)
    qp: QPNumerics = field(default_factory=QPNumerics)
    quadrature: QuadratureNumerics = field(default_factory=QuadratureNumerics)
    bse: BSENumerics = field(default_factory=BSENumerics)
    solvent: SolventNumerics = field(default_factory=SolventNumerics)
    walk: WalkNumerics = field(default_factory=WalkNumerics)
    layout: LayoutNumerics = field(default_factory=LayoutNumerics)
    evgw: EvGWNumerics = field(default_factory=EvGWNumerics)
    qsgw: QsGWNumerics = field(default_factory=QsGWNumerics)
    imagfreq: ImagFreqNumerics = field(default_factory=ImagFreqNumerics)
    gwdensity: GWDensityNumerics = field(default_factory=GWDensityNumerics)
    adc: ADCNumerics = field(default_factory=ADCNumerics)
    properties: PropertiesNumerics = field(default_factory=PropertiesNumerics)
    downfolding: DownfoldingNumerics = field(default_factory=DownfoldingNumerics)
    ucc: UCCNumerics = field(default_factory=UCCNumerics)
    parent: Optional[str] = None
    change: tuple = ()
    reason: Optional[str] = None

    def __post_init__(self):
        for name, cls in SECTIONS.items():
            if isinstance(getattr(self, name), dict):
                object.__setattr__(self, name, cls(**getattr(self, name)))
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f'{name} is a {cls.__name__}, not '
                                f'{type(getattr(self, name)).__name__}')

    def values(self):
        """{section: {name: value}}: the choices, without provenance."""
        return {name: asdict(getattr(self, name)) for name in SECTIONS}

    def to_record(self):
        """The choices and the provenance, for `from_record`."""
        return dict(self.values(), parent=self.parent,
                    change=[list(c) for c in self.change],
                    reason=self.reason)

    @classmethod
    def from_record(cls, record):
        """The object `to_record` wrote; an older record is read by the rules
        of `record_compat` (`numerics_sections_as_read`)."""
        sections = numerics_sections_as_read(record, SECTIONS)
        return cls(**{name: SECTIONS[name](**sections[name])
                      for name in SECTIONS},
                   parent=record.get('parent'),
                   change=tuple(tuple(c) for c in record.get('change', ())),
                   reason=record.get('reason'))

    def identity(self):
        """sha256 of the choices `IDENTITY_FIELDS` covers: two products of
        one calculation carry the same one, whatever object built it and
        however it was derived (the provenance is not a choice)."""
        values = self.values()
        for section, name in IDENTITY_EXCLUDED:
            values[section].pop(name)
        # a named grid without a test set is the AO-product fit, written so
        values['isdf']['test_set'] = self.isdf.test_set_named()
        for section, name, value in IDENTITY_OMITTED_AT:
            if values[section][name] == value:
                values[section][name] = None
        for section, name, value in IDENTITY_DROPPED_AT:
            if values[section][name] == value:
                values[section].pop(name)
        for section, name in IDENTITY_AT_DEFAULT_OMITTED:
            default = getattr(SECTIONS[section](), name)
            if is_dataclass(default):
                default = asdict(default)
            if values[section][name] == default:
                values[section].pop(name)
        for section, name, held in NUMERICS_RETIRED:
            values[section][name] = held
        return record_hash({name: values[name] for name in IDENTITY_FIELDS
                            if name not in NUMERICS_LATER_SECTIONS
                            or values[name] != asdict(SECTIONS[name]())})

    def solved_for_the_loop(self, solver):
        """This Numerics with the state solver a solvation loop drives --
        solver 'adc', the ADC roots (adc.residual_tol), or 'bse', the BSE roots
        (bse.conv_tol, a residual) -- converged to LOOP_SOLVER_TOL_FRACTION of
        the loop's charge tolerance where it is looser (derived, the reason
        written down); unchanged where it is already that tight. The charges
        answer the state's density, whose error is linear in the roots'
        residual. Only the named solver's section moves: a realization refuses
        a setting it does not read."""
        bar = LOOP_SOLVER_TOL_FRACTION * self.solvent.loop_tol_q
        if solver == 'adc':
            loose = self.adc.residual_tol is None or self.adc.residual_tol > bar
            change = {'adc': {'residual_tol': bar}}
        elif solver == 'bse':
            loose = self.bse.conv_tol > bar
            change = {'bse': {'conv_tol': bar}}
        else:
            raise ValueError(f"solver={solver!r}: the loop drives 'adc' or 'bse' roots")
        if not loose:
            return self
        return self.derive('the state solver a solvation loop drives converges below '
                           'its charge tolerance', **change)

    def derive(self, reason, **sections):
        """Other numerics for another task, written down: `sections` maps a
        section name to {field: value}; the child holds this object's
        identity, every changed (field, old, new) and `reason`. A field that
        is itself a section of fields (isdf.subspace) takes a dict of the
        fields that change, the rest kept, and is recorded as its dict. A
        change of nothing, or without a reason, is refused."""
        if not reason or not str(reason).strip():
            raise ValueError('derive needs a reason: other numerics are a '
                             'different calculation, and the record must say '
                             'why it was asked for')
        unknown = set(sections) - set(SECTIONS)
        if unknown:
            raise ValueError(f'no section {sorted(unknown)} in {list(SECTIONS)}')
        new, change = {}, []
        for name, updates in sections.items():
            current = getattr(self, name)
            bad = set(updates) - {f.name for f in fields(current)}
            if bad:
                raise ValueError(f'{name} has no field {sorted(bad)}')
            merged = {key: (replace(getattr(current, key), **value)
                            if is_dataclass(getattr(current, key))
                            and isinstance(value, dict) else value)
                      for key, value in updates.items()}
            new[name] = replace(current, **merged)
            change += [(f'{name}.{key}', _plain(getattr(current, key)), _plain(value))
                       for key, value in sorted(merged.items())
                       if _plain(getattr(current, key)) != _plain(value)]
        if not change:
            raise ValueError('derive changes nothing: use the object itself')
        return replace(self, **new, parent=self.identity(),
                       change=tuple(change), reason=str(reason))
