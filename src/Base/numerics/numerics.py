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
    cc3         the density-fitted EE-CC3 ground states and frozen natural virtuals
    scgw_vertex the vertex correction of self-consistent GW: solver, tolerances,
                truncations and the nested cycle
    pbc_scgw    self-consistent GW with k-points: temperature, tolerances, DIIS,
                the head fit and the search for the band edges
    pbc_dlin    one-shot GWGammaInf with k-points: the subspace of its BSE, the
                screened exchange on points and the quasiparticle roots

The excited-state chain and the composed surfaces hold one and read every
setting from it (`chain_settings.chain_setting`); the drivers build it
(`gradients.gwbse.surface_factory.excited_kwargs`). A section may be given as a dict of
its fields, `Numerics(bse={'solver': 'dense'})`, which the constructor turns
into the section's record.
"""
import math
import numbers
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from numbers import Integral
from typing import Optional, Tuple

from src.Base.numerics.constants import (BSE_ADJOINTS, BSE_DAVIDSON_CONV_TOL,
                                         BSE_DAVIDSON_NROOTS, BSE_FORCE_MAX_CYCLE,
                                         BSE_SOLVERS, CD_NTAU,
                                         DAVIDSON_GUESS_FACTOR,
                                         DEFAULT_BROADENING_ETA,
                                         CONTINUED_TAU_TARGET, DEFAULT_NPADE,
                                         DEFAULT_TAU_TARGET,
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
                                         HT_FD_STEP, NUCLEAR_FD_STEP,
                                         OUTSIDE_CURVE_CORE_HA,
                                         OUTSIDE_SCISSOR_MODES,
                                         QP_BEYOND_REACH_MODES,
                                         QP_DEGENERACY_TOL, QP_OFFDIAGONAL_CUT,
                                         QP_OFFDIAGONAL_ETA, QP_SWITCH,
                                         QP_KS_BLOCK_SWITCH,
                                         CONTINUATION_ROUTE, ZERO_FREQUENCY_ROUTES,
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
from src.Base.numerics.constants import (ISDF_TILE_GB, SCGW_BSE_SCREENING_MAX_CYCLE,
                                         SCGW_BSE_SCREENING_TOL, SCGW_VERTEX_CORRECTION_TOL,
                                         SCGW_VERTEX_DLR_EPS, SCGW_VERTEX_ENERGY_TOL,
                                         SCGW_VERTEX_EXCHANGE_TOL, SCGW_VERTEX_GMRES_TOL,
                                         SCGW_VERTEX_MAX_BUILDS, SCGW_VERTEX_QUAD_POINTS,
                                         SCGW_VERTEX_QUAD_RATIO, SCGW_VERTEX_RANK_TOL,
                                         SCGW_VERTEX_SOLVERS)
from src.Base.numerics.constants import (PBC_DLIN_CONVOLUTION_GB,
                                         PBC_DLIN_DEPENDENCE_MIN,
                                         PBC_DLIN_EXCHANGE_SPACING,
                                         PBC_DLIN_FIT_CUTOFF,
                                         PBC_DLIN_ROOT_STEPS,
                                         PBC_DLIN_ROOT_TOL,
                                         PBC_DLIN_SKETCH_OVERSAMPLE,
                                         PBC_DLIN_SKETCH_SEED,
                                         PBC_DLIN_SUBSPACE_SPACING,
                                         PBC_DLIN_SYMMETRY_BREAK_MAX,
                                         PBC_DLIN_TIME_POINTS)
from src.Base.numerics.constants import (IR_EPS, PBC_SCGW_BETA, PBC_SCGW_CORRECTION_TOL,
                                         PBC_SCGW_COUNT_TOL, PBC_SCGW_DENSITY_TOL,
                                         PBC_SCGW_DIIS_SIZE, PBC_SCGW_DIIS_START,
                                         PBC_SCGW_ENERGY_TOL, PBC_SCGW_HEAD_SHELLS,
                                         PBC_SCGW_LINDEP_TOL, PBC_SCGW_MAX_BUILDS,
                                         PBC_SCGW_MAX_CYCLE, PBC_SCGW_NPADE, PBC_SCGW_PEAK_ETA,
                                         PBC_SCGW_PEAK_MIN_WEIGHT, PBC_SCGW_PEAK_STEP,
                                         PBC_SCGW_PEAK_WINDOW, PBC_SCGW_VERTEX_SOLVER)
from src.Base.numerics.constants import (ISDF_AO_PRODUCTS, ISDF_GRID_PIVOTS_PER_ATOM,
                                         ISDF_PIVOT_FRACTION, ISDF_PIVOT_PARENT_FACTOR,
                                         ISDF_PIVOT_POINTS_PER_ATOM)
from src.Base.numerics.constants import EE_ADC_CONV_TOL, LOOP_SOLVER_TOL_FRACTION
from src.Base.numerics.constants import (RCCSDT_DEVICE_DIIS_SPACE, RCCSDT_DEVICE_ENERGY_TOL, RCCSDT_DEVICE_MAX_CYCLE,
                                         RCCSDT_DEVICE_NORMT_TOL, RCCSDT_DEVICE_T3_DTYPES, CCSDT_DEVICES)
from src.Base.numerics.constants import QP_MODE_A_RESUMED, QP_OFFDIAGONAL_AT
from src.Base.numerics.constants import (CC2_MULTIPLIER_TOL, CC2_ROOT_RESIDUAL, CC2_ROUTES, CC3_TRIPLES_MOMENTS,
                                         DF_CC_CONV_TOL, DF_CC_DIIS_SPACE, DF_CC_MAX_CYCLE, EE_CC3_RES_TOL,
                                         EE_CC3_SOLVER_HOST_GB, EE_CC3_T3_HOST_CACHE_GB, MLCC3_CUT_CCSD, MLCC3_CUT_T3)
from src.Base.numerics.constants import (UCC_CONV_TOL, UCC_DENSE_LIMIT, UCC_DIIS_SPACE, UCC_DYSON_ROW_LIMIT,
                                         UCC_FOLD_MAX_STEPS, UCC_FOLD_ROOT_TOL, UCC_FOLD_SIGMA_TOL,
                                         UCC_FOLD_WEIGHT_MIN, UCC_HARMONIC_GAP_PROBE_CYCLES,
                                         UCC_HARMONIC_GAP_PROBE_SEEDS, UCC_HARMONIC_KEEP_PER_ROOT,
                                         UCC_HARMONIC_SPACE_PER_ROOT, UCC_LOWDIN_FLOOR, UCC_MAX_CYCLE, UCC_ROOT_EIG_TOL,
                                         UCC_ROOT_MAX_CYCLE, UCC_ROOT_MAX_SUBSPACE, UCC_ROOT_RESIDUAL_TOL,
                                         UCC_SATELLITE_BUFFER, UCC_SATELLITE_DENSE_LIMIT, UCC_SATELLITE_EIG_TOL,
                                         UCC_SATELLITE_MAX_CYCLE,
                                         UCC_SATELLITE_MAX_SUBSPACE, UCC_SATELLITE_RESIDUAL_TOL,
                                         UCC_SATELLITE_START_EXTRA)
from src.Base.numerics.constants import (CC2_FOLDED_INNER_FRACTION, CC2_FORCE_OMEGA_MATCH, CC2_GMRES_RESTART,
                                         CC2_GROUND_TOL, CC2_MULTIPLIER_MAX_CYCLE, CC2_ROOT_MAX_STEPS,
                                         EE_CC3_CHECK_RES_TOL, EE_CC3_DEGENERACY_HA, EE_CC3_FOLD_ORDERS,
                                         EE_CC3_GROUND_START_TOL, EE_CC3_MAX_CYCLE, EE_CC3_MAX_SPACE,
                                         EE_CC3_OMEGA_MAX_ITER, EE_CC3_OMEGA_TOL, EE_CC3_ROOT_BUFFER,
                                         FOLDED_NODES, FOLDED_POLE_MARGIN, FOLDED_RANGE_LOW,
                                         FOLDED_SUBSPACE_OMEGA_TOL, MM_EXCITED_INNER, MM_GROUND_INNER,
                                         MM_INNER_FLOOR, MM_INNER_MAX_CYCLE, MM_INNER_MAX_SPACE)
from src.Base.numerics.constants import (CCSDT_DENSITY_LAMBDA_TOL, CCSDT_DENSITY_MAX_CYCLE, CCSDT_DENSITY_REF_TOL,
                                         CCSDT_EOM_MAX_CYCLE, CCSDT_EOM_MAX_SPACE, CCSDT_EOM_TOL,
                                         CCSDT_LAMBDA_DIIS_SPACE, CCSDT_LAMBDA_MAX_CYCLE, CCSDT_LAMBDA_TOL,
                                         CCSDT_REF_DIIS_SPACE, CCSDT_REF_DIIS_START, CCSDT_REF_RESTRICTED_DIIS_SPACE,
                                         CCSDT_REF_TOL, EOM_GROUND_MAX_ITER, EOM_RESTRICTED_EIG_TOL,
                                         EOM_RESTRICTED_EXTRA_ROOTS, EOM_RESTRICTED_MAX_CYCLE,
                                         EOM_RESTRICTED_MAX_SPACE, EOM_RESTRICTED_RES_TOL)
from src.Base.numerics.constants import (UCC_FOLD_CHECK_EVERY, UCC_FOLD_CHECK_NU_HA, UCC_FOLD_DEFLATION_TOL,
                                         UCC_SATELLITE_CERTIFY_TOL, UCC_SATELLITE_DAVIDSON_SPACE_PER_ROOT)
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


def _check_fit_points(test_set, pivot_points, section, per_atom=None,
                      threshold=None):
    """Refuse an ISDF fit's test_set outside ISDF_TEST_SETS, a pivot_points
    that is not a positive count, and pivoted points for the
    'duchemin_blase' fit, which on pivoted points binds the same spurious BSE
    root as on the tabulated grid on augmented bases. per_atom
    (`pivot_points_per_atom`) must be a positive integer, and is refused
    beside an explicit pivot_points (one or the other) and beside
    'duchemin_blase'. threshold (`pivot_threshold`) must lie in (0, 1) and
    is refused beside pivot_points or per_atom (a count or a threshold, one
    of them) and beside 'duchemin_blase'. `section` prefixes the setting
    names in the message."""
    if threshold is not None:
        if (isinstance(threshold, bool)
                or not isinstance(threshold, numbers.Real)
                or not 0.0 < threshold < 1.0):
            raise ValueError(f'{section}pivot_threshold={threshold!r}: a '
                             'number in (0, 1), relative to the largest '
                             'diagonal of the AO-product Gram matrix')
        if pivot_points is not None or per_atom is not None:
            given = ', '.join(f'{section}{n}={v!r}' for n, v in
                              (('pivot_points', pivot_points),
                               ('pivot_points_per_atom', per_atom))
                              if v is not None)
            raise ValueError(
                f'{section}pivot_threshold={threshold!r} beside {given}: the '
                'pivot count is chosen by a threshold or given as a count '
                '(total or per atom), not both')
        if test_set == 'duchemin_blase':
            raise ValueError(f"{section}pivot_threshold selects the points "
                             "of test_set='ao_products', not "
                             "'duchemin_blase'")
    if per_atom is not None:
        if (isinstance(per_atom, bool) or int(per_atom) != per_atom
                or per_atom < 1):
            raise ValueError(f'{section}pivot_points_per_atom={per_atom!r}: a '
                             'positive integer')
        if pivot_points is not None:
            raise ValueError(
                f'{section}pivot_points={pivot_points!r} beside '
                f'{section}pivot_points_per_atom={per_atom!r}: an explicit '
                'total count has no per-atom count; give one or the other')
        if test_set == 'duchemin_blase':
            raise ValueError(f"{section}pivot_points_per_atom counts the "
                             "points of test_set='ao_products', not "
                             "'duchemin_blase'")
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
        Refused beside test_set='duchemin_blase'.
    pivot_points_per_atom: the per-atom count of the default rule
        (`ao_product_fit.pivot_count`, the levels' floors where an atom
        carries none); None takes ISDF_PIVOT_POINTS_PER_ATOM. 200 halves
        the points of the fit (pivot-tie noise of a few meV). Refused
        wherever no default count is resolved (an explicit
        pivot_points, 'duchemin_blase', no grid named). The identity writes it
        into the default rule (`default_pivot_rule`).
        The identity
        leaves out test_set at 'duchemin_blase' (and with no grid named)
        and pivot_points at None: an identity without them is one at those
        values.
    pivot_threshold: the other way to choose the count: the pivoted Cholesky
        stops where the largest residual diagonal falls below this fraction
        of the largest diagonal of the Gram matrix, and the points it kept
        are the count. Exactly one of this, pivot_points and
        pivot_points_per_atom is given (None for all three is the default
        per-atom rule); refused beside either, beside 'duchemin_blase' and
        where no grid is named. A walk decides the count at its reference
        geometry and at each refreeze, and keeps it between. The identity
        writes it into the rule (`default_pivot_rule`); the named levels'
        floors apply to the per-atom rule alone.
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
    pivot_points_per_atom: Optional[int] = None
    pivot_threshold: Optional[float] = None
    subspace: IsdfSubspaceNumerics = field(default_factory=IsdfSubspaceNumerics)

    def __post_init__(self):
        if isinstance(self.subspace, dict):
            object.__setattr__(self, 'subspace', IsdfSubspaceNumerics(**self.subspace))
        if not isinstance(self.subspace, IsdfSubspaceNumerics):
            raise TypeError(f'isdf subspace is an IsdfSubspaceNumerics or a dict of '
                            f'its fields, not {type(self.subspace).__name__}')
        if self.fit is not None and self.fit not in FIT_REALIZATIONS:
            raise ValueError(f'fit={self.fit!r} not in {FIT_REALIZATIONS}')
        _check_fit_points(self.test_set, self.pivot_points, '',
                          self.pivot_points_per_atom, self.pivot_threshold)
        if (self.pivot_points_per_atom is not None and self.test_set is None
                and not self.grid_named()):
            raise ValueError(
                'pivot_points_per_atom counts the points of the AO-product '
                'fit, and no grid (level, counts, radii) or test_set is named '
                'here, so no default pivot count is resolved')
        if (self.pivot_threshold is not None and self.test_set is None
                and not self.grid_named()):
            raise ValueError(
                'pivot_threshold selects the points of the AO-product fit, '
                'and no grid (level, counts, radii) or test_set is named '
                'here, so no pivoted points are resolved')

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
    wraps): its lgmres tolerance (multiplier_tol) and the true residual it
    must reach (multiplier_residual_tol), each relative to max(1, |rhs|), and
    the most operator applications it may take (multiplier_max_iter). On the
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
    pivot_points_per_atom: Optional[int] = None
    prelude_tol: Optional[Tuple[float, float]] = SCF_PRELUDE_TOL

    def __post_init__(self):
        _check_fit_points(self.test_set, self.pivot_points, 'scf ',
                          self.pivot_points_per_atom)
        if self.prelude_tol is not None:
            tol = tuple(float(t) for t in self.prelude_tol)
            if len(tol) != 2 or min(tol) <= 0:
                raise ValueError(f'scf prelude_tol is (conv_tol, '
                                 f'conv_tol_grad), both positive; got '
                                 f'{self.prelude_tol!r}')
            object.__setattr__(self, 'prelude_tol', tol)
        if (self.test_set, self.pivot_points,
                self.pivot_points_per_atom) != (None, None, None) and \
                self.route not in (None, 'isdf'):
            raise ValueError(f'scf test_set, pivot_points and '
                             f'pivot_points_per_atom are the ISDF-K '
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

#: The two schemes at zero imaginary frequency, by name (ZERO_FREQUENCY_ROUTES):
#: the whole quasiparticle Hamiltonian from Sigma_c(0), without and with the
#: slope of Sigma_c there. No explicit set, no root and no switched pairs.
QP_SCHEME_STATIC = {'residue_route': 'static', **QP_SCHEME_D}
QP_SCHEME_LINEARIZED = {'residue_route': 'linearized', **QP_SCHEME_D}

#: Where the off-diagonal quasiparticle elements take Sigma^c
#: (`QPNumerics.offdiagonal_at`): 'mu' (mode B), or QP_MODE_A_RESUMED, the
#: retired mode A, which only a record written in it carries.
QP_OFFDIAGONAL_POINTS = (QP_OFFDIAGONAL_AT, QP_MODE_A_RESUMED)


def qp_scheme_name(qp):
    """The quasiparticle scheme a `QPNumerics` runs, in words, for a log
    line: 'A_sw', 'A' (the groups alone), 'D' (diagonal), an off-diagonal
    window, or the continuation, which solves every member itself."""
    if qp.residue_route == CONTINUATION_ROUTE:
        return 'the continuation (every member of the set by its own Pade)'
    if qp.residue_route in ZERO_FREQUENCY_ROUTES:
        return (f'{qp.residue_route} (the self-energy at zero imaginary '
                f'frequency, every orbital)')
    if qp.places_offdiagonal and qp.offdiagonal_at == QP_MODE_A_RESUMED:
        return qp_scheme_name(replace(qp, offdiagonal_at=QP_OFFDIAGONAL_AT)) + \
            ', off-diagonal elements at the roots (mode A, resumed from its record)'
    if qp.replaces_pole_model:
        return (('D (diagonal)' if not qp.hamiltonian else
                 'A_sw' if qp.offdiagonal is None else
                 f'the off-diagonal window of {qp.offdiagonal:g} Ha (of every '
                 f'orbital where the set is every orbital)')
                + (' on the exact poles of the RPA' if qp.exact_poles else
                   f' on the self-energy continued from '
                   f'{qp.continued_points} points'))
    if qp.offdiagonal is not None:
        return (f'the off-diagonal window of {qp.offdiagonal:g} Ha'
                + (' with the groups' if qp.hamiltonian else ''))
    if qp.hamiltonian and qp.switch is not None:
        return ('A_sw' if tuple(qp.switch) == tuple(QP_SWITCH)
                else f'A_sw with the switch {tuple(qp.switch)} Ha')
    if qp.hamiltonian:
        return 'A (the groups, no switched pairs)'
    return 'D (diagonal)'


def continued_tau_target(quadrature):
    """The minimax target the time grid of a continued self-energy
    (`QPNumerics.continued_points`) is sized at: the `tau_target` of a
    `QuadratureNumerics`, at most CONTINUED_TAU_TARGET. The grid is built to
    this number and the identity of such a calculation holds it."""
    return min(quadrature.tau_target, CONTINUED_TAU_TARGET)


def solvated_window_refusal(qp):
    """Why the scheme of a `QPNumerics` does not run in a continuum that
    dresses the interaction, or None: the off-diagonal window on the
    continued self-energy, for the chain, the window and a run's
    declaration."""
    if qp.continued_points is None or qp.offdiagonal is None:
        return None
    return ('qp continued_points with the off-diagonal window '
            "(qp.offdiagonal) in a continuum: the reaction field's part of "
            "the window's elements is not built on the continued self-energy. "
            'Take the switched pairs (qp.switch, the default A_sw), the '
            'diagonal scheme (qp.hamiltonian False), the pole model '
            '(continued_points None) or the gas phase')


def refuse_surface_self_energy(numerics, who, instead):
    """Refuse a `Numerics` (or None) whose quasiparticle self-energy stands in
    for the pole model (`QPNumerics.replaces_pole_model`) in the entry `who`,
    which solves quasiparticles on a route of its own and would return those
    without a word; `instead` names what the entry offers."""
    if numerics is None or not numerics.qp.replaces_pole_model:
        return
    name = 'exact_poles' if numerics.qp.exact_poles else 'continued_points'
    raise ValueError(
        f'{who} does not read numerics.qp {name}, which names the self-energy '
        f'of the GW-BSE surfaces (potential_energy_surface). Leave it at its '
        f'default here; {instead}')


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
        continuation of Sigma^c(i.omega), with no residues and no adjoint;
        or 'static' and 'linearized' (ZERO_FREQUENCY_ROUTES, QP_SCHEME_STATIC
        and QP_SCHEME_LINEARIZED): one Hamiltonian of every orbital from
        Sigma^c(i.omega) at omega = 0, for which `window`, `scissor`,
        `outside_scissor` and the pole model's settings are not read.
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
        With `continued_points` or `exact_poles` it acts on an admitted set
        alone, which the pole condition defines; a set declared by name
        ('valence', 'all') is solved whole.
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
    offdiagonal_at: where the off-diagonal elements of `offdiagonal` and
        `switch` take Sigma^c: 'mu' (QP_OFFDIAGONAL_AT, mode B of Kotani,
        van Schilfgaarde and Faleev, Phys. Rev. B 76, 165106 (2007)),

            H_pq = <p|Sigma_x - v_xc|q>
                   + (1 - delta_pq) 1/2 [Sigma^c_pq(mu) + Sigma^c_qp(mu)]
                   + delta_pq Sigma^c_pp(eps_p),

        mu the mean field's mid-gap (unbroadened, between the poles of
        Sigma^c, where the pole model converges) and eps_p the orbital's
        solved quasiparticle root, not its Kohn-Sham eigenvalue; inside a
        Kohn-Sham near-degenerate pair, `ks_block`. The elements at each
        unit's own roots (mode A) are retired and 'roots' is refused; a
        record written in mode A resumes in it (QP_MODE_A_RESUMED). Without
        off-diagonal elements (`places_offdiagonal` False) the choice is moot
        and the identity leaves it out.
    ks_block: None, or (Delta1, Delta2) in Ha (QP_KS_BLOCK_SWITCH): in mode
        B, two orbitals the scheme couples whose Kohn-Sham gap is below
        Delta2 take every element of their pair at one energy, the mean ebar
        of their roots, Z-renormalized and solved once,

            K = ebar + Z^1/2 (H(ebar) - ebar) Z^1/2,
            Z = (1 - Sigma^c'(ebar))^-1 on the pair,

        blended in by a smoothstep of the gap, 1 below Delta1 (`qp_ks_block`):
        mode B alone follows how the two Kohn-Sham orbitals mix where they
        cross. None in mode A (its groups) and without off-diagonal elements;
        a record that names none resumes without it.
    degeneracy_tol: orbitals closer than this are one block, of the frontier
        set and of the explicit set, where a block whose own corrections
        agree within the bar QP_BLOCK_CORRECTION_TOL shares one correction.
    n_poles, sop_stride: the pole model's poles and the column stride of
        their fit.
    sop_refit_z_min: at the reference, an orbital on the pole model whose
        freshly fitted poles give no root of pole strength above this keeps
        the log-spaced start poles instead, warned about and flagged
        'sop_qp_root_refit'.

    continued_points: another numerical route to the pole model's schemes,
        energy and force: the same scheme on the self-energy continued from this many points of the
        imaginary axis (`gwbse/qp_continued`); None, the pole model. A root
        is accepted with a pole strength up to `CONTINUED_Z_MAX` = 2, since
        the weights of a continuation are not all positive; each above 1 is
        flagged 'z_outside'. Its time grid is sized at `continued_tau_target`,
        tighter than the other routes'. In a continuum the switched pairs and the
        diagonal scheme run; the off-diagonal window (offdiagonal) is refused.
    exact_poles: the same schemes with the self-energy on every pole of the
        direct RPA, no fit and no quadrature (`gwbse/qp_exact_poles`): the
        reference for the explicit set and the outside curve on a small
        molecule. Density-fitted factors, one rank, gas phase; its cost grows
        with the fifth to sixth power of the size. False, the pole model.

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
    offdiagonal_at: str = QP_OFFDIAGONAL_AT
    switch: Optional[Tuple[float, float]] = QP_SWITCH
    ks_block: Optional[Tuple[float, float]] = QP_KS_BLOCK_SWITCH
    degeneracy_tol: float = QP_DEGENERACY_TOL
    n_poles: int = SOP_N_POLES
    sop_stride: Optional[int] = None
    sop_refit_z_min: float = SOP_QP_REFIT_Z_MIN
    continued_points: Optional[int] = None
    exact_poles: bool = False
    f_ov: str = 'none'
    static_update: str = 'none'
    matrix_levels: int = FOV_WINDOW_LEVELS
    matrix_valence: float = FOV_VALENCE_WINDOW_HA

    @property
    def replaces_pole_model(self):
        """Whether another self-energy stands in for the pole model
        (`continued_points`, `exact_poles`)."""
        return self.continued_points is not None or self.exact_poles

    @property
    def places_offdiagonal(self):
        """Whether this scheme places off-diagonal elements between units:
        the window (`offdiagonal`) or the switched pairs (`switch` with the
        quasiparticle Hamiltonian); `offdiagonal_at` says where."""
        return self.offdiagonal is not None or (self.hamiltonian and
                                                self.switch is not None)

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
        if self.offdiagonal_at == 'roots':
            raise ValueError(
                "qp offdiagonal_at='roots' (mode A) is retired: off-diagonal "
                "elements at each unit's quasiparticle roots sit near the "
                'poles of Sigma^c, where the pole fit does not converge (the '
                "lowest singlet moves by up to 0.1 eV with the pole count); "
                "take 'mu' (mode B, the default). A record written in mode A "
                'still resumes in it.')
        if self.offdiagonal_at not in QP_OFFDIAGONAL_POINTS:
            raise ValueError(f'qp offdiagonal_at={self.offdiagonal_at!r} not '
                             f'in {QP_OFFDIAGONAL_POINTS}')
        if (self.offdiagonal_at == QP_MODE_A_RESUMED and not self.hamiltonian
                and self.offdiagonal is None):
            # a diagonal record has no off-diagonal element to place: the
            # mode is moot, so it reads as the default
            object.__setattr__(self, 'offdiagonal_at', QP_OFFDIAGONAL_AT)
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
        if not isinstance(self.exact_poles, bool):
            raise ValueError(f'qp exact_poles is True or False; got '
                             f'{self.exact_poles!r}')
        if self.exact_poles and self.continued_points is not None:
            raise ValueError('qp exact_poles and continued_points each replace '
                             'the pole model: name one')
        if self.replaces_pole_model:
            if (self.residue_route != 'sop'
                    or self.hamiltonian != ((self.switch is None)
                                            != (self.offdiagonal is None))
                    or (self.switch is not None
                        and self.offdiagonal is not None)
                    or self.offdiagonal_at != QP_OFFDIAGONAL_AT):
                name = ('exact_poles' if self.exact_poles
                        else 'continued_points')
                raise ValueError(f'qp {name} replaces the pole model '
                                 'of the scheme A_sw, of the diagonal scheme '
                                 'or of the off-diagonal window under the '
                                 'quasiparticle Hamiltonian, and of no '
                                 'other')
        if self.continued_points is not None:
            if not int(self.continued_points) > 1:
                raise ValueError('qp continued_points is a number of points '
                                 'above one')
            object.__setattr__(self, 'continued_points',
                               int(self.continued_points))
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
        if self.ks_block is not None:
            d = tuple(float(x) for x in self.ks_block)
            if len(d) != 2 or not 0.0 < d[0] < d[1]:
                raise ValueError(f'qp ks_block is (Delta1, Delta2) in Ha with '
                                 f'0 < Delta1 < Delta2, or None; got '
                                 f'{self.ks_block!r}')
            object.__setattr__(self, 'ks_block', d)
        if self.residue_route in ZERO_FREQUENCY_ROUTES:
            # here the rule is the switch of the mid-gap energy and of a
            # continuum's element between two orbitals, always on
            if self.ks_block is None:
                object.__setattr__(self, 'ks_block', tuple(QP_KS_BLOCK_SWITCH))
            return
        if self.offdiagonal_at == QP_MODE_A_RESUMED or not self.places_offdiagonal:
            # mode A solves its groups, and without off-diagonal elements
            # there is no pair to take at one energy: the rule is moot
            object.__setattr__(self, 'ks_block', None)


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
    sized at the one minimax target `tau_target`, a continued self-energy's
    at `continued_tau_target` of it."""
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
#: SolventNumerics.loop_qp_branch: the quasiparticle roots a chain rebuilt
#: inside a loop starts from.
LOOP_QP_BRANCHES = ('refit', 'carried')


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
    (`solvation_loop.equilibrate`, `GWBSEState.force`). loop_qp_branch: the
    quasiparticle roots of a chain an excited state's loop rebuilds at the
    same nuclei (a refreeze), 'refit' (the default: the rebuilt chain's
    reference solve picks each root by the largest pole strength) or
    'carried' (each explicit orbital follows, by energy, the root the chain
    before kept, so the loop stays on one branch across rebuilds,
    `GWBSEState.refreeze_here`); energy-only loops alone, refused by name as
    loop_density 'unrelaxed' is."""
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
    loop_qp_branch: str = 'refit'

    def __post_init__(self):
        if self.loop_density not in LOOP_DENSITIES:
            raise ValueError(f'loop_density={self.loop_density!r}: one of '
                             f'{LOOP_DENSITIES}')
        if self.loop_qp_branch not in LOOP_QP_BRANCHES:
            raise ValueError(f'loop_qp_branch={self.loop_qp_branch!r}: one of '
                             f'{LOOP_QP_BRANCHES}')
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
class ScGWVertexNumerics:
    """The vertex correction of self-consistent GW (`GW.scgw_vertex`).

    solver: 'tau', the rows of the BSE response by GMRES with L0 applied in imaginary
        time, or 'dense', one (n^2, n^2) solve per bosonic frequency; they agree to gmres_tol.
    gmres_tol; screening_tol and screening_max_cycle, the fixed point of W0 from the BSE's
        own response; exchange_tol, the interpolation points of the exchange on ISDF
        factors (0: all of them).
    window, pair_tol: the vertex in that many natural orbitals of G on each side of the gap
        (None: all), and on the pairs (t, u) with max[(1 - n_t) n_u, (1 - n_u) n_t] above
        pair_tol; GW stays complete.
    rows, rows_born: the ladder of the response on the leading `rows` eigenvectors of W0 only
        (an int, or a float in (0, 1] as a fraction; None: all), with RPA and, with
        rows_born, one exchange rung on the rest.
    line_rank: the screened line of the dynamical vertex on that many leading eigenvectors of
        W~(0) (int or fraction; None: all).
    quad_points, quad_ratio, dlr_eps, rank_tol: the time quadrature and the pole
        representation of the dynamical vertex.
    memory_gb: the working set of one block of its exchange contractions.
    energy_tol, correction_tol (Ha), max_builds: the nested cycle ends when a rebuilt
        correction moves the energy and itself by less, or after max_builds.
    """
    solver: str = SCGW_VERTEX_SOLVERS[0]
    gmres_tol: float = SCGW_VERTEX_GMRES_TOL
    screening_tol: float = SCGW_BSE_SCREENING_TOL
    screening_max_cycle: int = SCGW_BSE_SCREENING_MAX_CYCLE
    exchange_tol: float = SCGW_VERTEX_EXCHANGE_TOL
    window: Optional[int] = None
    pair_tol: float = 0.0
    rows: Optional[float] = None
    rows_born: bool = True
    line_rank: Optional[float] = None
    quad_points: int = SCGW_VERTEX_QUAD_POINTS
    quad_ratio: float = SCGW_VERTEX_QUAD_RATIO
    dlr_eps: float = SCGW_VERTEX_DLR_EPS
    rank_tol: float = SCGW_VERTEX_RANK_TOL
    memory_gb: float = ISDF_TILE_GB
    energy_tol: float = SCGW_VERTEX_ENERGY_TOL
    correction_tol: float = SCGW_VERTEX_CORRECTION_TOL
    max_builds: int = SCGW_VERTEX_MAX_BUILDS

    def __post_init__(self):
        if self.solver not in SCGW_VERTEX_SOLVERS:
            raise ValueError(f'solver={self.solver!r} not in {SCGW_VERTEX_SOLVERS}')
        for name in ('gmres_tol', 'screening_tol', 'quad_ratio', 'dlr_eps', 'memory_gb',
                     'energy_tol', 'correction_tol'):
            if not getattr(self, name) > 0:
                raise ValueError(f'{name}={getattr(self, name)!r}: a positive number')
        for name in ('exchange_tol', 'pair_tol', 'rank_tol'):
            if not getattr(self, name) >= 0:
                raise ValueError(f'{name}={getattr(self, name)!r}: zero or positive')
        for name in ('screening_max_cycle', 'quad_points', 'max_builds'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f'{name}={value!r}: a positive count')
        if not self.quad_ratio > 1:
            raise ValueError(f'quad_ratio={self.quad_ratio!r}: panels grow by more than 1')
        if self.window is not None and (isinstance(self.window, bool)
                                        or not isinstance(self.window, Integral)
                                        or self.window <= 0):
            raise ValueError(f'window={self.window!r}: a positive number of orbitals, or None')
        for name in ('rows', 'line_rank'):
            value = getattr(self, name)
            fraction = isinstance(value, float) and 0.0 < value <= 1.0
            count = (isinstance(value, Integral) and not isinstance(value, bool)
                     and value >= 0)
            if value is not None and not (fraction or count):
                raise ValueError(f'{name}={value!r}: a count, a fraction in (0, 1], or None')


@dataclass(frozen=True)
class PeriodicScGWNumerics:
    """Self-consistent GW with k-points (`Periodic.pbc_scgw`).

    beta: inverse temperature, Ha^-1. omega_max: the IR bandwidth, Ha (None: from the spread of
        the reference's orbital energies). ir_eps: the truncation of the IR basis.
    max_cycle, energy_tol (Ha per cell), density_tol: the GW cycle ends when the energy and the
        density in Lowdin orbitals change by less.
    count_tol: mu is held while the electron count is right to this.
    lindep_tol: overlap eigenvalues at or below it are left out.
    head_shells: the shells of smallest |q| in the fit of the head to q -> 0; a crystal that is not cubic takes
        more where these do not determine it (`Periodic.pbc_head_limit`).
    diis_size, diis_start: kept iterates, and plain steps before the extrapolation.
    npade, peak_window, peak_eta, peak_step, peak_min_weight: the continuation behind the band
        edges and the scan of the spectral function (Ha).
    correction_tol (Ha), max_builds: the nested vertex cycle.
    vertex_solver: 'dense', one solve in the pair space of a momentum sector per bosonic
        frequency, or 'tau', rows of the BSE solution by GMRES with L0 applied in imaginary
        time, without a matrix in the pair space; they agree to vertex_gmres_tol.
    vertex_gmres_tol, vertex_memory_gb: of 'tau', the relative residual and the working set of
        one block of rows on a rank.
    """
    beta: float = PBC_SCGW_BETA
    omega_max: Optional[float] = None
    ir_eps: float = IR_EPS
    max_cycle: int = PBC_SCGW_MAX_CYCLE
    energy_tol: float = PBC_SCGW_ENERGY_TOL
    density_tol: float = PBC_SCGW_DENSITY_TOL
    count_tol: float = PBC_SCGW_COUNT_TOL
    lindep_tol: float = PBC_SCGW_LINDEP_TOL
    head_shells: int = PBC_SCGW_HEAD_SHELLS
    diis_size: int = PBC_SCGW_DIIS_SIZE
    diis_start: int = PBC_SCGW_DIIS_START
    npade: int = PBC_SCGW_NPADE
    peak_window: int = PBC_SCGW_PEAK_WINDOW
    peak_eta: float = PBC_SCGW_PEAK_ETA
    peak_step: float = PBC_SCGW_PEAK_STEP
    peak_min_weight: float = PBC_SCGW_PEAK_MIN_WEIGHT
    correction_tol: float = PBC_SCGW_CORRECTION_TOL
    max_builds: int = PBC_SCGW_MAX_BUILDS
    vertex_solver: str = PBC_SCGW_VERTEX_SOLVER
    vertex_gmres_tol: float = SCGW_VERTEX_GMRES_TOL
    vertex_memory_gb: float = ISDF_TILE_GB

    def __post_init__(self):
        if self.vertex_solver not in SCGW_VERTEX_SOLVERS:
            raise ValueError(f'vertex_solver={self.vertex_solver!r} not in {SCGW_VERTEX_SOLVERS}')
        for name in ('beta', 'ir_eps', 'energy_tol', 'density_tol', 'count_tol', 'lindep_tol',
                     'peak_eta', 'peak_step', 'peak_min_weight', 'correction_tol',
                     'vertex_gmres_tol', 'vertex_memory_gb'):
            if not getattr(self, name) > 0:
                raise ValueError(f'{name}={getattr(self, name)!r}: a positive number')
        if self.omega_max is not None and not self.omega_max > 0:
            raise ValueError(f'omega_max={self.omega_max!r}: a positive energy (Ha), or None')
        for name, least in (('max_cycle', 1), ('head_shells', 1), ('diis_size', 1),
                            ('diis_start', 0), ('npade', 2), ('peak_window', 1),
                            ('max_builds', 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
                raise ValueError(f'{name}={value!r}: an integer, at least {least}')


@dataclass(frozen=True)
class PeriodicDlinNumerics:
    """One-shot GWGammaInf with k-points (`Periodic.pbc_dlin`).

    per_orbital: vectors per orbital of the space-time subspace the BSE is solved in (None: the
        whole pair space).
    points_per_orbital: interpolation points per orbital of the screened exchange (None: the
        density-fitted integrals of every pair of k-points); needs per_orbital.
    root_tol (Ha), root_steps: Newton iteration of a quasiparticle root.
    symmetry_break_max: the largest asymmetry of a mean field on which the mesh symmetry is used.
    time_points, subspace_spacing (Bohr), sketch_oversample, sketch_seed, dependence_min: the
        choice of the space-time vectors.
    exchange_spacing (Bohr), fit_cutoff, convolution_gb: the fit on points and the working set of
        its convolutions.
    """
    per_orbital: Optional[float] = None
    points_per_orbital: Optional[float] = None
    root_tol: float = PBC_DLIN_ROOT_TOL
    root_steps: int = PBC_DLIN_ROOT_STEPS
    symmetry_break_max: float = PBC_DLIN_SYMMETRY_BREAK_MAX
    time_points: Tuple[float, ...] = PBC_DLIN_TIME_POINTS
    subspace_spacing: float = PBC_DLIN_SUBSPACE_SPACING
    sketch_oversample: float = PBC_DLIN_SKETCH_OVERSAMPLE
    sketch_seed: int = PBC_DLIN_SKETCH_SEED
    dependence_min: float = PBC_DLIN_DEPENDENCE_MIN
    exchange_spacing: float = PBC_DLIN_EXCHANGE_SPACING
    fit_cutoff: float = PBC_DLIN_FIT_CUTOFF
    convolution_gb: float = PBC_DLIN_CONVOLUTION_GB

    def __post_init__(self):
        object.__setattr__(self, 'time_points', tuple(float(t) for t in self.time_points))
        if not self.time_points or min(self.time_points) < 0:
            raise ValueError(f'time_points={self.time_points!r}: nonnegative times')
        for name in ('per_orbital', 'points_per_orbital'):
            if getattr(self, name) is not None and not getattr(self, name) > 0:
                raise ValueError(f'{name}={getattr(self, name)!r}: a positive number, or None')
        if self.points_per_orbital is not None and self.per_orbital is None:
            raise ValueError('points_per_orbital needs per_orbital')
        for name in ('root_tol', 'symmetry_break_max', 'subspace_spacing', 'dependence_min',
                     'exchange_spacing', 'fit_cutoff', 'convolution_gb'):
            if not getattr(self, name) > 0:
                raise ValueError(f'{name}={getattr(self, name)!r}: a positive number')
        if not self.sketch_oversample >= 1:
            raise ValueError(f'sketch_oversample={self.sketch_oversample!r}: at least 1')
        for name, least in (('root_steps', 1), ('sketch_seed', 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
                raise ValueError(f'{name}={value!r}: an integer, at least {least}')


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


def _require_tolerances(section, names, unit='Hartree'):
    """Refuse a field of `names` that is not a positive finite number."""
    for name in names:
        value = getattr(section, name)
        if not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                and value > 0):
            raise ValueError(f'{name}={value!r}: a positive tolerance, {unit}')


def _require_counts(section, names, least=1):
    """Refuse a field of `names` that is not a count of at least `least`."""
    for name in names:
        value = getattr(section, name)
        if not (isinstance(value, Integral) and not isinstance(value, bool) and value >= least):
            raise ValueError(f'{name}={value!r}: a count, {least} or more')


def _require_fractions(section, names):
    """Refuse a field of `names` outside (0, 1]."""
    for name in names:
        value = getattr(section, name)
        if not (isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 < value <= 1.0):
            raise ValueError(f'{name}={value!r}: a fraction above 0 and at most 1')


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
    less than fold_sigma_tol, Hartree. Satellite roots per irrep
    (`ucc.satellites`) converge at residual norm satellite_residual_tol and
    eigenvalue change satellite_eig_tol, Hartree, within satellite_max_cycle
    iterations on at least satellite_max_subspace vectors (the harmonic
    Davidson of the Dyson form: harmonic_space_per_root per root, keeping
    harmonic_keep_per_root per root at a restart); an irrep is solved for
    satellite_buffer roots beyond the 1h+2h1p rank of its labelled states,
    started from satellite_start_extra more 1h+2h1p roots. A converged
    harmonic set is checked for a missed root by a probe of
    harmonic_gap_probe_cycles iterations (0: no probe) from
    harmonic_gap_probe_seeds diagonal seeds, and densely when its irrep has
    at most satellite_dense_limit packed elements (0: never). The folded
    self-energy checks its convergence every fold_check_every Lanczos blocks
    on the imaginary frequencies fold_check_nu (first, last, count; Ha,
    log-spaced) and deflates a block direction of norm below
    fold_deflation_tol; a satellite root is certified against its dense or
    probe partner within satellite_certify_tol (Ha), and the satellite
    Davidson keeps satellite_space_per_root trial vectors per root."""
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
    satellite_residual_tol: float = UCC_SATELLITE_RESIDUAL_TOL
    satellite_eig_tol: float = UCC_SATELLITE_EIG_TOL
    satellite_max_cycle: int = UCC_SATELLITE_MAX_CYCLE
    satellite_max_subspace: int = UCC_SATELLITE_MAX_SUBSPACE
    harmonic_space_per_root: int = UCC_HARMONIC_SPACE_PER_ROOT
    harmonic_keep_per_root: int = UCC_HARMONIC_KEEP_PER_ROOT
    satellite_buffer: int = UCC_SATELLITE_BUFFER
    satellite_start_extra: int = UCC_SATELLITE_START_EXTRA
    harmonic_gap_probe_cycles: int = UCC_HARMONIC_GAP_PROBE_CYCLES
    harmonic_gap_probe_seeds: int = UCC_HARMONIC_GAP_PROBE_SEEDS
    satellite_dense_limit: int = UCC_SATELLITE_DENSE_LIMIT
    fold_check_every: int = UCC_FOLD_CHECK_EVERY
    fold_check_nu: Tuple[float, float, int] = UCC_FOLD_CHECK_NU_HA
    fold_deflation_tol: float = UCC_FOLD_DEFLATION_TOL
    satellite_certify_tol: float = UCC_SATELLITE_CERTIFY_TOL
    satellite_space_per_root: int = UCC_SATELLITE_DAVIDSON_SPACE_PER_ROOT

    def __post_init__(self):
        # a record read back from JSON holds a list: the same grid
        object.__setattr__(self, 'fold_check_nu', tuple(self.fold_check_nu))
        nu = self.fold_check_nu
        if not (len(nu) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in nu[:2])
                and 0 < nu[0] < nu[1] and isinstance(nu[2], Integral) and not isinstance(nu[2], bool)
                and nu[2] >= 2):
            raise ValueError(f'fold_check_nu={nu!r}: (first, last, count) in Ha, 0 < first < last, count 2 or more')
        _require_tolerances(self, ('fold_deflation_tol', 'satellite_certify_tol'))
        _require_counts(self, ('fold_check_every', 'satellite_space_per_root'))
        for name in ('conv_tol', 'root_residual_tol', 'root_eig_tol', 'fold_root_tol', 'fold_sigma_tol',
                     'satellite_residual_tol', 'satellite_eig_tol'):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive tolerance, Hartree')
        for name in ('max_cycle', 'diis_space', 'root_max_cycle', 'root_max_subspace', 'fold_max_steps',
                     'dyson_row_limit', 'satellite_max_cycle', 'satellite_max_subspace', 'harmonic_space_per_root',
                     'harmonic_keep_per_root', 'harmonic_gap_probe_seeds'):
            value = getattr(self, name)
            if not (isinstance(value, Integral) and not isinstance(value, bool) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive count')
        if not (isinstance(self.dense_limit, Integral) and not isinstance(self.dense_limit, bool)
                and self.dense_limit >= 0):
            raise ValueError(f'dense_limit={self.dense_limit!r}: a count, 0 or more')
        for name in ('satellite_buffer', 'satellite_start_extra', 'harmonic_gap_probe_cycles', 'satellite_dense_limit'):
            value = getattr(self, name)
            if not (isinstance(value, Integral) and not isinstance(value, bool) and value >= 0):
                raise ValueError(f'{name}={value!r}: a count, 0 or more')
        for name in ('lowdin_floor', 'fold_weight_min'):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and 0.0 < value < 1.0):
                raise ValueError(f'{name}={value!r}: a fraction between 0 and 1')


@dataclass(frozen=True)
class CC3Numerics:
    """The density-fitted closed-shell EE-CC3 family (`SingleReference.CC.drivers.ee`): the CC2, CCSD and CC3 ground
    states converge to max |residual| below ground_conv_tol, Hartree, by Jacobi steps with a DIIS space of
    diis_space vectors within ground_max_cycle iterations; an EOM-CCSD or CC3 root is accepted at residual norm
    root_residual_tol (default EE_CC3_RES_TOL; the looser EE_CC3_ROOT_RES_TOL saves about a quarter of the CC3
    triples passes and moves the roots by up to about 1e-7 Ha: an approximation to opt into). An approximation,
    off by default: everything beyond CC2 is taken in frozen natural virtuals when fno_threshold (keep the
    natural virtuals with occupation above it) or fno_fraction (keep that fraction of the virtuals) is set, as an
    increment on the full-space CC2 energies; both None: the full space. triples_moments: the Taylor moments of
    the triples fold in a triples correction (the series converges like (|w - w0| / triples gap)^n). Layout,
    recorded and not in the identity (IDENTITY_EXCLUDED): vir_block, the virtual block of the ladder terms,
    occ_block, the occupied block of a triples batch (None: sized from DF_CC_BLOCK_ELEMENTS), and device, where the
    triples passes, the CCSD ground state, EOM-CCSD and the CCSD-form rows run ('cpu', or 'gpu': CuPy on a CUDA
    device, equal to the CPU path to rounding; CC2 and the SCF stay on the host; refused when CuPy or a device is
    missing), and device_doubles, where a device pass keeps the doubles ('device'; 'host': page-locked host memory,
    the slices each triple reads copied to the device; 'auto': the host when they would not fit,
    dfbase.device.host_doubles), and t3_host_cache_gb, the most GB of page-locked host memory the T3 batches that do not
    fit the device cache may take (0: none; the same numbers either way; never taken from the last
    EE_CC3_T3_HOST_RESERVE_GB of the job's host memory), and cc2_on_device, where with device='gpu' the CC2
    products (the folded doubles of every CC2 Davidson step, the T1 dressing of the factors) run too (True; False keeps
    them on the host, which needs less device memory: the dressed (vir, vir) factors and M_s). cc2_nroots: the CC2 roots of one spin that the CC2 forces and state models solve
    (`gradients.cc2`); None: the force solves root + 1 and a state model max(CC2_STATE_NROOTS, root + 1). Not in the
    identity (IDENTITY_EXCLUDED): each root converges to the same tolerance whatever the count. mlcc3_cut_ccsd,
    mlcc3_cut_t3: the two cuts of the multilevel CC3 spaces (`mlcc.multilevel.multilevel_spaces`): the CCSD space
    keeps the CC2 natural orbitals holding 1 - mlcc3_cut_ccsd of their density's trace, the triples space the
    virtuals of the T(CC2) triples density holding 1 - mlcc3_cut_t3 of its trace inside the CCSD space (and every
    occupied orbital of the CCSD space); None: every orbital (the exact CC3 limit). mlcc3_counts: the virtual counts
    (k_S, k_T) of the re-selected multilevel spaces of the ML-CC3 forces (`gradients.cc3.mlcc3_space_response`), held
    fixed at every geometry (0 <= k_T <= k_S); None: the gap-seeking counts of mlcc3_cut_ccsd and mlcc3_cut_t3.
    cc2_route: what the CC2 roots of cc2.model.CC2.roots keep (CC2_ROUTES): 'dense' the doubles vectors whole,
    'folded' omega, r1 and l1 only, l1 normalized with the doubles' part of <L|R> summed per tile; the same numbers,
    so not in the identity. The CC2 forces and properties (gradients.cc2) always take 'folded'.
    cc2_root_residual: the right and left residual norm every CC2 root of the forces is polished to
    (gradients.cc2.folded_roots.polish), and cc2_multiplier_tol the residual norm of the CC2
    multiplier equations (t-bar, the excited-state z); left out of the identity at their defaults
    (CC2_ROOT_RESIDUAL, CC2_MULTIPLIER_TOL), the values every CC2 force had before the fields existed.
    diis_dir: the directory of the ground-state DIIS history when it does not fit the host memory the job has free
    (Solvers.diis.make_diis; None: $TMPDIR, then PYSCF_TMPDIR); layout, not in the identity.

    The root solvers (`cc2.model`, `ccsd.model`, `cc3.model`, `Solvers.folded_davidson`): a frequency-dependent
    Jacobian is folded to fold_orders Taylor orders about the expansion point; a root's frequency is a fixed point
    reached within omega_max_iter steps to omega_tol (Ha), and inside a subspace to subspace_omega_tol (Ha); a root
    Davidson runs at most max_cycle cycles on at most max_space trial vectors. The CC2 model roots are polished to
    the residual norm cc2_residual_tol; the CC2 Davidsons solve root_buffer roots beyond the requested ones, start
    from an interpolated folded model on folded_nodes Chebyshev nodes between folded_range_low x the lowest gap and
    folded_pole_margin x the lowest pole, converged to folded_res_tol, and pair left and right roots within
    degeneracy (Ha). The CCSD start of CC3 converges to at most ground_start_tol (Ha). The CCSD-form inner solves of
    the CC3 multimodel solver: at most inner_max_space vectors and inner_max_cycle cycles, the ground state's GMRES
    to the relative residual ground_inner, an excited root's inner solve to max(excited_inner x its residual,
    inner_floor x the root tolerance). Every one of these is left out of the identity at its default.
    solver_host_gb: the host memory, in GB, the CC3 root solver's subspaces are sized against (`cc3.model.solver_spaces`:
    the full max_space and inner_max_space while they fit, else smaller ones). A setting of the run, not of the node:
    the sizes follow it whatever memory the job has free, so a run's iterations do not depend on the node; the roots
    are the same at any value to the root tolerance (only the passes and products taken change). Where the job has
    less than this free, the subspaces go to a mapped file (Solvers.rows), which a run on nodes without a local disk
    refuses: set it below what the job has free. The ground state's GMRES takes inner_max_cycle cycles, fewer when
    their Krylov vectors and the DIIS history pass solver_host_gb (Solvers.gmres.gmres_cycles), placed by the same rule.

    The CC2 forces (`gradients.cc2`): the CC2 ground state to cc2_ground_tol (Ha), the folded roots' secant to at
    most cc2_root_max_steps steps, each inner solve to cc2_inner_fraction of the root residual; the multiplier
    GMRES restarts every cc2_gmres_restart vectors within cc2_multiplier_max_cycle cycles; a state model's root is
    the force's when their frequencies agree to cc2_omega_match (Ha)."""
    ground_conv_tol: float = DF_CC_CONV_TOL
    ground_max_cycle: int = DF_CC_MAX_CYCLE
    diis_space: int = DF_CC_DIIS_SPACE
    fno_threshold: Optional[float] = None
    fno_fraction: Optional[float] = None
    root_residual_tol: float = EE_CC3_RES_TOL
    triples_moments: int = CC3_TRIPLES_MOMENTS
    vir_block: Optional[int] = None
    occ_block: Optional[int] = None
    cc2_nroots: Optional[int] = None
    device: str = 'cpu'
    device_doubles: str = 'auto'
    t3_host_cache_gb: float = EE_CC3_T3_HOST_CACHE_GB
    cc2_on_device: bool = True
    mlcc3_cut_ccsd: Optional[float] = MLCC3_CUT_CCSD
    mlcc3_cut_t3: Optional[float] = MLCC3_CUT_T3
    mlcc3_counts: Optional[Tuple[int, int]] = None
    cc2_route: str = 'dense'
    diis_dir: Optional[str] = None
    cc2_root_residual: float = CC2_ROOT_RESIDUAL
    cc2_multiplier_tol: float = CC2_MULTIPLIER_TOL
    fold_orders: int = EE_CC3_FOLD_ORDERS
    max_space: int = EE_CC3_MAX_SPACE
    max_cycle: int = EE_CC3_MAX_CYCLE
    omega_tol: float = EE_CC3_OMEGA_TOL
    omega_max_iter: int = EE_CC3_OMEGA_MAX_ITER
    subspace_omega_tol: float = FOLDED_SUBSPACE_OMEGA_TOL
    cc2_residual_tol: float = EE_CC3_RES_TOL
    root_buffer: int = EE_CC3_ROOT_BUFFER
    degeneracy: float = EE_CC3_DEGENERACY_HA
    ground_start_tol: float = EE_CC3_GROUND_START_TOL
    folded_res_tol: float = EE_CC3_CHECK_RES_TOL
    folded_nodes: int = FOLDED_NODES
    folded_range_low: float = FOLDED_RANGE_LOW
    folded_pole_margin: float = FOLDED_POLE_MARGIN
    inner_max_space: int = MM_INNER_MAX_SPACE
    inner_max_cycle: int = MM_INNER_MAX_CYCLE
    ground_inner: float = MM_GROUND_INNER
    excited_inner: float = MM_EXCITED_INNER
    inner_floor: float = MM_INNER_FLOOR
    cc2_ground_tol: float = CC2_GROUND_TOL
    cc2_root_max_steps: int = CC2_ROOT_MAX_STEPS
    cc2_inner_fraction: float = CC2_FOLDED_INNER_FRACTION
    cc2_gmres_restart: int = CC2_GMRES_RESTART
    cc2_multiplier_max_cycle: int = CC2_MULTIPLIER_MAX_CYCLE
    cc2_omega_match: float = CC2_FORCE_OMEGA_MATCH
    solver_host_gb: float = EE_CC3_SOLVER_HOST_GB

    def __post_init__(self):
        _require_tolerances(self, ('omega_tol', 'subspace_omega_tol', 'cc2_residual_tol', 'degeneracy',
                                   'ground_start_tol', 'folded_res_tol', 'cc2_ground_tol', 'cc2_omega_match'))
        _require_counts(self, ('fold_orders', 'max_space', 'max_cycle', 'omega_max_iter', 'folded_nodes',
                               'inner_max_space', 'inner_max_cycle', 'cc2_root_max_steps', 'cc2_gmres_restart',
                               'cc2_multiplier_max_cycle'))
        _require_counts(self, ('root_buffer',), least=0)
        _require_fractions(self, ('folded_range_low', 'folded_pole_margin', 'ground_inner', 'excited_inner',
                                  'inner_floor', 'cc2_inner_fraction'))
        if self.diis_dir is not None and not (isinstance(self.diis_dir, str) and self.diis_dir):
            raise ValueError(f'diis_dir={self.diis_dir!r}: a directory name, or None')
        if self.device not in ('cpu', 'gpu'):
            raise ValueError(f"device={self.device!r}: 'cpu' or 'gpu'")
        if self.device_doubles not in ('auto', 'device', 'host'):
            raise ValueError(f"device_doubles={self.device_doubles!r}: 'auto', 'device' or 'host'")
        if not (isinstance(self.t3_host_cache_gb, (int, float)) and math.isfinite(self.t3_host_cache_gb)
                and self.t3_host_cache_gb >= 0):
            raise ValueError(f't3_host_cache_gb={self.t3_host_cache_gb!r}: a size in GB, 0 or more')
        if not (isinstance(self.solver_host_gb, (int, float)) and math.isfinite(self.solver_host_gb)
                and self.solver_host_gb > 0):
            raise ValueError(f'solver_host_gb={self.solver_host_gb!r}: a size in GB, above 0')
        for name in ('vir_block', 'occ_block', 'cc2_nroots'):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, Integral) and not isinstance(value, bool) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive count, or None')
        for name in ('root_residual_tol', 'cc2_root_residual', 'cc2_multiplier_tol'):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive residual norm')
        if not (isinstance(self.ground_conv_tol, (int, float)) and math.isfinite(self.ground_conv_tol)
                and self.ground_conv_tol > 0):
            raise ValueError(f'ground_conv_tol={self.ground_conv_tol!r}: a positive tolerance, Hartree')
        for name in ('ground_max_cycle', 'diis_space', 'triples_moments'):
            value = getattr(self, name)
            if not (isinstance(value, Integral) and not isinstance(value, bool) and value > 0):
                raise ValueError(f'{name}={value!r}: a positive count')
        if self.cc2_route not in CC2_ROUTES:
            raise ValueError(f'cc2_route={self.cc2_route!r}: one of {CC2_ROUTES}')
        if self.fno_threshold is not None and self.fno_fraction is not None:
            raise ValueError('fno_threshold and fno_fraction both set: the virtuals are kept by one of them')
        if self.fno_threshold is not None and not (isinstance(self.fno_threshold, (int, float))
                                                   and 0.0 < self.fno_threshold < 1.0):
            raise ValueError(f'fno_threshold={self.fno_threshold!r}: a natural occupation between 0 and 1')
        if self.fno_fraction is not None and not (isinstance(self.fno_fraction, (int, float))
                                                  and 0.0 < self.fno_fraction <= 1.0):
            raise ValueError(f'fno_fraction={self.fno_fraction!r}: a fraction of the virtuals, above 0 and at most 1')
        for name in ('mlcc3_cut_ccsd', 'mlcc3_cut_t3'):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, (int, float)) and not isinstance(value, bool)
                                          and 0.0 < value < 1.0):
                raise ValueError(f'{name}={value!r}: a fraction of a density trace between 0 and 1, or None')
        if self.mlcc3_counts is not None:
            counts = tuple(self.mlcc3_counts)
            if not (len(counts) == 2 and all(isinstance(k, Integral) and not isinstance(k, bool) for k in counts)
                    and 0 <= counts[1] <= counts[0]):
                raise ValueError(f'mlcc3_counts={self.mlcc3_counts!r}: two virtual counts (k_S, k_T) with '
                                 f'0 <= k_T <= k_S, or None')
            object.__setattr__(self, 'mlcc3_counts', tuple(int(k) for k in counts))


@dataclass(frozen=True)
class CCSDTIteration:
    """One iteration of the CCSDT reference family, as `CCSDTNumerics.iteration` reads it off the section: converged
    when the largest residual is below tol (Ha), within max_cycle cycles, with DIIS over diis_space vectors (0: plain
    fixed point) from cycle diis_start on. A test that drives an iteration directly builds one itself."""
    tol: float
    max_cycle: int
    diis_space: int
    diis_start: int

    def __post_init__(self):
        _require_tolerances(self, ('tol',))
        _require_counts(self, ('max_cycle',))
        _require_counts(self, ('diis_space', 'diis_start'), least=0)


@dataclass(frozen=True)
class CCSDTNumerics:
    """The closed-shell CCSDT ground state on an array module (`SingleReference.CC.ccsdt.ground.device`, pyscf's
    RCCSDT): converged when the energy change is below energy_tol, Hartree, and the norm of the amplitude update
    below normt_tol, within max_cycle iterations; DIIS over diis_space vectors, the T3 part of its history in float32
    when fp32_t3_diis (an approximation, off by default: flagged); blksize, pyscf's occupied block size for every
    loop nest (None: pyscf's choice on one rank, RCCSDT_DEVICE_SPLIT_BLKSIZE with the T3 rows split over ranks);
    t3_dtype, the storage of the packed T3 and R3, 'float64' or 'float32' (an approximation, off by default: flagged;
    read into float64 blocks, accumulated in float64 and rounded once per write; the T3 DIIS history is float32 too,
    and the update norm stalls near 6e-8 |T3|, so a normt_tol below that floor does not converge: use about 1e-8);
    diis_t3, T3 in the DIIS extrapolation (False: DIIS on T1 and T2 only, T3 by the plain update, no T3 history).
    device, where the IP/EA driver (`SingleReference.CC.drivers.ip_ea`, method 'eom_ccsdt') runs: 'cpu' the restricted
    ground state and sectors of ccsdt.eom.ip_ea_restricted, 'gpu' this device ground state and the device sectors on
    CuPy; ea_sliced, its EA sector with the 3p2h block sliced over the ranks (ccsdt.eom.ea_sliced) instead of whole
    (device 'gpu' only). Neither is chosen from the free memory, so the bits do not depend on the machine: a whole EA
    sector that does not fit the device is refused with a message that names ea_sliced.

    The reference family (`ccsdt.ground.amplitudes`, `ccsdt.ground.restricted`, `ccsdt.lambdas`, `ccsdt.eom`):
    each iteration converges when its largest residual is below its tolerance (Ha), within its cycle cap, with DIIS
    over its space from cycle ref_diis_start on (`iteration` names the record of each role). The ground state of
    EOMCC and of the restricted IP/EA sectors: ref_tol, ref_max_cycle, DIIS over ref_diis_space (spin-orbital) or
    ref_restricted_diis_space (restricted) vectors; Lambda: lambda_tol, lambda_max_cycle, lambda_diis_space; the
    one-particle density pipelines: density_ref_tol and density_lambda_tol within density_max_cycle. EOMCC's
    Davidson converges the eigenvalues to eom_tol (Ha) within eom_max_cycle iterations on eom_max_space vectors,
    and its restricted lowest-roots solve carries eom_extra_roots roots more than asked for. The restricted IP/EA
    sectors (`ccsdt.eom.ip_ea_restricted`): a root's residual norm below sector_residual_tol, the principal root's
    eigenvalue change below sector_eig_tol (Ha), within sector_max_cycle iterations on sector_max_space vectors.
    Every one of these is left out of the identity at its default."""
    energy_tol: float = RCCSDT_DEVICE_ENERGY_TOL
    normt_tol: float = RCCSDT_DEVICE_NORMT_TOL
    max_cycle: int = RCCSDT_DEVICE_MAX_CYCLE
    diis_space: int = RCCSDT_DEVICE_DIIS_SPACE
    fp32_t3_diis: bool = False
    blksize: Optional[int] = None
    t3_dtype: str = 'float64'
    diis_t3: bool = True
    device: str = 'cpu'
    ea_sliced: bool = False
    ref_tol: float = CCSDT_REF_TOL
    ref_max_cycle: int = EOM_GROUND_MAX_ITER
    ref_diis_space: int = CCSDT_REF_DIIS_SPACE
    ref_restricted_diis_space: int = CCSDT_REF_RESTRICTED_DIIS_SPACE
    ref_diis_start: int = CCSDT_REF_DIIS_START
    lambda_tol: float = CCSDT_LAMBDA_TOL
    lambda_max_cycle: int = CCSDT_LAMBDA_MAX_CYCLE
    lambda_diis_space: int = CCSDT_LAMBDA_DIIS_SPACE
    density_ref_tol: float = CCSDT_DENSITY_REF_TOL
    density_lambda_tol: float = CCSDT_DENSITY_LAMBDA_TOL
    density_max_cycle: int = CCSDT_DENSITY_MAX_CYCLE
    eom_tol: float = CCSDT_EOM_TOL
    eom_max_cycle: int = CCSDT_EOM_MAX_CYCLE
    eom_max_space: int = CCSDT_EOM_MAX_SPACE
    eom_extra_roots: int = EOM_RESTRICTED_EXTRA_ROOTS
    sector_residual_tol: float = EOM_RESTRICTED_RES_TOL
    sector_eig_tol: float = EOM_RESTRICTED_EIG_TOL
    sector_max_cycle: int = EOM_RESTRICTED_MAX_CYCLE
    sector_max_space: int = EOM_RESTRICTED_MAX_SPACE

    def iteration(self, role):
        """The `CCSDTIteration` of one role of the reference family: 'ground' (EOMCC's spin-orbital ground state),
        'restricted_ground' (the restricted sectors'), 'lambda', 'density_ground', 'density_restricted_ground' and
        'density_lambda' (the one-particle density pipelines)."""
        roles = {'ground': (self.ref_tol, self.ref_max_cycle, self.ref_diis_space),
                 'restricted_ground': (self.ref_tol, self.ref_max_cycle, self.ref_restricted_diis_space),
                 'lambda': (self.lambda_tol, self.lambda_max_cycle, self.lambda_diis_space),
                 'density_ground': (self.density_ref_tol, self.density_max_cycle, self.ref_diis_space),
                 'density_restricted_ground': (self.density_ref_tol, self.density_max_cycle,
                                               self.ref_restricted_diis_space),
                 'density_lambda': (self.density_lambda_tol, self.density_max_cycle, self.lambda_diis_space)}
        if role not in roles:
            raise ValueError(f'role={role!r}: one of {sorted(roles)}')
        return CCSDTIteration(*roles[role], self.ref_diis_start)

    def __post_init__(self):
        _require_tolerances(self, ('ref_tol', 'lambda_tol', 'density_ref_tol', 'density_lambda_tol', 'eom_tol',
                                   'sector_residual_tol', 'sector_eig_tol'))
        _require_counts(self, ('ref_max_cycle', 'lambda_max_cycle', 'density_max_cycle', 'eom_max_cycle',
                               'eom_max_space', 'sector_max_cycle', 'sector_max_space'))
        _require_counts(self, ('ref_diis_space', 'ref_restricted_diis_space', 'lambda_diis_space',
                               'ref_diis_start', 'eom_extra_roots'), least=0)
        if self.t3_dtype not in RCCSDT_DEVICE_T3_DTYPES:
            raise ValueError(f'ccsdt.t3_dtype must be one of {RCCSDT_DEVICE_T3_DTYPES}, not {self.t3_dtype!r}')
        if self.device not in CCSDT_DEVICES:
            raise ValueError(f'ccsdt.device must be one of {CCSDT_DEVICES}, not {self.device!r}')
        if self.ea_sliced and self.device != 'gpu':
            raise ValueError("ccsdt.ea_sliced slices the EA sector of the device route: set ccsdt.device='gpu'")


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
    run: another step is taken only where it is named here.

    ht_step: the dimensionless step Q_k of the Herzberg-Teller dipole
    derivative along each normal mode (`herzberg_teller.dipole_derivative`),
    in units of 1/sqrt(omega_k); the nuclear step in Bohr of every other
    finite difference is `walk.fd_step`."""
    soc_two_electron: str = 'ri-somf'
    soc_auxbasis: Optional[str] = None
    soc_one_electron: str = 'x2c'
    soc_operator_step: float = SOC_OPERATOR_RICHARDSON_STEP
    soc_operator_step_x2c: float = SOC_OPERATOR_RICHARDSON_STEP_X2C
    ht_step: float = HT_FD_STEP

    def __post_init__(self):
        for name in ('soc_operator_step', 'soc_operator_step_x2c'):
            h = getattr(self, name)
            if not (isinstance(h, (int, float)) and math.isfinite(h) and 0.0 < h < 0.5):
                raise ValueError(f'{name}={h!r}: a Bohr step in (0, 0.5)')
        if not (isinstance(self.ht_step, (int, float))
                and math.isfinite(self.ht_step) and 0.0 < self.ht_step < 1.0):
            raise ValueError(f'ht_step={self.ht_step!r}: a dimensionless '
                             'step in (0, 1)')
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
            'downfolding': DownfoldingNumerics, 'ucc': UCCNumerics,
            'cc3': CC3Numerics, 'ccsdt': CCSDTNumerics,
            'scgw_vertex': ScGWVertexNumerics, 'pbc_scgw': PeriodicScGWNumerics,
            'pbc_dlin': PeriodicDlinNumerics}

#: The chain's flat setting names (the keywords a `SurfaceSpec` row and the
#: chain's attributes use) and the field of `Numerics` each one is.
FLAT_FIELDS = {
    'basis': 'isdf.basis', 'auxbasis': 'isdf.auxbasis',
    'counts': 'isdf.counts', 'n_start': 'isdf.n_start',
    'radii': 'isdf.radii', 'fit': 'isdf.fit',
    'test_set': 'isdf.test_set', 'pivot_points': 'isdf.pivot_points',
    'pivot_points_per_atom': 'isdf.pivot_points_per_atom',
    'pivot_threshold': 'isdf.pivot_threshold',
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
    'qp_offdiagonal_at': 'qp.offdiagonal_at',
    'qp_switch': 'qp.switch',
    'qp_ks_block': 'qp.ks_block',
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
IDENTITY_EXCLUDED = (('isdf', 'runtime_radii'),
                     # the EE-CC3 blocking: memory layout, the same numbers at any block size
                     ('cc3', 'vir_block'), ('cc3', 'occ_block'), ('cc3', 'device'),
                     ('cc3', 'device_doubles'), ('cc3', 'diis_dir'), ('cc3', 't3_host_cache_gb'), ('cc3', 'cc2_on_device'),
                     # how many CC2 roots are solved: each converges to the same tolerance at any count
                     ('cc3', 'cc2_nroots'),
                     # dense or folded CC2 Lagrangian: the same numbers to the multiplier tolerance
                     ('cc3', 'cc2_route'))


def default_pivot_rule(per_atom=None, threshold=None):
    """The rule a default pivot count (an AO-product fit with pivot_points
    None) is resolved by, as `identity` writes it: the per-atom count and the
    fraction of `ao_product_fit.pivot_count`, the parent's density and the
    named levels' floors (`level_pivot_floor`). Written into the identity in
    place of None, so a change of these constants is a different calculation
    and a record written under another rule is refused. per_atom: the
    per-atom count the section asks for (`pivot_points_per_atom`), None the
    constant's; 200 writes the rule of the earlier default. threshold: the
    relative threshold that stops the pivot instead (`pivot_threshold`); the
    rule is then named by it, with the parent's density, and carries neither
    the per-atom count, the fraction nor the levels' floors."""
    if threshold is not None:
        return (f'threshold {float(threshold)!r} of the largest diagonal, '
                f'parent x{ISDF_PIVOT_PARENT_FACTOR}')
    if per_atom is None:
        per_atom = ISDF_PIVOT_POINTS_PER_ATOM
    floors = ','.join(f'{basis}:{level}={n}'
                      for basis in sorted(ISDF_GRID_PIVOTS_PER_ATOM)
                      for level, n in sorted(ISDF_GRID_PIVOTS_PER_ATOM[basis].items()))
    return (f'default {int(per_atom)}/atom, fraction {ISDF_PIVOT_FRACTION!r}, '
            f'parent x{ISDF_PIVOT_PARENT_FACTOR}, floors {floors}')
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
    cc3: CC3Numerics = field(default_factory=CC3Numerics)
    ccsdt: CCSDTNumerics = field(default_factory=CCSDTNumerics)
    scgw_vertex: ScGWVertexNumerics = field(default_factory=ScGWVertexNumerics)
    pbc_scgw: PeriodicScGWNumerics = field(default_factory=PeriodicScGWNumerics)
    pbc_dlin: PeriodicDlinNumerics = field(default_factory=PeriodicDlinNumerics)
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
        # a default count on the AO-product fit is the rule that resolves it
        # (`default_pivot_rule`), named, so 1x and 2x records never match
        for section in ('isdf', 'scf'):
            per_atom = values[section].pop('pivot_points_per_atom')
            threshold = values[section].pop('pivot_threshold', None)
            if (values[section]['test_set'] == ISDF_AO_PRODUCTS
                    and values[section]['pivot_points'] is None):
                values[section]['pivot_points'] = default_pivot_rule(
                    per_atom, threshold)
            elif per_atom is not None:
                values[section]['pivot_points_per_atom'] = per_atom
        for section, name, value in IDENTITY_OMITTED_AT:
            if values[section][name] == value:
                values[section][name] = None
        for section, name, value in IDENTITY_DROPPED_AT:
            if values[section][name] == value:
                values[section].pop(name)
        if not self.qp.places_offdiagonal:
            values['qp'].pop('offdiagonal_at', None)
            values['qp'].pop('ks_block', None)
        # the accuracy the continued self-energy's time grid is sized at is no
        # field: written where that route runs, so another accuracy is another
        # identity, and on no other route
        if self.qp.continued_points is not None:
            values['qp']['continued_tau_target'] = continued_tau_target(
                self.quadrature)
        for section, name in IDENTITY_AT_DEFAULT_OMITTED:
            default = getattr(SECTIONS[section](), name)
            if is_dataclass(default):
                default = asdict(default)
            if values[section][name] == default:
                values[section].pop(name)
        for section, name, held in NUMERICS_RETIRED:
            values[section][name] = held
        defaults = {name: asdict(SECTIONS[name]()) for name in NUMERICS_LATER_SECTIONS}
        for section, name in IDENTITY_EXCLUDED + IDENTITY_AT_DEFAULT_OMITTED:
            defaults.get(section, {}).pop(name, None)
        return record_hash({name: values[name] for name in IDENTITY_FIELDS
                            if name not in NUMERICS_LATER_SECTIONS
                            or values[name] != defaults[name]})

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
