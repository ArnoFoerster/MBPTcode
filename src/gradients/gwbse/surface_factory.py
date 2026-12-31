"""One entry point to a potential-energy surface, and the refusals that keep
two of them comparable.

A surface has two parts: the physics it declares (which functional E_0 is,
which state sits on it, which environment it stands in;
`src.Base.declaration.SurfacePhysics`) and the realization that computes it
(how chi0 is built, how the residues of the self-energy are taken, which
eigensolver runs, how the four-index integral is factorized, and which
orbitals carry an explicitly solved quasiparticle energy). Two surfaces of the
same physics and different realizations may be differenced; two of different
physics may not. Every realization choice is resolved at construction and
recorded on `surface.realization`, and a combination that has no realizing
class is refused by name rather than approximated by the nearest one. The
numerical choices are one `Numerics` (`numerics=`), handed whole to the
realizing class; each row declares the parts of it that class reads, and a
choice outside them is refused rather than dropped.

    surface = potential_energy_surface(mol, rhf, ground_state=GroundState('rpa', 'hf'),
                                       excitation=Excitation('singlet'))
    print(surface.describe())
    compare_surfaces(surface, other)     # PhysicsMismatch, or what differs

The call returns the realizing class's own instance (`RPABSESurface`,
`ExcitedStateChain`, `DenseBSESurface`, ...), not a wrapper.
"""
import functools
from dataclasses import dataclass, fields, replace
from typing import Optional, Tuple

import numpy as np

from src.Base.basis.ri_fallback import paired_auxbasis
from src.Base.numerics.constants import (BSE_SOLVERS, CONTINUATION_ROUTE,
                                         RESIDUE_ROUTES_ALL,
                                         ZERO_FREQUENCY_ROUTES,
                                         ISDF_AO_PRODUCTS,
                                         ISDF_DEFAULT_TEST_SET,
                                         OUTSIDE_TREATMENTS,
                                         SURFACE_GRID_ACCURACY)
from src.Base.numerics.numerics import (SECTIONS, Numerics, QPNumerics,
                                        require_same_section,
                                        required_numerics)
from src.Base.declaration import (ChargedExcitation, Excitation,
                                  PhysicsMismatch, QPStates, SurfacePhysics)
from src.environments.environment import environment_label
from src.Base.environment_seam import NoEnvironment, resolve_environment
from src.Base.geometry.geometry import elements_of
from src.Base.orbital_spaces import occupied_count
from src.Base.utils.timing import stage
from src.Base.factorization.ao_product_fit import level_pivot_floor
from src.Base.factorization.separable_ri import resolve_isdf_grid
from src.Base.utils.parallel.mpi_grid import lockstep_mean_field
from src.SingleReference.GW.qp_states import resolve_qp_states
from src.SingleReference.GW.sum_over_poles import compressible
from src.SingleReference.LinearResponse.casida import solver_choice
from src.SingleReference.LinearResponse.rpa_energy import (declared_ground_state,
                                                           ground_state_energy)
from src.gradients.gwbse.dense_surfaces import (DenseBSESurface, DenseRPASurface,
                                                QuasiparticleSurface)
from src.gradients.gwbse.df_excited_state import DFExcitedStateChain
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.reference_mean_field import converged_factory
from src.gradients.gwbse.rpa_bse_surface import (MeanFieldQPSurface, RPABSESurface,
                                                 RPAQPSurface)
from src.gradients.rpa.df_factorization import DFFactorization, df_auxbasis
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.factor_chain import FrozenFactorization
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.surface import driven_chain, ground_half, provides

#: How the polarizability is built. 'space-time' is the cubic imaginary-time
#: route, 'dense-qb' the quasi-boson route that holds the whole (pq|rs),
#: 'casida' the explicit particle-hole spectrum, 'imagfrequency' the
#: analytically continued imaginary-frequency route.
CHI0_ROUTES = ('casida', 'imagfrequency', 'space-time', 'dense-qb')

#: How the real-axis residues of Sigma^c are taken on the space-time route.
#: A backend picked per orbital at every geometry ('auto') is refused: a
#: surface whose residue backend can change along a walk is not one surface.
RESIDUE_ROUTES = tuple(r for r in RESIDUE_ROUTES_ALL
                       if r not in ('none', 'auto'))

#: How the four-index integral is represented.
FACTORIZATIONS = ('isdf', 'df', 'four-index')

#: Table key for "no state on E_0".
NO_EXCITATION = 'none'

#: The sections of `Numerics` the reference mean field is built on: the SCF's
#: route and convergence and the span it is solved in. The caller's
#: `scf_factory` realizes them, so every row accepts them and none hands them
#: on: the realizing class stands on the post-SCF choices alone.
MEAN_FIELD_SECTIONS = ('scf', 'span')

#: The parts of `Numerics` (a whole section, or 'section.name') every
#: space-time/ISDF row reads: the `isdf` section -- the interpolation grid,
#: the basis it is fitted in and the fit, whose realization `fit` ('rows': by
#: grid rows, no rank forming it whole, bitwise across rank counts and not
#: the replicated fit's bits) -- and the factors' layout: `sliced`, how they
#: are laid out over the ranks (each rank its grid rows; the numbers are the
#: whole layout's bit for bit), the row fit's tile edge and working set, and
#: the tiled intermediates' cap. Shared by every space-time/ISDF row, because
#: they all reach the same `FrozenFactorization`.
GRID_READS = frozenset({'isdf', 'layout.sliced', 'layout.fit_block',
                        'layout.fit_gb', 'layout.tile_gb'})

#: The walk's settings, which `relax` reads off the surface's own `Numerics`
#: (`surface_numerics`): read by every row whose surface holds one.
WALK_READS = frozenset({'walk'})

#: What `ExcitedStateChain` reads beyond the grid: the two imaginary-time
#: grids, the accuracy the ones left to size themselves are sized at and the
#: contour-deformation quadrature, the quasiparticle set and
#: its pole model (the set, its residues and its scissor are this entry
#: point's to resolve, `ROUTE_FIELDS`), the Casida step and its (A - B)
#: `probe`, and `bse.adjoint`, how the root's adjoint is realized (the same
#: surface either way; 'grid' forms no three-index block).
EXCITED_READS = frozenset({'quadrature.ntau_gw', 'quadrature.ntau_w',
                           'quadrature.tau_target', 'quadrature.nfreq_cd',
                           'quadrature.e_min_below_gap', 'qp', 'bse.nroots',
                           'bse.conv_tol', 'bse.probe', 'bse.adjoint'})

#: What a chain reads besides where it takes a self-energy on the space-time
#: grids of the imaginary axis (`space_time_reads`): the size of their two
#: axes, the accuracy an open one is sized at and the scale of the frequency
#: nodes.
AXIS_READS = frozenset({'quadrature.ntau_st', 'quadrature.nfreq_st',
                        'quadrature.tau_target', 'quadrature.w0_gl'})

#: What the rows with a Casida eigenproblem read besides: the eigensolver
#: (resolved here from the `solver` axis), the Davidson's cycle cap, guess
#: count and preconditioner, and `bse.track` -- None follows a BSE state's
#: root INDEX, a mode of ROOT_FOLLOWING the state
#: (`StateFollower.tracked_state`).
CASIDA_READS = frozenset({'bse.solver', 'bse.max_cycle', 'bse.guess_factor',
                          'bse.preconditioner', 'bse.track'})

#: What the dense quasi-boson BSE rows read: how a state is followed, by the
#: chain's rule (`DenseBSESurface`); their eigensolver is fixed and solves
#: every root.
DENSE_BSE_READS = frozenset({'bse.track'})

#: What `RPAGroundStateChain` reads beyond the grid. Its imaginary-time count
#: and its frequency quadrature are named apart from the GW ones: they
#: integrate different integrands and a single `ntau` would silently tie them
#: together. The accuracy a count left open is sized at is the one of every
#: time grid.
RPA_GROUND_READS = frozenset({'quadrature.ntau_rpa', 'quadrature.nfreq_rpa',
                              'quadrature.tau_target'})

#: What the cubic rows read: a charged state's (no Casida eigenproblem), and
#: a neutral excitation's.
CHAIN_QP_READS = GRID_READS | EXCITED_READS | WALK_READS
CHAIN_BSE_READS = CHAIN_QP_READS | CASIDA_READS
#: What the density-fitted excited-state row reads: the cubic row's choices
#: without a grid, and the auxiliary basis it fits in.
DF_CHAIN_BSE_READS = ((CHAIN_BSE_READS - GRID_READS)
                      | frozenset({'isdf.auxbasis', 'isdf.basis'}))
#: What the density-fitted dRPA ground-state row reads: the separable row's
#: choices without a grid, and the auxiliary basis it fits in.
DF_RPA_GROUND_READS = (RPA_GROUND_READS | WALK_READS
                       | frozenset({'isdf.auxbasis', 'isdf.basis'}))
#: The density-fitted excited-state rows' chi0 axis, by the chain's mode:
#: chi0 on the separable chain's time grid, or summed in frequency.
DF_CHI0_MODES = {'space-time': 'time_grid', 'imagfrequency': 'frequency'}
#: What a row with chi0 summed in frequency does not read of those: it has no
#: time grid to size or to count the points of, but a self-energy's
#: (`space_time_reads`).
TIME_GRID_READS = frozenset({'quadrature.tau_target', 'quadrature.ntau_gw',
                             'quadrature.ntau_w', 'quadrature.ntau_rpa'})

#: The fields this entry point resolves for the chain from its own axes
#: (`residues`, `solver`, `qp_states`): a caller's object may hold them at
#: their defaults, or at the value resolved, and nothing else.
ROUTE_FIELDS = ('qp.residue_route', 'bse.solver', 'qp.window', 'qp.scissor',
                'qp.select')

#: Combinations that have a class but cannot carry the declaration, with the
#: reason.
REFUSED_ROWS = {}


@dataclass(frozen=True)
class Realization:
    """How a surface computes what its `SurfacePhysics` declares, resolved.

    Not one field here is a request: `solver` is the eigensolver that will run,
    `grid` the interpolation grid that was looked up, `qp_explicit` the orbital
    indices the declaration came out as at the reference spectrum. A field that
    a route has no answer for is None (a mean-field surface has no residue
    backend, a dense one has no interpolation grid), and None is a difference
    like any other.

    outside_treatment: what the orbitals not in `qp_explicit` carry on the BSE
        diagonal. 'scissor' is one frozen shift per state, calibrated at the
        reference geometry on the explicitly solved roots
        (`GW.qp_states.calibrate_scissor`); 'mean-field' is the bare
        eigenvalue. The two cubic rows take the scissor (explicit inside the
        window, the frozen shift outside it); the dense quasi-boson rows record
        'mean-field' because they have no scissor. The two treatments are not
        the same surface, so `compare_surfaces` reports the field.

    The rank count is not a field: a surface carries no communicator and every
    rank reads the same numbers.
    """
    chi0: Optional[str]
    residues: Optional[str]
    solver: Optional[str]
    factorization: Optional[str]
    grid: Optional[str]
    qp_states: Optional[QPStates]
    qp_explicit: Optional[Tuple[int, ...]]
    outside_treatment: Optional[str]
    realizing_class: str

    def __post_init__(self) -> None:
        if self.outside_treatment not in OUTSIDE_TREATMENTS + (None,):
            raise ValueError(
                f'outside_treatment={self.outside_treatment!r} not in '
                f'{OUTSIDE_TREATMENTS}: what the orbitals outside the '
                f'quasiparticle set carry is part of the surface, so a row may '
                f'not invent a third answer for it.')


@dataclass(frozen=True)
class Row:
    """One line of the dispatch table.

    The first four fields are the key: the physics kind, the state's type,
    and the two realization axes that decide which class can compute it. The
    rest is what that class needs: the parts of `Numerics` it reads (`reads`,
    a whole section or 'section.name'; a field it does not read set away
    from its default is a TypeError naming both, the mean field's sections
    aside), the builder that maps this entry point's vocabulary onto its
    constructor, the options it takes that are no choice of `Numerics`
    (`options`, refused by name where it takes none), and the realization
    fields it fixes.
    """
    ground_state: str
    excitation: str
    chi0: str
    factorization: str
    cls: type
    reads: frozenset
    build: object
    options: frozenset = frozenset()
    qp_keyword: Optional[str] = None
    outside_treatment: Optional[str] = None
    reads_solver: bool = False
    reads_residues: bool = False
    isdf_grid: bool = False
    #: The only eigensolver this row has, where the class offers no choice.
    fixed_solver: Optional[str] = None
    #: False for a surface with no response function at all, whose chi0 and
    #: factorization are recorded as None rather than as what was asked for.
    post_scf: bool = True
    #: True where the class can stand on another surface's `Numerics`
    #: (`potential_energy_surface(settings=)`): E_0's chain of a record.
    reads_settings: bool = False

    def key(self):
        """The four-part table key, with '*' where the row takes any value."""
        return (self.ground_state, self.excitation, self.chi0,
                self.factorization)


@dataclass(frozen=True)
class Setup:
    """Everything a builder needs, with every realization choice already resolved."""
    mol: object
    scf_factory: object
    mf: object
    environment: object
    excitation: object
    numerics: Numerics
    options: dict
    counts: Optional[dict]
    n_start: Optional[int]
    qp_explicit: Optional[Tuple[int, ...]]
    solver: Optional[str]
    residues: Optional[str]
    qp_states: Optional[QPStates] = None
    settings: Optional[Numerics] = None


@functools.lru_cache(maxsize=1)
def realizing_classes():
    """The classes the table dispatches to."""
    return {'DenseBSESurface': DenseBSESurface,
            'DenseRPASurface': DenseRPASurface,
            'ExcitedStateChain': ExcitedStateChain,
            'DFExcitedStateChain': DFExcitedStateChain,
            'DFRPAGroundStateChain': DFRPAGroundStateChain,
            'MeanFieldQPSurface': MeanFieldQPSurface,
            'MeanFieldSurface': MeanFieldSurface,
            'QuasiparticleSurface': QuasiparticleSurface,
            'RPABSESurface': RPABSESurface,
            'RPAGroundStateChain': RPAGroundStateChain,
            'RPAQPSurface': RPAQPSurface}


def _shell_counts(counts):
    """A counts mapping as plain integers in shell order, for comparing two of them."""
    counts = dict(counts)
    return tuple((name, int(counts[name])) for name in sorted(counts))


def _grid_label(level, counts, n_start, radii):
    """The printable resolved grid: the level, its shell counts and its recipe."""
    if radii is not None:
        return 'radii given'
    if counts is None:
        return None
    shells = ','.join(f'{name}={n}' for name, n in _shell_counts(counts))
    named = '' if level is None else f'{str(level).upper()} '
    return f'{named}{shells} (n_start={1 if n_start is None else int(n_start)})'


def resolve_grid(mol, numerics):
    """(counts, n_start, label) for the ISDF rows: the grid this surface fits on.

    With nothing asked for the level is `SURFACE_GRID_ACCURACY`, resolved
    through `resolve_isdf_grid`, which refuses a basis or an element the shipped
    radii table has not got. The unoptimized 148-point default is never reached
    from here: a grid nobody optimized is a different factorization, not a
    coarse one.

    An explicit `counts`, `radii` or level (`numerics.isdf`) is honoured as
    given, and a `counts` that contradicts a named level is refused rather
    than resolved to either side (`separable_factors`' rule).
    """
    isdf = numerics.isdf
    basis = isdf.basis or mol.basis
    auxbasis = isdf.auxbasis or paired_auxbasis(basis)
    elements = elements_of(mol)
    counts, n_start = isdf.counts, isdf.n_start
    radii, level = isdf.radii, isdf.level
    if level is None and counts is None and radii is None:
        level = SURFACE_GRID_ACCURACY
    if level is not None:
        level_counts, level_n_start = resolve_isdf_grid(level, basis, elements,
                                                        auxbasis=auxbasis)
        if counts is not None and _shell_counts(counts) != _shell_counts(level_counts):
            raise ValueError(
                f'two grids asked for: counts {dict(sorted(dict(counts).items()))} '
                f'and the level (isdf.level, grid_accuracy) {level!r}, which is '
                f'{dict(sorted(level_counts.items()))} at {basis}. Pass one or '
                f'the other -- the level is not a hint that a count may '
                f'override, and every energy built on the grid not asked for '
                f'would be of a functional nobody requested.')
        counts = level_counts
        n_start = level_n_start if n_start is None else n_start
    return counts, n_start, _grid_label(level, counts, n_start, radii)


def space_time_reads(qp, route=None):
    """The quadrature fields the choices `qp` (`QPNumerics`) make a chain read
    for a self-energy on the space-time grids of the imaginary axis; none on
    the pole model with the tiers beyond its set.

    AXIS_READS: the continued self-energy and the one at zero frequency, and
    the conventional Pade solves the surface's energy stands on
    (`QuasiparticleSet.continuation_shifts`, `continued_set_solve`): the
    set's own on CONTINUATION_ROUTE, the outside curve's knots unless they
    are read off the continued self-energy, the adaptive selection's. The
    conventional solve reads its node count `npade` too; a continued
    self-energy has its own (`qp.continued_points`), and a vertical arm that
    solves every orbital again on such a surface (`StateManifold.ac_shifts`)
    takes the default count. route: {'section.name': value}, what an entry
    point was asked for in place of the field of `qp`."""
    route = route or {}
    residues = route.get('qp.residue_route', qp.residue_route)
    if (residues == CONTINUATION_ROUTE
            or (qp.outside_scissor != 'tiers' and qp.continued_points is None)
            or route.get('qp.select', qp.select) is not None):
        return AXIS_READS | {'quadrature.npade'}
    if qp.continued_points is not None or residues in ZERO_FREQUENCY_ROUTES:
        return AXIS_READS
    return frozenset()


def row_reads(row, numerics, route=None):
    """The parts of `numerics` `row` reads: `Row.reads`, and of a row that
    solves quasiparticles what their route reads (`space_time_reads`)."""
    if 'qp' in row.reads:
        return row.reads | space_time_reads(numerics.qp, route)
    return row.reads


def numerics_read_by(row, numerics, route=None):
    """`numerics` with every part `row` does not read (`row_reads`) at its
    default, the mean field's sections (MEAN_FIELD_SECTIONS) included: what
    the realizing class stands on, and what E_0 of a `SurfaceSpec` reads of
    the object its excited state is declared on. Built once, as a request (no
    provenance). route: the fields the entry point resolved
    (`space_time_reads`)."""
    default = Numerics()
    reads = row_reads(row, numerics, route)
    sections = {}
    for section, cls in SECTIONS.items():
        if section in reads:
            sections[section] = getattr(numerics, section)
            continue
        kept = {f.name: getattr(getattr(numerics, section), f.name)
                for f in fields(cls) if f'{section}.{f.name}' in reads}
        sections[section] = replace(getattr(default, section), **kept)
    return Numerics(**sections)


def chain_numerics(setup, row, route=None):
    """The one `Numerics` the realizing class of `row` stands on: what the
    row reads of the caller's object (`numerics_read_by`), its grid resolved
    to the counts and multi-start recipe `resolve_grid` gave (the level then
    None, so the object names one grid), and `route`, {'section.name':
    value}, the fields of ROUTE_FIELDS this entry point resolved from its
    axes. A route field the caller's object holds at neither its default nor
    the value resolved is refused: the axis and the object would ask for two
    calculations."""
    route = route or {}
    default = Numerics()
    given = setup.numerics
    for where in ROUTE_FIELDS:
        section, name = where.split('.')
        if not reads_field(row, where):
            continue
        held = getattr(getattr(given, section), name)
        resolved = route.get(where, getattr(getattr(default, section), name))
        if held != getattr(getattr(default, section), name) \
                and held != resolved:
            raise ValueError(
                f'numerics {where}={held!r}, and this entry point resolved '
                f'{resolved!r} from its axes (residues, solver, qp_states): '
                f'declare it there and leave {where} at its default')
    numerics = numerics_read_by(row, given, route)
    sections = {}
    if row.isdf_grid:
        sections['isdf'] = {'level': None, 'counts': setup.counts,
                            'n_start': setup.n_start}
    for where in ROUTE_FIELDS:
        section, name = where.split('.')
        if reads_field(row, where):
            sections.setdefault(section, {})[name] = route.get(
                where, getattr(getattr(default, section), name))
    return replace(numerics, **{
        section: replace(getattr(numerics, section), **values)
        for section, values in sections.items()})


def reads_field(row, where):
    """Whether `row` reads the field `where` ('section.name')."""
    return where in row.reads or where.split('.')[0] in row.reads


def excited_kwargs(setup, row):
    """The keywords `ExcitedStateChain` takes this entry point's realization
    through: its one `Numerics` (`chain_numerics`), a partition an earlier
    stage froze, and its factorization on the floor of its default pivot
    count (`pivot_floor_of`, `FrozenFactorization`): the count an earlier
    chain of the same walk grew to, so it is not grown again, or the floor
    the declared accuracy level carries.

    The explicit quasiparticle set goes in as `qp.window`, which accepts a
    sequence of orbital indices: the declaration resolved once, on the
    reference geometry's spectrum, and kept as those indices by every
    `refreeze` of the chain; `qp.scissor='calibrate'` is what makes the states
    INSIDE that set whose pole model is inadmissible take a frozen shift built
    at the reference geometry instead of a real-axis solve. The orbitals
    outside the set carry the chain's frozen scissor, the row's
    `outside_treatment`.
    """
    route = {'qp.residue_route': setup.residues}
    # A row with no Casida eigenproblem -- the charged surface -- resolves no
    # solver, and handing the chain None is not the same as not asking.
    if setup.solver is not None:
        route['bse.solver'] = setup.solver
    if row.qp_keyword is not None:
        route['qp.window'] = setup.qp_explicit
        route['qp.scissor'] = 'calibrate'
    if setup.qp_states is not None and setup.qp_states.kind == 'adaptive':
        # qp.window is then the candidates; the chain selects among them
        route['qp.select'] = setup.qp_states
    kw = {'numerics': chain_numerics(setup, row, route)}
    if 'qp_partition' in setup.options:
        kw['qp_partition'] = setup.options['qp_partition']
    floor = pivot_floor_of(setup, row)
    if floor is not None:
        kw['factorization'] = FrozenFactorization(
            setup.mol, kw['numerics'], pivot_floor=floor)
    return kw


def pivot_floor_of(setup, row):
    """The default pivot count the chain's factorization starts from: the
    count an earlier chain of the same walk grew to (option 'pivot_floor'),
    raised to the floor a named accuracy level carries
    (`ao_product_fit.level_pivot_floor`). `chain_numerics` hands the chain
    the level resolved to its counts, which carry no floor, so the declared
    level's floor travels here. Only a row with an ISDF grid fitting the
    AO products on the default count takes the level's floor: explicit
    counts, an explicit pivot count and a density-fitted factor take none.
    None where neither applies."""
    grown = setup.options.get('pivot_floor')
    isdf = setup.numerics.isdf
    level = (level_pivot_floor(setup.mol, isdf.level,
                              per_atom=isdf.pivot_points_per_atom)
             if row.isdf_grid and isdf.pivot_points is None
             and isdf.pivot_threshold is None
             and (isdf.test_set or ISDF_DEFAULT_TEST_SET) == ISDF_AO_PRODUCTS
             else None)
    if grown is None and level is None:
        return None
    return max(int(grown or 0), int(level or 0))


def excited_numerics(chain):
    """The grids and caps an `ExcitedStateChain` resolved, as numbers, and
    the realization of its adjoint; `track` where the state is followed by
    overlap, and the (A - B) probe where it is not the default."""
    out = {'ntau_gw': int(chain.ntau_gw), 'ntau_w': int(chain.ntau_w),
           'nfreq_cd': int(chain.conventions.nfreq_cd), 'n_poles': int(chain.n_poles),
           'sop_stride': chain.sop_stride, 'nroots': int(chain.nroots),
           'bse_conv_tol': float(chain.bse_conv_tol),
           'degeneracy_tol': float(chain.degeneracy_tol),
           'bse_adjoint': chain.bse_adjoint}
    if chain.track is not None:
        out['track'] = chain.track
    if chain.probe is not True:
        out['probe'] = chain.probe
    if chain.outside_scissor != 'tiers':
        out['outside_scissor'] = chain.outside_scissor
    if chain.qp_beyond_reach != 'explicit':
        out['qp_beyond_reach'] = chain.qp_beyond_reach
    if chain.qp_hamiltonian:
        out['qp_hamiltonian'] = True
    if chain.qp_offdiagonal is not None:
        out['qp_offdiagonal'] = chain.qp_offdiagonal
        out['qp_offdiagonal_eta'] = chain.qp_offdiagonal_eta
    if chain.qp_switch is not None:
        out['qp_switch'] = list(chain.qp_switch)
        out['qp_offdiagonal_eta'] = chain.qp_offdiagonal_eta
    if chain.qp_offdiagonal is not None or (chain.qp_hamiltonian and
                                            chain.qp_switch is not None):
        out['qp_offdiagonal_at'] = chain.qp_offdiagonal_at
    if chain.qp_ks_block is not None:
        out['qp_ks_block'] = list(chain.qp_ks_block)
    return out


def df_chi0(row):
    """The chain keyword of a density-fitted row: chi0 on the row's axis
    (`DF_CHI0_MODES`); none on a separable row."""
    return ({'chi0': DF_CHI0_MODES[row.chi0]} if row.factorization == 'df'
            else {})


def build_rpa_ground(row, setup):
    """E_HF + E_c^dRPA on the space-time chain: the separable factors, or on
    the 'df' row the density-fitted factor with chi0 on the row's axis.

    With `setup.settings` the chain stands on that object (E_0 of a record:
    the excited surface's), whose grid must be the one `numerics` resolves to.
    """
    numerics = chain_numerics(setup, row)
    if setup.settings is not None:
        require_same_section(numerics, setup.settings, 'isdf',
                             'the ground surface against the excited one')
        numerics = setup.settings
    chain = row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                    environment=setup.environment, numerics=numerics,
                    **df_chi0(row))
    return chain, {'ntau_rpa': int(chain.ntau),
                   'nfreq_rpa': int(len(chain.grid.omega_points))}


def build_rpa_bse(row, setup):
    """E_HF + E_c^dRPA + Omega_nu: the dRPA ground state and the BSE@GW state
    on it. On the 'df' row both halves stand on one density-fitted
    factorization, chi0 on the row's axis (`RPABSESurface` takes its halves'
    classes from it, `half_classes`)."""
    kw = excited_kwargs(setup, row)
    if row.factorization == 'df':
        kw['factorization'] = DFFactorization.of(
            setup.mol, kw['numerics'], **df_chi0(row))
    surface = row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                      environment=setup.environment,
                      state=setup.excitation.root - 1,
                      spin=setup.excitation.spin,
                      bse_tda=setup.excitation.kernel == 'bse-tda', **kw)
    return surface, excited_numerics(surface.excited)


def build_rpa_qp(row, setup):
    """E_HF + E_c^dRPA -/+ eps^QP_p, the charged state on the dRPA ground state.
    It follows its orbital by character (`_FollowsOrbital`): a walk on the
    declared index goes over to another ion where two orbitals swap."""
    nocc = setup.mol.nelectron // 2
    surface = row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                      environment=setup.environment,
                      state=setup.excitation.orbital - (nocc - 1),
                      equilibrium=setup.excitation.equilibrium, track=True,
                      **excited_kwargs(setup, row))
    return surface, excited_numerics(surface.excited)


def build_dft_qp(row, setup):
    """E_KS -/+ eps^QP_p, the charged state on the mean field's own energy,
    following its orbital as `build_rpa_qp`'s."""
    nocc = setup.mol.nelectron // 2
    surface = row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                      environment=setup.environment,
                      state=setup.excitation.orbital - (nocc - 1),
                      equilibrium=setup.excitation.equilibrium, track=True,
                      **excited_kwargs(setup, row))
    return surface, excited_numerics(surface.excited)


def build_excited_chain(row, setup):
    """E_KS + Omega: the mean field's own ground state with a BSE@GW state on it."""
    chain = row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                    environment=setup.environment,
                    state=setup.excitation.root - 1,
                    spin=setup.excitation.spin,
                    bse_tda=setup.excitation.kernel == 'bse-tda',
                    **excited_kwargs(setup, row))
    return chain, excited_numerics(chain)


def build_df_excited_chain(row, setup):
    """E_KS + Omega on the density-fitted factor (`DFExcitedStateChain`), chi0
    on the row's axis (`DF_CHI0_MODES`). A factorization an earlier chain
    grew (`pivot_floor`) is the separable chain's and is refused."""
    if setup.options.get('pivot_floor') is not None:
        raise ValueError('pivot_floor is the separable chain\'s grown pivot '
                         'count; the density-fitted factor has no grid')
    chain = row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                    environment=setup.environment,
                    state=setup.excitation.root - 1,
                    spin=setup.excitation.spin,
                    bse_tda=setup.excitation.kernel == 'bse-tda',
                    chi0=DF_CHI0_MODES[row.chi0],
                    **excited_kwargs(setup, row))
    return chain, excited_numerics(chain)


def build_dense_rpa(row, setup):
    """E_HF + E_c^dRPA on the dense quasi-boson route. It holds no settings
    but the orbital-response solve of its force (`numerics_read_by`) and, on
    the 'df' row, the auxiliary basis, read as `build_dense_bse` reads it, so
    E_0 and the excited surface above it fit in one basis."""
    kw = {}
    if reads_field(row, 'isdf.auxbasis') \
            and setup.numerics.isdf.auxbasis is not None:
        kw['auxbasis'] = setup.numerics.isdf.auxbasis
    return row.cls(setup.mol, setup.scf_factory,
                   numerics=numerics_read_by(row, setup.numerics), **kw), {}


def build_dense_bse(row, setup):
    """E_HF + E_c^dRPA + Omega_nu on the dense quasi-boson route.

    `filter_z=False` keeps the set this entry point resolved: the
    surface's own Z > 0.5 filter would re-decide it and the two routes would
    then be compared on two different quasiparticle sets. Every orbital of
    it carries the root of largest pole strength at the reference geometry,
    followed through its bracket everywhere else, never a satellite nearer
    the mean-field level and never the mean-field level itself.
    """
    variant = 'BSEtda@GW' if setup.excitation.kernel == 'bse-tda' else 'BSE@GW'
    kw = {} if 'eri_blocks' not in setup.options else {
        'eri_blocks': setup.options['eri_blocks']}
    if row.ground_state == 'dft' and row.factorization == 'df':
        # E_KS under the state: the post-SCF integrals are fitted as the
        # density-fitted chain fits its factors (`df_auxbasis`), the mean
        # field's J and K being its own
        kw['auxbasis'] = df_auxbasis(setup.mol, setup.numerics)
    elif reads_field(row, 'isdf.auxbasis') \
            and setup.numerics.isdf.auxbasis is not None:
        kw['auxbasis'] = setup.numerics.isdf.auxbasis
    if 'qp_mode' in setup.options:
        kw['qp_mode'] = setup.options['qp_mode']
    surface = row.cls(setup.mol, variant, setup.excitation.root - 1,
                      qp_orbs=setup.qp_explicit, filter_z=False,
                      scf=setup.scf_factory, spin=setup.excitation.spin,
                      numerics=numerics_read_by(row, setup.numerics),
                      ground=row.ground_state, **kw)
    return surface, {}


def build_dense_qp(row, setup):
    """E_HF + E_c^dRPA -/+ eps^QP_p on the dense quasi-boson route."""
    if setup.excitation.equilibrium:
        raise NotImplementedError(
            'ChargedExcitation(equilibrium=True) on the dense route: it is a '
            'gas-phase surface, and an equilibrium-solvated ion needs a '
            "continuum; use the isdf row, ('rpa', 'ChargedExcitation', "
            "'space-time', 'isdf').")
    kw = {}
    if reads_field(row, 'isdf.auxbasis') \
            and setup.numerics.isdf.auxbasis is not None:
        kw['auxbasis'] = setup.numerics.isdf.auxbasis
    surface = row.cls(setup.mol, setup.scf_factory,
                      charge_change=setup.excitation.charge_change,
                      screening='rpa', orbital=setup.excitation.orbital,
                      numerics=numerics_read_by(row, setup.numerics), **kw)
    return surface, {}


def build_mean_field(row, setup):
    """E_KS: the mean field's own energy, with no post-SCF step at all.

    The reference mean field travels with it so that reading the declaration
    off the surface does not converge a second SCF; in the gas phase it is
    also the surface's own mean field at the reference geometry, so E_0 there
    does not converge a third.
    """
    own = isinstance(resolve_environment(setup.environment), NoEnvironment)
    return row.cls(setup.mol, setup.scf_factory, mf=setup.mf,
                   environment=setup.environment, own=own,
                   numerics=setup.numerics), {}


@functools.lru_cache(maxsize=1)
def dispatch_table():
    """(ground-state kind, state type, chi0, factorization) -> the class that realizes it.

    A combination that is not here is refused by name: the nearest row is a
    different functional or a different approximation.
    """
    cls = realizing_classes()
    return (
        Row('rpa', NO_EXCITATION, 'space-time', 'isdf',
            cls['RPAGroundStateChain'],
            GRID_READS | RPA_GROUND_READS | WALK_READS,
            build_rpa_ground, isdf_grid=True, reads_settings=True),
        Row('rpa', NO_EXCITATION, 'space-time', 'df',
            cls['DFRPAGroundStateChain'], DF_RPA_GROUND_READS,
            build_rpa_ground, reads_settings=True),
        Row('rpa', NO_EXCITATION, 'imagfrequency', 'df',
            cls['DFRPAGroundStateChain'],
            DF_RPA_GROUND_READS - TIME_GRID_READS,
            build_rpa_ground, reads_settings=True),
        Row('rpa', NO_EXCITATION, 'dense-qb', 'four-index',
            cls['DenseRPASurface'], frozenset(), build_dense_rpa),
        Row('rpa', NO_EXCITATION, 'dense-qb', 'df',
            cls['DenseRPASurface'], frozenset({'isdf.auxbasis'}),
            build_dense_rpa),
        Row('rpa', 'Excitation', 'space-time', 'isdf',
            cls['RPABSESurface'], CHAIN_BSE_READS,
            build_rpa_bse, options=frozenset({'qp_partition', 'pivot_floor'}),
            qp_keyword='qp_window', outside_treatment='scissor',
            reads_solver=True, reads_residues=True, isdf_grid=True),
        Row('rpa', 'Excitation', 'space-time', 'df',
            cls['RPABSESurface'], DF_CHAIN_BSE_READS,
            build_rpa_bse, options=frozenset({'qp_partition'}),
            qp_keyword='qp_window', outside_treatment='scissor',
            reads_solver=True, reads_residues=True),
        Row('rpa', 'Excitation', 'imagfrequency', 'df',
            cls['RPABSESurface'], DF_CHAIN_BSE_READS - TIME_GRID_READS,
            build_rpa_bse, options=frozenset({'qp_partition'}),
            qp_keyword='qp_window', outside_treatment='scissor',
            reads_solver=True, reads_residues=True),
        Row('rpa', 'Excitation', 'dense-qb', 'four-index',
            cls['DenseBSESurface'], DENSE_BSE_READS, build_dense_bse,
            options=frozenset({'eri_blocks', 'qp_mode'}),
            qp_keyword='qp_orbs', outside_treatment='mean-field',
            fixed_solver='dense'),
        Row('rpa', 'Excitation', 'dense-qb', 'df',
            cls['DenseBSESurface'], DENSE_BSE_READS | {'isdf.auxbasis'},
            build_dense_bse, options=frozenset({'eri_blocks', 'qp_mode'}),
            qp_keyword='qp_orbs',
            outside_treatment='mean-field', fixed_solver='dense'),
        Row('rpa', 'ChargedExcitation', 'space-time', 'isdf',
            cls['RPAQPSurface'], CHAIN_QP_READS,
            build_rpa_qp, options=frozenset({'qp_partition'}),
            outside_treatment='mean-field', reads_residues=True,
            isdf_grid=True),
        Row('rpa', 'ChargedExcitation', 'dense-qb', 'four-index',
            cls['QuasiparticleSurface'], frozenset(), build_dense_qp,
            outside_treatment='mean-field'),
        Row('rpa', 'ChargedExcitation', 'dense-qb', 'df',
            cls['QuasiparticleSurface'], frozenset({'isdf.auxbasis'}),
            build_dense_qp, outside_treatment='mean-field'),
        Row('dft', NO_EXCITATION, '*', '*',
            cls['MeanFieldSurface'], frozenset(), build_mean_field,
            post_scf=False),
        Row('dft', 'Excitation', 'dense-qb', 'four-index',
            cls['DenseBSESurface'], DENSE_BSE_READS, build_dense_bse,
            options=frozenset({'eri_blocks', 'qp_mode'}),
            qp_keyword='qp_orbs', outside_treatment='mean-field',
            fixed_solver='dense'),
        Row('dft', 'Excitation', 'dense-qb', 'df',
            cls['DenseBSESurface'],
            DENSE_BSE_READS | {'isdf.auxbasis', 'isdf.basis'},
            build_dense_bse, options=frozenset({'eri_blocks', 'qp_mode'}),
            qp_keyword='qp_orbs', outside_treatment='mean-field',
            fixed_solver='dense'),
        Row('dft', 'Excitation', 'space-time', 'isdf',
            cls['ExcitedStateChain'], CHAIN_BSE_READS,
            build_excited_chain,
            options=frozenset({'qp_partition', 'pivot_floor'}),
            qp_keyword='qp_window',
            outside_treatment='scissor', reads_solver=True,
            reads_residues=True, isdf_grid=True),
        Row('dft', 'Excitation', 'space-time', 'df',
            cls['DFExcitedStateChain'], DF_CHAIN_BSE_READS,
            build_df_excited_chain, options=frozenset({'qp_partition'}),
            qp_keyword='qp_window', outside_treatment='scissor',
            reads_solver=True, reads_residues=True),
        Row('dft', 'Excitation', 'imagfrequency', 'df',
            cls['DFExcitedStateChain'], DF_CHAIN_BSE_READS - TIME_GRID_READS,
            build_df_excited_chain, options=frozenset({'qp_partition'}),
            qp_keyword='qp_window', outside_treatment='scissor',
            reads_solver=True, reads_residues=True),
        Row('dft', 'ChargedExcitation', 'space-time', 'isdf',
            cls['MeanFieldQPSurface'], CHAIN_QP_READS,
            build_dft_qp, options=frozenset({'qp_partition'}),
            outside_treatment='mean-field', reads_residues=True,
            isdf_grid=True),
    )


def excitation_key(excitation):
    """The table's name for the state on E_0."""
    if excitation is None:
        return NO_EXCITATION
    return type(excitation).__name__


def resolved_factorization(row, factorization):
    """The representation of (pq|rs) the row actually builds.

    `DenseRPASurface` and `QuasiparticleSurface` hold the exact tensor and take
    no auxiliary basis, so 'df' resolves to 'four-index' there rather than
    reporting a fit that never happened; a mean-field surface has no
    post-SCF integral to represent at all.
    """
    if not row.post_scf:
        return None
    if row.cls.__name__ in ('DenseRPASurface', 'QuasiparticleSurface'):
        return 'four-index'
    return factorization


def find_row(ground_state, excitation, chi0, factorization):
    """The one row that realizes this combination, or a ValueError listing them all."""
    key = (ground_state.kind, excitation_key(excitation), chi0, factorization)
    for row in dispatch_table():
        if all(b in (a, '*') for a, b in zip(key, row.key())):
            return row
    refusal = REFUSED_ROWS.get(key)
    if refusal is not None:
        raise ValueError(f'{key} is refused: {refusal}')
    rows = '\n'.join(f'    {r.key()} -> {r.cls.__name__}'
                     for r in dispatch_table())
    raise ValueError(
        f'no surface realizes {key} (ground state, state, chi0, '
        f'factorization). The combinations that have a class:\n{rows}')


def refuse_missing_adjoints(excitation, chi0, factorization=None):
    """evGW and the imaginary-frequency chi0 on the separable factors have no
    adjoint, and are refused here; on the density-fitted factor chi0 summed in
    frequency has one (`df_space_time_adjoint.df_chi0_direct_backward`).

    Neither is answered with a finite difference: a gradient that quietly costs
    6N energies and carries the step size as an error is a different object
    from the analytic one, and nothing downstream would say which it held.
    """
    if isinstance(excitation, Excitation) and excitation.qp == 'evgw':
        raise NotImplementedError(
            "Excitation(qp='evgw') has no adjoint: the eigenvalue-self-"
            'consistent quasiparticle energies re-enter the screening, and no '
            'reverse pass in src/gradients differentiates that fixed point. '
            "Only qp='g0w0' has one.")
    if chi0 == 'imagfrequency' and factorization != 'df':
        raise NotImplementedError(
            "chi0='imagfrequency' has no adjoint: the reverse pass in "
            'src/gradients/rpa/space_time_adjoint.py differentiates the '
            'imaginary-TIME polarizability, and the analytically continued '
            "imaginary-frequency chi0 has none. Use chi0='space-time', or "
            "factorization='df', on which chi0 summed in frequency has one.")


def refuse_residues_outside_validity(residues, states, eps, nocc):
    """A pole model is only defined where the pole condition admits the state.

    `compressible` is the wall both 'sop' and 'laplace' stand behind: a state
    within one particle-hole gap of the frontier has a compressible self-energy
    and a cubic residue route, a deeper one has neither. Refusing names the
    state and its reach instead of falling back to the explicit O(N^4) build,
    which would make the surface's cost and its error a function of the
    geometry.
    """
    if residues not in ('laplace', 'sop'):
        return
    eps = np.asarray(eps, float)
    out = [(p, compressible(float(eps[p]), eps, nocc)[1]) for p in states]
    worst = [(p, r) for p, r in out if r >= 1.0]
    if not worst:
        return
    named = ', '.join(f'orbital {p} at reach {r:.2f}' for p, r in sorted(
        worst, key=lambda pr: -pr[1]))
    raise ValueError(
        f"residues={residues!r} does not reach {named}: the compression "
        f'condition |omega_p - eps_q| < E_g is violated (reach >= 1 counts the '
        f'worst swept pole in units of the particle-hole gap), so no pole '
        f'model represents this state at any number of poles. Take '
        f"residues='explicit', or declare a state the model covers.")


def unread_fields(row, numerics, route=None):
    """['section.name', ...]: the fields `numerics` holds away from their
    defaults that `row` does not read (`row_reads`), the mean field's sections
    aside."""
    default = Numerics()
    reads = row_reads(row, numerics, route)
    out = []
    for section, cls in SECTIONS.items():
        if section in MEAN_FIELD_SECTIONS or section in reads:
            continue
        for f in fields(cls):
            where = f'{section}.{f.name}'
            if where not in reads and getattr(
                    getattr(numerics, section), f.name) != getattr(
                    getattr(default, section), f.name):
                out.append(where)
    return out


def refuse_unread_numerics(row, numerics, options, route=None):
    """A choice the realizing class does not read is a TypeError naming
    both: a field of `numerics` away from its default in a part the row does
    not read, or an option it does not take. route: the fields asked
    for by the entry point's own axes (`space_time_reads`)."""
    unread = unread_fields(row, numerics, route)
    if unread:
        accepted = ', '.join(sorted(row_reads(row, numerics, route))) or 'none'
        raise TypeError(
            f'{row.cls.__name__} does not read numerics '
            f'{", ".join(unread)}: the realization for {row.key()} reads '
            f'{accepted} (and the mean field\'s {", ".join(MEAN_FIELD_SECTIONS)}). '
            f'A setting a realization ignores is a setting the caller '
            f'believes is in force and is not.')
    foreign = sorted(set(options) - set(row.options))
    if foreign:
        accepted = ', '.join(sorted(row.options)) or 'none'
        raise TypeError(
            f'{row.cls.__name__} does not read {", ".join(foreign)}: the '
            f'realization for {row.key()} takes the options {accepted}. A '
            f'keyword a realization ignores is a setting the caller believes '
            f'is in force and is not.')


def refuse_exact_poles(factorization, environment):
    """The self-energy on the exact RPA poles (qp exact_poles) is built on the
    density-fitted factor in the gas phase alone."""
    if factorization != 'df':
        raise ValueError(f'qp exact_poles with factorization={factorization!r}: '
                         f"it needs the density-fitted factor "
                         f"(factorization='df')")
    if not isinstance(resolve_environment(environment), NoEnvironment):
        raise NotImplementedError('qp exact_poles in an environment: it is '
                                  'implemented in the gas phase alone')


def refuse_undeclared_state(excitation, mol):
    """Refuse a state no realization can honour as declared."""
    if isinstance(excitation, Excitation) and excitation.irrep is not None:
        raise NotImplementedError(
            f'Excitation(irrep={excitation.irrep!r}): no surface here selects '
            f'a root by irreducible representation; they follow a root by '
            f'index or by overlap. Select the irrep from the spectrum with '
            f'src.properties.characters and declare its root.')
    if isinstance(excitation, ChargedExcitation):
        nocc = mol.nelectron // 2
        occupied = excitation.orbital < nocc
        if occupied != (excitation.charge_change == -1):
            raise ValueError(
                f'ChargedExcitation(orbital={excitation.orbital}, '
                f'charge_change={excitation.charge_change}) disagrees with the '
                f'reference occupation: orbital {excitation.orbital} is '
                f'{"occupied" if occupied else "virtual"} at nocc={nocc}, so '
                f'the process is an '
                f'{"ionization (charge_change=-1)" if occupied else "attachment (charge_change=+1)"}.')


def declare_physics(surface, physics):
    """Check the realizing class's own declaration, or stamp one where it has none.

    A class that says what it computes is not relabelled: the two declarations
    are compared, and a disagreement means the dispatcher and the class
    describe different surfaces (e.g. an `Excitation(kernel='bse-tda')`
    answered by a chain that solves the full kernel). A class with no
    declaration of its own keeps the stamp, so `compare_surfaces` and
    `describe` work for it.
    """
    if getattr(type(surface), 'physics', None) is None:
        surface.physics = physics
        return
    own = surface.physics
    if own != physics:
        raise ValueError(
            f'{type(surface).__name__} declares {own.label()!r} with state '
            f'{own.excitation!r} in {own.environment}, and '
            f'{physics.label()!r} with state {physics.excitation!r} in '
            f'{physics.environment} was asked for. The realizing class and the '
            f'declaration describe different surfaces, so the number would be '
            f"one surface's under the other's name.")


def resolve_solver(solver, row, mf, excitation):
    """The eigensolver that will run, resolving 'auto' through `solver_choice`.

    The rule is `solver_choice`'s: dense while the Casida pair (A, B) fits in
    BSE_DENSE_MAX_GB. A row with no eigenproblem records None and refuses to be
    told one.
    """
    if solver not in BSE_SOLVERS:
        raise ValueError(f'solver {solver!r} not in {BSE_SOLVERS}')
    if not row.reads_solver:
        if solver != 'auto':
            raise TypeError(
                f'{row.cls.__name__} does not read solver={solver!r}: the '
                f'realization for {row.key()} has no Casida eigenproblem to '
                f'choose a solver for.')
        return None
    eps = np.asarray(mf.mo_energy, float)
    nocc = occupied_count(mf)
    n_ov = nocc * (len(eps) - nocc)
    tda = isinstance(excitation, Excitation) and excitation.kernel == 'bse-tda'
    return solver_choice(n_ov) if solver == 'auto' else solver


def resolve_residues(residues, row):
    """The residue backend the row will run, or None where it has none;
    `residues` None is `QPNumerics`' default route."""
    if residues is None:
        return QPNumerics.residue_route if row.reads_residues else None
    if residues not in RESIDUE_ROUTES:
        raise ValueError(f'residues {residues!r} not in {RESIDUE_ROUTES}')
    if residues == CONTINUATION_ROUTE and row.excitation != 'Excitation':
        raise TypeError(
            f'{row.cls.__name__} does not read residues={residues!r}: the '
            'analytic continuation solves the quasiparticle set of a neutral '
            "excitation's chain; a charged state's root is the contour's "
            "(residues 'sop', 'explicit' or 'laplace').")
    if residues in ZERO_FREQUENCY_ROUTES and row.excitation != 'Excitation':
        raise TypeError(
            f'{row.cls.__name__} does not read residues={residues!r}: the '
            'Hamiltonian at zero imaginary frequency is built by the chain of '
            "a neutral excitation; a charged state's root is the contour's "
            "(residues 'sop', 'explicit' or 'laplace').")
    if row.reads_residues:
        return residues
    if residues != 'explicit':
        raise TypeError(
            f'{row.cls.__name__} does not read residues={residues!r}: the '
            f'realization for {row.key()} takes no real-axis residues of the '
            f'self-energy.')
    return None


def resolve_states(qp_states, row, mol, mf, numerics, excitation,
                   carried=None):
    """(the spec the row honours, its explicit orbitals) at the reference spectrum.

    The set is decided once, here, on the reference mean field, and handed to
    the class as indices, so two routes that resolve the same declaration
    cannot run two different windows under one name. A row that has no
    set (a ground state, a single charged state) refuses a declaration it
    cannot honour rather than dropping it. carried: the declaration's set
    resolved at another surface of the calculation and matched to this mean
    field's orbitals, taken as it is (an adaptive set is selected, never
    carried); None resolves it here.
    """
    if row.qp_keyword is None:
        if qp_states != QPStates():
            raise TypeError(
                f'{row.cls.__name__} does not read qp_states={qp_states!r}: '
                f'the realization for {row.key()} has no quasiparticle SET -- '
                f'it solves the one orbital it is given, or none at all.')
        if isinstance(excitation, ChargedExcitation):
            return None, (int(excitation.orbital),)
        return None, None
    if qp_states.kind == 'adaptive' and row.qp_keyword != 'qp_window':
        raise ValueError(
            f"QPStates(kind='adaptive') selects the explicit set by an "
            f'analytic continuation on the cubic chain; {row.cls.__name__} '
            f'({row.key()}) is a reference route, and the reference solves '
            f'every state of its set explicitly.')
    if carried is not None:
        if qp_states.kind == 'adaptive':
            raise ValueError(
                "QPStates(kind='adaptive') is selected where its chain is "
                'built; a carried set is a resolved declaration')
        return qp_states, tuple(sorted(int(p) for p in carried))
    eps = np.asarray(mf.mo_energy, float)
    nocc = occupied_count(mf)
    resolved = resolve_qp_states(qp_states, eps, nocc, mol=mol,
                                 degeneracy_tol=numerics.qp.degeneracy_tol)
    return qp_states, resolved.explicit


def reference_mean_field(mol, scf_factory, environment, numerics):
    """The mean field every resolution above reads, built once, in the environment.

    A surface standing in an environment has the environment's ground state for
    its mean field, and the quasiparticle set, the pair count and the declared
    functional all follow from that spectrum rather than from the raw factory's.

    It is read before any surface exists, so a factory that hands back a mean
    field built but not run is converged here as well as inside the chain,
    over the same ranks (`converged_factory`). Under ranks its spectrum is
    locked to rank 0's before anything is decided from it, since a factory
    that converges its own does so on each rank alone. numerics: the run's
    Numerics, which the SCF is converged on. Clocked as `reference_scf`.
    """
    numerics = required_numerics(numerics, 'reference_mean_field')
    with stage(None, 'reference_scf'):
        mf = resolve_environment(environment, None).mean_field(
            mol, converged_factory(scf_factory, numerics), numerics)
        return lockstep_mean_field(mf)


def refuse_undeclared_functional(ground_state, mf):
    """Refuse a declaration the reference mean field does not carry.

    `GroundState('rpa', 'pbe0')` on a Hartree-Fock factory is a surface nobody
    can build: the double-counting term (E_x^HF - E_xc)[rho] is a property of
    the reference, so the declaration and the number would describe two
    different functionals.
    """
    carried = declared_ground_state(mf, ground_state.kind)
    if carried != ground_state:
        raise ValueError(
            f'{ground_state.label()} was declared, but the reference mean '
            f'field is {carried.xc.upper()} and carries {carried.label()}. '
            f'The exchange-correlation double counting is a property of the '
            f'reference, so the declaration and the number would be two '
            f'different functionals.')


def correlation_energy(surface):
    """E_c^dRPA as the realizing class computes it, at the reference geometry.

    The cubic chains report it directly; the dense quasi-boson surfaces read it
    off the RPA block they already hold, which is the same trace formula on the
    same reference.
    """
    mol, mf = surface.mean_field()
    ground = ground_half(surface)
    chain = surface if ground is None else ground
    return float(chain.correlation_energy(mol, mf))


def ground_state_terms(surface):
    """E_0 and its additive terms at the reference geometry.

    Through `ground_state_energy`, which takes the declaration and the mean
    field and reports E_ref, the exact-exchange double counting and E_c^dRPA
    separately, because an E_0 given as one number cannot be checked against
    another route's.
    """
    mol, mf = surface.mean_field()
    ground = surface.physics.ground_state
    if ground.kind == 'dft':
        return ground_state_energy(ground, mf, mol)
    return ground_state_energy(ground, mf, mol,
                               e_corr=correlation_energy(surface))


def describe(surface):
    """What this surface computes, what E_0 is worth at its geometry, and how.

    The E_0 terms are evaluated, not only named, so two surfaces whose E_0
    differ by E_c^dRPA show it.
    """
    physics = surface.physics
    e0 = ground_state_terms(surface)
    lines = [physics.label(),
             f'E_0 = {physics.ground_state.label()}',
             f'    {"total":<22s} {e0.total:.12f} Ha']
    for name in physics.ground_state.terms():
        lines.append(f'    {name:<22s} {e0.terms[name]:.12f} Ha')
    lines.append(f'state: {physics.excitation!r}')
    lines.append(f'environment: {physics.environment}')
    lines.append('realization:')
    for field in fields(Realization):
        lines.append(f'    {field.name:<22s} '
                     f'{getattr(surface.realization, field.name)!r}')
    lines.append('numerics:')
    for name in sorted(surface.numerics):
        lines.append(f'    {name:<22s} {surface.numerics[name]!r}')
    return '\n'.join(lines)


def potential_energy_surface(mol, scf_factory, *, ground_state, excitation=None,
                             environment=None, chi0='space-time',
                             residues=None, solver='auto',
                             factorization='isdf', qp_states=QPStates(),
                             numerics=None, mf=None, settings=None,
                             qp_explicit=None, **options):
    """The one way to build a potential-energy surface with its physics declared.

    ground_state/excitation/environment are the physics
        (`src.Base.declaration`): which functional E_0 is, which state sits on
        it, what it stands in. Two surfaces may be differenced only if these
        agree up to the excitation, which is what a gap or an IP is.
    chi0/residues/solver/factorization/qp_states are the realization: how the
        polarizability is built, how the self-energy's real-axis residues are
        taken (None: the route `numerics.qp.residue_route` names, by default
        the pole model of the scheme A_sw, where the row takes residues),
        which eigensolver runs, how
        (pq|rs) is represented, and which orbitals carry an explicitly solved
        quasiparticle energy.
    numerics: the one `Numerics` of the calculation (None: every choice at
        its default), handed whole to the realizing class as the part of it
        the row reads (`numerics_read_by`), with the grid and the route this
        entry point resolves (`chain_numerics`). A field the chosen
        realization does not read, set away from its default, is a TypeError
        naming both, because a choice that is silently dropped is a setting
        the caller believes is in force. The mean field's sections
        (MEAN_FIELD_SECTIONS) are the `scf_factory`'s and pass.
    **options are the row's options that are no choice of `Numerics`
        (`Row.options`: 'eri_blocks' and 'qp_mode' of the dense BSE rows, 'qp_partition' of
        the cubic ones, a partition an earlier stage froze); one the row does
        not take is a TypeError.
    mf: the reference mean field of `mol` in `environment` where another
        surface of the same declaration already converged it (the excited
        chain's `mf0` for the ground surface of a record); None converges it.
    settings: the `Numerics` of the excited surface E_0 is differenced with,
        for a ground row that has a chain (`Row.reads_settings`); the chain
        stands on that object and not on one rebuilt from keywords. Any other
        row is a TypeError.
    qp_explicit: the explicit orbitals (indices of `mf`) of the `qp_states`
        declaration resolved at another surface of one calculation and
        carried here by overlap (a scheme-B run, `photophysics.chain.
        CarriedQPSet`), in place of resolving it on this spectrum; None
        resolves it here.

    Returns the realizing class's own instance, carrying `physics`,
    `realization`, `numerics` and `describe()`. It carries no communicator:
    inside `with distributed(comm):` every rank builds it and the kernels it
    reaches divide their sweeps over the ranks.
    """
    if chi0 not in CHI0_ROUTES:
        raise ValueError(f'chi0 {chi0!r} not in {CHI0_ROUTES}')
    if factorization not in FACTORIZATIONS:
        raise ValueError(f'factorization {factorization!r} not in {FACTORIZATIONS}')
    physics = SurfacePhysics(ground_state, excitation,
                             environment_label(environment))
    refuse_missing_adjoints(excitation, chi0, factorization)
    refuse_undeclared_state(excitation, mol)
    row = find_row(ground_state, excitation, chi0, factorization)
    numerics = required_numerics(numerics, 'potential_energy_surface')
    if not isinstance(numerics, Numerics):
        raise TypeError(f'numerics is one Numerics, not a '
                        f'{type(numerics).__name__}: build it with Numerics(...) '
                        f'or numerics_of({{...}})')
    asked = {} if residues is None else {'qp.residue_route': residues}
    if qp_states is not None and qp_states.kind == 'adaptive':
        asked['qp.select'] = qp_states
    refuse_unread_numerics(row, numerics, options, asked)
    if numerics.qp.exact_poles:
        refuse_exact_poles(resolved_factorization(row, factorization),
                           environment)
    if settings is not None and not row.reads_settings:
        raise TypeError(f'{row.cls.__name__} does not stand on a given '
                        f'Numerics: only the dRPA ground chain does')
    if mf is None:
        mf = reference_mean_field(mol, scf_factory, environment, numerics)
    refuse_undeclared_functional(ground_state, mf)
    used_solver = resolve_solver(solver, row, mf, excitation)
    if residues is None and row.reads_residues:
        # the route the caller's numerics names (its default the pole model)
        residues = numerics.qp.residue_route
    used_residues = resolve_residues(residues, row)
    spec, explicit = resolve_states(qp_states, row, mol, mf, numerics, excitation,
                                    carried=qp_explicit)
    if qp_explicit is None and not numerics.qp.replaces_pole_model:
        # a declared set is refused beyond the pole model's reach (what
        # replaces the model has no such condition); a carried
        # one is the set of another surface of the calculation, and a member
        # the model no longer admits here takes the fallback route, as on a
        # refreeze (`qp_space_time.pole_model_route`)
        refuse_residues_outside_validity(used_residues, explicit or (),
                                         mf.mo_energy,
                                         occupied_count(mf))
    counts, n_start, grid = (resolve_grid(mol, numerics) if row.isdf_grid
                             else (None, None, None))
    setup = Setup(mol, scf_factory, mf, environment, excitation, numerics,
                  options, counts, n_start, explicit, used_solver, used_residues,
                  qp_states=spec, settings=settings)
    surface, resolved = row.build(row, setup)
    if spec is not None and spec.kind == 'admitted' and qp_explicit is None:
        # an admitted set is named before anything is solved: the reference
        # moves out what it finds no quasiparticle for (`demote_low_weight`);
        # a carried set was decided at its own reference and is solved as named
        held = driven_chain(surface)
        if hasattr(held, 'qp_low_weight_outside'):
            held.qp_low_weight_outside = True
    if spec is not None and spec.kind == 'admitted':
        # an admitted set that holds every orbital keeps its own rules: it
        # may lose members at the reference, an every-orbital set never does
        frozen = getattr(driven_chain(surface), 'conventions', None)
        if getattr(frozen, 'qp_every', None):
            frozen.set_up(qp_every=None)
    if (spec is not None and spec.kind not in ('admitted', 'adaptive')
            and numerics.qp.replaces_pole_model):
        # the pole condition defines the admitted set and the candidates of
        # an adaptive one; it says nothing of a set declared by name on a
        # self-energy without poles to admit
        frozen = getattr(driven_chain(surface), 'conventions', None)
        if frozen is not None:
            frozen.set_up(qp_as_named=True)
    declare_physics(surface, physics)
    surface.realization = Realization(
        chi0=chi0 if row.post_scf else None, residues=used_residues,
        solver=row.fixed_solver or used_solver,
        factorization=resolved_factorization(row, factorization),
        grid=grid, qp_states=spec, qp_explicit=explicit,
        outside_treatment=row.outside_treatment,
        realizing_class=type(surface).__name__)
    surface.numerics = resolved
    surface.describe = functools.partial(describe, surface)
    return surface


def compare_surfaces(a, b):
    """What two surfaces share and what they do not, or a `PhysicsMismatch`.

    A differing excitation is allowed: a gap and an ionization potential are
    differences of two states on one ground state. A differing ground-state
    functional or environment raises (E_c^dRPA is 6.3 eV on water/cc-pVDZ and
    does not cancel out of a difference that only one side carries).

    Realization differences are reported, not refused: a dense oracle and a
    cubic route are meant to be differenced.
    """
    for name, surface in (('a', a), ('b', b)):
        if not provides(surface, 'physics'):
            raise TypeError(
                f'{name} carries no declared physics: it was not built through '
                f'potential_energy_surface, so what its E_0 is cannot be read '
                f'off it and the comparison would be a guess.')
    if not a.physics.comparable_with(b.physics):
        raise PhysicsMismatch(a.physics, b.physics)
    names = [field.name for field in fields(Realization)]
    side_by_side = {name: (getattr(a.realization, name),
                           getattr(b.realization, name)) for name in names}
    return {'physics': (a.physics.label(), b.physics.label()),
            'ground_state': a.physics.ground_state,
            'environment': a.physics.environment,
            'excitation': (a.physics.excitation, b.physics.excitation),
            'realization': side_by_side,
            'realization_differs': [name for name in names
                                    if side_by_side[name][0] != side_by_side[name][1]]}
