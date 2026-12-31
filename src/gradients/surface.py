"""What a property routine is allowed to know about the electronic structure
underneath it.

A geometry optimization, a Huang-Rhys spectrum, an adiabatic singlet-triplet
gap or a Marcus rate needs the same four things from a method: the TOTAL energy
of one state as a function of the nuclei, its derivative, a way to rebuild
whatever the method froze at a reference geometry, and a name to print. Nothing
in that list mentions BSE@GW, a factorization, or even the existence of an
analytic gradient, which is why the protocol lives here rather than next to any
one chain.

TOTAL energy, never an excitation energy. Two states relax to different minima,
so E_0 does not cancel in an adiabatic gap and cannot be left out of the
surface; a method that reports Omega alone is not a surface.

REFREEZE BELONGS TO THE METHOD. Every cubic chain fixes discrete choices at a
reference geometry -- the quasiparticle set, the frame orientation, the
interpolation pair layout, the Newton branch, the residue backend -- because
each is a discontinuity in the surface otherwise. An optimizer that walks far
enough leaves the geometry those choices were made for, and the only honest
answer is to rebuild them at the new geometry and measure how far the minimum
moves. Only the method knows what it froze, so `refreeze` is its method and the
optimizer merely calls it.

ONE EVALUATION, HOWEVER MANY RANKS. Inside `with distributed(comm):` every rank
runs the property routine and the surface whole, and `evaluate` is where a
property routine hands a geometry to the surface: it locksteps the geometry on
the way in and the energy, force and diagnostics on the way out, so every rank
evaluates rank 0's geometry and every rank's next decision -- a step, a trust
radius, a convergence test -- is taken from rank 0's numbers.
"""
import functools
from abc import ABC, abstractmethod

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import HARTREE_TO_EV, NUCLEAR_FD_STEP
from src.Base.geometry.geometry import displaced
from src.Base.utils.finite_difference import central_differences
from src.Base.step_failed import StepFailed
from src.Base.utils.parallel.mpi_grid import agreed, lockstep
from src.SingleReference.GW.qp_states import CurveCrossesGap
from src.SingleReference.GW.real_screening import ResidueRefused


# ------------------------------------------------ the protocol vocabulary
# Protocol vocabulary a surface is driven through: which attribute selects its
# root, which half of a composed surface owns the spectrum, which root it
# followed to a geometry, and the walk's acceptance of a geometry.
#
# Here, below the property layer, because both a manifold in `src.gradients`
# and the property routines in `src.properties` drive a surface through it; a
# copy on either side would be two answers to which half owns the spectrum.

def root_attribute(surface):
    """The name of the attribute that selects `surface`'s root: its class's
    declared `ROOT_ATTR`.

    Declared, never guessed: the chains spell it differently -- `state` on the
    BSE chains, `root` on the downfolded ones -- and a fragment-diabatic
    surface's `state` names a diabat, not a root. A class that declares none
    (None, or no declaration) has no root to drive, and a declaration the
    instance does not carry is refused.
    """
    declared = getattr(type(surface), 'ROOT_ATTR', None)
    if declared is None:
        raise AttributeError(
            f'{type(surface).__name__} declares no root attribute, so the '
            f'manifold cannot tell which selects the state; declare '
            f'ROOT_ATTR = \'<name>\' on the class')
    if not hasattr(surface, declared):
        raise AttributeError(
            f'{type(surface).__name__}.ROOT_ATTR names {declared!r}, which '
            f'the instance does not have')
    return declared


def own_root_attribute(surface):
    """`root_attribute` where the class declares one, None where it does not.

    A composed surface may carry a root index of its own or none at all, and a
    caller has to set the one that exists without refusing the one that does not.
    """
    try:
        return root_attribute(surface)
    except AttributeError:
        return None


def driven_chain(surface):
    """The half of `surface` whose root attribute selects the state: the
    attribute its class declares as `DRIVEN_HALF`, else the surface itself.

    A COMPOSED surface holds its ground state in `ground` and its state in
    `excited` (`DRIVEN_HALF = 'excited'`). Driving the outer index alone moves
    nothing on the BSE surface, whose excitation is read from
    `excited.state`: every root then comes back as root 0, which on water is
    2.08 eV low and raises nothing anywhere. The half that owns the spectrum
    is the one to drive.
    """
    half = getattr(type(surface), 'DRIVEN_HALF', None)
    return surface if half is None else getattr(surface, half)


def adopt_admitted(surface, admitted):
    """`surface`, rebuilt from a record written before records kept whether
    its quasiparticle set is an admitted one (`qp_low_weight_outside`), takes
    `admitted` on its driven half: what the surface's declaration, or the
    surface it replaces, says. A surface whose record kept the flag, one
    without the flag, or `admitted` None is left as it is. Without it a
    resumed walk solves a failed group, a weak group or a lost branch as
    named instead of moving it out, as the walk it resumes did. Returns
    `surface`."""
    chain = driven_chain(surface)
    if admitted is not None and chain.__dict__.pop('qp_low_weight_unrecorded',
                                                   False):
        chain.qp_low_weight_outside = bool(admitted)
    return surface


def admitted_of(surface):
    """Whether `surface`'s driven half solves an admitted set
    (`qp_low_weight_outside`); None for a surface without one."""
    return getattr(driven_chain(surface), 'qp_low_weight_outside', None)


def ground_half(surface):
    """The ground-state half of a composed surface, the attribute its class
    declares as `GROUND_HALF`; None for a surface that is not composed."""
    half = getattr(type(surface), 'GROUND_HALF', None)
    return None if half is None else getattr(surface, half)


def followed_root(surface, mol):
    """The root `surface` followed at `mol`: the newest root-following entry
    evaluated nearest to `mol`, the constructor's `state` with none.

    An optimizer evaluates the steps it rejects too, so the LAST entry after a
    trust radius collapsed, or a geomeTRIC step it took back, is the root of a
    geometry the walk did not stay at. The walk returns a geometry it
    evaluated (geomeTRIC's up to the Angstrom round trip), so the nearest
    entry is that geometry's own. A surface that keeps no coordinates beside
    its log (`follow_coords`) is read at its last entry.
    """
    entry = followed_entry(surface, mol)
    # a charged surface logs the orbital it followed; its `state` stays declared
    if entry is None or 'index' not in entry:
        return int(surface.state)
    return int(entry['index'])


def followed_entry(surface, mol):
    """The root-following entry `followed_root` reads at `mol`, None for a
    surface that has none."""
    log = protocol_member(surface, 'follow_log') or []
    if not log:
        return None
    at = protocol_member(surface, 'follow_coords') or []
    if len(at) != len(log):
        return log[-1]
    here = np.asarray(mol.atom_coords(), float)
    far = [float(np.abs(np.asarray(c) - here).max()) for c in at]
    # the newest of the nearest: an entry evaluated twice at one geometry
    # keeps the later one
    return log[len(far) - 1 - int(np.argmin(far[::-1]))]


def tracking_text(entry):
    """One root-following entry as a walk prints it: the root (of a charged
    surface, the orbital and its match with the declared one), its overlap
    with the last committed step and with the start state, the band's weight
    of the start state and the band, where the entry has them."""
    if 'index' in entry:
        parts = [f'root {int(entry["index"])}']
    else:
        parts = [f'orbital {int(entry["orbital"])}',
                 f'match {float(entry["similarity"]):.3f}']
    step = entry.get('step', entry.get('weight'))
    if step is not None:
        parts.append(f'step {float(step):.3f}')
    if entry.get('anchor') is not None:
        parts.append(f'anchor {float(entry["anchor"]):.3f}')
    if entry.get('pair_weight') is not None:
        parts.append(f'pair {float(entry["pair_weight"]):.3f}')
    if entry.get('band'):
        parts.append(f'band {entry["band"]}')
    if entry.get('pair_kept'):
        parts.append('pair kept')
    for key in ('step_best', 'anchor_best'):
        if key in entry:
            parts.append(f'{key} {int(entry[key])}')
    return '  '.join(parts)


def character_text(entry):
    """The followed root's leading occupied-virtual pairs, 'H-1->L 0.71,
    H->L+1 0.20', from an entry's `character`; '' without one."""
    def level(k, name):
        return name if k == 0 else f'{name}{k:+d}'
    return ', '.join(f'{level(i, "H")}->{level(a, "L")} {w:.2f}'
                     for i, a, w in entry.get('character') or [])


def unwrapped(surface):
    """The surface a wrapper holds (`PotentialEnergySurface.inner`), else
    `surface` itself."""
    inner = protocol_member(surface, 'inner')
    return surface if inner is None else inner


def followed_spin(surface):
    """'singlet' or 'triplet', the spin of the excited state `surface`
    follows: its `spin`, read on the surface, on the surface a wrapper holds
    (`unwrapped`) and on the half that holds the state (`driven_chain`), the
    first of them that names one; None for a surface that follows no
    excited state of a declared spin (a ground state, a model)."""
    inner = unwrapped(surface)
    for s in (surface, inner, driven_chain(inner)):
        spin = getattr(s, 'spin', None)
        if isinstance(spin, str) and spin in ('singlet', 'triplet'):
            return spin
    return None


def commit(surface, mol):
    """Tell the state-following half of `surface` that a walk accepted `mol`
    (`PotentialEnergySurface.commit`); a surface that follows nothing ignores
    it."""
    protocol_member(driven_chain(unwrapped(surface)), 'commit')(mol)


def confirm(surface, mol):
    """Ask `surface` whether the walk's converged geometry `mol`, its last
    evaluation, stands on the state the walk followed: the flags
    ({'flag', 'message'} each) its `confirm(mol)` returns, empty for a
    surface without one. A flag says the walk must not report that minimum
    as converged (properties.optimize)."""
    return list(protocol_member(surface, 'confirm')(mol))


#: What a property may ask of a surface, by name, and what each name is: the
#: vocabulary of the ingredients a surface class declares it provides (its
#: class attribute `INGREDIENTS`, which `provides` reads). A method that
#: provides an ingredient is interchangeable with any other that does
#: (GW-BSE, ADC); one that lacks it is refused by name at the call that needs
#: it (`require`), never by a type check deeper down.
INGREDIENT_DOCS = {
    'mean_field': 'mean_field(mol, mf) -> (mol, mf), the mean field its energy '
                  'is evaluated on',
    'energy': 'energy(mol, mf) -> (E_0 + Omega, E_0, Omega) of an excited '
              'state, off one evaluation',
    'excitation': 'excitation(mol, mf) -> Omega, an excited state\'s '
                  'excitation energy',
    'excited_states': 'excited_states(mol, mf) -> (omega, X, Y, nocc), every '
                      'excited state solved at a geometry',
    'state_specific_correction': 'a classical state-specific term '
                                 '(scheme B) at a geometry',
    'to_record': 'to_record() -> the record a checkpoint restores it from',
    'physics': 'physics, its declared `SurfacePhysics`',
    'conventions': 'conventions, the frozen conventions of a cubic chain',
    'qp_set': 'qp_set, the explicitly solved quasiparticle set of a dense '
              'surface',
    'phase': 'phase(name), the stage timer of a chain',
    'shared_forward': 'shared_forward(mol, mf), a forward shared below the '
                      'Casida step',
    'spin_view': 'spin_view(spin, state), the same chain for another spin '
                 'or root',
    'composed': 'composed, True where the total is E_0 + Omega of its two '
                'halves (`composed_force`), which a manifold assembles itself',
    'solver_used': 'solver_used(n_ov), the eigensolver a chain resolves',
    'spin': 'spin, the spin of the states a chain solves',
    'diagnostics': 'diagnostics(mol, mf=None, posteriori=False) -> {record '
                   'field: value}, the method\'s own bookkeeping of its state '
                   'at mol that a record carries beside the energies',
    'scf_flags': 'scf_flags, the mean fields it read with |F_ia| above '
                 'scf_force_tol, warned about and carried on',
    'coupling': 'coupling(m, n) -> (d_mn (natm, 3) in 1/Bohr, diagnostics), '
                'the derivative coupling between two states of one evaluation',
    'hessian': 'hessian(mol=None, mf=None) -> (d2E/dR dR as (natm, natm, 3, '
               '3), E, diagnostics), the analytic nuclear Hessian',
    'hessians': 'hessians(mol, responses) -> {response: what hessian gives}, '
                'the analytic Hessians with a solvent\'s slow charges held '
                '(\'fast\') and following (\'equilibrium\')',
    'force_integrals': 'force_integrals(mol=None, mf=None), refuses a mean '
                       'field whose integrals its force cannot differentiate, '
                       'before any post-SCF step',
}


class MissingIngredient(TypeError):
    """A property asked a surface for an ingredient (`INGREDIENT_DOCS`) its method
    does not provide."""


def provides(surface, ingredient):
    """Whether `surface` provides `ingredient`, one of `INGREDIENT_DOCS`; a
    name outside the vocabulary is a programming error and refused."""
    if ingredient not in INGREDIENT_DOCS:
        raise ValueError(f'{ingredient!r} is not a surface ingredient '
                         f'({", ".join(sorted(INGREDIENT_DOCS))})')
    declared = getattr(type(surface), 'INGREDIENTS', None)
    if declared is not None:
        # a surface class declares what it provides; an instance still has to
        # hold it (an attribute set by one constructor branch only)
        return ingredient in declared and hasattr(surface, ingredient)
    return hasattr(surface, ingredient)


def require(surface, ingredient, where):
    """`surface`'s `ingredient`, or `MissingIngredient` naming the surface's
    class, the ingredient and what `where` needed it for."""
    if not provides(surface, ingredient):
        raise MissingIngredient(
            f'{type(surface).__name__} provides no {ingredient} '
            f'({INGREDIENT_DOCS[ingredient]}), which {where} needs')
    return getattr(surface, ingredient)


class PotentialEnergySurface(ABC):
    """One state's total energy over the nuclei, and the conventions behind it.

    `mol0` is the reference geometry the frozen conventions were chosen at.

    `mean_field(mol) -> (mol, mf)` IS THE ACCESSOR for the mean field a surface
    evaluates its energy on, and the only one a property routine may use --
    through `surface_mean_field` below, which is what `vibronic` and
    `FiniteDifferenceGradient` call. When the surface stands in an environment
    that mean field is the environment's ground state: PCM at the static
    dielectric constant for a continuum, the classical charges in h_core for a
    point-charge field. Every surface that a property routine asks for its
    mean field owes this accessor, a gas-phase one returning its factory's
    mean field; there is no fallback to `scf_factory`.

    Three class attributes declare how a manifold or a coupling drives the
    surface (`root_attribute`, `driven_chain`, `ground_half` above):
    `ROOT_ATTR`, the attribute that selects its root (absent or None: it has
    none), `DRIVEN_HALF`, the attribute holding the half that owns the
    spectrum on a composed surface (absent or None: the surface itself), and
    `GROUND_HALF`, the one holding its ground-state half.

    `scf_factory(mol) -> mf` IS NOT PART OF THIS PROTOCOL. It is the raw user
    function each surface keeps so that `refreeze` and a displaced geometry can
    rebuild themselves, and a solvated surface's own mean field is NOT that one
    -- the dRPA ground state of water/cc-pVDZ B3LYP in PCM(1.78/78.39) sits
    0.2385 eV away from it. For a gradient the factory must converge the ORBITAL
    gradient to ~1e-11, since the Lagrangian assumes the occupied-virtual Fock
    block vanishes.

    THE BASE CLASS EVERY SURFACE INHERITS: `total_energy`, `total_gradient`,
    `refreeze`, `label`, `identity` and `mean_field` are abstract, so a
    surface that lacks one fails when it is created, not at the call deep
    inside a walk that needs it. `evaluate` is the one evaluation a property
    routine hands a geometry to (`evaluate` below), inherited.

    A class that mixes parts in lists `PotentialEnergySurface` LAST among its bases, so the
    methods its parts define come before the abstract ones in its MRO.

    WHAT A WALK ASKS OF EVERY SURFACE, declared here with the answers of a
    surface that follows no state: `inner`, the surface a wrapper holds (a
    restraint, say), None for one that wraps nothing; `follow_log` and
    `follow_coords`, the root-following entries and where each was evaluated
    (`followed_root`); `commit(mol)`, a walk accepted `mol`; `confirm(mol)`,
    the flags that refuse a converged minimum; `flags_at(mol)`, the numerical
    flags raised at `mol`; `qp_growth`, what a grow-only refreeze added to an
    adaptive explicit set. A wrapper forwards each to its `inner`.
    """

    #: The surface a wrapper holds; None for one that wraps nothing.
    inner = None
    #: Root-following entries and the coordinates each was evaluated at.
    follow_log = ()
    follow_coords = ()
    #: What a grow-only refreeze did to an adaptive explicit set; None for a
    #: surface without one.
    qp_growth = None

    #: The ingredients (`INGREDIENT_DOCS`) a class provides, declared on the
    #: class: `provides` reads this. `mean_field` is one of the abstract
    #: members, so every surface has it.
    INGREDIENTS = frozenset({'mean_field'})

    @abstractmethod
    def total_energy(self, mol=None, mf=None):
        """Total energy of THIS state in Hartree, at `mol` or at the reference."""

    @abstractmethod
    def total_gradient(self, mol=None, mf=None):
        """(dE/dR of shape (natm, 3), E, diagnostics), everything in Hartree."""

    @abstractmethod
    def refreeze(self, mol, mf=None):
        """The same surface with every frozen convention rebuilt at `mol`;
        mf: the mean field at `mol` where the caller holds one, which a
        surface whose conventions stand on a mean field builds on (a factor
        chain) instead of converging its own."""

    @abstractmethod
    def label(self):
        """A short name for the state and the method, for logs and records."""

    @abstractmethod
    def identity(self):
        """What a force of this surface is a force of, as a record
        (`surface_identity`): two forces at one geometry belong to one
        surface exactly when their identities agree; None for a surface that
        freezes nothing."""

    @abstractmethod
    def mean_field(self, mol=None, mf=None):
        """(mol, mf): the mean field the energy is evaluated on."""

    def evaluate(self, mol, mf=None):
        """(dE/dR, E, diagnostics) at `mol`, rank 0's on every rank."""
        return evaluate(self, mol, mf)

    def commit(self, mol):
        """A walk accepted `mol`; a surface that follows nothing ignores it."""

    def confirm(self, mol):
        """Flags ({'flag', 'message'} each) that say the walk's converged
        geometry `mol` is not on the state it followed; none by default."""
        return []

    def flags_at(self, mol):
        """Names of the numerical flags raised at `mol`; none by default."""
        return []

    def pin_qp_switches(self, mol):
        """The quasiparticle switches the evaluation at `mol` made, each
        branch then pinned (followed without a switch) for the walk to
        evaluate its last accepted geometry on; none by default."""
        return []

    def lose_qp_branches(self, mol):
        """The followed quasiparticle branches the evaluation at `mol` lost
        with no quasiparticle left, each orbital then moved outside the set
        by the refreeze the walk makes at its last accepted geometry; none
        by default."""
        return []

    def qp_switches_at(self, mol):
        """The quasiparticle switches the evaluation at `mol` made, read
        and left as they are (nothing pinned, nothing dropped): what a walk
        records where a switch stands at the geometry a surface was rebuilt
        at (`properties.optimize.walk_evaluate`); none by default."""
        return []


def protocol_member(surface, name):
    """`surface`'s member `name` of what a walk asks of a surface (declared
    on `PotentialEnergySurface`), the base class's default where `surface`
    has none (or holds None for it): the one place a walk reads these
    members, so an object that is not a `PotentialEnergySurface` (a model, a
    bare test object, no surface at all) answers as a surface that follows
    nothing."""
    if name not in WALK_MEMBERS:
        raise ValueError(f'{name!r} is not a walk member ({", ".join(WALK_MEMBERS)})')
    own = getattr(surface, name, None)
    if own is not None:
        return own
    default = getattr(PotentialEnergySurface, name)
    return functools.partial(default, surface) if callable(default) else default


def _scalar(x):
    """Whether `x` is one finite real number (an excitation energy, not a
    pair of them or None)."""
    try:
        return np.ndim(x) == 0 and x is not None and bool(np.isfinite(x))
    except TypeError:
        return False


def reference_crossed(omega, lowest=None):
    """{'omega', 'omega_lowest'} (Ha) where an excitation energy is below
    zero -- the followed root's `omega`, or `lowest`, the lowest root of the
    spin it was solved in, where known -- warned about and flagged
    'reference_crossed'; else None. A state below the ground state it is an
    excitation of means the geometry is past a crossing with that ground
    state (S1/S0), where the single-reference ground state is no longer the
    lowest: the energy is kept (refuse inputs, warn numerics), and a singlet
    walk ends there (`properties.optimize.ReferenceCrossed`); a triplet walk
    goes on, flagged (`properties.optimize.TripletBelowReference`)."""
    omega = float(omega)
    low = float(lowest) if _scalar(lowest) else None
    if not (omega < 0.0 or (low is not None and low < 0.0)):
        return None
    flag('reference_crossed',
         f'an excitation energy is below the ground state it stands on '
         f'(followed root {omega * HARTREE_TO_EV:+.4f} eV'
         + ('' if low is None else
            f', lowest root {low * HARTREE_TO_EV:+.4f} eV')
         + '): past a crossing with the ground state, where the single-'
         'reference ground state is no longer the lowest; the energy is '
         'kept', RuntimeWarning, stacklevel=3)
    return {'omega': float(omega), 'omega_lowest': low}


def composed_force(ground, level, sign=1.0, name='omega', **extra):
    """(dE/dR, E, diagnostics) of E = E_0 + sign * L: a ground state and a
    level on it -- an excitation Omega (sign +1) or a quasiparticle eps^QP
    (sign -1 for E^(N-1), +1 for E^(N+1)) -- composed into one force, the one
    place a surface or a manifold adds the two.

    ground: (dE_0/dR, E_0, its diagnostics); level: (dL/dR, its diagnostics),
    L read off them as `name` unless `extra` gives it. The diagnostics are the
    level's, with E_0 (`e_0`), E_c and the terms of E_0 where the ground's
    carry them, L under `name`, the largest component of each force and
    `extra`.
    """
    g_0, e_0, d_0 = ground
    g_l, d_l = level
    value = float(extra.pop(name) if name in extra else d_l[name])
    return (np.asarray(g_0) + sign * np.asarray(g_l), e_0 + sign * value,
            dict(d_l, e_0=e_0, e_c=d_0.get('e_c'), e0_terms=d_0.get('e0_terms'),
                 grad_ground_max=float(np.abs(g_0).max()),
                 **{name: value, f'grad_{name}_max': float(np.abs(g_l).max())},
                 **extra))


#: What a walk asks of every surface (`PotentialEnergySurface`).
WALK_MEMBERS = ('inner', 'follow_log', 'follow_coords', 'qp_growth', 'commit',
                'confirm', 'flags_at', 'pin_qp_switches', 'lose_qp_branches',
                'qp_switches_at')


class FiniteDifferenceGradient(PotentialEnergySurface):
    """A gradient for an ENERGY-ONLY surface, by central differences.

    The solvated chain is the case this exists for: its cavity moves with the
    atoms, its reverse pass does not carry that motion, and returning the
    gas-phase force would be wrong by the entire reaction-field response while
    looking perfectly reasonable. Differencing the energy is exact instead --
    every displaced geometry rebuilds its own cavity -- and it is the reference
    an analytic term has to reproduce.

    IT COSTS 6 natm ENERGIES PER GRADIENT (one displaced pair per Cartesian
    component) plus one at the reference point, each with its own SCF. That is
    a few hundred BSE@GW evaluations for a geometry optimization of anything
    past a handful of atoms, so it is a validation route and a last resort, not
    a way to run production.

    `h` is a Bohr displacement. The two-point difference has an O(h^2)
    truncation error and an O(eps/h) noise floor from the energy's own
    convergence, so a mean field converged to 1e-14 supports 1e-3 comfortably
    and a loose one does not.

    `map_fn` takes `map`'s signature and runs the 6 natm displaced energies:
    the default evaluates them in order in this process; a process pool or
    `functools.partial(mpi_grid.mpi_map, comm=comm)` spreads them over ranks,
    since no displaced energy depends on another. The wrapped surface must
    not itself distribute over the same communicator (see `mpi_map`).
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'mean_field'})

    def __init__(self, surface, h=NUCLEAR_FD_STEP, map_fn=None):
        self.surface, self.h, self.map_fn = surface, h, map_fn

    @property
    def mol0(self):
        return self.surface.mol0

    def scf_factory(self, mol):
        return self.surface.scf_factory(mol)

    def mean_field(self, mol=None, mf=None):
        """(mol, mf) from the WRAPPED surface, never from this wrapper's factory.

        The solvated chain is the case: its mean field is the PCM one, and a
        record built from `scf_factory` would carry the bare one under a
        solvated energy.
        """
        mol = self.surface.mol0 if mol is None else mol
        return mol, (surface_mean_field(self.surface, mol) if mf is None else mf)

    def total_energy(self, mol=None, mf=None):
        """The wrapped surface's energy, unchanged."""
        return self.surface.total_energy(mol, mf)

    def total_gradient(self, mol=None, mf=None):
        """(dE/dR, E, diagnostics) with dE/dR differenced, not differentiated.

        EVERY DISPLACED ENERGY IS LEFT TO BUILD ITS OWN MEAN FIELD. Handing it
        `scf_factory`'s would difference a gas-phase surface under a solvated
        reference energy -- 0.24 eV apart on water in PCM -- which is not a
        derivative of anything.
        """
        mol = self.surface.mol0 if mol is None else mol
        e0 = self.surface.total_energy(mol, mf)
        crd = np.asarray(mol.atom_coords())

        def displaced_energy(job):
            (ia, x), sign = job
            d = np.zeros((mol.natm, 3))
            d[ia, x] = sign * self.h
            return self.surface.total_energy(displaced(mol, d, crd))

        # The 6 natm displaced energies are independent; the pair of one
        # component is differenced afterwards.
        slopes, _ = central_differences(
            displaced_energy, [(ia, x) for ia in range(mol.natm)
                               for x in range(3)], self.h, signs=(-1.0, 1.0),
            runner=map if self.map_fn is None else self.map_fn)
        return (np.array(slopes, float).reshape(mol.natm, 3), e0,
                {'fd_step': self.h})

    def refreeze(self, mol, mf=None):
        """Refreeze the wrapped surface and keep differencing it."""
        return FiniteDifferenceGradient(self.surface.refreeze(mol, mf=mf), self.h,
                                        map_fn=self.map_fn)

    def identity(self):
        """None: a differenced surface's forces are told apart by nothing
        of their own."""
        return None

    def label(self):
        return f'{self.surface.label()} [finite difference, h = {self.h} Bohr]'


def surface_mean_field(surface, mol):
    """The mean field `surface` itself evaluates at `mol`, through `mean_field`.

    THE PROTOCOL'S ACCESSOR IS `mean_field(mol) -> (mol, mf)`; `scf_factory` is
    the raw user factory and is not part of the protocol. A surface standing in
    an environment builds its mean field THROUGH it -- PCM at the static
    dielectric for a continuum, the classical charges in h_core for a point-
    charge field -- so the factory's is a different surface. Measured on
    water/cc-pVDZ B3LYP in PCM(1.78/78.39), the dRPA ground state is
    -76.31502422 Ha on its own mean field and -76.30626038 Ha on the factory's,
    0.2385 eV apart; a record, an off-diagonal energy or a reorganization
    energy built from the second is not on the surface the optimizer relaxed.
    """
    return require(surface, 'mean_field', 'surface_mean_field')(mol)[1]


def lockstep_geometry(mol):
    """`mol` at rank 0's nuclear coordinates, written into it where this rank's
    differ; `mol` is returned.

    The geometry is the one input of a surface evaluation that no kernel
    locksteps: the SCF, the collocation and every integral derivative read the
    nuclei straight off the Mole, so a rank whose optimizer arithmetic moved a
    coordinate by one ulp would evaluate a different molecule and add its
    partials to everyone's reductions -- measured on water/cc-pVDZ with the
    SCF converged over two ranks, the BSE@GW force then moves 8.7e-9 Ha/Bohr
    on every rank, rank 0 included. Written in Bohr, so the repaired Mole's
    `unit` is 'Bohr' and its coordinates are rank 0's to the bit. Serially,
    and on every rank that already agrees, the Mole is not touched.
    """
    coords = mol.atom_coords()
    locked = lockstep(coords.copy())
    if not np.array_equal(locked, coords):
        mol.set_geom_(locked, unit='Bohr')
    return mol


#: The failures of one evaluation, or of a surface's rebuild, that belong to
#: the geometry: a step that went too far (`StepFailed`), a singular solve, and
#: the two refusals the geometry alone can bring on, an outside curve that
#: crosses the gap (CurveCrossesGap) and a residue the backend cannot serve
#: (ResidueRefused). A caller may answer them; anything else is a defect or a
#: refused input. Under ranks each is one event on every rank
#: (`mpi_grid.agreed`).
NUMERICAL_FAILURES = (StepFailed, ArithmeticError, np.linalg.LinAlgError,
                      CurveCrossesGap, ResidueRefused)


def refrozen_at(surface, mol):
    """`surface.refreeze(mol)`, a numerical failure of it on every rank alike
    (`NUMERICAL_FAILURES`)."""
    return agreed(surface.refreeze, mol, events=NUMERICAL_FAILURES)


def evaluate(surface, mol, mf=None):
    """(dE/dR, E, diagnostics) of `surface` at `mol`: rank 0's on every rank.

    THE BOUNDARY BETWEEN A PROPERTY ROUTINE AND THE KERNELS. The geometry is
    locked to rank 0's on the way in (`lockstep_geometry`) and the result on
    the way out: the kernels hand every rank the same bits, but the pieces a
    surface adds on its own -- the mean-field force, a dense eigensolve, a sum
    of two chains -- carry each node's last bits, and an optimizer stepping on
    those would take a different step on every node. One `lockstep` of the
    result makes the walk that follows one walk. Serially both are no-ops and
    this is `surface.total_gradient(mol, mf)`. A numerical failure
    (`NUMERICAL_FAILURES`) is raised on every rank or on none, as
    `RanksDisagree` where the ranks did not raise the same.

    `mf` is handed through untouched: a chain locks a given mean field to rank
    0's orbitals itself (`FactorChain.mean_field`), and whatever a surface
    forms from one it did not lock is covered by the lockstep of the result.
    """
    lockstep_geometry(mol)
    g, e, d = lockstep(agreed(surface.total_gradient, mol, mf,
                              events=NUMERICAL_FAILURES))
    if isinstance(d, dict) and _scalar(d.get('omega')):
        # an excited state below its ground state is warned about here, for
        # every surface and kernel; a walk ends on it (`walk_evaluate`)
        crossed = reference_crossed(d['omega'], d.get('omega_lowest'))
        if crossed:
            d = dict(d, reference_crossed=crossed)
    return g, e, d
