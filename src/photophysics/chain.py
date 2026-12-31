"""The production BSE@GW chain of a `Declaration`, built in one place.

Every stage, the vertical arms and the acceptance check build the chain's
`SurfaceSpec`, its Kohn-Sham mean field and its continuum here, so two of
them cannot declare different surfaces for the same declaration.

THE CHAIN: an ISDF-K mean field on the declared mean-field grid (or J and K
density-fitted on <basis>-jkfit), E_0 = E_KS, space-time GW with the
sum-over-poles residues (or, for the vertical energies alone, the analytic
continuation, `--residues pade`) on the declared quasiparticle set and the
frozen scissor outside it, the ISDF Davidson and the grid adjoint of each root, on
the sliced factors and the row-distributed fit in the gas phase and in a
continuum alike. The factors sit on `numerics.isdf.level`: the AO-product
fit (what an unnamed test set means), on the points `numerics.isdf.pivot_points`
(else `ao_product_fit.pivot_count`) pivots from that level's parent grid where
a surface is built, or the Duchemin-Blase set where it is named.

The chain stands on the declaration's one `Numerics`, which `chain_spec`
hands to `SurfaceSpec.numerics` whole; `potential_energy_surface` refuses a
declared choice the chain does not read.

SCHEME B (`solvent_scheme` one of `solvent_vocabulary.SCHEME_B`): the same chain in the
self-consistent state-specific loop (`src.environments.solvation_loop`). The
loop's medium is the continuum's `ContinuumField` (`reaction_field`), its
state models are `GWBSEState`s on a mean field configured here and converged
by the model in each set of charges (`mean_field_factory(converge=False)`),
and each model's chain is this chain (`DeclaredChain`), built on the mean
field of its first call, its linear response the medium's optical answer.
"""
import re
from dataclasses import asdict, replace

import numpy as np
from pyscf import dft, gto
from pyscf import df as pyscf_df
from pyscf import __version__ as pyscf_version

from src.Base import progress
from src.Base.basis.ri_fallback import (element_basis_name, paired_auxbasis,
                                        paired_jk_auxbasis)
from src.Base.numerical_flags import flag
from src.Base.factorization.isdf_exchange_guard import guard_exchange
from src.Base.numerics.constants import (CONVENTION_SPAN_MIN, ISDF_TEST_SETS,
                                         SCF_NEWTON_FINISH_FROM,
                                         SOLVENT_RI_RESIDUAL_MAX, ISDF_HEAVY_Z,
                                         ZERO_FREQUENCY_ROUTES)
from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.numerics import Numerics, SolventNumerics
from src.Base.geometry.geometry import elements_of, molecule_at
from src.Base.factorization.isdf_jk import (canonical_span_size,
                                            mbpt_overlap_cut,
                                            pyscf_overlap_cut, span_confined)
from src.Base.factorization.distributed_df import fit_by_spectrum, mark_prelude
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.Base.orbital_spaces import occupied_count
from src.Base.pyscf.scaled_diis import install_scaled_diis
from src.Base.pyscf.scf_convergence import (GradientFloorStop, SCFHistory,
                                            SCFNotConverged, newton_finished,
                                            report_scf_outcome, warm_started)
from src.Base.factorization.separable_ri import grid_identity, resolve_isdf_grid
from src.environments.medium import parse as parse_medium
from src.Base.utils.parallel.mpi_grid import lockstep, n_ranks
from src.Base.utils.parallel.threads import blas_single_threaded
from src.Base.utils.record_io import record_hash
from src.environments.reaction_field import ContinuumField
from src.SingleReference.GW.sum_over_poles import compressible
from src.gradients.evaluation import geometry_hash
from src.gradients.gwbse.qp_set import flag_frontier_kept, frontier_kept
from src.gradients.gwbse.qp_space_time import fallback_route, window_cut
from src.gradients.state_identity import body_overlap
from src.gradients.surface import driven_chain
from src.gradients.gwbse.surface_factory import find_row
from src.properties.excitations import SurfaceSpec, surface_of
from src.photophysics.declaration import scf_fit

# -------------------------------------------------------------- molecules
def factor_auxbasis(mol):
    """The RI set of the GW and BSE factors (`paired_auxbasis`); a
    per-element basis gets each element's own -ri set."""
    return paired_auxbasis(mol.basis)


def scf_auxbasis(mol):
    """The auxiliary set of the mean field's J and K on either route:
    <basis>-jkfit (`paired_jk_auxbasis`), since -ri fits only the
    occupied-virtual products of MP2 and misses a heavy atom's core Coulomb
    density (Se/def2-TZVPP: J 9.0 Ha low on -ri). ISDF-K takes J on it and
    fits its exchange on `exchange_fit_auxbasis`. Element by element for a
    per-element basis."""
    return paired_jk_auxbasis(mol.basis)


#: The basis families whose ISDF-K exchange fit is ruled (`exchange_fit_auxbasis`).
DUNNING = re.compile(r'(aug-?)?cc-?p(w?c)?v[dtq56]z')


class ExchangeFitRefused(ValueError):
    """An ISDF-K mean field on a basis whose exchange-fit set has no rule."""


def basis_family(name):
    """'dunning' for cc-pVXZ and aug-cc-pVXZ (and their core-valence
    forms), 'def2' for the def2 sets, None otherwise."""
    name = str(name).lower()
    if DUNNING.fullmatch(name):
        return 'dunning'
    if name.startswith('def2-'):
        return 'def2'
    return None


def exchange_fit_auxbasis(mol):
    """The set an ISDF-K mean field fits its exchange on, over the factors'
    -ri grid rows, by basis family. Measured on CH2O, LRC-wPBEh, ISDF-K G3,
    the C_y curvature on frozen frames (Ha/Bohr^2) against density fitting:

      Dunning: the factors' -ri set (`factor_auxbasis`). Fitted in the
        -jkfit metric on the -ri rows the exchange is far off and rough
        (cc-pVDZ 0.22-0.27 against 0.647; aug-cc-pVDZ -2.0 against 0.631,
        an O 1s energy rippling by 4 meV over 1e-3 Bohr); on -ri, 0.6465
        and 0.6278.
      def2: J's -jkfit set (`scf_auxbasis`), so the fit is J's. On -ri the
        exchange misses a heavy core (selenoformaldehyde/def2-TZVPP: 1.76
        Ha from density fitting, against 2e-4 on -jkfit), and at the
        40,25,15,5 rows the curvature is 0.47-0.49 against 0.615 (-jkfit:
        0.606).

    On a Dunning basis an atom beyond argon is fitted on its own -jkfit set
    (`dunning_heavy_fit`) and every lighter atom stays on -ri: the -ri set
    does not fit a core beyond argon (selenium/def2-tzvpp-ri: 1.76 Ha off
    density fitting), and the light atoms keep the fit that is smooth for
    them. A basis outside the two families, and a per-element basis
    that mixes them, are refused: no fit set is measured for them.
    """
    elements = sorted(set(elements_of(mol)))
    families = {el: basis_family(element_basis_name(mol.basis, el))
                for el in elements}
    found = set(families.values())
    if len(found) != 1 or None in found:
        raise ExchangeFitRefused(
            f'the ISDF-K mean field fits its exchange by basis family '
            f'(Dunning cc-pVXZ / aug-cc-pVXZ: on the -ri set; def2: on '
            f'-jkfit), and this basis is '
            f'{dict(sorted((el, element_basis_name(mol.basis, el)) for el in elements))} '
            f'({"mixed families" if len(found) > 1 else "no family"}): '
            f'use a basis of one family, or --scf df')
    if found == {'dunning'}:
        if any(gto.charge(el) > ISDF_HEAVY_Z for el in elements):
            return dunning_heavy_fit(mol, elements)
        return factor_auxbasis(mol)
    return scf_auxbasis(mol)


def dunning_heavy_fit(mol, elements):
    """The per-element exchange-fit set of a Dunning basis carrying an atom
    beyond argon: <basis>-jkfit on the heavy atoms, <basis>-ri on the rest
    (`exchange_fit_auxbasis`)."""
    return {el: (paired_jk_auxbasis if gto.charge(el) > ISDF_HEAVY_Z
                 else paired_auxbasis)(element_basis_name(mol.basis, el))
            for el in elements}


def grid_content(level, mol):
    """What the ISDF grid `level` is at `mol`: each element's shell counts
    and the sha256 of the shipped radii rows they select (`grid_identity`
    without the level, which a stamp carries beside it). A level is a name,
    and the table it names has been re-cut under it, so the content is
    stamped too."""
    identity = grid_identity(level, mol.basis, elements_of(mol),
                             auxbasis=factor_auxbasis(mol))
    return {'level': level, 'counts': identity['counts'],
            'radii_sha256': identity['radii_sha256']}


# ------------------------------------------------------------- continuum
def continuum(declaration, mol):
    """The continuum of `declaration` around `mol` (`declaration.environment`
    read by `src.environments.medium.parse`: a solvent of pyscf's SMD table,
    eps=EPS_S,n2=N2 for any other medium, or the older N2:EPS_STATIC, each on
    the cavity convention it names), or None in the gas phase.

    The optical constant screens the response, the static one relaxes the
    ground state: the non-equilibrium recipe of Duchemin, Guido, Jacquemin and
    Blase, Chem. Sci. 9, 4430 (2018).
    """
    if declaration.gas:
        return None
    return parse_medium(declaration.environment).screening(mol)


def reaction_field(declaration):
    """make_field(mol) of the scheme-B loop: the continuum of `declaration`
    around `mol` as the loop's medium (`ContinuumField`: the static and
    optical constants, the cavity); refused in the gas phase, which has no
    loop."""
    if declaration.gas:
        raise ValueError('the gas phase has no reaction field to equilibrate')
    return lambda mol: ContinuumField.from_environment(
        continuum(declaration, mol))


def solvated(env, factory, numerics):
    """`factory` in the ground-state reaction field of `env` (PCM at
    eps_static), converged on `numerics` (the factory's own), or `factory`
    itself in the gas phase."""
    if env is None:
        return factory
    return lambda mol: env.mean_field(mol, factory, numerics)


# ------------------------------------------------------------------ span
def span_choice(declaration, mol):
    """The span every SCF of the run is solved in, counted once at the input
    geometry `mol`: {'cut', 'n_kept', 'nao'}, the count None for the full
    basis. `numerics.span.cut` and its count of overlap eigenvectors at `mol`
    (`canonical_span_size`; the full basis where nothing lies below it). No
    span is chosen by refusal: a molecule whose orbital densities the factors
    miss in the declared span is refused in the run itself.

    With no cut declared MBPTcode takes, with every pyscf, the one pyscf >=
    2.13 would take inside every SCF (`mbpt_overlap_cut`: OVERLAP_NULL_CUT),
    counted here once ({'by': 'mbpt'}), with pyscf's own cut never taken
    (`isdf_jk.keep_every_direction`): every geometry keeps that count, and
    one where a fresh cut would keep another is flagged
    'orbital_count_changed'. Where nothing lies below the cut the choice is
    the full basis as it always was ({'cut': None, 'n_kept': None}), so the
    stamps of such runs are unchanged. Records and stamps written when pyscf
    took the cut itself say {'by': 'pyscf'} (`record_compat.span_by_pyscf`).

    A run given its count (`Policies.span_kept`, the count its partner
    recorded) keeps that count, under a declared cut or MBPTcode's own, and
    records the one its input geometry would keep beside it
    ('n_kept_here', None for the full basis); a count of every basis
    function is the full basis. A count above the basis is refused."""
    cut = declaration.numerics.span.cut
    by = None
    if cut is None:
        cut, by = mbpt_overlap_cut(), 'mbpt'
    kept = canonical_span_size(mol, cut)
    nao = int(mol.nao_nr())
    given = getattr(declaration.policies, 'span_kept', None)
    if given is not None:
        return given_span(cut, by, int(given), kept, nao)
    if kept is None:
        return {'cut': None, 'n_kept': None, 'nao': nao}
    out = {'cut': cut, 'n_kept': kept, 'nao': nao}
    if by is not None:
        out['by'] = by
    return out


def given_span(cut, by, given, here, nao):
    """`span_choice` of a run given its count `given` (`Policies.span_kept`)
    under `cut` (taken by `by`, None for a declared one), its input
    geometry's own count `here` beside it."""
    if given > nao:
        raise ValueError(
            f'policies.span_kept={given}: the basis has {nao} functions')
    out = ({'cut': None, 'n_kept': None} if given == nao
           else {'cut': cut, 'n_kept': given})
    out.update(nao=nao, n_kept_given=given, n_kept_here=here)
    if by is not None and given < nao:
        out['by'] = by
    return out


# ----------------------------------------------------------------- chain
#: (chi0, factorization) of the surface table each realization takes
#: (`recipes.REALIZATIONS`).
REALIZATION_ROUTES = {'isdf': ('space-time', 'isdf'),
                      'df': ('imagfrequency', 'df'),
                      'df_tau': ('space-time', 'df')}


#: The separable factors' choices a density-fitted surface reads none of:
#: its grid and fit (`isdf`, the orbital and auxiliary basis aside) and the
#: layout of its grid rows.
SEPARABLE_GRID_FIELDS = {
    'isdf': ('level', 'counts', 'radii', 'n_start', 'l_max_second',
             'pair_tol', 'regularization', 'fit', 'runtime_radii',
             'test_set', 'pivot_points', 'pivot_points_per_atom',
             'pivot_threshold'),
    'layout': ('tile_gb', 'fit_block', 'fit_gb', 'sliced')}


def without_separable_grid(numerics):
    """`numerics` with the separable factors' grid, fit and row layout at
    their defaults (`SEPARABLE_GRID_FIELDS`): what a density-fitted surface
    is handed, which reads none of them and refuses one set away from its
    default. The run's own numerics keep them (the mean field's ISDF-K grid
    is the scf section's)."""
    default = Numerics()
    change = {}
    for section, names in SEPARABLE_GRID_FIELDS.items():
        here, there = getattr(numerics, section), getattr(default, section)
        moved = {n: getattr(there, n) for n in names
                 if getattr(here, n) != getattr(there, n)}
        if moved:
            change[section] = moved
    if not change:
        return numerics
    return numerics.derive('a density-fitted surface reads no separable '
                           'grid', **change)


def chain_spec(declaration, environment):
    """The production chain of `declaration` in `environment` as one
    `SurfaceSpec`: E_0 the declared ground state on the reference functional,
    space-time GW with the declared residues (`numerics.qp.residue_route`) on
    the declared quasiparticle set, the ISDF Davidson and its adjoint, the
    factors on the declared level, all on the declaration's one
    `Numerics`."""
    realization = getattr(declaration, 'realization', 'isdf')
    numerics = (declaration.numerics if realization == 'isdf'
                else without_separable_grid(declaration.numerics))
    chi0, factorization = REALIZATION_ROUTES[realization]
    return SurfaceSpec(GroundState(declaration.ground, declaration.reference),
                       environment=environment, chi0=chi0,
                       residues=numerics.qp.residue_route, solver='davidson',
                       factorization=factorization,
                       qp_states=declaration.qp_states, numerics=numerics)


def ground_row(declaration):
    """The dispatch row of E_0 of `declaration`'s chain (`chain_spec`): the
    class that realizes its ground state on the chain's chi0 and
    factorization."""
    spec = chain_spec(declaration, None)
    return find_row(spec.ground_state, None, spec.chi0, spec.factorization)


def _in_the_loop(mol):
    """The scf_factory of a scheme-B chain: its mean fields are the loop's."""
    raise RuntimeError('a scheme-B chain is evaluated in the mean fields its '
                       'loop hands it, at one geometry')


class QPCarriedBeyondReach(RuntimeWarning):
    """A member of a scheme-B run's carried admitted set lies outside the
    pole condition at a new surface, and takes the fallback residue route
    there, or with qp.beyond_reach 'outside' leaves the set for the outside
    scissor (`DeclaredChain`)."""


class QPSetAbsorbed(RuntimeWarning):
    """A scheme-B run's carried quasiparticle set took in orbitals its own
    no longer matched alone at a new surface (`CarriedQPSet.at`)."""


class CarriedQPSet:
    """ONE explicit quasiparticle set for every scheme-B surface of a run.

    Each scheme-B surface builds a chain of its own (the vertical at R0, each
    walk and each refreeze, the evaluation at a minimum, T2 and T3), and a
    set resolved on each surface's own spectrum (the admitted set is the pole
    condition on the mean field) can differ between them, while the run
    combines their energies: walk against vertical, the adiabatic S1, T1 and
    dEST of two minima, the emission. So the set is resolved once, by the
    first chain of the run (R0, in S0's equilibrium charges), and every later
    chain takes the same orbitals, matched by overlap to its own mean field
    (`state_identity.body_overlap`), never resolved again. The first chain's
    set is taken once its reference has solved it (`hold`): an admitted
    orbital the reference finds no quasiparticle for has left it by then
    (`QuasiparticleSet.demote_low_weight`), and every later chain solves the
    set it is handed as named, so nothing is demoted twice.

    The orbitals are kept as their coefficients at the geometry they were
    last matched or committed at (`follow`: a walk's accepted steps re-key
    them from the chain's frozen conventions), so a match is always between
    near geometries. A member whose new orbital holds less than
    CONVENTION_SPAN_MIN of the set's span has mixed with an orbital outside
    the set: that orbital is absorbed into the set (every orbital on its side
    holding at least 1 - CONVENTION_SPAN_MIN), warned about and flagged
    'qp_set_absorbed', as a frozen group absorbs a mixing orbital
    (`FrozenConventions.absorb`); a set is never re-admitted.

    save(record): where the set is kept for a relaunch (the run's store),
    called whenever it changes; `from_record` reads it back.
    """

    def __init__(self, save=None):
        self.mol = None
        # the members' orbitals (nao, n) at `mol`, and which are occupied
        self.mo = None
        self.occupied = None
        self.save = save
        #: every absorption, {'members', 'absorbed', 'held'}, in order
        self.absorbed = []
        #: every surface where members lay outside the pole condition
        #: (`DeclaredChain`): {'spin', 'root', 'geometry', 'route', 'members'}
        self.beyond_reach = []
        # the run's first chain, until its set is taken (`hold`)
        self._held = None

    @property
    def empty(self):
        """No set yet, and no first chain held for one."""
        return self.mo is None and self._held is None

    def hold(self, chain):
        """The run's first chain: its set is taken (`settle`) as the
        orbitals its `resolved.qp_set` names on its own mean field once its
        reference has solved it, the orbitals the reference demoted gone."""
        self._held = chain

    def settle(self, now=False):
        """Take the held chain's set (and save it) once the chain's
        reference has settled it; now: whether settled or not (the next
        chain asks for the set)."""
        chain = self._held
        if chain is None or not (now or chain.conventions.qp_set_settled):
            return
        self._held = None
        self._key(chain.mol0, chain.mf0, chain.resolved.qp_set)

    def capture(self, mol, mf, explicit):
        """The set the run's first chain resolved: `explicit` indices of
        `mf` at `mol`."""
        self._key(mol, mf, explicit)

    def _key(self, mol, mf, explicit):
        mo = np.asarray(mf.mo_coeff, float)
        nocc = occupied_count(mf)
        explicit = [int(p) for p in sorted(explicit)]
        self.mol = mol
        self.mo = mo[:, explicit].copy()
        self.occupied = np.array([p < nocc for p in explicit])
        if self.save is not None:
            self.save(self.record())

    def at(self, mol, mf):
        """The set's orbitals as indices of `mf` at `mol` (class
        docstring), which become the keys."""
        mo = np.asarray(mf.mo_coeff, float)
        nocc = occupied_count(mf)
        t = lockstep(body_overlap(self.mol, self.mo, mol, mo))
        w = t ** 2
        got = []
        for occupied in (True, False):
            rows = np.flatnonzero(self.occupied == occupied)
            if not len(rows):
                continue
            cols = (np.arange(nocc) if occupied
                    else np.arange(nocc, mo.shape[1]))
            span = w[rows][:, cols].sum(axis=0)
            order = np.argsort(-span, kind='stable')
            kept = cols[order[:len(rows)]]
            held = span[order[:len(rows)]]
            got += [int(p) for p in kept]
            if held.min() < CONVENTION_SPAN_MIN:
                extra = [int(cols[i]) for i in order[len(rows):]
                         if span[i] >= 1.0 - CONVENTION_SPAN_MIN]
                got += extra
                self.absorbed.append({'members': sorted(int(p) for p in kept),
                                      'absorbed': extra,
                                      'held': float(held.min())})
                flag('qp_set_absorbed',
                     f'the carried quasiparticle set no longer matches its '
                     f'own orbitals here (a member holds {held.min():.3f} of '
                     f'the set\'s span, below {CONVENTION_SPAN_MIN}): '
                     f'orbitals {extra} absorbed into it', QPSetAbsorbed)
        got = tuple(sorted(set(got)))
        self._key(mol, mf, got)
        return got

    def follow(self, chain):
        """Re-key the set from `chain`'s frozen conventions after a walk's
        accepted step: the orbitals its explicit set holds at the keys'
        geometry (the walk's own absorptions included)."""
        self._held = None
        c = getattr(chain, 'conventions', None)
        if c is None or c.key_mo is None or c.qp_set is None:
            return
        slots = [int(p) for p in c.qp_set]
        self.mol = c.key_mol
        self.mo = np.asarray(c.key_mo, float)[:, slots].copy()
        self.occupied = np.array([p < c.nocc for p in slots])
        if self.save is not None:
            self.save(self.record())

    def record(self):
        """What `from_record` reads back."""
        return {'coords_bohr': np.asarray(self.mol.atom_coords(), float),
                'mo': self.mo, 'occupied': self.occupied.astype(int),
                'absorbed': list(self.absorbed),
                'beyond_reach': list(self.beyond_reach)}

    @classmethod
    def from_record(cls, record, mol, save=None):
        """The set `record` holds, its geometry rebuilt on `mol`."""
        out = cls(save)
        out.mol = molecule_at(mol, np.asarray(record['coords_bohr'], float))
        out.mo = np.asarray(record['mo'], float)
        out.occupied = np.asarray(record['occupied'], int).astype(bool)
        out.absorbed = list(record.get('absorbed') or [])
        out.beyond_reach = list(record.get('beyond_reach') or [])
        return out


class DeclaredChain:
    """The chain a scheme-B state model builds (`GWBSEState(build_chain=)`):
    the production chain of `declaration` (`chain_spec`: its ground state,
    residues, quasiparticle set, eigensolver and Numerics) in the model's
    linear-response environment, the model's root on the declared kernel,
    on the mean field the loop converged in its charges. The quasiparticle
    set is the run's one set (`carried`, a `CarriedQPSet`): the first chain
    resolves it, its reference demotes what it finds no quasiparticle for,
    and every later one takes what is left by overlap. The chain
    stands on the declaration's Numerics with the loop's tolerances at their
    defaults (`numerics`): the loop holds them, and the chain refuses a
    section it does not read."""

    def __init__(self, declaration, carried=None):
        self.declaration = declaration
        self.carried = CarriedQPSet() if carried is None else carried
        n = declaration.numerics
        loop = {k: getattr(SolventNumerics(), k)
                for k in ('loop_tol_q', 'loop_tol_energy', 'loop_max_cycle',
                          'loop_force_fraction', 'loop_multi_start',
                          'loop_start_spread', 'loop_density',
                          'loop_qp_branch')}
        #: The chain's Numerics (class docstring).
        self.numerics = (n if all(getattr(n.solvent, k) == v
                                  for k, v in loop.items()) else
                         n.derive('the chain of a scheme-B state: the loop '
                                  'holds the loop tolerances', solvent=loop))

    def __call__(self, mol, mf, spin, state, bse_tda, environment,
                 pivot_floor=None):
        """The chain at `mol` (class docstring); pivot_floor: the default
        pivot count an earlier chain of the same model grew to, which this
        one starts from (`FrozenFactorization.carried_floor`)."""
        d = self.declaration
        if bool(bse_tda) != (d.kernel == 'bse-tda'):
            raise ValueError(f'the state model asks bse_tda={bse_tda}, the '
                             f'declaration the kernel {d.kernel}')
        excitation = Excitation(spin, root=int(state) + 1, kernel=d.kernel)
        spec = replace(chain_spec(d, environment), numerics=self.numerics)
        if d.ground != 'dft':
            # the excitation's chain alone: the loop's model owns E_0
            # (`build_ground`), so the chain stands on the reference's row
            spec = replace(spec, ground_state=GroundState('dft', d.reference))
        if pivot_floor is not None:
            spec = replace(spec, options=dict(spec.options,
                                              pivot_floor=int(pivot_floor)))
        if not self.has_set:
            return driven_chain(surface_of(spec, excitation, mol,
                                           _in_the_loop, mf=mf))
        if not self.carried.empty:
            self.carried.settle(now=True)
        carried = None if self.carried.empty else self.carried.at(mol, mf)
        if carried is not None:
            carried = self._beyond_reach(mol, mf, carried, spin, state)
        surface = surface_of(spec, excitation, mol, _in_the_loop, mf=mf,
                             qp_explicit=carried)
        held = driven_chain(surface)
        if self.carried.empty:
            self.carried.hold(held)
        return held

    def build_ground(self, mol, mf):
        """E_0's chain of a scheme-B model on a dRPA ground state
        (`GWBSEState`'s ground 'rpa'): the declaration's ground row on the
        loop's mean field at `mol`, in no environment (E_c^dRPA of the bare
        interaction: the charges reach it through the orbitals alone), on the
        chain's Numerics."""
        d = self.declaration
        if d.ground != 'rpa':
            raise ValueError(f'the declaration\'s E_0 is {d.ground!r}: the '
                             'loop\'s model takes the reference\'s own energy')
        spec = replace(chain_spec(d, None), numerics=self.numerics)
        return surface_of(spec, None, mol, _in_the_loop, mf=mf)

    def follow(self, chain):
        """A walk accepted a step on `chain`: the run's set follows it
        (`CarriedQPSet.follow`), where the scheme has one (`has_set`)."""
        if self.has_set:
            self.carried.follow(chain)

    @property
    def has_set(self):
        """Whether the scheme solves an explicit quasiparticle set. The
        zero-frequency routes treat every orbital alike, so no set is
        resolved, carried or kept in the store."""
        return (self.declaration.numerics.qp.residue_route
                not in ZERO_FREQUENCY_ROUTES)

    def _beyond_reach(self, mol, mf, carried, spin, state):
        """The carried set this chain takes (`carried`, indices of `mf`),
        each member of a carried ADMITTED set that the pole condition no
        longer admits on this mean field warned about and flagged: a
        numerical event of the run's one set, recorded on the set
        (`CarriedQPSet.beyond_reach`).

        qp.beyond_reach 'explicit': the members stay in the set and take the
        fallback residue route here (`qp_space_time.pole_model_route`).
        With a self-energy that stands in for the pole model they are solved
        like every other member, and nothing is flagged.
        'outside': they leave the set for the outside scissor (the curve
        beyond the window), read at the start point the solve reads
        (`frozen_start`), and the set is cut as a window: on each side of the
        gap every member beyond the first one not admitted, counted from the
        gap, leaves with it, so no orbital outside the set lies between
        members. The run's set is re-keyed without them (`CarriedQPSet`), so
        a later surface never takes them back. The HOMO and the LUMO are
        never cut (`frontier_kept`)."""
        d = self.declaration
        if (d.qp_states.kind != 'admitted'
                or d.numerics.qp.residue_route not in ('sop', 'laplace')):
            return carried
        eps = np.asarray(mf.mo_energy, float)
        nocc = occupied_count(mf)
        outside = (getattr(d.numerics.qp, 'beyond_reach', 'explicit')
                   == 'outside'
                   and d.numerics.qp.residue_route == 'sop')
        if not outside and d.numerics.qp.replaces_pole_model:
            return carried
        if outside:
            out = window_cut(carried, eps, nocc)
            kept = frontier_kept([p for p, _ in out], carried, nocc, eps)
            if kept:
                flag_frontier_kept(kept, [p for p, _ in out],
                                   'the pole condition on the carried set')
                out = [(p, r) for p, r in out if p not in kept]
        else:
            out = [(int(p), float(compressible(float(eps[p]), eps, nocc)[1]))
                   for p in carried]
            out = [(p, r) for p, r in out if r >= 1.0]
        if not out:
            return carried
        route = 'outside' if outside else fallback_route()
        where = {'spin': spin, 'root': int(state) + 1,
                 'geometry': geometry_hash(mol)}
        self.carried.beyond_reach.append(dict(where, route=route, members=[
            {'orbital': p, 'reach': r} for p, r in out]))
        what = (f'they leave the set for the '
                f'{d.numerics.qp.outside_scissor!r} outside scissor'
                if outside else f'they take the {route!r} residue route')
        flag('qp_carried_beyond_reach',
             f'the carried admitted set has orbitals '
             f'{[p for p, _ in out]} outside the pole condition here (reach '
             f'{", ".join(f"{r:.2f}" for _, r in out)}; {spin} root '
             f'{int(state) + 1}, geometry {where["geometry"][:12]}): {what}',
             QPCarriedBeyondReach)
        if not outside:
            return carried
        gone = {p for p, _ in out}
        kept = tuple(int(p) for p in carried if int(p) not in gone)
        self.carried.capture(mol, mf, kept)
        return kept

    def identity(self):
        """What the chain is a function of beyond the model's own keys."""
        d = self.declaration
        return record_hash({'ground': d.ground, 'reference': d.reference,
                            'kernel': d.kernel,
                            'qp_states': asdict(d.qp_states),
                            'numerics': d.numerics.identity()})


# ------------------------------------------------------------ mean field
def distributed_here():
    """Whether this call runs inside the launch's distribution (and not in an
    `mpi_map` item, where each rank converges its own SCF)."""
    return n_ranks() > 1




def scf_fit_keyword(numerics):
    """The `numerics=` keyword of the ISDF-K mean field: where the run
    declares the mean field's own fit (`declaration.scf_fit`), the run's
    Numerics with that test set and pivot count in the isdf section the
    handle reads; nothing where it declares none, so the mean field keeps its
    level's tabulated fit whatever the factors are fitted on."""
    fit = scf_fit(numerics)
    if fit is None:
        return {}
    # the mean field's fit has no threshold: the factors' (isdf section) is
    # not the mean field's, which is a count
    isdf = {'test_set': fit[0], 'pivot_points': fit[1],
            'pivot_points_per_atom': fit[2], 'pivot_threshold': None}
    if all(getattr(numerics.isdf, k) == v for k, v in isdf.items()):
        return {'numerics': numerics}
    return {'numerics': numerics.derive(
        "the ISDF-K mean field on its own declared fit", isdf=isdf)}


class UndeclaredFit(RuntimeError):
    """An ISDF-K mean field built on another fit than the declared one."""


def require_declared_fit(handle, numerics):
    """Refuse an ISDF-K handle whose test set or pivot count is not the one
    `numerics` declares (`declaration.scf_fit`; the tabulated fit, test set
    ISDF_TEST_SETS[0] and no pivots, where it declares none): a declared fit
    never falls back silently to the tabulated grid."""
    fit = scf_fit(numerics)
    want = (ISDF_TEST_SETS[0], None, None) if fit is None else fit
    if want[0] != 'ao_products':
        want = (want[0], None, None)
    got = (getattr(handle, 'test_set', None),
           getattr(handle, 'pivot_points', None),
           getattr(handle, 'pivot_points_per_atom', None))
    if got[0] != 'ao_products':
        got = (got[0], None, None)
    if got != want:
        raise UndeclaredFit(
            f'the ISDF-K mean field is built on test set {got[0]!r} with '
            f'pivot count {got[1]!r} and per-atom count {got[2]!r}, the '
            f'declaration asks for {want[0]!r} with {want[1]!r} and '
            f'{want[2]!r}')


def mean_field_factory(reference, numerics, max_memory, histories, finish,
                       warm_start, span, converge=True):
    """An SCF factory mol -> mf: `reference` Kohn-Sham on the XC grid
    `numerics.scf.xc_grid`, its exchange ISDF-K
    on `numerics.scf.grid_level` (route 'isdf') or J and K density-fitted
    (route 'df'), J on `scf_auxbasis`, the ISDF-K exchange fitted on
    `exchange_fit_auxbasis`, converged to `numerics.scf` (conv_tol, conv_tol_grad,
    max_cycle); built and NOT run under ranks, where the surface converges it
    over them.

    conv_tol_grad is not decoration: a gradient Lagrangian assumes the
    occupied-virtual Fock block vanishes, so what is left of it biases every
    force through the orbital response.

    histories: a list each mean field's `SCFHistory` is appended to; one
    whose SCF did not converge is warned about (`SCFNotConverged`) and its
    history marked `not_converged`, and the stage counts it. finish
    'newton' ends with second-order steps (`newton_finished`); warm_start a
    `WarmStart` whose density starts each SCF. span: (n_kept, cut), solve
    every SCF in the span of the n_kept largest overlap eigenvectors counted
    at that cut (`span_confined`); n_kept None is the full basis.
    converge False returns the mean field configured and not run: a scheme-B
    state model converges it in each set of charges itself. An ISDF-K mean
    field it ran is checked against density-fitted exchange at its own density
    (`isdf_exchange_guard.guard_exchange`, the record on its history): a large
    offset is flagged, an unphysical state raises `ISDFExchangeCollapse`.
    Where the surface converges the SCF over ranks, `converged_factory` takes
    the same check after it.
    """
    scf = numerics.scf
    route = scf.route
    fit_keyword = scf_fit_keyword(numerics)

    def build(mol):
        mf = dft.RKS(mol, xc=reference)
        mf.grids.level = scf.xc_grid
        mf.max_memory = max_memory
        if route == 'df':
            mf = mf.density_fit(auxbasis=scf_auxbasis(mol))
        else:
            counts, n_start = resolve_isdf_grid(scf.grid_level, mol.basis,
                                                elements_of(mol),
                                                auxbasis=factor_auxbasis(mol))
            mf = isdf_jk_with_force(mf, auxbasis=scf_auxbasis(mol),
                                    grid_auxbasis=factor_auxbasis(mol),
                                    fit_auxbasis=exchange_fit_auxbasis(mol),
                                    counts=counts, n_start=n_start,
                                    **fit_keyword)
            require_declared_fit(mf.with_df, numerics)
        mf.conv_tol, mf.conv_tol_grad = scf.conv_tol, scf.conv_tol_grad
        mf.max_cycle = scf.max_cycle
        # DIIS on the scaled DIIS matrix: pyscf's absolute cut stalls the
        # last decades of the gradient a force needs (`scaled_diis`)
        install_scaled_diis(mf)
        mf = span_confined(mf, *span)
        mf.max_memory = max_memory
        if finish != 'newton':
            # the floor stop of every run's SCF (`GradientFloorStop`): a large
            # mean field on a fitted exchange and a grid can stall a few
            # conv_tol_grad up, where the loop would spend its cycle cap; a
            # Newton finish ends on its own steps
            mf.check_convergence = GradientFloorStop()
        history = SCFHistory()
        history.attach(mf)
        histories.append(history)
        if finish == 'newton':
            mf = newton_finished(mf, finish_from=SCF_NEWTON_FINISH_FROM)
        if warm_start is not None:
            mf = warm_started(mf, warm_start)
        # its density may only start a continuum's SCF, converged to the
        # run's prelude thresholds (`distributed_df.scf_prelude`)
        mark_prelude(mf)
        if distributed_here():
            return mf
        # the fit's metric factor from its spectrum, the same on every BLAS
        fit_by_spectrum(mf)
        if not converge:
            return mf
        with blas_single_threaded(), progress.stage('scf'):
            mf.kernel()
        # the policy: refuse inputs, warn numerics; the stage that built it
        # counts it ('scf_not_converged', 'scf_grad_floor')
        report_scf_outcome(mf, history, 'the run\'s SCF')
        if route != 'df':
            # an ISDF-K state the fitted operator alone holds is refused, a
            # large exchange offset flagged (`isdf_exchange_guard`); run on
            # an unconverged SCF too, where a collapse is likeliest
            history.isdf_exchange = guard_exchange(
                mf, first_dm=history.first_dm)
        return mf

    return build


def span_fields(manifold, mol, choice):
    """The span the surface's mean field at `mol` is solved in, how it was
    counted (`span_choice`), the largest residual of its
    factors on an orbital density, and in a continuum the
    residual of the reaction field's auxiliary representation on the cavity
    (`SolventScreening.require_fit`, which refuses above
    SOLVENT_RI_RESIDUAL_MAX); the pyscf version and the cut it takes inside
    every SCF (`pyscf_overlap_cut`), which a full-basis span is counted at."""
    chain_ = manifold.driven
    mf = chain_.mean_field(mol)[1]
    # who cut the basis ('declared', 'pyscf') and whether the span was the
    # reference's frozen one (`isdf_jk.span_record`); a mean field in the
    # full basis has none
    span = dict(getattr(mf, 'span', None) or
                {'cut': None, 'by': None, 'n_kept': int(mf.mo_coeff.shape[-1]),
                 'n_dropped': int(mol.nao_nr() - mf.mo_coeff.shape[-1]),
                 'nao': int(mol.nao_nr()), 'frozen': False})
    span['max_orbital_residual'] = chain_.measured_orbital_residual(mf)
    env = chain_.environment_at(mol)
    fit = None
    if hasattr(env, 'require_fit'):
        auxmol = pyscf_df.addons.make_auxmol(mol, factor_auxbasis(mol))
        fit = {'auxbasis': factor_auxbasis(mol),
               'residual': env.require_fit(mol, auxmol, mf.mo_coeff,
                                           occupied_count(mf)),
               'bar': SOLVENT_RI_RESIDUAL_MAX}
    return {'span': span, 'span_choice': choice, 'reaction_field_fit': fit,
            'pyscf': {'version': pyscf_version,
                      'overlap_cut': pyscf_overlap_cut()}}


def factor_layout(manifold):
    """The layout the evaluation's chain ran on: sliced factors or whole,
    the fit's realization and tile edge, and the environment that dressed the
    kernel's gauge; on the AO-product fit the points it stands on
    ('pivot_points') and, where the default count grew
    (`FrozenFactorization`), the count it grew to ('pivots_grown'); on a
    pivoted ISDF-K mean field the points it stands on ('scf_pivot_points');
    on an ISDF-K mean field the test set its exchange was fitted on
    ('scf_test_set', 'duchemin_blase' for the level's tabulated fit), so two
    records of different mean-field fits are told apart."""
    chain_ = manifold.driven
    env = chain_.environment
    out = {'sliced': bool(chain_.sliced), 'fit': chain_.fit,
           'fit_block': chain_.fit_block,
           'environment': None if env is None else type(env).__name__}
    factorization = getattr(chain_, 'factorization', None)
    if getattr(factorization, 'test_set', None) == 'ao_products':
        out['pivot_points'] = int(factorization.M)
        if factorization.pivots_grown is not None:
            out['pivots_grown'] = int(factorization.pivots_grown)
        if getattr(factorization, 'pivot_threshold', None) is not None:
            # 'pivot_points' above is the count the threshold chose
            out['pivot_mode'] = 'threshold'
            out['pivot_threshold'] = float(factorization.pivot_threshold)
    # the ISDF-K mean field's own pivoted points, where it is pivoted
    handle = getattr(getattr(chain_, 'mf0', None), 'with_df', None)
    if getattr(handle, 'test_set', None) is not None:
        out['scf_test_set'] = handle.test_set
    selection = getattr(handle, 'selection', None)
    if selection is not None:
        out['scf_pivot_points'] = int(sum(len(p) for p in selection[0]))
    return out
