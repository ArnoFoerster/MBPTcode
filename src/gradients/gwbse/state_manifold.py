"""Several states of ONE electronic structure: the root set the interstate
quantities need.

A `PotentialEnergySurface` is one state. A non-adiabatic coupling, a spin-orbit
matrix element or a singlet-triplet gap is a property of TWO, and building them
from two independently constructed surfaces is wrong twice over.

It is wasteful, because the expensive half does not depend on which root is
selected: an excited-state chain's forward pass computes the quasiparticle
set, the screened interaction and the whole Casida spectrum, and only the
index into that spectrum changes with the state. Two surfaces pay for two
quasiparticle sets to keep one.

It is also unsound, because nothing makes the two agree. Each surface resolves
its own quasiparticle set, its own frozen frames and its own interpolation
layout; two vectors taken from two such solutions are not eigenvectors of a
common Hamiltonian, so their overlap carries a numerical difference that reads
as physics. An interstate matrix element is only defined between roots of ONE
solve.

`StateManifold` is that one solve. It pins a single forward pass and evaluates
every requested root against it, so the roots are eigenvectors of the same
matrix and the cost of n of them is one forward pass plus n reverse passes
rather than n of each.

    man = StateManifold(chain, states=(0, 1, 2))
    man.energies()                  # {n: E_n}, one forward pass
    man.gradient(1)                 # (dE_1/dR, E_1, diagnostics)
    man.surface(1)                  # root 1 as a PotentialEnergySurface

The derivative coupling <m| d/dR |n> between two of its roots is a property of
the manifold, by eigenvector overlap at displaced geometries:
`src.properties.nonadiabatic.derivative_couplings(man, states=(m, n))`.

WHICH ATTRIBUTE NAMES THE ROOT. The chains spell it differently -- `state` on
the BSE chains, `root` on the downfolded ones -- so a manifold declares it as
`ROOT_ATTR` on the chain class. A chain that declares nothing is accepted only
when exactly one of the two names is present, and refused by name otherwise
rather than guessed at.

AND WHICH OBJECT CARRIES IT. A composed surface -- E_HF + E_c^dRPA + Omega --
keeps a root index of its own and reads the energy off the chain in `excited`.
Setting the outer copy moves nothing there, so the manifold drives the half
that holds the spectrum, pins its forward pass, and takes the mean field from
the composed surface, which owns the environment both halves are evaluated in.

The per-root view is the chain itself with that one attribute set, so it is a
surface by construction and needs no adapter: whatever the surface protocol
guarantees for the chain holds for every root of its manifold.

SPINS AND ROOTS OFF ONE EVALUATION. On a chain whose forward pass splits at
the Casida step (`ExcitedStateChain.shared_forward`, alone or as the excited
half of `RPABSESurface`) a state is a (spin, root) target, and `evaluate`
serves several of them at one geometry:

    man = StateManifold(chain, states=(('singlet', 0), ('triplet', 0)))
    ev = man.evaluate(gradients=(('singlet', 0), ('triplet', 0)))
    ev.energy[t], ev.gradient[t], ev.info[t]     # per target, total
    ev.g0                                        # the ground-state force, once
    ev.spectrum['triplet']                       # (omega, X, Y)
    man.surface(('triplet', 0), first_point=ev)  # a PES whose first force is ev's

The mean field once, the shared forward once (the factors, the static W, the
reaction field, the quasiparticle set with its tape), one Casida solve per
spin, one reverse pass per force target, all reading the tape the forward
built, and the ground-state force once. Every number is the one the chain of
that spin and root returns evaluated alone, bit for bit. An integer state
keeps meaning a root of the chain's own spin.
"""
import copy
import dataclasses

import numpy as np

from src.Base.numerical_flags import flag
from src.SingleReference.LinearResponse.block_actions import ScreenedKernel
from src.SingleReference.LinearResponse.casida import CasidaInstability

from src.gradients.orbital_coupling import coupling_degenerate_pairs
from src.Base.numerics.constants import KAPPA
from src.Base.numerics.numerics import Stamped, surface_numerics
from src.Base.orbital_spaces import occupied_count
from src.gradients.surface_identity import FirstPoint
from src.gradients.gwbse.derivative_coupling import evaluated_coupling
from src.gradients.gwbse.element_derivative import element_response, fold_bra
from src.gradients.reference_mean_field import (check_scf_quality, require_run,
                                               scf_quality_flags)
from src.gradients.surface import (composed_force, driven_chain,
                                   own_root_attribute, protocol_member,
                                   provides, root_attribute)
from src.Base.factorization.factor_storage import is_sliced


def select_root(surface, n):
    """Set root `n` on `surface` and on the half that holds its spectrum.

    BOTH, because the composed surfaces read the index from different places
    -- the BSE one from `excited.state` (its own `state` is a view of it), the
    quasiparticle one from its own, where it also fixes the sign of eps^QP --
    and an object whose two copies disagree reports one state's energy under
    another's label.
    """
    half = driven_chain(surface)
    setattr(half, root_attribute(half), n)
    if half is not surface:
        outer = own_root_attribute(surface)
        if outer is not None:
            setattr(surface, outer, n)


def copy_for_root(surface):
    """A shallow copy of `surface` whose spectrum half is copied too.

    Shallow, so every root shares the mean field, the grids and every frozen
    convention -- that sharing is what makes the roots eigenvectors of one
    matrix. But the root lives on the `excited` half of a composed surface, so
    copying the outer object alone leaves two nominally independent surfaces
    driving ONE chain, and relaxing either retunes the other.
    """
    out = copy.copy(surface)
    half = driven_chain(surface)
    if half is not surface:
        out.excited = copy.copy(half)
    return out


class StateEvaluation:
    """What `StateManifold.evaluate` computed at one geometry, by the
    manifold's state keys: `energy` (E_0 + Omega, Hartree), `e0` (that
    E_0, the declared ground state's: the mean field's on a chain alone,
    E_HF + E_c^dRPA under `GroundState('rpa', ...)`), `omega`, `root`
    (the root the state is at here), `gradient` and `info` for the force
    targets, `interstate` {(m, n): (d<m|H|n>/dR, diagnostics)}, `spectrum`
    {spin: (omega, X, Y)}, `g0` the ground-state force (None without a force
    target), `element_response` {label: {'held', 'rest': (natm, 3), 'info'}}
    the amplitude responses folded for `evaluate(elements=)`
    (`element_derivative`), `target` {key: (spin, root)} and `scf_residual`, max |F_ia| of
    `mf` (None until measured). `numerics` is the `Numerics` the whole
    evaluation stands on (the chain's; the couplings read off it solve their
    Z-vector on it), and `numerics_identity` its identity, which stamps every
    spectrum in it (None without one)."""

    #: The ingredients an evaluation provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'coupling', 'scf_flags'})

    def __init__(self, mol, mf, numerics=None):
        self.mol, self.mf = mol, mf
        self.numerics = numerics
        self.numerics_identity = None if numerics is None else numerics.identity()
        self.energy, self.omega, self.root, self.target = {}, {}, {}, {}
        self.gradient, self.info, self.interstate = {}, {}, {}
        self.spectrum = {}
        # {spin: reason} of a spin left out for its unstable Casida block
        # (`StateManifold(required_spins=)`)
        self.unstable = {}
        self.element_response = {}
        self.g0 = None
        self.e0 = None
        self.scf_residual = None
        # the mean field's |F_ia| above `scf_force_tol`, warned about once
        # (`require_scf_quality`)
        self.scf_flags = []

    def spectrum_of(self, solution):
        """(omega, X, Y) of a `CasidaSolution`, stamped with this
        evaluation's numerics identity."""
        return Stamped((solution.omega, solution.x, solution.y),
                       self.numerics_identity)

    def require_scf_quality(self, where='evaluation'):
        """The flags (`scf_flags`) a force or coupling read off this
        evaluation carries (`reference_mean_field.scf_quality_flags`): its
        mean field is flagged once, the first entry standing for every
        later one."""
        require_run(self.mf, where)
        if self.scf_residual is None:
            self.scf_residual = check_scf_quality(self.mf, occupied_count(self.mf))
        # an evaluation made before the list existed
        return scf_quality_flags(self.__dict__.setdefault('scf_flags', []), self.mf,
                                 self.scf_residual, where, once=True, stacklevel=4)

    def coupling(self, m, n, below_gap='refuse'):
        """(d_mn (natm, 3) in 1/Bohr, diagnostics) between two of this
        evaluation's states (`derivative_coupling.evaluated_coupling`;
        below_gap there)."""
        return evaluated_coupling(self, m, n, below_gap)

    def first_point(self, key):
        """The `FirstPoint` of force target `key`: this geometry, its spin
        and root, and its (dE/dR, E, diagnostics)."""
        if key not in self.gradient:
            raise ValueError(f'no force was evaluated for {key!r}; the force '
                             f'targets were {tuple(self.gradient)}')
        spin, root = self.target[key]
        return FirstPoint(np.array(self.mol.atom_coords()),
                          np.array(self.mol.atom_charges()), spin, root,
                          (self.gradient[key], self.energy[key],
                           self.info[key]))


class StateManifold:
    """A root set of one chain, and the interstate slot that needs it."""

    def __init__(self, chain, states=(0,), required_spins=None):
        """`states` are root indices into the chain's own ordering, ascending,
        or (spin, root) targets in the order given (`evaluate`).

        required_spins: None (every spin's Casida solve must hold), or the
        spins that must; a spin outside them whose solve finds the reference
        unstable (`CasidaInstability`: an imaginary root, A - B or A + B not
        positive definite) is recorded in `StateEvaluation.unstable` and
        flagged 'casida_unstable_other_spin', and its states are left out of
        the evaluation, with its couplings and elements. A spin carrying a
        force target is always required. A singlet walk is not refused for its
        triplet block.

        The chain is COPIED, shallowly, and so is the half that holds its
        spectrum: the manifold drives a root attribute and must not move the
        objects the caller still holds. The copies share the mean field, the
        grids and every frozen convention, which is the point -- all roots must
        sit on the same ones.
        """
        self.chain = copy_for_root(chain)
        self.driven = driven_chain(self.chain)
        self.root_attr = root_attribute(self.driven)
        states = (range(int(states)) if isinstance(states, (int, np.integer))
                  else states)
        states = list(states)
        if all(isinstance(n, (int, np.integer)) for n in states):
            self.states = tuple(sorted({int(n) for n in states}))
        else:
            self.states = tuple(dict.fromkeys(self._spin_root(n)
                                              for n in states))
        if not self.states:
            raise ValueError('a manifold needs at least one state')
        lowest = min(self._root_of(n) for n in self.states)
        if lowest < 0:
            raise ValueError(f'root indices must be non-negative, got '
                             f'{lowest}')
        # the per-spin Casida solvers and the per-target views, taken off the
        # driven chain once its first forward has frozen the conventions
        self._solvers, self._views = {}, {}
        self.required_spins = (None if required_spins is None
                               else frozenset(required_spins))
        self._require_reachable()

    @property
    def shares_forward(self):
        """Whether the driven chain's forward splits at the Casida step and
        the surface composes a total `evaluate` knows how to assemble."""
        return (provides(self.driven, 'shared_forward')
                and provides(self.driven, 'spin_view')
                and (self.driven is self.chain
                     or provides(self.chain, 'composed')))

    def _spin_root(self, n):
        """(spin, root) of a target given as one, refused by name otherwise."""
        if not self.shares_forward:
            raise ValueError(
                f'a (spin, root) state needs a chain whose forward pass is '
                f'shared below the Casida step; {type(self.driven).__name__} '
                f'takes root indices')
        spin, root = n
        if spin not in KAPPA:
            raise ValueError(f'spin {spin!r} not in {tuple(KAPPA)}')
        return (str(spin), int(root))

    @staticmethod
    def _root_of(n):
        return n[1] if isinstance(n, tuple) else int(n)

    def _target(self, n):
        """(spin, root) of a state key: an integer is a root of the chain's
        own spin."""
        return n if isinstance(n, tuple) else (self.driven.spin, int(n))

    def _require_reachable(self):
        """A Davidson chain that solves fewer roots than were asked for would
        raise from inside the first gradient, after the forward pass was paid.
        'auto' is resolved on the chain's own pair space (`solver_used`): one
        that resolves dense solves every root."""
        nroots = getattr(self.driven, 'nroots', None)
        solver = getattr(self.driven, 'solver', None)
        if solver == 'auto' and provides(self.driven, 'solver_used'):
            nocc = self.driven.nocc
            nmo = len(self.driven.mf0.mo_energy)
            solver = self.driven.solver_used(nocc * (nmo - nocc))
        top = max(self._root_of(n) for n in self.states)
        if nroots is not None and solver != 'dense' and nroots <= top:
            raise ValueError(
                f'states up to {top} were asked for but the chain '
                f'solves nroots={nroots}; raise nroots to at least '
                f'{top + 1}')

    @property
    def mol0(self):
        return self.chain.mol0

    def scf_factory(self, mol):
        return self.chain.scf_factory(mol)

    def _mean_field(self, mol=None, mf=None):
        """(mol, mf) through the surface's own environment (`mean_field`), not
        `scf_factory`, which carries none: the shared pass would be taken on
        a mean field none of the roots are evaluated on."""
        return self.chain.mean_field(mol, mf)

    def _at(self, n):
        """The chain with root `n` selected. Mutates the manifold's own copy."""
        if n not in self.states:
            raise ValueError(f'root {n} is not in this manifold: {self.states}')
        select_root(self.chain, n)
        return self.chain

    def surface(self, n, first_point=None):
        """State `n` as an INDEPENDENT `PotentialEnergySurface`.

        A separate copy, spectrum half included, so that holding two of them
        and driving one does not move the other -- an optimizer relaxing S1
        must not retune the T1 surface it is being compared against.

        A (spin, root) state, or any state with `first_point`, is a copy of
        its target's view, which needs the conventions frozen by an
        evaluation first. first_point: a `StateEvaluation` holding this
        state's force; the surface's first `total_gradient` at that geometry
        is that force (`FirstPoint`), so a walk started there does not
        evaluate it again.
        """
        if n not in self.states:
            raise ValueError(f'root {n} is not in this manifold: {self.states}')
        if not isinstance(n, tuple) and first_point is None:
            out = copy_for_root(self.chain)
            select_root(out, n)
            return out
        out = self._spin_surface(n)
        if first_point is not None:
            out.first_point = first_point.first_point(n)
        return out

    def _spin_surface(self, n):
        """An independent copy of the target view of `n`, inside a copy of
        the composed surface where there is one."""
        spin, root = self._target(n)
        view = self._views.get((spin, root))
        half = (self.driven.spin_view(spin, state=root) if view is None
                else copy.copy(view))
        half.follow_log = list(half.follow_log)
        half.follow_coords = list(protocol_member(half, 'follow_coords'))
        half.davidson_solves = list(half.davidson_solves)
        if self.driven is self.chain:
            return half
        out = copy.copy(self.chain)
        out.excited = half
        outer = own_root_attribute(out)
        if outer is not None:
            setattr(out, outer, root)
        if provides(out, 'spin'):
            out.spin = spin
        return out

    def energy(self, n, mol=None, mf=None):
        """Total energy of state `n` in Hartree, at `mol` or at the reference."""
        if isinstance(n, tuple):
            if n not in self.states:
                raise ValueError(f'root {n} is not in this manifold: '
                                 f'{self.states}')
            return self.evaluate(mol, mf, states=(n,)).energy[n]
        return self._at(n).total_energy(mol, mf)

    def gradient(self, n, mol=None, mf=None):
        """(dE_n/dR, E_n, diagnostics) for state `n`."""
        if isinstance(n, tuple):
            if n not in self.states:
                raise ValueError(f'root {n} is not in this manifold: '
                                 f'{self.states}')
            ev = self.evaluate(mol, mf, states=(n,), gradients=(n,))
            return ev.gradient[n], ev.energy[n], ev.info[n]
        return self._at(n).total_gradient(mol, mf)

    def energies(self, mol=None, mf=None):
        """{n: E_n} for every state, off ONE forward pass."""
        if self.shares_forward:
            return dict(self.evaluate(mol, mf).energy)
        mol, mf = self._mean_field(mol, mf)
        out = {n: self._at(n).total_energy(mol, mf)
               for n in self._highest_first()}
        return {n: out[n] for n in self.states}

    def gradients(self, mol=None, mf=None):
        """{n: (dE_n/dR, E_n, diagnostics)} for every state, off ONE forward
        pass.

        The reverse pass is per state and genuinely different for each; only
        the forward half is shared, which is the expensive half.
        """
        if self.shares_forward:
            ev = self.evaluate(mol, mf, gradients=self.states)
            return {n: (ev.gradient[n], ev.energy[n], ev.info[n])
                    for n in self.states}
        mol, mf = self._mean_field(mol, mf)
        out = {n: self._at(n).total_gradient(mol, mf)
               for n in self._highest_first()}
        return {n: out[n] for n in self.states}

    def _highest_first(self):
        """The states, highest root first: a chain without a split forward
        evaluates its roots through its own cache (`Evaluation`), which a
        forward solved for the highest root serves for every root below it,
        so the manifold runs one forward pass, solved for all of them."""
        return sorted(self.states, key=self._root_of, reverse=True)

    def gaps(self, mol=None, mf=None):
        """{(m, n): E_n - E_m} over the states, in Hartree, off ONE forward
        pass, m before n in the manifold's order.

        VERTICAL differences at one geometry. An ADIABATIC gap is a difference
        of two RELAXED minima and belongs to `src.properties.vibronic`, which
        takes the two surfaces this manifold hands out.
        """
        e = self.energies(mol, mf)
        return {(m, n): e[n] - e[m]
                for i, m in enumerate(self.states)
                for n in self.states[i + 1:]}

    # ------------------------------------------------ one shared evaluation
    def evaluate(self, mol=None, mf=None, states=None, gradients=(),
                 couplings=(), elements=None):
        """A `StateEvaluation` of several states at one geometry.

        states: the keys whose energies are wanted (every state of the
        manifold by default); gradients: the force targets; couplings: (m, n)
        pairs of one spin whose interstate numerator d<m|H|n>/dR is wanted
        (`ExcitedStateChain.interstate_gradient`). Every rank runs it whole,
        in the same order: the mean field, the composed surface's ground-state
        force, the shared forward, one Casida solve per spin in the order the
        spins first appear, the force targets in the order given, then the
        couplings. The quasiparticle tape is held from the forward to the
        last reverse pass and released when this returns.

        elements: None, or a callable taking the evaluation (its spectra,
        roots and mean field in place, before any element is folded) and
        returning `ElementRequest`s; each is the amplitude response of one
        bilinear element at one state (`element_derivative`), its held and
        remaining parts folded after the couplings into
        `ev.element_response[label]`. Tamm-Dancoff only: a full-BSE chain is
        refused.

        Each spin's Casida solve reads the highest root asked of it: that
        decides which roots may refuse an unconverged residual and not the
        iterations, so every root is the one a chain of that spin and root
        returns alone. The mean field's force rides the first force target's
        fit-adjoint call (`one_fit_adjoint(mean_field=True)`), as it rides the
        single force in `ExcitedStateChain.total_gradient`.
        """
        if not self.shares_forward:
            raise TypeError(
                f'{type(self.driven).__name__} has no forward pass shared '
                'below the Casida step; take its roots one at a time')
        keys = self.states if states is None else tuple(states)
        gradients = tuple(gradients)
        couplings = tuple(tuple(c) for c in couplings)
        wanted = tuple(dict.fromkeys(
            keys + gradients + tuple(k for c in couplings for k in c)))
        for k in wanted:
            if k not in self.states:
                raise ValueError(f'root {k} is not in this manifold: '
                                 f'{self.states}')
        for m, n in couplings:
            if m == n or self._target(m)[0] != self._target(n)[0]:
                raise ValueError(
                    f'an interstate element is taken between two roots of ONE '
                    f'Casida solve; got {m!r} and {n!r}')
        mol, mf = self._mean_field(mol, mf)
        ev = StateEvaluation(mol, mf, surface_numerics(self.driven))
        if elements is not None and not self.driven.bse_tda:
            raise ValueError(
                'an element response is the Tamm-Dancoff A\'s pseudo-inverse; '
                'this chain solves the full BSE, whose response needs the '
                '(A, B) pair')
        if gradients or couplings or elements is not None:
            self.driven.require_differentiable_environment()
            ev.scf_residual = self.driven.residual_of(mf)
            # flagged on the chain, which the record reads, and held here
            ev.scf_flags = self.driven.require_scf_quality(
                mf, 'StateManifold.evaluate')
        composed = self.driven is not self.chain
        ground = None
        if composed and gradients:
            ground = self.chain.ground.total_gradient(mol, mf)
        # a force needs its spin; a coupling or element of a spin left out
        # is left out with it
        required = None if self.required_spins is None else (
            self.required_spins | {self._target(k)[0] for k in gradients})
        shared = self.forward(mol, mf)
        try:
            shared, solved = self.spectra(mol, mf, shared, wanted, ev,
                                          required)
            wanted = tuple(k for k in wanted
                           if self._target(k)[0] not in ev.unstable)
            for k in wanted:
                ev.target[k] = self._target(k)
                spin = ev.target[k][0]
                root, solution = self._view(k).follower.tracked_root(
                    mol, mf, shared, solved[spin])
                # a wider re-solve replaces the spin's solve for what follows
                solved[spin] = solution
                ev.spectrum[spin] = ev.spectrum_of(solution)
                ev.root[k] = int(root)
                ev.omega[k] = float(solution.omega[root])
            if not composed:
                e_0 = mf.e_tot
            elif ground is not None:
                e_0 = ground[1]
            else:
                e_0 = self.chain.ground.energy(mol, mf)[0]
            ev.e0 = float(e_0)
            for k in wanted:
                ev.energy[k] = e_0 + ev.omega[k]
            for k in gradients:
                total = self._force(k, mf, shared, solved[ev.target[k][0]],
                                    ev, ground)
                ev.gradient[k], ev.energy[k], ev.info[k] = total
            if ground is not None:
                ev.g0 = ground[0]
            for m, n in couplings:
                if self._target(m)[0] in ev.unstable:
                    continue
                spin = ev.target[m][0]
                ev.interstate[(m, n)] = self._solvers[
                    spin].reverse.interstate_gradient_of(
                    shared, solved[spin], ev.root[m], ev.root[n],
                    release_tape=False,
                    held=coupling_degenerate_pairs(shared.mf.mo_energy))
            if elements is not None:
                self._elements([r for r in elements(ev)
                                if self._target(r.key)[0] not in ev.unstable],
                               shared, solved, ev)
        finally:
            shared.release()
        return ev

    def _elements(self, requests, shared, solved, ev):
        """Fold every `ElementRequest` into `ev.element_response`: the
        requests of one state share its response solve (one conjugate
        gradient per request, every request through one pair action) and
        each is folded twice, its held part and the rest."""
        by_key = {}
        for req in requests:
            if req.key not in ev.root:
                raise ValueError(f'an element response at {req.key!r}, which '
                                 f'this evaluation does not hold: '
                                 f'{tuple(ev.root)}')
            if req.label in ev.element_response:
                raise ValueError(f'element response {req.label!r} asked twice')
            by_key.setdefault((req.key, req.below_gap), []).append(req)
        for (key, below_gap), reqs in by_key.items():
            spin = ev.target[key][0]
            solver, solution, root = self._solvers[spin], solved[spin], ev.root[key]
            rhs = np.stack([np.asarray(r.rhs, float).ravel() for r in reqs], axis=1)
            z_held, z_rest, info = element_response(
                solution, root, rhs, action=lambda: solver.follower.pair_action(shared),
                key=key, mol=ev.mol, below_gap=below_gap)
            for j, req in enumerate(reqs):
                if info['undefined']:
                    nan = np.full((ev.mol.natm, 3), np.nan)
                    parts = {'held': nan, 'rest': nan.copy()}
                else:
                    parts = {part: fold_bra(solver.reverse, shared, solution, root,
                                            z[:, j])
                             for part, z in (('held', z_held), ('rest', z_rest))}
                ev.element_response[req.label] = dict(parts, info=dict(
                    info, residual=(None if info['residual'] is None
                                    else info['residual'][j]),
                    converged=(None if info['converged'] is None
                               else info['converged'][j])))

    # ------------------------------------------- the forward, step by step
    def mean_field(self, mol=None, mf=None):
        """(mol, mf) the manifold evaluates at: its reference's where
        omitted, `mf` converged at `mol` where not given."""
        return self._mean_field(mol, mf)

    def forward(self, mol, mf):
        """The driven chain's shared forward at (mol, mf): everything before
        the Casida step, unreleased (the caller releases it)."""
        return self.driven.shared_forward(mol, mf)

    def spectra(self, mol, mf, shared, wanted, ev, required=None):
        """(shared, {spin: `CasidaSolution`}): one Casida solve per spin of
        the keys `wanted` on `shared`, with an adaptive explicit set checked
        on those eigenvectors at the reference geometry, by the chain
        (`verified`); a set that grows is solved and checked again on a
        fresh forward, and the spin views taken on the old set are
        dropped. required: the spins whose instability refuses (None: every
        spin); another spin's is recorded in `ev.unstable` (`_solve_spins`)."""
        solved = self._solve_spins(shared, wanted, ev, required)

        def again(fresh):
            self._solvers.clear()
            self._views.clear()
            ev.unstable.clear()
            return self._solve_spins(fresh, wanted, ev, required)
        return self.driven.follower.verified(mol, mf, shared, solved, again)

    def ac_shifts(self, mol, mf, shared, states):
        """({p: a_p}, {p: Z_p}, failures) of the chain's own analytic
        continuation (`continuation_shifts`) on `states`, on the bare factors and the
        static term of the shared forward `shared`."""
        d_sigma = shared.d if shared.d_bare is None else shared.d_bare
        if not is_sliced(d_sigma) and is_sliced(shared.x_mo):
            # sliced, the rows the self-energy reads are X_mo's
            d_sigma = shared.x_mo
        return self.driven.quasiparticles.continuation_shifts(mol, mf, shared.x_mo, d_sigma, states,
                                      shared.shift, 'ac_shifts')

    def spectra_on(self, shared, eps_qp):
        """{spin: Omega} of every spin solved on `shared`, solved again on
        the quasiparticle energies `eps_qp` with the same W."""
        moved = dataclasses.replace(shared, eps_qp=eps_qp, qp_h=None)
        kernel = ScreenedKernel()
        return {spin: solver.follower.solve_casida(moved, warm=False,
                                                   kernel=kernel).omega
                for spin, solver in self._solvers.items()}

    def _solve_spins(self, shared, wanted, ev, required=None):
        """{spin: `CasidaSolution`}: one Casida solve per spin on `shared`.
        A spin outside `required` (None: every spin is) whose solve raises
        `CasidaInstability` is left out, its reason in ev.unstable[spin] and
        flagged 'casida_unstable_other_spin'. The spins share the screened
        grid kernel, let go when the last is solved."""
        solved, kernel = {}, ScreenedKernel()
        for spin in dict.fromkeys(self._target(k)[0] for k in wanted):
            top = max(self._target(k)[1] for k in wanted
                      if self._target(k)[0] == spin)
            solver = self._solvers.get(spin)
            if solver is None:
                solver = self._solvers[spin] = self.driven.spin_view(spin)
            solver.state, solver.timer = top, self.driven.timer
            try:
                solved[spin] = solver.follower.solve_casida(shared,
                                                            kernel=kernel)
            except CasidaInstability as exc:
                if required is None or spin in required:
                    raise
                ev.unstable[spin] = str(exc)
                flag('casida_unstable_other_spin',
                     f'the {spin} Casida block is unstable at this geometry '
                     f'({exc}); its states are left out and the walked '
                     f'spin(s) {sorted(required)} carry on', RuntimeWarning)
                continue
            ev.spectrum[spin] = ev.spectrum_of(solved[spin])
        return solved

    def _view(self, k):
        """The target view of state `k`: its own root-following history, the
        Davidson record of its spin's solver."""
        spin, root = self._target(k)
        view = self._views.get((spin, root))
        if view is None:
            view = self._views[(spin, root)] = self.driven.spin_view(
                spin, state=root)
            view.davidson_solves = self._solvers[spin].davidson_solves
        view.timer = self.driven.timer
        return view

    def _force(self, k, mf, shared, solution, ev, ground):
        """(dE_k/dR, E_k, diagnostics) of one force target off the shared
        forward and its spin's solution; the mean field's force is computed
        with the first and kept in `ev.g0`."""
        view = self._view(k)
        root = ev.root[k]
        if ground is not None:
            return composed_force(
                ground, view.reverse.root_gradient(shared, solution, root,
                                                   release_tape=False))
        if ev.g0 is None:
            with view.one_fit_adjoint(mf, mean_field=True):
                g_om, diags = view.reverse.root_gradient(
                    shared, solution, root, release_tape=False)
                ev.g0 = view.mean_field_gradient(mf)
        else:
            g_om, diags = view.reverse.root_gradient(shared, solution, root,
                                                     release_tape=False)
        return composed_force((ev.g0, mf.e_tot, {}), (g_om, diags))

    def refreeze(self, mol, mf=None):
        """The whole manifold with the chain's frozen conventions rebuilt at
        `mol`, on `mf` where given.

        One refreeze for all roots, so they keep sharing the quadratures and the
        window -- refreezing each surface separately is how a manifold stops
        being one solve.
        """
        return type(self)(self.chain.refreeze(mol, mf=mf), states=self.states,
                          required_spins=self.required_spins)

    def label(self):
        """The method and the root set, for a log line."""
        base = self.chain.label()
        return f'{base} | manifold over roots {list(self.states)}'
