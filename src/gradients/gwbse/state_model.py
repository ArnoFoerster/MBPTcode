"""GW-BSE states as state models of the self-consistent solvation loop.

`src.environments.solvation_loop` iterates a state model against a medium
(`src.environments.reaction_field`) through one call,

    result = state(h, e)

h an AO one-electron operator added to the core Hamiltonian (the induced
charges the loop holds), e a constant; result.energy the state's energy in
H_vac + h + e and result.dm_eff its orbital-relaxed density dE/dh (AO,
spin-summed). This module is that call for GW-BSE:

    GWBSEState(mol, make_scf)                     the reference (HF or KS):
        E = E_ref, D_eff = D_ref
    GWBSEState(mol, make_scf, 'singlet', state=k, lr_environment=...)
        E = E_ref + Omega_k, D_eff = D_ref + drho_rel(Omega_k)
    GWBSEState(..., ground='rpa')                 E_0 the dRPA ground state:
        E = E_0 (+ Omega_k), D_eff = D_0 (+ drho_rel(Omega_k)),
        E_0 = E_HF + E_c^dRPA, D_0 = D_ref + d(E_0 - E_ref)/dh

The ground state. `ground` names E_0 under every state: 'dft' the
reference's own energy (E_HF, or E_KS[xc] on a Kohn-Sham reference), 'rpa'
E_0 = E_HF[rho] + E_c^dRPA on the orbitals converged in the charges held
(Toelle's Bogoliubov ground state of the BSE, the paper's E_0(R, q)), with
E_HF the Hartree-Fock energy of the reference's density in H_vac + h
(`rpa_energy.reference_energy`). E_c^dRPA is that of the bare interaction:
the charges reach it only through the orbitals, as they reach the direct W
and the self-energy, so at no charges the state is the gas phase's
`RPAGroundStateChain` (S0) or `RPABSESurface` (an excited root). Its relaxed
density d(E_0 - E_ref)/dh (`RPAGroundStateChain.correlation_density`) is
solved with the charges held, as drho_rel is, and polarizes the charges with
D_ref and drho_rel; the force in the fixed charges is the chain's
`total_gradient` (the mean field's force plus dE_c/dR) plus dOmega/dR. The
dRPA chain is built on the first call's mean field (its frozen
factorization and quadrature), on the excited chain's factorization for an
excited root, and moves with `at`; the reference's is its surface
(`surface_key`), which it freezes on its first call wherever that is: it
keys nothing to orbitals, so its loop may start from no charges. The
response of S0's loop on E_0^dRPA (`loop_response`, the force of G_neq) is
the five-point difference in lambda of the force of G_eq(S0) with lambda h
in its core Hamiltonian (module docstring, The response of S0's
loop).

The response of S0's loop. The force of G_neq(X | S0)
(`solvation_loop.force_neq`) reads Tr[h dD_0/dR] of S0's self-consistent
loop for one operator h. On E_ref it is the mean field's Z-vector in the
continuum (`HFState.loop_response`); on the dRPA ground state D_0 carries
the relaxed correlation density, whose response is a second derivative of
E_c, so it is taken from G_eq(S0) itself: dG_eq/dlambda = Tr[h D_0] in a
core Hamiltonian with lambda h added (G_eq is stationary in q), so
Tr[h dD_0/dR] is d/dlambda of the force of G_eq(S0), four loops at
+-lambda and +-2 lambda on this surface
(`solvation_loop.loop_response_by_difference`). It costs four S0 loops and four dRPA forces per
non-equilibrium gradient.

The reference is `state_models.HFState` (the mean field in the field, its
refusal of loose orbital gradients, its rank lockstep before any decision);
each call hands the chain a copy of it, because the chain holds what it
computed at a geometry by the identity of the mean field
(`state_following.StateFollower.forward`), and a mean field
re-converged in place would be taken for the last one.

drho_rel = d Omega / d h is the chain's Lagrangian density
(`ExcitedStateChain.excitation_density(relaxed=True, frozen_field=True)`):
the orbitals respond with the gas-like kernel of the mean field in the
charges held, which is the loop's partition (the charges are a fixed
external field inside one call; the loop makes them self-consistent).

The BSE reads the medium only through its linear-response term, the fast
answer to the transition density: `lr_environment` is the medium's
`transition_environment()` (an optical continuum; the loop refuses another,
`solvation_loop.require_field_lr`), wrapped as
`split_equilibrium.LinearResponseOnly` (exchange at eps_inf, Eq. (18) and the
direct W on the bare interaction); at eps_inf = 1 it answers nothing and the
BSE is the gas phase's. The state-specific part is the loop's, so this is
scheme B (classical state-specific, `split_equilibrium.ClassicalStateSpecific`)
made self-consistent; its first loop cycle in the ground state's equilibrium
charges is scheme B's relaxed first-order term.

`state.force(h, e)` -> (F, info): the nuclear force in the fixed charges, the
external operator's own derivative left to the medium
(`reaction_field.ContinuumField.force` at info['dm_eff']): the reference's
SCF gradient plus the chain's dOmega/dR, which already holds the derivative of
its exchange dressing (its cavity moves with the atoms), so info['lr'] is
empty.

One surface. The chain is built once, on the first call's mean field, and
freezes its conventions there (`FrozenConventions`); that call is in S0's
equilibrium charges at the geometry (`freezes_on_first_call`, which the loop
reads: `solvation_loop`, "Frozen surfaces"); each later call hands it
the mean field converged in the new charges at the same nuclei, and the root
is the chain's (by index, or followed with `bse.track`). `at(mol, make_scf)`
is the same surface at other nuclei (the reference's chain), handed the
loop field's `transition_environment()` there, which the loop checks as it
does any model's and the model refuses unless it is the chain's continuum
(model, eps_inf, cavity settings) around the new nuclei; a chain built
afresh at each geometry freezes its own conventions and is another surface
(3.8e-5 Ha/Bohr off the force of water's T1 in toluene), so a walk takes
`at` and `surface_key` (the chain) tells a walker which surface a model is
on (`gradients.solvated_surface.SolvatedSurface` refuses a second one).
`commit(mol)` is a walk's accepted step: the chain's conventions and its
followed state move there (`ExcitedStateChain.commit`).

The mean field's own conventions. An ISDF-K mean field's fit is placed on
the atomic frames, pivoted points and pair layout of the surface's first SCF
at every other geometry (`state_models.SurfaceFrames`), as the chain freezes
its own: `at` keeps the surface's, a model built afresh (and `refrozen`)
takes its first call's. A density-fitted mean field has none to keep.

Refreeze. `refrozen(mol, lr_environment)` is this state on the surface a
chain built afresh at `mol` freezes, as a vertical energy's model does: a
model with no chain, whose first call builds one on the mean field it is
handed at `mol` (`gradients.solvated_surface.SolvatedSurface.refreeze`
starts its loop from S0's equilibrium charges there, as the loop of a
vertical does). The physics,
the kernel, the root and the Numerics are this model's; a chain following its
state (`bse.track`) hands the followed state over, its index at `mol`
(`followed_root`) and its committed eigenvector, which the new chain's first
evaluation matches by overlap (as `ExcitedStateChain.refreeze` does), so the
rebuilt surface cannot start on the other state of a near-degenerate pair.
The reference (spin None) freezes nothing and is its own refreeze.

Refreeze in the loop. The conventions frozen in the first call's charges
can stop matching the orbitals of a later call at the same nuclei: the
state's own reaction field mixes near-degenerate orbitals across frozen
units (a charge-transfer state's field moves donor and acceptor levels
against each other), and the chain refuses (`ConventionsLost`).
`refreeze_here(exc)` is the loop's answer (`solvation_loop`, A surface lost
at one geometry), as a walk's `convention_refreeze` is the walker's: the
orbitals the refusal names are absorbed into their unit
(`FrozenConventions.absorb`), and the next call builds a chain afresh on its
own mean field at these nuclei with them in one group, the followed state
handed over as `refrozen` does. Models moved here later with `at` share the
rebuilt chain; a vertical's non-equilibrium loop takes a surface of its own
instead (`photophysics.state_specific.vertical`). A refusal naming no partner (a set with no
quasiparticle-Hamiltonian groups, scheme D, takes none in), or one whose
absorption grows nothing, is rebuilt all the same: a chain built afresh in
that cycle's charges, with the groups carried and none added.
The rebuilt chain's reference solve picks each quasiparticle root by the
largest pole strength in that cycle's charges, so a loop whose orbital has
two roots of similar weight can change branch at each rebuild (benzene-TCNE
in water, S2: the LUMO root moves by about 1 eV and the state's G with it).
Under solvent.loop_qp_branch 'carried' (energy-only loops) each explicit
orbital's last root on the chain before is carried with that chain's key
orbital (`_carry_branch`); the rebuilt chain matches each key orbital to its
own orbitals by overlap and its reference solve follows the carried root by
energy (`FrozenConventions.qp_carried`), flagged 'loop_qp_branch_carried'
where that is not the root of largest weight and 'loop_qp_branch_lost' where
the branch has no quasiparticle left. A root the frozen model lost
(`QuasiparticleModelLost`) is not carried.

Which chain. By default the model builds `ExcitedStateChain` on its
Numerics. `build_chain(mol, mf, spin, state, bse_tda, environment)` builds it
instead, on the mean field of the first call: a driver whose chain is a
declared surface (its quasiparticle set, residues and eigensolver, e.g.
`src.photophysics.chain.DeclaredChain`) hands the loop that surface. The
builder travels with `at` and `refrozen`, and its `identity()` (when it has
one) is part of the model's.

Checkpoint (`solvation_loop.equilibrate(checkpoint=...)`): `checkpoint()`
holds the reference's warm start and, for a model that built its chain, the
operator of its first call, from which `restore` rebuilds the same chain (the
same SCF from no guess, the same first evaluation) before it takes the warm
start back; a model moved with `at` holds no chain of its own and is
restored only on the chain it was given. A chain following its state
(`bse.track`) is rebuilt following the first call's root, which at one
geometry is the root the loop converged on. `identity()` keys the
checkpoint: the reference, spin, root, kernel and the chain's Numerics.
A model that rebuilt its surface in its loop (`refreeze_here`) holds what
the chain in force was built from instead: the operator of the call that
built it, the reference's warm start before that call, and what the rebuild
carried (the root, the followed state handed over, the absorbed groups,
ties and links, the pivot floor, the time points of a continued self-energy,
the surface's frames, the rebuild count),
so `restore` builds that chain again where the first one would have been
built, and a resumed loop goes on on the surface the stopped one stood on.

Under ranks every rank runs the loop: the mean field (HFState), the energy,
the density and the force are rank 0's on every rank (`lockstep`), so the
charges the loop derives from them, and every decision it takes, agree on all
ranks.
"""
import gc

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import LOOP_DENSITY_CONTESTED_QP_WEIGHT
from src.Base.numerics.numerics import numerics_of
from src.environments.split_equilibrium import LinearResponseOnly
from src.Base.utils.parallel.mpi_grid import lockstep
from src.gradients.mean_field_surface import mean_field_force
from src.gradients.reference_mean_field import held_scf_fit
from src.gradients.state_models import HFState, StateResult, SurfaceFrames
from src.Base.step_failed import QuasiparticleModelLost
from src.gradients.gwbse.conventions import ConventionsLost
from src.gradients.rpa.factor_chain import (FrozenFactorization, PivotsShort,
                                            same_factorization)
from src.gradients.gwbse.excited_state import ExcitedStateChain, dipole_change
from src.gradients.gwbse.state_following import check_vertical_roots
from src.gradients.gwbse import one_shot_force
from src.gradients.gwbse.one_shot_solvation import one_shot, one_shot_ground
from src.gradients.rpa.df_factorization import DFFactorization
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.SingleReference.LinearResponse.rpa_energy import (declared_ground_state,
                                                           ground_state_energy)
from src.gradients.evaluation import geometry_hash
from src.Base.geometry.geometry import molecule_at
from src.gradients.surface import composed_force, followed_root
from src.gradients.gwbse.rpa_bse_surface import drpa_state_force
from src.gradients.rpa.df_correlation import SummedTarget
from src.gradients.rpa.exchange_double_counting import exx_double_counting_Y
from src.gradients.solvated_hessian import HeldOperatorResponse



#: E_0 under every state of the loop (`GWBSEState`'s ground): the
#: reference's own energy E_ref ('dft'), or E_HF + E_c^dRPA on it ('rpa').
GROUND_STATES = ('dft', 'rpa')


def tied_at_keys(conventions):
    """The switched pairs `conventions` absorbed at a tie, as indices at its
    keys (`FrozenConventions.tied_at_keys`); none for conventions that keep
    no such record."""
    got = getattr(conventions, 'tied_at_keys', None)
    return () if got is None else tuple(got())


def links_at_keys(conventions):
    """The edge links `conventions` absorbed (`FrozenConventions.
    links_at_keys`) as indices at its keys; none for conventions that keep
    no such record."""
    got = getattr(conventions, 'links_at_keys', None)
    return () if got is None else tuple(got())


def contested_density(chain, mol, mf, flags):
    """Flag 'loop_density_on_contested_qp' into `flags` (and warn) where the
    followed state's relaxed density at `mol` rests on a contested
    quasiparticle: an orbital whose branch the chain logged flipped or lost
    at this geometry (`QuasiparticleSet._log_qp_branches`, the chain's
    `qp_branch_log`) and that holds at least LOOP_DENSITY_CONTESTED_QP_WEIGHT
    of the followed exciton (sum over its row or column of X^2 + Y^2). The
    relaxed density dOmega/dh folds through the quasiparticle equation's
    adjoint, so it carries Z dSigma/dh of that orbital, which is
    ill-conditioned near a pole crossing; the loop's charges are built on
    it. Returns the [(orbital, weight, z)] flagged."""
    here = geometry_hash(mol)
    log = [e for e in getattr(chain, 'qp_branch_log', None) or []
           if e.get('geometry') == here and 'index' in e]
    if not log:
        return []
    root, _, solution = chain.follower.tracked(mol, mf)
    nocc = int(chain.nocc)
    x = np.asarray(solution.x)[:, root]
    y = (np.zeros_like(x) if getattr(solution, 'y', None) is None
         else np.asarray(solution.y)[:, root])
    w = (x ** 2 + y ** 2).reshape(nocc, -1)
    by_occ, by_vir = w.sum(axis=1), w.sum(axis=0)
    got = []
    for e in log:
        p = int(e['index'])
        weight = float(by_occ[p] if p < nocc else by_vir[p - nocc]) \
            if p - nocc < len(by_vir) else 0.0
        if weight >= LOOP_DENSITY_CONTESTED_QP_WEIGHT:
            got.append((p, weight, e.get('z')))
    if got:
        flag('loop_density_on_contested_qp',
             'the relaxed density the solvation loop builds its charges on '
             'rests on contested quasiparticles (orbital, exciton weight, '
             'Z): ' + ', '.join(f'{p} {w:.3f} {z if z is None else round(z, 4)}'
                                for p, w, z in got)
             + f' (weight >= LOOP_DENSITY_CONTESTED_QP_WEIGHT '
             f'{LOOP_DENSITY_CONTESTED_QP_WEIGHT}): their branch flipped or '
             f'was lost here, and dOmega/dh carries their Z dSigma/dh, '
             f'ill-conditioned near a pole crossing', RuntimeWarning,
             into=flags)
    return got


def parse_transition(spec):
    """((k, l, w), ...) of a named-transition spec: one or more of
    'H-k:L+l' (HOMO-k -> LUMO+l; 'H' and 'L' for k, l = 0), each optionally
    '*w' (weight, default 1), joined by '+' between terms or given as a
    sequence of strings. Refused (ValueError) where malformed."""
    import re
    terms = [spec] if isinstance(spec, str) else list(spec)
    out = []
    for t in terms:
        for part in str(t).replace(' ', '').split(','):
            m = re.fullmatch(r'H(?:-(\d+))?:L(?:\+(\d+))?(?:\*([0-9.eE+-]+))?', part)
            if m is None:
                raise ValueError(f'singlet transition {part!r}: write it as '
                                 "'H-k:L+l' (optionally '*w'), e.g. 'H-1:L'")
            k, l = int(m.group(1) or 0), int(m.group(2) or 0)
            w = float(m.group(3)) if m.group(3) else 1.0
            out.append((k, l, w))
    if not out:
        raise ValueError('an empty singlet transition')
    return tuple(out)


def transition_anchor(mol, mf, transition):
    """(followed, anchor), each (mol, mo_coeff, X, Y), of the named
    transition `transition` ((k, l, w), ...: `parse_transition`) on `mf`'s
    own orbitals: X the normalized amplitudes w on HOMO-k -> LUMO+l in the
    full occupied-virtual space (index i * nvir + a), Y zero. Handed to a
    chain before its first evaluation (`StateFollower.hand_over`), the chain
    takes the root that overlaps it most -- the state of that character --
    and refuses below ROOT_FOLLOW_WEIGHT_MIN (`RootFollowingLost`)."""
    from src.Base.orbital_spaces import occupied_count
    mo = np.asarray(mf.mo_coeff, float)
    nocc = int(occupied_count(mf))
    nvir = mo.shape[1] - nocc
    x = np.zeros(nocc * nvir)
    for k, l, w in transition:
        i, a = nocc - 1 - int(k), int(l)
        if not (0 <= i < nocc and 0 <= a < nvir):
            raise ValueError(f'singlet transition H-{k}:L+{l} lies outside the '
                             f'orbitals ({nocc} occupied, {nvir} virtual)')
        x[i * nvir + a] += float(w)
    norm = float(np.linalg.norm(x))
    if norm == 0.0:
        raise ValueError('a singlet transition of zero weight')
    held = (mol, mo, (x / norm)[:, None], np.zeros((x.size, 1)))
    return held, held


class GWBSEState:
    """The reference (spin None) or one BSE root of a G0W0-BSE surface in an
    external field (module docstring).

    make_scf(mol) -> a configured, unconverged pyscf mean field (RHF or RKS,
    density fitting, conv_tol_grad at most STATE_MODEL_SCF_GRAD_TOL) in the
    gas phase; its core Hamiltonian is replaced by h_vac + h on each call and
    it is warm-started from the last. spin 'singlet' | 'triplet' | None;
    state: zero-based root; numerics: the one `Numerics` of the calculation
    (or a mapping for `numerics_of`), required: the chain's settings and the
    loop's (its solvent section, `solvation_loop.loop_numerics`); bse_tda the
    kernel; build_chain: the chain's builder, None for `ExcitedStateChain`
    on the Numerics (module docstring); scf_frames: the `SurfaceFrames` of
    the surface (None: this model's first call is its reference, a surface
    of its own); absorbed: orbital groups (indices at this geometry) the
    chain this model builds takes in as one group each
    (`ExcitedStateChain.absorb_groups`), the groups a loop at this geometry
    rebuilt a surface with before (`refreeze_here`); ground: GROUND_STATES,
    E_0 under the state (module docstring, The ground state); ground_chain:
    the dRPA ground chain of the surface (None: built on the first call).
    `rebuilds` counts the surfaces this model rebuilt in a loop
    (`refreeze_here`): a model moved here before shares the chain it had.
    """

    #: The surfaces this model rebuilt in a loop (`refreeze_here`).
    rebuilds = 0
    #: Whether the chain built next checks on its first mean field that its
    #: Tamm-Dancoff roots are the lowest (`check_vertical_roots`): the first
    #: cycle of a vertical's loop. A chain that replaces it is handed the
    #: followed state and checks nothing, one that takes its root by index
    #: checks as the first did.
    vertical = False
    #: A named transition the first chain is anchored on (`transition_anchor`)
    #: and the root it picked at its first evaluation.
    _transition = None
    picked = None
    #: The reference's warm start before the call that builds the chain a
    #: refreeze asked for (`refreeze_here`), for `checkpoint`.
    _rebuilt_warm = None
    #: The roots a refreeze carried from the chain before under
    #: solvent.loop_qp_branch 'carried' (`_carry_branch`): {'roots': (n,),
    #: 'mo': (nao, n) key orbitals}, or None.
    _carried = None
    #: The time points the continued self-energy of the chain before stood on,
    #: which the chain built next takes at least
    #: (`ExcitedStateChain.keep_time_points`), or None.
    _time_floor = None

    def __init__(self, mol, make_scf, spin=None, state=0, bse_tda=False,
                 lr_environment=None, numerics=None, chain=None,
                 build_chain=None, scf_frames=None, absorbed=(), ground='dft',
                 ground_chain=None, transition=None):
        if ground not in GROUND_STATES:
            raise ValueError(f'ground={ground!r}: E_0 under a GW-BSE state is '
                             f'one of {GROUND_STATES}')
        if ground_chain is not None and ground != 'rpa':
            raise ValueError('a dRPA ground chain handed to a model whose E_0 is '
                             f'{ground!r}')
        if numerics is None:
            raise ValueError('GWBSEState needs its Numerics (the ISDF grid, the BSE '
                             'solver, the loop tolerances): there are no defaults '
                             'to fall back on')
        self.mol, self.spin, self.state, self.bse_tda = mol, spin, state, bse_tda
        self.make_scf = make_scf
        self.scf_frames = SurfaceFrames() if scf_frames is None else scf_frames
        self.reference = HFState(mol, make_scf, self.scf_frames)
        # what the loop checks against its field's transition_environment()
        self.lr_environment = lr_environment
        env = None if lr_environment is None else LinearResponseOnly(lr_environment)
        # a continuum at eps_inf = 1 answers with exact zeros: the gas phase
        self.environment = None if env is None or env.vanishes else env
        self.numerics = (numerics_of(numerics) if hasattr(numerics, 'items')
                         else numerics)
        self.chain = chain
        self.build_chain = build_chain
        self._owns_chain = chain is None
        self.ground = ground
        self.ground_chain = ground_chain
        self._owns_ground = ground_chain is None
        # a followed state handed over by `refrozen`, for the chain built first
        self._handover = None
        # a named transition the first chain is anchored on instead of the
        # root index (`transition_anchor`), in the parsed form ((k, l, w), ...):
        # the state of that character
        self._transition = transition
        self._absorbed = tuple(tuple(int(p) for p in g) for g in absorbed)
        # the default pivot count a chain this model replaces grew to, which
        # the chain built next starts from (`FrozenFactorization.carried_floor`)
        self._pivot_floor = None
        # whether the factors of an earlier chain were served (`refrozen`),
        # as a rebuild after a refreeze always is (`rebuilds`)
        self._served_before = False
        # the switched pairs among them absorbed at a tie (coupled whole)
        self._tied = ()
        self._links = ()
        self._first = None
        self.mf = None
        # (h, e, result) of the last call, read back for the same operator
        self._last = None
        # (q, mean field) of the last `ground_correction_in`
        self.moved = None

    def _scf(self, h, e):
        r = self.reference(h, e)
        if self._first is None:
            self._first = (np.array(h, float), float(e))
        # a fresh identity per call (module docstring)
        self.mf = self.reference.mf.copy()
        return r

    @staticmethod
    def _no_factory(mol):
        raise RuntimeError('a GW-BSE state model is evaluated in the mean '
                           'fields its loop hands it, at one geometry')

    @property
    def freezes_on_first_call(self):
        """True for an excited state whose chain is not built yet: its next
        call freezes the surface (`solvation_loop`, "Frozen surfaces")."""
        return self.spin is not None and self.chain is None

    @property
    def surface_key(self):
        """The object that fixes this model's surface: its chain, or for
        the reference on the dRPA ground state its ground chain (None for the
        reference on E_ref, which has none, and before the first call)."""
        if self.spin is None:
            return self.ground_chain
        return self.chain

    @property
    def ground_half(self):
        """The dRPA ground chain an excited state stands on beside its
        `surface_key`; None for the reference, on E_ref, and before the
        first call."""
        return None if self.spin is None else self.ground_chain

    @property
    def lacks_ground_chain(self):
        """True for a model on the dRPA ground state that has no ground
        chain yet: its next call freezes one."""
        return self.ground == 'rpa' and self.ground_chain is None

    def at(self, mol, make_scf, lr_environment=None):
        """This state on the same surface at the nuclei of `mol`: a fresh
        model whose chain is this one's, so the conventions stay those frozen
        at the first geometry (`FrozenConventions`), as on a walk.
        lr_environment: the loop field's `transition_environment()` at `mol`;
        refused unless it is the chain's continuum there (module docstring)."""
        if self.spin is not None and self.chain is None or (
                self.ground == 'rpa' and self.ground_chain is None):
            raise ValueError('the surface is fixed at the first evaluation; '
                             'call this model once before moving it')
        moved = GWBSEState(mol, make_scf, self.spin, self.state, self.bse_tda,
                           lr_environment=lr_environment, numerics=self.numerics,
                           chain=self.chain, build_chain=self.build_chain,
                           scf_frames=self.scf_frames, ground=self.ground,
                           ground_chain=self.ground_chain)
        self._require_same_continuum(moved)
        return moved

    def _require_same_continuum(self, other):
        """Refuse `other` unless its environment is the continuum this
        surface's chain answers in (module docstring)."""
        if _settings(other.environment) != _settings(self.environment):
            raise ValueError('the field\'s transition_environment() is not the '
                             'continuum this surface\'s chain answers in (model, '
                             'eps_inf or cavity differ, or one of them is absent): '
                             'build the field as at the first geometry')

    def refrozen(self, mol, lr_environment=None):
        """This state on the surface a chain built afresh at the nuclei of
        `mol` freezes (module docstring); lr_environment: the loop field's
        `transition_environment()` at `mol`, as for `at`."""
        if self.spin is None:
            return self
        if self.chain is None:
            raise ValueError('the surface is fixed at the first evaluation; '
                             'call this model once before refreezing it')
        chain = self.chain
        following = chain.follower.following()
        fresh = GWBSEState(mol, self.make_scf, self.spin,
                           followed_root(chain, mol) if following is not None
                           else self.state,
                           self.bse_tda, lr_environment=lr_environment,
                           numerics=self.numerics, build_chain=self.build_chain,
                           ground=self.ground)
        self._require_same_continuum(fresh)
        if following is not None:
            fresh._handover = following
        # the orbitals a frozen group mixed with on the walk, taken in by the
        # fresh chain (`ExcitedStateChain.absorb_groups`)
        fresh._absorbed = chain.conventions.absorbed_at_keys()
        # and the pivot count the walk grew to, or a refreeze asked for
        fresh._pivot_floor = carried_floor(chain)
        fresh._time_floor = time_floor(chain)
        fresh._served_before = True
        fresh._tied = tied_at_keys(chain.conventions)
        fresh._links = links_at_keys(chain.conventions)
        return fresh

    def release_work(self):
        """Drop the arrays this model's chains keep of the geometries
        evaluated (`ExcitedStateChain.release_work`), and the mean field in
        the moved charges (`ground_correction_in`)."""
        self.moved = None
        if self.chain is not None:
            self.chain.release_work()
        if self.ground_chain is not None:
            self.ground_chain.factorization.release_displaced(
                self.ground_chain.mol0, None)

    def _release_last_call(self):
        """Drop what the chains keep of the last call's mean field, before a
        call in another operator converges its own: the forward pass with the
        reverse pass its relaxed density left for a force in that operator,
        and the factor rows (`ExcitedStateChain.release_mean_field`). Each
        cycle of a loop would otherwise run its SCF beside the last cycle's
        pass, and add its rows to those of every cycle before."""
        if self.mf is None:
            return
        if self.chain is not None:
            self.chain.release_mean_field(self.mf)
        if self.ground_chain is not None:
            self.ground_chain.factorization.release_rows(self.mf)
        # an abandoned mean field is a reference cycle, and numpy-sized
        # garbage never wakes the cyclic collector
        gc.collect()

    def followed_index(self):
        """The zero-based root this model's chain follows at its nuclei
        (`surface.followed_root`: its constructor's root where it follows
        nothing); None for the reference or before the first call."""
        if self.spin is None or self.chain is None:
            return None
        return followed_root(self.chain, self.mol)

    def refreeze_here(self, exc):
        """The loop's answer to `exc` raised by a call at these nuclei
        (module docstring, Refreeze in the loop): None unless it is a
        `ConventionsLost` raised while this model has a chain; else {'refrozen': True,
        'absorbed': the orbital groups the next chain takes in, 'grew':
        whether this event added one} with the chain dropped for the next
        call to build afresh. Where nothing can be absorbed -- a set with no
        quasiparticle-Hamiltonian groups (scheme D), whose refusal names no
        orbital to take in, or orbitals already in one group -- the chain is
        built afresh all the same, in this cycle's charges at the same
        nuclei, with the groups it carried and none added ('grew' False):
        the loop's state then stands on a surface frozen in a field it has
        reached, as the first cycle's did."""
        if self.chain is not None and isinstance(exc, PivotsShort):
            return self._grown_here(exc)
        if self.chain is not None and isinstance(exc, QuasiparticleModelLost):
            return self._refit_here(exc)
        if (self.chain is None or not isinstance(exc, ConventionsLost)
                or exc.conventions is None):
            return None
        grew = bool(exc.mixing) and bool(exc.conventions.absorb(
            exc.mixing, getattr(exc, 'links', ())))
        chain = self.chain
        self._carried = self._carry_branch(chain)
        self._time_floor = time_floor(chain)
        following = chain.follower.following()
        if following is not None:
            self.state = followed_root(chain, self.mol)
        self._handover = following
        self._absorbed = exc.conventions.absorbed_at_keys()
        self._tied = tied_at_keys(exc.conventions)
        self._links = links_at_keys(exc.conventions)
        self.chain, self._owns_chain, self._first = None, True, None
        self._drop_ground_chain()
        self._last = None
        self.rebuilds += 1
        self._rebuilt_warm = self._warm_now()
        return {'refrozen': True, 'grew': grew,
                'absorbed': [[int(p) for p in g] for g in self._absorbed]}

    def _grown_here(self, exc):
        """`refreeze_here` on a `PivotsShort`: the chain's factors on its
        default pivot count miss an orbital density in this cycle's charges,
        and the count grows only by a new chain. The grown count
        (`FrozenFactorization.ask_more_points`) is carried to the chain built
        next, and the factors are pivoted again there, warned about and
        flagged 'isdf_pivots_grown' as at a walk's refreeze; {'refrozen':
        False, 'reason'} where the count cannot grow (an explicit count, or
        the whole parent)."""
        factorization = exc.factorization
        if not factorization.ask_more_points(exc):
            return {'refrozen': False, 'reason': (
                'the pivot count cannot grow: an explicit count, or the '
                'whole parent grid')}
        chain = self.chain
        self._carried = self._carry_branch(chain)
        self._time_floor = time_floor(chain)
        following = chain.follower.following()
        if following is not None:
            self.state = followed_root(chain, self.mol)
        self._handover = following
        self._absorbed = chain.conventions.absorbed_at_keys()
        self._pivot_floor = factorization.carried_floor()
        self.chain, self._owns_chain, self._first = None, True, None
        self._drop_ground_chain()
        self._last = None
        self.rebuilds += 1
        self._rebuilt_warm = self._warm_now()
        return {'refrozen': True,
                'absorbed': [[int(p) for p in g] for g in self._absorbed],
                'pivot_points': {'refused': int(factorization.M),
                                 'asked': int(self._pivot_floor)}}

    def _refit_here(self, exc):
        """`refreeze_here` on a `QuasiparticleModelLost`: the frozen pole
        model lost a followed quasiparticle in this cycle's charges, and only
        a new chain fits it afresh. The chain is built again at these nuclei
        on the conventions it carried (its absorbed groups, ties and links,
        none added), its first solve the reference that fits the poles here;
        {'refrozen': True, 'refit': the orbitals}. Under loop_qp_branch
        'carried' the lost orbitals are not carried: their roots here are
        no quasiparticle's."""
        chain = self.chain
        self._carried = self._carry_branch(
            chain, lost={int(e['orbital']) for e in exc.entries})
        self._time_floor = time_floor(chain)
        following = chain.follower.following()
        if following is not None:
            self.state = followed_root(chain, self.mol)
        self._handover = following
        self._absorbed = chain.conventions.absorbed_at_keys()
        self._tied = tied_at_keys(chain.conventions)
        self._links = links_at_keys(chain.conventions)
        self.chain, self._owns_chain, self._first = None, True, None
        self._drop_ground_chain()
        self._last = None
        self.rebuilds += 1
        self._rebuilt_warm = self._warm_now()
        return {'refrozen': True, 'grew': False,
                'absorbed': [[int(p) for p in g] for g in self._absorbed],
                'refit': sorted(int(e['index']) for e in exc.entries)}

    @property
    def loop_qp_branch(self):
        """The roots a chain this model rebuilds in a loop starts from: its
        Numerics' solvent.loop_qp_branch for an excited state, 'refit' for
        the reference (it has no quasiparticles)."""
        if getattr(self, 'spin', None) is None:
            return 'refit'
        solvent = getattr(getattr(self, 'numerics', None), 'solvent', None)
        return getattr(solvent, 'loop_qp_branch', 'refit')

    def _carry_branch(self, chain, lost=()):
        """Under loop_qp_branch 'carried': the root each explicit orbital
        kept at these nuclei on `chain` (its last solve here,
        `FrozenConventions.hold_qp_branch`) and that slot's key orbital,
        {'roots': (n,), 'mo': (nao, n)}, the slots of `lost` left out; None
        under 'refit' or where nothing was kept."""
        if self.loop_qp_branch != 'carried':
            return None
        frozen = chain.conventions
        held = frozen._held_branch.get(geometry_hash(self.mol)) or {}
        slots = sorted(int(s) for s in held if int(s) not in set(lost))
        if frozen.key_mo is None or not slots:
            return None
        return {'roots': np.array([float(held[s][0]) for s in slots]),
                'mo': np.array(np.asarray(frozen.key_mo, float)[:, slots])}

    def _carried_at(self, mf):
        """{orbital of `mf`: carried root} (`_carry_branch`): each carried
        key orbital matched to the orbital of `mf` it overlaps most, kept
        where that weight exceeds one half (so no orbital is matched twice)."""
        carried = self._carried
        S = self.mol.intor_symmetric('int1e_ovlp')
        t = (carried['mo'].T @ S @ np.asarray(mf.mo_coeff, float)) ** 2
        out = {}
        for k, w in enumerate(carried['roots']):
            j = int(np.argmax(t[k]))
            if t[k, j] > 0.5:
                out[j] = float(w)
        return out

    def _warm_now(self):
        """The reference's warm start as it stands (`HFState.checkpoint`,
        its arrays copied); None for a model without a reference."""
        reference = getattr(self, 'reference', None)
        if reference is None:
            return None
        return {k: (None if v is None else np.array(v))
                for k, v in reference.checkpoint().items()}

    def _drop_ground_chain(self):
        """An excited state's rebuilt chain takes a dRPA ground chain on its
        own factorization: the old one is dropped with it."""
        if self.ground_chain is not None:
            self.ground_chain, self._owns_ground = None, True

    def commit(self, mol):
        """A walk accepted `mol` (module docstring); the reference follows
        nothing. A chain builder that carries one set over a run's surfaces
        (`follow`) re-keys it here."""
        if self.chain is not None:
            self.chain.commit(mol)
            follow = getattr(self.build_chain, 'follow', None)
            if follow is not None:
                follow(self.chain)

    def pin_qp_switches(self, mol):
        """The chain's quasiparticle switches at `mol`, pinned
        (`ExcitedStateChain.pin_qp_switches`); none without a chain."""
        if self.chain is None:
            return []
        got = self.chain.pin_qp_switches(mol)
        if got:
            self._last = None
        return got

    def qp_switches_at(self, mol):
        """The chain's quasiparticle switches at `mol`, read only
        (`ExcitedStateChain.qp_switches_at`); none without a chain."""
        read = getattr(self.chain, 'qp_switches_at', None)
        return [] if read is None else read(mol)

    def lose_qp_branches(self, mol):
        """The chain's branches lost at `mol`, recorded
        (`ExcitedStateChain.lose_qp_branches`); none without a chain."""
        if self.chain is None:
            return []
        got = self.chain.lose_qp_branches(mol)
        if got:
            self._last = None
        return got

    def _chain(self, mf):
        if self.chain is not None:
            return self.chain
        floor = self._pivot_floor
        if self.build_chain is not None:
            kw = {} if floor is None else {'pivot_floor': floor}
            self.chain = self.build_chain(self.mol, mf, self.spin, self.state,
                                          self.bse_tda, self.environment, **kw)
        else:
            self.chain = ExcitedStateChain(
                self.mol, self._no_factory, spin=self.spin, state=self.state,
                bse_tda=self.bse_tda, environment=self.environment, mf=mf,
                numerics=self.numerics,
                factorization=(None if floor is None else FrozenFactorization(
                    self.mol, self.numerics, pivot_floor=floor)))
        if self._time_floor is not None:
            self.chain.keep_time_points(self._time_floor)
        if self.vertical:
            check_vertical_roots(self.chain)
            self.vertical = getattr(self.chain, 'track', None) is None
        if self._handover is not None:
            # by overlap whoever built the chain: a builder is given the index
            self.chain.follower.hand_over(self._handover)
        # a chain after served factors: where its count can grow no further
        # a miss warns and carries on (`FrozenFactorization.refused`)
        factorization = getattr(self.chain, 'factorization', None)
        if factorization is not None and (self._served_before
                                          or self.rebuilds > 0):
            factorization.served_before = True
        # the tied pairs only where there are any: every other call is the
        # one it was before ties were kept
        extra = {k: v for k, v in (('tied', self._tied),
                                   ('links', getattr(self, '_links', ())))
                 if v}
        self.chain.absorb_groups(self._absorbed, **extra)
        if self._carried is not None and self.loop_qp_branch == 'carried':
            carried = self._carried_at(mf)
            if carried:
                self.chain.conventions.set_up(qp_carried=carried)
        if (self._transition is not None and self._handover is None
                and getattr(self.chain, 'followed', None) is None):
            if getattr(self.chain, 'track', None) is None:
                raise ValueError('a singlet chosen by its transition needs its '
                                 "root followed (bse.track 'overlap' or "
                                 "'anchor'), not taken by index")
            self.chain.follower.hand_over(
                transition_anchor(self.mol, mf, self._transition))
        return self.chain

    def __call__(self, h, e):
        h = np.asarray(h, float)
        last = self._last
        if (last is not None and float(e) == last[1]
                and np.array_equal(h, last[0])):
            # the same operator at the same nuclei: the stored answer, not a
            # second SCF, forward and relaxed density (a gas-phase loop's every
            # cycle, the force after a converged loop)
            r = last[2]
            return StateResult(r.energy, np.array(r.dm_eff), dict(r.info))
        r = self._evaluate(h, e)
        self._last = (h.copy(), float(e), StateResult(
            r.energy, np.array(r.dm_eff), dict(r.info)))
        return r

    def _ground_chain(self, mol, mf):
        """The dRPA ground chain (module docstring, The ground state): built
        on the first call's mean field `mf` at `mol`, by the chain builder
        where it builds one (`build_ground`, a declared ground row), else on
        the excited chain's factorization where there is one, separable or
        density fitted."""
        if self.ground_chain is None:
            build = getattr(self.build_chain, 'build_ground', None)
            if build is not None:
                self.ground_chain = build(mol, mf)
            else:
                factorization = (None if self.chain is None else
                                 getattr(self.chain, 'factorization', None))
                kind = (DFRPAGroundStateChain
                        if isinstance(factorization, DFFactorization)
                        else RPAGroundStateChain)
                self.ground_chain = kind(
                    mol, self._no_factory, numerics=self.numerics, mf=mf,
                    factorization=factorization)
        return self.ground_chain

    def _ground_state(self, r, e):
        """(E_0, D_0, info) in the call's operator: E_ref and D_ref of the
        reference, or E_HF + E_c^dRPA and D_ref + its relaxed correlation
        density (`RPAGroundStateChain.correlation_density`)."""
        info = {'e_ref': r.energy}
        if self.ground == 'dft':
            return r.energy, r.dm_eff, info
        mf = self.mf
        chain = self._ground_chain(self.mol, mf)
        d_c, e_c = chain.correlation_density(self.mol, mf)
        e0 = ground_state_energy(declared_ground_state(mf, 'rpa'), mf,
                                 self.mol, e_corr=e_c)
        e_0, e_c, d_c = lockstep((float(e0.total) + float(e), e_c, d_c))
        return e_0, r.dm_eff + d_c, dict(info, e_0=e_0, e_c=e_c)

    def _evaluate(self, h, e):
        self._release_last_call()
        r = self._scf(h, e)
        if self.spin is None:
            e_0, d_0, info = self._ground_state(r, e)
            return StateResult(e_0, d_0, dict(info, flags=r.info['flags']))
        mf = self.mf
        chain = self._chain(mf)
        # the excited chain first: the ground chain reads its factorization
        e_0, d_0, info = self._ground_state(r, e)
        omega = self._omega(chain)
        drho = lockstep(chain.excitation_density(
            self.mol, mf, relaxed=self.loop_density == 'relaxed',
            frozen_field=True))
        dip = dipole_change(self.mol, drho)
        flags = list(r.info['flags'])
        contested_density(chain, self.mol, mf, flags)
        return StateResult(e_0 + omega, d_0 + drho, dict(info, **{
            'omega': omega, 'delta_density': drho,
            'delta_dipole': dip, 'flags': flags}))

    def _omega(self, chain):
        """Omega of the followed root on this call's mean field, rank 0's."""
        omega = float(lockstep(np.array([chain.excitation(self.mol,
                                                          self.mf)]))[0])
        if self._transition is not None and self.picked is None:
            # the root the named transition chose at the first evaluation
            self.picked = int(followed_root(chain, self.mol))
        return omega

    def excitation_in(self, h, e):
        """(Omega, flags) of the excited state in the operator (h, e): this
        model's call without the ground state's energy and without a density,
        so no reverse pass runs. The chain and the mean field it was taken on
        are `chain` and `mf`."""
        if self.spin is None:
            raise ValueError('the reference (spin None) has no excitation')
        r = self._scf(np.asarray(h, float), e)
        # the answer held for a repeated operator is another mean field's
        self._last = None
        return self._omega(self._chain(self.mf)), list(r.info['flags'])

    def reference_in(self, h, e):
        """The flags of the reference's mean field (`mf`) converged in the
        operator (h, e): this model's call without a state and without the
        ground state's energy."""
        r = self._scf(np.asarray(h, float), e)
        # as in `excitation_in`
        self._last = None
        return list(r.info['flags'])

    def ground_correction(self):
        """{'correction', 'e_c'}: E_0 - E_ref of the dRPA ground state and its
        E_c^dRPA on the mean field of the last call
        (`RPAGroundStateChain.correction`), rank 0's."""
        if self.ground != 'rpa':
            raise ValueError(f'E_0 is {self.ground!r}, the reference\'s own '
                             'energy: it has no correction')
        return self._correction_on(self.mf)

    def ground_correction_in(self, field, q):
        """(`ground_correction`'s record, flags) with the reference's mean
        field converged in the charges `q` of `field` beside the last call's:
        `mf` stays that call's, and the next SCF starts from its density.
        (q, the mean field) is held as `moved`, what the force of it reads."""
        warm = self.reference.checkpoint()
        r = self.reference(*field.operator(q))
        mf = self.reference.mf.copy()
        self.reference.restore(warm)
        self.moved = (np.array(q, float), mf)
        return self._correction_on(mf), list(r.info['flags'])

    def _correction_on(self, mf):
        """`ground_correction`'s record on the mean field `mf`."""
        value, e_c = lockstep(self._ground_chain(self.mol, mf).correction(
            self.mol, mf))
        return {'correction': float(value), 'e_c': float(e_c)}

    def ground_correction_force(self, field):
        """(natm, 3) d(E_0 - E_ref)/dR on the mean field of the last call,
        taken in the reference's equilibrium charges in `field`, which follow
        its density (`RPAGroundStateChain.correction_gradient`)."""
        return np.asarray(self.ground_chain.correction_gradient(
            self.mol, self.mf,
            lambda mf: self.equilibrated_mean_field(mf, field))[0], float)

    @property
    def loop_density(self):
        """The density this model hands a loop: its Numerics'
        solvent.loop_density for an excited state, 'relaxed' for the reference
        (its SCF density is its own dE/dh)."""
        if self.spin is None:
            return 'relaxed'
        solvent = getattr(getattr(self, 'numerics', None), 'solvent', None)
        return getattr(solvent, 'loop_density', 'relaxed')

    def _require_stationary(self, what):
        """Refuse `what`, a derivative of G, where the loop's settings leave G
        non-stationary in the charges or its surface not one function."""
        if self.loop_density != 'relaxed':
            raise ValueError(
                f"solvent.loop_density={self.loop_density!r}: {what} on a loop "
                'built on the unrelaxed density is not dG/dR (G is not stationary '
                "in the charges); 'unrelaxed' serves energy-only loops alone")
        if self.loop_qp_branch != 'refit':
            raise ValueError(
                f"solvent.loop_qp_branch={self.loop_qp_branch!r}: {what} on "
                "a loop whose rebuilt chains carry their roots; 'carried' "
                'serves energy-only loops alone')

    def force(self, h, e):
        """(F, info) in the fixed charges (module docstring): the reference's
        force (`mean_field_force`) on the mean field this call handed the chain
        (`HFState.force` would converge it once more), plus dOmega/dR.
        Refused under solvent.loop_density 'unrelaxed': the loop's G is then
        not stationary in the charges, and this force assumes it is."""
        self._require_stationary('a force')
        r = self(h, e)
        if self.ground == 'rpa' and self.spin is not None:
            # E_0 + Omega in the charges held, as one Lagrangian where it is
            # defined (`rpa_bse_surface.drpa_state_force`)
            F = np.asarray(drpa_state_force(self.ground_chain, self.chain,
                                            self.mol, self.mf)[0], float)
        elif self.ground == 'rpa':
            # E_HF's coefficient-fixed derivative plus dE_c/dR, in the
            # charges held
            F = np.asarray(self.ground_chain.total_gradient(self.mol, self.mf)[0],
                           float)
        else:
            # the chain solves every geometry in its reference's span
            F = np.asarray(mean_field_force(self.mf, self.numerics,
                                            held_span=True), float)
        if self.spin is not None and self.ground != 'rpa':
            F = composed_force((F, self.mf.e_tot, {}),
                               self.chain.excitation_gradient(self.mol,
                                                              self.mf))[0]
        return lockstep(F), dict(dm_eff=r.dm_eff, lr=[], flags=r.info['flags'])

    def held_operator_response(self, numerics, what):
        """`solvated_hessian.HeldOperatorResponse` of the last call, a
        singlet's linear-response term included
        (`rpa.dressed_exchange`)."""
        self._require_stationary('a Hessian')
        rpa, excited = self.ground == 'rpa', self.spin is not None
        if not rpa and not excited:
            return self.reference.held_operator_response(numerics, what)
        mol, mf = self.mol, self.mf
        chain = (self.ground_chain if rpa
                 else self.chain.bare_chain(mol, what))
        raw = chain.hessian_tangents(mol, mf, what, held_operator=True)
        targets, y_extra, weights, record = [], 0.0, None, {}
        if rpa:
            targets.append(chain.hessian_target(mol, mf))
            y_extra = exx_double_counting_Y(mf, chain.nocc)
        if excited:
            # a declared ground row builds its own (`_ground_chain`)
            if rpa and not same_factorization(self.chain.factorization,
                                              chain.factorization):
                raise NotImplementedError(f'{what}: the ground and the excited '
                                          'chain stand on two factorizations')
            omega, record = self.chain.hessian_target(mol, mf, what)
            targets.append(omega)
            y_extra = y_extra + self.chain.static_shift_response(mf, omega)
            weights = omega.partials()[2]
        held, tangents = chain.lagrangian_columns(
            mol, mf, what, raw, SummedTarget(*targets), y_extra,
            shift_weights=weights, double_counting=rpa)
        return HeldOperatorResponse(mf, raw, tangents, held, record)

    def loop_response(self, h, field, numerics):
        """The reference's `HFState.loop_response`, on the mean field of its
        last call (this model's); an excited state has none."""
        if self.spin is not None:
            raise ValueError('the loop response is the reference\'s (spin None): '
                             'the slow charges follow the ground state')
        if self.ground == 'rpa':
            return self._drpa_loop_response(h, field, numerics)
        return self.reference.loop_response(h, field, numerics)

    def one_shot(self, ground, field, ground_loop, flags=None):
        """`one_shot_solvation.one_shot` of this state on the reference's
        model `ground` and its loop `ground_loop` in `field`; of the dRPA
        ground state itself `one_shot_ground`."""
        scheme = one_shot_ground if self.spin is None else one_shot
        return scheme(ground, self, field, ground_loop=ground_loop,
                      flags=flags)

    def one_shot_force(self, ground, field, ground_loop, flags=None):
        """`one_shot_force.force` of this state after `one_shot` with the
        same arguments."""
        return one_shot_force.force(ground, self, field, ground_loop, flags)

    def equilibrated_mean_field(self, mf, field):
        """`mf`, the mean field the chain read in this model's last call, made
        in the ground state's equilibrium charges in `field`, as the
        self-consistent field of the continuum (`HFState.in_continuum`)."""
        return self.reference.in_continuum(mf, field)

    def _drpa_loop_response(self, h, field, numerics):
        """Tr[h dD_0/dR] of the dRPA ground state's loop in `field`, this
        model's last call its converged cycle (module docstring, The
        response of S0's loop): `solvation_loop.loop_response_by_difference`
        on fresh models of this surface at these nuclei, each warm-started
        from this model's SCF."""
        from src.environments import solvation_loop as sl
        if self._last is None:
            raise ValueError('the loop response is read on the converged loop: '
                             'call this model in its loop first')

        def fresh():
            moved = self.at(self.mol, self.make_scf)
            moved.reference.restore(self.reference.checkpoint())
            return moved
        return sl.loop_response_by_difference(fresh, h, field,
                                              self._last[2].dm_eff, numerics)

    def identity(self):
        """What this model computes (module docstring)."""
        out = dict(self.reference.identity(), model='GW-BSE', spin=self.spin,
                   root=self.state, bse_tda=bool(self.bse_tda),
                   lr=self.environment is not None,
                   numerics=self.numerics.identity())
        if self.ground != 'dft':
            # E_ref models keep the key their checkpoints were written under
            out['ground'] = self.ground
        builder = getattr(self.build_chain, 'identity', None)
        if builder is not None:
            out['chain'] = builder()
        return out

    def adopt_chain(self, chain, ground=None):
        """Take `chain`, one rebuilt from a record, as the chain every later
        geometry moves (`surface_key`: the reference's is its ground chain),
        and `ground` as the dRPA ground chain beside it (`ground_half`). This
        model does not own them: it builds no chain of its own and discards
        none."""
        if self.spin is None:
            self.ground_chain, self._owns_ground = chain, False
            return
        self.chain, self._owns_chain = chain, False
        if ground is not None:
            self.ground_chain, self._owns_ground = ground, False

    def rebuild_ground_half(self):
        """The dRPA ground chain beside an adopted chain whose record does
        not hold it: built again where the first call built it, at the
        chain's reference geometry, on its mean field and that one's fit,
        and its factors taken there once, since a default pivot count grows
        at the reference alone (`FrozenFactorization.refused`)."""
        chain = self.chain
        with held_scf_fit(chain.scf_frames, chain.scf_layout()):
            self._ground_chain(chain.mol0, chain.mf0).factors_at(
                chain.mol0, chain.mf0)
        self._owns_ground = False

    def ground_chain_frozen_at(self, mol, h, e):
        """The ground chain a reference on this one's SCF frames freezes on
        a first call in (h, e) at the nuclei of `mol`."""
        first = GWBSEState(mol, self.make_scf, numerics=self.numerics,
                           build_chain=self.build_chain,
                           scf_frames=self.scf_frames, ground=self.ground)
        first(h, e)
        return first.ground_chain

    def checkpoint(self):
        """The arrays `restore` needs (module docstring)."""
        out = self.reference.checkpoint()
        owns = (self._owns_chain if self.spin is not None
                else self.ground == 'rpa' and self._owns_ground)
        if owns and self._first is not None:
            out['first_h'], out['first_e'] = self._first[0], np.array(self._first[1])
            if self.rebuilds and self._rebuilt_warm is not None:
                # the chain in force is one a refreeze built (module docstring)
                out['rebuilt'] = self._rebuilt_record()
        return out

    def _rebuilt_record(self):
        """What the chain a refreeze asked for was built from (module
        docstring, Checkpoint), for `restore`."""
        frames = self.scf_frames
        return dict(
            rebuilds=int(self.rebuilds), root=int(self.state),
            picked=None if self.picked is None else int(self.picked),
            absorbed=self._absorbed, tied=tuple(self._tied),
            links=tuple(getattr(self, '_links', ())),
            pivot_floor=(None if self._pivot_floor is None
                         else int(self._pivot_floor)),
            time_floor=self._time_floor,
            handover=(None if self._handover is None else
                      tuple(_held_record(held) for held in self._handover)),
            warm=self._rebuilt_warm,
            carried=(None if self._carried is None else
                     {k: np.array(v) for k, v in self._carried.items()}),
            frames=(None if not frames.captured else
                    {'frames': frames.frames, 'layout': frames.layout}))

    def _take_rebuilt(self, record):
        """Set this unbuilt model where a refreeze left the one `record`
        was written from (`_rebuilt_record`), its next call building that
        chain."""
        self.state = int(record['root'])
        self.picked = record['picked']
        self._absorbed = tuple(tuple(int(p) for p in g)
                               for g in record['absorbed'])
        self._tied = tuple(record['tied'])
        self._links = tuple(record['links'])
        self._pivot_floor = record['pivot_floor']
        self._time_floor = record.get('time_floor')
        self._handover = (None if record['handover'] is None else
                          tuple(self._held_state(held)
                                for held in record['handover']))
        self.rebuilds = int(record['rebuilds'])
        frames = record['frames']
        if frames is not None and not self.scf_frames.captured:
            self.scf_frames.frames = frames['frames']
            self.scf_frames.layout = frames['layout']
            self.scf_frames.captured = True
        self._rebuilt_warm = record['warm']
        self._carried = record.get('carried')
        self.reference.restore(record['warm'])

    def _held_state(self, held):
        """A followed state (mol, mo_coeff, X, Y) of `_held_record`, its
        molecule this model's where it stands at these nuclei."""
        coords = np.asarray(held['coords'], float)
        mol = (self.mol if np.array_equal(coords, self.mol.atom_coords())
               else molecule_at(self.mol, coords))
        return (mol, held['mo_coeff'], held['X'], held['Y'])

    def restore(self, saved):
        """Take back what `checkpoint` held: the same chain, then the warm
        start."""
        unbuilt = (self.chain is None if self.spin is not None
                   else self.ground == 'rpa' and self.ground_chain is None)
        if unbuilt:
            if 'first_h' not in saved:
                raise ValueError('the checkpoint holds no chain of its own (a model '
                                 'moved with `at`): restore it on a model built with '
                                 'the same chain')
            if saved.get('rebuilt') is not None:
                self._take_rebuilt(saved['rebuilt'])
            self(saved['first_h'], float(saved['first_e']))
        self.reference.restore(saved)


def _held_record(held):
    """A followed state (mol, mo_coeff, X, Y) as a record: the molecule by its
    coordinates (Bohr)."""
    mol, mo_coeff, x, y = held
    return {'coords': np.asarray(mol.atom_coords(), float),
            'mo_coeff': None if mo_coeff is None else np.asarray(mo_coeff),
            'X': None if x is None else np.asarray(x),
            'Y': None if y is None else np.asarray(y)}


def _settings(environment):
    """What fixes a continuum's linear-response answer: its model, eps_inf
    and cavity settings (None for none)."""
    if environment is None:
        return None
    optical = environment.optical
    cavity = tuple(sorted((k, np.asarray(v).tobytes() if isinstance(v, np.ndarray)
                           else v) for k, v in optical.cavity_settings.items()))
    return optical.method, float(optical.eps_optical), cavity


def carried_floor(chain):
    """The default pivot count a chain built after `chain` starts from
    (`FrozenFactorization.carried_floor`); None for a chain without a
    factorization of its own, or one that never grew."""
    factorization = getattr(chain, 'factorization', None)
    return None if factorization is None else factorization.carried_floor()


def time_floor(chain):
    """The time points the continued self-energy of `chain` stands on, which a
    chain built after it takes at least; None on every other route."""
    grid = getattr(chain, 'qp_continued', None)
    return None if grid is None else len(grid.tau)
