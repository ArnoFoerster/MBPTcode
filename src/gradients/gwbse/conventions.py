"""Every discrete choice an excited-state surface freezes, in one object keyed
by orbital identity.

A BSE@GW surface is E(R; C) with C a set of discrete conventions fixed at a
reference geometry, because each is a step in the surface if re-decided per
geometry: the explicit quasiparticle set and the roots of it flagged at Z
outside (0, 1],
the adaptive partition and the probe each hole borrows, the roots each
state follows (the reference's, then each accepted geometry's, with the
labels of the poles bracketing them) and their pole strengths, pole-model
positions and verdicts, the inside scissor, the
truly degenerate blocks and the quasiparticle-Hamiltonian groups with their
common poles and seeds, the scissor outside the set (tiers or curve), and the
contour-deformation quadrature. `FrozenConventions` holds all of them.

ORBITAL IDENTITY, NOT INDEX. Every convention is stored per SLOT, the index
an orbital had at the reference geometry, and each slot carries its orbital
(the key). At a displaced geometry `at` matches the orbitals there to the
keys by overlap and returns the index view the kernels read
(`ResolvedConventions`). The match is by UNITS, not by orbitals one at a
time: a near-degenerate group of the explicit set (a subspace of the
quasiparticle Hamiltonian, a truly degenerate block, or the orbitals the
switched pairs chain (`hold_switched`) or, without the switch, the Kohn-Sham
pair rule can take at one energy (`hold_ks_pairs`)) is matched by its
span, the projector overlap of the orbitals there with the group's keys, so
orbitals rotating into each other inside a group change nothing; every other
explicit orbital is a unit of its own; the holes and outside orbitals that
carry one and the same frozen shift are one unit per side of the gap, since
how they rotate among themselves changes nothing either. An orbital of the
displaced geometry belongs to the unit holding most of it -- compared in
atomic orbitals that move and turn with their atoms (`body_overlap`), so
neither a rigid motion nor an orbital simply following its atoms moves
anything -- and the
conventions are REFUSED (`ConventionsLost`, a step too long) when a unit
does not get back as many orbitals as it has, or one of them holds less than
CONVENTION_SPAN_MIN of its weight in the unit's span: the orbital left its
group's span, mixed with another unit, and which convention it carries is
no longer a function of the geometry. Past the crossing, held again by one
unit, it carries that unit's conventions.

A SWAP IS A RELABEL, A MIX IS A REFREEZE. Two orbitals that trade places in
the energy order and each stay above CONVENTION_SPAN_MIN in one unit's span
are matched to their new indices and carry their conventions there: nothing
is refrozen. An orbital whose weight is split between a unit and another
below CONVENTION_SPAN_MIN is real mixing; the refusal names, per lost unit,
the slots outside it that hold at least 1 - CONVENTION_SPAN_MIN of an
orbital the unit needs (`ConventionsLost.mixing`), and the unit's slots
that mixed (`ConventionsLost.links`). `absorb` records each such
unit with its partners, and a refreeze (`ExcitedStateChain.refreeze`) makes
the partners explicit and one quasiparticle-Hamiltonian group with the unit,
so the mixed pair is matched by its span from there on; every later refreeze
carries what was absorbed (`absorbed`). A partner the reference cut sends to
the outside again takes the slots of the unit it mixed with along
(`absorbed_links`, `QuasiparticleSet.demote_beyond_reach`): the pair then
mixes inside the outside unit, which is matched as a whole.

THE KEYS TRAVEL WITH THE WALK. `commit` (an accepted step) makes the orbitals
matched there the keys, so every match is between neighbouring geometries
and the overlaps stay near one over a long walk; a group's frozen
Hamiltonian seed is carried into the new keys' basis by the rotation between
them, and each quasiparticle's followed branch becomes the root its solve kept
there (`hold_qp_branch`). A permutation found at an accepted step stays with
the slots.

At the geometry the keys belong to, with the same orbitals, the view reads
the storage itself; at a displaced geometry where every unit is matched to
the indices it holds it reads the storage as well, so a finite difference
around the reference reads the conventions the reference froze, bitwise.

ONE WRITE PATH. The view is read-only. A convention is written by a method of
`FrozenConventions` that takes the view it was decided in, and only where
that view's indices are the slots (`perm` None): a convention decided where
an orbital holds another slot would be stored under the wrong orbital, so it
is refused (`ConventionsWriteRefused`) instead. What a chain sets before its
first forward anchors the keys goes through `set_up`, refused once anchored;
the quadrature and a settled set, which no slot carries, through their own
methods.
"""
import collections
import contextlib
import contextvars
import copy
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.Base.numerics.constants import (CONVENTION_SPAN_MIN, EVALUATION_CACHE_SIZE,
                                         HARTREE_TO_EV)
from src.Base.geometry.geometry import molecule_at
from src.Base.numerical_flags import flag
from src.Base.step_failed import StepFailed, convention_events_answered
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.GW.qp_selection import AdaptivePartition, merged_blocks
from src.SingleReference.GW.sum_over_poles import PoleSupport
from src.gradients.evaluation import geometry_hash
from src.gradients.state_identity import body_overlap


class ConventionsLost(StepFailed):
    """An orbital of the displaced geometry left the span of the frozen unit
    it belongs to, so the convention it carries cannot be told.

    mixing: ((unit slots, partner slots), ...), the slots outside each lost
    unit that took its weight, in the slots of `conventions`, the object that
    refused (empty where no partner holds enough of it); what `absorb`
    takes.
    links: ((edge slots, partner slots), ...), for the entries of `mixing`
    whose unit has slots that mixed: those of the unit's slots whose orbital
    here holds less than CONVENTION_SPAN_MIN of its span or went to another
    unit, beside the partners; what `absorb` keeps as `absorbed_links`.
    In a set with no quasiparticle-Hamiltonian group (`mixing` then empty),
    the links of explicit units that mixed with orbitals outside the set
    (`_edge_to_outside`).
    ties: the slot pairs (p, q) of a switched chain at a tie, which join one
    group (`_flag_switched_mixed`); empty for a unit that lost its orbitals.
    A tie leaves the units as they were (a switched chain is one unit), so a
    rebuild for it is judged by its groups (`holds_together`).
    diagonal_swap: the explicit slots that mixed only with each other in a
    set with no quasiparticle-Hamiltonian groups (the diagonal scheme): no
    refreeze can match them, and the message names the remedy; the set they
    belong to is still one span (`FrozenConventions.rebuild`)."""

    def __init__(self, message, mixing=(), conventions=None, links=(),
                 ties=(), diagonal_swap=()):
        super().__init__(message)
        self.mixing = tuple(mixing)
        self.conventions = conventions
        self.links = tuple(links)
        self.ties = tuple(ties)
        self.diagonal_swap = tuple(diagonal_swap)


class ConventionsWriteRefused(AssertionError):
    """A convention written through a view whose indices are not the slots,
    where it would be stored under another orbital."""


@dataclass(frozen=True)
class Unit:
    """Orbitals matched together: `slots` at the keys' geometry; `kind` is
    'group' (a near-degenerate group of the explicit set), 'explicit' (one
    explicit orbital) or 'shared' (holes and outside orbitals carrying one
    frozen treatment, matched as a whole)."""

    kind: str
    slots: tuple


#: Fields a record leaves out while they are None, so conventions frozen
#: without the option they belong to keep the record they had before it.
UNRECORDED_WHEN_NONE = ('qp_offdiagonal', 'qp_offdiagonal_record',
                        'qp_offdiagonal_poles', 'qp_switched', 'tied',
                        'qp_lost', 'absorbed_links', 'outside_curve_layout',
                        'outside_identity', 'qp_recovered_links',
                        'sop_pattern', 'sop_active', 'qp_offdiagonal_active',
                        'qp_carried', 'qp_cut_before', 'zero_frequency',
                        'level_reference', 'qp_every', 'qp_own_shift',
                        'qp_continued', 'qp_as_named')


def level_entry(view, members, vector, chosen_at):
    """What a quasiparticle surface keeps of the level it took at the
    geometry of `view`: `vector`, its coefficients (norb,) on the orbitals in
    slot order (`members` are the orbitals here that `vector` came on);
    `chosen_at`, the `geometry_hash` where no level before it decided, the
    reference the path of continued levels starts from."""
    perm = view.permutation()
    whole = np.zeros(len(perm))
    whole[np.asarray(members, int)] = vector
    return {'vector': whole[perm], 'chosen_at': str(chosen_at)}


@dataclass(eq=False)
class FrozenConventions:
    """The frozen conventions of one surface, per slot (module docstring).

    Fields named as the chain has always exposed them; the chain's
    attributes of the same names are views of these.
    """

    key_mol: object = None
    key_mo: np.ndarray = None
    nocc: int = None
    # the explicit set, and the candidates (or declared set) it came from
    qp_set: np.ndarray = None
    window: tuple = ()
    # explicit roots of pole strength outside (0, 1] at the reference, kept
    # as solved: {slot: record}
    qp_z_outside: dict = field(default_factory=dict)
    # the explicit orbitals the reference's first solve found no
    # quasiparticle for (pole strength at or below QP_WINDOW_Z_MIN), moved
    # outside the set, {orbital: record}; None before that solve decided
    qp_low_weight: dict = None
    qp_set_settled: bool = False
    # the adaptive partition (holes and probes) and how it was chosen
    qp_partition: object = None
    qp_selection: dict = None
    # grow-only refreeze: the explicit set carried from the surface before
    qp_floor: tuple = None
    # the quasiparticle branch: each state's root at the reference, its pole
    # strength, the labels of the poles bracketing it (None where the poles
    # are unknown) and the pole positions; and the root and labels the last
    # accepted geometry kept, {slot: (w, labels)}, which the next geometry
    # follows (`commit`)
    qp_seed_weights: dict = field(default_factory=dict)
    qp_seeds: dict = field(default_factory=dict)
    qp_seed_brackets: dict = field(default_factory=dict)
    qp_follow: dict = field(default_factory=dict)
    # the slots whose followed branch a walk pinned after a switch to the
    # quasiparticle at a trial geometry: followed without a switch
    # (`pin_qp_branch`)
    qp_pinned: set = field(default_factory=set)
    # the roots a solvation loop's refreeze carried from the chain before,
    # {slot: root}, set up before the first forward under
    # solvent.loop_qp_branch 'carried' (`GWBSEState.refreeze_here`): the
    # reference solve follows each by energy instead of selecting the root of
    # largest pole strength, and freezes the root it reaches; None without
    # one, and then left out of the record
    qp_carried: dict = None
    # the slots whose followed branch a walk lost at a trial geometry with no
    # quasiparticle left there (`lose_qp_branch`): the next refreeze moves
    # each outside the set (`QuasiparticleSet.demote_low_weight`), and every
    # later one carries it; None while none was lost, and then left out of
    # the record
    qp_lost: tuple = None
    # the slots the surfaces this one was refrozen from, the last or an earlier
    # one, had moved outside the set at their references (`rebuild`): this
    # reference moves each outside again, one way, a slot the set holds for a
    # convention included (`QuasiparticleSet.demote_low_weight`); None on a
    # surface not refrozen from one that cut, and then left out of the record
    qp_cut_before: tuple = None
    sop_poles: dict = field(default_factory=dict)
    # {slot: `sum_over_poles.pole_pattern`}: the discrete shape of each
    # frozen pole set -- how many poles the fit kept, how many merged, how
    # many sit on each bound -- beside the positions; None in conventions
    # frozen before it was kept, and then left out of the record
    sop_pattern: dict = None
    # {slot: (n_poles, norb) bool}: the poles each column (an orbital of the
    # convolution, in slot order) of the frozen pole set keeps residue on
    # (`sum_over_poles.PoleSupport`); None in conventions frozen before the
    # active sets were kept, and then left out of the record: a slot without
    # one keeps every pole on every column, the fit it was frozen with
    sop_active: dict = None
    # inside scissor: frozen shifts of set members the pole condition excludes
    scissor_map: dict = field(default_factory=dict)
    # (set key, positions) of the truly degenerate blocks, and the record
    qp_blocks: tuple = None
    qp_block_record: dict = None
    # (set key, groups) of the quasiparticle Hamiltonian, the groups carried
    # from the surface before, and the record
    qp_subspaces: tuple = None
    # the parts of the groups the quasiparticle Hamiltonian couples, slot
    # tuples: the window's (`QuasiparticleSet._frozen_qp_subspaces`); a member
    # outside them is matched with its group and solved diagonally. None in
    # conventions frozen before they were kept, which couple every group whole
    qp_coupled: tuple = None
    # slots `ExcitedStateChain.absorb_groups` added to the explicit set: no
    # window couples them
    absorbed_added: tuple = ()
    carried_subspaces: tuple = ()
    qp_subspace_record: dict = None
    # (set key, members) of the off-diagonal window (`QPNumerics.offdiagonal`),
    # its record and {orbital: poles} fitted for the members the pole model
    # does not carry; None without one, and then left out of the record
    qp_offdiagonal: tuple = None
    qp_offdiagonal_record: dict = None
    # slot tuples: the units the switched pairs (`QPNumerics.switch`) chain
    # together at the keys' geometry, each matched as one unit; None without
    # the switch, and then left out of the record
    qp_switched: tuple = None
    qp_offdiagonal_poles: dict = None
    # {slot: (n_poles, norb) bool}: the active sets of the window's fitted
    # poles, as `sop_active`; None where the window kept none
    qp_offdiagonal_active: dict = None
    # per group (slot tuple): its common poles and its frozen Newton seed
    group_poles: dict = field(default_factory=dict)
    group_seeds: dict = field(default_factory=dict)
    # holes the quasiparticle Hamiltonian made explicit: {slot: group}
    group_promoted: dict = field(default_factory=dict)
    # outside the set: {slot: shift}, {slot: the probe slots it borrows
    # from}, {side: curve}, and what the surface before had
    outside_shift: dict = None
    outside_probe: dict = None
    outside_curve: dict = field(default_factory=dict)
    outside_shift_before: dict = None
    outside_curve_before: dict = None
    # {'pass': the refreeze-loop pass this surface was rebuilt in, 'sides':
    # {side: `OutsideCurve.structure`}}: what its curves keep of the curves
    # of the surface it was rebuilt from (`Base.curve_layout`, from pass 2);
    # None outside the loop, and then left out of the record
    outside_curve_layout: dict = None
    # {slot: the least weight a probe of the outside curves kept on the
    # orbital it was matched to, over the steps committed since the curves
    # were placed}: whether a later pass can carry the curves' structure
    # (`curve_layout_at`, CONVENTION_SPAN_MIN); None until a step moved one
    outside_identity: dict = None
    # the shape of the shift beyond the set (OUTSIDE_SCISSOR_MODES)
    outside_scissor: str = 'tiers'
    # the contour-deformation quadrature: its points, weights, the
    # imaginary-time grid it is the frequency axis of, w0 and the range the
    # tau axis is fitted on; its size, fixed or not, floor, and asked
    nu: np.ndarray = None
    wt: np.ndarray = None
    gw_grid: object = None
    w0_cd: float = None
    e_min_gw: float = None
    e_max: float = None
    nfreq_cd: int = None
    # the static W's tau count: the minimax count of the reference gap, or
    # the one a surface before this grew to and carried over exactly
    ntau_w: int = None
    cd_sized: bool = False
    nfreq_cd_floor: int = 0
    nfreq_cd_asked: int = None
    # whether a forward has frozen anything yet, and where (`geometry_hash`
    # of the reference geometry): before it the keys follow another mean
    # field at the keys' geometry
    anchored: bool = False
    anchored_at: str = None
    # every accepted step that moved a slot: {'step', 'moved': {slot: index}}
    moves: list = field(default_factory=list)
    commits: int = 0
    # slot -> index at the keys' geometry, None where they are the same
    key_index: tuple = None
    # slot tuples: units that mixed with orbitals outside them, each with
    # those orbitals, which a refreeze makes explicit and one group (`absorb`)
    absorbed: tuple = ()
    # slot pairs absorbed from a switched pair at a tie (`_matched`): a
    # refreeze couples each whole on its group poles, whatever the window
    tied: tuple = None
    # ((edge slots, partner slots), ...): per absorbed mixing, the unit's
    # slots that mixed and the partners they mixed with (`absorb`); where a
    # reference cut sends a partner out, its edge slots leave with it
    # (`QuasiparticleSet.demote_beyond_reach`), so a mixed pair is never
    # split between the explicit set and the outside. None without any
    absorbed_links: tuple = None
    # the (edge slots, partners) the refusal this surface was rebuilt to
    # recover from linked (`recovering_refusal`): an edge of them whose
    # partner leaves the set at this reference leaves with it
    # (`QuasiparticleSet.demote_low_weight`); None in every other rebuild,
    # and then left out of the record
    qp_recovered_links: tuple = None
    # the grids of the self-energy at zero imaginary frequency
    # (`qp_zero_frequency.ZeroFrequencyGrid`), of no slot; None on every
    # other route, and then left out of the record
    zero_frequency: object = None
    # the grids of the self-energy continued from the imaginary axis
    # (`qp_continued.ContinuedGrid`), of no slot; None on every other route,
    # and then left out of the record
    qp_continued: object = None
    # {slot: `level_entry`}: the one-body level each orbital's quasiparticle
    # surface stood on at the keys' geometry, which the next geometry
    # continues by overlap (`ExcitedStateChain._coupled_level`); None until a
    # level was asked for, and then left out of the record
    level_reference: dict = None
    # True where the explicit set is every orbital on a self-energy that
    # stands in for the pole model (`qp_elements`): the orbitals keep their
    # conventions by their place in the energy order, one unit on each side of
    # the gap, as the dense quasi-boson surfaces keep theirs; None otherwise, and then
    # left out of the record
    qp_every: bool = None
    # {slot: (shift, Z)} of the orbitals of such a set with no quasiparticle
    # at the reference: the shift each carries on its mean-field energy
    # (`QuasiparticleSet.freeze_own_shifts`); None before the reference's
    # solve and on every other set, and then left out of the record
    qp_own_shift: dict = None
    # True where the explicit set was declared by name (no admitted or
    # adaptive set) on a self-energy that stands in for the pole model: every
    # member is solved, whatever the pole condition says of it
    # (`QuasiparticleSet.demote_beyond_reach`); None otherwise, and then left
    # out of the record
    qp_as_named: bool = None

    def __post_init__(self):
        # {geometry_hash: {slot: (w, labels)}}: the branch each solve kept at
        # the last geometries, until `commit` adopts one (`hold_qp_branch`)
        self._held_branch = collections.OrderedDict()
        # {geometry_hash: slot tuples}: the switched units each forward
        # chained at the last geometries, until `commit` adopts one
        self._held_switched = collections.OrderedDict()
        # {geometry_hash: {slot: (`level_entry`, the orbitals its vector is
        # on, in slot order)}}: the level each solve took at the last
        # geometries, until `commit` adopts one (`hold_level`)
        self._held_level = collections.OrderedDict()
        # slot pairs at a tie a bare evaluation has warned about (`_matched`)
        self._tie_warned = set()

    def to_record(self):
        """Every field, the keys' molecule as its coordinates (Bohr): what
        `from_record` rebuilds this object from (`record_io` writes it)."""
        out = {f.name: copy.deepcopy(getattr(self, f.name))
               for f in fields(self) if f.name != 'key_mol'
               and not (f.name in UNRECORDED_WHEN_NONE
                        and getattr(self, f.name) is None)}
        out['key_coords'] = (None if self.key_mol is None else
                             np.array(self.key_mol.atom_coords(), float))
        return out

    @classmethod
    def from_record(cls, record, mol):
        """The conventions `to_record` wrote, the keys' molecule rebuilt
        from `mol` (basis and charge) at their coordinates; nothing is
        derived again."""
        held = dict(record)
        if held.pop('qp_demoted', None):
            # written when such a root left the set for the scissor: another
            # surface than one that keeps it
            raise ValueError(
                'these conventions demoted a quasiparticle root of pole '
                'strength outside (0, 1] to the scissor; such a root is now '
                'kept as solved, so the record is another surface: build it '
                'again')
        coords = held.pop('key_coords')
        # a record before the one root finder: its weights are no input now
        held.pop('pole_offsets', None)
        return cls(key_mol=None if coords is None else molecule_at(mol, coords),
                   **held)

    def live(self):
        """The view that IS the storage: the slots are this geometry's indices."""
        return ResolvedConventions(self, None, {})

    def at(self, mol, mf, one_set=False):
        """The `ResolvedConventions` at (mol, mf): the storage itself where
        every unit is matched to the indices it holds, a re-indexed copy
        where some unit moved, `ConventionsLost` where one cannot be matched.
        The view keeps the molecule it resolved (`ResolvedConventions.
        geometry`). one_set: the explicit set matched as one unit per side
        of the gap (`units`), for a reader of the set's membership alone
        (`rebuild`)."""
        view = self._at(mol, mf, one_set)
        view.mol = mol
        return view

    def set_at(self, mol, mf):
        """`at`, or where explicit orbitals mixed only with each other in
        the diagonal scheme (`ConventionsLost.diagonal_swap`), the view of
        the explicit set matched as one span (one_set): what a rebuild reads
        is the set's membership, which such a mix leaves as it was; another
        refusal is raised."""
        try:
            return self.at(mol, mf)
        except ConventionsLost as exc:
            if not exc.diagonal_swap:
                raise
            return self.at(mol, mf, one_set=True)

    def _at(self, mol, mf, one_set=False):
        if self.key_mo is None:
            return self.live()
        mo = np.asarray(mf.mo_coeff, float)
        if not self.anchored and np.array_equal(
                np.asarray(mol.atom_coords()),
                np.asarray(self.key_mol.atom_coords())):
            if self.level_reference:
                # a level carried over is written on the orbitals replaced
                self.level_reference = {
                    s: self._on_orbitals(e, self.key_mo, self.key_mol, mo)
                    for s, e in self.level_reference.items()}
            self.key_mol, self.key_mo = mol, mo.copy()
            return self.live()
        # rank 0 decides, so every rank resolves through the same path
        if lockstep(np.array([np.array_equal(
                np.asarray(mol.atom_coords()),
                np.asarray(self.key_mol.atom_coords()))
                and np.array_equal(mo, self.key_mo)]))[0]:
            return self.live()
        t = lockstep(body_overlap(self.key_mol, self.key_mo, mol, mo))
        perm = self._matched(t, one_set)
        rotations = {g: _polar(t[np.ix_(g, perm[list(g)])])
                     for g in self.group_slots()}
        own = t[np.arange(len(perm)), perm] ** 2
        # the weights themselves, for a span a set of slots keeps
        # (`ResolvedConventions.span_kept`)
        weight = t ** 2
        if np.array_equal(perm, np.arange(len(perm))):
            return ResolvedConventions(self, None, rotations, own=own,
                                       weight=weight)
        return ResolvedConventions(self, perm, rotations, own=own,
                                   weight=weight)

    def keyed_copy(self):
        """These conventions with keys of their own: the frozen values shared
        by reference, the keys, the group seeds carried with them and the
        record of moves owned, so a commit on one copy re-keys no other."""
        out = copy.copy(self)
        out.group_seeds = dict(self.group_seeds)
        out.qp_follow = dict(self.qp_follow)
        out.qp_pinned = set(self.qp_pinned)
        out.moves = list(self.moves)
        if self.level_reference is not None:
            out.level_reference = dict(self.level_reference)
        # a held level is written in the slot order of its owner's keys
        out._held_level = collections.OrderedDict(
            (k, dict(v)) for k, v in self._held_level.items())
        return out

    def anchor(self, mol):
        """Mark the conventions frozen, at the geometry of `mol`, once."""
        if not self.anchored:
            self.anchored, self.anchored_at = True, geometry_hash(mol)

    def commit(self, mol, mf):
        """Make the orbitals matched at (mol, mf) the keys: an accepted step.
        Each group's frozen seed is carried into the new keys' basis, and
        each quasiparticle follows from here the root its solve kept at
        (mol, mf) (`hold_qp_branch`); one no longer held keeps the branch it
        had."""
        if self.key_mo is None or not self.anchored:
            return
        view = self.at(mol, mf)
        if self._held_branch:
            self.qp_follow.update(
                self._held_branch.get(view.geometry, {}))
        if self._held_switched and view.geometry in self._held_switched:
            self.qp_switched = self._held_switched[view.geometry]
        perm = view.permutation()
        self._commit_levels(view, mol, mf)
        self.track_outside_identity(view)
        for g, rot in view.rotations.items():
            if g in self.group_seeds and rot is not None:
                self.group_seeds[g] = rot.T @ self.group_seeds[g] @ rot
        self.key_mol = mol
        self.key_mo = np.asarray(mf.mo_coeff, float)[:, perm].copy()
        self.key_index = (None if view.perm is None
                          else tuple(int(p) for p in perm))
        self.commits += 1
        if view.perm is not None:
            self.moves.append({'step': self.commits, 'moved': {
                int(s): int(p) for s, p in enumerate(perm) if s != p}})

    # What a chain sets before its first forward anchors the keys -- at its
    # construction, a refreeze's carry-over, a record read back -- and what a
    # forward fixes that no slot carries (the quadrature, a settled set), is
    # written by the two methods below and nowhere else.
    def set_up(self, **values):
        """Write `values` ({field: value}) before the first forward anchors
        the keys; refused once anchored, where a convention is written by the
        method that decides it in its view (module docstring)."""
        if self.anchored:
            raise ConventionsWriteRefused(
                f'{sorted(values)}: these conventions are anchored at '
                f'{self.anchored_at}; a chain is set up before its first '
                f'forward')
        names = {f.name for f in fields(self)}
        for name, value in values.items():
            if name not in names:
                raise AttributeError(f'FrozenConventions has no field {name!r}')
            setattr(self, name, value)

    def freeze_quadrature(self, fitted_range, quadrature):
        """The contour-deformation quadrature: `fitted_range` (e_min, e_max),
        the range its tau axis is fitted on, and `quadrature`, the (points,
        weights, imaginary-time grid, w0) `cd_frequency_grid` built, its
        point count `nfreq_cd`; one convention of no slot, built at
        construction and again where the first forward sizes or reopens it."""
        self.e_min_gw, self.e_max = fitted_range
        self.nu, self.wt, self.gw_grid, self.w0_cd = quadrature
        self.nfreq_cd = len(self.nu)
        if getattr(self, 'direct_chi0', False):
            # a density-fitted chain summing chi0 directly reads it at the
            # quadrature's own frequencies (`qp_factors.direct_frequency_grid`)
            from src.gradients.gwbse.qp_factors import direct_frequency_grid
            self.gw_grid = direct_frequency_grid(self.nu, self.wt)

    def quadrature_sized(self):
        """The first forward fixed the quadrature's size for the set."""
        self.cd_sized = True

    def settle_qp_set(self):
        """The reference solve has settled the explicit set."""
        self.qp_set_settled = True

    # Every write below takes the view it was decided in and stores by slot;
    # `_writable` admits only a view whose indices are the slots, so each
    # value is stored as given.
    def _writable(self, view, what):
        """Refuse writing `what` through `view` unless its indices are the
        slots of this object."""
        if view.conventions is not self:
            raise ConventionsWriteRefused(
                f'{what}: the view resolves another conventions object')
        if view.perm is not None:
            raise ConventionsWriteRefused(
                f'{what} would be frozen at a geometry where orbitals hold '
                f'other slots (slot: index here '
                f'{view.moved(range(len(view.perm)))}), and stored under '
                f'the wrong orbital. Conventions are decided at the '
                f'reference geometry; refreeze the surface here instead.')

    def freeze_qp_branch(self, view, weights, roots, sop_poles, labels=None):
        """Keep each orbital's first root (the one displaced geometries
        follow until a step is accepted), its pole strength, the labels of
        the poles bracketing it and its pole set, {index of `view`: value};
        True when a root was frozen here for the first time."""
        labels = {} if labels is None else labels
        new = sorted({int(p) for held, got in
                      ((self.qp_seed_weights, weights),
                       (self.qp_seeds, roots), (self.sop_poles, sop_poles))
                      for p in got if view.slot(p) not in held})
        if not new:
            return False
        self._writable(view, f'the quasiparticle branch of orbitals {new}')
        froze = any(int(p) not in self.qp_seeds for p in roots)
        for p, z in weights.items():
            self.qp_seed_weights.setdefault(int(p), float(z))
        for p, w in roots.items():
            if int(p) not in self.qp_seeds:
                self.qp_seeds[int(p)] = float(w)
                self.qp_seed_brackets[int(p)] = _labels(labels.get(p))
        new = {int(p): v for p, v in sop_poles.items()
               if int(p) not in self.sop_poles}
        for p, poles in new.items():
            self.sop_poles[p] = np.array(poles, float)
        active = _slot_active(view, new)
        if active:
            self.sop_active = {**(self.sop_active or {}), **active}
        return froze

    def freeze_sop_pattern(self, view, patterns):
        """Keep the discrete shape of each newly frozen pole set,
        {index of `view`: `pole_pattern`}; a slot that has one keeps it."""
        if not patterns:
            return
        self._writable(view, f'the pole patterns of orbitals {sorted(patterns)}')
        if self.sop_pattern is None:
            self.sop_pattern = {}
        for p, pattern in patterns.items():
            self.sop_pattern.setdefault(int(p), dict(pattern))

    def hold_qp_branch(self, view, roots, labels):
        """Hold the root each orbital's solve kept at the geometry of `view`
        and the labels of its poles, {index of `view`: value}, by slot, until
        `commit` makes them the branch the next geometries follow; the last
        EVALUATION_CACHE_SIZE geometries are held, as their evaluations are.
        A solve repeated there replaces its orbitals' entries."""
        if view.geometry is None or not roots:
            return
        held = self._held_branch.setdefault(view.geometry, {})
        self._held_branch.move_to_end(view.geometry)
        for p, w in roots.items():
            held[view.slot(p)] = (float(w), _labels(labels.get(p)))
        while len(self._held_branch) > EVALUATION_CACHE_SIZE:
            self._held_branch.popitem(last=False)

    def hold_level(self, view, orb, entry, mo):
        """Hold `entry` (`level_entry`), the level the surface of orbital
        `orb` took at the geometry of `view` on the orbitals `mo` there, by
        slot, until `commit` makes it the one the next geometries continue;
        taken at the keys' own geometry it is that one at once, also where a
        switched root changed the operator there since the last evaluation.
        Like the branch, the last EVALUATION_CACHE_SIZE geometries are
        held."""
        if view.geometry is None:
            return
        slot = view.slot(orb)
        held = self._held_level.setdefault(view.geometry, {})
        self._held_level.move_to_end(view.geometry)
        mo = np.asarray(mo, float)
        if view.perm is not None:
            mo = mo[:, view.perm]
        held[slot] = (entry, mo)
        while len(self._held_level) > EVALUATION_CACHE_SIZE:
            self._held_level.popitem(last=False)
        if (self.key_mol is not None
                and view.geometry == geometry_hash(self.key_mol)):
            self.level_reference = {
                **(self.level_reference or {}),
                slot: self._on_orbitals(entry, mo, self.key_mol, self.key_mo)}

    @staticmethod
    def _on_orbitals(entry, mo, mol, onto):
        """`entry` with its vector on the orbitals `onto` in place of `mo`,
        both in slot order at the one geometry `mol`: two mean fields there
        agree in neither the phases nor the turn of a degenerate pair, and
        the vector is read on the keys' orbitals alone (`level_vector`)."""
        # rank 0 decides, so every rank takes the same path
        if lockstep(np.array([np.array_equal(mo, onto)]))[0]:
            return entry
        return dict(entry, vector=lockstep(
            np.asarray(entry['vector'], float)
            @ body_overlap(mol, mo, mol, onto)))

    def level_vector(self, slot, mol, mo):
        """The level slot `slot` stood on at the keys' geometry, as its
        coefficients on the orbitals `mo` at `mol` (norb,): the reference
        vector carried by the orbitals' overlap between the two geometries
        (`body_overlap`), so neither the phase nor the order of either set
        enters."""
        return lockstep(np.asarray(self.level_reference[slot]['vector'], float)
                        @ body_overlap(self.key_mol, self.key_mo, mol, mo))

    def levels_at(self, view, mol, mo):
        """The reference levels in the indices of `view` and on the orbitals
        `mo` at `mol`, for the surface rebuilt there; None without any.
        `carried` marks them until that surface has settled each at its own
        reference geometry (`hold_level`)."""
        if not self.level_reference:
            return None
        return {view.index(s): dict(
            e, vector=self.level_vector(s, mol, mo), carried=True)
            for s, e in self.level_reference.items()}

    def _commit_levels(self, view, mol, mf):
        """The levels the next geometry continues: those held at the step
        accepted, and one not asked for there carried to its orbitals. Read
        before the keys move."""
        if not (self.level_reference or self._held_level):
            return
        held = self._held_level.get(view.geometry, {})
        mo = np.asarray(mf.mo_coeff, float)[:, view.permutation()]
        out = dict(self.level_reference or {})
        for s in out:
            if s not in held:
                out[s] = dict(out[s], vector=self.level_vector(s, mol, mo))
        self.level_reference = {**out, **{
            s: self._on_orbitals(e, at, mol, mo) for s, (e, at) in held.items()}}

    def hold_switched(self, view, chains, adopt_unset=True):
        """Hold the units the switched pairs chain together at the geometry
        of `view` (orbital tuples there), by slot, until `commit` makes them
        the units the next geometries are matched in; the forwards at the
        reference geometry, before any commit, set them. Like the branch, the
        last EVALUATION_CACHE_SIZE geometries are held.

        adopt_unset: where none are frozen yet (`qp_switched` None) away from
        that reference, set them here (the switch); False only holds them, so
        conventions restored from a record written before such units were
        kept match as that record did until the next `commit` adopts them
        (`hold_ks_pairs`)."""
        slots = tuple(sorted(tuple(sorted(view.slot(p) for p in c))
                             for c in chains))
        at_keys = (self.commits == 0 and view.perm is None
                   and self.key_mol is not None and view.geometry
                   == geometry_hash(self.key_mol))
        if at_keys or (self.qp_switched is None and adopt_unset):
            self._writable(view, 'the switched units')
            self.qp_switched = slots
        if view.geometry is None:
            return
        self._held_switched[view.geometry] = slots
        self._held_switched.move_to_end(view.geometry)
        while len(self._held_switched) > EVALUATION_CACHE_SIZE:
            self._held_switched.popitem(last=False)

    def hold_ks_pairs(self, view, eps, delta2):
        """Hold, without the switch (`qp_switch` None: F1), the explicit
        orbitals the Kohn-Sham pair rule can take at one energy
        (`qp_ks_block`) as the units matched together (`hold_switched`), as
        the switch's chains are under A_sw: neighbours in this mean field's
        energy order, on one side of the gap, closer than the rule's Delta2,
        chained. Only the matching reads them (`units`,
        `_flag_switched_mixed`): where no two members lie that close the
        units, and every energy, are those of no hold.

        An orbital of another irrep that nearly crosses a degenerate pair
        mixes into it as soon as a displacement breaks the symmetry, and no
        one-orbital unit holds CONVENTION_SPAN_MIN of it: without the hold F1
        refused there. s-Triazine, PBE0/cc-pVDZ: orbital 13 lies 1.6e-4 Ha
        below the pair 14/15; 2e-3 bohr along a random direction its weight
        in its own slot falls to 0.56 (`ConventionsLost`). Matched as one unit
        the three evaluate, and the pair rule, which takes them at one
        energy, keeps S1 and T1 smooth through the avoided crossing (a
        degree-6 polynomial over +-8e-3 bohr leaves 1e-7 Ha).

        The units are frozen at the reference before any commit, () where
        no two members lie that close; conventions restored from a record
        written before F1 kept them (`qp_switched` None) only hold them
        (`hold_switched`, adopt_unset False), so such a record resumes with
        the matching and the force identity it was stamped with until the
        next commit adopts them."""
        chains = []
        for side in (True, False):
            members = sorted((int(p) for p in view.qp_set
                              if (int(p) < self.nocc) == side),
                             key=lambda p: float(eps[p]))
            run = members[:1]
            for a, b in zip(members, members[1:]):
                if float(eps[b] - eps[a]) >= delta2:
                    chains.append(tuple(run))
                    run = []
                run.append(b)
            chains.append(tuple(run))
        self.hold_switched(view, [c for c in chains if len(c) > 1],
                           adopt_unset=False)

    def pin_qp_branch(self, geometry, slots):
        """Follow from here, for each slot of `slots`, the root its solve
        kept at `geometry` (a `geometry_hash` whose branches are held,
        `hold_qp_branch`), without a switch: a walk's answer to a switch to
        the quasiparticle at a trial geometry, which it evaluates its last
        accepted geometry on. Returns the slots pinned, those held there."""
        held = self._held_branch.get(geometry, {})
        got = [int(s) for s in slots if int(s) in held]
        for s in got:
            self.qp_follow[s] = held[s]
            self.qp_pinned.add(s)
        return got

    def lose_qp_branch(self, slots):
        """Record `slots`, each a slot whose followed branch a walk lost at
        a trial geometry with no quasiparticle left there: the walk's answer
        is a refreeze at its last accepted geometry, which moves each outside
        the set, one way (`rebuild`, `QuasiparticleSet.demote_low_weight`).
        Returns the slots not recorded before."""
        held = set(self.qp_lost or ())
        new = sorted(int(s) for s in slots if int(s) not in held)
        if new:
            self.qp_lost = tuple(sorted(held | set(new)))
        return new

    def freeze_scissor(self, view, p, shift):
        """The inside scissor of set member `p`."""
        self._writable(view, f'the inside scissor of orbital {p}')
        self.scissor_map[int(p)] = float(shift)

    def flag_z_outside(self, view, p, why):
        """Record that set member `p`'s reference root has a pole strength
        outside (0, 1]; the root is kept."""
        self._writable(view, f'the pole-strength flag of orbital {p}')
        self.qp_z_outside[int(p)] = why

    def demote_low_weight(self, view, demoted, explicit):
        """Record the explicit orbitals of `view` the reference found no
        quasiparticle for, {orbital: record} (empty: none), and reopen the
        set `explicit` without them (`reopen`)."""
        self._writable(view, f'the low-weight orbitals {sorted(demoted)}')
        self.qp_low_weight = {int(p): dict(r) for p, r in demoted.items()}
        if demoted:
            self.reopen(view, explicit)

    def set_explicit(self, view, states):
        """The explicit set, as indices of `view`."""
        self._writable(view, 'the explicit set')
        self.qp_set = states

    def promote(self, view, promoted):
        """Holes the quasiparticle Hamiltonian made explicit, {hole: group}."""
        self._writable(view, f'the holes promoted into groups {promoted}')
        self.group_promoted.update(promoted)

    def freeze_blocks(self, view, key, blocks, record):
        """The truly degenerate blocks of the set `key`, positions into it."""
        self._writable(view, 'the degenerate blocks')
        self.qp_block_record = record
        self.qp_blocks = (key, blocks)

    def freeze_subspaces(self, view, key, groups, record, coupled=None):
        """The quasiparticle-Hamiltonian groups of the set `key`, and the
        parts of them it couples (None: every group whole)."""
        self._writable(view, 'the quasiparticle-Hamiltonian groups')
        self.qp_subspace_record = record
        self.qp_subspaces = (key, groups)
        self.qp_coupled = tuple(groups) if coupled is None else tuple(coupled)

    def record_groups(self, view, groups):
        """What each group was where the groups were decided, once."""
        if 'groups' in self.qp_subspace_record:
            return
        self._writable(view, 'the record of the groups')
        self.qp_subspace_record['groups'] = groups

    def freeze_own_shifts(self, view, shifts):
        """{orbital: (shift, Z)} of the orbitals without a quasiparticle."""
        self._writable(view, 'the own shifts')
        self.qp_own_shift = {int(p): (float(s), float(z))
                             for p, (s, z) in shifts.items()}

    def freeze_offdiagonal(self, view, key, members, record, poles):
        """The orbitals the off-diagonal window of the set `key` couples,
        and the poles fitted for those the pole model does not carry."""
        self._writable(view, 'the off-diagonal window')
        self.qp_offdiagonal = (key, tuple(int(p) for p in members))
        self.qp_offdiagonal_record = record
        self.qp_offdiagonal_poles = {int(p): np.array(v, float)
                                     for p, v in poles.items()}
        self.qp_offdiagonal_active = _slot_active(view, poles)

    def freeze_group_poles(self, view, group, poles):
        """The common poles of the group whose orbitals here are `group`."""
        self._writable(view, f'the poles of group {list(group)}')
        self.group_poles[view.group_slots(group)] = poles

    def freeze_group_seed(self, view, group, h):
        """The Newton seed of a group, H in its orbitals here, which must be
        the keys' orbitals (no rotation between them)."""
        g = view.group_slots(group)
        self._writable(view, f'the seed of group {list(group)}')
        if view.rotations.get(g) is not None:
            raise ConventionsWriteRefused(
                f'the seed of group {list(group)} would be frozen in '
                f'orbitals rotated away from its keys; conventions are '
                f'decided at the reference geometry')
        self.group_seeds[g] = h.copy()

    def freeze_outside_shift(self, view, shift, probes):
        """The scissor outside the set, {orbital: shift}, and the probes each
        orbital borrows it from."""
        self._writable(view, 'the outside scissor')
        self.outside_probe = probes
        self.outside_shift = shift

    def freeze_outside_curves(self, view, curves):
        """The outside curves, {side: `OutsideCurve`}."""
        self._writable(view, 'the outside curves')
        self.outside_curve = curves
        # the probes' identity is followed from where the curves are placed
        self.outside_identity = None

    def track_outside_identity(self, view):
        """Keep, for each probe slot of the outside curves, the least
        weight the orbital `view` matched it to held in the span of its
        unit (`outside_identity`): the probes of its knot, or the probes
        dropped for its reason (`outside_probe_units`). A committed step's
        overlap, the bar (CONVENTION_SPAN_MIN) the explicit set's groups
        are matched by: the carried structure reads each knot as the mean
        and median of its probes, which a rotation inside the knot's span
        leaves as it was (a near-degenerate pair of probes)."""
        if view.weight is None or not self.outside_curve:
            return
        known = dict(self.outside_identity or {})
        for curve in self.outside_curve.values():
            for unit in outside_probe_units(curve):
                for p, w in view.span_kept(unit).items():
                    known[p] = min(known.get(p, 1.0), w)
        if known:
            self.outside_identity = known

    def curve_layout_at(self, view, npass):
        """The `outside_curve_layout` a refreeze loop's pass `npass` hands
        the surface it rebuilds from these conventions at `view`: from pass
        2, each side's curve structure (`OutsideCurve.structure`) in the
        indices of `view`, where every probe kept at least
        CONVENTION_SPAN_MIN on the orbital it was matched to over the walk
        (`outside_identity`); a side whose match did not is decided afresh,
        warned about and flagged 'outside_curve_layout_redecided'."""
        sides = {}
        if npass > 1:
            weak = {p: w for p, w in (self.outside_identity or {}).items()
                    if w < CONVENTION_SPAN_MIN}
            for side, curve in sorted(view.outside_curve.items()):
                kept = curve.structure()
                if kept is None:
                    continue
                stored = self.outside_curve[side]
                lost = sorted(p for p in stored.probes if p in weak)
                if lost:
                    flag('outside_curve_layout_redecided',
                         f'the {side} outside curve decided at refreeze pass '
                         f'{curve.decided_at} cannot be carried to pass '
                         f'{npass}: probe slot(s) {lost} kept only '
                         f'{[round(weak[p], 3) for p in lost]} in the span '
                         f'of their knot\'s (or drop reason\'s) probes on the walk (below '
                         f'CONVENTION_SPAN_MIN = {CONVENTION_SPAN_MIN}); its '
                         f'probes are binned afresh here and that layout is '
                         f'carried from this pass on', RuntimeWarning,
                         stacklevel=3)
                    continue
                sides[side] = kept
        return {'pass': int(npass), 'sides': sides}

    def freeze_partition(self, view, partition):
        """The adaptive partition, holes and probes as indices of `view`."""
        self._writable(view, 'the adaptive partition')
        self.qp_partition = partition

    def record_selection(self, view, record):
        """The record of how the explicit set was chosen."""
        self._writable(view, 'the selection record')
        self.qp_selection = record

    def reopen(self, view, explicit):
        """Unfreeze what a solve at the reference geometry froze, so the set
        `explicit` is solved there again from cold: the partition, the
        settling, the quasiparticle branch, the poles, both scissors and the
        quadrature's size (rebuilt by the caller from `nfreq_cd_asked`).
        Kept: the holes promoted into groups, which are why the set is what it
        is, and the blocks and groups, keyed by the set they were decided for.
        The pole-strength flags go: the solve again flags its own roots."""
        self._writable(view, 'reopening the explicit set')
        self.qp_z_outside = {}
        self.qp_partition = None
        self.qp_set = np.asarray(sorted(int(p) for p in explicit), int)
        self.qp_set_settled = False
        self.outside_shift = None
        self.outside_probe = None
        self.outside_curve = {}
        self.scissor_map = {}
        self.qp_seed_weights.clear()
        self.qp_seeds.clear()
        self.qp_seed_brackets.clear()
        self.qp_follow.clear()
        self.qp_pinned.clear()
        self._held_branch.clear()
        self.sop_poles.clear()
        self.sop_pattern = None
        self.sop_active = None
        self.group_poles.clear()
        self.group_seeds.clear()
        self.cd_sized = False

    def absorb(self, mixing, links=()):
        """Record each (unit, partners) of a `ConventionsLost.mixing` as one
        slot tuple for the next refreeze to make explicit and one group,
        joined with what is absorbed already, and each (edge slots, partners)
        of its `links` in `absorbed_links`; True when that grew anything
        (a slot, a link between two absorbed tuples, or an edge link)."""
        new = [tuple(int(p) for p in u) + tuple(int(p) for p in q)
               for u, q in mixing if len(q)]
        # a switched pair at a tie (`_matched`) is also kept as tied
        pending = getattr(self, '_tie_pending', set())
        ties = [tuple(sorted(b)) for b in new
                if len(b) == 2 and tuple(sorted(b)) in pending]
        if ties:
            self.tied = tuple(sorted(set(self.tied or ()) | set(ties)))
        members = sorted({p for b in (*self.absorbed, *new) for p in b})
        out = tuple(b for b in merged_blocks(members, self.absorbed, new)
                    if len(b) > 1)
        grew = out != tuple(self.absorbed)
        self.absorbed = out
        known = set(self.absorbed_links or ())
        fresh = [(tuple(sorted(int(p) for p in e)),
                  tuple(sorted(int(p) for p in q)))
                 for e, q in links if len(e) and len(q)]
        fresh = [k for k in dict.fromkeys(fresh) if k not in known]
        if fresh:
            self.absorbed_links = tuple(sorted(known | set(fresh)))
        return grew or bool(fresh)

    def links_at_keys(self):
        """`absorbed_links` as orbital indices at the keys' geometry
        (`absorbed_at_keys`)."""
        at = (lambda s: int(s)) if self.key_index is None else (
            lambda s: int(self.key_index[int(s)]))
        return tuple((tuple(sorted(at(p) for p in e)),
                      tuple(sorted(at(p) for p in q)))
                     for e, q in (self.absorbed_links or ()))

    def partition_at_keys(self):
        """The units (`units`) as (kind, orbital indices at the keys'
        geometry), a frozenset: two conventions keyed at one geometry match
        the same orbitals together exactly where these are equal."""
        at = (lambda s: int(s)) if self.key_index is None else (
            lambda s: int(self.key_index[int(s)]))
        return frozenset((u.kind, tuple(sorted(at(p) for p in u.slots)))
                         for u in self.units())

    def at_keys(self, slots):
        """`slots` as orbital indices at the keys' geometry."""
        if self.key_index is None:
            return tuple(int(s) for s in slots)
        return tuple(int(self.key_index[int(s)]) for s in slots)

    def holds_together(self, pairs):
        """Whether every pair of orbital indices at the keys' geometry is
        in one quasiparticle-Hamiltonian group (`group_slots`) here. With
        no group solved (mode B: every member on its own root, the
        elements at mid-gap), a pair absorbed as one slot tuple
        (`absorbed`) is held together: its chain matches it by its span and
        the tie check takes it as one (`_flag_switched_mixed`); in mode B
        (`qp_subspace_record` 'solved', the tied pairs it solves), a pair is
        held by a group or by its span."""
        held = self.group_slots()
        if not held or 'solved' in (self.qp_subspace_record or {}):
            # mode B solves the tied pairs alone and holds them by span
            held = tuple(held) + tuple(self.absorbed)
        groups = [set(self.at_keys(g)) for g in held]
        return all(any(set(pq) <= g for g in groups) for pq in pairs)

    @property
    def solves_no_group(self):
        """Whether these conventions belong to the self-energy continued from
        the imaginary axis (`qp_continued`), which solves no
        quasiparticle-Hamiltonian group: there a pair at a tie has none to
        join (`_matched`). On the exact poles, which solve none either, a
        walk still joins the pair, as slots matched by one span
        (`QuasiparticleSet.solves_groups`)."""
        return self.qp_continued is not None

    def tied_at_keys(self):
        """`tied` as orbital indices at the keys' geometry
        (`absorbed_at_keys`)."""
        at = (lambda s: int(s)) if self.key_index is None else (
            lambda s: int(self.key_index[int(s)]))
        return tuple(tuple(sorted(at(p) for p in g)) for g in (self.tied or ()))

    def absorbed_at_keys(self):
        """`absorbed` as orbital indices at the keys' geometry: what a chain
        built afresh there takes in (`ExcitedStateChain.absorb_groups`)."""
        at = (lambda s: int(s)) if self.key_index is None else (
            lambda s: int(self.key_index[int(s)]))
        return tuple(tuple(sorted(at(p) for p in g)) for g in self.absorbed)

    def group_slots(self):
        """The quasiparticle-Hamiltonian groups, as slot tuples."""
        return tuple(self.qp_subspaces[1]) if self.qp_subspaces else ()

    def coupled_slots(self):
        """The parts of the groups the quasiparticle Hamiltonian couples, as
        slot tuples: every group whole where they were not kept."""
        if not self.qp_subspaces:
            return ()
        return (tuple(self.qp_subspaces[1]) if self.qp_coupled is None
                else tuple(self.qp_coupled))

    def units(self, one_set=False):
        """The `Unit`s every orbital is matched in (module docstring);
        one_set: the explicit set as one unit per side of the gap (`at`)."""
        norb = self.key_mo.shape[1]
        explicit = [int(p) for p in self.qp_set]
        if one_set or self.qp_every:
            sides = (tuple(p for p in explicit if p < self.nocc),
                     tuple(p for p in explicit if p >= self.nocc))
            if self.qp_every:
                return [Unit('set', g) for g in sides if g]
            return ([Unit('set', g) for g in sides if g]
                    + [u for u in self.units() if u.kind == 'shared'])
        groups = list(self.group_slots())
        if not groups and self.qp_blocks:
            key, blocks = self.qp_blocks
            groups = [tuple(key[i] for i in b) for b in blocks]
        if self.qp_switched:
            # a switched chain is one unit with every group it touches
            groups = merged_blocks(
                sorted({p for b in (*groups, *self.qp_switched) for p in b}),
                groups, self.qp_switched)
        out = [Unit('group', tuple(g)) for g in groups if len(g) > 1]
        grouped = {p for u in out for p in u.slots}
        out += [Unit('explicit', (p,)) for p in explicit if p not in grouped]
        on_curve = {int(p): side for side, c in self.outside_curve.items()
                    for p in c.members}
        shared = {}
        solved = set(explicit)
        for p in range(norb):
            if p in solved:
                continue
            side = 'occupied' if p < self.nocc else 'virtual'
            if p in on_curve:
                what = ('curve', on_curve[p])
            else:
                shift = (None if self.outside_shift is None
                         else self.outside_shift.get(p))
                what = ('shift', None if shift is None else float(shift))
            shared.setdefault((side,) + what, []).append(p)
        out += [Unit('shared', tuple(m)) for _, m in sorted(
            shared.items(), key=lambda kv: kv[1][0])]
        return out

    def _matched(self, t, one_set=False):
        """perm[slot] = index at the displaced geometry, unit by unit, or
        `ConventionsLost` naming every unit that cannot be matched."""
        norb = t.shape[0]
        w = t ** 2
        perm = np.full(norb, -1)
        lost, mixing, tied, edges = [], [], [], []
        every = self.units(one_set)
        for occupied in (True, False):
            cols = (np.arange(self.nocc) if occupied
                    else np.arange(self.nocc, norb))
            units = [u for u in every if (u.slots[0] < self.nocc) == occupied]
            weight = np.array([w[list(u.slots)][:, cols].sum(axis=0)
                               for u in units])
            owner = np.argmax(weight, axis=0)
            for i, u in enumerate(units):
                got = cols[owner == i]
                held = weight[i, owner == i]
                if len(got) != len(u.slots) or (held.size and held.min()
                                                < CONVENTION_SPAN_MIN):
                    lost.append(_lost_unit(u, got, held, w, cols, units,
                                           owner, weight))
                    mixing.append((u.slots, _partners(u, w, cols,
                                                      weight[i])))
                    edges.append(_edge_slots(u, w, cols, owner, weight, i))
                    continue
                perm[list(u.slots)] = _paired(u, got, w)
                tied += self._flag_switched_mixed(u, perm, w)
        if lost:
            swap = _diagonal_swap(mixing, self)
            remedy = ('' if not swap else
                      f' Explicit orbitals {list(swap)} mixed only with each '
                      f'other in a set solved without the quasiparticle '
                      f'Hamiltonian (the diagonal scheme), which holds no '
                      f'group to absorb them into: no refreeze matches them. '
                      f'The quasiparticle Hamiltonian (qp.hamiltonian, the '
                      f'default) makes such a pair one group matched by its '
                      f'span.')
            raise ConventionsLost(
                'the frozen conventions cannot be matched at this geometry: '
                + '; '.join(lost)
                + f' (each needs its own count of orbitals, each with at '
                f'least {CONVENTION_SPAN_MIN} in the span). The orbital '
                f'left its group; shorten the step or refreeze here.'
                + remedy, diagonal_swap=swap,
                mixing=[m for m in mixing if m[0] and len(m[1])
                        and _absorbable(m[0], self)], conventions=self,
                links=[(e, m[1]) for m, e in zip(mixing, edges)
                       if m[0] and len(m[1]) and len(e)
                       and (_absorbable(m[0], self)
                            or _edge_to_outside(m[0], m[1], self))])
        if tied:
            pairs = [(p, q) for (p, q, _, _) in tied]
            text = ', '.join(f'slots {p} and {q} (weights {a:.2f} and '
                             f'{b:.2f} of their own slots)'
                             for p, q, a, b in tied)
            if self.solves_no_group:
                # no rebuild would give the pair a group: it stays the
                # switched pair it is, matched with its chain by the span
                flag('qp_tied_pair_diagonal',
                     f'switched pair coupling at a tie: {text}; this '
                     f'self-energy solves no group for a pair to join, so '
                     f'each orbital keeps its own root and the surface is '
                     f'not rebuilt', RuntimeWarning, stacklevel=3)
                return perm
            self._tie_pending = set(pairs)
            if not convention_events_answered():
                # no caller here rebuilds the surface on the event (a
                # finite-difference Hessian, a bare evaluation): matched as
                # before, and the record says the tie stood apart. Warned
                # once a pair: every evaluation near the crossing meets it
                warned = self.__dict__.setdefault('_tie_warned', set())
                fresh = sorted(set(pairs) - warned)
                if fresh:
                    warned.update(fresh)
                    self._warn_switched_mixed(perm, w, sorted(
                        {p for pq in fresh for p in pq}))
                    flag('qp_switched_pair_grouped_unavailable',
                         f'switched pair coupling at a tie: {text}; no '
                         f'caller here rebuilds the surface, so each pair '
                         f'stays apart on its own slots\' roots and poles, '
                         f'and the surface follows how the two rotate into '
                         f'each other (a step or a sharp bend, its force no '
                         f'derivative there); a walk rebuilds it with the '
                         f'pair one group. Warned once a pair',
                         RuntimeWarning, stacklevel=3)
                return perm
            flag('qp_switched_pair_grouped',
                 f'switched pair coupling at a tie: {text}; each pair joins '
                 + 'one group: under the quasiparticle Hamiltonian solved '
                 'on common poles (in mode B where its Kohn-Sham gap lies '
                 'below Delta2 of qp.ks_block), else one slot tuple matched '
                 'by its span, each member on its own root'
                 + ', decided here once and carried from here', RuntimeWarning,
                 stacklevel=3)
            raise ConventionsLost(
                f'switched pairs at a tie join a group: {text}',
                mixing=[((p,), (q,)) for p, q in pairs], conventions=self,
                ties=pairs)
        return perm

    def _flag_switched_mixed(self, unit, perm, w):
        """The tied pairs of a switched chain (`qp_switched`): [(p, q, w_p,
        w_q)], slots p < q of the chain, in no common group, where p is
        carried by an orbital holding between 1 - CONVENTION_SPAN_MIN and
        CONVENTION_SPAN_MIN of it, q is the slot that orbital holds next
        most, and q's own orbital holds q within that band too. Where q's
        orbital holds less of q, more than two slots share the orbitals: a
        reshuffle, warned about as before ('qp_switch_mixed'), never a tie.
        A tie joins the pair alone, never a group of the window: where p or
        q is already coupled in one (`coupled_slots`) and the window's groups
        are solved (not in mode B), the pair stays apart, warned
        'qp_switch_mixed' and flagged 'qp_switched_pair_grouped_unavailable'.
        Which of the two carries which slot turns over where their
        weights are equal, a step of the size of the two pole models'
        difference on the diagonal roots at any s; a tied pair therefore
        joins one quasiparticle-Hamiltonian group on common poles
        (`_matched`, `absorb`), whose roots do not depend on how the two
        rotate into each other, unless the route solves no group
        (`solves_no_group`). A slot mixed only with slots it already
        shares a group with is warned about as before
        ('qp_switch_mixed')."""
        if self.qp_every or not self.qp_switched or not any(
                set(unit.slots) & set(c) for c in self.qp_switched):
            return []
        slots = list(unit.slots)
        own = w[slots, perm[slots]]
        if own.min() >= CONVENTION_SPAN_MIN:
            return []
        together = [set(g) for g in (*self.group_slots(), *self.absorbed)]
        def in_band(s):
            return 1.0 - CONVENTION_SPAN_MIN <= w[s, perm[s]] < CONVENTION_SPAN_MIN

        # mode B (the record's 'solved') solves no group of the window: a
        # tied pair there is solved alone beside it
        windowed = set() if 'solved' in (self.qp_subspace_record or {}) else {
            int(s) for g in self.coupled_slots() if len(g) > 1 for s in g}
        tied, seen, apart = [], set(), []
        for p in slots:
            if not in_band(p):
                continue
            col = w[:, perm[p]]
            q = max((s for s in slots if s != p), key=lambda s: col[s],
                    default=None)
            if q is None or not in_band(q) or any(
                    {p, q} <= g for g in together):
                continue
            a, b = sorted((int(p), int(q)))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            if a in windowed or b in windowed:
                apart.append((a, b))
                continue
            tied.append((a, b, float(w[a, perm[a]]), float(w[b, perm[b]])))
        if apart:
            flag('qp_switched_pair_grouped_unavailable',
                 f'switched pair coupling at a tie: slots '
                 f'{", ".join(f"{a} and {b}" for a, b in apart)} lie in '
                 f'groups of the quasiparticle Hamiltonian\'s window, which '
                 f'a tied pair never joins; each stays apart on its own '
                 f'slot\'s root and poles', RuntimeWarning, stacklevel=5)
        if tied:
            return tied
        self._warn_switched_mixed(perm, w, [
            p for p, v in zip(slots, own) if v < CONVENTION_SPAN_MIN])
        return []

    def _warn_switched_mixed(self, perm, w, slots):
        """Warn 'qp_switch_mixed' for `slots`, each carried by an orbital
        holding less than CONVENTION_SPAN_MIN of it; none where `slots` is
        empty."""
        if not slots:
            return
        mixed = [(int(p), int(perm[p]), round(float(w[p, perm[p]]), 2))
                 for p in slots]
        flag('qp_switch_mixed',
             f'switched pair coupling: slots carried by orbitals that hold '
             f'less than {CONVENTION_SPAN_MIN} of them (slot, orbital here, '
             f'weight): {mixed}; each keeps its slot\'s own root and poles',
             RuntimeWarning, stacklevel=5)

    def rebuild(self, mol, mf):
        """What a surface rebuilt at (mol, mf) with the same settings starts
        from, in that geometry's indices: the window, the explicit set and
        the grow-only floor it carries, the groups it carries, the outside
        scissor of this surface for the record of how far it moved, the
        slots whose branch a walk lost (`lost`) and the slots a reference
        moved outside the set (`cut`): this surface's (`qp_low_weight`) and
        those of the surfaces before it (`qp_cut_before`), which this one's
        may not have held; one this reference's solve kept in the set (a
        frontier orbital) is not among them."""
        view = self.set_at(mol, mf)
        kept = (set() if self.qp_low_weight is None or self.qp_set is None
                else {int(p) for p in self.qp_set})
        cut = {int(p) for p in (self.qp_low_weight or {})} | (
            {int(p) for p in (self.qp_cut_before or ())} - kept)
        return {'window': tuple(sorted(view.index(p) for p in self.window)),
                'explicit': tuple(int(p) for p in view.qp_set),
                'floor': view.qp_floor,
                'subspaces': tuple(tuple(sorted(view.index(p) for p in g))
                                   for g in self.group_slots()),
                'outside_shift_before': (None if view.outside_shift is None
                                         else dict(view.outside_shift)),
                'outside_curve_before': dict(view.outside_curve) or None,
                'absorbed': tuple(tuple(sorted(view.index(p) for p in g))
                                  for g in self.absorbed),
                'tied': tuple(tuple(sorted(view.index(p) for p in g))
                              for g in (self.tied or ())),
                'links': tuple((tuple(sorted(view.index(p) for p in e)),
                                tuple(sorted(view.index(p) for p in q)))
                               for e, q in (self.absorbed_links or ())),
                'lost': tuple(sorted(view.index(p)
                                     for p in (self.qp_lost or ()))),
                'cut': tuple(sorted(view.index(p) for p in cut))}

    def outside_record(self):
        """What the orbitals outside the quasiparticle set carry, in eV, per
        slot: the shifts, and after a refreeze the ones the surface it was
        rebuilt from had, whose drift says whether the surface a walk ended
        on is the one the calibration would choose there."""
        out = {'outside': 'scissor'}
        if self.outside_scissor != 'tiers':
            out['outside_scissor'] = self.outside_scissor
            out['outside_curve_knots_eV'] = {
                s: c.as_record()['knots_eV']
                for s, c in sorted(self.outside_curve.items())}
        if self.outside_shift is None:
            return out
        now = {int(p): float(s) * HARTREE_TO_EV
               for p, s in sorted(self.outside_shift.items())}
        out['outside_shift_ev'] = now
        if self.outside_shift_before is not None:
            before = {int(p): float(s) * HARTREE_TO_EV
                      for p, s in sorted(self.outside_shift_before.items())}
            out['outside_shift_before_ev'] = before
            out['outside_shift_moved_ev'] = max(
                (abs(now[p] - before[p]) for p in now if p in before),
                default=0.0)
        return out

    def curve_record(self):
        """The frozen outside curves in eV, and the knots of the surface
        this one was refrozen from; None on tiers."""
        if self.outside_scissor == 'tiers':
            return None
        out = {'curves': {s: c.as_record()
                          for s, c in sorted(self.outside_curve.items())}}
        if self.outside_curve_before is not None:
            out['knots_before_eV'] = {
                s: c.as_record()['knots_eV']
                for s, c in sorted(self.outside_curve_before.items())}
        return out

    def record(self):
        """What is frozen, per slot, and what the walk did to the keys."""
        units = self.units() if self.key_mo is not None and \
            self.qp_set is not None else []
        return {
            'keyed_by': 'orbital overlap, keys carried along accepted steps',
            'explicit': [int(p) for p in self.qp_set] if self.qp_set
            is not None else None,
            'groups': [list(g) for g in self.group_slots()],
            'coupled': [list(g) for g in self.coupled_slots()],
            'group_n_poles': {str(list(g)): int(len(p))
                              for g, p in self.group_poles.items()},
            'group_promoted': {int(p): list(g)
                               for p, g in sorted(self.group_promoted.items())},
            'units': {k: sum(u.kind == k for u in units)
                      for k in ('group', 'explicit', 'shared')},
            'span_min': CONVENTION_SPAN_MIN,
            'commits': self.commits,
            'moves': list(self.moves),
            'absorbed': [list(g) for g in self.absorbed],
            **({'tied': [list(g) for g in self.tied]} if self.tied else {}),
            **({'links': [[list(e), list(q)] for e, q in self.absorbed_links]}
               if self.absorbed_links else {}),
            **({'lost': [int(p) for p in self.qp_lost]} if self.qp_lost
               else {}),
            'nfreq_cd': self.nfreq_cd, 'ntau_w': self.ntau_w}


_RECOVERING = contextvars.ContextVar('recovering_refusal', default=None)


@contextlib.contextmanager
def recovering_refusal(exc):
    """Inside the block a rebuild is the recovery refreeze of the refusal
    `exc` (`ConventionsLost`, `properties.optimize.convention_refreeze`): it
    resolves the unit that was refused, sending an edge the refusal linked
    to a partner that leaves the set out with it (`qp_recovered_links`)."""
    token = _RECOVERING.set(exc)
    try:
        yield
    finally:
        _RECOVERING.reset(token)


def refusal_recovered():
    """The refusal an enclosing rebuild recovers from
    (`recovering_refusal`), or None."""
    return _RECOVERING.get()


@dataclass(eq=False)
class ResolvedConventions:
    """The conventions in the orbital indices of one geometry, read-only.

    perm None: the slots are this geometry's indices and every accessor
    reads the storage itself. Otherwise perm[slot] is the index here and
    the accessors return re-indexed copies. Writes go through
    `FrozenConventions`, which takes the view. rotations: {group slots: the
    rotation from the group's keys to its orbitals here, columns in the
    order perm pairs them with the slots}, empty at the keys' geometry.
    """

    conventions: FrozenConventions
    perm: np.ndarray = None
    rotations: dict = field(default_factory=dict)
    # the molecule resolved, None for a bare view
    mol: object = None
    # own[slot]: the weight of the orbital each slot was matched to here,
    # |<key slot | orbital here>|^2; None at the keys' geometry
    own: np.ndarray = None
    # weight[slot, index]: |<key slot | orbital index here>|^2, every pair;
    # None at the keys' geometry
    weight: np.ndarray = field(default=None, repr=False)

    def span_kept(self, slots):
        """{slot: the weight the orbital each of `slots` was matched to here
        holds in the span of all of `slots`}: 1 for a set whose orbitals
        only rotate among themselves, however far each leaves its own slot
        (a near-degenerate pair); None at the keys' geometry."""
        if self.weight is None:
            return None
        slots = [int(p) for p in slots]
        perm = self.permutation()
        return {p: float(self.weight[slots, perm[p]].sum()) for p in slots}

    @property
    def geometry(self):
        """The `geometry_hash` of the molecule resolved, None for a bare
        view: where a quasiparticle branch solved here is held
        (`FrozenConventions.hold_qp_branch`)."""
        return None if self.mol is None else geometry_hash(self.mol)

    def permutation(self):
        """perm, the identity where no unit moved."""
        if self.perm is not None:
            return self.perm
        return np.arange(self.conventions.key_mo.shape[1])

    def index(self, slot):
        """This geometry's index of a slot."""
        return int(slot) if self.perm is None else int(self.perm[int(slot)])

    def slot(self, index):
        """The slot of this geometry's index."""
        if self.perm is None:
            return int(index)
        return int(np.flatnonzero(self.perm == int(index))[0])

    def _keyed(self, mapping):
        if mapping is None:
            return None
        if self.perm is None:
            return MappingProxyType(mapping)
        return MappingProxyType({self.index(p): v for p, v in mapping.items()})

    @property
    def qp_set(self):
        """The explicit set, sorted."""
        c = self.conventions
        if c.qp_set is None:
            return None
        if self.perm is None:
            return _read_only(c.qp_set)
        return _read_only(np.array(sorted(self.index(p) for p in c.qp_set),
                                   int))

    @property
    def qp_seeds(self):
        """{orbital: frozen root, followed at displaced geometries}."""
        return self._keyed(self.conventions.qp_seeds)

    @property
    def qp_follow(self):
        """{orbital: (root, labels)}, (root, labels, True) where a walk pinned
        the branch (`pin_qp_branch`): the branch each state follows here,
        the root the last accepted geometry kept, else the reference's."""
        c = self.conventions
        # a root a loop's refreeze carried, until the reference freezes one
        held = {int(p): (float(w), None)
                for p, w in (c.qp_carried or {}).items()}
        held.update({p: (w, c.qp_seed_brackets.get(p))
                     for p, w in c.qp_seeds.items()})
        held.update(c.qp_follow)
        for p in c.qp_pinned:
            if p in held:
                held[p] = tuple(held[p][:2]) + (True,)
        return self._keyed(held)

    @property
    def qp_seed_weights(self):
        """{orbital: pole strength of the frozen root}."""
        return self._keyed(self.conventions.qp_seed_weights)

    @property
    def sop_poles(self):
        """{orbital: frozen `PoleSupport`}: the pole positions and the poles
        each of this geometry's columns keeps residue on (every pole where
        the conventions keep no active set)."""
        return self._supports(self.conventions.sop_poles,
                              self.conventions.sop_active)

    @property
    def sop_pattern(self):
        """{orbital: the discrete shape of its frozen pole set}, or None."""
        return self._keyed(self.conventions.sop_pattern)

    @property
    def scissor_map(self):
        """{orbital: frozen inside scissor}."""
        return self._keyed(self.conventions.scissor_map)

    @property
    def qp_low_weight(self):
        """{orbital: record} of the explicit orbitals the reference moved
        outside the set for want of a quasiparticle; None before decided."""
        return self._keyed(self.conventions.qp_low_weight)

    @property
    def qp_z_outside(self):
        """{orbital: its reference root's record}, the explicit roots of
        pole strength outside (0, 1] (kept as solved)."""
        return self._keyed(self.conventions.qp_z_outside)

    @property
    def outside_shift(self):
        """{orbital: frozen outside scissor}, or None before calibration."""
        return self._keyed(self.conventions.outside_shift)

    @property
    def outside_probe(self):
        """{orbital: the explicit orbitals whose shift it borrows}."""
        probes = self.conventions.outside_probe
        if self.perm is None or probes is None:
            return self._keyed(probes)
        return MappingProxyType({self.index(p): tuple(self.index(q) for q in b)
                                 for p, b in probes.items()})

    @property
    def outside_curve(self):
        """{side: `OutsideCurve`}, members as this geometry's indices."""
        curves = self.conventions.outside_curve
        if self.perm is None:
            return MappingProxyType(curves)
        return MappingProxyType({
            s: replace(c, members=tuple(sorted(self.index(p)
                                               for p in c.members)),
                       bins=tuple(tuple(self.index(p) for p in b)
                                  for b in c.bins),
                       probes={self.index(p): rec
                               for p, rec in c.probes.items()})
            for s, c in curves.items()})

    def _set_key(self, key):
        return tuple(sorted(self.index(p) for p in key))

    @property
    def qp_blocks(self):
        """(set key, positions into the set) of the degenerate blocks."""
        blocks = self.conventions.qp_blocks
        if self.perm is None or blocks is None:
            return blocks
        key, found = blocks
        now = self._set_key(key)
        pos = {p: i for i, p in enumerate(now)}
        return (now, tuple(tuple(sorted(pos[self.index(key[i])] for i in b))
                           for b in found))

    @property
    def qp_subspaces(self):
        """(set key, groups) of the quasiparticle Hamiltonian, as indices."""
        subspaces = self.conventions.qp_subspaces
        if self.perm is None or subspaces is None:
            return subspaces
        key, groups = subspaces
        return (self._set_key(key),
                tuple(self._set_key(g) for g in groups))

    @property
    def qp_offdiagonal(self):
        """(set key, members) of the off-diagonal window, as indices."""
        window = self.conventions.qp_offdiagonal
        if self.perm is None or window is None:
            return window
        key, members = window
        return (self._set_key(key), self._set_key(members))

    @property
    def qp_offdiagonal_poles(self):
        """{orbital: `PoleSupport` fitted for the off-diagonal window}."""
        return self._supports(self.conventions.qp_offdiagonal_poles,
                              self.conventions.qp_offdiagonal_active)

    def _supports(self, poles, active):
        """{index here: `PoleSupport`} of frozen pole sets and their
        active sets in slot order (every pole where none is kept)."""
        if poles is None:
            return None
        active = active or {}
        return self._keyed({p: PoleSupport(v, active.get(p)).reindexed(
                                self.perm) for p, v in poles.items()})

    @property
    def qp_coupled(self):
        """The parts of the groups the quasiparticle Hamiltonian couples, as
        indices (`FrozenConventions.coupled_slots`)."""
        coupled = self.conventions.coupled_slots()
        if self.perm is None:
            return coupled
        return tuple(self._set_key(g) for g in coupled)

    @property
    def tied(self):
        """The switched pairs absorbed at a tie (`FrozenConventions.tied`),
        as index tuples."""
        return tuple(tuple(sorted(self.index(p) for p in g))
                     for g in (self.conventions.tied or ()))

    @property
    def absorbed_added(self):
        """The orbitals absorbing added to the explicit set, as indices."""
        added = self.conventions.absorbed_added
        if self.perm is None:
            return added
        return self._set_key(added)

    @property
    def carried_subspaces(self):
        """The groups carried from the surface before, as indices."""
        carried = self.conventions.carried_subspaces
        if self.perm is None:
            return carried
        return tuple(self._set_key(g) for g in carried)

    @property
    def qp_floor(self):
        """The explicit set carried grow-only, as indices."""
        floor = self.conventions.qp_floor
        if self.perm is None or floor is None:
            return floor
        return self._set_key(floor)

    @property
    def qp_partition(self):
        """The adaptive partition, holes and probes as indices."""
        part = self.conventions.qp_partition
        if self.perm is None or part is None:
            return part
        return AdaptivePartition(
            explicit=self._set_key(part.explicit),
            tier_of={self.index(h): self._set_key(b)
                     for h, b in part.tier_of.items()},
            candidates=self._set_key(part.candidates), targets=part.targets,
            tol_meV=part.tol_meV, provenance=part.provenance)

    def group_slots(self, indices):
        """The slot tuple of the group whose orbitals here are `indices`."""
        return tuple(sorted(self.slot(p) for p in indices))

    def group_poles(self, indices):
        """The frozen common poles of a group, or None."""
        return self.conventions.group_poles.get(self.group_slots(indices))

    def group_seed(self, indices):
        """The frozen Newton seed of a group in this geometry's basis of it,
        or None: the stored H carried by the rotation from the keys."""
        g = self.group_slots(indices)
        seed = self.conventions.group_seeds.get(g)
        rot = self.rotations.get(g)
        if seed is None or rot is None:
            return seed
        order = np.argsort([self.index(p) for p in g])
        return (rot.T @ seed @ rot)[np.ix_(order, order)]

    def moved(self, slots):
        """{slot: index here} for every slot of `slots` held by another index."""
        return {int(p): self.index(p) for p in slots
                if self.index(p) != int(p)}


def _slot_active(view, supports):
    """{p: active set with its columns in slot order} of the `PoleSupport`s
    among `supports` {p: support} that keep one (slot k is index perm[k] at
    the view's geometry), None where none does."""
    perm = view.permutation() if view.perm is not None else None
    out = {int(p): np.array(v.active if perm is None else v.active[:, perm],
                            bool)
           for p, v in supports.items()
           if getattr(v, 'active', None) is not None}
    return out or None


def _labels(labels):
    """A root's pole labels as a tuple (lo, hi), None where unknown."""
    return None if labels is None else tuple(
        None if x is None else int(x) for x in labels)


def _read_only(a):
    """A read-only view of the array `a`."""
    out = np.asarray(a).view()
    out.flags.writeable = False
    return out


def _paired(unit, got, w):
    """The indices of `got` in the order of `unit.slots`: unchanged when the
    unit holds its own indices, else by the assignment of largest overlap
    for a group or an explicit orbital; a shared unit is uniform, sorted."""
    slots = list(unit.slots)
    got = np.sort(np.asarray(got, int))
    if set(int(p) for p in got) == set(slots):
        return np.array(slots, int)
    if unit.kind == 'shared':
        return got
    rows, cols = linear_sum_assignment(-w[np.ix_(slots, got)])
    out = np.empty(len(slots), int)
    out[rows] = got[cols]
    return out


def _partners(unit, w, cols, held):
    """The slots outside `unit` on its side of the gap that took its weight:
    each holding at least 1 - CONVENTION_SPAN_MIN of an orbital here that
    holds at least as much of the unit's span. `held`: the unit's weight in
    each orbital of `cols`."""
    leak = 1.0 - CONVENTION_SPAN_MIN
    needed = cols[held >= leak]
    inside = set(unit.slots)
    side = [s for s in cols if s not in inside]
    if not len(needed) or not side:
        return ()
    took = w[np.ix_(side, needed)].max(axis=1) >= leak
    return tuple(int(s) for s, k in zip(side, took) if k)


def _edge_slots(unit, w, cols, owner, weight, i):
    """The slots of the lost `unit` (row `i` of `weight`) that mixed: each
    holding at least 1 - CONVENTION_SPAN_MIN of its weight in the orbitals
    here the unit did not keep, those another unit took and those it took
    holding less than CONVENTION_SPAN_MIN of its span; else the one slot
    holding most there. A leak spread over several slots by a rotation
    inside the group names each of them, not only a slot whose largest
    overlap left (aniline_sapp S1: the leak into
    orbital 48 shared by group slots that rotated among themselves, so no
    slot's largest overlap was the weak orbital and no edge was named)."""
    good = (owner == i) & (weight[i] >= CONVENTION_SPAN_MIN)
    bad = cols[~good]
    if not len(bad):
        return ()
    slots = [int(s) for s in unit.slots]
    leak = w[np.ix_(slots, bad)].sum(axis=1)
    out = [s for s, x in zip(slots, leak) if x >= 1.0 - CONVENTION_SPAN_MIN]
    if not out and leak.max() > 0.0:
        out = [slots[int(np.argmax(leak))]]
    return tuple(out)


def _diagonal_swap(mixing, conventions):
    """The explicit slots of the lost units of `mixing` ((unit slots,
    partners), every lost unit's) where each is a single explicit orbital,
    every partner is explicit too, and the set has no quasiparticle-
    Hamiltonian groups (`qp_subspaces` None: the diagonal scheme), sorted;
    else empty."""
    if conventions.qp_subspaces is not None or not mixing:
        return ()
    explicit = set(int(p) for p in conventions.qp_set)
    out = set()
    for slots, partners in mixing:
        if (len(slots) != 1 or int(slots[0]) not in explicit
                or not len(partners)
                or not set(int(q) for q in partners) <= explicit):
            return ()
        out |= {int(slots[0])} | set(int(q) for q in partners)
    return tuple(sorted(out))


def _absorbable(slots, conventions):
    """Whether a lost unit can take orbitals in: a quasiparticle-Hamiltonian
    group, or an explicit orbital of a set that has such groups; an outside
    unit is the one others are absorbed from."""
    if conventions.qp_subspaces is None:
        return False
    return all(int(p) in set(int(q) for q in conventions.qp_set)
               for p in slots)


def _edge_to_outside(slots, partners, conventions):
    """Whether a lost unit of explicit orbitals mixed with an orbital
    outside the explicit set, in a set with no quasiparticle-Hamiltonian
    group to absorb it into (`_absorbable`): its edge link is still kept
    (`absorb`), for a cut of the rebuild that finds the partner outside: the
    edge leaves with it, and the pair mixes inside the outside unit
    (`qp_set.linked_edges_leave`). Where no cut reads the link the edge stays,
    and at the geometry the set was frozen at the rebuild would refuse again
    (`ExcitedStateChain.rebuild_repeats`).
    aniline_sapp S1 (A_sw, def2-TZVPP): explicit orbital 42 rotated into
    outside orbital 43 (0.54 / 0.46 within 1.1e-2 bohr), which had left the
    set without a quasiparticle; the refusal named nothing, and every step
    of the walk's refreeze pass was refused at the same edge."""
    explicit = set(int(q) for q in conventions.qp_set)
    return (all(int(p) in explicit for p in slots)
            and any(int(q) not in explicit for q in partners))


def _lost_unit(unit, got, held, w, cols, units, owner, weight):
    """One unit's part of a `ConventionsLost` message: the orbitals it got
    here and how much of its span they hold, and for each slot whose largest
    overlap went to an orbital another unit took, that weight, the orbital
    and the unit that took it. A unit that got no orbital lost them by
    weight, its slot spread thinner over the orbitals here than the larger
    unit beside it."""
    i = units.index(unit)
    line = f'{unit.kind} {_runs(unit.slots)} gets orbitals {_runs(got)}'
    if not len(held):
        line += ' holding none of its span'
    elif len(unit.slots) == 1:
        line += f' holding {np.round(held, 3).tolist()} of its span'
    else:
        line += f' holding at least {held.min():.3f} of its span'
    gave = []
    for s in unit.slots:
        j = int(np.argmax(w[s, cols]))
        if owner[j] == i:
            continue
        other = units[owner[j]]
        gave.append(f'slot {s} is at most {w[s, cols[j]]:.3f} in one '
                    f'orbital here, {cols[j]}, of which {other.kind} '
                    f'{_runs(other.slots)} holds {weight[owner[j], j]:.3f}')
    return line + (f' ({"; ".join(gave)})' if gave else '')


def _runs(indices):
    """Orbital indices as sorted runs, '[22, 24-37]'."""
    out, idx = [], sorted(int(p) for p in indices)
    for p in idx:
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return '[' + ', '.join(str(a) if a == b else f'{a}-{b}'
                           for a, b in out) + ']'


def outside_probe_units(curve):
    """The probe slots of the `OutsideCurve` `curve` a refreeze loop's later
    pass carries as one unit each (`FrozenConventions.track_outside_identity`):
    the probes of each knot (`bins`), and the probes dropped for one reason;
    a probe in neither (a curve fitted before bins were kept) alone."""
    units = [tuple(int(q) for q in b) for b in curve.bins]
    inside = {q for u in units for q in u}
    reasons = {}
    for p, rec in sorted(curve.probes.items()):
        if int(p) in inside:
            continue
        if 'dropped' in rec:
            reasons.setdefault(str(rec['dropped']), []).append(int(p))
        else:
            units.append((int(p),))
    units += [tuple(v) for _, v in sorted(reasons.items())]
    return [u for u in units if u]


def _polar(o):
    """The orthogonal factor of o: the rotation closest to the overlap."""
    u, _, vt = np.linalg.svd(o)
    return u @ vt
