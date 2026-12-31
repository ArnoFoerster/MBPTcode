"""The quasiparticle set of the excited-state chain.

The frozen contour grid, the quasiparticle branches (roots followed), the groups and
subspaces of near-degenerate orbitals, the quasiparticle Hamiltonian and its
backward, and the scissor or curve the orbitals outside the window carry.
`ExcitedStateChain` inherits these methods; they read the chain's settings
and frozen conventions through `self`.
"""
from dataclasses import dataclass, replace
import time

import numpy as np

from src.Base import progress
from src.Base.utils.timing import stage as timed_stage
from src.Base.step_failed import QuasiparticleModelLost, StepFailed
from src.Base.numerical_flags import flag
from src.Base.orbital_spaces import ov_energies
from src.Base.numerics.constants import (HARTREE_TO_EV, QP_FALLBACK_AC_AGREE_EV, QP_MODE_A_RESUMED,
                                         QP_BLOCK_CORRECTION_TOL, QP_HAMILTONIAN_WINDOW,
                                         QP_SUBSPACE_PROBE_STEPS, CD_NFREQ,
                                         CD_NFREQ_SOP, CONTINUATION_ROUTE,
                                         QP_DEGENERACY_TOL, QP_KS_BLOCK_SWITCH,
                                         QP_MODEL_WEIGHT_SUM_MAX,
                                         QP_MODEL_Z_SLACK,
                                         QP_OFFDIAGONAL_CUT, QP_WINDOW_Z_MIN,
                                         QP_SWITCH_FORWARD_EXCESS,
                                         QP_SWITCH_FORWARD_MEMORY_FRACTION,
                                         SOP_QP_REFIT_Z_MIN)
from src.Base.numerics.numerics import solvated_window_refusal
from src.Base.utils.parallel.memory import allocation_max_memory_mb
from src.Base.utils.parallel.mpi_grid import current_comm, lockstep
from src.SingleReference.LinearResponse.space_time import layout_tile_gb
from src.SingleReference.GW.contour_deformation import (cd_frequency_grid,
                                                        cd_grid_range,
                                                        static_term)
from src.SingleReference.GW.qp_selection import (ac_quasiparticle_roots,
                                                 ac_quasiparticle_shifts,
                                                 contiguous_runs,
                                                 degenerate_blocks,
                                                 merged_blocks,
                                                 true_degenerate_blocks,
                                                 window_blocks,
                                                 window_edge_holes)
from src.Base.declaration import QPStates
from src.SingleReference.GW.qp_states import (calibrate_scissor,
                                              resolve_qp_states,
                                              calibrate_scissor_tiers,
                                              FallbackRootNotQuasiparticle,
                                              curve_sides,
                                              fit_outside_curve,
                                              is_quasiparticle_root,
                                              gap_side, nearest_probe,
                                              same_side_probes,
                                              sides_without_probes)
from src.gradients.gwbse.static_correction import qp_xc_correction_matrix
from src.SingleReference.GW.qp_solve import add_reaction_field
from src.SingleReference.GW.reaction_field import (offdiagonal_reaction_field,
                                                   offdiagonal_reaction_field_matrix,
                                                   pair_densities)
from src.SingleReference.GW.sum_over_poles import (group_poles, pole_pattern,
                                                   initial_poles,
                                                   pole_denominators,
                                                   sop_from_wc,
                                                   subspace_hamiltonian,
                                                   subspace_pole_strengths,
                                                   subspace_residues)
from src.gradients.gwbse.sum_over_poles_adjoint import (
    subspace_hamiltonian_backward, subspace_residues_backward)
from src.gradients.gwbse.qp_space_time import (carried_analytically, gram_route,
                                              gram_working_set_gb,
                                               fit_window_poles,
                                               least_left_mb,
                                               pair_blocks,
                                               pair_contraction_block_gb,
                                               pair_contraction_blocks,
                                               pair_contractions,
                                               qp_set_gradient,
                                               require_working_set_fits,
                                               WindowColumns, window_cut)
from src.gradients.gwbse.qp_continued import (ContinuedTape, block_reads,
                                              flag_weak_poles)
from src.gradients.gwbse.qp_elements import (ElementCoupling,
                                             element_ks_pairs,
                                             element_set_gradient)
from src.gradients.gwbse.qp_frozen_blend import FrozenShiftBlend
from src.gradients.gwbse.qp_ks_block import (DiagonalModel, GroupElement,
                                              KSBlock, KSBlockPair,
                                              KSGroupPair, OffModel,
                                              ks_gap_weight)
from src.gradients.gwbse.qp_window import (WindowCoupling, allocate_amplitudes,
                                           attach_amplitudes, fill_amplitudes,
                                           build_units, cross_pairs,
                                           gap_distance, mid_gap,
                                           mid_gap_weights,
                                           window_members,
                                           window_working_set_gb)
from src.gradients.gwbse.qp_switch import (SwitchedCoupling, chained,
                                           ks_energy_blend, scissor_blend,
                                           unit_links)
from src.Solvers.qp_equation import quasiparticle_weight
from src.Base.factorization.factor_storage import is_sliced


def tied_groups(pairs):
    """The tied pairs `pairs` (orbital tuples) as groups that share no
    orbital, in the order of their first pair: pairs with a common orbital,
    also along a chain of them, are one group, a pair with none is itself."""
    blocks = merged_blocks(sorted({int(p) for t in pairs for p in t}), pairs)
    return list(dict.fromkeys(next(b for b in blocks if int(t[0]) in b)
                              for t in pairs))


def model_lost(entry, bar, seed_z=None):
    """Whether a branch log entry (`QuasiparticleSet._log_qp_branches`) is a
    quasiparticle the frozen pole model has lost: the root kept has pole
    strength at or below `bar` (qp.sop_refit_z_min), no root of the orbital
    has more than QP_WINDOW_Z_MIN, and the root frozen at the reference was
    a quasiparticle (`seed_z` above QP_WINDOW_Z_MIN; None where unknown). An
    orbital the model held only weakly where it was fitted lost nothing a
    refit would restore, and keeps its root, flagged, as before."""
    largest = entry.get('largest_z')
    return bool(low_weight(entry['z'], bar) and (
        largest is None or not np.isfinite(largest)
        or float(largest) <= QP_WINDOW_Z_MIN)
        and (seed_z is None or float(seed_z) > QP_WINDOW_Z_MIN))


def model_unphysical(census):
    """Why a followed orbital's frozen pole model (`pole_model_census`) can
    be no exact G0W0 self-energy's -- a root of Z above 1 +
    QP_MODEL_Z_SLACK or below -QP_MODEL_Z_SLACK, or root weights summing
    above QP_MODEL_WEIGHT_SUM_MAX -- or None."""
    if not census or not census.get('n'):
        return None
    if census['z_max'] > 1.0 + QP_MODEL_Z_SLACK:
        return f"a root of Z {census['z_max']:.4f} above 1"
    if census['z_min'] < -QP_MODEL_Z_SLACK:
        return f"a root of Z {census['z_min']:.4f} below 0"
    if census['z_sum'] > QP_MODEL_WEIGHT_SUM_MAX:
        return (f"root weights summing to {census['z_sum']:.4f}, above "
                f"QP_MODEL_WEIGHT_SUM_MAX = {QP_MODEL_WEIGHT_SUM_MAX}")
    return None


def raise_model_lost(entries, bar):
    """Warn about, flag 'qp_model_lost' and raise `QuasiparticleModelLost`
    for the branch log entries whose quasiparticle the frozen pole model has
    lost (`model_lost`)."""
    shown = '; '.join(
        f"quasiparticle {e['index']} (slot {e['orbital']}): the root kept "
        f"would be {e['root']:.10f} Ha, Z = {e['z']:.4f}"
        + ('' if e.get('largest_z') is None else
           f", the largest weight {e['largest_z']:.4f} at "
           f"{e['largest_root']:.10f} Ha")
        + ('' if not e.get('unphysical') else
           f", the frozen model has {e['unphysical']}")
        for e in entries)
    geometry = str(entries[0].get('geometry'))[:12]
    message = (f'the frozen pole model has lost the quasiparticle at geometry '
               f'{geometry}: {shown}. Either no root is a quasiparticle (Z '
               f'above {QP_WINDOW_Z_MIN}) and the one kept is at or below '
               f'qp.sop_refit_z_min = {bar}, or the model has roots no exact '
               f'G0W0 self-energy has; the evaluation is refused, and a walk '
               f'or a solvation loop fits the model afresh')
    flag('qp_model_lost', message, RuntimeWarning, stacklevel=4)
    raise QuasiparticleModelLost(message, entries)


def low_weight(z, bar=QP_WINDOW_Z_MIN):
    """Whether a root's pole strength is at or below `bar`: Z in (0, bar],
    finite. The default is the bar of `QuasiparticleSet.demote_low_weight`
    (no quasiparticle by weight); a followed branch is lost below
    qp.sop_refit_z_min (`QuasiparticleSet._log_qp_branches`)."""
    z = float(z)
    return bool(np.isfinite(z) and 0.0 < z <= bar)


def held_slots(conventions):
    """The slots the set holds for a convention, which the reference's
    low-weight cut (`QuasiparticleSet.demote_low_weight`) does not move out:
    absorbed into a group (`absorbed`), carried by a grow-only refreeze
    (`qp_floor`) or promoted into a group (`group_promoted`). A branch lost
    on a walk leaves whatever holds it (`_log_qp_branches`)."""
    c = conventions
    return ({int(p) for g in (c.absorbed or ()) for p in g}
            | {int(p) for p in (c.qp_floor or ())}
            | {int(p) for p in (c.group_promoted or {})})


def held_groups(conventions, view):
    """The quasiparticle-Hamiltonian groups the set holds for a convention,
    as index sets of `view`: absorbed into one, promoted into one (the hole
    with its group), or carried from the surface refrozen from."""
    groups = [tuple(g) for g in (conventions.absorbed or ())]
    groups += [(h,) + tuple(g)
               for h, g in (conventions.group_promoted or {}).items()]
    groups += [tuple(g) for g in (conventions.carried_subspaces or ())]
    return [{view.index(s) for s in g} for g in groups if len(g)]


def grown_with_groups(cut, members, groups, eps, nocc, kept=()):
    """`cut` (indices of set `members` leaving it) grown until closed: a
    group with a member in it leaves whole, and on each side of the gap
    every member beyond the innermost one leaving leaves too. `kept`
    (`frontier_kept`) never leaves, whatever the rules above say, and a group
    holding a kept member is no unit any more: each of its other members
    leaves or stays by the window rule alone."""
    eps = np.asarray(eps, float)
    kept = set(int(p) for p in kept)
    cut, members = set(int(p) for p in cut) - kept, [int(p) for p in members]
    while True:
        grown = set(cut)
        for g in groups:
            if g & grown and not g & kept:
                grown |= g & set(members)
        grown -= kept
        occ = [p for p in grown if p < nocc]
        vir = [p for p in grown if p >= nocc]
        if occ:
            top = max(eps[p] for p in occ)
            grown |= {p for p in members if p < nocc and eps[p] <= top}
        if vir:
            low = min(eps[p] for p in vir)
            grown |= {p for p in members if p >= nocc and eps[p] >= low}
        grown -= kept
        if grown == cut:
            return cut
        cut = grown


def pole_condition_cuts(chain):
    """Whether the pole condition cuts the explicit set of `chain` at its
    reference (`QuasiparticleSet.demote_beyond_reach`): with qp.beyond_reach
    'outside' on the pole model or a self-energy that stands in for it, and
    neither for the set of every orbital nor for one declared by name on such
    a self-energy."""
    held = chain.conventions
    return (getattr(chain, 'qp_beyond_reach', 'explicit') == 'outside'
            and chain.residue_route == 'sop'
            and not getattr(held, 'qp_every', None)
            and not getattr(held, 'qp_as_named', None))


def linked_edges_leave(cut, members, groups, links, eps, nocc, kept=()):
    """(`cut` closed over the edge links, {edge: partner it left with}).

    links: ((edge indices, partner indices), ...) of `members`
    (`FrozenConventions.absorbed_links` at this view): an orbital of a frozen
    group that mixed with partners outside it. Where the cut takes a partner,
    or a partner is no member, the edges leave too, one way, and the cut is
    closed again by the group and window rules (`grown_with_groups`): a
    mixed pair is never split between the explicit set and the outside
    treatment, where the next step past the crossing would refuse the
    conventions at the same edge again. `kept` (`frontier_kept`)
    never leaves."""
    kept = set(int(p) for p in kept)
    members_set = set(int(p) for p in members)
    cut = set(int(p) for p in cut)
    left = {}
    while True:
        grown = set(cut)
        for edges, partners in links:
            edges, partners = set(edges), set(partners)
            if not (partners & grown or partners - members_set):
                continue
            for p in sorted((edges & members_set) - kept - grown):
                left[p] = min(partners)
                grown.add(p)
        if grown == cut:
            return cut, left
        cut = grown_with_groups(grown, members, groups, eps, nocc, kept=kept)


def frontier_kept(cut, members, nocc, eps):
    """The members a cut of the set keeps whatever it says: the HOMO and the
    LUMO where `cut` would take either, each with the members degenerate with
    it on its side of the gap (`degenerate_blocks` at QP_DEGENERACY_TOL: a
    pi pair of a linear molecule is kept whole, never one partner), and
    nothing else. Every excitation
    energy stands on the gap, so a frontier orbital moved to the outside
    treatment takes a borrowed correction instead of its own root; this is
    the one exception to the one-way cut, warned about and flagged
    'frontier_kept_explicit'. A frontier orbital the pole condition does not
    admit takes the explicit residues (`ExplicitResidueMember`), so only the
    frontier blocks of a walk do; every other member of its group follows the
    window rule and leaves for the outside treatment where it is not
    admitted (`grown_with_groups`)."""
    members, cut, nocc = ({int(p) for p in members}, {int(p) for p in cut},
                          int(nocc))
    kept = set()
    for side, edge in (({p for p in members if p < nocc}, nocc - 1),
                       ({p for p in members if p >= nocc}, nocc)):
        if edge not in side & cut:
            continue
        for block in degenerate_blocks(eps, side, QP_DEGENERACY_TOL):
            if edge in block:
                kept |= set(block) & cut
    return kept


def degenerate_partners_leave(low, members, eps, z, roots, routes, held):
    """`low` ({orbital: record}, the members the low-weight cut takes)
    closed over the degenerate blocks of `members` (`degenerate_blocks` at
    QP_DEGENERACY_TOL): a level is one quasiparticle, so the partners of a
    member with none leave with it, each recorded with the member it
    follows. A block with a member `held` for a convention stays whole.
    One partner of a pi pair cut alone leaves the pair split between the
    explicit set and the outside treatment, and at any bend of the linear
    molecule the two rotate into each other across that line."""
    out = dict(low)
    for block in degenerate_blocks(eps, members, QP_DEGENERACY_TOL):
        cut = [p for p in block if p in low]
        if not cut or len(cut) == len(block):
            continue
        if set(block) & set(held):
            for p in cut:
                out.pop(p)
            continue
        for p in block:
            if p not in out:
                out[p] = {'z': float(z[p]), 'root': float(roots[p]),
                          'route': routes.get(p),
                          'reason': f'degenerate with orbital {cut[0]}, '
                                    f'which has no quasiparticle'}
    return dict(sorted(out.items()))


def linked_partners_leave(low, members, links):
    """{edge: the partner it leaves with}: each member of `members` that
    mixed on a walk with partners (`links`, (edge orbitals, partners) in
    this view's indices, `FrozenConventions.absorbed_links`) of which one
    leaves (`low`) or is no member, closed over chains of links. The
    low-weight cut's partner of `linked_edges_leave`, which closes the
    reference cut of the pole condition; the frontier is kept by the
    caller (`frontier_kept`)."""
    members = set(int(p) for p in members)
    out, gone = {}, set(int(p) for p in low)
    while True:
        grew = False
        for edges, partners in links:
            hit = sorted((set(partners) & gone) | (set(partners) - members))
            if not hit:
                continue
            for p in sorted((set(edges) & members) - gone):
                out[p] = hit[0]
                gone.add(p)
                grew = True
        if not grew:
            return out


def flag_frontier_kept(kept, cut, why):
    """Warn that the cut `cut` would have taken `kept` (`frontier_kept`)."""
    flag('frontier_kept_explicit',
         f'{why} would move the frontier orbital(s) '
         f'{sorted(set(kept) & set(cut))} out of the explicit set; '
         f'{sorted(kept)} stay explicit (the HOMO and the LUMO are never '
         f'cut)', RuntimeWarning, stacklevel=3)


def flag_side_carried(sides, orbitals):
    """Warn that `sides` of the gap had no explicit root and carried their
    outside treatment from the last valid placement."""
    flag('scissor_side_carried',
         f'no explicit orbital on the {" and ".join(sides)} side of the gap '
         f'to calibrate the outside treatment from: orbital(s) {orbitals} '
         f'carry that side\'s curve or shift from the surface this one was '
         f'refrozen from, never a shift lent across the gap',
         RuntimeWarning, stacklevel=3)


@dataclass(eq=False)
class QPGroup:
    """One group's quasiparticle Hamiltonian at one geometry
    (`subspace_hamiltonian`): `orbitals` its members, sorted, `positions`
    theirs in the set, `h` the solved H, `amp` and `d` its residues and their
    positions on the group's common `poles`, `pairs` the (a, b), a <= b,
    whose contractions built `amp`, `z` the pole strength of each eigenvector
    and `iterations` the Newton steps taken. In a continuum `h` is solved
    without the reaction field and `env` is its Eq. (18) block (diagonal and
    `offdiagonal_reaction_field`), added after the solve like every G0W0
    root's; `hamiltonian` is the two together, zero `env` in the gas phase."""

    orbitals: tuple
    positions: tuple
    h: np.ndarray
    amp: np.ndarray
    d: np.ndarray
    poles: np.ndarray
    pairs: list
    z: np.ndarray
    iterations: int
    env: np.ndarray

    @property
    def hamiltonian(self):
        """H with the reaction field: what the BSE reads."""
        return self.h + self.env


@dataclass(eq=False)
class QPHamiltonian:
    """The quasiparticle Hamiltonian of the set's frozen groups at one
    geometry: inside each group H solved to self-consistency on the group's
    common poles (`QPGroup`; only a record of the retired mode A has groups,
    and only there is H invariant to how a group's orbitals rotate into each
    other). In mode B the elements are the window's and the switched pairs'
    and the diagonal is each member's own root; a degenerate block of the mean
    field is invariant through the eigenvalues of its block, never through its
    diagonal (`block_energies`). Its diagonal is the members' eps^QP; `h` is (norb, norb)
    with H's off-diagonal elements inside the groups and zero elsewhere;
    `pairs` lists (i, j, p, q), i, j positions into the set and p < q
    orbitals of one group; of a group with a switched pair, also the others'
    pairs with the same partner, whose element may be zero. With an off-diagonal window (`window`, a
    `WindowCoupling`) `h` also holds the elements between orbitals of
    different units of the window and `pairs` lists those pairs after the
    groups'. With switched pairs (`switch`, a `SwitchedCoupling`) `window`
    holds their elements unscaled and `h` the scaled ones. With Kohn-Sham
    near-degenerate pairs in mode B (`ks_block`, a `qp_ks_block.KSBlock`)
    `h` also holds their members' diagonal corrections, beside each root.
    """

    h: np.ndarray
    pairs: list
    groups: list
    window: object = None
    switch: object = None
    ks_block: object = None

    def one_body(self, nocc):
        """((o, H_oo), (v, H_vv)) for the Casida action (`with_one_body`):
        the coupled occupied and virtual orbitals, as pair-space positions."""
        members = np.flatnonzero(np.abs(self.h).sum(axis=1) > 0.0)
        o = members[members < nocc]
        v = members[members >= nocc]
        return ((o, self.h[np.ix_(o, o)]),
                (v - nocc, self.h[np.ix_(v, v)]))

    def block_energies(self, eps_qp, eps):
        """`eps_qp` with every degenerate block of the mean field (orbitals
        within QP_DEGENERACY_TOL, a Kohn-Sham pair split by the grid alone)
        that H couples replaced by the eigenvalues of its block of
        diag(eps_qp) + h, in ascending order on the members in the order of
        their mean-field energies.

        Under the quasiparticle Hamiltonian the members' own diagonal
        elements are not invariant: a rotation of the pair into itself moves
        weight between them and the element between them. The eigenvalues of
        the block are, and they are what the BSE reads."""
        out = np.array(eps_qp, float)
        coupled = set(np.flatnonzero(np.abs(self.h).sum(axis=1) > 0.0))
        for block in degenerate_blocks(eps, range(len(eps)), QP_DEGENERACY_TOL):
            if len(block) < 2 or not coupled.intersection(block):
                continue
            idx = sorted(block, key=lambda m: (eps[m], m))
            matrix = np.diag(out[idx]) + self.h[np.ix_(idx, idx)]
            out[idx] = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        return out

    def coupled_pairs(self):
        """(norb, norb) booleans, symmetric: the orbital pairs inside one
        group, whose element of H is solved as a matrix element."""
        out = np.zeros(self.h.shape, bool)
        for _, _, p, q in self.pairs:
            out[p, q] = out[q, p] = True
        return out

    def level(self, orb, eps_qp, nocc):
        """(members, eigenvalue, eigenvector) of the one-body level the BSE
        reads for orbital `orb`, or None where H couples `orb` to nothing.

        The BSE's one-body operator is diag(eps_qp) + h on the occupied and
        on the virtual orbitals apart (`one_body`). `members` are the orbitals
        of `orb`'s side that h links to `orb`, directly or through each other,
        `orb` among them, ascending; the level is the eigenvalue of their
        block of that operator taken in the place `orb`'s own root holds among
        their roots (eps_qp, ties by index), so a coupling far below the gap
        between two roots leaves each on its own root, whatever the order of
        their mean-field energies; the eigenvector is on `members`, its sign
        fixed so that its element on `orb` is positive.""" 
        members = self._linked_to(orb, nocc)
        if len(members) < 2:
            return None
        w, u = self._block_levels(members, eps_qp)
        k = members.index(int(orb))
        roots = np.asarray(eps_qp, float)[members]
        rank = int(np.argsort(np.argsort(roots, kind='stable'),
                              kind='stable')[k])
        v = u[:, rank]
        if v[k] < 0.0:
            v = -v
        return np.array(members), float(w[rank]), v

    def _linked_to(self, orb, nocc):
        """The orbitals of `orb`'s side that h links to it, directly or
        through each other, `orb` among them, ascending."""
        h = np.asarray(self.h, float)
        side = (np.arange(len(h)) < nocc) == (orb < nocc)
        linked = (np.abs(h) > 0.0) & side[:, None] & side[None, :]
        np.fill_diagonal(linked, False)
        members, front = {int(orb)}, [int(orb)]
        while front:
            p = front.pop()
            for q in np.flatnonzero(linked[p]):
                if int(q) not in members:
                    members.add(int(q))
                    front.append(int(q))
        return sorted(members)

    def _block_levels(self, members, eps_qp):
        """(eigenvalues, eigenvectors) of the block of diag(eps_qp) + h on
        `members`."""
        matrix = (np.diag(np.asarray(eps_qp, float)[members])
                  + np.asarray(self.h, float)[np.ix_(members, members)])
        return np.linalg.eigh(0.5 * (matrix + matrix.T))

    def level_blocks(self, orb, eps_qp, nocc):
        """[(members, eigenvalues, eigenvectors)] of every block of the
        one-body operator on `orb`'s side, an orbital linked to nothing as a
        block of its own: the levels `level_like` chooses among."""
        h = np.asarray(self.h, float)
        side = np.flatnonzero((np.arange(len(h)) < nocc) == (orb < nocc))
        out, seen = [], set()
        for p in (int(q) for q in side):
            if p in seen:
                continue
            if np.count_nonzero(h[p, side]) == np.count_nonzero(h[p, p]):
                out.append((np.array([p]), np.array([eps_qp[p] + h[p, p]]),
                            np.ones((1, 1))))
                continue
            members = self._linked_to(p, nocc)
            seen.update(members)
            out.append((np.array(members),
                        *self._block_levels(members, eps_qp)))
        return out

    def level_like(self, orb, eps_qp, nocc, reference):
        """((members, eigenvalue, eigenvector), spectrum) of the
        level on `orb`'s side that continues `reference`, an orbital given by
        its coefficients (norb,) on the orbitals here: the eigenvector of
        largest squared overlap with it, over every block, since past a
        crossing the character may sit on an orbital nothing couples to `orb`
        any more. The eigenvector's sign is the one of positive overlap.
        spectrum: (weight, eigenvalue) of every level, heaviest first."""
        found = []
        for members, w, u in self.level_blocks(orb, eps_qp, nocc):
            s = np.asarray(reference, float)[members] @ u
            found += [(float(s[k] ** 2), float(w[k]), members,
                       -u[:, k] if s[k] < 0.0 else u[:, k])
                      for k in range(len(members))]
        # a stable sort: equal weights keep the order of the orbitals
        found.sort(key=lambda f: -f[0])
        _, value, members, v = found[0]
        return (members, value, v), [f[:2] for f in found]

    def level_adjoint(self, members, v):
        """(norb, norb) adjoint of the level (`level`) on H's elements, as
        `one_body_adjoint` gives a BSE root's: d lambda = sum v_p v_q dM_pq
        over the members' block, kept on the coupled pairs and a Kohn-Sham
        pair's diagonal, where the reverse pass reads it."""
        out = np.zeros_like(self.h, dtype=float)
        out[np.ix_(members, members)] = np.outer(v, v)
        mask = self.coupled_pairs()
        for x in (self.ks_block.members if self.ks_block is not None else ()):
            mask[x, x] = True
        return np.where(mask, out, 0.0)

    def one_body_adjoint(self, nocc, terms):
        """(norb, norb) adjoint of sum w s^T K t on H's off-diagonal elements,
        symmetric, zero outside the coupled pairs: K's one-body part is
        A_ia,jb += delta_ij H_ab - delta_ab H_ij on the X and on the Y half
        alike. terms: [(x_s, y_s, x_t, y_t, w)], each amplitude (nocc, nvir).
        An element zero by symmetry here keeps its seed: it still has a
        derivative along a displacement that breaks the symmetry. The
        diagonal of a Kohn-Sham pair's members (`ks_block`) keeps its seed
        too."""
        out = np.zeros_like(self.h)
        for xs, ys, xt, yt, w in terms:
            out[nocc:, nocc:] += w * (xs.T @ xt + ys.T @ yt)
            out[:nocc, :nocc] -= w * (xs @ xt.T + ys @ yt.T)
        mask = self.coupled_pairs()
        for x in (self.ks_block.members if self.ks_block is not None else ()):
            mask[x, x] = True
        return np.where(mask, 0.5 * (out + out.T), 0.0)


class QPContinuationFailed(RuntimeWarning):
    """The analytic continuation of a quasiparticle-set member failed
    numerically; it carries its nearest solved member's correction."""


@dataclass(eq=False)
class ContinuedRoots:
    """The continuation's roots of one forward (`continued_set_solve`): the
    mean field, factors and Eq. (18) array they were solved on, the orbitals
    `states`, their roots without Eq. (18), Z, and the failures
    ({orbital: 'Class: message'})."""

    mf: object
    x_mo: object
    d_sigma: object
    env: object
    states: np.ndarray
    roots: np.ndarray
    z: np.ndarray
    failed: dict

    def serves(self, mf, x_mo, d_sigma, env, states):
        """Whether `continuation_shifts` of `states` on these inputs is this
        solve: the same objects, every state among the solved."""
        return (mf is self.mf and x_mo is self.x_mo
                and d_sigma is self.d_sigma and env is self.env
                and set(np.asarray(states, int).tolist())
                <= set(self.states.tolist()))

    def shifts(self, states, mf):
        """`continuation_shifts`' ({p: a_p}, {p: Z_p}, failures) of `states`,
        a_p the root with Eq. (18) added, less eps_p (as
        `ac_quasiparticle_shifts`)."""
        states = np.asarray(states, int)
        at = {int(p): i for i, p in enumerate(self.states)}
        pos = [at[int(p)] for p in states]
        roots = add_reaction_field(self.roots[pos].copy(), self.env, states)
        eps = np.asarray(mf.mo_energy, float)
        return ({int(p): float(w) - float(eps[p])
                 for p, w in zip(states, roots)},
                {int(p): float(v) for p, v in zip(states, self.z[pos])},
                {int(p): why for p, why in self.failed.items()
                 if int(p) in set(states.tolist())})


class QuasiparticleRootLost(StepFailed):
    """A quasiparticle-Hamiltonian group has nothing to stand on at a
    displaced geometry: it lost members before its poles or seed were
    frozen, or its Newton ended on a non-finite H. A pole strength outside
    (0, 1] or a Newton that stopped short of QP_SUBSPACE_TOL on a finite H is
    not one: warned about and logged (`qp_hamiltonian_log`); a group that
    fails (`QuasiparticleSet.failed_group`) leaves the set
    (`QPGroupsDemoted`)."""


class QPGroupsDemoted(Exception):
    """Raised by `QuasiparticleSet.grouped_hamiltonian` where the groups'
    seeds are frozen: `failed`, {orbital: record}, the members of the groups
    that failed there (`QuasiparticleSet.failed_group`). The caller moves
    them out of the explicit set (`QuasiparticleSet.demote_failed_groups`)
    and solves the set again."""

    def __init__(self, failed):
        self.failed = {int(p): dict(r) for p, r in failed.items()}
        super().__init__(f'quasiparticle-Hamiltonian groups failed where '
                         f'their seeds are frozen: orbitals '
                         f'{sorted(self.failed)} leave the explicit set')


def _group_solve(e0, amp, d, seed, **kw):
    """(H, Newton steps, converged) of one group (`subspace_hamiltonian`),
    rank 0's on every rank. A group of at most QP_SUBSPACE_DENSE_MAX orbitals
    is solved on each rank's own arithmetic, so its H, its step count and its
    verdict can differ between ranks; every later decision (a warning, a
    frozen seed, one more step) is taken from rank 0's."""
    h, it, ok = subspace_hamiltonian(e0, amp, d, seed, **kw)
    return lockstep((np.ascontiguousarray(h, float), int(it), bool(ok)),
                    check=True)


class QuasiparticleSet:
    """The frozen quasiparticle set and the scissor outside it."""

    def __init__(self, chain):
        self.chain = chain

    # ------------------------------------------------------------------ setup
    def build_cd_grid(self, nfreq_cd, eps):
        """The contour-deformation quadrature and the imaginary-time grid whose
        frequency axis it is, at `nfreq_cd` points.

        Production's `cd_frequency_grid` builds it, so the surface a gradient
        walks and the quadrature an energy route integrates on are one choice
        made in one place -- including the refusal when e_min_below_gap eats
        the whole gap, which no imaginary-time grid represents.

        ntau_gw defaults to CD_NTAU: a residue's cosh transform reaches below
        the gap, where the imaginary axis alone would be converged at fewer
        points (see CD_NTAU)."""
        # the range the tau axis is fitted on, recorded beside the grid it
        # built: an audit reads the range a surface was frozen at
        self.chain.conventions.freeze_quadrature(
            cd_grid_range(eps, self.chain.nocc, self.chain.e_min_below_gap),
            cd_frequency_grid(
                eps, self.chain.nocc, ntau=self.chain.ntau_gw,
                nfreq_cd=int(nfreq_cd),
                e_min_below_gap=self.chain.e_min_below_gap))

    def fix_cd_grid(self, states, eps):
        """Fix the contour-deformation grid for the set, once: `CD_NFREQ_SOP`
        points when the pole model carries it whole, `CD_NFREQ` otherwise,
        never below an `nfreq_cd` the caller asked for (a refrozen chain does
        not step back).

        The grid is never resized against the roots. The Lorentzian a pole of
        G puts on the imaginary-frequency integrand at omega = eps_q -- a
        neighbouring orbital's, or the root's own -- is integrated in closed
        form (`contour_deformation.cd_integral_weights`), so a root beside an
        orbital energy asks nothing more of the quadrature than any other.
        A set the pole model carries whole has a Sigma analytic in omega, and
        its grid only feeds the fits, which converge at fewer points.
        """
        if self.chain.conventions.cd_sized:
            return
        kw = self.qp_kw()
        analytic = carried_analytically(
            states, eps, self.chain.nocc, kw['residue_route'], kw['scissor'],
            kw['w0'], kw['sop_poles'])
        nfreq = max(CD_NFREQ_SOP if analytic else CD_NFREQ,
                    self.chain.conventions.nfreq_cd_floor)
        if self.chain.conventions.nfreq_cd != nfreq:
            self.build_cd_grid(nfreq, eps)
        self.chain.conventions.quadrature_sized()

    def level_quadrature(self, orb):
        """(imaginary-time grid, frequencies, weights) one orbital's own solve
        reads (`ExcitedStateChain._quasiparticle_solve`): the frozen ones of
        the set for a member; for an orbital outside it, which may be
        integrated on the contour, at least `CD_NFREQ` points, on the range of
        the reference geometry's energies. The set's quadrature is left as it
        is, so neither number depends on which was asked for first."""
        c = self.chain.conventions
        if (c.nfreq_cd >= CD_NFREQ
                or int(orb) in {int(p) for p in self.chain.resolved.qp_set}):
            return c.gw_grid, c.nu, c.wt
        nu, wt, grid, _ = cd_frequency_grid(
            np.asarray(self.chain.mf0.mo_energy, float), self.chain.nocc,
            ntau=self.chain.ntau_gw, nfreq_cd=CD_NFREQ,
            e_min_below_gap=self.chain.e_min_below_gap)
        return grid, nu, wt

    @staticmethod
    def resolve_qp_set(eps, nocc, window, tol):
        """The quasiparticle set: a SEQUENCE of orbital indices -- the set a
        `QPStates` declaration resolved to -- taken as given; 'all' every
        orbital; 'admitted' the pole condition on this spectrum
        (`resolve_qp_states` of `QPStates()`)."""
        if np.ndim(window) == 1:
            return np.sort(np.asarray(window, int))
        if window == 'all':
            return np.arange(len(eps))
        if window != 'admitted':
            raise ValueError(
                f'qp window {window!r}: a set is a sequence of orbital indices, '
                "'admitted' or 'all'; a half-width around the gap is the "
                'retired frontier set')
        return np.asarray(resolve_qp_states(QPStates(), eps, nocc,
                                            degeneracy_tol=tol).explicit, int)

    def _log_qp_branches(self, view, route_out, eps=None):
        """Warn about, and log in `qp_branch_log`, each followed root whose
        branch the largest weight has left at this geometry (`QPRoot.flipped`),
        once per orbital (by slot) and geometry: the walk keeps the branch;
        and each followed root that lost the quasiparticle to another root
        (`QPRoot.switched`): the walk keeps and follows that root.

        A BRANCH GONE WITH NO QUASIPARTICLE LEFT IS LOST, NOT CARRIED. Where
        the followed branch has gone (`QPRoot.followed` False) and the root
        of largest weight is no quasiparticle (Z at or below QP_WINDOW_Z_MIN),
        the orbital's pole model has no quasiparticle here: a pole of
        negative weight that reaches the root annihilates it with the root
        that pole carries (thiophosgene BHLYP S3, slot 32: a pole of weight
        -6.5e-7 Ha^2 1.6 mHa from the root, and the root of largest weight
        left a satellite of Z 0.0086, 5 eV above). The entry is logged
        `lost`, warned about and flagged 'qp_branch_lost_to_curve'; a walk
        refuses the geometry and refreezes at its last accepted one with the
        orbital outside the set (`ExcitedStateChain.lose_qp_branches`,
        `demote_low_weight`). Where the set cannot move it out -- not an
        admitted set (`qp_low_weight_outside`), or a frontier orbital
        (`frontier_kept`) -- the root is kept as solved, flagged
        'qp_branch_flipped' with the reason.

        A FOLLOWED SATELLITE IS LOST TOO. Where the followed branch goes on
        but its root and the root of largest weight both have Z in
        (0, qp.sop_refit_z_min] (the bar below which a pole fit has lost the
        quasiparticle), the branch is a satellite's (acetylene Delta_u
        BHLYP: slot 14 on a root of Z 0.011 at one geometry, its
        quasiparticle of Z 0.99 back 1.4e-3 A away, where the switch took it
        and the walk energy jumped 1.1 mHa): the entry is logged `lost` and
        `stranded`, with the same flag, exceptions and refreeze, an orbital the
        set holds for a convention (`held_slots`) too, as a branch that has
        gone is: it has no quasiparticle left, and the refreeze takes it out
        of its group. A weak quasiparticle above that bar stays followed (a
        deep valence root of Z 0.43)."""
        weights, roots = route_out.get('weights', {}), route_out.get('roots', {})
        log = self.chain.__dict__.setdefault('qp_branch_log', [])
        bar = float(getattr(self.chain, 'sop_refit_z_min',
                            SOP_QP_REFIT_Z_MIN))
        collapsed = []
        for p, branch in sorted(route_out.get('branches', {}).items()):
            if branch.get('switched') is not None:
                self._log_qp_switch(view, log, p, branch, roots, weights)
                continue
            largest = branch.get('largest')
            # the census at the chain's reference (its first followed solve,
            # the freezing solve repeated) is the yardstick: a model that is
            # unphysical where it was fitted is never refused, as a refit
            # would fit it again
            census = branch.get('census')
            reference = self.chain.__dict__.setdefault('qp_census_reference', {})
            if census is not None and view.slot(p) not in reference:
                reference[view.slot(p)] = dict(census)
            unphysical = (model_unphysical(census)
                          if model_unphysical(reference.get(view.slot(p))) is None
                          else None)
            if unphysical is not None:
                entry = {'orbital': view.slot(p), 'index': int(p),
                         'geometry': view.geometry,
                         'root': float(roots[p]), 'z': float(weights[p]),
                         'largest_root': None if largest is None
                         else float(largest[0]),
                         'largest_z': None if largest is None
                         else float(largest[1]),
                         'census': dict(branch['census']),
                         'unphysical': unphysical, 'model_lost': True}
                if not any(e['orbital'] == entry['orbital']
                           and e['geometry'] == entry['geometry']
                           for e in log):
                    log.append(entry)
                collapsed.append(entry)
                continue
            stranded = (bool(branch.get('followed'))
                        and low_weight(weights[p], bar)
                        and (largest is None or low_weight(largest[1], bar)))
            if not branch.get('flipped') and not stranded:
                continue
            entry = {'orbital': view.slot(p), 'index': int(p),
                     'geometry': view.geometry,
                     'root': float(roots[p]), 'z': float(weights[p]),
                     'quasiparticle': quasiparticle_weight(
                     weights[p], z_max=self.z_max()),
                     'followed': bool(branch.get('followed')),
                     'largest_root': None if largest is None
                     else float(largest[0]),
                     'largest_z': None if largest is None
                     else float(largest[1])}
            seen = [e for e in log if e['orbital'] == entry['orbital']
                    and e['geometry'] == entry['geometry']]
            if seen:
                # a repeated solve at this geometry refuses as the first did
                if seen[0].get('model_lost'):
                    collapsed.append(seen[0])
                continue
            log.append(entry)
            if stranded:
                entry['stranded'] = True
            if (not entry['followed'] and not entry['quasiparticle']) \
                    or stranded:
                kept = self._lost_kept(p, view, eps)
                if kept is None:
                    entry['lost'] = True
                    flag('qp_branch_lost_to_curve',
                         f'quasiparticle {p} (slot {entry["orbital"]}): the '
                         + ('followed branch goes on on a root of no '
                            'quasiparticle weight' if stranded else
                            'followed branch has gone')
                         + f' and no root here is a '
                         f'quasiparticle (largest weight '
                         f'{entry["z"]:.4f} at {entry["root"]:.10f} Ha; '
                         f'geometry {str(view.geometry)[:12]}): the orbital '
                         f'leaves the explicit set for the outside treatment '
                         f'({getattr(self.chain, "outside_scissor", None)}) '
                         f'at the walk\'s last accepted geometry, decided '
                         f'once, instead of a satellite', RuntimeWarning,
                         stacklevel=3)
                    continue
                entry['lost_kept'] = kept
            seeds = getattr(getattr(self.chain, 'conventions', None),
                            'qp_seed_weights', None) or {}
            if model_lost(entry, bar, seeds.get(entry['orbital'])):
                # the root it would keep is no quasiparticle and none is:
                # the frozen model lost it here (`QuasiparticleModelLost`)
                entry['model_lost'] = True
                collapsed.append(entry)
                continue
            flag('qp_branch_flipped',
                f'quasiparticle {p} (slot {entry["orbital"]}): '
                + ('the followed branch has gone; the root of largest weight '
                   'is kept again, ' if not entry['followed'] else
                   'the root on the followed branch is kept, ')
                + f'{entry["root"]:.10f} Ha, Z = {entry["z"]:.4f}'
                + ('' if largest is None else
                   f'; the largest weight here is {entry["largest_z"]:.4f} '
                   f'at {entry["largest_root"]:.10f} Ha')
                + ('' if entry['quasiparticle'] else
                   '; no quasiparticle by weight')
                + f' (geometry {str(view.geometry)[:12]}). The walk goes on '
                  f'on this branch'
                + (f' ({entry["lost_kept"]}).' if entry.get('lost_kept')
                   else '.'), RuntimeWarning, stacklevel=3)
        if collapsed:
            raise_model_lost(collapsed, bar)

    def _lost_kept(self, p, view, eps):
        """Why orbital p, whose followed branch is lost, stays in the set
        (`_log_qp_branches`), or None where a refreeze moves it out."""
        if (not getattr(self.chain, 'qp_low_weight_outside', False)
                or getattr(self.chain, 'qp_select', None) is not None):
            return 'kept: the set is no admitted set, which alone moves an ' \
                   'orbital out'
        if eps is not None and frontier_kept(
                [p], [int(q) for q in view.qp_set], self.chain.nocc, eps):
            return 'kept: a frontier orbital is never moved out'
        return None

    def _log_qp_switch(self, view, log, p, branch, roots, weights):
        """Warn about, and log in `qp_branch_log` (once per orbital and
        geometry), orbital p's followed root that lost the quasiparticle to
        the root kept: Z before and after, the root's move and the surface.
        No convention is refrozen: the reference root was the quasiparticle,
        and the root kept is it again; the surface steps by the move."""
        w0, z0 = branch['switched']
        chain = self.chain
        pinned = view.slot(p) in getattr(
            getattr(chain, 'conventions', None), 'qp_pinned', ())
        entry = {'orbital': view.slot(p), 'index': int(p),
                 'geometry': view.geometry, 'switched': True,
                 'pinned': bool(pinned),
                 'root': float(roots[p]), 'z': float(weights[p]),
                 'quasiparticle': quasiparticle_weight(
                     weights[p], z_max=self.z_max()),
                 'followed': True,
                 'left_root': float(w0), 'left_z': float(z0),
                 'jump_meV': float((roots[p] - w0) * 1e3 * HARTREE_TO_EV),
                 'surface': {'spin': getattr(chain, 'spin', None),
                             'state': getattr(chain, 'state', None),
                             'tda': getattr(chain, 'bse_tda', None)},
                 'largest_root': float(roots[p]),
                 'largest_z': float(weights[p])}
        if any(e['orbital'] == entry['orbital']
               and e['geometry'] == entry['geometry'] for e in log):
            return
        log.append(entry)
        surface = entry['surface']
        flag('qp_root_switched',
             f'quasiparticle {p} (slot {entry["orbital"]}): the followed root '
             f'{w0:.10f} Ha has Z = {z0:.4f}, no quasiparticle'
             + (' (a pinned branch: its root is a satellite, so the pin is '
                'left)' if pinned else '') + '; the '
             f'quasiparticle has passed to {entry["root"]:.10f} Ha '
             f'(Z = {entry["z"]:.4f}), which is kept and followed from here: '
             f'the root moves by {entry["jump_meV"]:+.1f} meV '
             f'({surface["spin"]} state {surface["state"]}'
             f'{" TDA" if surface["tda"] else ""}, geometry '
             f'{str(view.geometry)[:12]}). No convention is refrozen.',
             RuntimeWarning, stacklevel=4)

    def qp_kw(self):
        # plain dicts: the kernels audit their inputs across ranks
        view = self.chain.resolved
        kw = {'residue_route': self.chain.residue_route,
              'follow': dict(view.qp_follow),
              'w0': dict(view.qp_seeds),
              'z0': dict(view.qp_seed_weights),
              'sop_poles': dict(view.sop_poles),
              'n_poles': self.chain.n_poles,
              'sop_stride': self.chain.sop_stride,
              'scissor': dict(view.scissor_map) or self.chain.scissor}
        if self.chain.tile_gb is not None:
            kw['tile_gb'] = self.chain.tile_gb
        # the budget a rank's share of the explicit residues is checked against
        kw['max_memory'] = getattr(getattr(self.chain, 'mf0', None),
                                   'max_memory', None)
        return kw

    def freeze_qp_branch(self, route_out, eps, xc_correction, states):
        """Keep the root, its pole strength, its pole labels and the pole
        set each quasiparticle solve resolved to, once. True when the solve
        has to be repeated: a root was frozen here for the first time, or a
        calibrated shift was added and is read by the next solve.

        The first solve is the reference geometry's in every path that then
        displaces it, so `setdefault` freezes that one: a displaced geometry
        reports what it used, follows the branch of the last accepted
        geometry (the reference's until a step is accepted), evaluates the
        pole model on the reference poles and changes none of them. Every
        solve's roots are held for `commit` (`hold_qp_branch`), and a
        followed root the largest weight has left is warned about and logged
        once per orbital and geometry (`_log_qp_branches`): the walk goes on
        on its branch while it is a quasiparticle or no root is, and on the
        quasiparticle where that has passed to another root (`find_qp_root`).

        THE REFERENCE ROOT IS THE ONE ITS FOLLOWED BRANCH REACHES. The first
        solve selects by the largest Z over every bracket; every later one at
        this geometry solves the same brackets and keeps the root nearest the
        one it froze, between the same labelled poles: the same root, refined
        from the same bracket, bitwise. Repeating the freezing solve as a
        followed one makes every evaluation at the reference geometry the
        same arithmetic, forward and reverse.

        eps, xc_correction, states: what the solve read, xc_correction per
        state of `states` (or one scalar), so the calibrated shift is taken
        off the same numbers the 'scissor' route adds it back to.

        THE CALIBRATED SHIFT IS Sigma_c,pp(w_p) ALONE. The 'scissor' route
        returns eps_p + xc_p + s_p, xc_p = <p|Sigma_x - v_xc|p> the static
        term (Eq. (18) is added to the root after the solve, outside this
        equation), and the root solved here is w_p = eps_p + xc_p +
        Sigma_c,pp(w_p), so s_p = w_p - (eps_p + xc_p) puts the state on its
        own root at this geometry. w_p - eps_p carried xc_p twice: formaldehyde
        orbital 0 36.5 eV low on PBE0, 1.8 eV high on HF in toluene.
        """
        view = self.chain.resolved
        roots = route_out.get('roots', {})
        labels = route_out.get('labels', {})
        weights = route_out.get('weights', {})
        sop_poles = route_out.get('sop_poles', {})
        refit = self._refit_lost_quasiparticles(view, route_out, eps)
        if refit:
            # the solve's roots on the replaced poles are satellites: none is
            # frozen, and the repeat solves on the poles frozen here
            sop_poles = {**sop_poles, **refit}
            roots = {p: w for p, w in roots.items() if int(p) not in refit}
            weights = {p: z for p, z in weights.items() if int(p) not in refit}
            labels = {p: b for p, b in labels.items() if int(p) not in refit}
        held = set(self.chain.conventions.sop_poles)
        carried = self._carried_now(view, roots)
        froze = self.chain.conventions.freeze_qp_branch(
            view, weights, roots, sop_poles, labels) or bool(refit)
        self._freeze_sop_pattern(
            view, eps, set(self.chain.conventions.sop_poles) - held)
        self.chain.conventions.hold_qp_branch(view, roots, labels)
        self._flag_carried(carried, route_out, roots, weights)
        self._log_qp_branches(view, route_out, eps)
        # the shifts are read on the pole-model route alone (`scissor_route`)
        if self.chain.scissor != 'calibrate' or self.chain.residue_route != 'sop':
            return froze
        # Tier the states the route ACTUALLY sent to the real axis. A second
        # reading of the pole condition would test the root where the route
        # tested the start, and disagree on exactly the marginal states.
        static = {int(p): static_term(xc_correction, si)
                  for si, p in enumerate(np.atleast_1d(states))}
        grew = False
        for p, route in self._routes_taken(route_out).items():
            if route in ('sop', 'scissor', 'shift') or p in view.scissor_map:
                continue
            self.chain.conventions.freeze_scissor(
                view, p, float(roots[p]) - float(eps[p] + static[p]))
            grew = True
        return grew or froze

    def _carried_now(self, view, roots):
        """{index of `view`: carried root} for the orbitals of `roots` whose
        reference root this solve freezes on a root a solvation loop's
        refreeze carried (`FrozenConventions.qp_carried`); empty without."""
        frozen = self.chain.conventions
        carried = frozen.qp_carried or {}
        return {int(p): float(carried[view.slot(p)]) for p in roots
                if view.slot(p) in carried
                and view.slot(p) not in frozen.qp_seeds}

    @staticmethod
    def _flag_carried(carried, route_out, roots, weights):
        """Warn about, and flag once per orbital at the reference solve of a
        chain a solvation loop rebuilt, each carried root (`_carried_now`)
        the solve did not keep on its branch, 'loop_qp_branch_lost' (the
        branch has gone, or its root lost the quasiparticle: the root of
        largest weight is kept, as without a carried root), and each kept
        that is not the root of largest weight here,
        'loop_qp_branch_carried' (the loop stays on the branch of the chain
        before)."""
        branches = route_out.get('branches') or {}
        for p, w0 in sorted(carried.items()):
            branch = branches.get(p) or {}
            w, z = float(roots[p]), float(weights[p])
            largest = branch.get('largest') or None
            if branch.get('switched') is not None or not branch.get(
                    'followed', True):
                flag('loop_qp_branch_lost',
                     f'quasiparticle {p}: the root {w0:.10f} Ha carried from '
                     f'the chain before this refreeze has no quasiparticle '
                     f'branch in these charges; the root of largest weight '
                     f'{w:.10f} Ha (Z = {z:.4f}) is frozen instead',
                     RuntimeWarning, stacklevel=3)
            elif largest is not None and abs(float(largest[0]) - w) > 1e-6:
                flag('loop_qp_branch_carried',
                     f'quasiparticle {p}: the reference root follows the root '
                     f'{w0:.10f} Ha carried from the chain before this '
                     f'refreeze, {w:.10f} Ha (Z = {z:.4f}); the root of '
                     f'largest weight here is {float(largest[0]):.10f} Ha '
                     f'(Z = {float(largest[1]):.4f})',
                     RuntimeWarning, stacklevel=3)

    def _freeze_sop_pattern(self, view, eps, new):
        """Keep the discrete shape (`pole_pattern`) of the pole sets of the
        slots `new` frozen just now, on the particle-hole range of `eps` the
        fit was bounded by: the record says how many poles each orbital kept
        and how many sit on a bound. Pole sets read back from a record that
        kept no pattern get none."""
        frozen = self.chain.conventions
        if not new:
            return
        d = ov_energies(eps, self.chain.nocc)
        bounds = (float(d.min()), float(d.max()))
        frozen.freeze_sop_pattern(view, {p: pole_pattern(
            frozen.sop_poles[p], bounds, self.chain.n_poles)
            for p in sorted(new)})

    def _refit_lost_quasiparticles(self, view, route_out, eps):
        """{orbital: log-spaced start poles} for every orbital whose pole
        model was fitted in this solve (no poles frozen for its slot yet)
        and whose root of largest weight -- the reference selects by weight,
        so no root of the model carries more -- has pole strength below
        `qp.sop_refit_z_min`: the fit has lost the quasiparticle, not the
        physics, and the orbital is frozen on the fit's start, `qp.n_poles`
        log-spaced on the particle-hole range, without relocation
        (`initial_poles`), decided once
        here, warned about and flagged 'sop_qp_root_refit'. The same on
        every rank: it reads the gathered roots and eps alone."""
        if getattr(self.chain, 'sigma_source', None) is not None:
            return {}                   # no fit to have lost it
        z_min = float(getattr(self.chain, 'sop_refit_z_min', 0.0))
        fitted = route_out.get('sop_poles') or {}
        routes = route_out.get('routes') or {}
        weights = route_out.get('weights') or {}
        held = self.chain.conventions.sop_poles
        lost = lockstep(sorted(
            int(p) for p in fitted
            if routes.get(p) == 'sop' and view.slot(int(p)) not in held
            and p in weights and np.isfinite(weights[p])
            and float(weights[p]) < z_min))
        if not lost:
            return {}
        d = ov_energies(eps, self.chain.nocc)
        start = initial_poles(int(self.chain.n_poles), float(d.min()),
                              float(d.max()))
        out = {p: start.copy() for p in lost}
        # the root such an orbital takes on the start poles may be the
        # comb's, not a quasiparticle's, whatever its pole strength: the
        # check against the continuation reads this (`demote_edges`)
        self.chain.qp_refit_orbitals.update(view.slot(p) for p in lost)
        flag('sop_qp_root_refit',
             f'the pole model fitted at the reference leaves orbital(s) {lost} '
             f'no root of pole strength {z_min} or more (largest '
             f'{[round(float(weights[p]), 4) for p in lost]} at '
             f'{[round(float(route_out["roots"][p]), 6) for p in lost]} Ha): '
             f'each is frozen on the log-spaced start poles instead of the '
             f'fitted ones, decided here once', RuntimeWarning, stacklevel=4)
        return out

    def _flag_z_outside(self, route_out, states):
        """Warn about, and at the reference geometry record, the roots of the
        set whose pole strength Z lies outside (0, 1] (`is_quasiparticle_root`).

        Such a root is KEPT: it is neither refused nor moved to the scissor
        (it can happen, rarely, and is often harmless; a numerical event,
        warned about, not refused).
        A declaration names the orbitals before anything is solved, so Z is
        first known here; the reference geometry's flagged roots go to
        `qp_z_outside` with the orbital's Z, root and route, frozen with the
        rest of the conventions, and a displaced geometry warns on its own
        roots. The pole strengths are rank 0's on every rank (`lockstep`).
        Members of a quasiparticle-Hamiltonian group are judged on their
        group's eigenvectors (`qp_hamiltonian`) instead.

        Z is read off a continuous self-energy: the Lorentzian a pole of G
        puts beside an orbital energy is integrated in closed form
        (`cd_integral_weights`), so the slope is the self-energy's own and a
        Z judged here is a verdict on the root, not on the quadrature.
        """
        z_of = route_out.get('z')
        if z_of is None:
            return
        z_of = lockstep(np.array(z_of, float))
        own = self.chain.conventions.qp_own_shift or {}
        flagged = {int(p): float(z) for p, z in zip(states, z_of)
                   if int(p) not in own and not is_quasiparticle_root(z)}
        roots = route_out.get('roots', {})
        if self.chain.conventions.qp_set_settled and self.chain.resolved.qp_subspaces:
            grouped = {p for b in self.chain.resolved.qp_coupled for p in b}
            flagged = {p: z for p, z in flagged.items() if p not in grouped}
        if not flagged:
            return
        where = ('a displaced geometry' if self.chain.conventions.qp_set_settled
                 else 'the reference geometry')
        if not self.chain.conventions.qp_set_settled:
            routes = self._routes_taken(route_out)
            for p, z in flagged.items():
                self.chain.conventions.flag_z_outside(self.chain.resolved, p, {
                    'reason': 'pole strength Z outside (0, 1]', 'z': z,
                    'root': float(roots[p]), 'route': routes.get(p)})
        flag('z_outside',
            f'quasiparticle roots with a pole strength outside (0, 1] at '
            f'{where}, orbital: Z {flagged}, roots (Ha) '
            f'{ {p: roots.get(p) for p in flagged} }. They are kept as '
            f'solved.', RuntimeWarning, stacklevel=3)

    @staticmethod
    def _routes_taken(route_out):
        """{orbital: route} from either route_out shape.

        A set solve reports 'routes' per orbital; a single-orbital solve
        reports one 'residue_route' and one root.
        """
        routes = route_out.get('routes')
        if routes is not None:
            return {int(p): r for p, r in routes.items()}
        route = route_out.get('residue_route')
        return {int(p): route for p in route_out.get('roots', {})}

    def _frozen_qp_blocks(self, eps, ws):
        """The set's truly degenerate blocks, positions into `qp_set`: two or
        more orbitals closer than `degeneracy_tol` whose own corrections
        ws_q - eps_q agree within the bar QP_BLOCK_CORRECTION_TOL.

        Decided on the eigenvalues and roots of the first forward of a set,
        which is the reference geometry's, and frozen with it: a block that
        formed or broke per geometry would switch an orbital between its own
        correction and a shared one along the walk.
        """
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        blocks = self.chain.resolved.qp_blocks
        if blocks is None or blocks[0] != key:
            pos = {p: i for i, p in enumerate(key)}
            own = {p: float(ws[i] - eps[p]) for i, p in enumerate(key)}
            found, record = true_degenerate_blocks(
                eps, own, key, self.chain.degeneracy_tol, QP_BLOCK_CORRECTION_TOL)
            if self.chain.qp_groups:
                # the quasiparticle Hamiltonian couples degenerate members
                for b in record['kept']:
                    b['why'] = 'qp_hamiltonian: coupled in its subspace'
                record = {'kept': [], 'rejected': (record['rejected']
                                                   + record['kept'])}
                found = ()
            elif self.chain.conventions.qp_every:
                # matched by energy order: a block frozen by its places could
                # hold other orbitals further along a walk
                for b in record['kept']:
                    b['why'] = 'every orbital keeps its own correction'
                record = {'kept': [], 'rejected': (record['rejected']
                                                   + record['kept'])}
                found = ()
            self.chain.conventions.freeze_blocks(
                self.chain.resolved, key,
                tuple(tuple(pos[p] for p in b) for b in found),
                dict(record, energy_tol_Ha=float(self.chain.degeneracy_tol),
                     correction_tol_Ha=float(QP_BLOCK_CORRECTION_TOL)))
        return self.chain.resolved.qp_blocks[1]

    def _frozen_qp_subspaces(self, eps, routes):
        """The set's subspaces of two or more orbitals the quasiparticle
        Hamiltonian couples, as orbital tuples: neighbours on one side of the
        gap, all within QP_HAMILTONIAN_WINDOW of the lowest of their group
        (`window_blocks`: a band is never chained into one group), joined with the subspaces
        carried from the surface this one was refrozen from.

        A GROUP IS A CONTIGUOUS ENERGY WINDOW: every orbital between two of
        its members (in the energy order of this forward's mean field) is a
        member, and a group is cut where one is not (`contiguous_runs`). The
        frozen conventions match a group by its span (`FrozenConventions.at`),
        and an orbital inside a group's window but outside the group is the
        one most likely to rotate into it: at a fixed geometry the reaction
        field of a solvation loop does that between two cycles. A cut group
        is listed in `qp_subspace_record['cut']` with the orbitals between.

        Decided at the first forward of a set, the reference geometry's, and
        frozen with it. A subspace is a group of the retired mode A: there H
        is solved on it and is invariant to how its orbitals rotate into each
        other. Mode B solves a group only for a tied pair whose Kohn-Sham gap
        lies below Delta2 of `qp.ks_block`, or a chain of such pairs that
        share orbitals (`_solved_tied`); elsewhere only the eigenvalues of a
        degenerate block of H are invariant (`QPHamiltonian.block_energies`).

        THE HAMILTONIAN COUPLES THE WINDOW'S PAIRS ALONE. A carried or
        absorbed member (`ExcitedStateChain.absorb_groups`, the window it
        fills included) is matched with its group, but H couples only the
        window's groups at this freeze (`qp_coupled`), drawn on the explicit
        set without the orbitals absorbing added to it (`absorbed_added`), as
        close as those lie; every other member keeps its own diagonal root. An element Sigma_pq - v_xc,pq of H is not
        second order in the BSE: the kernel adds it between i->p and i->q,
        and a state with amplitude on both moves at first order in it. Water
        aug-cc-pVDZ, LRC-wPBEh: the LUMO coupled to an orbital 3.7 eV above it
        (H_pq -236 meV) moves S1 up by 151 meV, which the diagonal roots of
        every orbital do not.

        Sigma^c_pq exists only on the pole model, so a member whose root took
        another route at this forward (`routes`, {orbital: route}) is dropped
        from its subspace and keeps its own diagonal correction; a subspace
        left with one member is none. Pole-model admission is decided afresh
        at a refrozen geometry, so a carried member can lose it there.
        `qp_subspace_record` lists every drop with the subspace it left and
        the route it took.
        """
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        subspaces = self.chain.resolved.qp_subspaces
        if subspaces is None or subspaces[0] != key:
            before = self.chain.resolved.carried_subspaces
            carried = {int(p) for b in before for p in b}
            # a carried member the explicit set no longer holds leaves its
            # group (`merged_blocks` joins members of the set only)
            dropped = [{'orbital': int(p), 'subspace': [int(q) for q in b],
                        'route': None, 'carried': True,
                        'reason': 'not in the explicit set',
                        'remaining': [int(q) for q in b if q in set(key)]}
                       for b in before for p in b if int(p) not in set(key)]
            kept, cut = [], []
            for b in self._window_subspaces(key, eps):
                pole = tuple(p for p in b if routes.get(p) == 'sop')
                runs = [r for r in contiguous_runs(pole) if len(r) > 1]
                dropped += [{'orbital': p, 'subspace': list(b),
                             'route': routes.get(p), 'carried': p in carried,
                             'reason': 'off the pole model',
                             'remaining': [p for r in runs for p in r]}
                            for p in b if p not in pole]
                if len(runs) > 1 or (runs and len(runs[0]) < len(pole)):
                    cut.append({'subspace': list(pole),
                                'runs': [list(r) for r in runs],
                                'between': [p for p in range(pole[0], pole[-1])
                                            if p not in pole]})
                kept += runs
            # the window's groups alone are coupled (docstring), drawn without
            # the orbitals absorbing added and cut to the members a group kept
            added = set(int(p) for p in self.chain.resolved.absorbed_added)
            own = [p for p in key if p not in added]
            window = [set(w) for side in (
                [p for p in own if p < self.chain.nocc],
                [p for p in own if p >= self.chain.nocc])
                for w in window_blocks(eps, side, QP_HAMILTONIAN_WINDOW)]
            coupled = [r for b in kept for w in window
                       for r in contiguous_runs(tuple(p for p in b if p in w))
                       if len(r) > 1]
            # a switched pair absorbed at a tie is coupled as the pair alone,
            # on its group poles, whatever the window: which of the two
            # carries which slot then changes nothing
            # (`FrozenConventions._matched`). Never the orbitals between the
            # two, never joined with a group of the window: in mode A a pair
            # one of whose orbitals the window couples here stays apart,
            # flagged; mode B solves no group of the window, so the pair is
            # solved alone beside it (`_solved_tied`). Pairs that share an
            # orbital are one group (`tied_groups`): an orbital in two groups
            # would carry two Hamiltonians
            windowed = {p for b in coupled for p in b}
            tied, apart = [], []
            for t in self.chain.resolved.tied:
                pair = tuple(sorted(int(p) for p in t))
                if not all(p in set(key) and routes.get(p) == 'sop'
                           for p in pair):
                    continue
                (apart if self.chain.qp_groups and windowed & set(pair)
                 else tied).append(pair)
            if apart:
                flag('qp_switched_pair_grouped_unavailable',
                     f'quasiparticle Hamiltonian: the tied pairs {apart} '
                     f'have an orbital in a group of the window here, which '
                     f'a tied pair never joins; an orbital in no group keeps '
                     f'its own diagonal root',
                     RuntimeWarning, stacklevel=3)
            solved, solved_record = self._solved_tied(tied, eps)
            group_of = {p: g for g in (tied_groups(tied) if solved is None
                                       else solved) for p in g}
            # each solved pair as its group, once; a pair kept apart stays
            # as it is, also where one of its orbitals is in a solved group
            coupled = list(coupled) + list(dict.fromkeys(
                group_of[t[0]] if set(t) <= set(group_of.get(t[0], ())) else t
                for t in tied))
            if solved is not None:
                # mode B: where the solved groups sit among the coupled ones
                solved_record['solved_at'] = [coupled.index(g)
                                              for g in solved]
            if dropped:
                flag('qp_subspace_dropped',
                    f'quasiparticle Hamiltonian: orbitals '
                    f'{[d["orbital"] for d in dropped]} leave their '
                    f'subspaces {[d["subspace"] for d in dropped]} at this '
                    f'geometry ({[d["reason"] for d in dropped]}; routes '
                    f'{[d["route"] for d in dropped]})',
                    RuntimeWarning, stacklevel=3)
            self.chain.conventions.freeze_subspaces(self.chain.resolved, key, tuple(kept), {
                'rule': 'complete linkage: every orbital of a group within '
                        'the window of the group\'s lowest; a group is a '
                        'contiguous energy window, cut where an orbital '
                        'between its members is not solved in it',
                'window_Ha': float(QP_HAMILTONIAN_WINDOW),
                'sizes': [len(b) for b in kept],
                'spans_Ha': [float(max(eps[p] for p in b) - min(eps[p] for p in b))
                             for b in kept],
                'subspaces': [list(b) for b in kept],
                'coupled': [list(b) for b in coupled],
                'diagonal': sorted(p for b in kept for p in b
                                   if not any(p in c for c in coupled)),
                'carried': [list(b) for b in self.chain.resolved.carried_subspaces],
                'dropped': dropped, 'cut': cut, **solved_record},
                coupled=tuple(coupled))
        return self.chain.resolved.qp_subspaces[1]

    def solves_groups(self):
        """Whether the forward solves groups of the quasiparticle Hamiltonian
        (`grouped_hamiltonian`): every coupled group of the window in the
        retired mode A (`qp_groups`); in mode B the switched pairs a walk
        absorbed at a tie (`tied`) alone, under the Kohn-Sham pair rule
        (`qp_ks_block`), whose range decides which of them are solved
        (`_solved_tied`)."""
        if (getattr(self.chain, 'sigma_source', None) is not None
                and self.chain.resolved.tied):
            flag('qp_tied_pair_diagonal',
                 f'tied pairs {sorted(tuple(t) for t in self.chain.resolved.tied)}'
                 f' keep their own roots on {self.chain.sigma_source.name}, which '
                 f'solves no group', RuntimeWarning, stacklevel=2)
            return False
        if self.chain.qp_groups:
            return True
        return bool(self.chain.qp_hamiltonian
                    and self.chain.qp_ks_block is not None
                    and self.chain.resolved.tied)

    def _tied_pairs(self, key, routes=None):
        """The tied pairs (`tied`) whose two orbitals are both in the set
        `key` (and on the pole model, where `routes` is given), sorted."""
        inside = set(key)
        return [tuple(sorted(int(p) for p in t))
                for t in self.chain.resolved.tied
                if all(int(p) in inside and (routes is None
                                             or routes.get(int(p)) == 'sop')
                       for p in t)]

    def _solved_tied(self, tied, eps):
        """Mode B's solved groups out of the tied pairs `tied` (index pairs
        coupled at this freeze): each whose Kohn-Sham gap at the reference
        lies below Delta2 of the Kohn-Sham pair rule (`QPNumerics.ks_block`),
        solved to self-consistency on its common poles
        (`grouped_hamiltonian`), so its two roots do not depend on how the
        two orbitals rotate into each other, nor do the couplings where the
        pair rule takes the two at full weight (below its Delta1); such pairs
        that share an orbital are one group (`tied_groups`), so no orbital is
        in two; the rest keep their own roots, matched by their span, and are
        flagged. None in the retired mode A, which solves every coupled group.
        Returns (solved, record entries).

        MODE B IS NOT INVARIANT INSIDE A KOHN-SHAM PAIR OF TWO CHARACTERS.
        Each member keeps its own root on its own frozen poles, and the
        switch reads their mean; where two orbitals whose quasiparticle
        corrections differ cross in the mean field, the surface follows their
        mixing angle, which turns over within the width of the crossing.
        Acetylene 1Delta_u, aug-cc-pVTZ, BHandHLYP, A_sw, near its bent S1
        minimum: virtuals 9 and 10 are 8.6e-6 Ha apart in the mean field and
        0.97 / 1.79 eV as quasiparticles; at one geometry the excitation
        energy moves by -4.4e-5 sin^2(2 phi) Ha as the pair is turned by phi,
        a curvature of -8e3 Ha/bohr^2 along C-C, where a walk stalls. The
        pair rule's range is where mode B takes two orbitals as one
        near-degenerate pair for that reason. The window's groups stay
        unsolved, as in mode B everywhere. Without a tie, nothing to record:
        mode B then calls no group solve (`solves_groups`)."""
        if not self.chain.resolved.tied or self.chain.qp_groups:
            return None, {}
        if not (self.chain.qp_hamiltonian
                and self.chain.qp_ks_block is not None):
            return (), {}
        d2 = float(self.chain.qp_ks_block[1])
        gaps = {pq: abs(float(eps[pq[1]]) - float(eps[pq[0]])) for pq in tied}
        solved = tuple(tied_groups([pq for pq in tied if gaps[pq] < d2]))
        # a wider pair whose two orbitals a chain of closer ones joins is
        # solved with them
        apart = sorted(pq for pq in tied
                       if not any(set(pq) <= set(g) for g in solved))
        if apart:
            lie = [round(gaps[pq], 6) for pq in apart]
            flag('qp_switched_pair_grouped_unavailable',
                 f'quasiparticle Hamiltonian (mode B): the tied pairs '
                 f'{apart} lie {lie} Ha apart in the mean field, not below '
                 f'Delta2 = {d2} Ha of the Kohn-Sham pair rule '
                 f'(qp.ks_block); none joins two orbitals into a group, and '
                 f'an orbital in no other group keeps its own diagonal root',
                 RuntimeWarning, stacklevel=4)
        return solved, {
            'solved': [list(g) for g in solved],
            'ks_gap_max_Ha': d2,
            'ks_gaps_Ha': {f'{p}-{q}': g for (p, q), g in sorted(gaps.items())}}

    def solved_groups(self):
        """The coupled groups the forward solves (`grouped_hamiltonian`), as
        indices here: in mode B the tied groups the freeze chose
        (`_solved_tied`, the record's 'solved_at'), every one in the retired
        mode A. Refused, as conventions restored from a record can be: two
        groups that share an orbital, and mode B's tied pairs without the
        list of the groups solved for them."""
        coupled = self.chain.resolved.qp_coupled or ()
        record = getattr(self.chain.conventions, 'qp_subspace_record', None) or {}
        again = ('Start again from the stored geometry on a new surface '
                 '(--restart-from), in a new store: the old one belongs to '
                 'the old surface')
        if self.chain.qp_groups:
            solved = tuple(coupled)
            again += ('. The new surface is one of mode B, another scheme: '
                      'its energies do not compare with those stored here, '
                      'which are of the retired mode A')
        elif 'solved_at' not in record:
            pairs = sorted(tuple(int(p) for p in t)
                           for t in self.chain.resolved.tied or ())
            raise ValueError(
                f'the stored conventions hold the tied pairs {pairs} but not '
                f'which groups were solved for them (an older version wrote '
                f'them), so the surface they belong to cannot be continued. '
                f'{again}')
        else:
            solved = tuple(coupled[i] for i in record['solved_at'])
        members = [p for g in solved for p in g]
        if len(set(members)) < len(members):
            raise ValueError(
                f'the stored conventions solve the groups '
                f'{[list(g) for g in solved]}, which share an orbital, so it '
                f'is counted twice; tied pairs that share one are solved as '
                f'one group now. {again}')
        return solved

    def _coupled_candidates(self, key, eps):
        """Every group `_frozen_qp_subspaces` can couple at the freeze, before
        the routes are known: each subspace (`_window_subspaces`) cut to the
        window's groups of the explicit set without the orbitals absorbing
        added, in contiguous runs, and the tied pairs of the set. The coupled
        groups are these with the members off the pole model dropped, so
        each of their pairs is a pair of one of these."""
        added = set(int(p) for p in self.chain.resolved.absorbed_added)
        own = [p for p in key if p not in added]
        window = [set(w) for side in (
            [p for p in own if p < self.chain.nocc],
            [p for p in own if p >= self.chain.nocc])
            for w in window_blocks(eps, side, QP_HAMILTONIAN_WINDOW)]
        out = [r for b in self._window_subspaces(key, eps) for w in window
               for r in contiguous_runs(tuple(p for p in b if p in w))
               if len(r) > 1]
        inside = set(key)
        out += tied_groups([tuple(sorted(int(p) for p in t))
                            for t in self.chain.resolved.tied
                            if all(int(p) in inside for p in t)])
        return out

    def _window_subspaces(self, key, eps):
        """The subspaces of two or more of the set `key` before any member
        leaves for another route: complete linkage within
        QP_HAMILTONIAN_WINDOW on each side of the gap (`window_blocks`),
        joined with the carried subspaces, each cut into its contiguous runs
        (an orbital outside the set between two members cuts the group)."""
        groups = []
        for side in ([p for p in key if p < self.chain.nocc],
                     [p for p in key if p >= self.chain.nocc]):
            groups += window_blocks(eps, side, QP_HAMILTONIAN_WINDOW)
        return [r for b in merged_blocks(
            key, groups, self.chain.resolved.carried_subspaces)
            for r in contiguous_runs(b) if len(r) > 1]

    def _forward_pairs(self, eps, states):
        """(i, j) positions into `states` of every pair the quasiparticle
        Hamiltonian can ask for at this forward, in its own orientation, so
        the set solve's frequency pass takes their contractions on the same
        solves (`qp_set_gradient`'s wc_pairs): the pairs of the groups it
        couples (`qp_coupled`, `grouped_hamiltonian`'s), or before the freeze
        of every group it can couple (`_coupled_candidates`). Members that
        leave a group keep the order of the rest, so every pair
        `grouped_hamiltonian` forms is one of these. A subspace's other pairs
        -- a matching unit absorbed at a refreeze joins a whole band into one
        subspace, of which the window couples a few groups -- are read by
        nothing; a pair another reader asks for (a switched pair) and the
        tape lacks is taken by `pair_contractions` on the same solve, the
        same bits. None without a quasiparticle Hamiltonian, or for a solve
        of part of the set. With an off-diagonal window, every pair of the
        frozen subspaces, as the window's members are drawn from them. With
        the switch, the switched pairs the last forward read and that are
        still in the set, as many as fit (`_switch_candidates`)."""
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        offdiagonal = self.chain.qp_offdiagonal is not None
        if ((not self.chain.qp_hamiltonian and not offdiagonal)
                or tuple(int(p) for p in states) != key):
            return ()
        pos = {p: i for i, p in enumerate(
            key + self.passive_orbitals(eps, states))}
        out = []
        if not self.chain.qp_groups and self.solves_groups():
            # mode B: the tied groups alone (`_solved_tied`)
            frozen = self.chain.resolved.qp_subspaces
            pairs = (self.solved_groups()
                     if frozen is not None and frozen[0] == key
                     else tied_groups(self._tied_pairs(key)))
            out = [(pos[p], pos[q]) for b in pairs
                   for a, p in enumerate(b) for q in b[a + 1:]]
        if self.chain.qp_groups:
            frozen = self.chain.resolved.qp_subspaces
            settled = frozen is not None and frozen[0] == key
            if offdiagonal:
                subspaces = (frozen[1] if settled
                             else self._window_subspaces(key, eps))
            else:
                subspaces = (self.chain.resolved.qp_coupled if settled
                             else self._coupled_candidates(key, eps))
            out = [(pos[p], pos[q]) for b in subspaces
                   for a, p in enumerate(b) for q in b[a + 1:]]
        if offdiagonal:
            # every pair on one side of the window's orbitals and the groups'
            # members: the window's cross pairs are among them
            window = self._window_orbitals(eps)
            grouped = {p for i, j in out for p in (key[i], key[j])}
            held = set(out)
            members = sorted(set(window) | grouped)
            out += [(pos[a], pos[b]) for i, a in enumerate(members)
                    for b in members[i + 1:]
                    if (a < self.chain.nocc) == (b < self.chain.nocc)
                    and (pos[a], pos[b]) not in held]
        if self.chain.qp_hamiltonian and self.chain.qp_switch is not None:
            held = set(out)
            out += [ij for ij in self._switch_candidates(key, pos, len(eps))
                    if ij not in held]
        return out

    def _switch_candidates(self, key, pos, norb):
        """(i, j) positions of the switched pairs the last forward of this
        set read (`switched_hamiltonian`), both orbitals still in `key`, in
        orbital order, as many as fit in QP_SWITCH_FORWARD_MEMORY_FRACTION
        of what is left of the rank's budget (the least any rank has left;
        all of them off a budget). Decided once a forward and held for its
        repeats, so every solve of the forward takes the same pairs and a
        repeat reads the tape. () before any switch was read, or after taken
        pairs came to more than QP_SWITCH_FORWARD_EXCESS times the pairs
        read."""
        held = self.__dict__.get('_switch_taken')
        if held is not None and held[0] == key:
            return held[1]
        read = self.__dict__.get('_switch_read') or ()
        inside = set(key)
        want = [(pos[a], pos[b]) for a, b in read
                if a in inside and b in inside]
        if gram_route(want):
            # the switch's second pass makes them by Gram products
            # (`pair_contraction_blocks`): one kernel for every switched pair
            want = []
        if want:
            max_memory = getattr(getattr(self.chain, 'mf0', None),
                                 'max_memory', None)
            if max_memory is None:
                max_memory = allocation_max_memory_mb(default=None)
            if max_memory is not None:
                least = least_left_mb(max_memory, current_comm())
                per = 3 * len(self.chain.conventions.nu) * norb * 8 / 1e6
                room = int(max(0.0, least)
                           * QP_SWITCH_FORWARD_MEMORY_FRACTION // per)
                want = want[:room]
        self._switch_taken = (key, tuple(want))
        return self._switch_taken[1]

    def _window_orbitals(self, eps):
        """The orbitals of the off-diagonal window at this forward: the ones
        frozen with the set once its window is frozen, before that every
        orbital with |eps - mu| < qp.offdiagonal, mu mid-gap."""
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        frozen = self.chain.resolved.qp_offdiagonal
        if frozen is not None and frozen[0] == key:
            return tuple(int(p) for p in frozen[1])
        return window_members(eps, self.chain.nocc, self.chain.qp_offdiagonal)

    def passive_orbitals(self, eps, states):
        """The window's orbitals outside the set, in orbital order: a solve
        of the whole set takes their slices and contractions beside its own
        (`qp_set_gradient`'s passive) and solves no root for them; () without
        a window or for a solve of part of the set."""
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        if (self.chain.qp_offdiagonal is None
                or tuple(int(p) for p in states) != key):
            return ()
        inside = set(key)
        return tuple(p for p in self._window_orbitals(eps) if p not in inside)

    def _frozen_offdiagonal(self, eps, poles_of, tape, pos, energy, grouped):
        """(orbitals, {orbital: poles fitted for the window}) of the
        off-diagonal window, decided at the first forward of the set (the
        reference geometry's) and frozen with it: every orbital with
        |eps - mu| < qp.offdiagonal, mu mid-gap.

        A member the pole model carries (`poles_of`, the set's frozen poles)
        takes its elements on its own poles. Every other one -- a member of
        the set on the residue route or a frozen scissor, and every orbital
        of the window outside the set -- gets poles fitted here to its own
        diagonal contraction wc_pp (`fit_window_poles`, on the tape's
        `wcs`), frozen beside the window and used for its off-diagonal
        elements alone; its diagonal is its root, or outside the set its
        scissored energy. Water aug-cc-pVDZ, LRC-wPBEh, TDA, the set the 14
        orbitals the pole model admits: a 2 Ha window (27 orbitals) moves the
        lowest singlet and triplet by +355 / +485 meV over the diagonal
        roots, against +356 / +474 meV with every orbital on its own root on
        explicit residues, and +297 / +347 meV coupling the 14 alone.

        A lone member whose energy (`energy`, its root or scissored energy;
        `grouped`, the members a group holds instead) lies within eta of a
        pole of its own model has elements that change on the scale of eta
        along a coordinate: a feature of the surface, which the force
        follows. The record keeps each scissored member's distance to its
        nearest pole ('pole_distance_Ha') and the members within eta
        ('within_eta'), flagged once here.

        Fitted poles hold an orbital's elements within QP_OFFDIAGONAL_CUT
        (20 eV) of mid-gap and not beyond it, and the window leaves every
        farther orbital uncoupled: both are warned about once here
        ('qp_offdiagonal_window_cut') and recorded ('cut_Ha', 'left_out',
        'fitted_beyond_cut')."""
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        frozen = self.chain.resolved.qp_offdiagonal
        if frozen is None or frozen[0] != key:
            window = window_members(eps, self.chain.nocc,
                                    self.chain.qp_offdiagonal)
            inside = set(key)
            fitted = [p for p in window if p not in poles_of]
            poles = fit_window_poles(
                [tape.wcs[pos[p]] for p in fitted], fitted,
                self.chain.conventions.nu, eps, self.chain.nocc,
                self.chain.settings.qp)
            eta = float(self.chain.qp_offdiagonal_eta)
            distance = {}
            for p in window:
                if p in grouped:
                    continue
                d = pole_denominators(
                    poles_of[p] if p in poles_of else poles[p], eps,
                    self.chain.nocc)
                distance[p] = float(np.abs(energy(p) - d).min())
            near = [p for p in window if distance.get(p, eta) < eta]
            if near and self.chain.qp_offdiagonal_at == QP_MODE_A_RESUMED:
                flag('qp_offdiagonal_pole_hit',
                    f'off-diagonal window: orbitals {near} lie within eta = '
                    f'{eta:.4g} Ha of a pole of their own model (nearest '
                    f'{[round(distance[p], 6) for p in near]} Ha); their '
                    f'elements change on the scale of eta along a coordinate',
                    RuntimeWarning, stacklevel=4)
            cut = self.window_cut(eps, fitted)
            self.chain.conventions.freeze_offdiagonal(
                self.chain.resolved, key, window, {
                    'rule': '|eps - mu| < window, mu mid-gap, at the '
                            'reference geometry',
                    'window_Ha': float(self.chain.qp_offdiagonal),
                    'eta_Ha': float(self.chain.qp_offdiagonal_eta),
                    'members': list(window),
                    'own_poles': [p for p in window if p in poles_of],
                    'fitted_poles': fitted,
                    'scissored': [p for p in window if p not in inside],
                    'pole_distance_Ha': {p: distance[p] for p in window
                                         if p not in inside and p in distance},
                    'within_eta': near, **cut},
                poles)
        return (self.chain.resolved.qp_offdiagonal[1],
                self.chain.resolved.qp_offdiagonal_poles)

    def window_cut(self, eps, fitted):
        """The window's cut, as recorded: 'cut_Ha' (QP_OFFDIAGONAL_CUT),
        'left_out' (how many orbitals lie at or past the window and stay
        uncoupled) and 'fitted_beyond_cut' (members on fitted poles at or
        past the cut, whose elements those poles miss); warned about
        ('qp_offdiagonal_window_cut') when either is not empty."""
        window = float(self.chain.qp_offdiagonal)
        distance = gap_distance(eps, self.chain.nocc)
        left_out = int((distance >= window).sum())
        beyond = [int(p) for p in fitted
                  if distance[p] >= QP_OFFDIAGONAL_CUT]
        if left_out or beyond:
            past = (f'; {len(beyond)} members past the cut take their '
                    f'elements on fitted poles, which miss them by hundreds '
                    f'of meV: {beyond}' if beyond else '')
            flag('qp_offdiagonal_window_cut',
                 f'off-diagonal window: {window * HARTREE_TO_EV:.4g} eV of '
                 f'mid-gap (the cut is '
                 f'{QP_OFFDIAGONAL_CUT * HARTREE_TO_EV:.4g} eV); {left_out} '
                 f'orbitals past it keep their diagonal energies, uncoupled'
                 f'{past}', RuntimeWarning, stacklevel=5)
        return {'cut_Ha': float(QP_OFFDIAGONAL_CUT), 'left_out': left_out,
                'fitted_beyond_cut': beyond}

    def _flag_far_crossings(self, eps, scissored):
        """Flag two scissored window orbitals on one side of the gap closer
        than the degeneracy tolerance at this forward. They lie in the
        conventions' shared outside block, which is not tracked orbital by
        orbital, so each keeps the poles fitted for the orbital at its index
        at the reference: where two of them cross, the poles pass to the
        other orbital and the elements step (small: about the difference of
        the two orbitals' fits)."""
        tol = float(self.chain.degeneracy_tol)
        nocc = self.chain.nocc
        close = [(p, q) for i, p in enumerate(scissored)
                 for q in scissored[i + 1:]
                 if (p < nocc) == (q < nocc) and abs(eps[p] - eps[q]) < tol]
        if close:
            flag('qp_offdiagonal_far_crossing',
                f'off-diagonal window: scissored orbitals {close} lie within '
                f'{tol:.3g} Ha of each other here; their poles are held by '
                f'index, so where they cross the elements step',
                RuntimeWarning, stacklevel=3)

    def _window_amplitudes(self, units, pairs, at, tape, grid, nocc,
                           partners=None):
        """The units' amplitudes on the cross `pairs` (orbitals; `at` their
        positions into the tape's states), their contractions made block by
        block (`pair_contraction_blocks`) and each block's put into the
        amplitudes at once (`fill_amplitudes`) and dropped: the bits of
        `attach_amplitudes` on every pair's contraction at once."""
        allocate_amplitudes(units, nocc, partners)
        total, done, start = len(pairs), 0, time.perf_counter()
        with progress.stage('qp/pairs', f'{total} pairs') as stage:

            def solved(step, steps):
                # the Gram route's solves: this rank's frequencies times the
                # column blocks, before any block is handed out
                spent = time.perf_counter() - start
                stage.tick(step, f'solves {step}/{steps}, {spent:.0f} s, '
                                 f'about {spent * (steps - step) / step:.0f}'
                                 f' s left')
            for block, wcs in pair_contraction_blocks(tape, grid, at,
                                                      self.chain.settings,
                                                      progress=solved):
                fill_amplitudes(units,
                                {pairs[n]: w for n, w in zip(block, wcs)})
                wcs = None
                done += len(block)
                spent = time.perf_counter() - start
                stage.tick(done, f'{done}/{total} pairs, {spent:.0f} s, '
                                 f'about {spent * (total - done) / done:.0f} s '
                                 f'left')

    def _coupling_point(self, eps):
        """{'mu', 'nocc'} of `WindowCoupling`: where the off-diagonal
        elements take Sigma^c (`QPNumerics.offdiagonal_at`), empty for the
        units' own roots."""
        if self.chain.qp_offdiagonal_at == QP_MODE_A_RESUMED:
            return {}
        rule = self.chain.qp_ks_block
        return {'mu': mid_gap(eps, self.chain.nocc, rule),
                'nocc': self.chain.nocc, 'rule': rule}

    def window_hamiltonian(self, qp_h, mf, eps, ws, route_out, eps_qp,
                           continuum=None):
        """`qp_h` (None, or the groups' `QPHamiltonian`) with the
        off-diagonal window's elements added (`qp_window`): between every two
        units on one side of the gap, a unit being a group with a member in
        the window or a window orbital outside every group,

            H_UV = <U|Sigma_x - v_xc|V> + 1/2 [S_U(H_U)_UV + S_V(H_V)_VU^T]

        (+ <U|Sigma^env|V> in a continuum, added after as on the groups),
        S_U(H_U) = Re sum_x (H_U - d_x + i eta)^-1 A^U_x on the unit's poles
        (`_frozen_offdiagonal`): a group's common ones at its solved H, a
        lone orbital's at its root without the reaction field, or, outside
        the set, at its scissored energy (`eps_qp`, this forward's
        quasiparticle energies before the reaction field outside the set)."""
        nocc = self.chain.nocc
        key = tuple(int(p) for p in self.chain.resolved.qp_set)
        passive = self.passive_orbitals(eps, key)
        pos = {int(p): i for i, p in enumerate(key + passive)}
        own = route_out.get('sop_poles') or {}
        inside = set(key)
        source = getattr(self.chain, 'sigma_source', None)
        if source is not None:
            if qp_h is not None:
                raise ValueError(f'{source.name} solves no group')
            if continuum is not None:
                raise NotImplementedError(
                    solvated_window_refusal(self.chain.settings.qp)
                    or f'{source.name} takes no continuum')
            return self._element_window(mf, eps, ws, route_out, pos, key)
        shift = None if continuum is None else np.asarray(continuum[4], float)

        def energy(p):
            if p in inside:
                return float(ws[pos[p]]) - (0.0 if shift is None
                                            else float(shift[p]))
            return float(eps_qp[p])

        groups = [] if qp_h is None else list(qp_h.groups)
        members, fitted = self._frozen_offdiagonal(
            eps, own, route_out['tape'], pos, energy,
            {int(p) for g in groups for p in g.orbitals})
        poles_of = {p: (own[p] if p in own else fitted[p]) for p in members}
        self._flag_far_crossings(eps, [p for p in members if p not in inside])
        roots = {p: energy(p) for p in members}
        units = build_units(set(members), groups, poles_of, roots, eps, nocc,
                            self.chain.conventions.nu,
                            cols=WindowColumns(len(eps), current_comm()))
        pairs = cross_pairs([u.orbitals for u in units], nocc)
        if not pairs:
            return qp_h
        tape = route_out['tape']
        at = [(pos[a], pos[b]) for a, b in pairs]
        held = tape.pair_wcs or {}
        grid = self.chain.conventions.gw_grid
        blocks = pair_blocks(at, pair_contraction_block_gb(
            grid, tape.Bps.shape[1]), layout_tile_gb(self.chain.settings))
        require_working_set_fits(
            'off-diagonal window',
            window_working_set_gb(
                units, pairs,
                max((sum(1 for n in b if at[n] not in held) for b in blocks),
                    default=0),
                grid, tape.Bps.shape[1], nocc)
            | gram_working_set_gb(at, held, grid, tape.Bps.shape[1],
                                  current_comm()),
            {'members': len(members), 'units': len(units),
             'pairs': len(pairs), 'blocks': len(blocks)},
            getattr(getattr(self.chain, 'mf0', None), 'max_memory', None),
            current_comm())
        self._window_amplitudes(units, pairs, at, tape, grid, nocc)
        coupling = WindowCoupling(
            tuple(members), units, [(pos[a], pos[b], a, b) for a, b in pairs],
            float(self.chain.qp_offdiagonal_eta), **self._coupling_point(eps))
        orbitals = sorted(p for u in units for p in u.orbitals)
        static = np.zeros((len(eps), len(eps)))
        if self.chain.is_ks:
            static[np.ix_(orbitals, orbitals)] = qp_xc_correction_matrix(
                mf, orbitals)
        h = (np.zeros((len(eps), len(eps))) if qp_h is None
             else np.array(qp_h.h, float))
        for (a, b), v in coupling.elements(static).items():
            h[a, b] = h[b, a] = v
        if continuum is not None:
            x_mo, d, d_bare, screening, _ = continuum
            env = offdiagonal_reaction_field(
                screening, [pair_densities(x_mo, f, pairs)
                            for f in (d, d_bare)], pairs, nocc)
            for (a, b), e in zip(pairs, env):
                h[a, b] += e
                h[b, a] += e
        block = self.ks_block(
            h, coupling, eps, {p: energy(p) for p in members if p in inside},
            {(a, b): float(h[a, b]) for a, b in pairs}, tape, groups=groups)
        return QPHamiltonian(h, ([] if qp_h is None else list(qp_h.pairs))
                             + coupling.pairs, groups, window=coupling,
                             ks_block=block)

    def _element_window(self, mf, eps, ws, route_out, pos, key):
        """`window_hamiltonian` on a self-energy of its own (`sigma_source`):
        the elements at mid-gap are its tape's, for every orbital alike, so no
        poles are fitted. The members are frozen as there, |eps - mu| <
        qp.offdiagonal at the reference; of an every-orbital set, every
        orbital that takes couplings (`uncoupled`), with no cut, as on the
        dense quasi-boson surfaces."""
        c, nocc = self.chain.conventions, self.chain.nocc
        frozen = self.chain.resolved.qp_offdiagonal
        if frozen is None or frozen[0] != key:
            apart = self.uncoupled()
            members = ([p for p in key if p not in apart] if c.qp_every else
                       list(window_members(eps, nocc,
                                           self.chain.qp_offdiagonal)))
            c.freeze_offdiagonal(self.chain.resolved, key, members, {
                'rule': ('every orbital of reference pole strength in '
                         f'(0, {self.z_max():g}]'
                         if c.qp_every else '|eps - mu| < window, mu mid-gap, '
                                            'at the reference geometry'),
                'window_Ha': (None if c.qp_every
                              else float(self.chain.qp_offdiagonal)),
                'members': members,
                'scissored': [p for p in members if p not in set(key)],
                'left_out': len(eps) - len(members)}, {})
        members = sorted(self.chain.resolved.qp_offdiagonal[1])
        pairs = cross_pairs([(p,) for p in members], nocc)
        if not pairs:
            return None
        tape = route_out['tape']
        coupling = ElementCoupling.build(
            members, [(pos[a], pos[b], a, b) for a, b in pairs], tape)
        static = np.zeros((len(eps), len(eps)))
        if self.chain.is_ks:
            static[np.ix_(members, members)] = qp_xc_correction_matrix(
                mf, members)
        full = coupling.elements(static)
        h = np.zeros((len(eps), len(eps)))
        for (a, b), v in full.items():
            h[a, b] = h[b, a] = v
        routes, inside = self._routes_taken(route_out), set(key)
        block = self.ks_block(
            h, coupling, eps,
            {p: float(ws[pos[p]]) for p in members if p in inside
             and routes.get(p) not in ('shift', 'scissor')}, full, tape)
        return QPHamiltonian(h, coupling.pairs, [], window=coupling,
                             ks_block=block)

    def switched_hamiltonian(self, qp_h, mf, eps, ws, route_out,
                             continuum=None):
        """`qp_h` (None, or the groups' `QPHamiltonian`) with the switched
        pairs' elements added (`qp_switch`): between every two units on one
        side of the gap with s > 0,

            H_ab = s_UV (H0_ab [+ <a|Sigma^env|b>]),

        a unit being a set member on the pole model: one in no group at its
        root, one of a coupled group of this forward at its diagonal element
        of the group's H, with no link inside the group (in the retired mode
        A, which has no pair rule, the group is one unit). H0 is the
        off-diagonal window's element (`window_hamiltonian`) on the units'
        poles at their roots and solved H. A set member on the inside scissor
        has no Sigma_pq: it is a unit for the chains, and two of them blend
        their frozen shifts (`ScissorBlend`) and take s times the static part
        of their block between them (`_blend_elements`). The units chained by
        every pair with s > 0 are held for the frozen conventions' matching
        (`FrozenConventions.hold_switched`). Where no two units are closer
        than Delta2 this is `qp_h` itself."""
        nocc = self.chain.nocc
        d1, d2 = self.chain.qp_switch
        routes = self._routes_taken(route_out)
        poles_of = route_out.get('sop_poles') or {}
        key = [int(p) for p in self.chain.resolved.qp_set]
        pos = {p: i for i, p in enumerate(key)}
        groups = [] if qp_h is None else list(qp_h.groups)
        grouped = {int(p) for g in groups for p in g.orbitals}
        apart = self.uncoupled()
        lone = [p for p in key if p not in grouped and p not in apart
                and (routes.get(p) == 'shift' or routes.get(p) == 'sop'
                     and poles_of.get(p) is not None)]
        units, vectors = [], []
        # the retired mode A has no pair rule: its groups are units whole
        rule = (None if self.chain.qp_offdiagonal_at == QP_MODE_A_RESUMED
                else self.chain.qp_ks_block)
        whole = {}
        for g in groups:
            orbitals = tuple(int(p) for p in g.orbitals)
            whole.update(dict.fromkeys(orbitals, orbitals))
            h_g = np.asarray(g.hamiltonian, float)
            if rule is None:
                e, u = np.linalg.eigh(h_g)
                units.append((orbitals, e))
                vectors.append(u)
                continue
            for p, e in zip(orbitals, np.diag(h_g)):
                units.append(((p,), np.array([float(e)])))
                vectors.append(np.ones((1, 1)))
        first = len(units)
        for p in lone:
            units.append(((p,), np.array([float(ws[pos[p]])])))
            vectors.append(np.ones((1, 1)))
        # set members on the inside scissor: chained for identity, their
        # frozen shifts blended inside a chain and two of them coupled by
        # their static block alone (no Sigma_pq)
        scissor = [p for p in key if p not in grouped
                   and routes.get(p) == 'scissor']
        for p in scissor:
            units.append(((p,), np.array([float(ws[pos[p]])])))
            vectors.append(np.ones((1, 1)))
        coupled_units = len(units) - len(scissor)
        energies = lockstep(np.concatenate([e for _, e in units])
                            if units else np.zeros(0))
        at, units = 0, list(units)
        for k, (orbitals, e) in enumerate(units):
            units[k] = (orbitals, energies[at:at + len(e)])
            at += len(e)
        # a Kohn-Sham near-degenerate set of members shows the switch one
        # energy, so its couplings rotate with it (`KSEnergyBlend`)
        rooted = (([] if rule is None else list(whole))
                  + [p for p in lone if routes.get(p) != 'shift'])
        energy_blend = ks_energy_blend(rooted, eps, nocc, rule)
        unit_roots = None
        if energy_blend is not None:
            unit_roots = {units[k][0][0]: float(units[k][1][0])
                          for k in range(first + len(lone))}
            tilde = energy_blend.apply(unit_roots)
            for k in range(first + len(lone)):
                p = units[k][0][0]
                if p in tilde:
                    units[k] = ((p,), np.array([tilde[p]]))
        every = [l for l in unit_links(units, nocc, d1, d2)
                 if units[l[1]][0][0] not in whole.get(units[l[0]][0][0], ())]
        inside_groups = [(i, j) for i, (a, _) in enumerate(units[:first])
                         for j, (b, _) in enumerate(units[:i])
                         if b[0] in whole[a[0]]]
        self.chain.conventions.hold_switched(
            self.chain.resolved, chained(units, every + inside_groups))
        links = [l for l in every if l[1] < coupled_units]
        blend_links = [l for l in every if l[0] >= coupled_units]
        blend = scissor_blend(units, blend_links,
                              self.chain.resolved.scissor_map)
        self.chain.qp_switch_links = [
            {'units': [list(units[i][0]), list(units[j][0])], 's': float(s)}
            for i, j, s, _, _ in links]
        self.chain.qp_switch_blends = blend.record()
        # a blended pair's static block: s <p|Sigma_x - v_xc|q> (+ the
        # reaction field's) beside the diagonals each member carries, so at
        # s = 1 the pair is one block, invariant to how p and q rotate into
        # each other where they cross (`qp_switch`)
        blend_full = self._blend_elements(mf, units, blend_links, continuum)
        blend_pairs = [(pos[a], pos[b], a, b) for a, b in sorted(blend_full)]
        if not links:
            self._note_switch_read(key, [], [], {})
            if not blend.delta:
                return qp_h
            base = (QPHamiltonian(np.zeros((len(eps), len(eps))), [], [])
                    if qp_h is None else qp_h)
            switched = SwitchedCoupling(units, vectors, blend_links,
                                        blend_full, blend,
                                        tuple(sorted(blend_full)),
                                        energy_blend, unit_roots)
            h = np.array(base.h, float)
            for (a, b), s_ab in switched.scale().items():
                h[a, b] = h[b, a] = s_ab * blend_full[(a, b)]
            return QPHamiltonian(h, list(base.pairs) + blend_pairs,
                                 list(base.groups), window=base.window,
                                 switch=switched)
        shift = None if continuum is None else np.asarray(continuum[4], float)
        roots = {p: float(ws[pos[p]]) - (0.0 if shift is None
                                         else float(shift[p]))
                 for p in lone}
        # a group's elements are read whole, on its common poles
        taken = [whole.get(o[0], o) for o, _ in units]
        linked = sorted({k for i, j, *_ in links for k in (i, j)})
        members = {p for k in linked for p in taken[k]}
        partners = {}
        for i, j, *_ in links:
            for a, b in ((i, j), (j, i)):
                partners.setdefault(taken[a], set()).update(taken[b])
        pairs = sorted({(min(a, b), max(a, b)) for i, j, *_ in links
                        for a in taken[i] for b in taken[j]})
        tape = route_out['tape']
        at = [(pos[a], pos[b]) for a, b in pairs]
        if getattr(self.chain, 'sigma_source', None) is not None:
            if groups:
                raise ValueError(f'{self.chain.sigma_source.name} solves no '
                                 f'group')
            coupling = ElementCoupling.build(
                members, [(pos[a], pos[b], a, b) for a, b in pairs], tape)
        else:
            w_units = build_units(members, groups, poles_of, roots, eps, nocc,
                                  self.chain.conventions.nu,
                                  cols=WindowColumns(len(eps), current_comm()))
            held = tape.pair_wcs or {}
            self._note_switch_read(key, pairs, at, held)
            grid = self.chain.conventions.gw_grid
            blocks = pair_blocks(at, pair_contraction_block_gb(
                grid, tape.Bps.shape[1]), layout_tile_gb(self.chain.settings))
            require_working_set_fits(
                'switched pairs',
                window_working_set_gb(
                    w_units, pairs,
                    max((sum(1 for n in b if at[n] not in held) for b in blocks),
                        default=0),
                    grid, tape.Bps.shape[1], nocc, partners=partners)
                | gram_working_set_gb(at, held, grid, tape.Bps.shape[1],
                                      current_comm()),
                {'members': len(members), 'units': len(w_units),
                 'pairs': len(pairs), 'blocks': len(blocks)},
                getattr(getattr(self.chain, 'mf0', None), 'max_memory', None),
                current_comm())
            self._window_amplitudes(w_units, pairs, at, tape, grid, nocc,
                                    partners=partners)
            coupling = WindowCoupling(
                tuple(sorted(members)), w_units,
                [(pos[a], pos[b], a, b) for a, b in pairs],
                float(self.chain.qp_offdiagonal_eta), **self._coupling_point(eps))
        orbitals = sorted(members)
        static = np.zeros((len(eps), len(eps)))
        if self.chain.is_ks:
            static[np.ix_(orbitals, orbitals)] = qp_xc_correction_matrix(
                mf, orbitals)
        full = coupling.elements(static)
        if continuum is not None:
            x_mo, d, d_bare, screening, _ = continuum
            env = offdiagonal_reaction_field(
                screening, [pair_densities(x_mo, f, pairs)
                            for f in (d, d_bare)], pairs, nocc)
            for ab, e in zip(pairs, env):
                full[ab] += e
        full.update(blend_full)
        switched = SwitchedCoupling(units, vectors, links + blend_links, full,
                                    blend, tuple(sorted(blend_full)),
                                    energy_blend, unit_roots)
        h = (np.zeros((len(eps), len(eps))) if qp_h is None
             else np.array(qp_h.h, float))
        for (a, b), s_ab in switched.scale().items():
            h[a, b] = h[b, a] = s_ab * full[(a, b)]
        # the switches with their slopes, for the Kohn-Sham pairs' blend
        scale = {}
        for i, j, s_ij, gi, gj in ([] if rule is None else links):
            (p,), (q,) = units[i][0], units[j][0]
            gi, gj = float(gi[0]), float(gj[0])
            scale[(min(p, q), max(p, q))] = (
                float(s_ij), *((gi, gj) if p < q else (gj, gi)))
        # an orbital on its own shift has no root for the pair rule
        roots = {p: w for p, w in roots.items() if routes.get(p) != 'shift'}
        block = self.ks_block(h, coupling, eps, roots, full, tape, scale,
                              groups=groups)
        return QPHamiltonian(h, ([] if qp_h is None else list(qp_h.pairs))
                             + coupling.pairs + blend_pairs, groups,
                             window=coupling, switch=switched,
                             ks_block=block)

    def ks_block(self, h, coupling, eps, roots, full, tape, scale=None,
                 groups=()):
        """The Kohn-Sham near-degenerate pairs of mode B (`qp_ks_block`),
        their corrections added into h in place, or None: every cross pair
        of `coupling` between two set members in different units (a lone one
        with its root in roots {orbital: root without the reaction field}, or
        a member of one of the solved `groups`, which joins the block whole)
        whose Kohn-Sham gap is below the
        rule's Delta2 (`QPNumerics.ks_block`). full {(a, b): the mode B
        element, unscaled}; scale {(p, q): (s, ds/dw_p, ds/dw_q)} of the
        switched pairs, None in the window (s = 1). Recorded each forward
        (`qp_ks_block_pairs`)."""
        rule = self.chain.qp_ks_block
        if rule is None or coupling.mu is None:
            self.chain.qp_ks_block_pairs = None
            return None
        start = time.perf_counter()
        block = self._ks_block(rule, h, coupling, eps, roots, full, tape,
                               scale, groups)
        # the rule's forward seconds, summed over the forwards
        self.chain.qp_ks_block_seconds = (
            getattr(self.chain, 'qp_ks_block_seconds', 0.0)
            + time.perf_counter() - start)
        return block

    def _ks_block(self, rule, h, coupling, eps, roots, full, tape, scale,
                  groups=()):
        d1, d2 = rule
        nocc, nu = self.chain.nocc, self.chain.conventions.nu
        key = [int(p) for p in self.chain.resolved.qp_set]
        pos = {p: i for i, p in enumerate(key)}
        lone = {u.orbitals[0]: u for u in coupling.units
                if u.group is None and len(u.orbitals) == 1}
        grouped = {int(x): (u, i) for u in coupling.units
                   if u.group is not None for i, x in enumerate(u.orbitals)}
        states = [int(x) for x in np.asarray(tape.states)]
        elements = getattr(self.chain, 'sigma_source', None) is not None
        pairs = (element_ks_pairs(rule, coupling, eps, roots, full, pos,
                                  scale) if elements else [])
        for _, _, a, b in (() if elements else coupling.pairs):
            p, q = min(a, b), max(a, b)
            if not all(x in grouped or x in roots and x in lone and x in pos
                       and x in states for x in (p, q)):
                continue
            gap = float(eps[q] - eps[p])
            b_w, db = ks_gap_weight(gap, d1, d2)
            if b_w <= 0.0:
                continue
            if scale is None:
                s, dsdw, switched = 1.0, (0.0, 0.0), False
            elif (p, q) in scale:
                s, gp, gq = scale[(p, q)]
                dsdw, switched = (gp, gq), True
            else:
                continue
            if p in grouped or q in grouped:
                pairs.append(self._ks_group_pair(
                    p, q, lone, grouped, groups, pos, roots, eps, tape, states,
                    s, dsdw, b_w, db, gap, float(full[(p, q)]),
                    float(coupling.mu), switched))
                continue
            if q not in lone[p].partners or p not in lone[q].partners:
                continue
            off = OffModel([(lone[p], 0, lone[p].partners.index(q)),
                            (lone[q], 0, lone[q].partners.index(p))])
            diag = tuple(DiagonalModel.build(
                lone[x].support, tape.wcs[states.index(x)], nu, eps, nocc)
                for x in (p, q))
            pr = KSBlockPair(p, q, pos[p], pos[q],
                             np.array([roots[p], roots[q]], float), s, dsdw,
                             b_w, db, gap, float(full[(p, q)]),
                             float(coupling.mu), diag, off, switched)
            pr.forward()
            pairs.append(pr)
        self.chain.qp_ks_block_pairs = [pr.record() for pr in pairs]
        self.chain.qp_ks_block_clusters = []
        if not pairs:
            return None
        block = KSBlock(pairs, nocc, len(eps),
                        frontier=mid_gap_weights(eps, nocc, rule))
        block.apply(h)
        # pairs chaining three or more orbitals, taken as one block
        self.chain.qp_ks_block_clusters = [c.record() for c in block.clusters]
        if getattr(self.chain, 'qp_continued', None) is not None:
            flag_weak_poles(block_reads(block))
        return block

    def _ks_group_pair(self, p, q, lone, grouped, groups, pos, roots, eps,
                       tape, states, s, dsdw, b, db, gap, full, mu, switched):
        """The `KSGroupPair` of p < q, one or both of them a member of a
        solved group."""
        nocc, nu = self.chain.nocc, self.chain.conventions.nu
        sides, diag, e, held = [], [], [], []
        for x, partner in ((p, q), (q, p)):
            unit, i = grouped.get(x, (lone.get(x), 0))
            sides.append((unit, i, unit.partners.index(partner)))
            if x in grouped:
                group = groups[unit.group]
                held.append((unit.group, group))
                diag.append(GroupElement(group, unit.group, i, i))
                e.append(float(group.h[i, i]))
            else:
                held.append(None)
                diag.append(DiagonalModel.build(
                    unit.support, tape.wcs[states.index(x)], nu, eps, nocc))
                e.append(roots[x])
        pair = KSGroupPair(p, q, pos[p], pos[q], np.array(e, float), s, dsdw,
                           b, db, gap, full, mu, tuple(diag), OffModel(sides),
                           switched, groups=tuple(held))
        pair.forward()
        return pair

    def _note_switch_read(self, key, pairs, at, held):
        """Record the switched pairs this forward reads (orbitals) for the
        next forward's frequency pass (`_switch_candidates`), with one line:
        the pairs read, those the forward took on its solves and how many of
        them were read, the rest on a second pass. Taken pairs more than
        QP_SWITCH_FORWARD_EXCESS times the pairs read stop the next
        forward's taking (the second pass again), said in the line."""
        taken = self.__dict__.get('_switch_taken')
        taken = taken[1] if taken is not None and taken[0] == tuple(key) else ()
        hit = sum(1 for ij in at if ij in held)
        excess = len(taken) > QP_SWITCH_FORWARD_EXCESS * max(len(pairs), 1)
        self._switch_read = () if excess else tuple(pairs)
        self._switch_taken = None
        if not pairs and not taken:
            return
        progress.note(
            f'switched pairs: {len(pairs)} read, {len(taken)} taken on the '
            f"forward's solves ({hit} of them read), {len(pairs) - hit} on a "
            f'second pass'
            + (f'; taken above {QP_SWITCH_FORWARD_EXCESS:g} x read: the next '
               f'forward takes none' if excess else ''))

    def _blend_elements(self, mf, units, blend_links, continuum):
        """{(p, q): <p|Sigma_x - v_xc|q> [+ <p|Sigma^env|q>]}, p < q, of
        the inside-scissor pairs `blend_links` chains: the static part of
        their block, which the diagonal each member carries (eps_p + its
        static term + its blended shift) leaves out. Zero on Hartree-Fock
        in the gas phase."""
        pairs = sorted({(min(units[i][0][0], units[j][0][0]),
                         max(units[i][0][0], units[j][0][0]))
                        for i, j, *_ in blend_links})
        if not pairs:
            return {}
        out = {ab: 0.0 for ab in pairs}
        if self.chain.is_ks:
            orbitals = sorted({p for ab in pairs for p in ab})
            at = {p: k for k, p in enumerate(orbitals)}
            static = qp_xc_correction_matrix(mf, orbitals)
            for a, b in pairs:
                out[(a, b)] = float(static[at[a], at[b]])
        if continuum is not None:
            x_mo, d, d_bare, screening, _ = continuum
            env = offdiagonal_reaction_field(
                screening, [pair_densities(x_mo, f, pairs)
                            for f in (d, d_bare)], pairs, self.chain.nocc)
            for ab, e in zip(pairs, env):
                out[ab] += float(e)
        return out

    def grouped_hamiltonian(self, mf, eps, ws, route_out, continuum=None):
        """The groups' `QPHamiltonian` of this forward, or None where the
        set has no coupled group of two: each frozen coupled group's H solved to
        self-consistency (`subspace_hamiltonian`) on the group's common poles;
        the rest of a group keeps its diagonal roots
        (`_frozen_qp_subspaces`).

        H = e0 + Sigma^c[H] with e0 = diag(eps_p + <p|Sigma_x - v_xc|p>)
        plus the off-diagonal <p|Sigma_x - v_xc|q>, and Sigma^c
        the pole model of every element B_p^T [W - 1] B_q of the group,
        diagonal ones off the quasiparticle tape and off-diagonal ones on the
        same screening (`pair_contractions`). ONE set of poles per group,
        one fit of every member's contraction at the reference geometry
        (`_group_poles`) and frozen with it, makes the amplitudes one linear
        map of the operator;
        with Sigma^c taken at H's own eigenvalues the group's H is the same
        operator whichever way its orbitals rotate into each other. The
        group's Newton starts from its frozen seed, the reference H carried
        into this geometry's orbitals of the group (`group_seed`).
        continuum: (X_mo, D, D_bare, screening, shift) of Eq. (18); None in
        the gas phase. Its block Sigma^env (shift_p on the diagonal,
        `offdiagonal_reaction_field` off it) is added to the solved H whole,
        as on every G0W0 root (`add_reaction_field`); inside e0 the pole
        model would renormalize it. `ws`, the diagonal roots, carry it, so
        the seed takes it off.

        In a continuum the reaction-field part is not an operator: Eq. (18)
        is quartic in the orbital, and its off-diagonal partner is first
        order in a rotation, so there H is invariant to first order only.
        """
        routes = self._routes_taken(route_out)
        self._frozen_qp_subspaces(eps, routes)
        frozen = self.solved_groups()
        self.chain.qp_subspace_drops = {
            'coords': np.array(mf.mol.atom_coords(), float), 'dropped': []}
        if not frozen:
            return None
        pos = {int(p): i for i, p in enumerate(self.chain.resolved.qp_set)}
        # A frozen member off the pole model at this geometry leaves its
        # group here, as at the freeze (`_frozen_qp_subspaces`), and keeps its
        # own diagonal root; the rest keep the group's frozen poles and seed.
        off = {p for b in frozen for p in b if routes.get(p) != 'sop'}
        kept = [(f, tuple(p for p in f if p not in off)) for f in frozen]
        kept = [(f, b) for f, b in kept if len(b) > 1]
        if off:
            self._dropped_here(frozen, kept, off, routes, route_out, pos)
        if not kept:
            return None
        subspaces = [b for _, b in kept]
        pairs = [(pos[p], pos[q], p, q) for b in subspaces
                 for a, p in enumerate(b) for q in b[a + 1:]]
        tape = route_out['tape']
        wc_off = dict(zip([(p, q) for _, _, p, q in pairs], pair_contractions(
            tape, self.chain.conventions.gw_grid, [(i, j) for i, j, _, _ in pairs],
            self.chain.tile_gb)))
        members = sorted({p for b in subspaces for p in b})
        static = np.zeros((len(eps), len(eps)))
        if self.chain.is_ks:
            static[np.ix_(members, members)] = qp_xc_correction_matrix(
                mf, members)
        # Sigma^env over the groups, added to each solved H
        env = np.zeros((len(eps), len(eps)))
        if continuum is not None:
            x_mo, d, d_bare, screening, shift = continuum
            orbitals = [(p, q) for _, _, p, q in pairs]
            offdiagonal = offdiagonal_reaction_field(
                screening, [pair_densities(x_mo, f, orbitals)
                            for f in (d, d_bare)], orbitals, self.chain.nocc)
            for (p, q), e in zip(orbitals, offdiagonal):
                env[p, q] += e
                env[q, p] += e
            env[members, members] = np.asarray(shift, float)[members]
        xc = route_out['xc_correction']
        h = np.zeros((len(eps), len(eps)))
        groups = []
        demoted = {}
        for f, b in kept:
            idx = list(b)
            n = len(idx)
            wc = {(i, i): tape.wcs[pos[p]] for i, p in enumerate(idx)}
            wc.update({(i, j): wc_off[(idx[i], idx[j])]
                       for i in range(n) for j in range(i + 1, n)})
            poles = self._group_poles(b, wc, eps, of=f)
            amp = subspace_residues(wc, poles, self.chain.conventions.nu)
            d_x = pole_denominators(poles, eps, self.chain.nocc).ravel()
            e0 = static[np.ix_(idx, idx)].copy()
            np.fill_diagonal(e0, [float(eps[p]) + static_term(xc, pos[p])
                                  for p in idx])
            env_g = env[np.ix_(idx, idx)]
            fresh = (tuple(f) == tuple(b)
                     and self.chain.resolved.group_seed(f) is None)
            self._group_converged = True
            hg, it = self._group_newton(
                b, e0, amp, d_x,
                [ws[pos[p]] - env_g[i, i] for i, p in enumerate(idx)], of=f)
            z = subspace_pole_strengths(hg, amp, d_x)
            if not all(is_quasiparticle_root(zk) for zk in z):
                # kept as solved, as a diagonal root of Z outside (0, 1] is
                # (the policy: refuse inputs, warn numerics)
                self._log_qp_hamiltonian(
                    'z_outside', b, f, z=[float(v) for v in z], newton_steps=it)
            converged = self._group_converged
            failed = self.failed_group(idx, hg + env_g, converged, it, ws,
                                       pos, eps, z)
            if failed is not None:
                why = failed['why']
                kept = self._failed_group_kept(idx, eps)
                if kept is not None:
                    self._keep_failed_group(b, f, z, why, kept)
                elif fresh:
                    diagonal = np.diag(hg + env_g)
                    demoted.update({p: {
                        'z': float(z[i]), 'root': float(diagonal[i]),
                        'route': 'sop', 'flag': failed['flag'],
                        'reason': f'its quasiparticle-Hamiltonian group '
                                  f'{[int(q) for q in b]} failed where its '
                                  f'seed is frozen: {why}'}
                        for i, p in enumerate(idx)})
                else:
                    self._lose_failed_group(b, f, hg + env_g, z, why,
                                            failed['flag'])
            h[np.ix_(idx, idx)] = hg + env_g
            groups.append(QPGroup(tuple(idx), tuple(pos[p] for p in idx), hg,
                                  amp, d_x, poles, sorted(wc), z, it, env_g))
        if demoted:
            raise QPGroupsDemoted(demoted)
        np.fill_diagonal(h, 0.0)
        # what each group was at the geometry the groups were decided at
        self.chain.conventions.record_groups(self.chain.resolved, [
            {'orbitals': list(g.orbitals), 'n_poles': len(g.poles),
             'z': [float(v) for v in g.z], 'newton_steps': int(g.iterations)}
            for g in groups])
        return QPHamiltonian(h, pairs, groups)

    def _dropped_here(self, frozen, kept, off, routes, route_out, pos):
        """Record, warn about and Z-check the members leaving their frozen
        groups at this forward: those off the pole model and any left alone.
        Each carries its own diagonal root, so the surface is the coupled one
        on one side of the drop and the diagonal one on the other, as at a
        drop at the freeze: a numerical event, warned about and flagged in the
        record (`qp_subspace_drops`, `qp_bookkeeping`'s 'dropped_here'), the
        run carries on (the policy: refuse inputs, warn numerics); a diagonal
        root with Z outside (0, 1] is kept and flagged
        ('z_outside' on its entry) as well."""
        remaining = {p: b for _, b in kept for p in b}
        z_of = route_out.get('z')
        z_of = None if z_of is None else lockstep(np.array(z_of, float))
        dropped = []
        for f in frozen:
            for p in f:
                if p in remaining:
                    continue
                z = None if z_of is None else float(z_of[pos[p]])
                dropped.append({'orbital': int(p), 'subspace': list(f),
                                'route': routes.get(p), 'z': z,
                                'remaining': [int(q) for q in f
                                              if q in remaining]})
        for d in dropped:
            d['z_outside'] = (d['z'] is not None
                              and not is_quasiparticle_root(d['z']))
        bad = [(d['orbital'], d['z']) for d in dropped if d['z_outside']]
        self.chain.qp_subspace_drops['dropped'] = dropped
        flag('qp_subspace_dropped',
            f'quasiparticle Hamiltonian: orbitals '
            f'{[d["orbital"] for d in dropped]} leave their frozen subspaces '
            f'{[d["subspace"] for d in dropped]} at this geometry (routes '
            f'{[d["route"] for d in dropped]}) and carry their own roots'
            + ('' if not bad else
               f'; kept with pole strength outside (0, 1]: {bad}'),
            RuntimeWarning, stacklevel=4)

    def _group_poles(self, group, wc, eps, of=None):
        """The group's common poles: frozen, or fitted here, at the reference
        geometry, the same at every rank: one vector fit of every element of
        the group's contraction together, the same in every basis of its
        orbitals (`group_poles`). One set for the group, so its Sigma^c stays
        one operator; fitted to every element, so each member's self-energy
        keeps the poles it needs. A fit to the trace alone drops them: a
        member's quasiparticle then has no root on the group's poles
        (acetaldehyde [7, 8]: Z 0.045 on the trace's 8 poles) and the group's
        Newton lands on whichever satellite round-off picks. of: the frozen
        group `group` is what remains of here, whose poles it keeps."""
        view = self.chain.resolved
        if of is not None and tuple(of) != tuple(group):
            poles = view.group_poles(of)
            if poles is None:
                raise QuasiparticleRootLost(
                    f'group {list(of)} lost members before its poles were '
                    f'frozen')
            return poles
        poles = view.group_poles(group)
        if poles is not None:
            return poles
        poles = lockstep(group_poles(
            wc, self.chain.conventions.nu, eps, self.chain.nocc,
            numerics=self.chain.settings))
        self.chain.conventions.freeze_group_poles(view, group, poles)
        return poles

    def _group_newton(self, group, e0, amp, d, roots, of=None):
        """(H, Newton steps) of one group from its frozen seed. The first
        solve, at the reference geometry, starts from the members' diagonal
        roots, freezes its H as the seed and is repeated from it, so every
        evaluation there is the same arithmetic. of: the frozen group `group`
        is what remains of here, whose seed's block of `group` it starts
        from."""
        view = self.chain.resolved
        if of is not None and tuple(of) != tuple(group):
            whole = view.group_seed(of)
            if whole is None:
                raise QuasiparticleRootLost(
                    f'group {list(of)} lost members before its seed was '
                    f'frozen')
            order = sorted(of)
            k = [order.index(p) for p in group]
            h, it, ok = _group_solve(e0, amp, d, whole[np.ix_(k, k)])
            if not ok:
                self._unconverged_group(group, of, e0, amp, d, h, it)
            return h, it
        seed = view.group_seed(group)
        fresh = seed is None
        if fresh:
            seed = e0 - np.diag(np.diag(e0)) + np.diag(roots)
        h, it, ok = _group_solve(e0, amp, d, seed)
        if fresh and not ok:
            # the reference H frozen as it ended, so the seed is still the
            # reference geometry's convention
            self._unconverged_group(group, group, e0, amp, d, h, it)
        if fresh:
            self.chain.conventions.freeze_group_seed(view, group, h)
            h, it, ok = _group_solve(e0, amp, d, h)
        if not ok:
            self._unconverged_group(group, group, e0, amp, d, h, it)
        # read by `grouped_hamiltonian` at the geometry the seed is frozen at
        self._group_converged = bool(ok)
        return h, it

    def failed_group(self, idx, h, converged, it, ws, pos, eps, z):
        """{'why', 'flag'} of the group `idx`, solved to `h` (Sigma^env
        included) with pole strengths `z`, where it FAILED, or None:

          - its Newton ended short of self-consistency (`converged` False,
            after the re-solve from the frozen seed where that is frozen), or
            an eigenvalue of h left its side of the gap -- an occupied
            group's above the lowest virtual root of the set outside it (the
            KS LUMO where there is none), a virtual group's below the highest
            occupied one ('qp_group_unconverged_demoted'). A crossed
            eigenvalue is an occupied quasiparticle among the virtuals
            (benzaldehyde [18, 19, 20]: +5.3 Ha, and the BSE's A - B with it
            at -5.8 Ha);
          - an eigenvector of pole strength at or below qp.sop_refit_z_min
            (the bar below which a fitted pole model holds no quasiparticle),
            or not finite: the group holds no quasiparticle there
            ('qp_group_weak_demoted'). Its eigenvalue would otherwise set the
            window edge and anchor the outside curve on a satellite
            (p-diethynylbenzene [24, 25]: Z 0.0066 to 0.0156, the edge 2.4 to
            5.7 eV below its KS level by run, the curve crossing the gap). A
            group between this bar and QP_WINDOW_Z_MIN, where a lone member
            leaves the set, is a weak quasiparticle and stays (benzaldehyde
            [18, 19, 20]: 0.486).

        A failed group is never a quasiparticle to keep. The same verdict on
        every rank (rank 0's)."""
        nocc = int(self.chain.nocc)
        inside = {int(p) for p in idx}
        members = [int(p) for p in self.chain.resolved.qp_set
                   if int(p) not in inside and int(p) in pos]
        occupied = [float(ws[pos[p]]) for p in members if p < nocc]
        virtual = [float(ws[pos[p]]) for p in members if p >= nocc]
        homo = max(occupied) if occupied else float(eps[nocc - 1])
        lumo = min(virtual) if virtual else float(eps[nocc])
        ev = np.linalg.eigvalsh(np.asarray(h, float))
        z_min = float(getattr(self.chain, 'sop_refit_z_min',
                              SOP_QP_REFIT_Z_MIN))
        weak = [float(v) for v in z if not (np.isfinite(v) and v > z_min)]
        why, name = None, 'qp_group_unconverged_demoted'
        if not converged:
            why = f'no self-consistency after {int(it)} Newton steps'
        elif all(p < nocc for p in inside) and ev.max() > lumo:
            why = (f'an eigenvalue of its H, {ev.max():.6f} Ha, lies above '
                   f'the lowest virtual quasiparticle energy, {lumo:.6f} Ha')
        elif all(p >= nocc for p in inside) and ev.min() < homo:
            why = (f'an eigenvalue of its H, {ev.min():.6f} Ha, lies below '
                   f'the highest occupied quasiparticle energy, '
                   f'{homo:.6f} Ha')
        elif weak:
            why, name = (f'pole strength(s) {np.round(weak, 4).tolist()} at '
                         f'or below qp.sop_refit_z_min = {z_min}: no '
                         f'quasiparticle', 'qp_group_weak_demoted')
        got = None if why is None else {'why': why, 'flag': name}
        return lockstep({'got': got})['got']

    def _failed_group_kept(self, idx, eps):
        """Why the failed group `idx` keeps its solve, or None where it leaves
        the set: a group holding the HOMO or the LUMO (`frontier_kept`), whose
        excitations stand on the gap, keeps it, flagged, and an eigenvalue it
        put across the gap is the BSE's to refuse; so does a group of a set
        that is no admitted one (`_lost_kept`)."""
        view = self.chain.resolved
        members = [int(q) for q in view.qp_set]
        if frontier_kept(idx, members, self.chain.nocc, eps):
            return 'kept: it holds a frontier orbital'
        if (not getattr(self.chain, 'qp_low_weight_outside', False)
                or getattr(self.chain, 'qp_select', None) is not None):
            return ('kept: the set is no admitted set, which alone moves an '
                    'orbital out')
        return None

    def _keep_failed_group(self, group, of, z, why, kept):
        """Warn about, flag 'qp_group_failed_kept' and log
        (`qp_hamiltonian_log`, kind 'failed_kept') a failed group that keeps
        its solve (`_failed_group_kept`)."""
        geometry = self.chain.resolved.geometry
        log = self.chain.__dict__.setdefault('qp_hamiltonian_log', [])
        entry = {'kind': 'failed_kept', 'orbitals': [int(p) for p in group],
                 'of': [int(p) for p in of], 'geometry': geometry,
                 'z': [float(v) for v in z], 'why': why, 'kept': kept}
        if any(e['kind'] == 'failed_kept' and e['orbitals'] == entry['orbitals']
               and e['geometry'] == geometry for e in log):
            return
        log.append(entry)
        flag('qp_group_failed_kept',
             'qp_group_failed_kept: '
             f'the quasiparticle Hamiltonian of group {entry["orbitals"]}: '
             f'{why}; pole strengths {np.round(z, 4).tolist()}; {kept} '
             f'(geometry {str(geometry)[:12]})', RuntimeWarning, stacklevel=3)

    def _lose_failed_group(self, group, of, h, z, why,
                           name='qp_group_unconverged_demoted'):
        """A group that failed at a geometry away from its frozen seed: each
        member is logged `lost` in `qp_branch_log`, as a followed branch with
        no quasiparticle left is (`_log_qp_branches`), and the group flagged
        `name` ('qp_group_unconverged_demoted' or 'qp_group_weak_demoted');
        a walk refuses the geometry and refreezes at its last accepted one
        with the members outside the set
        (`ExcitedStateChain.lose_qp_branches`, `demote_low_weight`)."""
        view = self.chain.resolved
        log = self.chain.__dict__.setdefault('qp_branch_log', [])
        diagonal = np.diag(np.asarray(h, float))
        new = []
        for i, p in enumerate(group):
            entry = {'orbital': view.slot(int(p)), 'index': int(p),
                     'geometry': view.geometry, 'root': float(diagonal[i]),
                     'z': float(z[i]), 'quasiparticle': False,
                     'followed': False, 'largest_root': None,
                     'largest_z': None, 'lost': True, 'group': True}
            if any(e['orbital'] == entry['orbital']
                   and e['geometry'] == entry['geometry'] for e in log):
                continue
            log.append(entry)
            new.append(int(p))
        if new:
            flag(name, f'{name}: '
                 f'the quasiparticle Hamiltonian of group '
                 f'{[int(p) for p in group]} (geometry '
                 f'{str(view.geometry)[:12]}): {why}; its members {new} '
                 f'leave the explicit set for the outside treatment at the '
                 f'walk\'s last accepted geometry, decided once',
                 RuntimeWarning, stacklevel=3)

    def demote_failed_groups(self, failed):
        """Move the members of the groups that failed where their seeds are
        frozen (`QPGroupsDemoted`) out of the explicit set for the outside
        treatment, decided once: recorded with the reference's low-weight
        orbitals (`qp_low_weight`, reason and all), warned about and flagged
        by each record's 'flag' ('qp_group_unconverged_demoted' or
        'qp_group_weak_demoted'); the set is reopened
        (`FrozenConventions.demote_low_weight`) and solved again."""
        view = self.chain.resolved
        c = self.chain.conventions
        low = dict(c.qp_low_weight or {})
        low.update(failed)
        keep = [int(p) for p in view.qp_set if int(p) not in failed]
        c.demote_low_weight(view, low, keep)
        for name in sorted({r.get('flag', 'qp_group_unconverged_demoted')
                            for r in failed.values()}):
            mine = {p: r for p, r in failed.items()
                    if r.get('flag', 'qp_group_unconverged_demoted') == name}
            flag(name, f'{name}: '
                 f'quasiparticle-Hamiltonian group(s) failed where their '
                 f'seeds are frozen: orbitals {sorted(mine)} '
                 f'({"; ".join(sorted({r["reason"] for r in mine.values()}))}) '
                 f'leave the explicit set for the outside treatment, decided '
                 f'here once', RuntimeWarning, stacklevel=3)

    def _unconverged_group(self, group, of, e0, amp, d, h, it):
        """A group's Newton that ended above QP_SUBSPACE_TOL: on a finite H a
        numerical event, warned about and logged (`qp_hamiltonian_log`, with
        the size of one more Newton step), the run carrying on with that H
        (the policy: refuse inputs, warn numerics); on a
        non-finite one there is no H to carry on with and the step is
        refused (`QuasiparticleRootLost`)."""
        if not np.all(np.isfinite(h)):
            raise QuasiparticleRootLost(
                f'the quasiparticle Hamiltonian of group {list(group)} ended '
                f'non-finite after {it} Newton steps')
        probe = _group_solve(e0, amp, d, h,
                             max_iter=QP_SUBSPACE_PROBE_STEPS)[0]
        step = float(np.abs(probe - h).max())
        self._log_qp_hamiltonian('not_self_consistent', group, of,
                                 newton_steps=it, last_step=step)

    def _log_qp_hamiltonian(self, kind, group, of, **what):
        """Warn about, and log in `qp_hamiltonian_log`, a numerical event of
        one quasiparticle-Hamiltonian group at this geometry, once per kind,
        group and geometry: 'z_outside' (eigenvectors of pole strength
        outside (0, 1], kept as solved) or 'not_self_consistent' (its Newton
        stopped above QP_SUBSPACE_TOL; `last_step`, the largest element of
        one more Newton step, says by how much). `of`: the frozen group
        `group` is what remains of."""
        geometry = self.chain.resolved.geometry
        entry = dict({'kind': kind, 'orbitals': [int(p) for p in group],
                      'of': [int(p) for p in of], 'geometry': geometry},
                     **what)
        log = self.chain.__dict__.setdefault('qp_hamiltonian_log', [])
        if any(e['kind'] == kind and e['orbitals'] == entry['orbitals']
               and e['geometry'] == geometry for e in log):
            return
        log.append(entry)
        detail = (f'eigenvectors of pole strength '
                  f'{np.round(what["z"], 4).tolist()} outside (0, 1], kept'
                  if kind == 'z_outside' else
                  f'no self-consistency after {what["newton_steps"]} Newton '
                  f'steps (the next step {what["last_step"]:.2e} Ha), '
                  f'carried on as it ended')
        text = (f'the quasiparticle Hamiltonian of group {entry["orbitals"]}'
                + ('' if entry['of'] == entry['orbitals'] else
                   f' (left of {entry["of"]})')
                + f': {detail} (geometry {str(geometry)[:12]})')
        if kind == 'z_outside':
            flag('qp_subspace_z_outside', text, RuntimeWarning, stacklevel=3)
        else:
            flag('qp_subspace_not_self_consistent', text, RuntimeWarning,
                 stacklevel=3)

    def one_body_seed(self, shared, solution, n, m=None):
        """(norb, norb) adjoint of Omega_n (of <m|dH|n>) on the quasiparticle
        Hamiltonian's off-diagonal elements, symmetric, or None without one:
        dOmega = sum C^A dA with C^A = x x^T + y y^T, through
        A_ia,jb += delta_ij H_ab - delta_ab H_ij."""
        qp_h = shared.qp_h
        if qp_h is None:
            return None
        no = self.chain.nocc
        nv = len(shared.eps) - no

        def amp(k):
            return (solution.x[:, k].reshape(no, nv),
                    solution.y[:, k].reshape(no, nv))
        return qp_h.one_body_adjoint(no, [
            (*amp(bra), *amp(ket), wt) for bra, ket, wt in
            (((n, n, 1.0),) if m is None else ((m, n, 0.5), (n, m, 0.5)))])

    def qp_hamiltonian_backward(self, qp_h, h_bar, eqp_bar, eps, ks_adj=None):
        """(positions of the groups' members in the set, eps_bar, pair
        adjoints for `qp_set_gradient`, Lambda, seeds on the set's roots or
        None, seeds on the scissored energies outside the set (norb,) or
        None) of the BSE's adjoints on the groups: eqp_bar on each H's
        diagonal and h_bar (`one_body_seed`, or None) on its off-diagonal
        elements.

        An off-diagonal window (`qp_h.window`) goes first: its elements'
        adjoint (`WindowCoupling.backward`) lands on their contractions, on
        eps through the poles' positions, on <p|Sigma_x - v_xc|q> (Lambda),
        on each group's H (added to the group's seed below) and on each lone
        orbital's root: a seed on the root alone, which the reaction field
        added after the solve does not see; outside the set, on the
        scissored energy the orbital entered at, again without the reaction
        field.

        Through each group's fixed point (`subspace_hamiltonian_backward`):
        Lambda = (1 - J^T)^-1 H_bar is the adjoint on e0 -- eps on its
        diagonal and the static terms, (norb, norb), zero outside the groups,
        whose diagonal the static chain takes in place of Z times the seed;
        the reaction field, added after the solve, takes H_bar itself --
        and the residues' adjoint goes back through A = F^+ wc onto every
        contraction of the group, diagonal ones included, and through the
        poles' positions onto eps.

        ks_adj: the Kohn-Sham pairs' adjoint (`KSBlock.backward`), or None:
        its seeds on the members' roots, on eps, on their diagonal
        contractions and on their couplings' contractions (merged into the
        window's) join the window's.
        """
        eps_bar = np.zeros(len(eps))
        lam = np.zeros((len(eps), len(eps)))
        pairs, members = [], []
        roots, outside, extra = None, None, {}
        if qp_h.window is not None and h_bar is not None:
            wc_bar, eps_w, seeds, lam_w = qp_h.window.backward(
                h_bar, eps, self.chain.nocc)
            eps_bar += eps_w
            lam += lam_w
            key = tuple(int(p) for p in self.chain.resolved.qp_set)
            pos = {int(p): i for i, p in enumerate(
                key + self.passive_orbitals(eps, key))}
            pairs += [(pos[a], pos[b], w) for (a, b), w in wc_bar.items()]
            roots = np.zeros(len(key))
            outside = np.zeros(len(eps))
            for u, seed in zip(qp_h.window.units, seeds):
                p = u.orbitals[0]
                if u.group is not None:
                    extra[u.group] = seed
                elif pos[p] < len(key):
                    roots[pos[p]] += seed[0, 0]
                else:
                    outside[p] += seed[0, 0]
            if ks_adj is not None:
                eps_bar += ks_adj.eps
                eps_bar += qp_h.window.units[0].cols.reduced(ks_adj.eps_cols)
                pairs += list(ks_adj.diag)
                for ab, w in ks_adj.wc.items():
                    if ab in wc_bar:
                        for blk, v in w.blocks.items():
                            wc_bar[ab].add(blk, v)
                    else:
                        pairs.append((pos[ab[0]], pos[ab[1]], w))
                for p, seed in ks_adj.roots.items():
                    roots[ks_adj.pos[p]] += seed
        if qp_h.switch is not None and h_bar is not None:
            # a blended inside-scissor pair's element is static alone
            # (`_blend_elements`): its adjoint is <p|Sigma_x - v_xc|q>'s
            for a, b in qp_h.switch.static_pairs:
                lam[a, b] += h_bar[a, b]
                lam[b, a] += h_bar[b, a]
        for k, g in enumerate(qp_h.groups):
            idx = list(g.orbitals)
            seed = (np.zeros((len(idx), len(idx))) if h_bar is None
                    else np.array(h_bar[np.ix_(idx, idx)], float))
            np.fill_diagonal(seed, eqp_bar[idx])
            if k in extra:
                seed = seed + extra[k]
            block = None if ks_adj is None else ks_adj.groups.get(k)
            if block is not None:
                # the Kohn-Sham block's reads of the group (`KSCluster`)
                seed = seed + block.h
            e0_bar, amp_bar, d_bar = subspace_hamiltonian_backward(
                g.h, g.amp, g.d, seed)
            if block is not None:
                e0_bar = e0_bar + block.e0
                amp_bar = amp_bar + block.amp
                d_bar = np.asarray(d_bar, float).ravel() + block.d
            lam[np.ix_(idx, idx)] += e0_bar
            eps_bar[idx] += np.diag(e0_bar)
            eps_bar += d_bar.reshape(len(eps), -1).sum(axis=1)
            for (a, b), w in subspace_residues_backward(
                    amp_bar, g.poles, self.chain.conventions.nu, g.pairs).items():
                pairs.append((g.positions[a], g.positions[b], w))
            members += list(g.positions)
        return members, eps_bar, pairs, lam, roots, outside

    def block_shared(self, eps, ws):
        """eps^QP over the set with ONE correction per truly degenerate block
        (the diagonal scheme: under the quasiparticle Hamiltonian none).

        Each member keeps its own eps_p and takes the mean of the block's
        eps^QP_q - eps_q. Symmetric in the members, so two orbitals that swap
        character across an avoided crossing swap nothing on the BSE diagonal;
        diagonal G0W0 gives each index its own Sigma_pp, which steps there.
        """
        blocks = self._frozen_qp_blocks(eps, ws)
        if not blocks or self.chain.qp_hamiltonian:
            # Under the quasiparticle Hamiltonian the window coupling and the
            # pair rule own a degenerate pair: a shared correction on top is a
            # second rule on it that the backward does not differentiate with
            # the first. The blocks stay frozen, for matching the orbitals
            # across geometries (`Conventions.units`), and carry no mean.
            return ws
        states = np.asarray(self.chain.resolved.qp_set, int)
        out = np.array(ws, float)
        for b in blocks:
            b = list(b)
            out[b] = eps[states[b]] + np.mean(out[b] - eps[states[b]])
        return out

    def block_seeds(self, eqp_bar):
        """(seed on the set's roots, seed on eps) of an adjoint on eps^QP.

        eps^QP_p = eps_p + mean_q (w_q - eps_q) over p's block, so every root
        of a block takes the block's mean seed, and eps_p takes its own seed
        less that mean; outside a block both reduce to (eqp_bar_p, 0).
        """
        states = np.asarray(self.chain.resolved.qp_set, int)
        seed = np.array(eqp_bar[states], float)
        direct = np.zeros(len(eqp_bar))
        blocks = self.chain.resolved.qp_blocks
        for b in (() if self.chain.qp_hamiltonian
                  else (blocks[1] if blocks else ())):
            b = list(b)
            mean = np.mean(seed[b])
            direct[states[b]] = seed[b] - mean
            seed[b] = mean
        return seed, direct

    def qp_set_solve(self, x_mo, d_sigma, eps, mu, xc_correction, weights,
                      states=None, tape=None, rows_block=None, pairs=()):
        """((eps^QP values, adjoints), route_out) for a quasiparticle set, on
        the contour-deformation grid fixed for it before the first pass
        (`fix_cd_grid`), never resized against the roots.

        tape: an earlier solve's `QPSetTape` on the same factors, and each
        repeat reads the one before it, so proj(tau) and the slices are
        swept once however often the solve repeats (`QPSetTape.reads`).
        rows_block: the adjoints in grid tiles over the ranks
        (`qp_set_gradient`).

        A solve of the whole set (states=None) settles it; a root whose pole
        strength lies outside (0, 1] is kept, warned about and, at the
        reference geometry, recorded (`_flag_z_outside`). The first such
        solve of the reference moves out of the set every orbital it finds no
        quasiparticle for and solves the rest again (`demote_low_weight`).
        route_out['xc_correction'] is the correction the returned roots were
        solved with.
        """
        whole_set = states is None
        with progress.stage('gw/qp'):
            return self._qp_set_solve(x_mo, d_sigma, eps, mu, xc_correction,
                                      weights, states, tape, rows_block, pairs,
                                      whole_set)

    def _qp_set_solve(self, x_mo, d_sigma, eps, mu, xc_correction, weights,
                      states, tape, rows_block, pairs, whole_set):
        """`qp_set_solve` inside its progress stage."""
        if whole_set and not self.chain.conventions.qp_set_settled:
            # a reference solve decides afresh which orbitals are refit
            self.chain.qp_refit_orbitals.clear()
        settling = (whole_set and not self.chain.conventions.qp_set_settled
                    and self.chain.conventions.qp_low_weight is None)
        if settling:
            before = [int(p) for p in self.chain.resolved.qp_set]
            if self.demote_beyond_reach(eps):
                pos = {p: i for i, p in enumerate(before)}
                keep = [pos[int(p)] for p in self.chain.resolved.qp_set]
                xc_correction = (np.asarray(xc_correction, float)[keep]
                                 if np.ndim(xc_correction) else xc_correction)
                weights = np.asarray(weights, float)[keep]
        while True:
            states = self.chain.resolved.qp_set if whole_set else states
            out, route_out, tape = self._solve_states(
                x_mo, d_sigma, eps, mu, xc_correction, weights, states, tape,
                rows_block, pairs, whole_set)
            if not (settling and self.demote_low_weight(route_out, eps)):
                break
            settling = False
            if getattr(self.chain, 'sigma_source', None) is None:
                if tape is not None:
                    tape.release()
                tape = None
            # (a source's tape holds the smaller set too: one build)
            # the set shrank: the static term of the orbitals kept
            pos = {int(p): i for i, p in enumerate(states)}
            keep = [pos[int(p)] for p in self.chain.resolved.qp_set]
            xc_correction = (np.asarray(xc_correction, float)[keep]
                             if np.ndim(xc_correction) else xc_correction)
            weights = np.asarray(weights, float)[keep]
        if whole_set:
            self.chain.conventions.settle_qp_set()
            if getattr(self.chain, 'qp_continued', None) is not None:
                # of the set as it settled, without the orbitals that left it
                tape.flag_levels(route_out['roots'], route_out['routes'])
        if route_out.get('tape') is not None:
            route_out['tape'].drop_residues()
        route_out['xc_correction'] = xc_correction
        # What the last solve took, state by state, for the record: the route
        # and the pole strength Z, which the route does not keep on the chain.
        # A solve that reports no Z (a stand-in route) records None for it.
        z_of = route_out.get('z')
        self.chain.qp_diagnostics = {
            'routes': self._routes_taken(route_out),
            'z': None if z_of is None else
            {int(p): float(z) for p, z in zip(states, z_of)}}
        return out, route_out

    def _solve_states(self, x_mo, d_sigma, eps, mu, xc_correction, weights,
                      states, tape, rows_block, pairs, whole_set):
        """(out, route_out, tape) of `qp_set_solve`'s solve of `states`,
        repeated while a root or a calibrated shift is frozen here."""
        self.fix_cd_grid(states, eps)
        solves = 0
        while True:
            solves += 1
            progress.tick('gw/qp', solves, f'{len(states)} states')
            route_out = {}
            grid = self.chain.conventions
            source = getattr(self.chain, 'sigma_source', None)
            kw = self.qp_kw()
            out = element_set_gradient(
                x_mo, d_sigma, eps, self.chain.nocc, states, weights,
                source=source,
                # the diagonal scheme has no pair rule of its own; its
                # mid-gap energy still moves smoothly at a frontier tie
                rule=(self.chain.qp_ks_block if self.chain.qp_hamiltonian
                      else QP_KS_BLOCK_SWITCH),
                xc_correction=xc_correction, route_out=route_out, tape=tape,
                pairs=pairs, every=bool(grid.qp_every),
                own_shifts=self.own_shifts(eps),
                held=self.chain.resolved.qp_set, rows_block=rows_block,
                numerics=self.chain.settings, seeds=kw['w0'], **{
                    k: kw[k] for k in ('scissor', 'z0', 'follow', 'sop_poles')}
            ) if source is not None else qp_set_gradient(
                x_mo, d_sigma, eps, self.chain.nocc, grid.gw_grid, grid.nu,
                grid.wt, states, weights, mu=mu,
                xc_correction=xc_correction, route_out=route_out,
                tape=tape, rows_block=rows_block, timer=self.chain.timer,
                pairs=pairs, wc_pairs=self._forward_pairs(eps, states),
                passive=self.passive_orbitals(eps, states), **kw)
            tape = route_out.get('tape', tape)
            if whole_set:
                self._flag_z_outside(route_out, states)
            # A root frozen here, or a calibrated shift, is read by the solve
            # AFTER the one that froze it, so either triggers one repeat.
            again = self.freeze_qp_branch(route_out, eps, xc_correction,
                                          states)
            if whole_set and self.freeze_own_shifts(route_out, eps):
                again = True
            if not again:
                break
        return out, route_out, tape

    def freeze_own_shifts(self, route_out, eps):
        """At the reference's first solve of an every-orbital set
        (`FrozenConventions.qp_every`): each orbital whose root has pole
        strength QP_WINDOW_Z_MIN or less has no quasiparticle and carries that
        root from here on as a shift on its mean-field energy, root - eps_p,
        as on the dense quasi-boson surfaces (`dense_surfaces.frozen_shifts`);
        one for which no root was found, the value of Sigma at eps_p. True
        where there are any, and the set is solved again with them."""
        c = self.chain.conventions
        if not c.qp_every or c.qp_own_shift is not None:
            return False
        weights, roots = route_out['weights'], route_out['roots']
        own = {}
        for p, z in sorted(weights.items()):
            if np.isfinite(roots[p]) and z > QP_WINDOW_Z_MIN:
                continue
            level = (roots[p] if np.isfinite(roots[p])
                     else route_out['at_level'][p])
            own[int(p)] = (float(level) - float(eps[p]), float(z))
        c.freeze_own_shifts(self.chain.resolved, own)
        if own:
            flag('qp_frozen_shift',
                 f'orbitals with roots of pole strength at or below '
                 f'{QP_WINDOW_Z_MIN} at the reference geometry, orbital: Z '
                 f'{ {p: round(z, 4) for p, (_, z) in own.items()} }; each '
                 f'carries that root as a shift on its mean-field energy and '
                 f'takes no part in the Kohn-Sham pair rule', RuntimeWarning,
                 stacklevel=3)
        return bool(own)

    def own_shifts(self, eps):
        """The `FrozenShiftBlend` of this geometry's own shifts
        (`freeze_own_shifts`): one shared shift where two of them are
        near-degenerate in the mean field; None without any."""
        own = self.chain.conventions.qp_own_shift
        if not own:
            return None
        blend = FrozenShiftBlend(
            eps, {p: s for p, (s, _) in own.items()}, self.chain.nocc,
            self.chain.qp_ks_block or QP_KS_BLOCK_SWITCH)
        blend.flag()
        return blend

    def uncoupled(self):
        """The orbitals of an every-orbital set that take no couplings: a
        reference root of pole strength outside (0, `z_max`], as on the dense
        quasi-boson surfaces (`viable_orbitals`). Empty on every other set."""
        c = self.chain.conventions
        return {int(p) for p, why in c.qp_z_outside.items()
                if not quasiparticle_weight(why['z'], 0.0, self.z_max())
                } if c.qp_every else set()

    def z_max(self):
        """The largest Z a quasiparticle root is accepted with: 1, or
        what the self-energy's own source accepts."""
        source = getattr(self.chain, 'sigma_source', None)
        return 1.0 if source is None else source.z_max

    def demote_beyond_reach(self, eps):
        """Before the reference's first solve of the whole set, with
        qp.beyond_reach 'outside': every member the pole
        condition does not admit at its start point, which the pole model
        would send to the fallback residue route (`pole_model_route`),
        leaves the set for the outside treatment (the outside curve beyond
        the window, or its nearest solved orbital's frozen scissor), decided
        once here, so nothing of the set is solved on the real axis. The set
        is cut as a window (`window_cut`): every member beyond the first one
        cut, counted from the gap, leaves with it. A quasiparticle-Hamiltonian
        group the set holds (absorbed into one, promoted into one, or carried
        from the surface refrozen from) leaves WHOLE where one of its members
        leaves, with every member beyond it, so a group is never split
        between the pole model and the outside scissor and none of it is
        solved on the real axis; like every cut it is decided once, at the
        reference, and the surface carries it from there. The one exception:
        the HOMO and the LUMO are never cut (`frontier_kept`), even where
        the pole condition does not admit them; their group is then no unit,
        and each of its other members stays or leaves by the window rule.
        An orbital of a group that mixed on a walk with an orbital the cut
        takes (`FrozenConventions.absorbed_links`) leaves with it, one way
        (`linked_edges_leave`), flagged 'qp_absorbed_link_left'.

        On a self-energy that stands in for the pole model the cut holds for
        an admitted set alone, which the pole condition defines, so the two
        self-energies are solved on one set. A set declared by name keeps
        every member there (`FrozenConventions.qp_as_named`), and so does the
        set of every orbital."""
        if not pole_condition_cuts(self.chain):
            return []
        view = self.chain.resolved
        kw = self.qp_kw()
        members = [int(p) for p in view.qp_set]
        out = set(p for p, _ in window_cut(
            members, eps, self.chain.nocc, kw['scissor'], kw['w0'],
            kw['sop_poles']))
        groups = held_groups(self.chain.conventions, view)
        whole = grown_with_groups(out, members, groups, eps, self.chain.nocc)
        kept = frontier_kept(whole, members, self.chain.nocc, eps)
        out = grown_with_groups(out, members, groups, eps, self.chain.nocc,
                                kept=kept)
        links = [({view.index(p) for p in e}, {view.index(p) for p in q})
                 for e, q in (self.chain.conventions.absorbed_links or ())]
        out, left = linked_edges_leave(out, members, groups, links, eps,
                                       self.chain.nocc, kept=kept)
        out = lockstep(sorted(out))
        if kept:
            flag_frontier_kept(kept, whole, 'the pole condition at the '
                               'reference')
        if left:
            flag('qp_absorbed_link_left',
                 f'explicit orbital(s) {sorted(left)} mixed on the walk with '
                 f'orbital(s) {[left[p] for p in sorted(left)]}, which the '
                 f'pole condition does not admit at the reference: each '
                 f'leaves the explicit set with its partner for the outside '
                 f'treatment ({self.chain.outside_scissor}), decided here '
                 f'once, so the pair mixes inside the outside unit instead '
                 f'of across its edge', RuntimeWarning, stacklevel=3)
        if not out:
            return []
        keep = [p for p in members if p not in set(out)]
        self.chain.conventions.reopen(view, keep)
        flag('qp_beyond_reach_outside',
             f'the pole condition does not admit explicit orbital(s) {out} '
             f'at the reference (a group whole where one member leaves): each '
             f'leaves the explicit set for the outside treatment '
             f'({self.chain.outside_scissor}), decided here once, instead of '
             f'the explicit residues', RuntimeWarning, stacklevel=3)
        return out

    def demote_low_weight(self, route_out, eps):
        """After the reference's first solve of the whole set: every
        explicit orbital whose root has pole strength at or below
        QP_WINDOW_Z_MIN -- the root of largest weight, so no root of the
        orbital carries more, its weight split over roots -- has no
        quasiparticle and leaves the set for the outside treatment (the
        frozen scissor of its nearest solved orbital, or the outside curve
        beyond the window), decided once here, so no walk steps on it, and
        the members degenerate with it leave with it
        (`degenerate_partners_leave`). Each
        is recorded (`qp_low_weight`: Z, root, route, reason), warned about
        and flagged 'qp_low_weight_outside'. A root of Z outside (0, 1]
        stays as solved (`_flag_z_outside`), as does a member on a frozen
        scissor already, and one the set holds for a convention: absorbed
        into a group (`absorbed`), carried by a grow-only refreeze
        (`qp_floor`) or promoted into a group (`group_promoted`), and the
        HOMO and the LUMO, which are never cut (`frontier_kept`).
        Only an admitted set (`qp_low_weight_outside`, which the surface
        factory sets): an explicit window or 'all' is solved as named, and an
        adaptive set keeps its own selection. True when the set shrank
        and is solved again from cold (`FrozenConventions.reopen`)."""
        if (not getattr(self.chain, 'qp_low_weight_outside', False)
                or getattr(self.chain, 'qp_select', None) is not None):
            return False
        view = self.chain.resolved
        weights, roots = route_out.get('weights', {}), route_out.get('roots', {})
        routes = self._routes_taken(route_out)
        z = lockstep({int(p): float(v) for p, v in weights.items()})
        c = self.chain.conventions
        # an orbital the surface refrozen from cut is held for no convention
        held = held_slots(c) - {int(p) for p in (c.qp_cut_before or ())}
        z = {p: v for p, v in z.items() if view.slot(p) not in held}
        low = {p: {'z': v, 'root': float(roots[p]), 'route': routes.get(p),
                   'reason': f'no root of pole strength above '
                             f'QP_WINDOW_Z_MIN = {QP_WINDOW_Z_MIN}'}
               for p, v in sorted(z.items())
               if routes.get(p) != 'scissor' and low_weight(v)}
        # the orbitals whose branch a walk lost leave, one way, whatever
        # their root is here (`_log_qp_branches`)
        members = {int(q) for q in view.qp_set}
        for p in sorted(int(p) for p in (c.qp_lost or ()) if int(p) in members):
            low.setdefault(p, {
                'z': float(z.get(p, np.nan)),
                'root': float(roots[p]) if p in roots else float('nan'),
                'route': routes.get(p),
                'reason': 'its followed branch was lost on a walk, with no '
                          'quasiparticle at a trial geometry'})
        # the orbitals the surface this one was refrozen from moved out at
        # its reference leave again, one way, held or not
        for p in sorted(int(p) for p in (c.qp_cut_before or ())
                        if int(p) in members):
            low.setdefault(p, {
                'z': float(z.get(p, np.nan)),
                'root': float(roots[p]) if p in roots else float('nan'),
                'route': routes.get(p),
                'reason': 'the reference of a surface this one was '
                          'refrozen from moved it outside the set, with no '
                          'quasiparticle there'})
        # THE RECOVERY REFREEZE RESOLVES THE UNIT THAT WAS REFUSED, and
        # nothing else: in the rebuild that follows a refusal
        # (`conventions.recovering_refusal`), an edge the refusal linked to
        # a partner that leaves here leaves with it, one way, as at the
        # reference cut (`linked_edges_leave`); kept, the pair stays split
        # across the set's edge and the rebuild holds the very units that
        # refused. Every other rebuild keeps its edges as before.
        links = [({view.index(p) for p in e}, {view.index(p) for p in q})
                 for e, q in (c.qp_recovered_links or ())]
        left = linked_partners_leave(low, members, links)
        for p, q in left.items():
            low[p] = {'z': float(z.get(p, np.nan)),
                      'root': float(roots[p]) if p in roots else float('nan'),
                      'route': routes.get(p),
                      'reason': f'mixed on a walk with orbital {q}, which '
                                f'leaves the set'}
        low = degenerate_partners_leave(low, view.qp_set, eps, z, roots,
                                        routes, {view.index(s) for s in held})
        kept = frontier_kept(low, view.qp_set, self.chain.nocc, eps)
        if kept:
            flag_frontier_kept(kept, low, 'a pole strength at or below '
                               f'QP_WINDOW_Z_MIN = {QP_WINDOW_Z_MIN}')
            low = {p: r for p, r in low.items() if p not in kept}
        keep = [int(p) for p in view.qp_set if int(p) not in low]
        self.chain.conventions.demote_low_weight(view, low, keep)
        if not low:
            return False
        left = {p: q for p, q in left.items() if p in low}
        if left:
            flag('qp_absorbed_link_left',
                 f'explicit orbital(s) {sorted(left)} mixed on the walk with '
                 f'orbital(s) {[left[p] for p in sorted(left)]}, which '
                 f'leave the explicit set at the reference: each leaves with '
                 f'its partner for the outside treatment, decided here once, '
                 f'so the pair mixes inside the outside unit instead of '
                 f'across its edge', RuntimeWarning, stacklevel=3)
        # the quadrature is sized again for the set kept (`fix_cd_grid`)
        flag('qp_low_weight_outside',
             f'the reference finds no quasiparticle (pole strength at or '
             f'below {QP_WINDOW_Z_MIN}) for explicit orbital(s) '
             f'{ {p: round(r["z"], 4) for p, r in low.items()} }: each leaves '
             f'the explicit set for the outside treatment, decided here once',
             RuntimeWarning, stacklevel=3)
        return True

    def zero_frequency_solve(self, mf, x_mo, d_sigma, eps, continuum=None):
        """(eps^QP, quasiparticle Hamiltonian, tape) from the self-energy
        at zero imaginary frequency (residue_route in ZERO_FREQUENCY_ROUTES,
        `qp_zero_frequency`), on the grids frozen with the conventions.

        d_sigma: the factor the self-energy screens with, the bare one in a
        continuum. continuum: (x_mo, D of the density terms, D bare, the two
        static screenings, Eq. (18)) where one dresses the interaction, as
        `grouped_hamiltonian` takes it. The reaction field Sigma^env is then
        added whole to the solved Hamiltonian, as the other routes add it to
        their roots: Eq. (18) on the diagonal, and between two orbitals
        near-degenerate in the mean field, by the switch of their gap
        (`near_degenerate_weights`), the element the groups and switched
        pairs take (`offdiagonal_reaction_field`). Never inside F, where the inverse
        roots of M would scale it by the pole strengths."""
        from src.gradients.gwbse.qp_zero_frequency import (
            near_degenerate_weights, zero_frequency_hamiltonian)
        static = (qp_xc_correction_matrix(mf, range(len(eps)))
                  if self.chain.is_ks else np.zeros((len(eps),) * 2))
        eps_qp, qp_h, tape = zero_frequency_hamiltonian(
            x_mo, d_sigma, eps, self.chain.nocc, static,
            self.chain.residue_route, self.chain.conventions.zero_frequency,
            rule=self.chain.qp_ks_block, numerics=self.chain.settings)
        if continuum is not None:
            _, d_w, d_bare, screening, shift = continuum
            eps_qp = eps_qp + shift
            weights, _ = near_degenerate_weights(eps, self.chain.nocc,
                                                 self.chain.qp_ks_block)
            if weights.any():
                qp_h.reaction = offdiagonal_reaction_field_matrix(
                    screening, x_mo, (d_w, d_bare), self.chain.nocc)
                qp_h.h = qp_h.h + weights * qp_h.reaction
        return eps_qp, qp_h, tape

    @staticmethod
    def continuation_factors(x_mo, d_sigma):
        """The factors an analytic continuation screens bare with (W_solv
        would count the continuum again beside Eq. (18)): the density-fitted
        factor as its own handle, sliced separable factors as they are, else
        (X, D)."""
        if getattr(x_mo, 'density_fitted', False):
            return x_mo
        return d_sigma if is_sliced(d_sigma) else (x_mo, d_sigma)

    def continued_set_solve(self, mol, mf, x_mo, d_sigma, eps, xc_correction,
                            env):
        """((eps^QP values, None), route_out) of the set by the analytic
        continuation (residue_route CONTINUATION_ROUTE): each member's root
        of w = eps_p + <p|Sigma_x - v_xc|p> + Re Sigma_c(w), Sigma_c the Pade
        continuation of the space-time Sigma_c(i.omega) screened bare on this
        chain's factors (as `continuation_shifts`), the root of largest Z of
        the one root finder; without Eq. (18), which the caller adds to every
        root as on the contour. No tape and no adjoint: energies only.

        Where the outside curve is still to be placed, every orbital is
        continued in the same solve and held (`continued`), so the curve reads
        it instead of sweeping the self-energy again.

        A member whose continuation fails numerically takes the correction of
        the nearest member that did not (`calibrate_scissor`), warned about
        and flagged 'qp_continuation_failed'; a failed HOMO or LUMO is
        refused, since every excitation energy stands on the gap.
        """
        states = np.asarray(self.chain.resolved.qp_set, int)
        self.fix_cd_grid(states, eps)
        norb = len(eps)
        solved = (np.arange(norb) if self.chain.outside_scissor == 'curve'
                  and self.chain.resolved.outside_shift is None
                  and len(states) < norb else states)
        with self.chain.phase('qp_continuation'):
            xc_all = (np.asarray(xc_correction, float) if solved is states
                      else self.chain.xc_correction(mf, solved, env))
            failed = {}
            with timed_stage(None, 'qp_sigma'):
                roots, z = ac_quasiparticle_roots(
                    mf, mol, self.chain.nocc, solved,
                    factors=self.continuation_factors(x_mo, d_sigma),
                    xc_diagonal=xc_all, numerics=self.chain.settings,
                    failures=failed)
            roots, z, failed = lockstep((roots, z, failed))
        self.chain.continued = ContinuedRoots(mf, x_mo, d_sigma, env, solved,
                                              roots, z, failed)
        at = {int(p): i for i, p in enumerate(solved)}
        pos = [at[int(p)] for p in states]
        roots, z = roots[pos].copy(), z[pos].copy()
        xc = xc_all[pos] if solved is not states else xc_all
        lost = [int(p) for p in states if int(p) in failed]
        if lost:
            frontier = {self.chain.nocc - 1, self.chain.nocc} & set(lost)
            if frontier:
                raise RuntimeError(
                    f'the analytic continuation failed on the frontier '
                    f'orbital(s) {sorted(frontier)}: '
                    + '; '.join(failed[p] for p in sorted(frontier)))
            good = {int(p): float(w) - float(eps[p])
                    for p, w in zip(states, roots) if int(p) not in failed}
            shift = calibrate_scissor(eps, self.chain.nocc, good, lost)
            for i, p in enumerate(states):
                if int(p) in failed:
                    roots[i] = float(eps[p]) + shift[int(p)]
            flag('qp_continuation_failed',
                 f'the analytic continuation failed on quasiparticle '
                 f'orbital(s) {lost} ({"; ".join(failed[p] for p in lost)}); '
                 f'each takes the correction of its nearest solved member',
                 QPContinuationFailed)
        route_out = {'routes': {int(p): CONTINUATION_ROUTE for p in states},
                     'roots': {int(p): float(w) for p, w in zip(states, roots)},
                     'weights': {int(p): float(v) for p, v in zip(states, z)},
                     'z': z, 'xc_correction': xc,
                     'continuation_failed': lost}
        self.freeze_qp_branch(route_out, eps, xc, states)
        kept = [i for i, p in enumerate(states) if int(p) not in failed]
        self._flag_z_outside({'z': z[kept], 'roots': route_out['roots'],
                              'routes': route_out['routes']}, states[kept])
        self.chain.conventions.settle_qp_set()
        self.chain.qp_diagnostics = {
            'routes': dict(route_out['routes']),
            'z': {int(p): float(v) for p, v in zip(states, z)},
            'continuation_failed': lost}
        return (roots, None), route_out

    def tile_kw(self):
        return {} if self.chain.tile_gb is None else {'tile_gb': self.chain.tile_gb}

    # -------------------------------------------------------- forward/reverse
    def outside_window(self, norb):
        """Mask of the orbitals with no quasiparticle equation of their own,
        everything outside the set."""
        mask = np.ones(norb, bool)
        mask[self.chain.resolved.qp_set] = False
        return mask

    def freeze_outside_shift(self, eps, ws, env=None):
        """Calibrate the scissor the orbitals outside the set carry, once.

        `calibrate_scissor` gives every outside orbital the quasiparticle
        correction of the explicitly solved orbital NEAREST it in orbital
        energy, so the occupied ones take an occupied probe's shift and the
        virtual ones a virtual probe's, never one across the gap (a side
        with no explicit root carries its last valid placement,
        `carried_outside`) -- two tiers, which is where the sensitivity
        splits: a 20 eV error on a core state moves a frontier
        quasiparticle by 0.05 meV, the inner valence by 3.6-10 meV per eV.

        Frozen at the FIRST forward, which is the reference geometry's in
        every path that then displaces it, and held from then on like the
        quasiparticle branch and the quadrature. A shift re-derived per geometry
        steps the surface wherever the nearest probe changes, and it would put
        a d(shift)/dR into a force that has no term for it -- the shift being
        a constant is exactly what lets `fold_to_nuclei` send the seed of an
        outside orbital straight to the mean-field eigenvalue.

        A HOLE of an adaptive set (a candidate left unsolved) takes its frozen
        probe's shift instead.

        IN A CONTINUUM THE SHIFT IS THE PROBE'S GW CORRECTION ALONE. The
        probe's root is w' + Sigma^env_qq, w' solving w' = eps_q + <q|Sigma_x
        - v_xc|q> + Sigma_c,qq(w'), and every orbital outside the set gets its
        own Sigma^env_pp on the diagonal (`env_static_outside`), so the
        scissor transfers w - eps_q - Sigma^env_qq = w' - eps_q, exactly the
        gas-like GW correction, never the probe's reaction field
        on top of the orbital's own (Duchemin, Jacquemin and Blase, J. Chem.
        Phys. 144, 164106 (2016), Eq. (18)). Lent twice, it put every
        scissored orbital of formaldehyde in toluene 1.7-1.8 eV off and S1/T1
        17/23 meV low. Gas phase: `env` is None, the root minus eps, bitwise.
        """
        if self.chain.resolved.outside_shift is not None:
            return
        roots = {int(p): float(w) for p, w in zip(self.chain.resolved.qp_set, ws)}
        free = self.chain.selection.env_free(roots, env)
        outside = np.flatnonzero(self.outside_window(len(eps)))
        on_curve = {int(p) for c in self.chain.resolved.outside_curve.values()
                    for p in c.members} if self.chain.outside_scissor == 'curve' \
            else set()
        if on_curve:
            outside = np.array([p for p in outside if int(p) not in on_curve],
                               int)
        part = self.chain.resolved.qp_partition
        nocc = self.chain.nocc
        lent = [int(p) for p in outside
                if part is None or not part.tier_of or int(p) not in part.tier_of]
        bare = sides_without_probes(nocc, free, lent)
        carried = self.carried_outside(eps, bare, lent) if bare else None
        # the probes each orbital takes its shift from, frozen beside it; a
        # carried shift has none here
        probes = {int(p): ((nearest_probe(eps, free, p, nocc),)
                           if same_side_probes(nocc, free, p) else ())
                  for p in outside}
        if part is None or not part.tier_of:
            self.chain.conventions.freeze_outside_shift(
                self.chain.resolved, calibrate_scissor(eps, nocc, free,
                                                 outside, carried=carried),
                probes)
            return
        # Beyond the window the nearest explicit orbital, which is a window
        # edge; inside it each hole's frozen probe (`calibrate_scissor_tiers`).
        holes = {p: b for p, b in part.tier_of.items() if p in set(outside)}
        probes.update({int(p): tuple(int(q) for q in np.atleast_1d(b))
                       for p, b in holes.items()})
        shift = calibrate_scissor(eps, nocc, free,
                                  [p for p in outside if int(p) not in holes],
                                  carried=carried)
        shift.update(calibrate_scissor_tiers(eps, free, holes))
        self.chain.conventions.freeze_outside_shift(self.chain.resolved, shift, probes)

    def carried_outside(self, eps, sides, outside):
        """{orbital: shift} of the `outside` orbitals on `sides` (sides of
        the gap with no explicit root to calibrate from), each from that
        side's last valid placement, the surface this one was refrozen from:
        its outside curve read at the orbital's eigenvalue here, else its
        frozen shift. Warned about and flagged 'scissor_side_carried'; an
        orbital with neither is left out, and `calibrate_scissor` refuses it
        rather than lend a shift across the gap."""
        c = self.chain.conventions
        curves = c.outside_curve_before or {}
        shifts = c.outside_shift_before or {}
        out = {}
        for p in outside:
            side = gap_side(self.chain.nocc, p)
            if side not in sides:
                continue
            if side in curves:
                out[int(p)] = float(curves[side](float(eps[p]))[0])
            elif int(p) in shifts:
                out[int(p)] = float(shifts[int(p)])
        if out:
            flag_side_carried(sides, sorted(out))
        return out

    def freeze_outside_curve(self, mol, mf, x_mo, d_sigma, eps, eps_qp,
                              env, tape=None):
        """Place the frozen `OutsideCurve` of each side, once, at the first
        forward: the continuation on every orbital (one self-energy, every
        diagonal element continued at once), on this chain's bare factors and
        static term, each member's correction without its own Eq. (18) term
        (lent like the tiers'), anchored on the edge's block-shared root.
        tape: this forward's own; one continued from the imaginary axis holds
        that self-energy already."""
        if self.chain.resolved.outside_shift is not None:
            return
        outside = np.flatnonzero(self.outside_window(len(eps)))
        part = self.chain.resolved.qp_partition
        holes = (set(part.tier_of) if part is not None and part.tier_of
                 else set())
        if holes:
            # a window edge within QP_HAMILTONIAN_WINDOW of the outside is on
            # the curve with the outside orbitals it rotates with
            holes -= set(window_edge_holes(eps, self.chain.nocc, part.candidates,
                                           self.chain.degeneracy_tol))
        outside = [int(p) for p in outside if int(p) not in holes]
        sides = curve_sides(eps, self.chain.nocc, self.chain.resolved.qp_set, outside)
        curves = self.carried_curves(eps, sides, outside)
        if not sides:
            self.chain.conventions.freeze_outside_curves(self.chain.resolved, curves)
            return
        with timed_stage(None, 'outside_curve'):
            a, z, failed = self.continuation_shifts(mol, mf, x_mo, d_sigma,
                                           np.arange(len(eps)), env,
                                           'qp_outside_curve.ac', tape)
        free = self.chain.selection.env_free({p: v for p, v in a.items()}, env)
        self.refuse_fallback_roots(eps, eps_qp, free, env)
        # a refreeze loop's pass: the structures it carries, and the pass
        # each curve decided here is recorded as decided at
        layout = self.chain.conventions.outside_curve_layout or {}
        npass, kept = layout.get('pass'), layout.get('sides') or {}
        for side, (edge, members) in sides.items():
            mine = set(members)
            edge_shift = self.chain.selection.env_free(
                {edge: float(eps_qp[edge]) - float(eps[edge])}, env)[edge]
            curves[side] = fit_outside_curve(
                eps, side, edge, edge_shift, members,
                {p: free[p] for p in mine}, {p: z[p] for p in mine},
                failures=failed, core=self.chain.qp_curve_core,
                layout=kept.get(side), npass=npass)
        self.chain.conventions.freeze_outside_curves(self.chain.resolved, curves)

    def demote_edges(self, mol, mf, x_mo, d_sigma, eps, ws, env):
        """Before the outside curve is placed at the reference: every window
        edge whose pole fit lost its quasiparticle (`_refit_lost_quasiparticles`)
        and whose root on the log-spaced start poles lies more than
        QP_FALLBACK_AC_AGREE_EV from the analytic continuation's shift leaves
        the explicit set for the outside treatment, decided here once, and the
        orbital inward is the edge once the set is solved again (so it is
        asked the same). Within that bar the root is a quasiparticle's and the
        edge stays as solved. ws: the roots of the set's orbitals, Eq. (18)
        in. The same rules as the weight cut (`demote_low_weight`): an
        admitted set only, the HOMO and the LUMO never, a slot the set holds
        for a convention never, a root of pole strength outside (0, 1] stays
        as solved. True when the set shrank (the caller solves it again).
        The continuation of the edges alone is what this costs, and only where
        an edge was refit."""
        view = self.chain.resolved
        c = self.chain.conventions
        refit = self.chain.qp_refit_orbitals
        if (not refit or self.chain.outside_scissor == 'tiers'
                or c.outside_shift is not None
                or not getattr(self.chain, 'qp_low_weight_outside', False)
                or getattr(self.chain, 'qp_select', None) is not None):
            return False
        z = (self.chain.qp_diagnostics or {}).get('z') or {}
        held = held_slots(c)
        nocc = self.chain.nocc
        members = [int(p) for p in view.qp_set]
        suspects = {p for p in members
                    if view.slot(p) in refit and view.slot(p) not in held
                    and is_quasiparticle_root(z.get(p, np.nan))}
        outside = [p for p in range(len(eps)) if p not in set(members)]
        edges = sorted(edge for edge, _ in curve_sides(
            eps, nocc, members, outside).values()
            if edge in suspects and edge not in (nocc - 1, nocc))
        if not edges:
            return False
        a, _, _ = self.continuation_shifts(mol, mf, x_mo, d_sigma,
                                           np.array(edges), env,
                                           'qp_edge_root.ac')
        free = self.chain.selection.env_free(
            {p: v for p, v in a.items() if v is not None}, env)
        pos = {p: i for i, p in enumerate(members)}
        low = {}
        for p in edges:
            if p not in free:
                continue
            root = self.chain.selection.env_free(
                {p: float(ws[pos[p]]) - float(eps[p])}, env)[p]
            gap = abs(root - free[p]) * HARTREE_TO_EV
            if gap > QP_FALLBACK_AC_AGREE_EV:
                low[p] = {'z': float(z[p]), 'root': float(ws[pos[p]]),
                          'route': 'sop', 'shift_eV': root * HARTREE_TO_EV,
                          'continuation_eV': free[p] * HARTREE_TO_EV,
                          'reason': f'the pole model fitted at the reference '
                                    f'has no root of pole strength '
                                    f'{SOP_QP_REFIT_Z_MIN} or more and the '
                                    f'root on the start poles lies {gap:.2f} '
                                    f'eV from the continuation\'s'}
        if not low:
            return False
        kept = dict(c.qp_low_weight or {})
        kept.update(low)
        c.demote_low_weight(view, kept,
                            [p for p in members if p not in low])
        flag('qp_edge_root_demoted',
             f'window edge orbital(s) {sorted(low)}: the pole model fitted at '
             f'the reference has no root of pole strength '
             f'{SOP_QP_REFIT_Z_MIN} or more, and the root on the start poles '
             f'is more than {QP_FALLBACK_AC_AGREE_EV} eV from the analytic '
             f'continuation\'s (shift, continuation, eV: '
             f'{ {p: (round(r["shift_eV"], 2), round(r["continuation_eV"], 2)) for p, r in low.items()} }'
             f'): each leaves the explicit set for the outside treatment, '
             f'decided here once, and the orbital inward is the edge',
             RuntimeWarning, stacklevel=3)
        return True

    def refuse_fallback_roots(self, eps, eps_qp, free, env):
        """Refuse an explicit orbital whose pole fit lost its quasiparticle
        (`_refit_lost_quasiparticles`: frozen on the log-spaced start poles)
        and whose root there lies more than QP_FALLBACK_AC_AGREE_EV from the
        analytic continuation's shift `free` (the same measure the curve's
        knots are in): the start poles' root is the comb's, its pole strength
        says nothing, and the BSE would read it as a quasiparticle. A window
        edge never gets here (`demote_edges` moved it out); an orbital
        inside the window cannot leave without a hole, so the surface is
        refused with the remedy named."""
        view = self.chain.resolved
        refit = self.chain.qp_refit_orbitals
        bad = {}
        for p in (int(q) for q in view.qp_set):
            if view.slot(p) not in refit or p not in free:
                continue
            root = self.chain.selection.env_free(
                {p: float(eps_qp[p]) - float(eps[p])}, env)[p]
            gap = abs(float(root) - float(free[p])) * HARTREE_TO_EV
            if gap > QP_FALLBACK_AC_AGREE_EV:
                bad[p] = (float(root) * HARTREE_TO_EV,
                          float(free[p]) * HARTREE_TO_EV)
        if bad:
            raise FallbackRootNotQuasiparticle(
                f'explicit orbital(s) {sorted(bad)} inside the window: the '
                f'pole model fitted at the reference has no root of pole '
                f'strength {SOP_QP_REFIT_Z_MIN} or more, and the root on the '
                f'start poles is no quasiparticle: shift (start poles, '
                f'analytic continuation) in eV {bad}, more than '
                f'QP_FALLBACK_AC_AGREE_EV = {QP_FALLBACK_AC_AGREE_EV} eV '
                f'apart. Name a quasiparticle window without them (qp_window '
                f'as the orbitals beyond them) or raise the number of poles '
                f'(qp.n_poles).')

    def carried_curves(self, eps, sides, outside):
        """{side: `OutsideCurve`} for each side of the gap with outside
        orbitals but no explicit orbital to anchor a curve on (no entry in
        `sides`, `curve_sides`): the curve of that side's last valid
        placement, the surface this one was refrozen from, its knots as they
        were and its members the side's outside orbitals here, warned about
        and flagged 'scissor_side_carried'. A side the surface refrozen from
        had no curve on is left to `freeze_outside_shift`."""
        before = self.chain.conventions.outside_curve_before or {}
        nocc = self.chain.nocc
        explicit = [int(p) for p in self.chain.resolved.qp_set]
        out = {}
        for side in ('occupied', 'virtual'):
            if side in sides or side not in before:
                continue
            if any(gap_side(nocc, p) == side for p in explicit):
                continue
            members = tuple(sorted(int(p) for p in outside
                                   if gap_side(nocc, p) == side))
            if members:
                out[side] = replace(before[side], members=members)
        if out:
            flag_side_carried(sorted(out),
                              sorted(p for c in out.values() for p in c.members))
        return out

    def continuation_shifts(self, mol, mf, x_mo, d_sigma, states, env, phase,
                            tape=None):
        """({p: a_p}, {p: Z_p}, {p: 'Class: message'}) of the
        analytic-continuation GW on `states`, the last naming the exception
        of each state whose continuation failed, the same on every rank: Sigma screened bare (`d_sigma`; sliced, those
        rows) with this chain's static term. The one continuation the
        adaptive selection, its end-of-walk check and the outside curve read.
        tape: a set solve's tape on the same factors; a `ContinuedTape`'s
        diagonal is read in place of a second self-energy build, on its own
        time grid (`continued_tau_target`), points (`qp.continued_points`)
        and mid-gap energy.
        """
        held = self.chain.__dict__.get('continued')
        if held is not None and held.serves(mf, x_mo, d_sigma, env, states):
            return held.shifts(states, mf)
        with self.chain.phase(phase):
            xc = self.chain.xc_correction(mf, np.asarray(states, int), env)
            if isinstance(tape, ContinuedTape):
                failed = {}
                roots, z = tape.diagonal_roots(np.asarray(states, int), xc,
                                               failed)
                return ContinuedRoots(mf, x_mo, d_sigma, env, states, roots, z,
                                      failed).shifts(states, mf)
            failed = {}
            with timed_stage(None, 'qp_sigma'):
                a, z = ac_quasiparticle_shifts(
                    mf, mol, self.chain.nocc, states,
                    factors=self.continuation_factors(x_mo, d_sigma),
                    xc_diagonal=xc, numerics=self.chain.settings,
                    failures=failed, reaction_field=env)
            return lockstep((a, z, failed))

    def curve_at(self, eps):
        """[(members, Delta, dDelta/deps)] of each frozen curve at `eps`;
        none unless outside_scissor='curve'."""
        out = []
        if self.chain.outside_scissor != 'curve':
            return out
        for side in sorted(self.chain.resolved.outside_curve):
            curve = self.chain.resolved.outside_curve[side]
            idx = np.asarray(curve.members, int)
            delta, slope = curve(np.asarray(eps, float)[idx])
            out.append((idx, delta, slope))
        return out

    def env_static_outside(self, shift, norb):
        """<p|Sigma^env|p> on the orbitals the quasiparticle window LEFT OUT,
        zero on the ones inside it (whose roots already carry it whole).

        The scissor outside the window approximates GW there, never the
        reaction field: Sigma^env is ~ +lambda/2 on EVERY occupied orbital and
        ~ -lambda/2 on EVERY virtual one, and the direct kernel's vtilde
        reaches EVERY pair; the two cancel for a compact electron-hole pair
        only if both halves reach the same orbitals. Without this term the
        local roots the window leaves out keep a whole lambda of spurious BLUE
        shift (C2H4...F2/cc-pVDZ at eps = 2.5, window 2: the local 11 -> LUMO
        root +2186 meV without it, -43 meV with it; the charge-transfer root
        inside the window 5 meV either way). Eq. (18) is one vector over the
        whole spectrum, so it costs nothing; the gas phase passes None.
        """
        if shift is None:
            return None
        return np.where(self.outside_window(norb), np.asarray(shift, float),
                        0.0)
