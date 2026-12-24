"""The cubic quasiparticle gradient: contour deformation on space-time screening.

`space_time_adjoint` differentiates the ISDF/imaginary-time chain up to
chi0(i.omega); `contour_deformation` turns W(i.nu) into a quasiparticle energy
without a continuation. This wires the two, streaming, so that nothing in the
route is larger than proj(tau):

    proj(tau) = -2 D^T Pi(tau) D                (ntau, naux, naux)  the N^3 sweep
    Bp        = D^T (X_p * X)                   (naux, norb)
    per block of CD frequencies nu:
        chi0(i.nu) = sum_tau cosft[nu,tau] proj(tau)
        W Bp       = [I - chi0]^-1 Bp    ->  wc[nu,q] = Bp[:,q]^T (W - I) Bp[:,q]
    residues:   chi0(w') = sum_tau 2 w_tau cosh(w' tau) proj(tau)   (w' < gap)
    root of w = eps_p + Sigma^CD(w) from wc (the one bracket-and-refine
    finder), Z from the closed-form slope
    reverse: the same blocks again, W Bp rebuilt per frequency, each block's
             chi0_bar folded straight into projbar(tau); the residues' rank-one
             adjoints folded into the SAME projbar; then one
             `polarizability_backward` and the Bp chain back to (X, D).

Peak memory is this rank's rows of proj(tau) and projbar(tau) (`ProjRows`),
one frequency's chi0 on the rank that factorizes it, one tau slice on the
rank that sweeps it, and the M-row tiles, all governed by one `tile_gb`: at
naux ~ 5000 a few GB, against the 90 GB of the full three-index tensor, and
independent of how many frequencies the CD quadrature has. Rebuilding W Bp in
the reverse pass costs one more factorization per frequency than holding it
would -- naux^3 each, against the sweep's M^2 (norb + naux) per tau -- and
removes the (nfreq, naux, norb) array.

On a large chromophore aggregate at a triple-zeta basis the reverse call's
peak falls from several hundred GB a rank with every block whole to about a
third of that by rows at 8 ranks. The explicit residue route holds C_ov by
particle-hole pair columns over the ranks (`ColumnRealScreening`), each rank a
1/nranks share; where even that share does not fit the rank's max_memory, the
route is refused (`require_explicit_fits`).

Residues -- states whose root has crossed a neighbouring orbital energy, which
is every state but the frontier pair -- need W at a REAL frequency. Below the
particle-hole gap it has the same imaginary-time form as the imaginary axis
(cos -> cosh) and comes out of proj(tau): `LaplaceRealScreening`, cubic, with
no O(N^4) object; its adjoint is a rank-one update of projbar per residue. The
tau grid has to carry the frequency -- its e_min at most gap - w' -- and that
is checked on the pair energies themselves, not assumed. Above the gap chi0
has real poles and no imaginary-time form; only the explicit backend serves it,
through C_ov = B[:, occ, virt], (naux, nocc*nvirt), built from (X, D) and
chained back to them -- the O(N^4) end of the route, and now confined to
states whose residues lie above the gap (inner valence and core). Each rank
builds and keeps its own pair columns of it; chi0 and the slope are reduced
over the ranks, and so are the adjoints chained back to (eps, X, D).

X and D may be `SlicedFactors`, each rank's grid rows of X_mo and D. Every
step above reads them whole -- the tau sweeps on both sides of each M^2 GEMM,
the slices Bp and C_ov as sums over the grid -- so each solve gathers X_mo and
D once at entry, holds them for the solve and its reverse pass and drops them
on return; the gathered arrays are the whole ones verbatim and every output is
the whole factors' bit for bit.
"""
import pickle
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import (BYTES_PER_GB, CONTINUATION_ROUTE,
                                         WINDOW_COLUMN_BLOCKS,
                                         EXPLICIT_RESIDUE_BLOCKS, HARTREE_TO_EV,
                                         ISDF_TILE_GB,
                                         MB_PER_GB,
                                         QP_CHAIN_BATCH_GB, QP_FORWARD_TEAM,
                                         QP_PAIR_GRAM_MEMBERS,
                                         RESIDUE_ROUTES_ALL,
                                         ZERO_FREQUENCY_ROUTES,
                                         LAPLACE_SCREENING_TOL, QP_ROOT_TOL,
                                         SOP_N_POLES)
from src.Base import progress
from src.Base.numerical_flags import flag
from src.Base.orbital_spaces import get_occ_virt_indices, ov_energies
from src.Base.utils.parallel.memory import allocation_max_memory_mb, left_mb
from src.Base.utils.parallel.mpi_grid import (OwnedSlices, agreement,
                                              broadcast_rows, contiguous_block,
                                              current_comm,
                                              exchange_blocks, lockstep,
                                              mpi_map, ordered_sliced_sum, ordered_sum,
                                              partition, reduce_max, reduce_sum)
from src.SingleReference.GW.contour_deformation import (
    cd_integral_weights, cd_pair_contraction_multi, gram_pair_contraction,
    contour_state_root, frequency_groups,
    residue_route_auto, screening_solver, static_term)
from src.SingleReference.GW.qp_states import scissor_route
from src.SingleReference.GW.real_screening import residue_set
from src.SingleReference.GW.sum_over_poles import (compressible,
                                                   degenerate_state_blocks,
                                                   pole_model_census,
                                                   sop_from_wc, support_of)
from src.gradients.gwbse.contour_deformation_adjoint import (
    ExplicitRealScreeningAdjoint as ExplicitRealScreening,
    LaplaceRealScreeningAdjoint as LaplaceRealScreening,
    integral_term_backward, residue_terms_backward, subspace_block,
    subspace_blocks, subspace_terms_backward, subspace_weights)
from src.gradients.gwbse.qp_factors import qp_factors
from src.gradients.gwbse.sum_over_poles_adjoint import sigma_sop_backward
from src.Solvers.qp_equation import qp_start, quasiparticle_weight
from src.Base.factorization.sliced_factors import GridTileRows, whole_factor
from src.Base.utils.timing import stage
from src.SingleReference.LinearResponse.imaginary_frequency import frequency_factor
from src.SingleReference.LinearResponse.space_time import (
    ProjRows, chi0_aux, dyson_screening, frequency_blocks, frequency_team,
    grid_factor_tiles, layout_numerics, layout_tile_gb,
    polarizability_projected_rows,
    polarizability_tile_rows, shared_with_helpers, team_frequencies,
    three_index_ov, three_index_slice, three_index_slices)
from src.gradients.rpa.space_time_adjoint import (
    factor_tiles, polarizability_backward, polarizability_backward_rows,
    three_index_ov_backward, three_index_ov_backward_tiles,
    three_index_slice_backward, three_index_slice_backward_rows)
from src.Base.factorization.factor_storage import (audit_view, is_sliced,
                                                   whole_shape)

# The routes whose Sigma is analytic in omega: the pole model and the frozen
# scissor integrate nothing on the contour-deformation quadrature.
ANALYTIC_ROUTES = frozenset({'sop', 'scissor'})
#: The route a pole-model state the pole condition does not admit takes,
#: resolved by `fallback_route`: one backend for every geometry of a walk.
FALLBACK_ROUTE = 'fallback'
#: The residue routes the kernels take: a residue backend, the pole model,
#: 'none' (refuse a residue) or 'auto' (a backend decided per geometry); the
#: continuation takes no contour and is solved by the chain itself.
KERNEL_RESIDUE_ROUTES = (frozenset(RESIDUE_ROUTES_ALL) - {CONTINUATION_ROUTE}
                         - frozenset(ZERO_FREQUENCY_ROUTES))



def frozen_root(w0, p):
    """The root the reference geometry selected for orbital p -- w0 a scalar,
    or a mapping orbital -> energy holding the reference's roots -- or None
    before it is frozen. Where p is judged before its root is known
    (`frozen_start`), and the root followed by energy where no accepted
    geometry has named a branch (`followed_branch`): re-deciding by weight
    at every geometry jumps branches where a satellite crosses the
    quasiparticle, and f(w) = w - eps_p - Sigma(w) has a zero of vanishing
    pole strength beside every pole of Sigma."""
    if isinstance(w0, Mapping):
        got = w0.get(int(p))
        return None if got is None else float(got)
    return None if w0 is None else float(w0)


def frozen_start(w0, p, eps, nocc):
    """Where orbital p is judged before its root is known: the frozen root,
    else `qp_start` (eps_p pushed toward the chemical potential)."""
    root = frozen_root(w0, p)
    return qp_start(eps, p, nocc) if root is None else root


def rescans_beside(z0, p, z_max=1.0):
    """Whether a followed root of p below QP_WINDOW_Z_MIN has its window
    rescanned for the largest weight beside it (the branch warning, and the
    quasiparticle kept where the followed root has lost it to that root,
    `find_qp_root`): unless the reference's root of p, of pole
    strength z0 (a mapping orbital -> Z frozen with w0), was no quasiparticle
    either. A state with no quasiparticle at the reference has no
    quasiparticle branch to lose; its satellites trade the largest weight at
    every geometry, and the rescan of its whole window was most of the cost of
    a displaced contour-deformation solve."""
    z = z0.get(int(p)) if isinstance(z0, Mapping) else None
    return z is None or quasiparticle_weight(z, z_max=z_max)


def followed_branch(follow, w0, p):
    """(w, labels): the root orbital p follows at this geometry and the
    labels of the poles that bracketed it (None where the poles are
    unknown), or None before a root is frozen; (w, labels, True) for a
    branch a walk has pinned, followed without a switch (`find_qp_root`).
    follow: a mapping orbital -> (w, labels[, True]), the branch the last
    accepted geometry kept; an orbital it
    does not name follows its frozen reference root w0 (`frozen_root`) by
    energy. Whatever the weight, nothing is refused: the solve says where
    the largest weight has left the branch (`find_qp_root`)."""
    got = follow.get(int(p)) if isinstance(follow, Mapping) else None
    if got is not None:
        w, labels, *keep = got
        out = float(w), (None if labels is None else tuple(labels))
        return out + (True,) if keep and keep[0] else out
    root = frozen_root(w0, p)
    return None if root is None else (root, None)


def require_static_terms(xc_correction, nstates):
    """Refuse per-state static terms that are not one per state of the set:
    `static_term` reads them by position, so a list left over from another
    set would put one orbital's correction on another."""
    if np.ndim(xc_correction) and np.size(xc_correction) != nstates:
        raise ValueError(f'{np.size(xc_correction)} static terms for a set '
                         f'of {nstates} states')


def frozen_on_pole_model(p, w0, sop_poles):
    """Whether the reference solve put orbital p on the pole model: True with
    its poles frozen, False with its root frozen and no poles, None before.

    The pole condition read at each geometry's start point is not one decision:
    the start is eps_p before the reference solve and the frozen root after it,
    and a state whose correction carries it across the wall (formaldehyde
    PBE0 orbitals 4, 5 and 10: reach 0.96 / 0.76 / 0.76 at eps_p, 1.35 /
    1.16 / 1.15 at the root) leaves the pole model for the quadrature at
    every displaced geometry, a step in the surface at the first one.
    """
    if isinstance(sop_poles, Mapping) and sop_poles.get(int(p)) is not None:
        return True
    if isinstance(w0, Mapping) and w0.get(int(p)) is not None:
        return False
    return None


def pole_model_route(residue_route, scissor, p, eps, nocc, w0,
                     sop_poles=None):
    """(route, shift, start) of orbital p before 'auto' is resolved.

    'sop' asks for the pole model; a state with a frozen scissor takes the
    shift instead, and one the pole condition does not admit at its start point
    falls back to FALLBACK_ROUTE (`fallback_route`: one residue backend for
    every geometry, where 'auto' would decide it per geometry and step the
    surface). Once the reference solve has frozen the state's root
    (w0) and its poles (sop_poles), that verdict is frozen with them
    (`frozen_on_pole_model`), as the scissor tiers are. Every other
    residue_route is taken as asked. Read off eps and the frozen start alone,
    never the grid, so a caller can tell before solving whether a set
    integrates anything on the quadrature.
    """
    start = frozen_start(w0, p, eps, nocc)
    route, shift = residue_route, None
    if route == 'sop':
        route, shift = scissor_route(scissor, p, eps, nocc, start)
        frozen = frozen_on_pole_model(p, w0, sop_poles)
        admitted = (compressible(start, eps, nocc)[0] if frozen is None
                    else frozen)
        if route == 'sop' and not admitted:
            route = FALLBACK_ROUTE
    return route, shift, start


def fallback_route():
    """The residue backend of a pole-model state the pole condition does not
    admit: 'explicit', the one backend that serves residues above the
    particle-hole gap, its C_ov held by pair columns over the ranks
    (`ColumnRealScreening`). Where even a rank's share does not fit it is
    refused (`require_explicit_fits`), not exchanged for a backend that would
    refuse such a residue later."""
    return 'explicit'


def window_cut(members, eps, nocc, scissor=None, frozen_roots=None,
               sop_poles=None):
    """[(orbital, reach)] of the `members` (indices of eps) that leave an
    admitted set as a window: on each side of the gap, the first member
    counted from the gap that the pole condition does not admit
    at the start point a fresh solve reads (`frozen_start`), and every member
    beyond it; reach is each one's at that point (`compressible`), below 1
    for an admitted member cut with its neighbours. scissor, frozen_roots
    (the reference's roots, `frozen_root`), sop_poles: what a chain has frozen (`pole_model_route`); none before its reference."""
    eps = np.asarray(eps, float)
    out = []
    occ = sorted((int(p) for p in members if int(p) < nocc),
                 key=lambda p: -eps[p])
    vir = sorted((int(p) for p in members if int(p) >= nocc),
                 key=lambda p: eps[p])
    for side in (occ, vir):
        for i, p in enumerate(side):
            if pole_model_route('sop', scissor, p, eps, nocc, frozen_roots,
                                sop_poles)[0] == FALLBACK_ROUTE:
                out += side[i:]
                break
    return [(p, float(compressible(frozen_start(frozen_roots, p, eps, nocc), eps,
                                   nocc)[1])) for p in sorted(out)]


def explicit_residue_gb(naux, n_ov, nranks):
    """GB one rank holds for the explicit residue backend: EXPLICIT_RESIDUE_BLOCKS
    blocks of its share of C_ov's pair columns, (naux, ceil(n_ov / nranks)),
    and chi0, W and the solve's copy of it, (naux, naux) each. The tiles of
    the C_ov build and its backward are the kernels' own working budget and
    are not counted here."""
    cols = -(-int(n_ov) // max(int(nranks), 1))
    return ((EXPLICIT_RESIDUE_BLOCKS * naux * cols + 3 * naux * naux) * 8
            / BYTES_PER_GB)


def carried_analytically(states, eps, nocc, residue_route, scissor, w0,
                         sop_poles=None):
    """Whether every state of the set takes the pole model or a frozen
    scissor (`ANALYTIC_ROUTES`), so that nothing of the set is integrated on
    the contour-deformation quadrature and the grid only feeds the pole fits
    (`QuasiparticleSet.fix_cd_grid` sizes it for that)."""
    return all(pole_model_route(residue_route, scissor, int(p), eps, nocc, w0,
                                sop_poles)[0] in ANALYTIC_ROUTES
               for p in np.atleast_1d(states))


def _stride_kw(sop_stride):
    """`stride=` for `sop_from_wc`, or nothing when the default is wanted.

    The poles are placed from every stride-th column (default
    SOP_FIT_STRIDE, every column: a subset is not invariant under a rotation
    of degenerate orbitals). Placement is a stronger lever on dSigma/domega
    than on Sigma, so this is a knob a gradient study needs and an energy
    one does not.
    """
    return {} if sop_stride is None else {'stride': int(sop_stride)}


def sop_model(wc, nu_points, eps, nocc, p, sop_poles, n_poles, sop_stride):
    """(support, amplitudes) of orbital p's pole model, on the frozen
    `PoleSupport` if any.

    The pole positions and the poles each column's residues sit on (the
    active sets) are a realization of Sigma(omega), fitted on the reference
    geometry's wc and then held: the adjoint (`sigma_sop_backward`)
    differentiates A = F_a^+ wc at FIXED poles and active sets, so a set
    re-fitted per geometry makes the force the derivative of a different
    surface from the one the energy walks. With both frozen only the
    amplitudes move, and they are linear in wc.

    sop_poles: a mapping orbital -> frozen `PoleSupport` (or pole positions,
               every pole active), or None; an orbital it does not name is
               fitted here (`sop_from_wc`).
    """
    frozen = None if sop_poles is None else sop_poles.get(int(p))
    if frozen is None:
        return sop_from_wc(wc, nu_points, eps, nocc, n_poles=n_poles,
                           **_stride_kw(sop_stride))
    support = support_of(frozen)
    return support, support.amplitudes(wc, nu_points)


def forward_team(n, size, cap):
    """Ranks a frequency of the forward pass's pair contraction is shared by:
    QP_FORWARD_TEAM where it divides the ranks, exceeds the reverse pass's
    `frequency_team` and leaves a rank no more frequencies than `cap`, the
    frequencies one held group of the contraction takes; else
    `frequency_team`. A team's member 0 owns its round-robin share of the n
    frequencies (`team_frequencies`), and each slice reaches one member of
    each team (`OwnedSlices.fetch_batch`), so a rank receives 1/team of the
    slices whatever n is. Who computes an entry, never what it is."""
    base = frequency_team(n, size)
    team = QP_FORWARD_TEAM
    if size < 2 or team <= base or size % team:
        return base
    return team if -(-n * team // size) <= cap else base


def slices_over_ranks(X, D, states, tile_gb, comm=None):
    """`OwnedSlices` of B_p for p in states, each slice built by its owner and
    held there alone; serially every slice on the one rank. comm None is
    `current_comm()`.

    A slice is O(M naux norb), one per state, so a window of hundreds of
    states built or held on every rank is a cost no rank count divides (35 MB
    a state at 60 atoms on an augmented double-zeta basis). Each slice is the
    serial `three_index_slice` call on the same whole factors, and a rank that
    reads another's gets its bits verbatim (`OwnedSlices.fetch`).

    On `SlicedFactors` (D another gauge on X's rows, or X's own) every rank
    reads the grid once in the same tiles, each tile's rows fetched from
    their owners, and builds its own slices from them
    (`three_index_slices`): the same bits, and neither factor whole.
    """
    comm = current_comm() if comm is None else comm
    out = OwnedSlices(len(states), (whole_shape(D, 'D')[1],
                                    whole_shape(X, 'X_mo')[1]), comm)
    if is_sliced(X):
        mine = list(out.mine())
        for i, Bp in zip(mine, three_index_slices(
                X, D, [int(states[i]) for i in mine],
                layout_numerics(tile_gb))):
            out.put(i, Bp)
        return out
    for i in out.mine():
        out.put(i, three_index_slice(X, D, int(states[i]), tile_gb=tile_gb))
    return out


def residue_columns(slices, i, cols):
    """Slice i of `slices` (`OwnedSlices`) on every rank for a read of its
    columns `cols` alone: the owner's own array; elsewhere an array of the
    slice's shape holding the owner's bits in those columns and zeros in the
    rest. A collective, like `OwnedSlices.fetch`, moving len(cols) columns
    where the fetch moves the whole slice."""
    i, cols = int(i), list(cols)
    if slices.size == 1:
        return slices.held[i]
    owner = slices.owner(i)
    if slices.rank == owner:
        broadcast_rows(np.ascontiguousarray(slices.held[i][:, cols]), owner,
                       slices.comm)
        return slices.held[i]
    part = broadcast_rows(np.empty((slices.shape[0], len(cols))), owner,
                          slices.comm)
    out = np.zeros(slices.shape)
    out[:, cols] = part
    return out


def pole_fits_needed(states, eps, nocc, residue_route, scissor, w0,
                     sop_poles):
    """The positions in `states` of the pole-model states with no frozen
    poles: the fits pass 1 makes, in state order."""
    if residue_route != 'sop':
        return []
    return [si for si, p in enumerate(states)
            if (sop_poles is None or sop_poles.get(int(p)) is None)
            and pole_model_route(residue_route, scissor, int(p), eps, nocc,
                                 w0, sop_poles)[0] == 'sop']


def pole_fit_rounds(need, states, eps, nranks):
    """{position: the positions fitted in its round} for the positions `need`
    (into `states`): rounds of up to `nranks` degenerate blocks
    (`degenerate_state_blocks`), one block a rank, in order of their first
    member. A block is never split over rounds: its members share the one
    `PoleSupport` fitted to their contractions summed. A member fitted on
    its own wc alone (a round of one state, serially) gives its partners
    other poles and active sets, a pole model that does not rotate with the
    block's orbitals, and a force that misses the surface along any
    displacement that splits the block."""
    blocks = degenerate_state_blocks(need, states, eps)
    step = max(int(nranks), 1)
    out = {}
    for r0 in range(0, len(blocks), step):
        rnd = sorted(si for b in blocks[r0:r0 + step] for si in b)
        out.update({si: rnd for si in rnd})
    return out


def fit_poles_over_ranks(states, wcs, nu_points, eps, nocc, residue_route,
                         scissor, w0, sop_poles, n_poles, sop_stride,
                         comm=None):
    """`sop_poles` with the fit of every pole-model state it lacks added, the
    fits striped over the ranks (`mpi_map`) and gathered onto every one;
    comm None is `current_comm()`.

    The fit is a dense least squares of about norb^3 a state, the one cost of
    pass 1 that grows with the molecule. It reads only the state's wc, which
    is reduced and identical on every rank, so the owner's poles are the
    serial poles bitwise; `sop_model` then reads them as frozen poles, and
    the amplitudes are the call `sop_from_wc` would have made. The states
    fitted are those pass 1 sends to the pole model (route, scissor tier,
    compression condition at the start point) and has no frozen poles for.
    """
    need = pole_fits_needed(states, eps, nocc, residue_route, scissor, w0,
                            sop_poles)
    if not need:
        return sop_poles
    blocks = degenerate_state_blocks(need, states, eps)

    def fit(k):
        return sop_from_wc(sum(np.asarray(wcs[si], float) for si in blocks[k]),
                           nu_points, eps, nocc, n_poles=n_poles,
                           **_stride_kw(sop_stride))[0]

    comm = current_comm() if comm is None else comm
    out = dict(sop_poles or {})
    for block, support in zip(blocks, mpi_map(fit, list(range(len(blocks))),
                                              comm)):
        for si in block:
            out[int(states[si])] = support
    return out


def fit_window_poles(wcs, orbitals, nu_points, eps, nocc, qp, comm=None):
    """{orbital: `PoleSupport`} fitted to each orbital's own diagonal
    contraction (`sop_from_wc` on wcs[k] for orbitals[k]; a degenerate block
    of them on their sum, `degenerate_state_blocks`), striped over the ranks
    and gathered onto every one as `fit_poles_over_ranks` does: the poles an
    off-diagonal window takes for an orbital the pole model does not carry.
    The wcs are reduced, identical on every rank, so every rank holds the
    serial poles bitwise. qp: the `QPNumerics` (its n_poles and sop_stride)."""
    if not len(orbitals):
        return {}
    blocks = degenerate_state_blocks(range(len(orbitals)), orbitals, eps)

    def fit(k):
        return sop_from_wc(sum(np.asarray(wcs[i], float) for i in blocks[k]),
                           nu_points, eps, nocc, n_poles=qp.n_poles,
                           **_stride_kw(qp.sop_stride))[0]

    comm = current_comm() if comm is None else comm
    out = {}
    for block, support in zip(blocks, mpi_map(fit, list(range(len(blocks))),
                                              comm)):
        for i in block:
            out[int(orbitals[i])] = support
    return out


def pair_subspaces(pairs):
    """The states joined by `pairs` [(i, j, ...)], in connected sets: each a
    frozenset, in order of their first pair. A quasiparticle-Hamiltonian
    pair joins two states of one subspace, so these are its subspaces."""
    parent = {}

    def root(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    for i, j, *_ in pairs:
        for s in (int(i), int(j)):
            parent.setdefault(s, s)
        parent[root(int(j))] = root(int(i))
    out = {}
    for i, *_ in pairs:
        out.setdefault(root(int(i)), set())
    for s in parent:
        out[root(s)].add(s)
    return [frozenset(c) for c in out.values()]


def integral_term_reverse(state, Bp, WtB, k):
    """(Bp_bar, chi0_bar, eps_bar) of ONE contour-deformation frequency for one state.

    Sigma^int_p(w) = -(1/pi) sum_kq c[k,q] wc[k,q] with the weights of
    `cd_integral_weights`, so at a fixed frequency the adjoint on the
    screening is the weight vector c[k, :] on wc[k, :] -- which
    `integral_term_backward` pushes back onto the state's slice and onto
    chi0(i.nu_k) -- and the explicit eps dependence of the weights gives the
    third term. On the pole-model route the omega dependence is analytic and
    `wc_bar` already holds the whole weight, so that term is zero.

    state: one entry of the reverse pass's active set -- its Z-weighted
    adjoint `zw`, the weights `c` and `dc` at its root (`integral_state`) and
    `wc_bar` or None; Bp its slice, WtB = W(i.nu_k) Bp. A paired state's
    Bp_bar and chi0_bar are taken with its subspace's pairs
    (`subspace_block` on `integral_weights`) and its eps_bar by
    `integral_eps_term`.
    """
    if state['wc_bar'] is not None:
        bb, _, cb = integral_term_backward(Bp, WtB, state['wc_bar'][k])
        return bb, cb, 0.0
    coeff = -state['zw'] / np.pi
    bb, wck, cb = integral_term_backward(Bp, WtB, coeff * state['c'][k])
    return bb, cb, -coeff * wck * state['dc'][k]


def integral_eps_term(state, B, WtB, k, q0, q1):
    """The eps_bar term (q1 - q0,) of a PAIRED state at frequency k on
    orbitals q0..q1, from its slice's columns B and their solves WtB = W B:
    what `integral_term_reverse` gives an unpaired state, whose Bp_bar and
    chi0_bar come with the subspace's instead."""
    if state['wc_bar'] is not None:
        return np.zeros(q1 - q0)
    wck = np.einsum('Pq,Pq->q', B, WtB - B)
    return state['zw'] / np.pi * wck * state['dc'][k][q0:q1]


def integral_weights(state, k):
    """The weights (norb,) `integral_term_reverse` puts on the state's
    contraction at frequency k."""
    if state['wc_bar'] is not None:
        return state['wc_bar'][k]
    return -state['zw'] / np.pi * state['c'][k]


def integral_state(zw, w_star, eps, nu_points, nu_weights, wc_bar=None,
                   **extra):
    """One entry of the reverse pass's active set (`integral_term_reverse`):
    the integral term's weights at the root are computed once, for every
    frequency, because the exact singular part puts the near-pole correction
    on the two smallest nodes whichever rank owns them. The state's slice is
    not in it: the slices stay with their owners (`OwnedSlices`)."""
    state = dict(zw=zw, wc_bar=wc_bar, **extra)
    if wc_bar is None:
        state['c'], state['dc'] = cd_integral_weights(w_star - eps, nu_points,
                                                      nu_weights)
    return state

class ExplicitResidueMember(RuntimeWarning):
    """A member of the explicit set the pole condition does not admit to the
    pole model takes the explicit residue backend (`fallback_route`), named
    with its root, Z and how far it failed the test
    (`explicit_member_reason`)."""


def explicit_member_reason(p, start, eps, nocc):
    """Why orbital p, judged at `start`, is not admitted by the pole condition
    (`sum_over_poles.compressible`): the test is that every pole of G the
    contour sweeps lies closer to `start` than the particle-hole gap E_g;
    `reach` is the worst one in units of E_g (admitted below 1), `pole` the
    orbital it belongs to, `distance_eV` its distance and `gap_eV` E_g."""
    gap = float(ov_energies(eps, nocc).min())
    swept = residue_set(eps, nocc, start)
    q = (max((int(q) for q, _ in swept), key=lambda q: abs(eps[q] - start))
         if swept else None)
    distance = 0.0 if q is None else abs(float(eps[q]) - start)
    return {'test': 'pole condition: every swept pole within E_g of the root',
            'start_eV': float(start) * HARTREE_TO_EV,
            'reach': distance / gap, 'pole': q,
            'distance_eV': distance * HARTREE_TO_EV,
            'gap_eV': gap * HARTREE_TO_EV}


def least_left_mb(max_memory, comm=None):
    """The least MB any rank has left of max_memory (`left_mb`), the same
    number on every rank."""
    least = np.array([-left_mb(max_memory)])
    if comm is not None and comm.Get_size() > 1:
        least = reduce_max(least, comm)
    return -float(least[0])


def require_explicit_fits(naux, n_ov, p, max_memory, comm=None):
    """Refuse the explicit residue backend where a rank's share does not fit.

    Each rank holds C_ov's pair columns of its own (`ColumnRealScreening`), so the
    need is `explicit_residue_gb` at this rank count, against what is left of
    the rank's budget: max_memory (MB a rank, pyscf's convention; None takes
    the rank's share of the SLURM allocation, and off SLURM nothing is
    checked) less what the process holds already (`left_mb`). Decided over
    every rank at once, so all refuse or none does. The pole model ('sop')
    serves the same set without a block; more ranks shrink the share.
    """
    if max_memory is None:
        max_memory = allocation_max_memory_mb(default=None)
    if max_memory is None:
        return
    nranks = 1 if comm is None else comm.Get_size()
    need = explicit_residue_gb(naux, n_ov, nranks)
    left = left_mb(max_memory) / MB_PER_GB
    short = np.array([1.0 if need > left else 0.0, left])
    if nranks > 1:
        # how many ranks fall short, and the least any rank has left
        reduce_sum(short[:1], comm)
        short[1] = -reduce_max(np.array([-left]), comm)[0]
    if short[0] > 0:
        raise MemoryError(
            f"residue_route 'explicit' (state {int(p)}) needs {need:.3g} GB a "
            f"rank: C_ov = B[:, occ, virt] is ({naux}, {n_ov}), held by pair "
            f"columns over {nranks} rank(s), {EXPLICIT_RESIDUE_BLOCKS} blocks "
            f"of a rank's share at once beside chi0 and W; the least any rank "
            f"has left of max_memory ({max_memory:.0f} MB) is "
            f"{short[1]:.3g} GB. Run on more ranks, raise --max-memory, or use "
            f"residue_route='sop' (the pole model, no block).")


def reverse_working_set_gb(naux, norb, widest, held, owned, proj_gb,
                           states, block):
    """{part: GB a rank} the integral term's reverse pass
    (`QPSetGradient.reverse_frequencies`) adds to what the forward left:

      * 'accumulators': the adjoints of the tape, B_p_bar of the `owned`
        slices (naux, norb) and proj_bar, the size of this rank's proj(tau)
        rows (`proj_gb`);
      * 'held frequencies': `held` frequencies of a group at once, each its
        chi0, factor and chi0_bar (naux, naux) and the passing state's slice;
      * 'subspace blocks': the `widest` subspace of quasiparticle pairs taken
        by orbital blocks (`close`): its states' columns, their solves, the
        two block buffers and a term a held frequency, (naux, block, widest)
        each, `block` orbitals wide (the width the pass's budget gives it);
        none without pairs;
      * 'chain batch': the B_p_bar terms of the `states` waiting to be
        chained, at most QP_CHAIN_BATCH_GB.

    The subspace's part does not grow with the subspace past tile_gb: its
    blocks narrow instead."""
    slice_gb = naux * norb * 8 / BYTES_PER_GB
    per_freq = 3 * naux * naux * 8 / BYTES_PER_GB + slice_gb
    return {'accumulators': owned * slice_gb + proj_gb,
            'held frequencies': held * per_freq,
            'subspace blocks': (5 + held) * widest * naux * min(norb, block)
                               * 8 / BYTES_PER_GB,
            'chain batch': min(QP_CHAIN_BATCH_GB,
                               states * (4 * held + 4) * slice_gb)}


def require_working_set_fits(step, parts, named, max_memory, comm=None,
                             remedy='Run on more ranks or raise --max-memory.'):
    """Refuse a step whose working set `parts` ({part: GB a rank}) exceeds
    what is left of the rank's budget, before it allocates.

    max_memory: MB a rank (pyscf's convention; None takes the rank's share of
    the SLURM allocation, and off SLURM nothing is checked), less what the
    process holds already (`left_mb`). Decided over every rank at once, so
    all refuse or none does; the most any rank needs against the least any
    rank has left. named: {name: value} of the sizes the parts are made of,
    named in the refusal and in one progress line (`progress.note`). Returns
    the need, GB a rank."""
    need = float(sum(parts.values()))
    progress.note(f'{step}: about {need:.3g} GB a rank ('
                  + ', '.join(f'{k} {v:.3g}' for k, v in parts.items())
                  + '; ' + ', '.join(f'{k} {v}' for k, v in named.items())
                  + ')')
    if max_memory is None:
        max_memory = allocation_max_memory_mb(default=None)
    if max_memory is None:
        return need
    left = left_mb(max_memory) / MB_PER_GB
    worst = np.array([need - left, -left])
    if comm is not None and comm.Get_size() > 1:
        worst = reduce_max(worst, comm)
    if worst[0] > 0:
        raise MemoryError(
            f'{step} needs about {need:.3g} GB a rank ('
            + ', '.join(f'{k} {v:.3g}' for k, v in parts.items())
            + '; ' + ', '.join(f'{k} {v}' for k, v in named.items())
            + f') and a rank has {-worst[1]:.3g} GB left of max_memory '
            f'({max_memory:.0f} MB). {remedy}')
    return need


class ColumnRealScreening(ExplicitRealScreening):
    """The explicit real-frequency backend on this rank's pair columns of C_ov.

    chi0(freq) = 2 C_ov f C_ov^T is a sum over the particle-hole pairs, so
    each rank holds the columns `contiguous_block` gives it, (naux, its
    pairs), forms its part of chi0 and of the slope, and one all-reduce of
    (naux, naux), or of one number, completes them on every rank: the block
    is cut by the rank count, the reductions are naux^2. The pushes stay on
    the rank's columns (Cov_bar, d_bar); `adjoints` reduces eps_bar, and the
    caller chains Cov_bar through `three_index_ov_backward(columns=)` and
    reduces what that returns. Every rank calls every method together (the
    residue roots are replicated). On one rank the columns are all of them
    and every call is the explicit backend's own, bit for bit.
    """

    def __init__(self, C_cols, eps, nocc, columns, comm=None):
        super().__init__(C_cols, eps, nocc)
        self.columns, self.comm = columns, comm
        self.reduced = comm is not None and comm.Get_size() > 1
        if self.reduced:
            self.d = self.d[columns[0]:columns[1]]
            self.d_bar = np.zeros_like(self.d)

    def apply(self, freq, b):
        if not self.reduced:
            return super().apply(freq, b)
        chi0 = chi0_aux([(self.C_ov, frequency_factor(self.d, freq, False,
                                                      self.eta))], 2.0)
        return dyson_screening(reduce_sum(chi0, self.comm)) @ b

    def slope(self, freq, y):
        if not self.reduced:
            return super().slope(freq, y)
        z = self.C_ov.T @ y
        part = np.array([frequency_factor(self.d, freq, False, self.eta,
                                          slopes=True)[2] @ z ** 2])
        return 2.0 * float(reduce_sum(part, self.comm)[0])

    def adjoints(self):
        if not self.reduced:
            return super().adjoints()
        occ, virt = get_occ_virt_indices(self.eps, self.nocc)
        d_bar = np.zeros(len(occ) * len(virt))
        d_bar[self.columns[0]:self.columns[1]] = self.d_bar
        reduce_sum(d_bar, self.comm)
        eps_bar = np.zeros_like(self.eps)
        d4 = d_bar.reshape(len(occ), len(virt))
        eps_bar[virt] += d4.sum(axis=0)
        eps_bar[occ] -= d4.sum(axis=1)
        if self.Cov_bar is None:
            return eps_bar, np.zeros_like(self.C_ov)
        return eps_bar, self.Cov_bar


def fold_residue_adjoints(proj_bar, backends, tau_indices=None):
    """Add the Laplace residues' adjoints on proj(tau) into proj_bar, in place.

    One (naux, naux) slice at a time: the backends' slices summed in state
    order from zero, then added to proj_bar -- the association of a zeroed
    projbar the whole per-state arrays were added into before the integral
    term's, so the result is that sum bit for bit and no per-state array
    exists. With no backend every slice gains an exact zero, as the zeroed
    projbar gave it. tau_indices: the slices the reverse sweep reads (a tau
    partition), the rest being unread.

    proj_bar may be `ProjRows`: every slice then gains its rows alone, the
    same elements with the same operations, for whichever rank sweeps it.
    """
    if isinstance(proj_bar, ProjRows):
        for k in range(proj_bar.shape[0]):
            s = np.zeros(proj_bar.rows.shape[1:])
            for rs in backends:
                s += rs.slice_adjoint(k, (proj_bar.r0, proj_bar.r1))
            proj_bar.rows[k] += s
        return
    which = (range(len(proj_bar)) if tau_indices is None
             else np.atleast_1d(tau_indices))
    for k in which:
        s = np.zeros(proj_bar.shape[1:])
        for rs in backends:
            s += rs.slice_adjoint(k)
        proj_bar[k] += s


def qp_gradient_space_time(X, D, eps, nocc, grid, nu_points, nu_weights, p,
                           *, residue_route, mu=None, xc_correction=0.0,
                           w0=None, tol=QP_ROOT_TOL,
                           laplace_tol=LAPLACE_SCREENING_TOL,
                           want_grad=True, tile_gb=ISDF_TILE_GB,
                           follow=None, route_out=None,
                           n_poles=SOP_N_POLES, sop_stride=None,
                           scissor=None, sop_poles=None, comm=None, z0=None,
                           max_memory=None):
    """(eps^QP_p, Z, eps_bar, X_bar, D_bar), or (eps^QP_p, Z) with want_grad=False.

    `qp_set_gradient` of the one state p at weight one (zero without a
    gradient): the same routes, frozen arguments, partition over the ranks
    and bits. grid, residue_route, w0, z0, follow, sop_poles, comm and
    max_memory are that function's; xc_correction is p's static term.
    route_out: a dict, if given, receives 'residue_route', 'residues',
               'weights', 'roots', 'labels', 'branches' and 'sop_poles'.
    """
    p = int(p)
    solved = {}
    roots, eps_bar, X_bar, D_bar = qp_set_gradient(
        X, D, eps, nocc, grid, nu_points, nu_weights, [p],
        [1.0 if want_grad else 0.0], mu=mu, xc_correction=xc_correction,
        w0=w0, tol=tol, residue_route=residue_route, laplace_tol=laplace_tol,
        tile_gb=tile_gb, follow=follow, route_out=solved,
        n_poles=n_poles, sop_stride=sop_stride, scissor=scissor,
        sop_poles=sop_poles, comm=comm, keep_tape=False, z0=z0,
        max_memory=max_memory)
    w_star, z = float(roots[0]), float(solved['z'][0])
    if route_out is not None:
        route_out['residue_route'] = solved['routes'][p]
        route_out['residues'] = solved['residues'][p]
        route_out['weights'] = solved['weights']
        route_out['roots'] = solved['roots']
        route_out['sop_poles'] = solved['sop_poles']
    if not want_grad:
        return w_star, z
    # a state with no adjoint on the factors (a frozen scissor) comes back as
    # read-only zeros; a caller adds into them
    if not X_bar.flags.writeable:
        X_bar, D_bar = np.zeros(X_bar.shape), np.zeros(D_bar.shape)
    return w_star, z, eps_bar, X_bar, D_bar


def portable_error(err):
    """`err` itself where it pickles, else a RuntimeError carrying its type
    and text: an exception one rank hands the others in place of a result."""
    try:
        pickle.dumps(err)
    except Exception:
        return RuntimeError(f'{type(err).__name__}: {err}')
    return err


@dataclass
class QPSetTape:
    """What `qp_set_gradient`'s forward built, for a later call to read back.

    proj(tau) held by rows, the states' slices Bps (`OwnedSlices`, each on
    its owner) and their contractions wcs, with the arguments they were built from: the factor objects
    themselves, eps, mu, the tile budget, the states, the tau points and the
    transform onto the CD frequencies. A later call on the same objects and
    bits reads proj and Bps from here, and wcs as well when the frequency
    axis is also the same -- the same arrays, so the same bits. pair_wcs:
    {(i, j): wc_ij}, the off-diagonal contractions the frequency pass took
    beside wcs (`qp_set_gradient`'s wc_pairs), read by `pair_contractions`.
    `release`
    drops the arrays once no later call is to read them, and a released tape
    applies to nothing. C_ov, the explicit residues' three-index block, is
    kept only while the solve that built it repeats (`drop_residues`).
    """

    X: object
    D: object
    eps: np.ndarray
    mu: object
    tile_gb: float
    states: np.ndarray
    tau_points: np.ndarray
    cosft_wt: np.ndarray
    proj_tau: ProjRows
    Bps: OwnedSlices
    wcs: list
    C_ov: object = None
    pair_wcs: dict = None

    def release(self):
        """Drop what the tape holds."""
        self.X = self.D = self.proj_tau = self.Bps = self.wcs = None
        self.C_ov = self.pair_wcs = None

    def drop_residues(self):
        """Drop C_ov, once the solve that built it no longer repeats."""
        self.C_ov = None

    def reads(self, X, D, eps, mu, tile_gb, states, grid):
        """(proj and Bps apply, wcs apply as well) for a call on these."""
        same = (self.proj_tau is not None and self.X is X and self.D is D
                and np.array_equal(self.eps, eps) and self.mu == mu
                and self.tile_gb == tile_gb
                and np.array_equal(self.states, states)
                and np.array_equal(self.tau_points, grid.tau_points))
        return same, same and np.array_equal(self.cosft_wt, grid.cosft_wt)


@dataclass(eq=False)
class QPSetPass:
    """One `qp_set_gradient` call: its arguments, locked to rank 0's on
    construction, and what each pass hands the next. The passes run in the
    order the methods are listed, every statement and collective in the order
    of the one-function form."""

    X: object
    D: object
    eps: object
    nocc: int
    grid: object
    nu_points: object
    nu_weights: object
    states: object
    weights: object
    residue_route: str
    mu: object
    xc_correction: object
    w0: object
    tol: float
    laplace_tol: float
    tile_gb: float
    follow: object
    route_out: object
    n_poles: int
    sop_stride: object
    scissor: object
    sop_poles: object
    comm: object
    rows_block: object
    tape: object
    timer: object
    pairs: object
    keep_tape: bool
    z0: object = None
    wc_pairs: object = ()
    max_memory: object = None
    passive: object = ()

    def __post_init__(self):
        (X, D, eps, nocc, grid, nu_points, nu_weights, states, weights,
         residue_route, mu, xc_correction, w0, tol, laplace_tol, tile_gb,
         follow, route_out, n_poles, sop_stride, scissor, sop_poles,
         comm, rows_block, tape, timer, pairs, keep_tape) = (
            self.X, self.D, self.eps, self.nocc, self.grid, self.nu_points,
            self.nu_weights, self.states, self.weights, self.residue_route,
            self.mu, self.xc_correction, self.w0, self.tol, self.laplace_tol,
            self.tile_gb, self.follow, self.route_out, self.n_poles,
            self.sop_stride, self.scissor, self.sop_poles, self.comm,
            self.rows_block, self.tape, self.timer, self.pairs,
            self.keep_tape)
        eps = np.asarray(eps, float)
        self.X_in, self.D_in = X, D
        # the interaction as the passes read it (`qp_factors`): the separable
        # factors whole or by rows, or the density-fitted factor; its kernels
        # tile by the pass's own budget
        self.fac = qp_factors(X, D)
        self.fac.tile_gb = self.tile_gb
        self.paired = {s for i, j, _ in pairs for s in (int(i), int(j))}
        self.subspaces = pair_subspaces(pairs)
        states = np.atleast_1d(states)
        weights = np.atleast_1d(weights)
        require_static_terms(xc_correction, len(states))
        nu_points = np.asarray(nu_points)
        if len(nu_points) != grid.cosft_wt.shape[0]:
            raise ValueError("the grid's frequency axis must be the CD "
                             "quadrature")
        comm = current_comm() if comm is None else comm
        rank, nranks = ((comm.Get_rank(), comm.Get_size()) if comm is not None
                        else (0, 1))
        if nranks > 1:
            # Before the routes are chosen: they are read off eps, and with
            # the weights' zeros they set the active set whose adjoints pass 2
            # reduces as one buffer.
            eps, weights = lockstep((eps, weights), comm)
            # the pairs set the collective fetches of the frequency pass
            self.wc_pairs = lockstep(
                np.asarray(self.wc_pairs, int).reshape(-1, 2), comm)
            self.passive = lockstep(np.asarray(self.passive, int).ravel(),
                                    comm)
            agreement((*self.fac.audited(), xc_correction, w0,
                       follow, scissor, sop_poles, self.z0),
                      comm, audit_only=True, label='qp_set_gradient inputs')
        self.wc_pairs = [(int(i), int(j)) for i, j in self.wc_pairs]
        # the states whose slices and contractions the pass takes: the set,
        # then the passive orbitals, which solve no root
        self.passive = np.asarray(self.passive, int).ravel()
        self.covered = (states if not len(self.passive) else
                        np.concatenate([np.asarray(states, int),
                                        self.passive]))
        self.tau_mine = (partition(grid.ntau, rank, nranks) if nranks > 1
                         else None)
        # more ranks than twice the frequencies: each frequency's owner
        # shares it with the ranks after it (`team_frequencies`)
        self.team = frequency_team(len(nu_points), nranks) if nranks > 1 else 1
        self.nu_mine = (team_frequencies(len(nu_points), rank, nranks, self.team)
                        if nranks > 1 else None)
        self.whole = {}
        (self.eps, self.nocc, self.grid, self.nu_points, self.nu_weights,
         self.states, self.weights, self.residue_route, self.mu,
         self.xc_correction, self.w0, self.tol, self.laplace_tol,
         self.tile_gb, self.follow, self.route_out, self.n_poles,
         self.sop_stride, self.scissor, self.sop_poles, self.comm,
         self.rows_block, self.tape, self.timer, self.pairs,
         self.keep_tape) = (eps, nocc, grid, nu_points, nu_weights, states,
                            weights, residue_route, mu, xc_correction, w0,
                            tol, laplace_tol, tile_gb, follow, route_out,
                            n_poles, sop_stride, scissor, sop_poles, comm,
                            rows_block, tape, timer, pairs, keep_tape)
        self.rank, self.nranks = rank, nranks
        # every layout reads the factors in the fixed grid tiles
        # (`SeparableFactors.on_tiles`), serially and over ranks alike, so
        # every call's shape is set by the grid alone and the serial bits are
        # every rank count's
        self.fac.on_tiles = True

    def forward_contraction(self):
        """proj(tau), the slices B_p and their screening contractions wc_p
        over the CD frequencies: read from the tape where it applies."""
        eps, mu, tile_gb, states, grid = (
            self.eps, self.mu, self.tile_gb, self.covered, self.grid)
        tape, timer, comm, route_out = (self.tape, self.timer, self.comm,
                                        self.route_out)
        same, same_wc = ((False, False) if tape is None
                         else tape.reads(*self.fac.key, eps, mu, tile_gb,
                                         states, grid))
        if same:
            proj_tau, Bps = tape.proj_tau, tape.Bps
        else:
            with stage(timer, 'qp_set.tau_sweep'), stage(None, 'qp_sigma'):
                proj_tau = self.fac.proj_rows(eps, self.nocc,
                                              grid.tau_points, mu, comm)
                Bps = self.fac.slices(states, comm)
        self.naux = proj_tau.shape[-1]
        self.eye = np.eye(self.naux)
        self.eps_bar = np.zeros_like(eps)
        self.w_stars = np.zeros(len(self.states))
        self.routes, self.weights_of, self.roots, self.fitted = {}, {}, {}, {}
        self.labels, self.branches = {}, {}
        self.C_ov = None
        self.residues = {}
        self.explicit_members = []
        self.z_of = np.zeros(len(self.states))

        if same_wc:
            wcs, pair_wcs = tape.wcs, tape.pair_wcs
        else:
            # the off-diagonal pairs ride on the diagonal solves: at each
            # frequency [W - 1] B_j serves wc_jj and every wc_ij alike
            n = len(states)
            with stage(timer, 'qp_set.frequency_pass'), stage(None, 'qp_sigma'):
                # the forward pass shares a frequency more widely than the
                # reverse (`forward_team`): its terms are per entry, not summed
                # at an owner
                # one held group: a factor and its solve's transient a
                # frequency (`cd_pair_contraction_multi`)
                k0, k1 = frequency_blocks(len(self.nu_points), self.naux,
                                          tile_gb, live=2)[0]
                team = (forward_team(len(self.nu_points), self.nranks,
                                     k1 - k0)
                        if self.nranks > 1 else 1)
                wcs = cd_pair_contraction_multi(
                    proj_tau, grid.cosft_wt, Bps,
                    [(i, i) for i in range(n)] + self.wc_pairs,
                    tile_gb=tile_gb,
                    freq_indices=(team_frequencies(
                        len(self.nu_points), self.rank, self.nranks, team)
                        if self.nranks > 1 else None),
                    team=team)
                if self.nranks > 1:
                    wcs = list(reduce_sum(np.stack(wcs), comm))
            pair_wcs = dict(zip(self.wc_pairs, wcs[n:]))
            wcs = wcs[:n]
        if route_out is not None and self.keep_tape:
            route_out['tape'] = QPSetTape(*self.fac.key, eps.copy(), mu, tile_gb,
                                          states.copy(),
                                          np.array(grid.tau_points),
                                          np.array(grid.cosft_wt), proj_tau,
                                          Bps, wcs, pair_wcs=pair_wcs)
        self.same, self.proj_tau, self.Bps, self.wcs = same, proj_tau, Bps, wcs

    def solve_states(self):
        """PASS 1 -- every state's route, root and residue set, and the
        states that carry an adjoint (`active`).

        The states go in rounds of one a rank. The pole-model roots, which
        read wc alone, are taken one a rank and shared (`_pole_model_roots`);
        the contour roots are replicated, each on its state's slice, fetched
        only there; a scissor takes no root search. The pole fits are striped
        over the ranks a round at a time, one degenerate block a rank
        (`pole_fit_rounds`), as the loop reaches them: the same owner and the
        same bits as one striped call. A pass stopped at an unresolved root
        raises it at that state on every rank and leaves the rounds after its
        own unfitted.
        """
        states, weights, eps, nocc, grid = (self.states, self.weights,
                                            self.eps, self.nocc, self.grid)
        Bps, wcs, nu_points, nu_weights = (self.Bps, self.wcs, self.nu_points,
                                           self.nu_weights)
        residue_route, scissor, w0, follow_of = (
            self.residue_route, self.scissor, self.w0, self.follow)
        sop_poles, nranks, naux, proj_tau = (self.sop_poles, self.nranks,
                                             self.naux, self.proj_tau)
        tol, laplace_tol, tile_gb = self.tol, self.laplace_tol, self.tile_gb
        route_out, tape, same = self.route_out, self.tape, self.same
        eps_bar, fitted, C_ov = self.eps_bar, self.fitted, self.C_ov
        self.lap = time.perf_counter()
        fit_round = pole_fit_rounds(
            pole_fits_needed(states, eps, nocc, residue_route, scissor, w0,
                             sop_poles), states, eps, nranks)
        active = []
        # the states in rounds of one a rank: a round's routes are set in
        # state order on every rank, its pole-model roots, which read wc
        # alone, are taken one a rank (`_pole_model_roots`), and the round
        # is then finished in state order with every root in hand
        for r0 in range(0, len(states), max(nranks, 1)):
            prep = []
            for si in range(r0, min(r0 + max(nranks, 1), len(states))):
                p, wgt = int(states[si]), weights[si]
                wc = wcs[si]
                if si in fit_round and (sop_poles is None or p not in sop_poles):
                    rnd = fit_round[si]
                    sop_poles = fit_poles_over_ranks(
                        states[rnd], [wcs[i] for i in rnd], nu_points, eps, nocc,
                        residue_route, scissor, w0, sop_poles,
                        self.n_poles, self.sop_stride, self.comm)
                # PER STATE. <p|Sigma_x - v_xc|p> is a different number for every
                # orbital, so a scalar shared across the set would put the HOMO's
                # correction on the LUMO. A scalar is still accepted, and is the
                # right thing on Hartree-Fock, where every entry is zero.
                xc_p = static_term(self.xc_correction, si)
                # after the reference, every geometry follows the branch the last
                # accepted one kept, whatever its weight
                follow = followed_branch(follow_of, w0, p)
                # A state the pole condition does not admit cannot be carried
                # by the pole model at any M, so it takes the residue route
                # instead and the record says so. On a valence quasiparticle
                # set some states always will.
                route, shift, start = pole_model_route(residue_route, scissor, p,
                                                       eps, nocc, w0, sop_poles)
                why = None
                if route == FALLBACK_ROUTE:
                    route = fallback_route()
                    why = dict(explicit_member_reason(p, start, eps, nocc),
                               decided_here=frozen_on_pole_model(
                                   p, w0, sop_poles) is None)
                if route == 'auto':
                    route = residue_route_auto(grid, eps, nocc, start, laplace_tol)
                if route == 'laplace':
                    rs = LaplaceRealScreening(proj_tau, grid, eps, nocc,
                                              tol=laplace_tol)
                elif route == 'explicit':
                    # this rank's pair columns of C_ov (`ColumnRealScreening`)
                    n_ov = nocc * (len(eps) - nocc)
                    columns = contiguous_block(n_ov, self.rank, self.nranks)
                    if C_ov is None:
                        require_explicit_fits(naux, n_ov, p, self.max_memory,
                                              self.comm)
                        C_ov = (tape.C_ov if same and tape.C_ov is not None else
                                self.fac.ov(
                                    eps, nocc,
                                    columns if self.nranks > 1 else None))
                        if route_out is not None and self.keep_tape:
                            route_out['tape'].C_ov = C_ov
                    rs = ColumnRealScreening(C_ov, eps, nocc, columns, self.comm)
                elif route in ('sop', 'scissor', 'none'):
                    rs = None
                else:
                    raise ValueError(f'residue_route {route!r}')
                poles = amp = None
                if route == 'sop':
                    # the poles ride on to the adjoint (`sigma_sop_backward`)
                    poles, amp = sop_model(wc, nu_points, eps, nocc, p,
                                           sop_poles, self.n_poles,
                                           self.sop_stride)
                prep.append(dict(si=si, p=p, wgt=wgt, wc=wc, xc_p=xc_p,
                                 follow=follow, route=route, shift=shift,
                                 rs=rs, poles=poles, amp=amp, why=why))
            roots = self._pole_model_roots(
                [r for r in prep if r['route'] == 'sop'])
            for r in prep:
                si, p, wgt, route, rs = (r['si'], r['p'], r['wgt'], r['route'],
                                         r['rs'])
                poles, amp, follow, branch = r['poles'], r['amp'], r['follow'], {}
                if route == 'scissor':
                    w_star, z, res = float(eps[p] + r['xc_p'] + r['shift']), 1.0, []
                elif route == 'sop':
                    fitted[p] = poles
                    found = roots[si]
                    if isinstance(found, BaseException):
                        raise found
                    w_star, z, res, taken = found
                    branch.update(taken)
                    if follow is not None:
                        # every root of the frozen model near the level, for
                        # the lost-model test (`QuasiparticleSet._log_qp_branches`)
                        branch['census'] = pole_model_census(
                            amp, poles, eps, nocc, p, r['xc_p'])
                else:
                    # the one per-state root of the contour quasiparticle
                    # energy, on the state's slice (the route is the same on
                    # every rank: the fetch stays collective)
                    w_star, z, res = contour_state_root(
                        route, p, Bps.fetch(si), r['wc'], eps, nocc, nu_points,
                        nu_weights, r['xc_p'], real_screening=rs,
                        pole_model=(poles, amp), tol=tol, follow=follow,
                        branch=branch, rescan=rescans_beside(self.z0, p))
                self.w_stars[si] = w_star
                self.z_of[si] = z
                if r['why'] is not None:
                    self._explicit_member(p, w_star, z, r['why'])
                self.routes[p] = route
                self.weights_of[p] = float(z)
                self.roots[p] = float(w_star)
                self.labels[p] = branch.get('labels')
                if follow is not None:
                    self.branches[p] = branch
                self.residues[p] = res
                if wgt == 0.0 and si not in self.paired:
                    continue

                zw = z * wgt
                if route == 'scissor':
                    eps_bar[p] += zw
                    if si in self.paired:
                        # its root reads no contraction: its pairs' alone
                        active.append(self._pair_only(si))
                    continue
                wc_bar = None
                if route == 'sop':
                    # The pole model's whole omega dependence is analytic, so its
                    # adjoint on the imaginary-axis data is one transpose and
                    # enters the screening exactly where the integral term's own
                    # weights do.
                    eps_sop, wc_bar, _ = sigma_sop_backward(w_star, amp, poles,
                                                            eps, nocc, nu_points,
                                                            sigma_bar=zw)
                    eps_bar += eps_sop
                active.append(integral_state(zw, w_star, eps, nu_points,
                                             nu_weights, wc_bar, si=si, p=p,
                                             res=res, rs=rs, route=route))
        active += [self._pair_only(si)
                   for si in range(len(states), len(self.covered))
                   if si in self.paired]
        self.active, self.sop_poles, self.C_ov = active, sop_poles, C_ov

    def _explicit_member(self, p, w_star, z, why):
        """Record member p on the explicit residues (`explicit_member_reason`)
        with its root and Z; where this solve decided it (the reference, before
        the verdict is frozen) also warn and flag 'qp_explicit_member'."""
        member = dict(orbital=int(p), root_eV=float(w_star) * HARTREE_TO_EV,
                      z=float(z), **why)
        self.explicit_members.append(member)
        if why['decided_here']:
            flag('qp_explicit_member',
                 f"orbital {int(p)} (root {member['root_eV']:.3f} eV, Z "
                 f"{member['z']:.3f}) takes the explicit residue route: "
                 f"the pole condition does not admit it at "
                 f"{why['start_eV']:.3f} eV, "
                 f"its worst swept pole (orbital {why['pole']}) lies "
                 f"{why['distance_eV']:.3f} eV away, {why['reach']:.2f} times "
                 f"the particle-hole gap {why['gap_eV']:.3f} eV (admitted "
                 f"below 1)", ExplicitResidueMember)

    def _pair_only(self, si):
        """The reverse pass's entry of a state that carries adjoints on its
        pairs' contractions alone (a passive orbital, or a set member on a
        frozen scissor): no weight on its own contraction, no residues."""
        return integral_state(0.0, None, self.eps, self.nu_points,
                              self.nu_weights, np.zeros_like(self.wcs[si]),
                              si=si, p=int(self.covered[si]), res=[], rs=None,
                              route='pairs')

    def _pole_model_roots(self, prep):
        """{si: (w_star, z, residues, branch)} of the pole-model states in
        `prep`, one state a rank (`mpi_map`), the same on every rank. The
        root reads the state's wc and poles alone, so the rank that takes it
        needs nothing from the others and gets the bits any rank would. A
        root search that raises hands its exception back in the state's
        place, so every rank raises it at the same state."""
        eps, nocc, tol = self.eps, self.nocc, self.tol
        nu_points, nu_weights = self.nu_points, self.nu_weights

        def root(r):
            branch = {}
            try:
                w_star, z, res = contour_state_root(
                    'sop', r['p'], None, r['wc'], eps, nocc, nu_points,
                    nu_weights, r['xc_p'], real_screening=None,
                    pole_model=(r['poles'], r['amp']), tol=tol,
                    follow=r['follow'], branch=branch,
                    rescan=rescans_beside(self.z0, r['p']))
            except Exception as err:
                return portable_error(err)
            return w_star, z, res, branch

        comm = self.comm if self.nranks > 1 else None
        return {r['si']: got for r, got in zip(prep, mpi_map(root, prep, comm))}

    def reverse_frequencies(self):
        """PASS 2 -- the integral term's reverse pass over the frequencies
        this rank owns, in groups a rank can hold factorized
        (`held_frequencies`); within a group the states pass by one slice at
        a time (`OwnedSlices.fetch`), each taking its solves at the group's
        frequencies. Every addend is the one of the frequency-outside loop
        and joins its sum in the same order: chi0_bar(i.nu_k) the states in
        set order and then the pairs, B_p_bar the frequencies in order
        (`ordered_sliced_sum`, kept by the slice's owner), eps_bar by
        (frequency, state) (`ordered_sum`): the one-rank bits."""
        active, eps, comm = self.active, self.eps, self.comm
        proj_tau, grid, naux, eye = (self.proj_tau, self.grid, self.naux,
                                     self.eye)
        Bps = self.Bps
        self.lap = _lap(self.timer, 'qp_set.routes', self.lap)
        Bp_bars = Bps.zeros([a['si'] for a in active])
        eps_bar_part = np.zeros_like(eps)
        proj_bar = None
        if active:
            eps_terms = []
            proj_bar = proj_tau.zeros_like()
            # a held frequency: its factor, chi0_bar and the pairs' chi0_bar,
            # and the B_p_bar terms of the state passing by and of the
            # largest subspace's states, with their solves
            # (`_reverse_group`)
            # the off-diagonal window's pair adjoints come by column blocks
            # (`qp_window.PairAdjoint`): each rank takes its frequencies' rows
            gather_rows([w for _, _, w in self.pairs
                         if isinstance(w, PairAdjoint) and w.row_of is None],
                        range(len(grid.cosft_wt)) if self.nu_mine is None
                        else self.nu_mine, comm)
            widest = max((len(c) for c in self.subspaces), default=0)
            live = 3 + (2 * widest + 1) * Bps.shape[1] / naux
            k0, k1 = frequency_blocks(len(grid.cosft_wt), naux, self.tile_gb,
                                      live)[0]
            cap = k1 - k0
            held_n = min(cap, max(1, len(grid.cosft_wt) if self.nu_mine is None
                                  else len(self.nu_mine)))
            owned = sum(1 for a in active
                        if Bp_bars.owner(a['si']) == Bp_bars.rank)
            rows = getattr(proj_tau, 'rows', None)
            require_working_set_fits(
                'force reverse pass',
                reverse_working_set_gb(
                    naux, Bps.shape[1], widest,
                    held_n, owned,
                    0.0 if rows is None else rows.nbytes / BYTES_PER_GB,
                    len(active),
                    # the width of `close`'s orbital blocks, from the pass's
                    # budget
                    np.diff(subspace_blocks(naux, Bps.shape[1],
                                            max(widest, 1), self.tile_gb,
                                            buffers=5 + held_n)[0])[0]),
                {'states': len(active), 'widest subspace': widest,
                 'held frequencies': held_n,
                 'ranks': self.nranks},
                self.max_memory, comm if self.nranks > 1 else None)
            blocks = proj_tau.blocks(grid.cosft_wt, self.tile_gb, self.nu_mine,
                                     team=self.team)
            for group in frequency_groups(blocks, cap, self.nranks > 1):
                self._reverse_group(group, eps_terms, Bp_bars)
                for fb in group:
                    proj_bar.fold(grid.cosft_wt, fb)
                group = fb = None
            eps_bar_part = ordered_sum(eps_terms, comm, onto=eps_bar_part)
            eps_terms = None
        self.eps_bar += eps_bar_part
        self.lap = _lap(self.timer, 'qp_set.frequency_reverse', self.lap)
        self.Bp_bars, self.proj_bar = Bp_bars, proj_bar

    def _reverse_group(self, group, eps_terms, Bp_bars):
        """One group of pass 2: each held frequency's chi0 replaced by its
        chi0_bar, every state's B_p_bar terms chained onto Bp_bars.

        In teams of ranks (`space_time.team_frequencies`: more ranks than twice
        the frequencies) a frequency's owner shares its chi0 with the
        team - 1 ranks after it (`shared_with_helpers`) and the unpaired
        states pass in batches of the team size, the m-th of a batch solved by the
        group's m-th member; each member hands its chi0_bar term to the
        owner, which adds the batch's terms in state order, so chi0_bar is the
        one-rank sum. Paired states stay with the owner."""
        active, comm, rank, eye = self.active, self.comm, self.rank, self.eye
        Bps, paired, pairs = self.Bps, self.paired, self.pairs
        team = self.team
        member = rank % team
        held = []
        for fb in group:
            ks, chi0 = shared_with_helpers(fb.ks, fb.chi0, team, comm)
            own = chi0 is fb.chi0
            if not own:
                chi0 = np.array(chi0)
            for m, k in enumerate(ks):
                held.append((chi0, m, k, screening_solver(eye - chi0[m]), own))
                chi0[m] = 0.0
        nheld = (max(comm.allgather(len(held))) if team > 1 else len(held))

        def chain_of(h):
            """Every frequency of the group in order, with the rank that
            holds a state's terms there: the owner, or its h-th helper."""
            return [(k, (rank if fb.owners is None else int(owner)) + h)
                    for fb in group
                    for k, owner in zip(fb.block, fb.owners or fb.block)]
        chain = chain_of(0)

        # states whose terms wait to be chained together: consecutive states
        # of one slice owner and one member, summed as one stacked sum, so
        # one sum (two collectives of every rank, `ordered_sliced_sum`)
        # carries all of them
        pending, waiting = [], [0]
        # what one pending state costs the busiest rank: its terms at that
        # rank's frequencies, kept until the flush, stacked there, cut into
        # slices and packed for the exchange, and the sum's slices received,
        # its slice and the root's copy (replicated: the owners are)
        busiest = max((sum(1 for _, owner in chain if owner == r)
                       for r in set(owner for _, owner in chain)), default=0)
        per_state = (4 * busiest + 4) * int(np.prod(Bp_bars.shape)) * 8

        def flush():
            """The pending states' terms joined onto their B_p_bar in
            frequency order, at the slices' owner: the stacked sum adds each
            state's terms element by element in the same order as a chain of
            its own, so the same bits."""
            if not pending:
                return
            root = Bp_bars.owner(pending[0][0])
            links = chain_of(pending[0][2])
            shape = (len(pending),) + tuple(Bp_bars.shape)
            onto = (np.stack([Bp_bars.held[si] for si, _, _ in pending])
                    if rank == root else np.empty(shape))
            total = ordered_sliced_sum(
                {n: np.stack([terms[k] for _, terms, _ in pending])
                 for n, (k, owner) in enumerate(links) if owner == rank},
                [owner for _, owner in links], comm, onto, root=root)
            if rank == root:
                for b, (si, _, _) in enumerate(pending):
                    Bp_bars.held[si] = total[b]
            pending.clear()
            waiting[0] = 0

        def chain_state(si, terms, h=0):
            """terms {k: B_p_bar term} of state si, held by the group's h-th
            member, to be joined onto its B_p_bar in frequency order at the
            slice's owner; batched with the states before it while they share
            an owner and a member and stay under QP_CHAIN_BATCH_GB on the
            busiest rank (every rank decides alike: the owners and shapes are
            replicated)."""
            if pending and (Bp_bars.owner(si) != Bp_bars.owner(pending[0][0])
                            or h != pending[0][2]):
                flush()
            pending.append((si, terms, h))
            waiting[0] += per_state
            if waiting[0] >= QP_CHAIN_BATCH_GB * BYTES_PER_GB:
                flush()

        def chain_columns(states, terms, q0, q1):
            """The states' B_p_bar terms on columns q0..q1, {state: {k:
            (naux, q1 - q0)}}, joined onto those columns of their B_p_bar in
            frequency order at the slices' owners, states of one owner in
            one sum, at most as many states as keep the sum's buffers within
            QP_CHAIN_BATCH_GB (a state costs what `flush` counts, on q1 - q0
            columns; always at least one): each element takes the additions
            of the whole-slice chain (`flush`), in the same order."""
            links = chain_of(0)
            owners = [owner for _, owner in links]
            per_state = (4 * busiest + 4) * naux * (q1 - q0) * 8
            most = max(1, int(QP_CHAIN_BATCH_GB * BYTES_PER_GB // per_state))
            n0 = 0
            while n0 < len(states):
                root = Bp_bars.owner(states[n0])
                n1 = n0
                while (n1 < len(states) and n1 - n0 < most
                       and Bp_bars.owner(states[n1]) == root):
                    n1 += 1
                group = states[n0:n1]
                shape = (len(group), naux, q1 - q0)
                onto = (np.stack([Bp_bars.held[si][:, q0:q1] for si in group])
                        if rank == root else np.empty(shape))
                total = ordered_sliced_sum(
                    {n: np.stack([terms[si][k] for si in group])
                     for n, (k, owner) in enumerate(links) if owner == rank},
                    owners, comm, onto, root=root)
                if rank == root:
                    for b, si in enumerate(group):
                        Bp_bars.held[si][:, q0:q1] = total[b]
                n0 = n1

        def close(subspace):
            """A subspace's terms, streamed by orbital blocks: per block its
            states' slice columns (`OwnedSlices.fetch_columns`), at each held
            frequency their solves on those columns (one solve of all the
            states' columns) and the block's B_p_bar
            columns and chi0_bar addend (`subspace_block`), the columns
            chained at once (`chain_columns`) and let go. A rank holds one
            block of the subspace, not its slices, solves and terms whole; the
            chi0_bar addends are summed in block order and symmetrized once,
            into pairs_bar. Every rank walks the same blocks in step; the
            frequencies' work is their owner's."""
            near = [p for p in pairs if p[0] in subspace]
            states = [a for a in active if a['si'] in subspace]
            sis = [a['si'] for a in states]
            mine = [(n, k, solve) for n, (chi0, m, k, solve, own)
                    in enumerate(held) if own]
            flush()
            chi = {n: np.zeros((naux, naux)) for n, _, _ in mine}
            # a paired state's eps_bar term at each held frequency, made
            # block by block from the columns and their solves
            eps_part = {(n, si): np.empty(Bps.shape[1]) for n, _, _ in mine
                        for si in sis}
            norb = Bps.shape[1]
            for q0, q1 in subspace_blocks(naux, norb, len(sis), self.tile_gb,
                                          buffers=5 + len(mine)):
                # every state's columns side by side in one (naux, g nq)
                # array, Fortran order as the solve takes it, so a frequency's
                # solve is ONE call of g nq right-hand sides (a wide triangular
                # solve, one pass over the factor) where a solve of each
                # state's few columns reads the factor g times. These columns
                # are parts of slices `solve_state` already solved with
                # scipy's finiteness scan on, against a factor
                # `screening_solver` scanned when it made it, so this solve
                # skips its own scan (one pass over the factor a call).
                width = q1 - q0
                stack = np.empty((naux, width * len(sis)), order='F')
                for n, si in enumerate(sis):
                    stack[:, n * width:(n + 1) * width] = Bps.fetch_columns(
                        si, q0, q1)
                cols = {si: stack[:, n * width:(n + 1) * width]
                        for n, si in enumerate(sis)}
                terms = {si: {} for si in sis}
                for n, k, solve in mine:
                    both = solve(stack, check_finite=False)
                    wtb = {si: both[:, m * width:(m + 1) * width]
                           for m, si in enumerate(sis)}
                    both = None
                    H = subspace_weights(
                        sis, {a['si']: integral_weights(a, k) for a in states},
                        [(i, j, wc_bar[k]) for i, j, wc_bar in near], q0, q1)
                    for si, a in zip(sis, states):
                        eps_part[n, si][q0:q1] = integral_eps_term(
                            a, cols[si], wtb[si], k, q0, q1)
                    bars, add = subspace_block(cols, wtb, H)
                    chi[n] += add
                    for si in sis:
                        terms[si][k] = bars[si]
                    wtb = bars = add = H = None
                chain_columns(sis, terms, q0, q1)
                cols = stack = terms = None
            for n, _, _ in mine:
                term = 0.5 * (chi[n] + chi[n].T)
                pairs_bar[n] = term if pairs_bar[n] is None else pairs_bar[n] + term
            chi = None
            for (n, si), part in sorted(eps_part.items()):
                j = active_at[si]
                eps_terms.append(((held[n][2], j), part))

        def batches():
            """[(j, state)] in set order: up to `team` consecutive unpaired
            states at a time, a paired state alone."""
            out = []
            for j, a in enumerate(active):
                if a['si'] in paired or team == 1:
                    if out:
                        yield out
                    yield [(j, a)]
                    out = []
                    continue
                out.append((j, a))
                if len(out) == team:
                    yield out
                    out = []
            if out:
                yield out

        def solve_state(j, a, Bp, terms, take):
            """An unpaired state a's terms at every held frequency; each
            chi0_bar term handed to take(n, cb) as it is made."""
            for n, (chi0, m, k, solve, own) in enumerate(held):
                WtB = solve(Bp)
                bb, cb, e_k = integral_term_reverse(a, Bp, WtB, k)
                eps_terms.append(((k, j), e_k))
                take(n, cb)
                terms[k] = bb
                WtB = cb = None

        def add(n, cb):
            """A chi0_bar term onto its frequency, at the owner."""
            chi0, m = held[n][0], held[n][1]
            chi0[m] += cb

        # a paired state's terms wait for the last state of its subspace:
        # pairs join states of one subspace only, so `close` takes one
        # subspace at a time, from its slices' columns
        closing = {}
        for subspace in self.subspaces:
            last = max(j for j, a in enumerate(active) if a['si'] in subspace)
            closing.setdefault(last, []).append(subspace)
        pairs_bar = [None] * len(held)
        naux = self.naux
        active_at = {a['si']: j for j, a in enumerate(active)}
        for batch in batches():
            unpaired = batch[0][1]['si'] not in paired
            terms_of, waiting_cb = {}, {}
            if unpaired:
                slices = Bps.fetch_batch([a['si'] for _, a in batch], team)
                for h, ((j, a), Bp) in enumerate(zip(batch, slices)):
                    if h != member:
                        continue
                    terms = {}
                    # the owner adds its own state's terms at once (the first
                    # of the batch); a helper keeps its one term per
                    # frequency until the exchange
                    solve_state(j, a, Bp, terms,
                                add if member == 0
                                else waiting_cb.__setitem__)
                    terms_of[h] = terms
                slices = Bp = None
            # a paired state does nothing at its place: its subspace's terms
            # and eps_bar come at close, from its slice's columns
            if team > 1 and unpaired:
                # the batch's other chi0_bar terms join each frequency at its
                # owner in state order, one exchange per held frequency
                size, owner = comm.Get_size(), rank - member
                empty = np.empty((0, naux, naux))
                for n in range(nheld):
                    send = [empty] * size
                    if member and n in waiting_cb:
                        send[owner] = waiting_cb.pop(n)[None]
                    recv = [(0, naux, naux)] * size
                    if member == 0 and n < len(held):
                        for h in range(1, len(batch)):
                            recv[rank + h] = (1, naux, naux)
                    got = exchange_blocks(send, recv, comm)
                    if member == 0 and n < len(held):
                        for h in range(1, len(batch)):
                            add(n, got[rank + h][0])
                    got = send = None
            if unpaired:
                for h, (j, a) in enumerate(batch):
                    chain_state(a['si'], terms_of.pop(h, {}), h)
            for subspace in closing.get(batch[-1][0], ()):
                close(subspace)
        flush()
        # the subspaces' chi0_bar (their states' own and their pairs')
        # after the unpaired states', in subspace order
        for n, (chi0, m, k, solve, own) in enumerate(held):
            if own and pairs_bar[n] is not None:
                chi0[m] += pairs_bar[n]
        pairs_bar = None

    def direct_terms(self):
        """PASS 3 -- per state: the direct term, the residues, the slice
        adjoint.

        Replicated, like pass 1. Each backend leaves with its state, so the
        explicit route holds one Cov_bar at a time; the Laplace backends keep
        only their recorded pushes, folded into projbar after the pass.
        """
        active, eps, nocc, comm = self.active, self.eps, self.nocc, self.comm
        rows_block, tile_gb, eps_bar = (self.rows_block, self.tile_gb,
                                        self.eps_bar)
        roots, route_out, Bp_bars = self.roots, self.route_out, self.Bp_bars
        rs = self.C_ov = None
        pushed = []
        # The factors' adjoints exist only where a state carries one: one
        # pair, every state's slice and residue adjoints added into it in
        # turn.
        # on sliced factors with tiled adjoints the backend reads this rank's
        # tiles of the adjoint's layout and gathers nothing
        bars = None
        if active:
            bars = self.fac.zero_adjoints(self.naux, rows_block, eps, nocc,
                                          comm)
        for a in active:
            p, zw, res, route = a['p'], a['zw'], a['res'], a['route']
            # the residues read their columns of the slice, nothing else does
            Bp = (residue_columns(self.Bps, a['si'],
                                  sorted({int(q) for q, _ in res}))
                  if res else None)
            Bp_bar = Bp_bars.fetch(a['si'])
            Bp_bars.held.pop(a['si'], None)
            rs = a.pop('rs')
            eps_bar[p] += zw
            if res:
                e_r, b_r, _ = residue_terms_backward(p, roots[p], Bp, eps,
                                                     nocc, res, zw, rs)
                eps_bar += e_r
                Bp_bar += b_r
                if route == 'laplace':
                    pushed.append(rs)
                else:
                    e_c, Cov_bar = rs.adjoints()
                    eps_bar += e_c
                    self.fac.ov_backward(
                        bars, eps, nocc, Cov_bar,
                        rs.columns if rs.reduced else None, rs.reduced, comm)
                    Cov_bar = None
            rs = None
            self.fac.slice_backward(bars, p, Bp_bar, rows_block)
        if active:
            fold_residue_adjoints(self.proj_bar, pushed)
        pushed = None
        del self.proj_tau
        if route_out is not None:
            route_out['routes'] = self.routes
            # The roots, their pole strengths and the labels of the poles
            # bracketing them, which the same caller hands back as `w0` and
            # `follow`: a displaced geometry follows each root's branch
            # (`followed_branch`). 'branches': per followed orbital, whether
            # its branch continued and the largest weight here
            # (`Solvers.qp_equation.note_branch`).
            route_out['weights'] = self.weights_of
            route_out['roots'] = roots
            route_out['labels'] = self.labels
            route_out['branches'] = self.branches
            # The pole positions each pole-model state used, handed back as
            # `sop_poles` so that the displaced geometries share the reference
            # fit.
            route_out['sop_poles'] = self.fitted
            route_out['residues'] = self.residues
            # the members the pole condition sent to the explicit residues, and
            # why
            route_out['explicit_members'] = self.explicit_members
        self.lap = _lap(self.timer, 'qp_set.direct_terms', self.lap)
        self.bars = bars

    def reverse_sweep(self):
        """The M^2 reverse sweep of projbar onto (X, D), and the call's
        (eps^QP values, eps_bar, X_bar, D_bar)."""
        active, rows_block, comm = self.active, self.rows_block, self.comm
        bars = self.bars
        eps, nocc, grid, mu = self.eps, self.nocc, self.grid, self.mu
        if active:
            e2 = self.fac.proj_backward(bars, self.proj_bar, eps, nocc, grid,
                                        mu, self.tau_mine, rows_block,
                                        self.nranks, comm=comm)
            del self.proj_bar
            X_bar, D_bar = self.fac.result(bars)
        else:
            # Nothing carries a weight: the sweep would run on a zero projbar
            # and return exact zeros, so it is not run. The active set is
            # identical on every rank, so every rank skips the same
            # collectives. The factors' adjoints are exact zeros held as
            # read-only broadcasts of one zero: a forward solve returns no
            # adjoint pair.
            e2 = np.zeros_like(eps)
            X_bar, D_bar = self.fac.zero_result()
        if active:
            _lap(self.timer, 'qp_set.reverse_sweep', self.lap)
        if self.route_out is not None:
            # The pole strengths, for callers that must weight a term the
            # Newton condition renormalizes. Anything added to the RIGHT of
            # w = eps_p + Delta_p + Sigma_c(w) reaches dw multiplied by Z, so
            # a caller carrying its own Delta (the Sigma_x - v_xc correction
            # on a Kohn-Sham reference) needs these and cannot reconstruct
            # them.
            self.route_out['z'] = self.z_of
            self.route_out['routes'] = self.routes
        out = self.w_stars, self.eps_bar + e2, X_bar, D_bar
        if self.nranks > 1:
            # grid tiles are each rank's own rows: what ranks share is the rest
            agreement(out if rows_block is None else out[:2], comm,
                      audit_only=True, label='qp_set_gradient outputs')
        return out


def _lap(timer, key, t0):
    """Add the seconds since t0 to timer[key]; the clock now, the next lap's
    start."""
    now = time.perf_counter()
    if timer is not None:
        timer[key] = timer.get(key, 0.0) + now - t0
    return now


def _audited(factor):
    """What an audited run digests of a factor: the array, or the grid
    points of `SlicedFactors` (their rows are this rank's alone)."""
    return audit_view(factor)


def _grid_shape(factor, name):
    """The whole shape of a factor, (M, ncol), without gathering it."""
    return whole_shape(factor, name)


def pair_contractions(tape, grid, pairs, tile_gb=None, comm=None):
    """The off-diagonal contractions wc_ij (`cd_pair_contraction_multi`) of
    `pairs`, positions into the states of a `QPSetTape`: read from the tape
    where its frequency pass took them (`QPSetTape.pair_wcs`), the rest on
    its proj(tau) and slices, split over the contour-deformation frequencies
    as the diagonal ones are and reduced, so every rank holds the serial ones
    bitwise either way. The tape's pairs are known alike on every rank, so
    the rest is one collective call or none."""
    held = tape.pair_wcs or {}
    pairs = [(int(i), int(j)) for i, j in pairs]
    rest = [ij for ij in pairs if ij not in held]
    if rest:
        comm = current_comm() if comm is None else comm
        nranks = 1 if comm is None else comm.Get_size()
        mine = (partition(len(grid.cosft_wt), comm.Get_rank(), nranks)
                if nranks > 1 else None)
        out = cd_pair_contraction_multi(
            tape.proj_tau, grid.cosft_wt, tape.Bps, rest,
            tile_gb=ISDF_TILE_GB if tile_gb is None else tile_gb,
            freq_indices=mine)
        if nranks > 1:
            out = list(reduce_sum(np.stack(out), comm))
        held = {**held, **dict(zip(rest, out))}
    return [held[ij] for ij in pairs]


class WindowColumns:
    """The window's orbital columns in WINDOW_COLUMN_BLOCKS fixed blocks
    (fewer where there are fewer orbitals), block b on rank b % size: a rank
    holds its blocks' rows x = q n_poles + s of every unit's amplitudes and
    its blocks' columns of every pair's adjoint. Sums over the columns are
    taken a block at a time and added in block order (`total`), so the bits
    do not depend on the rank count; one rank holds every block."""

    def __init__(self, norb, comm=None, nblocks=WINDOW_COLUMN_BLOCKS):
        self.norb = int(norb)
        self.comm = comm if comm is not None and comm.Get_size() > 1 else None
        size = 1 if self.comm is None else self.comm.Get_size()
        rank = 0 if self.comm is None else self.comm.Get_rank()
        nb = max(1, min(self.norb, int(nblocks)))
        self.blocks = [contiguous_block(self.norb, b, nb) for b in range(nb)]
        self.mine = [b for b in range(nb) if b % size == rank]

    def rows(self, unit):
        """[(block, (q0, q1), (x0, x1), (r0, r1))]: this rank's blocks, their
        columns, their rows x of `unit` (its poles a column) and where those
        rows sit in the rank's amplitudes."""
        n_poles = len(unit.poles)
        out, r0 = [], 0
        for b in self.mine:
            q0, q1 = self.blocks[b]
            n = (q1 - q0) * n_poles
            out.append((b, (q0, q1), (q0 * n_poles, q1 * n_poles), (r0, r0 + n)))
            r0 += n
        return out

    def local_rows(self, unit):
        """Rows of `unit` on this rank: its poles a column of its blocks."""
        return sum((q1 - q0) * len(unit.poles) for b in self.mine
                   for q0, q1 in [self.blocks[b]])

    def total(self, parts, shape):
        """The sum of the blocks' parts {block: array} in block order, on
        every rank."""
        return ordered_sum(sorted(parts.items()), self.comm, shape=shape)

    def reduced(self, a):
        """`a`, each element made on one rank (zeros elsewhere), summed over
        the ranks: exact, the adds are of zeros."""
        return reduce_sum(np.ascontiguousarray(a, dtype=float), self.comm)


class PairAdjoint:
    """A cross pair's adjoint on its contraction, (nfreq, norb), held by this
    rank's column blocks ({block: (nfreq, q1 - q0)}) until `gather_rows`
    hands each rank the rows of its frequencies; `self[k]` is row k then."""

    def __init__(self, cols, unit):
        # one row a frequency of the unit's pole fit
        self.cols, self.nfreq = cols, len(unit.nu)
        self.blocks, self.row_of = {}, None

    def add(self, b, w):
        self.blocks[b] = w if b not in self.blocks else self.blocks[b] + w

    def __getitem__(self, k):
        if self.row_of is None:
            raise RuntimeError('the pair adjoint is held by columns: '
                               '`gather_rows` first')
        return self.row_of[int(k)]


def gather_rows(adjoints, ks, comm=None):
    """Each rank's frequencies' rows of every `PairAdjoint`, from the column
    blocks the ranks hold (one exchange for all of them, a collective): ks
    this rank's frequency indices. Afterwards `adj[k]` is the (norb,) row for
    k in ks and the column blocks are let go. Every element travels verbatim
    from the rank that made it."""
    if not adjoints:
        return
    cols = adjoints[0].cols
    ks = [int(k) for k in ks]
    if cols.comm is None:
        for adj in adjoints:
            row = np.zeros((adj.nfreq, cols.norb))
            for b, w in adj.blocks.items():
                q0, q1 = cols.blocks[b]
                row[:, q0:q1] = w
            adj.row_of = {k: row[k] for k in ks}
            adj.blocks = {}
        return
    size = cols.comm.Get_size()
    every = cols.comm.allgather(ks)
    width = sum(q1 - q0 for b in cols.mine for q0, q1 in [cols.blocks[b]])
    send = []
    for r in range(size):
        piece = np.empty((len(adjoints), len(every[r]), width))
        c0 = 0
        for b in cols.mine:
            q0, q1 = cols.blocks[b]
            for n, adj in enumerate(adjoints):
                w = adj.blocks.get(b)
                piece[n, :, c0:c0 + q1 - q0] = (0.0 if w is None
                                                else w[every[r]])
            c0 += q1 - q0
        send.append(piece)
    theirs = [[b for b in range(len(cols.blocks)) if b % size == r]
              for r in range(size)]
    shapes = [(len(adjoints), len(ks),
               sum(cols.blocks[b][1] - cols.blocks[b][0] for b in theirs[r]))
              for r in range(size)]
    got = exchange_blocks(send, shapes, cols.comm)
    send = None
    rows = np.zeros((len(adjoints), len(ks), cols.norb))
    for r in range(size):
        c0 = 0
        for b in theirs[r]:
            q0, q1 = cols.blocks[b]
            rows[:, :, q0:q1] = got[r][:, :, c0:c0 + q1 - q0]
            c0 += q1 - q0
    got = None
    for n, adj in enumerate(adjoints):
        adj.row_of = {k: rows[n, m] for m, k in enumerate(ks)}
        adj.blocks = {}


def pair_blocks(pairs, per_pair_gb, block_gb):
    """Positions into `pairs` [(i, j)] in blocks of about block_gb, each
    pair costing per_pair_gb: the pairs ordered by their right member j
    (then by position), a member's pairs never split, so each member's solve
    is taken in one block (`cd_pair_contraction_multi`)."""
    order = sorted(range(len(pairs)), key=lambda n: (int(pairs[n][1]), n))
    blocks, block, weight = [], [], 0.0
    for at, n in enumerate(order):
        block.append(n)
        weight += per_pair_gb
        last = at + 1 == len(order)
        if last or (weight >= block_gb
                    and int(pairs[order[at + 1]][1]) != int(pairs[n][1])):
            blocks.append(block)
            block, weight = [], 0.0
    return blocks


def pair_contraction_block_gb(grid, norb):
    """GB one pair costs `pair_contraction_blocks` while its block is made:
    its (nfreq, norb) contraction, one row a frequency of `grid`, in the
    block's list and in its stack."""
    return 2 * len(grid.cosft_wt) * norb * 8 / BYTES_PER_GB


def pair_contraction_blocks(tape, grid, pairs, numerics=None, comm=None,
                            block_gb=None, progress=None):
    """(positions, contractions) of `pairs` block by block (`pair_blocks`,
    block_gb: the layout's tile budget where None, `layout_tile_gb`), each
    block `pair_contractions` of its pairs: a pair's contraction is its own
    solve's product whichever pairs share the call, and each frequency's row
    is made on one rank (the reduction adds zeros), so every block holds the
    whole call's bits while one block, not every pair, is held at a time. A
    collective: the pairs and blocks are the same on every rank. Over
    QP_PAIR_GRAM_MEMBERS distinct states (`gram_route`) the pairs not on the
    tape are made at once by column-block Gram products
    (`gram_pair_contraction`, its `progress` callback passed on) and handed
    out by the same blocks."""
    tile = layout_tile_gb(numerics)
    per = pair_contraction_block_gb(grid, tape.Bps.shape[1])
    blocks = pair_blocks(pairs, per, tile if block_gb is None else block_gb)
    if not gram_route(pairs):
        for block in blocks:
            yield block, pair_contractions(tape, grid,
                                           [pairs[n] for n in block], tile,
                                           comm)
        return
    # over QP_PAIR_GRAM_MEMBERS states: the pairs not on the tape made at once
    # by column-block Gram products (`gram_pair_contraction`), each rank its
    # own frequencies' rows, then handed out block by block, each block's
    # rows summed over the ranks (the others' rows are zeros: exact)
    held = tape.pair_wcs or {}
    pairs = [(int(i), int(j)) for i, j in pairs]
    rest = sorted({ij for ij in pairs if ij not in held})
    comm = current_comm() if comm is None else comm
    nranks = 1 if comm is None else comm.Get_size()
    mine = (partition(len(grid.cosft_wt), comm.Get_rank(), nranks)
            if nranks > 1 else None)
    ks, rows = gram_pair_contraction(tape.proj_tau, grid.cosft_wt, tape.Bps,
                                     rest, numerics=numerics,
                                     freq_indices=mine,
                                     progress=progress)
    of_rest = {ij: n for n, ij in enumerate(rest)}
    nfreq, norb = len(grid.cosft_wt), tape.Bps.shape[1]
    for block in blocks:
        full = np.zeros((len(block), nfreq, norb))
        for m, n in enumerate(block):
            if pairs[n] not in held:
                full[m, ks] = rows[of_rest[pairs[n]]]
        if nranks > 1:
            full = reduce_sum(full, comm)
        for m, n in enumerate(block):
            if pairs[n] in held:
                full[m] = held[pairs[n]]
        yield block, list(full)
        full = None


def gram_route(pairs):
    """Whether `pair_contraction_blocks` makes `pairs` by column-block Gram
    products: at least QP_PAIR_GRAM_MEMBERS distinct states among them."""
    return len({int(i) for ij in pairs for i in ij}) >= QP_PAIR_GRAM_MEMBERS


def gram_working_set_gb(pairs, held, grid, norb, comm=None):
    """{'gram_rows': GB a rank} of the Gram route's rows
    (`pair_contraction_blocks`): every pair not on the tape at this rank's
    share of the frequencies; {} where the streamed kernel makes them."""
    if not gram_route(pairs):
        return {}
    size = 1 if comm is None else comm.Get_size()
    rest = len({(int(i), int(j)) for i, j in pairs} - set(held or {}))
    own = -(-len(grid.cosft_wt) // size)
    return {'gram_rows': rest * own * norb * 8 / BYTES_PER_GB}


def qp_set_gradient(X, D, eps, nocc, grid, nu_points, nu_weights, states,
                    weights, *, residue_route, mu=None, xc_correction=0.0,
                    w0=None, tol=QP_ROOT_TOL,
                    laplace_tol=LAPLACE_SCREENING_TOL,
                    tile_gb=ISDF_TILE_GB, follow=None, route_out=None,
                    n_poles=SOP_N_POLES, sop_stride=None,
                    scissor=None, sop_poles=None, comm=None,
                    rows_block=None, tape=None, timer=None, pairs=(),
                    keep_tape=True, z0=None, wc_pairs=(), max_memory=None,
                    passive=()):
    """(eps^QP values, eps_bar, X_bar, D_bar) for sum_p weights[p] eps^QP_p.

    A BSE@GW excitation energy carries a weight on EVERY quasiparticle on the
    BSE diagonal, so the naive chain runs the whole reverse pass once per
    orbital. Almost all of it is shared: proj(tau) is built once, and every
    state's adjoint on chi0 folds into ONE projbar, so the expensive sweep --
    `polarizability_backward`, the only (M x M) work in the route -- runs once
    for the entire set instead of once per state. What remains per state is a
    three-index slice, a screening contraction and a root search, all
    (naux, norb) at worst.

    This is the same weight-folding the dense pilot does in
    `quasi_boson_adjoint.BSEqbAdjoint._qp_chain`,
    where hoisting the maps out of the orbital loop was worth 29.8x.

    Only states with a non-zero weight are solved at all, so a quasiparticle
    set smaller than the orbital basis costs proportionally less. Where no
    state carries an adjoint on the factors -- the forward solve, every weight
    zero -- X_bar and D_bar are read-only broadcasts of one zero, no pair of
    the factors' shape formed.

    THE REVERSE PASS RUNS FREQUENCY-OUTSIDE, STATES INSIDE, exactly as the
    forward contraction does: [1 - chi0(i.nu)] is factorized ONCE per
    frequency and every weighted state takes a triangular solve from it, and
    the states' adjoints on chi0(i.nu) are summed before the block is folded
    into projbar. A state loop outside would refactorize the same matrix once
    per state -- nstates naux^3 for nothing, the largest cost of the gradient
    at large naux. So the work is three passes: every
    state's root and route (replicated, cheap), the integral term's reverse
    over frequencies, then each state's direct term, residues and slice
    adjoint.

    residue_route: one of KERNEL_RESIDUE_ROUTES, required: 'auto' is not a
                 frozen mode, and anything else is refused before any work.

    comm: an MPI communicator (or `simulated_world` rank) whose ranks all call
    this in lockstep; None is `current_comm()`. eps and the weights are a
    `lockstep` of RANK 0's at entry -- the routes are read off eps and the
    active set off the weights; X and D are identical by construction and are
    not broadcast again, an audited run comparing their digests on entry and
    the outputs' on exit. proj(tau) and projbar are held by auxiliary rows
    (`ProjRows`, a rank's share of the whole array): the tau sweep is split over tau and its
    slices exchanged into rows, its reverse split over tau and reduced once
    (the three adjoints); the forward contraction and the reverse pass are
    split over the contour-deformation frequencies, each frequency's chi0
    gathered whole to its owner and its adjoint handed back as rows, and
    reduced once (wc per state; then Bp_bar per state and the frequency part
    of eps_bar). Everything decided per state --
    the route, the followed root, the root search itself -- is decided from eps and
    from the ALREADY REDUCED wc, never from a rank's own partial, so the
    decisions cannot diverge once the inputs agree. They are what fixes the
    ACTIVE SET, and the active set fixes how many buffers pass 2 reduces:
    ranks reading different eps would call that collective with different
    shapes. Every transform over tau is one auxiliary row per call, a shape
    no rank count changes, so every wc, every root and projbar itself are the
    serial ones bitwise at every rank count; the adjoints are partial sums
    over the partitions, exact up to summation order. A state on the explicit
    residues is the exception: its chi0 and its adjoints are sums over the
    particle-hole pairs each rank holds (`ColumnRealScreening`), reduced over
    the ranks, so its root and Z, and the adjoints it reaches, are the serial
    ones up to that summation order (a few ulp); on one rank they are the
    serial bits.

    w0:          the reference's roots, one value or a mapping orbital ->
                 energy frozen by the caller: where each state is judged
                 before its root is known (`frozen_start`), and the root
                 followed where `follow` names none.
    z0:          the pole strengths of those roots, a mapping orbital -> Z
                 frozen with w0: a state whose reference root was no
                 quasiparticle has no window rescan beside its followed root
                 (`rescans_beside`); None rescans every one.
    follow:      a mapping orbital -> (w, labels), the root the last accepted
                 geometry kept and the labels of the poles bracketing it:
                 the branch each state follows here, whatever its weight,
                 instead of re-deciding the largest Z (`followed_branch`).
    sop_poles:   the pole model's positions, a mapping orbital -> poles frozen
                 by the caller (`sop_model`); None fits every state's here.
    route_out:   a dict, if given, receives 'routes', 'z', 'weights',
                 'roots', 'labels', 'branches', 'residues', 'sop_poles' and,
                 with keep_tape, 'tape' (`QPSetTape`).
    keep_tape:   False hands back no tape, so proj(tau) is dropped before
                 the reverse sweep instead of standing beside projbar.
    tape:        a `QPSetTape` of an earlier call; proj(tau), the slices and
                 their contractions are read from it where it applies
                 (`QPSetTape.reads`), bitwise, and a forward (every weight
                 zero) on a tape that applies gathers no factor at all.
    rows_block:  None returns X_bar and D_bar whole, reduced over the tau
                 partition. A tile edge returns them as `GridTileRows` in
                 tiles of that many points owned t % size: the slice
                 adjoints per tile and the M^2 reverse sweep tile-major over
                 every tau (`polarizability_backward_rows`), so no rank
                 holds a whole pair and the rows are the same bits at every
                 rank count for the same projbar and Bp_bar.
    timer:       a dict, if given, accumulating this rank's seconds per pass
                 over every call: 'qp_set.tau_sweep' (proj(tau) and the
                 slices), 'qp_set.frequency_pass' (the forward contraction
                 over the CD frequencies), 'qp_set.routes' (pass 1: routes,
                 roots, pole fits), 'qp_set.frequency_reverse' (pass 2),
                 'qp_set.direct_terms' (pass 3) and 'qp_set.reverse_sweep'
                 (the M^2 reverse sweep).
    pairs:       (i, j, wc_bar) with i, j positions into `states`: an adjoint
                 on the off-diagonal contraction wc_ij of
                 `cd_pair_contraction_multi`, (nfreq, norb), folded into the
                 same reverse pass; both states are reversed even at a zero
                 weight, and must reach the factors through the integral term.
    wc_pairs:    (i, j) positions into `states`: off-diagonal contractions
                 wc_ij the forward frequency pass takes beside the diagonal
                 ones, on the same solves, and keeps on the tape
                 (`QPSetTape.pair_wcs`) for `pair_contractions`.
    max_memory:  MB a rank (pyscf's convention): the budget the explicit
                 residue route's share of C_ov is checked against
                 (`require_explicit_fits`); None takes the rank's share of
                 the SLURM allocation.
    passive:     orbitals after `states` whose slices and contractions the
                 pass takes beside the set's (positions len(states) + k in
                 `pairs` and `wc_pairs`, and in the tape's states) but which
                 solve no root and carry no weight: the orbitals an
                 off-diagonal window couples outside the set.
    """
    if residue_route not in KERNEL_RESIDUE_ROUTES:
        raise ValueError(f'residue_route {residue_route!r}: one of '
                         f'{sorted(KERNEL_RESIDUE_ROUTES)}')
    run = QPSetPass(X, D, eps, nocc, grid, nu_points, nu_weights, states,
                    weights, residue_route, mu, xc_correction, w0, tol,
                    laplace_tol, tile_gb, follow, route_out, n_poles,
                    sop_stride, scissor, sop_poles, comm, rows_block, tape,
                    timer, pairs, keep_tape, z0, wc_pairs, max_memory,
                    passive)
    run.forward_contraction()
    run.solve_states()
    run.reverse_frequencies()
    run.direct_terms()
    return run.reverse_sweep()
