"""GW self-energy in imaginary time.

The standard space-time construction: Sigma = i G W is a pointwise product in
imaginary time, so the self-energy costs no convolution.

References
----------
Rojas, Godby and Needs, Phys. Rev. Lett. 74, 1827 (1995) -- the space-time
method itself.
Foerster and Visscher, J. Chem. Theory Comput. 16, 7381 (2020) -- the same
construction in a localized basis, with PADF as the factorization.
Duchemin and Blase, J. Chem. Phys. 150, 174120 (2019) and J. Chem. Theory
Comput. 17, 2383 (2021) -- the separable RI (ISDF) used here in place of PADF,
which is what makes the full self-energy build O(N^3).
"""
import itertools
import os

import numpy as np

from src.Base.numerics.constants import (BYTES_PER_GB, DEFAULT_TAU_TARGET, ISDF_TILE_GB,
                                         SCREENED_CHUNK_BYTES)
from src.Base.factorization.sliced_factors import column_tiles
from src.Base.utils.parallel.mpi_grid import (agreement, contiguous_block,
                                              current_comm,
                                              ordered_sliced_fold, partition,
                                              reduce_sum)
from src.Base.utils.grids.grids import minimax_frequency_grid
from src.Base.utils.grids.time_frequency import (minimax_transform_weights,
                                          minimax_points_for_ranges,
                                          self_energy_fit_ranges_from_window,
                                          sigma_fit_ranges,
                                          COSINE_TW, COSINE_WT, SINE_TW)
from src.Base.orbital_spaces import (get_occ_virt_indices,
                                     particle_hole_window, transition_range)
from src.SingleReference.LinearResponse.space_time import (
    FrequencyBlock, ProjRows, TiledFactors, dyson_screening, grid_tile_rows,
    layout_tile_gb,
    owned_frequency_blocks, polarizability_projected_tau, split_branches)
from src.Base.factorization.factor_storage import is_sliced, on_layout


#: The rule's record (`counting_sigma_builds`): None outside a count, else a
#: list of (route, tau index) of every self-energy build, one per tau point
#: of an evaluation (space-time GW: one self-energy build, every MO element
#: from it).
_SIGMA_BUILDS = None


def counting_sigma_builds():
    """Start recording the self-energy builds (`_record_sigma_build`) and
    return the list they go into; `stop_counting_sigma_builds` ends it. The
    space-time GW rule: each tau point's self-energy is built once per
    evaluation, on one rank, and every MO element read from that build."""
    global _SIGMA_BUILDS
    _SIGMA_BUILDS = []
    return _SIGMA_BUILDS


def stop_counting_sigma_builds():
    global _SIGMA_BUILDS
    _SIGMA_BUILDS = None


def _record_sigma_build(route, k):
    if _SIGMA_BUILDS is not None:
        _SIGMA_BUILDS.append((route, int(k)))

def screening_frequency_grid(ntau, eps, nocc, mu=None):
    """(points, weights): the minimax frequencies W(i.omega) is sampled on.

    Built over rW, the range the omega -> tau fit of W - I (`COSINE_WT`)
    represents e^{-x tau} on. A set built for the bare window [e_min, e_max]
    does not reach the fit's padding at either end, and the fit then stalls
    near 1e-3 however many points it is given. chi0 is fitted onto these
    frequencies one output row at a time from its own bare-window tau axis.
    """
    rW, _ = sigma_fit_ranges(eps, nocc, mu=mu)
    return minimax_frequency_grid(ntau, *rW)


def minimax_points_for_gw(eps, nocc, mu=None, target=DEFAULT_TAU_TARGET,
                          npoints_max=34):
    """Smallest minimax time grid that resolves every range the route integrates.

    The space-time route uses one ntau for three different fits, over three
    different energy ranges, and the widest one binds:

        chi0(i.tau) -> chi0(i.omega)   [e_min, e_max]        the bare gap ratio
        W(i.omega)  -> W(i.tau)        rW, widened below the gap
        Sigma(i.tau)-> Sigma(i.omega)  rS, widest: Sigma is a product, so its
                                       decay rates are sums (see
                                       `sigma_fit_ranges`)

    R = e_max/e_min grows as the gap closes, so this returns more
    points for a longer acene than a shorter one at fixed accuracy: naphthalene
    needs 16 where hexacene needs 18. A hardcoded ntau is therefore wrong at one
    end or the other of any size series.

    Returns (npoints, worst_error). If no tabulated size reaches `target` the
    best available is returned instead, and the second value is the accuracy
    obtained; callers should not assume `target` was met.
    """
    gap, span, mid = particle_hole_window(eps, nocc)
    if mu is None:
        mu = mid
    rW, rS = sigma_fit_ranges(eps, nocc, mu=mu)
    ratios = (span / gap,
              rW[1] / rW[0],
              rS[1] / rS[0])
    return minimax_points_for_ranges(ratios, target=target,
                                     npoints_max=npoints_max)


def unrestricted_fit_ranges(spectra, noccs):
    """`sigma_fit_ranges` of an unrestricted reference: the same rule on
    the union of both spin channels, each at its own mid-gap.

    W is built from both spins' transitions, so its range is theirs together;
    Sigma_s = -G_s W decays at |eps_m,s - mu_s| + Omega_S, and one pair of
    ranges covering both channels lets either channel's sweep read the same
    transforms. A closed shell run unrestricted gets the restricted ranges.
    """
    w_lo, w_hi = transition_range(spectra, noccs)
    parts = [self_energy_fit_ranges_from_window(e, 0.5 * (e[n - 1] + e[n]),
                                                w_lo, w_hi)
             for e, n in zip(spectra, noccs)]
    rW = parts[0][0]
    return (rW, (min(rS[0] for _, rS in parts), max(rS[1] for _, rS in parts)))


def unrestricted_screening_frequency_grid(ntau, spectra, noccs):
    """`screening_frequency_grid` of an unrestricted reference: W is built
    from both spins' transitions, so its frequencies span the rW of
    `unrestricted_fit_ranges`. A closed shell gets the restricted grid."""
    rW, _ = unrestricted_fit_ranges(spectra, noccs)
    return minimax_frequency_grid(ntau, *rW)


def minimax_points_for_gw_unrestricted(spectra, noccs,
                                       target=DEFAULT_TAU_TARGET,
                                       npoints_max=34):
    """`minimax_points_for_gw` over both spin channels' ranges together."""
    w_lo, w_hi = transition_range(spectra, noccs)
    rW, rS = unrestricted_fit_ranges(spectra, noccs)
    return minimax_points_for_ranges((w_hi / w_lo, rW[1] / rW[0], rS[1] / rS[0]),
                                     target=target, npoints_max=npoints_max)


def screened_chunk(nfreq, naux, chunk_bytes=SCREENED_CHUNK_BYTES):
    """Frequencies per chunk of the omega -> tau transform of W - I."""
    return max(1, min(nfreq, int(chunk_bytes // max(naux * naux * 8, 1))))


def _transform_screened(Ctw, W_omega, chunk_bytes=SCREENED_CHUNK_BYTES):
    """
    sum_omega Ctw[.,omega] (W(i.omega) - I), without ever copying all of W.
    """
    nfreq, naux = W_omega.shape[0], W_omega.shape[-1]
    step = screened_chunk(nfreq, naux, chunk_bytes)
    dg = np.diag_indices(naux)
    out = np.zeros(Ctw.shape[:1] + (naux, naux))
    for k0 in range(0, nfreq, step):
        k1 = min(k0 + step, nfreq)
        blk = W_omega[k0:k1].copy()
        blk[(slice(None),) + dg] -= 1.0
        out += np.tensordot(Ctw[:, k0:k1], blk, axes=(1, 0))
        del blk
    return out


def screened_interaction_rows(W_minus_I, Ctw, naux, comm,
                              chunk_bytes=SCREENED_CHUNK_BYTES):
    """Wt(i.tau) = sum_w Ctw[t, w] (W(i.omega_w) - I) held by auxiliary rows,
    `ProjRows` (ntau, r1 - r0, naux), from each frequency's W - I whole on
    its round-robin owner (`partition`): `W_minus_I` maps this rank's
    frequencies to them.

    The frequencies are folded in the chunks of `_transform_screened`
    (`screened_chunk`, fixed by naux), the owners handing every rank its rows
    of the chunk and each rank adding the chunk into its rows one auxiliary
    row per call (`ProjRows.fold`): a call shape no rank count changes, so a
    rank's rows are the same bits at every rank count on any BLAS. No rank
    holds a whole (ntau, naux, naux) array or the product of a chunk.
    """
    size = 1 if comm is None else comm.Get_size()
    rank = 0 if comm is None else comm.Get_rank()
    nfreq = Ctw.shape[1]
    r0, r1 = contiguous_block(naux, rank, size)
    Wt = ProjRows(np.zeros((Ctw.shape[0], r1 - r0, naux)), naux, comm)
    weights = np.ascontiguousarray(Ctw.T)                 # (nfreq, ntau)
    step = screened_chunk(nfreq, naux, chunk_bytes)
    for k0 in range(0, nfreq, step):
        block = list(range(k0, min(k0 + step, nfreq)))
        owners = [k % size for k in block]
        ks = [k for k, o in zip(block, owners) if o == rank]
        whole = [W_minus_I[k] for k in ks]
        if size == 1:
            whole = np.stack(whole)
        Wt.fold(weights, FrequencyBlock(block, owners, ks, whole))
    return Wt


def screened_interaction_tau_blocked(X, D, eps, nocc, grid, Ctw, mu=None,
                                     freq_block=None, scratch_dir=None,
                                     tile_memory_gb=ISDF_TILE_GB, wt_scratch=None,
                                     transform=None, tau_indices=None,
                                     tau_out_indices=None, comm=None):
    """
    Wt(i.tau) = sum_w Ctw[.,w] ( [I - chi0(i.w)]^-1 - I ), in one blocked pass.

    Frequencies are processed in blocks of `freq_block`, so chi0 is not held
    for the whole axis. Every block needs all of proj(tau) again, and
    rebuilding them is the N^3 cost of the method, so recomputing costs a
    factor nfreq/freq_block in time; `scratch_dir` caches them on disk.
    `wt_scratch` puts Wt itself on disk, memory-mapped: every consumer reads
    it as Wt[k] inside a tau loop, once per k.

    transform: `bare_gauge_transform`, when a reaction field dresses the
    factors. Wt is then the bare screening: the self-energy takes the
    continuum as Duchemin et al.'s static Eq. (18) shift, and screening it
    dynamically as well would count the same polarization twice.

    tau_indices / tau_out_indices / comm: the tau partition inside each
    frequency block. This rank projects only the input points `tau_indices`
    into the block, the block is all-reduced over `comm` (nb x naux^2 per
    block, nfreq x naux^2 over the sweep), every rank inverts it, and this
    rank folds it into its own output rows `tau_out_indices` only. The M^2
    sweep is divided, Wt is held rows-per-rank (ntau/nranks x naux^2), and the
    proj(tau) cache holds this rank's points alone. The self-energy sweep
    downstream reads Wt[k] only for the tau points it owns, so hand it the
    same `tau_out_indices`. With all three None the comm is `current_comm()`,
    and several ranks split the input points here (`partition`) while every
    rank folds every output row, so the return is the whole Wt, identical on
    every rank; a partition handed in without a comm stays the caller's
    partial, never reduced here. An audited run compares the inputs' digests
    and, on the way out, that of a whole Wt (rows held per rank differ by
    design and are not compared).

    X is the MO collocation, or `SlicedFactors` over `comm`, whose occupied
    and virtual columns `split_branches` gathers whole once for the sweep.

    Returns Wt(i.tau) with shape (Ctw.shape[0], naux, naux) when
    `tau_out_indices` is None, matching what `self_energy_matrix_imaginary_time`
    builds internally when Wt_tau is None; otherwise a dict
    {tau index: (naux, naux)} holding the owned rows, which every consumer
    indexes as Wt[k].
    """
    naux, nfreq, ntau = D.shape[1], grid.nfreq, grid.ntau
    nb = int(freq_block or nfreq)
    if comm is None and tau_indices is None and tau_out_indices is None:
        comm = current_comm()
        if comm is not None and comm.Get_size() > 1:
            tau_indices = partition(ntau, comm.Get_rank(), comm.Get_size())
    rank = 0 if comm is None else comm.Get_rank()
    nranks = 1 if comm is None else comm.Get_size()
    on_layout(X, comm)
    X_o, X_v, e_o, e_v, mu, _, _ = split_branches(X, eps, nocc, mu)
    if nranks > 1:
        agreement((X_o, X_v, D, eps, Ctw, transform), comm, audit_only=True,
                  label='screened_interaction_tau_blocked inputs')
    which_in = range(ntau) if tau_indices is None else np.atleast_1d(tau_indices)
    rows_out = (np.arange(Ctw.shape[0]) if tau_out_indices is None
                else np.atleast_1d(tau_out_indices))
    if wt_scratch is not None:
        os.makedirs(os.path.dirname(wt_scratch) or '.', exist_ok=True)
        Wt = np.lib.format.open_memmap(
            wt_scratch, mode='w+', dtype=np.float64,
            shape=(len(rows_out), naux, naux))
        Wt[:] = 0.0
    else:
        Wt = np.zeros((len(rows_out), naux, naux))

    cache, path = None, None
    if scratch_dir is not None:
        os.makedirs(scratch_dir, exist_ok=True)
        # per rank: two ranks on one machine must not share a cache file
        path = os.path.join(scratch_dir, f'proj_{ntau}_{naux}_r{rank}.npy')
        cache = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64,
                                          shape=(ntau, naux, naux))
    cached = False
    try:
        for k0 in range(0, nfreq, nb):
            k1 = min(k0 + nb, nfreq)
            blk = np.zeros((k1 - k0, naux, naux))
            for j in which_in:
                if cached:
                    proj = cache[j]
                else:
                    proj = polarizability_projected_tau(
                        X_o, X_v, e_o, e_v, D, grid.tau_points[j],
                        tile_memory_gb=tile_memory_gb)
                    if cache is not None:
                        cache[j] = proj
                blk += grid.cosft_wt[k0:k1, j, None, None] * proj
            if cache is not None:
                cached = True
            if nranks > 1:
                reduce_sum(blk, comm)         # every rank now holds chi0(block)
            for m in range(k1 - k0):
                blk[m] = dyson_screening(blk[m], transform, correlation=True)
            # one output tau at a time: `Wt += tensordot(Ctw[:, k0:k1], blk)`
            # would materialize a temporary the size of Wt
            for i, t in enumerate(rows_out):
                Wt[i] += np.tensordot(Ctw[t, k0:k1], blk, axes=(0, 0))
            del blk
    finally:
        if cache is not None:
            del cache
            if path and os.path.exists(path):
                os.remove(path)
    if wt_scratch is not None:
        Wt.flush()
        Wt = np.lib.format.open_memmap(wt_scratch, mode='r')
    if nranks > 1:
        agreement(Wt if tau_out_indices is None else None, comm,
                  audit_only=True,
                  label='screened_interaction_tau_blocked outputs')
    if tau_out_indices is None:
        return Wt
    return {int(t): Wt[i] for i, t in enumerate(rows_out)}


def _morton_order(coords):
    """Z-order interpolation points so a contiguous block is spatially compact.

    The grid is built atom by atom, and atom order in a geometry file is not
    spatial, so contiguous index blocks otherwise straddle the whole molecule
    and no distance screen can bite.
    """
    c = coords - coords.min(axis=0)
    scale = c.max()
    if scale <= 0:
        return np.arange(len(c))
    bits = 21                                     # 3 * 21 fits one uint64
    q = np.minimum((c / scale * (2**bits - 1)).astype(np.uint64), 2**bits - 1)
    key = np.zeros(len(c), dtype=np.uint64)
    for b in range(bits):
        for d in range(3):
            key |= ((q[:, d] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + d)
    return np.argsort(key)


def sigma_blocks(M, naux, block_memory_gb=ISDF_TILE_GB):
    """[(p0, p1)] interpolation-point blocks of the self-energy sweep, b rows
    each so that one (b, naux) and two (b, b) blocks fit the budget: set by
    M, naux and the budget alone."""
    b = int((-naux + np.sqrt(naux**2 + 8 * block_memory_gb * BYTES_PER_GB / 8)) / 4)
    b = max(1, min(M, b))
    edges = list(range(0, M, b)) + [M]
    return list(zip(edges[:-1], edges[1:]))


def _far_block_pairs(points, blocks, screen_r_cut):
    """far[ip, iq]: blocks whose bounding spheres are further apart than
    screen_r_cut (Bohr), on Morton-ordered points."""
    cen = np.array([points[p0:p1].mean(axis=0) for p0, p1 in blocks])
    rad = np.array([np.linalg.norm(points[p0:p1] - c, axis=1).max()
                    for (p0, p1), c in zip(blocks, cen)])
    sep = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
    return sep - rad[:, None] - rad[None, :] > screen_r_cut


def spatially_ordered(X_ao, D, coords, blocks, screen_r_cut):
    """(X_ao, D, far): the grid rows in Morton order and the block pairs
    `screen_r_cut` drops, where both are given; else the rows as they are and
    far None. Permuting the grid index relabels a summation index and leaves
    Sigma unchanged."""
    if coords is None or not screen_r_cut:
        return X_ao, D, None
    idx = _morton_order(np.asarray(coords))
    return (np.ascontiguousarray(X_ao[idx]), np.ascontiguousarray(D[idx]),
            _far_block_pairs(np.asarray(coords)[idx], blocks, screen_r_cut))


def self_energy_matrix_imaginary_time(X_ao, D, W_omega, mo_coeff, eps, nocc,
                                      tau_points, omega_in, omega_out,
                                      mu=None, ranges=None, tau_indices=None,
                                      Wt_tau=None,
                                      block_memory_gb=ISDF_TILE_GB,
                                      coords=None, screen_r_cut=None):
    """Full Sigma^c_{mu nu}(i.omega) in the AO basis, shape (nfreq, nao, nao).

    The whole chain in one call, with the outer contraction keeping both AO
    indices:

        Sigma_{mu nu}(tau) = sum_PQ X_ao[P,mu] (Zt_PQ * Ghat_PQ) X_ao[Q,nu]

    Two collocation matrices are involved and they are not interchangeable.
    Ghat needs the occupied/virtual split, so it is built from the MO
    collocation X_mo = X_ao @ mo_coeff; the outer indices are AO, so they use
    X_ao. Passing an MO-basis X for both silently returns Sigma in the MO basis
    instead.

    Cost per tau is O(M^2 N + M N^2): two GEMMs and a Hadamard product for the
    whole matrix, not per element. The frequency route needs O(N^3) per
    state, so it matches this only for a handful of states.

    Wt_tau: the screened interaction already on the time grid. Pass it when the
    caller built W blockwise (`screened_interaction_tau_blocked`) and W_omega
    ((nfreq, naux, naux), the largest array on this route) was not formed;
    W_omega is then ignored.

    block_memory_gb caps the per-block working set. It does not change the
    answer or the flop count, only the peak allocation.

    coords + screen_r_cut (Bohr) drop (P, Q) block pairs whose bounding spheres
    are further apart than the cutoff. Sigma^{<,>}_PQ decays in |r_P - r_Q| --
    G at a rate set by the gap, Wt because it is screened -- so the surviving
    fraction falls with system size, which is where the cubic scaling is
    realized. A magnitude bound is not usable here: Cauchy-Schwarz on
    ||G[P]|| ||G[Q]|| discards the row overlap that carries the decay, and
    measured on benzene it drops 34% of pairs where only 3.7% are negligible.

    tau_indices selects a subset of tau points and returns that subset's
    contribution; the full Sigma is the sum over subsets, since the tau -> omega
    transform is a sum over tau. Distributing tau across ranks and reducing is
    therefore exact, with each rank threading its own GEMMs -- the same
    two-level split `chi0_imaginary_frequency` supports.

    Memory is (len(omega_out), nao, nao) complex: the returned array and
    little else; the time points are folded in as they are built. Project it
    down to the MO diagonal with `sigma_ao_to_mo_diagonal` (evGW, G0W0) and
    discard, or loop over frequency blocks, if that does not fit.
    """
    occ, virt = get_occ_virt_indices(eps, nocc)
    if mu is None:
        mu = particle_hole_window(eps, nocc)[2]
    rW, rS = ranges or sigma_fit_ranges(eps, nocc, mu=mu)

    if Wt_tau is None:
        Ctw, _ = minimax_transform_weights(COSINE_WT, tau_points, omega_in,
                                           *rW, warn=False)
        Wt_tau = _transform_screened(Ctw, W_omega)
    # else the caller built it blockwise and W_omega was not formed

    X_mo = X_ao @ mo_coeff
    X_o, X_v = X_mo[:, occ], X_mo[:, virt]
    e_o, e_v = eps[occ] - mu, eps[virt] - mu

    ntau, nao = len(tau_points), X_ao.shape[1]
    C, _ = minimax_transform_weights(COSINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    S, _ = minimax_transform_weights(SINE_TW, tau_points, omega_out, *rS,
                                     warn=False)

    # Streamed over tau: the tau -> omega transform is a sum over tau, so each
    # time point is folded into the output as soon as it is built. Staging
    # Sigma^{<,>}(tau) would hold two (ntau, nao, nao) arrays, and
    # `sig_g +/- sig_l` two more, each the size of the result when
    # nfreq == ntau.
    # zeros, not empty: with tau_indices set only the owned points contribute
    # and the rest must add nothing, since the caller reduces over subsets.
    out = np.zeros((len(omega_out), nao, nao), dtype=complex)
    # Blocked over the interpolation index: Zt, G_l and G_g are each (M, M),
    # and the unblocked form holds three of them plus the Hadamard temporary.
    # Every term is a sum over P, so cutting that index costs nothing:
    # the three GEMMs become (b, M) row slabs, the outer contraction
    # accumulates into a (nao, M) buffer and multiplies by X_ao once at the end.
    # Flop counts are identical term by term; only the working set changes.
    M, naux = X_ao.shape[0], D.shape[1]
    pairs = sigma_blocks(M, naux, block_memory_gb)
    # Spatial order first, then block: the screen is geometric, so the blocks
    # have to be. Permuting P is a relabelling of a summation index and leaves
    # Sigma unchanged.
    X_ao, D, far = spatially_ordered(X_ao, D, coords, pairs, screen_r_cut)
    if far is not None:
        X_mo = X_ao @ mo_coeff
        X_o, X_v = X_mo[:, occ], X_mo[:, virt]

    which = range(ntau) if tau_indices is None else np.atleast_1d(tau_indices)
    for k in which:
        _record_sigma_build('ao', k)
        tau = tau_points[k]
        Wk = Wt_tau[k]
        Xo_t = X_o * np.exp(e_o * tau)
        Xv_t = X_v * np.exp(-e_v * tau)

        T_l = np.zeros((nao, M))
        T_g = np.zeros((nao, M))
        for ip, (p0, p1) in enumerate(pairs):
            DW = D[p0:p1] @ Wk
            Xa_p = X_ao[p0:p1].T
            for iq, (q0, q1) in enumerate(pairs):
                if far is not None and far[ip, iq]:
                    continue
                Zt = DW @ D[q0:q1].T
                G = Xo_t[p0:p1] @ X_o[q0:q1].T
                G *= Zt                              # in place; Zt is reused
                T_l[:, q0:q1] += Xa_p @ G
                G = Xv_t[p0:p1] @ X_v[q0:q1].T
                G *= Zt
                T_g[:, q0:q1] -= Xa_p @ G
                del Zt, G
            del DW
        s_l = T_l @ X_ao
        s_g = T_g @ X_ao
        del T_l, T_g
        even_k, odd_k = s_g + s_l, s_g - s_l
        # One frequency at a time: np.multiply.outer(C[:, k], even_k) would be
        # correct but allocates a whole (nfreq, nao, nao) temporary per tau,
        # which is the thing being avoided.
        for w in range(len(omega_out)):
            out.real[w] += C[w, k] * even_k
            out.imag[w] += S[w, k] * odd_k
    out *= -0.5
    return out


def sigma_factor_tiles(X_ao, D, mo_coeff, eps, nocc, mu=None, comm=None,
                       transform=None, coords=None, screen_r_cut=None,
                       X_mo=None, ovlp=None, numerics=None):
    """(`TiledFactors` of [X_ao C | D T], far) for the self-energy sweep: the
    MO collocation the Green's functions are built from and the bare-gauge
    Coulomb factor, in fixed grid tiles, each tile formed on its owner from
    its own rows (`GridTileRows.map_tiles`), so no rank holds X_ao, X_ao C or
    D whole.

    X_ao and D are this rank's rows of `SlicedFactors` (pass the factors as
    X_ao, D None or a whole D on their grid, `SlicedFactors.coulomb_rows`)
    or whole arrays. X_ao None takes the collocation from the
    MO one, X_ao = X_mo C^T S (`space_time._ao_collocation`; X_mo and ovlp
    given). transform: T of a reaction field's bare gauge, None in the gas
    phase. coords and screen_r_cut: the grid in Morton order and the tile
    pairs the far-field screen drops (`far`, None without a screen), as
    `spatially_ordered` orders and drops the AO build's blocks. The tile
    rows and a pass's budget are `numerics.layout.tile_gb`'s
    (`grid_tile_rows`)."""
    comm = current_comm() if comm is None else comm
    size = 1 if comm is None else comm.Get_size()
    eps = np.asarray(eps, float)
    occ, virt = get_occ_virt_indices(eps, nocc)
    if mu is None:
        mu = particle_hole_window(eps, nocc)[2]
    C = np.asarray(mo_coeff)
    if is_sliced(X_ao):
        f = X_ao.require(comm)
        parts, npts, whole = [f.X_ao, f.coulomb_rows(D)], f.npts, False
        coords = f.coords if coords is None else coords
    elif X_ao is None:
        if is_sliced(X_mo):
            f = X_mo.require(comm)
            parts, npts, whole = [f.X_mo, f.coulomb_rows(D)], f.npts, False
            coords = f.coords if coords is None else coords
        else:
            parts, npts, whole = [X_mo, D], X_mo.shape[0], True
        CtS = C.T @ ovlp
    else:
        parts, npts, whole = [X_ao, D], X_ao.shape[0], True
    ncol = parts[0].shape[1] + parts[1].shape[1]
    nmo, naux = C.shape[1], parts[1].shape[1]
    block = grid_tile_rows(npts, max(ncol, nmo + naux), numerics)
    order = (None if coords is None or not screen_r_cut
             else _morton_order(np.asarray(coords)))
    raw = column_tiles(parts, npts, block, comm if size > 1 else None, order,
                       whole=whole)
    raw.pass_gb = layout_tile_gb(numerics)
    n0 = parts[0].shape[1]

    def sigma_columns(rows):
        x = rows[:, :n0] if X_ao is not None else rows[:, :n0] @ CtS
        d = rows[:, n0:] if transform is None else rows[:, n0:] @ transform
        return np.hstack([x @ C, d])

    tiles = raw.map_tiles(sigma_columns, nmo + naux)
    del raw
    far = None
    if order is not None:
        far = _far_block_pairs(np.asarray(coords)[order], tiles.bounds,
                               screen_r_cut)
    return (TiledFactors(tiles, len(occ), len(occ) + len(virt),
                         eps[occ] - mu, eps[virt] - mu), far)


def self_energy_diagonal_mo(tiled, Wt, eps, nocc, states, tau_points,
                            omega_out, mu=None, ranges=None, far=None):
    """Sigma^c_pp(i.omega_out) for `states`, (nstates, nfreq), whole on
    every rank: the diagonal of the one self-energy build per tau point
    (`self_energy_mo_tiles`), folded from the tau points onto omega_out."""
    if mu is None:
        mu = particle_hole_window(eps, nocc)[2]
    _, rS = ranges or sigma_fit_ranges(eps, nocc, mu=mu)
    C, _ = minimax_transform_weights(COSINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    S, _ = minimax_transform_weights(SINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    states = np.atleast_1d(states)

    def diagonal(s_l, s_g):
        return np.stack([np.diagonal(s_l)[states], np.diagonal(s_g)[states]])
    sig = np.stack(self_energy_mo_tiles(tiled, Wt, tau_points, diagonal, far),
                   axis=1)                       # (2, ntau, nstates)
    sig_l, sig_g = sig[0], sig[1]
    return -0.5 * ((sig_g + sig_l).T @ C.T + 1j * ((sig_g - sig_l).T @ S.T))


def self_energy_mo_tiles(tiled, Wt, tau_points, take, far=None):
    """[take(Sigma^<(tau), Sigma^>(tau)) for each tau point], on every rank:
    every matrix element a caller needs, taken from the one build per tau
    point (`self_energy_tau_points`) and gathered in tau order."""
    mine = [(k, take(s_l, s_g)) for k, s_l, s_g in
            self_energy_tau_points(tiled, Wt, tau_points, far)]
    comm = Wt.comm
    every = (mine if comm is None
             else [pair for part in comm.allgather(mine) for pair in part])
    got = dict(every)
    return [got[k] for k in range(len(tau_points))]


def self_energy_tau_points(tiled, Wt, tau_points, far=None, half=False):
    """(k, Sigma^<(tau_k), Sigma^>(tau_k)) for this rank's tau points: the
    ONE self-energy build per tau point of a space-time GW evaluation. A
    collective: every rank reads the iterator to its end.

        Sigma^{<,>}(tau) = X^T (Zt * G^{<,>}(tau)) X,   Zt = (D Wt) D^T,

    (nmo, nmo) in the MO collocation X = X_ao C of the tiles
    (`sigma_factor_tiles`), which is C^T Sigma_AO C: the AO self-energy and
    its MO transform in one, with nothing per state. Each tau point is built
    whole on one rank (tau k on rank k % size, in rounds of `size`): its p
    tiles in order, each against every q tile streamed past
    (`GridTileRows.sweep`), Y_p = sum_q (Zt * G)_pq X_q, then
    Sigma += X_p^T Y_p, p ascending, all of it GEMMs on the tiles' rows. So
    a tau point's matrix is the same bits at every rank count, one rank
    included. A rank holds its tiles, the passing q tile and two (nmo, nmo)
    accumulators; Wt(tau) is gathered whole on its owner alone. far: the
    (p, q) tile pairs the far-field screen drops. half: Zt * G is symmetric
    on the grid, so the tile pairs q > p stand for their mirror images too:
    half the products for the same matrices, exactly symmetric, their sums
    in another order."""
    size, rank = Wt.size_rank()
    F, no, nmo = tiled.tiles, tiled.nocc, tiled.nmo
    naux = tiled.naux
    tau_points = np.asarray(tau_points, float)
    ntau, nt = len(tau_points), len(F.bounds)
    for k0 in range(0, ntau, size):
        k = k0 + rank
        own = k < ntau
        slabs = {kk: slab.copy() for kk, slab in
                 Wt.gather_slices([k] if own else [])}
        acc = ([np.zeros((nmo, nmo)), np.zeros((nmo, nmo))] if own
               else None)

        def start(kk, p, rows):
            tau = tau_points[kk]
            x = rows[:, :nmo]
            return [p, rows[:, nmo:] @ slabs[kk],
                    x[:, :no] * np.exp(tiled.e_o * tau),
                    x[:, no:] * np.exp(-tiled.e_v * tau),
                    np.zeros((rows.shape[0], nmo)),
                    np.zeros((rows.shape[0], nmo))]

        def step(state, q, rows):
            p, DW, xo, xv, y_l, y_g = state
            if (half and q < p) or (far is not None and far[p, q]):
                return
            Zt = DW @ rows[:, nmo:].T
            if half and q > p:
                Zt *= 2.0
            x_q = rows[:, :nmo]
            G = xo @ x_q[:, :no].T
            G *= Zt
            y_l += G @ x_q
            G = xv @ x_q[:, no:].T
            G *= Zt
            y_g -= G @ x_q

        def finish(kk, p, rows, state):
            x = rows[:, :nmo]
            acc[0] += x.T @ state[4]
            acc[1] += x.T @ state[5]

        F.sweep([(k, p) for p in range(nt)] if own else [], start, step,
                finish,
                lambda p: (F.bounds[p][1] - F.bounds[p][0]) * 8
                * (naux + 3 * nmo + F.rows.shape[1]))
        if own:
            _record_sigma_build('tiles', k)
            if half:
                acc = [0.5 * (a + a.T) for a in acc]
            yield k, acc[0], acc[1]
        del slabs, acc


def self_energy_at_zero(points, weights, tau_points, nmo, comm=None):
    """(Sigma^c(0), M) in the MO basis, (nmo, nmo) and symmetric, the same on
    every rank: Sigma^c(i.omega) at omega = 0 and M = 1 - dSigma^c/d(i.omega)
    there, from `points`, the iterator over this rank's (k, Sigma^<, Sigma^>)
    of the one build (`self_energy_tau_points`: tau k on rank k % size, in
    rounds of `size`), and the Laplace quadrature
    sum_k w_k exp(-x tau_k) = 1/x:

        Sigma^c(0) = -sum_k w_k (Sigma^> + Sigma^<)(tau_k)
        M - 1      =  sum_k w_k tau_k (Sigma^> - Sigma^<)(tau_k),

    the second from minus the x derivative of the quadrature, 1/x^2. With
    W(tau) negative semidefinite every term of M - 1 is positive
    semidefinite. The terms are added in tau order, so the sums are the same
    bits at every rank count. Each round is added before the next is built
    (`ordered_sliced_fold`): a rank holds its own term and the few copies the
    exchange makes of it, whatever the number of tau points, and receives the
    sum once at the end."""
    points, ntau = iter(points), len(tau_points)
    size = 1 if comm is None else comm.Get_size()

    def rounds():
        for k0 in range(0, ntau, size):
            # a rank without a tau point in the last round still takes part
            # in its sweep: every rank asks once a round
            terms = {k - k0: np.stack([-weights[k] * (s_g + s_l),
                                       weights[k] * tau_points[k]
                                       * (s_g - s_l)])
                     for k, s_l, s_g in itertools.islice(points, 1)}
            yield terms, range(min(size, ntau - k0))
    total = ordered_sliced_fold(rounds(), comm, np.zeros((2, nmo, nmo)))
    sigma0, m = (0.5 * (a + a.T) for a in total)
    m[np.diag_indices(nmo)] += 1.0
    return sigma0, m


def sigma_ao_to_mo_diagonal(sigma_ao, mo_coeff, states=None):
    """MO-diagonal Sigma_pp, (nfreq, nstates) -- what evGW needs.

    Never forms the full MO matrix, so it stays O(nfreq nao^2 nstates).
    """
    C = mo_coeff if states is None else mo_coeff[:, states]
    return np.einsum('mp,wmn,np->wp', C, sigma_ao, C, optimize=True)


def screened_interaction_tau(proj_tau, grid, Ctw, tile_gb=ISDF_TILE_GB,
                             comm=None):
    """Wt(tau) = sum_w Ctw[t, w] ([I - chi0_w]^-1 - I) from proj(tau), (ntau_out, naux, naux).

    W - I is folded into imaginary time one frequency block at a time, so no
    (nfreq, naux, naux) array exists; the transform weights Ctw are the
    omega -> tau half of `sigma_transforms`.

    comm: an MPI communicator (or `simulated_world` rank) whose ranks all call
    this in lockstep. proj(tau) arrives whole, so the only work left is the
    naux^3 inversion at each frequency and frequency is the compute axis here;
    tau_out carries no inversion and splitting it would replicate every one of
    them. Unlike the contour-deformation contraction this axis is not
    reduction-free (Wt(tau) is a sum over frequencies), so the split ends in
    one all-reduce of the result, ntau_out x naux^2. Each inversion is the
    serial one bitwise, its chi0 rows cut from the serial block
    (`owned_frequency_blocks`), so only that sum re-associates. None is
    `current_comm()`. proj(tau) arrives identical on every rank by
    construction and is not broadcast; an audited run compares its digest and
    Wt's (`mpi_grid.agreement`).
    """
    naux = proj_tau.shape[-1]
    comm = current_comm() if comm is None else comm
    rank, nranks = ((comm.Get_rank(), comm.Get_size()) if comm is not None
                    else (0, 1))
    if nranks > 1:
        agreement((proj_tau, Ctw), comm, audit_only=True,
                  label='screened_interaction_tau inputs')
    nu_mine = partition(grid.nfreq, rank, nranks) if nranks > 1 else None
    Wt_tau = np.zeros((Ctw.shape[0], naux, naux))
    for ks, blk in owned_frequency_blocks(proj_tau, grid.cosft_wt, tile_gb,
                                          nu_mine):
        for m in range(len(ks)):
            blk[m] = dyson_screening(blk[m], correlation=True)
        Wt_tau += np.tensordot(Ctw[:, ks], blk, axes=(1, 0))
    if nranks > 1:
        reduce_sum(Wt_tau, comm)
        agreement(Wt_tau, comm, audit_only=True,
                  label='screened_interaction_tau outputs')
    return Wt_tau


def self_energy_density_fitted(B, W_omega, eps, nocc, tau_points, omega_in,
                              omega_out, states, mu=None, ranges=None):
    """Sigma^c_pp(i.omega_out) on the density-fitted factor B (naux, nmo,
    nmo), (nstates, nfreq): `self_energy_matrix_imaginary_time`'s
    quadrature -- W - I carried to the time grid by the same cosine
    transform, Sigma^<,> per tau and folded back by the same cosine and sine
    transforms -- with ONE self-energy build per tau point, the whole MO
    matrix from the pair densities,
        Sigma^<_pq(tau) =  sum_i e^{(e_i - mu) tau} B[:,p,i]^T Wt(tau) B[:,q,i]
        Sigma^>_pq(tau) = -sum_a e^{-(e_a - mu) tau} B[:,p,a]^T Wt(tau) B[:,q,a]
    as GEMMs, and the states' diagonal read from it."""
    if mu is None:
        mu = particle_hole_window(eps, nocc)[2]
    rW, rS = ranges or sigma_fit_ranges(eps, nocc, mu=mu)
    Ctw, _ = minimax_transform_weights(COSINE_WT, tau_points, omega_in, *rW,
                                       warn=False)
    Wt_tau = _transform_screened(Ctw, W_omega)
    C, _ = minimax_transform_weights(COSINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    S, _ = minimax_transform_weights(SINE_TW, tau_points, omega_out, *rS,
                                     warn=False)
    states = np.atleast_1d(states)
    sig_l = np.zeros((len(tau_points), len(states)))
    sig_g = np.zeros((len(tau_points), len(states)))
    for k, s_l, s_g in density_fitted_tau_points(B, Wt_tau, eps, nocc,
                                                 tau_points, mu):
        sig_l[k] = np.diagonal(s_l)[states]
        sig_g[k] = np.diagonal(s_g)[states]
    return -0.5 * ((sig_g + sig_l).T @ C.T + 1j * ((sig_g - sig_l).T @ S.T))


def density_fitted_tau_points(B, Wt_tau, eps, nocc, tau_points, mu):
    """(k, Sigma^<(tau_k), Sigma^>(tau_k)), whole MO matrices, for every tau
    point: the density-fitted twin of `self_energy_tau_points`, on one rank.
    Wt_tau: (ntau, naux, naux)."""
    occ, virt = get_occ_virt_indices(eps, nocc)
    e_o, e_v = eps[occ] - mu, eps[virt] - mu
    naux, nmo = B.shape[0], B.shape[1]
    # [p, (P, m)] and [(P, m), q] views of B for each branch's orbitals m
    branches = []
    for m, sign in ((occ, 1.0), (virt, -1.0)):
        Bm = np.ascontiguousarray(B[:, :, m])                 # (P, p, m)
        branches.append((m, sign, Bm,
                         np.ascontiguousarray(Bm.transpose(1, 0, 2))
                         .reshape(nmo, naux * len(m))))
    for k, tau in enumerate(tau_points):
        _record_sigma_build('df', k)
        both = []
        for (m, sign, Bm, Bm_p), e in zip(
                branches, (np.exp(e_o * tau), np.exp(-e_v * tau))):
            WB = (Wt_tau[k] @ Bm.reshape(naux, -1)).reshape(Bm.shape)
            WB *= e[None, None, :]
            sigma = Bm_p @ WB.transpose(0, 2, 1).reshape(naux * len(m), nmo)
            both.append(sign * sigma)
            del WB, sigma
        yield k, both[0], both[1]
