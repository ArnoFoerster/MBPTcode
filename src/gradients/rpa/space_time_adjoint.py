"""Reverse mode of the space-time/ISDF correlation chain.

The forward chain that `LinearResponse/space_time.py` and `GW/imaginary_time.py`
evaluate is, for every imaginary-time point,

    G^o_PQ(tau) = sum_i X_o[P,i] X_o[Q,i] e^{ e_i tau}
    G^v_PQ(tau) = sum_a X_v[P,a] X_v[Q,a] e^{-e_a tau}
    Pi_PQ(tau)  = G^o_PQ G^v_PQ                      (elementwise)
    proj(tau)   = -2 D^T Pi(tau) D
    chi0(i.w)   = sum_tau cosft_wt[w,tau] proj(tau)

and then a matrix function of chi0. Every step is a GEMM or a Hadamard product,
so every adjoint is a GEMM or a Hadamard product of the same shape: the reverse
pass costs what the forward pass costs, and the gradient is O(N^3) with the
forward's prefactor. Per tau point and row block,

    Pibar = -2 D projbar D^T                         (Hadamard operand)
    Gobar = Pibar * G^v,   Gvbar = Pibar * G^o       (elementwise)
    Xbar_o[R,i] = 2 e^{e_i tau} (Gobar X_o)[R,i]
    ebar_o[i]   = tau e^{e_i tau} sum_P X_o[P,i] (Gobar X_o)[P,i]

X is (M, norb) and D is (M, naux), and nothing may grow faster than they do:

  * The polarizability Pi = G^o * G^v is the one (M x M) object, and it is
    never held: `polarizability_tau` runs the energy routes' kernel,
    `LinearResponse.space_time.polarizability_projected_tau`, over every tau
    point; `polarizability_backward` tiles over grid rows as that kernel does;
    and the Green's functions are rebuilt in the reverse pass rather than
    taped. One forward kernel serves the energy and the gradient.
  * Everything downstream lives in the auxiliary basis. proj(tau), (ntau, naux,
    naux), is the one object of that size (every frequency is a fixed linear
    combination of it), and adjoints come back in the same space as
    projbar(tau). The dRPA and self-energy routes keep it whole; the
    quasiparticle solves hold it and projbar by auxiliary rows over the ranks
    (`ProjRows`), which `polarizability_backward` reads one gathered tau slice
    at a time. Frequencies are visited in blocks sized by `tile_gb`
    (`frequency_blocks`), so nothing scales as (nfreq, naux, naux); at
    naux ~ 5000 each frequency is 200 MB.
  * A few diagonal elements of the self-energy are not built on the grid.
    Sigma_pp(tau) = sum_PQ X[P,p] (Zt * G)_PQ X[Q,p] with Zt = D Wt D^T is
    three (M x M) arrays per tau and O(M^2 naux) to form. The same number is

        Sigma^<_pp(tau) = sum_i e^{e_i tau} B_p[:,i]^T Wt(tau) B_p[:,i],
        B_p[P,q] = sum_k D[k,P] X[k,p] X[k,q],

    the pair density of one bra state in the auxiliary basis, (naux x norb),
    and one GEMM per tau. `three_index_slice` builds it in O(M naux norb) and
    `three_index_slice_backward` chains its adjoint back to X and D at the
    same cost. The whole matrix at zero frequency is built on the grid, once
    per tau point, and `self_energy_backward_tiles` is its adjoint, tile by
    tile like the polarizability's.

Adjoints are returned with respect to (eps, X, D); dX/dR and dD/dR are a
separate layer.

X and D may be `SlicedFactors` (each rank's grid rows of X_mo and D); every
entry point that reads them gathers what it reads whole once (`whole_factor`)
and drops it on return, since the M^2 sweeps contract the grid index on both
sides of every GEMM. `polarizability_backward` and `chi0_frequency` take the
occupied and virtual branches of X_mo rather than X_mo and two copies. The
gathered arrays are the whole ones verbatim, so every output is the whole
factors' bit for bit. The adjoints come back whole (all-reduced sums over the
tau partition).

The chain is differentiable up to Sigma_c(i.omega) and no further: the Pade
continuation to the real axis has a derivative of order 1e11 (water/cc-pVDZ,
a unit-norm perturbation of Sigma(i.omega) at 8 to 24 Thiele nodes: the
inverse differences divide by near-zero differences), so a quasiparticle
gradient needs a continuation-free equation: `contour_deformation` supplies
one, wired by `qp_space_time`, and the self-energy at zero frequency another
(`gradients.gwbse.qp_zero_frequency`).

The reverse passes differentiate the forward routines the energy routes
evaluate (`SingleReference.GW.imaginary_time`, `LinearResponse.space_time`,
the transforms of `Base/utils/grids/time_frequency.py`), imported from there.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import FIT_CHOLESKY_BLOCK, ISDF_TILE_GB
from src.Base.factorization.sliced_factors import GridTileRows, whole_factor
from src.Base.utils.parallel.mpi_grid import (agreement, allgather_ranges,
                                              current_comm, partition,
                                              reduce_scatter_rows, reduce_sum)
from src.Base.orbital_spaces import get_occ_virt_indices
from src.SingleReference.LinearResponse.space_time import (
    ProjRows, chi0_imaginary_frequency, frequency_blocks,
    owned_frequency_blocks, polarizability_projected_sweep,
    factors_share_a_sweep, grid_factor_tiles, layout_tile_gb,
    rpa_correlation_energy_space_time,
    split_branches, square_tile_rows, tile_rows)
from src.Base.factorization.factor_storage import is_sliced


# ---------------------------------------------------------------------------
# the polarizability: the (M x M) sweep, forward and reverse
# ---------------------------------------------------------------------------

def polarizability_tau(X, D, eps, nocc, grid, mu=None, tile_gb=ISDF_TILE_GB,
                       tau_indices=None):
    """proj(tau) = -2 D^T Pi(tau) D on every tau point: (ntau, naux, naux).

    The energy routes' kernel, `polarizability_projected_tau`, run over
    `grid.tau_points` and kept whole rather than streamed into chi0. This is
    the one whole object of the N^3 route, and `polarizability_backward` below
    is its reverse, block for block; tests/test_space_time_shared_kernel.py
    pins the two callers together.

    tau_indices: compute these points only and leave the rest zero, for a
    sweep split over ranks; the sum over disjoint subsets is the whole.

    `SlicedFactors` are gathered whole, X_mo and D once each: the energy
    routes' sweep reads the collocation as an array.
    """
    X, D = whole_factor(X, 'X_mo'), whole_factor(D, 'D')
    return polarizability_projected_sweep(X, D, eps, nocc, grid.tau_points,
                                          mu=mu, tau_indices=tau_indices,
                                          tile_memory_gb=tile_gb)


def chi0_frequency(X, D, eps, nocc, grid, mu=None, tile_gb=ISDF_TILE_GB,
                   tau_indices=None):
    """chi0(i.omega) in the auxiliary basis, (nfreq, naux, naux) -- whole.

    `LinearResponse.space_time.chi0_imaginary_frequency` under this package's
    argument names. It holds the entire frequency axis, so it is a reference
    and a small-grid convenience; the routes below never call it.

    tau_indices: sweep only these tau points, for a split over ranks. chi0 is
    accumulated as the points arrive rather than kept per point, so the sum
    over disjoint subsets is the whole up to summation order, not bitwise.

    `SlicedFactors` as X reach the sweep as they are, which gathers its two
    branches; as D they are gathered whole once.
    """
    return chi0_imaginary_frequency(X, whole_factor(D, 'D'), eps, nocc, grid,
                                    mu=mu, tau_indices=tau_indices,
                                    tile_memory_gb=tile_gb)


def polarizability_backward(proj_bar, X, D, eps, nocc, grid, mu=None,
                            tile_gb=ISDF_TILE_GB, tau_indices=None):
    """(eps_bar, X_bar, D_bar) for an adjoint proj_bar, (ntau, naux, naux), on proj(tau).

    One reverse sweep of the same loop, at the same cost: per tau and row block
    two Green's-function GEMMs, two Hadamard products and three more GEMMs.
    proj_bar is symmetrized per tau here, so a caller may hand over the raw
    adjoint of whatever it built from proj.

    tau_indices: only these tau points contribute. All three outputs are sums
    over tau, so the sum over disjoint subsets is the whole -- the tau
    partition of the forward sweep, reduced once per gradient, M (norb + naux)
    doubles.

    proj_bar may be `ProjRows`: each of this rank's tau points is then
    gathered whole from the ranks' rows as the sweep reaches it
    (`ProjRows.tau_slices`), the same bits as the whole array's slice, and no
    rank holds more than its rows and one slice.

    `SlicedFactors` as X are read as their two branches, gathered once each by
    `split_branches`, and as D gathered whole once; the adjoints are whole.
    """
    if isinstance(proj_bar, ProjRows):
        slabs = proj_bar.tau_slices(tau_indices)
    else:
        which = (range(grid.ntau) if tau_indices is None
                 else np.atleast_1d(tau_indices))
        slabs = ((k, proj_bar[k]) for k in which)
    return _sweep_backward(slabs, X, D, eps, nocc, grid, mu, tile_gb)


def _sweep_backward(slabs, X, D, eps, nocc, grid, mu, tile_gb):
    """`polarizability_backward` over the (k, projbar slice k) pairs `slabs`
    yields, one tau slice at a time and in its order, so a caller whose
    projbar has a closed form or is held by rows never hands over the
    (ntau, naux, naux) array."""
    X_o, X_v, e_o, e_v, _, occ, virt = split_branches(X, eps, nocc, mu)
    D = whole_factor(D, 'D')
    M, naux = X_o.shape[0], D.shape[1]
    rows = square_tile_rows(tile_rows(M, tile_gb, 4 * M * 8))

    eps_bar = np.zeros_like(np.asarray(eps, float))
    X_bar = (np.zeros((M, X.nmo)) if is_sliced(X)
             else np.zeros_like(X))
    D_bar = np.zeros_like(D)

    # Four (rows, M) buffers reused across every tau point and block: the
    # backward pass touches six such arrays per block, and allocating them is
    # comparable to the products themselves at these shapes.
    Go = np.empty((rows, M))
    Gv = np.empty((rows, M))
    scratch = np.empty((rows, M))
    work = np.empty((rows, M))
    # E = -2 D pb, one (M, naux) buffer for every tau point: the product
    # written into it and scaled in place, the same bits as -2.0 * (D @ pb)
    # (the same GEMM, then an exact scaling by a power of two) without its
    # two whole temporaries
    E = np.empty((M, naux))
    for k, slab in slabs:
        tau = grid.tau_points[k]
        # proj = -2 D^T Pi D: D appears on both sides, Pi and proj_bar are
        # symmetric, and E carries the -2 for everything downstream
        pb = 0.5 * (slab + slab.T)
        np.matmul(D, pb, out=E)
        E *= -2.0
        w, u = np.exp(e_o * tau), np.exp(-e_v * tau)
        for p0 in range(0, M, rows):
            p1 = min(p0 + rows, M)
            b = p1 - p0
            np.matmul(X_o[p0:p1] * w, X_o.T, out=Go[:b])
            np.matmul(X_v[p0:p1] * u, X_v.T, out=Gv[:b])
            np.multiply(Go[:b], Gv[:b], out=scratch[:b])          # Pi
            D_bar[p0:p1] += 2.0 * (scratch[:b] @ E)
            np.matmul(E[p0:p1], D.T, out=scratch[:b])             # Pi_bar
            np.multiply(scratch[:b], Gv[:b], out=work[:b])        # Go_bar
            GoX = work[:b] @ X_o
            np.multiply(scratch[:b], Go[:b], out=work[:b])        # Gv_bar
            GvX = work[:b] @ X_v
            X_bar[p0:p1, occ] += 2.0 * GoX * w
            X_bar[p0:p1, virt] += 2.0 * GvX * u
            eps_bar[occ] += tau * w * np.einsum('bi,bi->i', X_o[p0:p1], GoX)
            eps_bar[virt] -= tau * u * np.einsum('ba,ba->a', X_v[p0:p1], GvX)
    return eps_bar, X_bar, D_bar


def chi0_backward(chi0_bar, X, D, eps, nocc, grid, mu=None,
                  tile_gb=ISDF_TILE_GB):
    """(eps_bar, X_bar, D_bar) for an adjoint chi0_bar on chi0(i.omega).

    proj(tau) enters chi0 through the fixed transform weights only, so the
    adjoint transposes them, projbar = cosft_wt^T chi0bar. Each tau slice is
    formed when the sweep reads it and dropped after, so neither the
    (ntau, naux, naux) projbar nor a (nfreq, naux, naux) copy is held.
    For a single frequency's chi0_bar, (1, naux, naux) -- what the static
    screening hands over -- a slice is one product per element and the same
    bits as the whole transform's; for several it is a sum over frequencies
    in another association than the whole transform's GEMM.
    """
    if np.shape(grid.cosft_wt)[0] == 1 and np.shape(chi0_bar)[0] == 1:
        return _of_one(_static_sweep_backward(
            [chi0_bar[0]], X, [D], eps, nocc, grid, mu,
            tile_memory_gb=tile_gb))
    return _sweep_backward(
        ((k, np.tensordot(grid.cosft_wt[:, k], chi0_bar, axes=(0, 0)))
         for k in range(grid.ntau)), X, D, eps, nocc, grid, mu, tile_gb)


def _symmetric_part(a):
    """(a + a^T) / 2, `a` itself where it equals its transpose, so a caller
    that hands over a symmetric adjoint has no second matrix beside it."""
    return a if np.array_equal(a, a.T) else 0.5 * (a + a.T)


def _of_one(adjoints):
    """(eps_bar, X_bar, D_bar) of a sweep handed a list of one factor."""
    eps_bar, X_bar, (D_bar,) = adjoints
    return eps_bar, X_bar, D_bar


def static_chi0_backward(chi0_bars, X, Ds, eps, nocc, grid, mu=None,
                         block=None, comm=None, numerics=None):
    """(eps_bar, X_bar, [D_bar for D in Ds]) of sum_g <chi0_bars[g], chi0_g(0)>,
    chi0_g = -2 D_g^T Pi0 D_g the static polarizability in the gauge of each
    Coulomb factor on the one grid of X (a continuum's dressed and bare one):
    the reverse of `LinearResponse.space_time.static_chi0`.

    The adjoint on the shared Pi0 is the sum of the factors',
    -2 sum_g D_g chi0_bar_g D_g^T, so one sweep serves all of them; each D_bar_g
    takes its own product with Pi0. block: None returns whole arrays (one
    rank), else X_bar and the D_bars are in the grid's tiles over the ranks, as
    `chi0_backward_rows` returns them; there, factors whose tiles do not
    fit the budget together (`factors_share_a_sweep`) are swept one at a time
    and their eps_bar and X_bar added. chi0_bars: (naux, naux) each, whole and
    the same on every rank; `grid` holds the one frequency."""
    if np.shape(grid.cosft_wt)[0] != 1:
        raise ValueError('the static reverse sweep takes a grid of one '
                         f'frequency, not {np.shape(grid.cosft_wt)[0]}')
    if block is None:
        return _static_sweep_backward(chi0_bars, X, Ds, eps, nocc, grid, mu,
                                      tile_memory_gb=layout_tile_gb(numerics))
    comm = current_comm() if comm is None else comm
    if factors_share_a_sweep(X, Ds, comm, numerics):
        return _static_sweep_rows(chi0_bars, X, Ds, eps, nocc, grid, mu,
                                  int(block), comm)
    eps_bar, X_bar, D_bars = 0.0, None, []
    for chi0_bar, D in zip(chi0_bars, Ds):
        e, x, (d,) = _static_sweep_rows([chi0_bar], X, [D], eps, nocc, grid,
                                        mu, int(block), comm)
        eps_bar = eps_bar + e
        if X_bar is None:
            X_bar = x
        else:
            X_bar += x
        D_bars.append(d)
    return eps_bar, X_bar, D_bars


def _static_sweep_backward(chi0_bars, X, Ds, eps, nocc, grid, mu,
                           tile_memory_gb):
    """`_sweep_backward` for the adjoint on chi0 at ONE frequency (the static
    screening's): every slice is projbar_k = c_k pb, c_k = cosft_wt[0, k] and
    pb the symmetric part of chi0_bar, so E_k = -2 c_k D pb and
    Pibar_k = c_k (E_0 D^T) are one product each for the whole sweep, and

        D_bar = 2 (sum_k c_k Pi_k) E_0,   E_0 = -2 D pb,

    one product after the tau loop. Per tau point and row block only the
    Green's functions and their adjoints' contractions with X remain,
    O(M^2 norb) where the general sweep spends O(M^2 (norb + naux)) and an
    M naux^2 product; the same sums in another association. The row tiles
    hold `tile_memory_gb`, the caller's tile budget as `tile_rows` takes it.

    chi0_bars and Ds are lists, one entry a Coulomb factor: E_0 and D_bar are
    each factor's own, Pibar_k the sum of theirs and Pi_k the one of all.
    Returns (eps_bar, X_bar, [D_bar]).
    """
    X_o, X_v, e_o, e_v, _, occ, virt = split_branches(X, eps, nocc, mu)
    Ds = [whole_factor(D, 'D') for D in Ds]
    M = X_o.shape[0]
    rows = square_tile_rows(tile_rows(M, tile_memory_gb, 5 * M * 8))
    wt = np.asarray(grid.cosft_wt)[0]

    eps_bar = np.zeros_like(np.asarray(eps, float))
    X_bar = (np.zeros((M, X.nmo)) if is_sliced(X)
             else np.zeros_like(X))
    D_bars = [np.zeros_like(D) for D in Ds]
    E0s = []
    for D, chi0_bar in zip(Ds, chi0_bars):
        E0s.append(D @ _symmetric_part(chi0_bar))
        E0s[-1] *= -2.0
    Go = np.empty((rows, M))
    Gv = np.empty((rows, M))
    pibar = np.empty((rows, M))
    pi_sum = np.empty((rows, M))
    work = np.empty((rows, M))
    for p0 in range(0, M, rows):
        p1 = min(p0 + rows, M)
        b = p1 - p0
        np.matmul(E0s[0][p0:p1], Ds[0].T, out=pibar[:b])         # Pibar / c_k
        for E0, D in zip(E0s[1:], Ds[1:]):
            np.matmul(E0[p0:p1], D.T, out=work[:b])
            pibar[:b] += work[:b]
        pi_sum[:b] = 0.0
        for k in range(grid.ntau):
            tau, c = grid.tau_points[k], wt[k]
            w, u = np.exp(e_o * tau), np.exp(-e_v * tau)
            np.matmul(X_o[p0:p1] * w, X_o.T, out=Go[:b])
            np.matmul(X_v[p0:p1] * u, X_v.T, out=Gv[:b])
            np.multiply(Go[:b], Gv[:b], out=work[:b])            # Pi
            work[:b] *= c
            pi_sum[:b] += work[:b]
            np.multiply(pibar[:b], Gv[:b], out=work[:b])         # Go_bar / c_k
            GoX = work[:b] @ X_o
            np.multiply(pibar[:b], Go[:b], out=work[:b])         # Gv_bar / c_k
            GvX = work[:b] @ X_v
            GoX *= c
            GvX *= c
            X_bar[p0:p1, occ] += 2.0 * GoX * w
            X_bar[p0:p1, virt] += 2.0 * GvX * u
            eps_bar[occ] += tau * w * np.einsum('bi,bi->i', X_o[p0:p1], GoX)
            eps_bar[virt] -= tau * u * np.einsum('ba,ba->a', X_v[p0:p1], GvX)
        for D_bar, E0 in zip(D_bars, E0s):
            D_bar[p0:p1] += 2.0 * (pi_sum[:b] @ E0)
    return eps_bar, X_bar, D_bars


def polarizability_backward_rows(proj_bar, X, D, eps, nocc, grid, mu=None,
                                 block=None, comm=None):
    """(eps_bar, X_bar, D_bar) of `polarizability_backward` with X_bar and
    D_bar held in the grid's fixed tiles over the ranks (`GridTileRows`).

    Tile-major, the mirror of the forward's (tau, grid-row tile) split: every
    rank owns the tiles t % size of `block` points and sweeps every tau point
    for them (`_sweep_backward_rows`), so the rows are an output partition
    and no rank holds an adjoint pair whole. proj_bar is `ProjRows` (each
    slice then gathered to every rank as the sweep reaches it,
    `ProjRows.tau_slices(None)`) or a whole (ntau, naux, naux) array.

    The same bits at every rank count, ranks owning no tile included; another
    association than `polarizability_backward`'s (E and D_bar per tile).
    X: the MO collocation or `SlicedFactors` (its two branches gathered);
    D whole or `SlicedFactors` (gathered whole). block: None is
    `FIT_CHOLESKY_BLOCK`. comm: None is `current_comm()`.
    """
    comm = current_comm() if comm is None else comm
    block = FIT_CHOLESKY_BLOCK if block is None else int(block)
    if isinstance(proj_bar, ProjRows):
        slabs = proj_bar.tau_slices(None)
    else:
        slabs = ((k, proj_bar[k]) for k in range(grid.ntau))
    return _sweep_backward_rows(slabs, X, D, eps, nocc, grid, mu, block, comm)


def chi0_backward_rows(chi0_bar, X, D, eps, nocc, grid, mu=None, block=None,
                       comm=None):
    """(eps_bar, X_bar, D_bar) of `chi0_backward` with X_bar and D_bar in the
    grid's fixed tiles over the ranks, tile-major (`polarizability_backward_
    rows`): chi0_bar is whole and the same on every rank, so each rank forms
    projbar_k = cosft_wt[:, k]^T chi0_bar itself and no slice travels. A
    single frequency's adjoint (the static screening's) takes the short form
    (`_static_sweep_rows`), as `chi0_backward` does."""
    comm = current_comm() if comm is None else comm
    block = FIT_CHOLESKY_BLOCK if block is None else int(block)
    if np.shape(grid.cosft_wt)[0] == 1 and np.shape(chi0_bar)[0] == 1:
        return _of_one(_static_sweep_rows([chi0_bar[0]], X, [D], eps, nocc,
                                          grid, mu, block, comm))
    return _sweep_backward_rows(
        ((k, np.tensordot(grid.cosft_wt[:, k], chi0_bar, axes=(0, 0)))
         for k in range(grid.ntau)), X, D, eps, nocc, grid, mu, block, comm)


def _static_sweep_rows(chi0_bars, X, Ds, eps, nocc, grid, mu, block,
                       comm=None):
    """`_sweep_backward_rows` for the adjoint on chi0 at ONE frequency: with
    projbar_k = c_k pb, c_k = cosft_wt[0, k] and pb the symmetric part of
    chi0_bar, for each own tile t and each column tile q,

        E_t = -2 D[t] pb,   Pb = E_t D[q]^T,   Pi0 = sum_k c_k Go_k o Gv_k
        PiD_t += Pi0 D[q]
        x_t[occ]  += sum_k c_k ((Pb o Gv_k) X_o[q]) w_k
        x_t[virt] += sum_k c_k ((Pb o Go_k) X_v[q]) u_k

    and then D_bar[t] = -4 PiD_t pb, X_bar[t] = 2 x_t. The time points run
    inside one pair of tiles, so Pb and the two products with D are formed
    once a pair where the general sweep forms them at every time point, the
    grid streams past once instead of once a time point, and Pi0 exists for
    one (tile, tile) block at a time. eps_bar takes tau_k times each time
    point's term as it is formed. The transpose of
    `LinearResponse.space_time.static_chi0`, in tiles of `block` points.

    chi0_bars and Ds are lists, one entry a Coulomb factor on the grid: E,
    PiD and D_bar are each factor's own, Pb the sum of theirs, and Pi0 and the
    Green's functions the same for all. Returns (eps_bar, X_bar, [D_bar]).

    X and each D as `_sweep_backward_rows` takes them: all `SlicedFactors`,
    read by tiles and whole on no rank, or X whole or gathered as its two
    branches beside whole Ds. comm: None is `current_comm()`."""
    comm = current_comm() if comm is None else comm
    by_tiles = is_sliced(X) and all(is_sliced(D) or D is None for D in Ds)
    occ, virt = get_occ_virt_indices(np.asarray(eps, float), nocc)
    if by_tiles:
        tiled = grid_factor_tiles(X, [None if D is X else D for D in Ds], eps,
                                  nocc, mu, comm, block=block)
        F, e_o, e_v = tiled.tiles, tiled.e_o, tiled.e_v
        M, widths = F.npts, [d1 - d0 for d0, d1 in tiled.factors]
    else:
        viewed = isinstance(X, np.ndarray)
        X_o, X_v, e_o, e_v, _, _, _ = split_branches(X[:1] if viewed else X,
                                                     eps, nocc, mu)
        if viewed:
            X_o, X_v = _branch_views(X, occ, virt)
        Ds = [whole_factor(D, 'D') for D in Ds]
        M, widths = Ds[0].shape[0], [D.shape[1] for D in Ds]
    no, nmo = len(occ), len(np.asarray(eps))
    c = np.asarray(grid.cosft_wt)[0]
    tau = np.asarray(grid.tau_points, float)
    w = np.exp(np.multiply.outer(tau, e_o))
    u = np.exp(-np.multiply.outer(tau, e_v))
    pbs = [_symmetric_part(chi0_bar) for chi0_bar in chi0_bars]
    X_bar = GridTileRows.zeros(M, nmo, block, comm)
    D_bars = [GridTileRows.zeros(M, naux, block, comm) for naux in widths]
    eps_tile = np.zeros((len(X_bar.bounds), nmo))

    def begin(t, xo, xv, *ds):
        Es = [d @ pb for d, pb in zip(ds, pbs)]
        for E in Es:
            E *= -2.0
        return (t, xo, xv, Es, [np.zeros(E.shape) for E in Es],
                np.zeros((len(xo), nmo)))

    def step(state, q, column):
        t, xo, xv, Es, PiDs, x = state
        Xo_q, Xv_q, *D_qs = column
        Pb = Es[0] @ D_qs[0].T
        for E, D_q in zip(Es[1:], D_qs[1:]):
            Pb += E @ D_q.T
        Pi0 = np.zeros(Pb.shape)
        for k in range(len(tau)):
            Go = (xo * w[k]) @ Xo_q.T
            Gv = (xv * u[k]) @ Xv_q.T
            Pi = Go * Gv
            Pi *= c[k]
            Pi0 += Pi
            Gv *= Pb
            GoX = Gv @ Xo_q
            GoX *= c[k] * w[k]
            Go *= Pb
            GvX = Go @ Xv_q
            GvX *= c[k] * u[k]
            x[:, :no] += GoX
            x[:, no:] += GvX
            eps_tile[t, occ] += tau[k] * np.einsum('bi,bi->i', xo, GoX)
            eps_tile[t, virt] -= tau[k] * np.einsum('ba,ba->a', xv, GvX)
        for PiD, D_q in zip(PiDs, D_qs):
            PiD += Pi0 @ D_q

    def end(state):
        t, _, _, _, PiDs, x = state
        for D_bar, PiD, pb in zip(D_bars, PiDs, pbs):
            db = PiD @ pb
            db *= -4.0
            D_bar.tile(t)[...] = db
        x *= 2.0
        X_bar.tile(t)[:, occ] = x[:, :no]
        X_bar.tile(t)[:, virt] = x[:, no:]

    if by_tiles:
        def branches(rows):
            # contiguous, as the gathered branches are
            return (np.ascontiguousarray(rows[:, :no]),
                    np.ascontiguousarray(rows[:, no:nmo]),
                    *(np.ascontiguousarray(rows[:, nmo + d0:nmo + d1])
                      for d0, d1 in tiled.factors))
        F.sweep([(t, t) for t in F.mine],
                lambda t, p, rows: begin(t, *branches(rows)), step,
                lambda t, p, rows, state: end(state),
                lambda p: (F.bounds[p][1] - F.bounds[p][0]) * 8
                * (2 * nmo + 2 * sum(widths) + F.rows.shape[1]),
                passing=branches)
    else:
        for t in X_bar.mine:
            rows = slice(*X_bar.bounds[t])
            state = begin(t, X_o[rows], X_v[rows], *(D[rows] for D in Ds))
            for q, (q0, q1) in enumerate(X_bar.bounds):
                step(state, q, (X_o[q0:q1], X_v[q0:q1],
                                *(D[q0:q1] for D in Ds)))
            end(state)
    if X_bar.comm is not None:
        allgather_ranges(eps_tile, [[(t, t + 1) for t in X_bar.owned(r)]
                                    for r in range(X_bar.size)], X_bar.comm)
    eps_bar = np.zeros(nmo)
    for t in range(len(X_bar.bounds)):
        eps_bar += eps_tile[t]
    return eps_bar, X_bar, D_bars


def _sweep_backward_rows(slabs, X, D, eps, nocc, grid, mu, block, comm=None):
    """`_sweep_backward` over this rank's fixed grid tiles, for every
    (k, projbar slice k) pair `slabs` yields.

    Per tau point, for each own tile t and each column tile q in order,

        Go = (X_o[t] w) X_o[q]^T,  Gv = (X_v[t] u) X_v[q]^T,  Pi = Go o Gv
        PiD_t += Pi D[q],          Pibar = E_t D[q]^T,  E_t = -2 D[t] pb
        GoX_t += (Pibar o Gv) X_o[q],  GvX_t += (Pibar o Go) X_v[q]

    and then D_bar[t] += -4 PiD_t pb, X_bar[t] += 2 (GoX_t w | GvX_t u):
    Pi and pb are symmetric, so every write lands on the tile's own rows, and
    E and Pi exist for one (tile, tile) block at a time. D_bar reads Pi
    through PiD_t rather than through a whole E, which is the one extra
    product, 2 M naux^2 per tau. eps_bar gathers the tiles' partials and
    adds them in tile order. Every call's shape is fixed by the tiles.

    A whole X is read through column views of its two branches where they
    are contiguous ranges, so no copy of either stands beside it; slices are
    gathered as the two branches (`split_branches`), or, with D sliced as
    well, never gathered (`_sweep_backward_tiles`)."""
    if is_sliced(X) and (is_sliced(D) or D is None):
        return _sweep_backward_tiles(slabs, X, D, eps, nocc, grid, mu, block,
                                     comm)
    viewed = isinstance(X, np.ndarray)
    # on a whole X the split reads one row, for the energies and index sets
    X_o, X_v, e_o, e_v, _, occ, virt = split_branches(X[:1] if viewed else X,
                                                      eps, nocc, mu)
    if viewed:
        X_o, X_v = _branch_views(X, occ, virt)
    D = whole_factor(D, 'D')
    M, naux = D.shape
    nmo = len(np.asarray(eps))
    X_bar = GridTileRows.zeros(M, nmo, block, comm)
    D_bar = GridTileRows.zeros(M, naux, block, comm)
    tiles = X_bar.bounds
    eps_tile = np.zeros((len(tiles), nmo))
    for k, slab in slabs:
        tau = grid.tau_points[k]
        pb = 0.5 * (slab + slab.T)
        w, u = np.exp(e_o * tau), np.exp(-e_v * tau)
        for t in X_bar.mine:
            t0, t1 = tiles[t]
            Xo_t, Xv_t = X_o[t0:t1] * w, X_v[t0:t1] * u
            E = D[t0:t1] @ pb
            E *= -2.0
            PiD = np.zeros((t1 - t0, naux))
            GoX = np.zeros((t1 - t0, len(occ)))
            GvX = np.zeros((t1 - t0, len(virt)))
            for q0, q1 in tiles:
                Go = Xo_t @ X_o[q0:q1].T
                Gv = Xv_t @ X_v[q0:q1].T
                PiD += (Go * Gv) @ D[q0:q1]
                Pb = E @ D[q0:q1].T
                GoX += (Pb * Gv) @ X_o[q0:q1]
                GvX += (Pb * Go) @ X_v[q0:q1]
            db = PiD @ pb
            db *= -4.0
            D_bar.tile(t)[...] += db
            xt = X_bar.tile(t)
            xt[:, occ] += 2.0 * GoX * w
            xt[:, virt] += 2.0 * GvX * u
            eps_tile[t, occ] += tau * w * np.einsum('bi,bi->i', X_o[t0:t1], GoX)
            eps_tile[t, virt] -= tau * u * np.einsum('ba,ba->a', X_v[t0:t1],
                                                     GvX)
    if X_bar.comm is not None:
        allgather_ranges(eps_tile, [[(t, t + 1) for t in X_bar.owned(r)]
                                    for r in range(X_bar.size)], X_bar.comm)
    eps_bar = np.zeros(nmo)
    for t in range(len(tiles)):
        eps_bar += eps_tile[t]
    return eps_bar, X_bar, D_bar


def _sweep_backward_tiles(slabs, X, D, eps, nocc, grid, mu, block,
                          comm=None):
    """`_sweep_backward_rows` on `SlicedFactors` X and D (D another gauge on
    X's rows, or X's own): [X_mo | D] held in the adjoint's own tiles of
    `block` points (`grid_factor_tiles`), each column tile q streamed from
    its owner as the sweep reaches it (`GridTileRows.sweep`) and split into
    its branches once for all own tiles, so neither factor is whole on any
    rank. Each own tile takes the same products on
    the same rows in the same q order as on whole factors, and the energies
    are the same `split_branches` shift: the same bits. comm: None is
    `current_comm()`."""
    comm = current_comm() if comm is None else comm
    tiled = grid_factor_tiles(X, None if D is X else D, eps, nocc, mu, comm,
                              block=block)
    F, no, nmo, naux = tiled.tiles, tiled.nocc, tiled.nmo, tiled.naux
    occ, virt = get_occ_virt_indices(np.asarray(eps, float), nocc)
    X_bar = GridTileRows.zeros(F.npts, nmo, block, comm)
    D_bar = GridTileRows.zeros(F.npts, naux, block, comm)
    eps_tile = np.zeros((len(F.bounds), nmo))
    items = [(t, t) for t in F.mine]

    def branches(rows):
        # contiguous, as the gathered branches are: a kernel's inner loop
        # (einsum's above all) is chosen by the operands' strides
        return (np.ascontiguousarray(rows[:, :no]),
                np.ascontiguousarray(rows[:, no:nmo]),
                np.ascontiguousarray(rows[:, nmo:]))
    for k, slab in slabs:
        tau = grid.tau_points[k]
        pb = 0.5 * (slab + slab.T)
        w, u = np.exp(tiled.e_o * tau), np.exp(-tiled.e_v * tau)

        def start(t, p, rows):
            n = rows.shape[0]
            E = branches(rows)[2] @ pb
            E *= -2.0
            return (rows[:, :no] * w, rows[:, no:nmo] * u, E,
                    np.zeros((n, naux)), np.zeros((n, no)),
                    np.zeros((n, nmo - no)))

        def step(state, q, column):
            Xo_t, Xv_t, E, PiD, GoX, GvX = state
            Xo_q, Xv_q, D_q = column
            Go = Xo_t @ Xo_q.T
            Gv = Xv_t @ Xv_q.T
            PiD += (Go * Gv) @ D_q
            Pb = E @ D_q.T
            GoX += (Pb * Gv) @ Xo_q
            GvX += (Pb * Go) @ Xv_q

        def finish(t, p, rows, state):
            PiD, GoX, GvX = state[3:]
            db = PiD @ pb
            db *= -4.0
            D_bar.tile(t)[...] += db
            xt = X_bar.tile(t)
            xt[:, occ] += 2.0 * GoX * w
            xt[:, virt] += 2.0 * GvX * u
            Xo_t, Xv_t, _ = branches(rows)
            eps_tile[t, occ] += tau * w * np.einsum('bi,bi->i', Xo_t, GoX)
            eps_tile[t, virt] -= tau * u * np.einsum('ba,ba->a', Xv_t, GvX)

        F.sweep(items, start, step, finish,
                lambda p: (F.bounds[p][1] - F.bounds[p][0]) * 8
                * (2 * nmo + 2 * naux + F.rows.shape[1]), passing=branches)
    if X_bar.comm is not None:
        allgather_ranges(eps_tile, [[(t, t + 1) for t in X_bar.owned(r)]
                                    for r in range(X_bar.size)], X_bar.comm)
    eps_bar = np.zeros(nmo)
    for t in range(len(F.bounds)):
        eps_bar += eps_tile[t]
    return eps_bar, X_bar, D_bar


def self_energy_backward_tiles(tiled, Wt, tau_points, seeds, comm=None):
    """(eps_bar, X_bar, D_bar, Wt_bar) of sum_k <A_l(k), Sigma^<(tau_k)> +
    <A_g(k), Sigma^>(tau_k)>, the reverse of the one self-energy build
    (`GW.imaginary_time.self_energy_tau_points`).

    seeds(k): (A_l, A_g), symmetric (nmo, nmo). With Zt = D Wt D^T, the
    propagators G_l = X_o w X_o^T and G_g = X_v u X_v^T (w = e^{e_o tau},
    u = e^{-e_v tau}) and the seeds on the grid, P = X A X^T,

        Wt_bar  = D^T R D,  R = P_l * G_l - P_g * G_g
        D_bar   = 2 R D Wt
        X_bar   = 2 (Zt * G_l) X A_l - 2 (Zt * G_g) X A_g
        X_bar_o += 2 (Zt * P_l) X_o w,   X_bar_v -= 2 (Zt * P_g) X_v u
        eps_bar_i = tau w_i X_i^T (Zt * P_l) X_i
        eps_bar_a = tau u_a X_a^T (Zt * P_g) X_a.

    Every matrix on the grid is symmetric, so each write lands on a tile's
    own rows: a rank sweeps every tau point for its own tiles and holds the
    adjoints of the factors there (`GridTileRows`, the layout of `tiled`).
    Wt_bar is `ProjRows` over the tau points, each point's sum over the tiles
    joined over the ranks once. eps_bar is with respect to e_o and e_v, so
    the chemical potential they are measured from has the adjoint
    -sum(eps_bar)."""
    comm = current_comm() if comm is None else comm
    F, no, nmo, naux = tiled.tiles, tiled.nocc, tiled.nmo, tiled.naux
    X_bar = GridTileRows.zeros(F.npts, nmo, F.block, comm)
    D_bar = GridTileRows.zeros(F.npts, naux, F.block, comm)
    Wt_bar = Wt.zeros_like()
    eps_tile = np.zeros((len(F.bounds), nmo))
    items = [(t, t) for t in F.mine]
    for k, slab in Wt.tau_slices(None):
        tau = float(tau_points[k])
        w, u = np.exp(tiled.e_o * tau), np.exp(-tiled.e_v * tau)
        a_l, a_g = seeds(k)
        partial = np.zeros((naux, naux))

        def start(t, p, rows):
            n, x = rows.shape[0], rows[:, :nmo]
            return (rows[:, nmo:] @ slab, x[:, :no] * w, x[:, no:] * u,
                    x @ a_l, x @ a_g, np.zeros((n, nmo)), np.zeros((n, nmo)),
                    np.zeros((n, no)), np.zeros((n, nmo - no)),
                    np.zeros((n, naux)))

        def step(state, q, rows):
            DW, xo, xv, xl, xg, y_l, y_g, i_l, i_g, RD = state
            x_q, D_q = rows[:, :nmo], rows[:, nmo:]
            Zt = DW @ D_q.T
            R = np.zeros_like(Zt)
            for x_m, cols, x_a, y, inner, sign in (
                    (xo, slice(0, no), xl, y_l, i_l, 1.0),
                    (xv, slice(no, nmo), xg, y_g, i_g, -1.0)):
                G = x_m @ x_q[:, cols].T
                P = x_a @ x_q.T
                R += sign * (P * G)
                G *= Zt
                y += G @ x_q
                P *= Zt
                inner += P @ x_q[:, cols]
            RD += R @ D_q

        def finish(t, p, rows, state):
            y_l, y_g, i_l, i_g, RD = state[5:]
            x = rows[:, :nmo]
            partial[...] += rows[:, nmo:].T @ RD
            D_bar.tile(t)[...] += 2.0 * (RD @ slab)
            xt = X_bar.tile(t)
            xt += 2.0 * (y_l @ a_l)
            xt -= 2.0 * (y_g @ a_g)
            xt[:, :no] += 2.0 * i_l * w
            xt[:, no:] -= 2.0 * i_g * u
            eps_tile[t, :no] += tau * w * np.einsum('bi,bi->i', x[:, :no], i_l)
            eps_tile[t, no:] += tau * u * np.einsum('ba,ba->a', x[:, no:], i_g)

        F.sweep(items, start, step, finish,
                lambda p: (F.bounds[p][1] - F.bounds[p][0]) * 8
                * (6 * nmo + 2 * naux + F.rows.shape[1]))
        Wt_bar.rows[k] = reduce_scatter_rows(partial, Wt_bar.comm)
    if X_bar.comm is not None:
        allgather_ranges(eps_tile, [[(t, t + 1) for t in X_bar.owned(r)]
                                    for r in range(X_bar.size)], X_bar.comm)
    eps_bar = np.zeros(nmo)
    for t in range(len(F.bounds)):
        eps_bar += eps_tile[t]
    return eps_bar, X_bar, D_bar, Wt_bar


def factor_tiles(X, D, eps, nocc, block, comm=None):
    """[X_mo | D] of `SlicedFactors` X and D (another gauge on X's rows, or
    X's own) in the fixed tiles of `block` points an adjoint's `GridTileRows`
    use (`grid_factor_tiles`): what the tile kernels below read a tile's
    rows from, every row verbatim."""
    return grid_factor_tiles(X, None if D is X else D, eps, nocc,
                             comm=comm, block=block)


def _branch_views(X, occ, virt):
    """(X_o, X_v) as column views of X where each index set is a contiguous
    range, copies where it is not."""
    def view(idx):
        idx = np.asarray(idx)
        if len(idx) and np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))):
            return X[:, idx[0]:idx[0] + len(idx)]
        return np.ascontiguousarray(X[:, idx])
    return view(occ), view(virt)


def three_index_slice_backward_rows(X, D, p, Bp_bar, out, tiles=None):
    """`three_index_slice_backward` into `GridTileRows` (X_acc, D_acc), on
    this rank's tiles: every term of a row reads that row and the replicated
    Bp_bar alone, so a tile is the same bits whoever owns it. X and D whole
    (or `SlicedFactors`, gathered whole once each). tiles: `factor_tiles` of
    X and D in the accumulators' layout, read in their place, so nothing is
    gathered; the same rows, the same bits."""
    X_bar, D_bar = out
    if tiles is None:
        X, D = whole_factor(X, 'X_mo'), whole_factor(D, 'D')

        def rows_of(t):
            return X[slice(*X_bar.bounds[t])], D[slice(*X_bar.bounds[t])]
    else:
        if (tiles.tiles.block != X_bar.block
                or tiles.tiles.mine != X_bar.mine):
            raise ValueError('factor tiles of another layout than the '
                             'adjoint accumulators')
        nmo = tiles.nmo

        def rows_of(t):
            rows = tiles.tiles.tile(t)
            return (np.ascontiguousarray(rows[:, :nmo]),
                    np.ascontiguousarray(rows[:, nmo:]))
    for t in X_bar.mine:
        Xt, Dt = rows_of(t)
        xp = Xt[:, p, None]
        G = Dt @ Bp_bar
        term = xp * G
        term[:, p] += np.einsum('kq,kq->k', G, Xt)
        X_bar.tile(t)[...] += term
        D_bar.tile(t)[...] += xp * (Xt @ Bp_bar.T)
    return X_bar, D_bar


def three_index_ov_backward_tiles(tiles, eps, nocc, Cov_bar, out,
                                  numerics=None, columns=None, comm=None):
    """`three_index_ov_backward` added into `GridTileRows` (X_acc, D_acc)
    from `factor_tiles` in their layout, no factor whole on any rank.

    Every tile of the grid goes in order: its owner sends its rows
    (`GridTileRows.broadcast_tile`), each rank forms its pairs' adjoint of
    those rows (the kernel's own products, in row blocks of tile_gb) and,
    with `columns` (a rank's share of C_ov), the partials are summed over
    the ranks (`reduce_sum`) before the owner adds them. A collective.
    numerics: the row blocks' budget (`layout_tile_gb`)."""
    tile_gb = layout_tile_gb(numerics)
    X_bar, D_bar = out
    F, nmo = tiles.tiles, tiles.nmo
    if F.block != X_bar.block or F.mine != X_bar.mine:
        raise ValueError('factor tiles of another layout than the adjoint '
                         'accumulators')
    for t in range(len(F.bounds)):
        rows = F.broadcast_tile(t)
        X3, D3 = three_index_ov_backward(np.ascontiguousarray(rows[:, :nmo]),
                                         np.ascontiguousarray(rows[:, nmo:]),
                                         eps, nocc, Cov_bar, tile_gb=tile_gb,
                                         columns=columns)
        if columns is not None and comm is not None and comm.Get_size() > 1:
            reduce_sum(X3, comm)
            reduce_sum(D3, comm)
        if t in X_bar.offsets:
            X_bar.tile(t)[...] += X3
            D_bar.tile(t)[...] += D3
    return X_bar, D_bar


def fold_owned_frequencies(proj_bar, c, blk):
    """proj_bar += c^T blk for a block of this rank's frequencies, (ntau, naux,
    naux) from c (nb, ntau) and blk (nb, naux, naux), one auxiliary row at a
    time, so the temporary is (ntau, naux) per row rather than
    (ntau, naux, naux).

    A partial over the frequency partition, reduced after, so its call shape
    follows the partition and its rows are a summation order, not an output
    partition's (`ProjRows.fold` is one). A block of one frequency is one
    product per element either way; for several, the rows are the whole
    product's on a BLAS row-stable in its shape (MKL at even naux) and a
    re-association of the block's sum elsewhere."""
    for i in range(blk.shape[1]):
        proj_bar[:, i, :] += np.tensordot(c, blk[:, i, :], axes=(0, 0))


@dataclass(frozen=True)
class FoldAdjoint:
    """dE/dN and dE/dC of one folded correlation energy, (naux, naux) each.

    N is the reaction field in the dressed auxiliary gauge and C the
    counter-term matrix, both inputs to `rpa_energy_and_adjoint`. They are held
    separate here and combined by whoever chose them: the fold sets
    S_w = I - (1 - g_w) N and C = I - N out of one N, so its own N adjoint is
    `n_bar - counter_bar`, while another caller pairing a different C with the
    same N would combine them differently. `counter_bar` is None when no
    counter-term was given.
    """

    n_bar: np.ndarray
    counter_bar: np.ndarray


def rpa_energy_and_adjoint(X, D, eps, nocc, grid, mu=None, want_grad=True,
                           tile_gb=ISDF_TILE_GB, screening=None,
                           counter_term=None, comm=None):
    """E_c^dRPA and (eps_bar, X_bar, D_bar, fold_bar), one forward and one reverse sweep.

    The forward is `LinearResponse.space_time.rpa_correlation_energy_space_
    time`, which returns E_c and its tape (proj(tau) and the tau and frequency
    partitions it was built on), so the gradient differentiates the functional
    the energy routes evaluate; `screening`, `counter_term` and `comm` are
    that routine's arguments. want_grad=False is the forward alone.

    E_c = (1/2pi) sum_w W_w [ log det(1 - chi0_w) + tr chi0_w ], so
    chi0_bar_w = (W_w/2pi) [ I - (1 - chi0_w)^-1 ], naux^3 per frequency. The
    frequencies come out of proj(tau) one block at a time (a second
    ntau x naux^2 transform per block, against its naux^3 factorization);
    each block is overwritten by its adjoint and folded into projbar one
    auxiliary row at a time (`fold_owned_frequencies`), so neither an
    (ntau, naux, naux) temporary nor the whole frequency axis is held. Over
    ranks each frequency's chi0 is the serial one bitwise
    (`owned_frequency_blocks`) and only the sum into projbar re-associates.

    With a fold the frequency step is
    blk[m] = (W_w/2pi) [ C^T - S_w^T (I - S_w c_w)^-T ], the gas-phase
    expression at S = C = I. N and C are inputs, not functions of the
    factors, so their adjoints leave as `fold_bar` for the caller to route
    through vtilde and the dressed metric root (`fold_bar_to_gauge` in
    `src/gradients/rpa/solvated_energy.py`); None when neither term was given.

    comm: None is `current_comm()`, handed to the forward explicitly. An
    audited run compares the digests of the four outputs (the forward
    compares the inputs'). `SlicedFactors` are gathered whole, X_mo and D once
    each, for both sweeps.
    """
    X, D = whole_factor(X, 'X_mo'), whole_factor(D, 'D')
    n_mat, g = (None, None) if screening is None else screening
    folding = n_mat is not None or counter_term is not None
    comm = current_comm() if comm is None else comm
    if not want_grad:
        return rpa_correlation_energy_space_time(
            X, D, eps, nocc, grid, mu=mu, tile_gb=tile_gb, screening=screening,
            counter_term=counter_term, comm=comm)
    e_c, tape = rpa_correlation_energy_space_time(
        X, D, eps, nocc, grid, mu=mu, tile_gb=tile_gb, screening=screening,
        counter_term=counter_term, comm=comm, want_tape=True)
    proj_tau = tape.proj_tau
    naux = proj_tau.shape[-1]
    eye = np.eye(naux)
    proj_bar = np.zeros_like(proj_tau)
    n_bar = np.zeros((naux, naux)) if folding else None
    counter_bar = (np.zeros((naux, naux)) if counter_term is not None else None)
    for ks, blk in owned_frequency_blocks(proj_tau, grid.cosft_wt, tile_gb,
                                          tape.freq_indices):
        for m, k in enumerate(ks):
            c0 = blk[m]
            # S_w c_w, the argument of the logarithm the forward took, rebuilt
            # here rather than taped: it is one GEMM against the factorization
            # below it.
            one_minus_g = 0.0 if n_mat is None else 1.0 - g[k]
            c = c0 if n_mat is None else c0 - one_minus_g * (n_mat @ c0)
            scale = grid.omega_weights[k] / (2.0 * np.pi)
            # A = (I - S c)^-1. The default S = C = I collapses the two
            # expressions below to (I - A^T), which is the gas-phase branch.
            a_t = np.linalg.inv(eye - c).T
            if not folding:
                blk[m] = scale * (eye - a_t)
                continue
            s_t = (eye if n_mat is None else eye - one_minus_g * n_mat.T)
            c_t = eye if counter_term is None else counter_term.T
            # c0 is blk[m], the block the adjoint overwrites, so the two terms
            # that read chi0 are taken first
            n_bar += (scale * one_minus_g) * (a_t @ c0.T)
            if counter_bar is not None:
                counter_bar += scale * c0.T
            blk[m] = scale * (c_t - s_t @ a_t)
        fold_owned_frequencies(proj_bar, grid.cosft_wt[ks], blk)
    if comm is not None and comm.Get_size() > 1:
        reduce_sum(proj_bar, comm)
        if n_bar is not None:
            reduce_sum(n_bar, comm)
        if counter_bar is not None:
            reduce_sum(counter_bar, comm)
    fold_bar = None if not folding else FoldAdjoint(n_bar, counter_bar)
    eps_bar, X_bar, D_bar = polarizability_backward(
        proj_bar, X, D, eps, nocc, grid, mu=mu, tile_gb=tile_gb,
        tau_indices=tape.tau_indices)
    if comm is not None and comm.Get_size() > 1:
        for arr in (eps_bar, X_bar, D_bar):
            reduce_sum(arr, comm)
        agreement((e_c, eps_bar, X_bar, D_bar, n_bar, counter_bar), comm,
                  audit_only=True, label='rpa_energy_and_adjoint outputs')
    return e_c, eps_bar, X_bar, D_bar, fold_bar


def rpa_frequency_traces(X, D, eps, nocc, grid, mat, mu=None,
                         tile_gb=ISDF_TILE_GB):
    """Tr[mat c_w] at every imaginary frequency, (nfreq,), from the same sweep.

    With mat = N = V_d^(-1/2) vtilde V_d^(-1/2) and c_w the dressed-gauge
    projected chi0 this is Tr[vtilde P_1(iw)]: the integrand of the
    first-order-in-vtilde term of the correlation energy, i.e. the
    solute-solvent dispersion at the RPA level before any frequency damping.
    It carries no dependence on how the interaction is scaled, so one sweep
    serves a whole scan over the solvent's single-pole energy. `SlicedFactors`
    are gathered by that sweep.
    """
    proj_tau = polarizability_tau(X, D, eps, nocc, grid, mu=mu, tile_gb=tile_gb)
    naux = proj_tau.shape[-1]
    out = np.empty(grid.nfreq)
    for k0, k1 in frequency_blocks(grid.nfreq, naux, tile_gb, live=3):
        blk = np.tensordot(grid.cosft_wt[k0:k1], proj_tau, axes=(1, 0))
        out[k0:k1] = np.einsum('pq,kqp->k', mat, blk, optimize=True)
    return out


# ---------------------------------------------------------------------------
# the three-index tensor: never whole, one slice or one block at a time.
# The forward halves are `LinearResponse.space_time.three_index_slice` and
# `three_index_ov`.
# ---------------------------------------------------------------------------

def three_index_slice_backward(X, D, p, Bp_bar, tile_gb=ISDF_TILE_GB,
                               out=None):
    """(X_bar, D_bar) of sum_Pq Bp_bar[P,q] B_p[P,q]; same tiling, same cost.

    X[k,p] appears in every entry of the slice and X[k,q] in one column, so the
    bra state collects the row sum and every state its own column.
    `SlicedFactors` are gathered whole, once each.

    out: (X_acc, D_acc) to add the adjoints into and return, instead of a new
         pair. Each tile's X term, the bra's column sum included, is formed
         before it is added, so every element of the accumulator takes the
         one addition `X_acc += X_bar` gave it: the same bits (up to the sign
         of an exact zero), one whole pair fewer.
    """
    X, D = whole_factor(X, 'X_mo'), whole_factor(D, 'D')
    M, norb = X.shape
    if out is None:
        X_bar, D_bar = np.zeros_like(X), np.zeros_like(D)
    else:
        X_bar, D_bar = out
    rows = tile_rows(M, tile_gb, 2 * max(norb, D.shape[1]) * 8)
    for p0 in range(0, M, rows):
        p1 = min(p0 + rows, M)
        xp = X[p0:p1, p, None]
        G = D[p0:p1] @ Bp_bar                              # (rows, norb)
        term = xp * G
        term[:, p] += np.einsum('kq,kq->k', G, X[p0:p1])
        X_bar[p0:p1] += term
        D_bar[p0:p1] += xp * (X[p0:p1] @ Bp_bar.T)         # (rows, naux)
    return X_bar, D_bar


def three_index_ov_backward(X, D, eps, nocc, Cov_bar, tile_gb=ISDF_TILE_GB,
                            columns=None):
    """(X_bar, D_bar) of sum Cov_bar[P,(i,a)] C_ov[P,(i,a)]; same tiling.
    `SlicedFactors` are gathered whole, once each.

    columns: (c0, c1), Cov_bar holding the pairs c0 <= i*nvirt + a < c1
    alone (`three_index_ov(columns=)`): the adjoints of those pairs, a
    partial sum over a rank's share (None: every pair)."""
    X, D = whole_factor(X, 'X_mo'), whole_factor(D, 'D')
    occ, virt = get_occ_virt_indices(eps, nocc)
    M = X.shape[0]
    n_o, n_v = len(occ), len(virt)
    X_bar = np.zeros_like(X)
    D_bar = np.zeros_like(D)
    rows = tile_rows(M, tile_gb, 2 * n_o * n_v * 8)
    for p0 in range(0, M, rows):
        p1 = min(p0 + rows, M)
        Xo, Xv = X[p0:p1][:, occ], X[p0:p1][:, virt]
        if columns is None:
            G = (D[p0:p1] @ Cov_bar).reshape(p1 - p0, n_o, n_v)
        else:
            G = np.zeros((p1 - p0, n_o * n_v))
            G[:, columns[0]:columns[1]] = D[p0:p1] @ Cov_bar
            G = G.reshape(p1 - p0, n_o, n_v)
        X_bar[p0:p1, occ] += np.einsum('kia,ka->ki', G, Xv)
        X_bar[p0:p1, virt] += np.einsum('kia,ki->ka', G, Xo)
        pair = (Xo[:, :, None] * Xv[:, None, :]).reshape(p1 - p0, n_o * n_v)
        D_bar[p0:p1] += (pair @ Cov_bar.T if columns is None else
                         pair[:, columns[0]:columns[1]] @ Cov_bar.T)
    return X_bar, D_bar


# ---------------------------------------------------------------------------
# the self-energy on the imaginary axis, in the auxiliary basis. Its forward
# half (`screened_interaction_tau`) is `GW.imaginary_time`'s; only the reverse
# pass lives here.
# ---------------------------------------------------------------------------

def screened_interaction_tau_backward(Wt_bar, proj_tau, grid, Ctw,
                                      tile_gb=ISDF_TILE_GB, comm=None):
    """projbar for an adjoint Wt_bar on Wt(tau): the reverse of `screened_interaction_tau`.

    Wt(tau) = sum_w Ctw[t,w] (W_w - I) with W = [1 - chi0]^-1, so the adjoint
    of the Dyson step is chi0_bar = W Wt_bar W at each frequency and the two
    transforms turn round. W is rebuilt from proj(tau) one frequency block at
    a time rather than taped, so nothing here is (nfreq, naux, naux) either.

    comm: the frequency split of the forward, run backwards -- the naux^3
    factorization is again the per-point work and projbar is again a sum over
    frequencies, reduced once, ntau x naux^2. Each W is the serial one
    bitwise (`owned_frequency_blocks`); only that sum re-associates. None is
    `current_comm()`; an audited run compares the digests of the inputs and
    of projbar. Each block is folded into projbar one auxiliary row at a time
    (`fold_owned_frequencies`), with no (ntau, naux, naux) temporary.
    """
    naux = proj_tau.shape[-1]
    eye = np.eye(naux)
    comm = current_comm() if comm is None else comm
    rank, nranks = ((comm.Get_rank(), comm.Get_size()) if comm is not None
                    else (0, 1))
    if nranks > 1:
        agreement((Wt_bar, proj_tau, Ctw), comm, audit_only=True,
                  label='screened_interaction_tau_backward inputs')
    nu_mine = partition(grid.nfreq, rank, nranks) if nranks > 1 else None
    proj_bar = np.zeros_like(proj_tau)
    for ks, chi0_blk in owned_frequency_blocks(proj_tau, grid.cosft_wt, tile_gb,
                                               nu_mine, live=4):
        Wbar_blk = np.tensordot(Ctw[:, ks], Wt_bar, axes=(0, 0))
        for m in range(len(ks)):
            Wk = np.linalg.inv(eye - chi0_blk[m])
            chi0_blk[m] = Wk @ Wbar_blk[m] @ Wk
        fold_owned_frequencies(proj_bar, grid.cosft_wt[ks], chi0_blk)
    if nranks > 1:
        reduce_sum(proj_bar, comm)
        agreement(proj_bar, comm, audit_only=True,
                  label='screened_interaction_tau_backward outputs')
    return proj_bar
