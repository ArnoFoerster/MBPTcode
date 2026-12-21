"""Separable RI (RI-RS) of Duchemin and Blase: a THC factorization whose
construction is O(N^3).

    (mu nu | lambda sigma) ~= sum_{kk'} X_{mu k} X_{nu k} Z_{kk'} X_{lambda k'} X_{sigma k'}
    X_{mu k} = chi_mu(r_k)          plain collocation, no weight factor
    Z        = M^T V M              V = (beta|gamma), the aux Coulomb metric

The factorization form is that of any separable/ISDF scheme; what differs is
how M is obtained.

The grid an observable needs depends on its contraction
--------------------------------------------------------
The fit residual is not uniform across orbital blocks (the virtual-virtual
block is about 100x worse than occupied-occupied), and whether that matters
depends on how the observable contracts it. On benzene/cc-pVDZ with the same
factors and vv residual (1.9e-1):

    RPA   kernel never contracts the vv block              1.9 meV
    TDHF  adds only the bare-exchange vv contraction      65.0 meV

  * Trace/integral observables are safe at a looser grid. A GW self-energy
    takes G's virtual branch as a weighted sum over all virtuals, traced
    against W and integrated over tau, so vv fit errors enter sign-averaged
    and largely cancel: GW quasiparticle energies come out within 0.6 meV of
    Casida through five acenes at the published cc-pVTZ grids.
  * Pointwise kernel observables are not. A BSE exchange term takes specific
    (ij|W|ab) elements, coherently weighted by the exciton vector, with no
    cancellation: ~5 meV at cc-pVTZ and 74.6 meV at the cc-pVDZ fallback
    grid. Anything with a pointwise kernel (BSE, a dynamical kernel, an
    exciton analysis) needs the tighter grid.

Why the construction is cubic
-----------------------------
The least-squares THC route fits Z by contracting the co-density against
three-centre integrals, `einsum('ijq,gi,gj->qg')`, which is O(N^4). Duchemin
and Blase instead ask M to reproduce the RI-V fitting coefficients of a set of
test co-densities [JCP 150, 174120 (2019), eq 6]:

    argmin_M  sum_{rho, beta} ( F^RS_beta(rho) - F^V_beta(rho) )^2
    [D]_{k rho} = rho(r_k)                 test co-density sampled on the grid
    [F]_{beta rho} = F^V_beta(rho)         its RI-V fitting coefficients

which in Frobenius norm is `argmin_M ||M D - F||` with the closed-form estimator
(their eqs 8-9, with row balancing and Tikhonov regularization for stability)

    M = F Dt^T (Dt Dt^T + eps I)^-1 d ,    Dt = d D,  d = diag(1/sqrt(diag(D D^T)))

Only matrix products and one inversion: with the number of test co-densities
linear in system size, every step is O(N^3). eps = 4e-7 is their value for
double precision.

The other half of their scheme is that {r_k} is optimized once per element
offline (eq 10, over Lebedev sub-shells replicated at optimized radii) and a
molecular grid is the superposition of atomic ones, so no per-molecule grid
search happens. `optimize_atomic_radii` here does the offline part.

Reported behaviour to check against: ~3x the auxiliary basis size (320 points
per C/N/O, 180 per H at cc-pVTZ/cc-pVTZ-RI), meV agreement with RI-V, empirical
exponent 3.07, crossover with quartic RI-V at ~350 electrons.

The row-distributed fit
-----------------------
`fit_M_streaming(fit='rows')` (`fit_rows`) solves the same estimator with the
grid index cut into fixed tiles of `FIT_CHOLESKY_BLOCK` points, owned
block-cyclically, so that no rank holds an nk-indexed array whole: the Gram
tiles, the right-hand side, the solve and the collocation (streamed one tile
at a time, never whole) are the rank's own tiles, and D moves to the rank's
contiguous rows at the end, so every nk-indexed array divides by the rank
count and what stays whole on a rank is metric-sized.

A shell block's three-centre integrals are those of the pairs it keeps
(`KeptIntegrals`): replicated, one f shell over every nu and its l <= 2
copy; by rows, the largest kept block and one integral call no larger. The
screening keeps a pair by distance (1.0, 0.66, 0.12 and 0 of the pairs at
0-2, 2-4, 4-6 and beyond 6 A), so the kept count grows linearly with size.

The metric root: `aux_metric_sqrt` holds up to seven metric-sized arrays at
once on every rank (numpy's eigh copies the metric and asks 2 naux^2 of
workspace; the root is formed from two more copies), where
`RowFit.metric_root_rows` forms it on rank 0 alone in two (`metric_root`)
and streams it in slabs of `block` rows, so the D step's peak is rank 0's
metric root beside its own tiles. The root is `aux_metric_sqrt`'s to 1e-13.

What stays replicated is the metric's LU through the pass. It cannot be
cut: each block's coefficients are solved before the sum over blocks on the
rank that owns the block. Solving once after the sum (which would drop the
factor from the pass and cut its flops from 2 naux^2 per kept pair to
2 naux^2 per point) moves D by 24 to 55 of the replicated fit's own
reassociation responses, the metric's conditioning (cond 2e5-5e5 at
cc-pVDZ-RI) multiplying the accumulated sum's rounding; any factorization
solved per block stays within 2.
"""
import hashlib
import json
import os
import tempfile
import threading
import time
from collections import OrderedDict, namedtuple

import numpy as np
import scipy.linalg
from scipy.optimize import minimize, basinhopping
from pyscf import df, gto
from pyscf.dft import gen_grid

from src.Base.numerics.constants import (ISDF_DUCHEMIN_BLASE, BYTES_PER_GB,
                                         AUX_METRIC_INDEFINITE_TOL, SINGLE_DESCENT_R_MAX,
                                         AUX_METRIC_ROOT_FLOOR, FIT_CHOLESKY_BLOCK,
                                         ISDF_RADII_MIN_GAP, ISDF_RADII_RESOLVABILITY_REF,
                                         METRIC_ROOT_CACHE_BYTES, FIT_ROW_CHUNK_BYTES,
                                         FIT_TRANSPOSE_TILE, FRAME_TURNING_RATE_BAR,
                                         ISDF_DENSITY_RESIDUAL_TOL, ISDF_GRID_ACCURACY,
                                         ISDF_FITTED_DENSITY_ROWS, ISDF_GRID_N_START,
                                         ISDF_HESSIAN_MIN_GRID, ISDF_HEAVY_Z,
                                         ISDF_CORE_R_INNER_Z,
                                         ISDF_CORE_RATIO, ISDF_CORE_R_OUTER,
                                         ISDF_HEAVY_ANALOG,
                                         ISDF_ORBITAL_RESIDUAL_TOL,
                                         ISDF_REFUSED_ORBITALS_NAMED,
                                         ISDF_RADII_MATCH_TOL, ISDF_SPAN_OVERLAP_FLOOR,
                                         ISDF_TILE_GB, THREE_CENTER_BLOCK_BYTES)
from src.Base.geometry.body_frame import is_linear, normal_to, principal_axis
from src.Base.geometry.geometry import elements_of, grid_key
from src.Base.numerics.numerics import numerics_or_default
from src.Base.basis.ri_fallback import (element_auxbasis, element_basis_name,
                                        missing_row_hint, paired_auxbasis,
                                        pure_element)
from src.Base.factorization.shell_runs import shell_runs
from src.Base.utils.linear_algebra.diagonalization import (elpa_eigh,
                                                           lapack_safe_eigh,
                                                           shares_eigensolves)
from src.Base.utils.parallel.memory import fits
from src.Base.utils.parallel.mpi_grid import (agreement, allgather_ranges, broadcast,
                                              broadcast_rows, contiguous_block, current_comm,
                                              cyclic_tiles_to_blocks, distributed, lockstep,
                                              exchange_blocks, on_root_with_node_cpus, partition,
                                              reduce_max,
                                              reduce_sum)
from src.Base.utils.parallel.threads import (blas_single_threaded, openmp_threads,
                                             row_map)
from src.Base.factorization.factor_storage import is_sliced, is_tiled

#: Emphasis on the low multipoles of the test co-densities (their Sec. II E).
ANGULAR_WEIGHTS = {0: 4.0, 1: 2.0}


def fit_settings(numerics, *names):
    """The values of the fit's choices `names` -- 'l_max_second',
    'pair_tol', 'regularization' (`IsdfNumerics`) and 'block_memory_gb', the
    working set of its blocked loops (`LayoutNumerics.fit_gb`, ISDF_TILE_GB
    where None) -- read off `numerics` (None: the defaults), as a tuple in
    the order asked."""
    numerics = numerics_or_default(numerics)
    isdf, gb = numerics.isdf, numerics.layout.fit_gb
    held = {'l_max_second': int(isdf.l_max_second),
            'pair_tol': float(isdf.pair_tol),
            'regularization': float(isdf.regularization),
            'block_memory_gb': ISDF_TILE_GB if gb is None else float(gb)}
    return tuple(held[name] for name in names)


def point_tiles(n, block=FIT_CHOLESKY_BLOCK):
    """[(t0, t1)]: the points in fixed tiles of `block`, the unit every row
    fit and its adjoint work in, tile t owned by rank t % size (`row_layout`).
    A tile's arithmetic is the same calls on the same shapes whoever owns it,
    so every result is the same bits at every rank count."""
    return [(t0, min(t0 + block, n)) for t0 in range(0, n, block)]


def tile_edge(block):
    """The tile edge of a row fit: `block`, FIT_CHOLESKY_BLOCK when None; an
    edge below one point is refused."""
    block = FIT_CHOLESKY_BLOCK if block is None else int(block)
    if block < 1:
        raise ValueError(f'block={block}: a tile holds at least one point')
    return block


def row_extension(nk, block, rank, nranks):
    """(e0, e1): the whole tiles over rank `rank`'s contiguous rows
    (`contiguous_block`), the rows of the collocation a `RowFit` keeps."""
    r0, r1 = contiguous_block(nk, rank, nranks)
    if r1 <= r0:
        return r0, r0
    return (r0 // block) * block, min(-(-r1 // block) * block, nk)


def row_layout(nk, block, comm):
    """(tiles, owners, ext) of a row fit of `nk` points over the ranks of
    `comm`: the `point_tiles`, owners[r] the tiles rank r owns
    (round-robin, `partition`) and this rank's `row_extension`."""
    rank, nranks = ((0, 1) if comm is None
                    else (comm.Get_rank(), comm.Get_size()))
    tiles = point_tiles(nk, block)
    owners = [[int(t) for t in partition(len(tiles), r, nranks)]
              for r in range(nranks)]
    return tiles, owners, row_extension(nk, block, rank, nranks)


class Held(dict):
    """{array: most bytes of it this rank held at once}, every name a pass
    may hold zero until it does, so the same keys on every rank; calling it
    with (name, nbytes) records a peak."""

    def __init__(self, names=()):
        super().__init__(dict.fromkeys(names, 0))

    def __call__(self, name, nbytes):
        self[name] = max(self.get(name, 0), int(nbytes))


class RowFit:
    """This rank's share of the row-distributed fit (`fit_rows`).

    mt: {tile: rows of M^T}, every tile this rank owns (tile t is grid rows
        [t*block, (t+1)*block), owned by rank t % size), the balanced solve
        back-scaled, (rows, naux).
    X:  the AO collocation on the tiles that overlap this rank's
        `contiguous_block` of the grid, rows [ext[0], ext[1]).
    held: {array: most bytes of it this rank held at once during the fit},
        read off the arrays.
    kept: the pair columns F D^T kept, a mask over mu * n2 + (position of nu
        among the l <= l_max_second functions), the same on every rank.

    Nothing in it is whole. The factor rows are read from it in the same
    fixed tiles the fit ran in, so they are bitwise the one-rank rows at
    every rank count.
    """

    def __init__(self, npts, block, comm, mt, X, ext, held, kept=None):
        self.npts, self.block, self.comm = int(npts), int(block), comm
        size = 1 if comm is None else comm.Get_size()
        rank = 0 if comm is None else comm.Get_rank()
        self.rows = contiguous_block(self.npts, rank, size)
        self.mt, self.X, self.ext, self.held = mt, X, tuple(ext), held
        self.kept = kept

    def ao_rows(self):
        """X_ao[k, mu] = chi_mu(r_k) on this rank's rows, verbatim."""
        (r0, r1), e0 = self.rows, self.ext[0]
        return np.ascontiguousarray(self.X[r0 - e0:r1 - e0])

    def mo_rows(self, mo_coeff):
        """X_mo = X_ao C on this rank's rows: one GEMM per whole tile, so a
        row's bits do not depend on where the rank's block starts."""
        (r0, r1), (e0, e1) = self.rows, self.ext
        out = np.empty((r1 - r0, mo_coeff.shape[1]))
        for t0 in range(e0, e1, self.block):
            t1 = min(t0 + self.block, self.npts)
            lo, hi = max(t0, r0), min(t1, r1)
            out[lo - r0:hi - r0] = (self.X[t0 - e0:t1 - e0]
                                    @ mo_coeff)[lo - t0:hi - t0]
        return out

    def metric_rows(self, metric):
        """D = M^T metric on this rank's rows, `metric` whole on every rank:
        one GEMM per owned tile, the tiles then moved to the contiguous
        layout verbatim."""
        return self._contiguous({t: mt @ metric for t, mt in self.mt.items()},
                                metric.shape[1])

    def metric_root_rows(self, auxmol, environment=None, eigensystems=None,
                         numerics=None):
        """D = M^T (V + vtilde)^1/2 on this rank's rows, the root on rank 0
        alone: formed there by `metric_root` and streamed to every rank one
        slab of `block` auxiliary rows at a time, one GEMM per owned tile and
        slab, so no other rank holds more of it than a slab and a tile's bits
        do not depend on who owns it. eigensystems: a `MetricEigensystems`
        that keeps the root and its eigensystem on rank 0 for the adjoint of
        this fit (`metric_root`), None to keep nothing. Where the ranks share
        eigensolves (`shares_eigensolves`) the root's decomposition is one
        they solve together (numerics.layout.shared_eigensolve_min, None:
        its default); the root is still rank 0's alone."""
        comm = self.comm
        naux = auxmol.nao_nr()
        root, failure = None, None
        self.held['metric_root'] = 0
        shared = shares_eigensolves(comm)
        if shared or comm is None or comm.Get_rank() == 0:
            try:
                root, self.held['metric_root'] = metric_root(
                    auxmol, environment, eigensystems,
                    comm if shared else None, numerics)
            except (RuntimeError, np.linalg.LinAlgError) as err:
                failure = str(err)
        failure = broadcast(failure, comm)   # every rank raises, none waits
        if failure is not None:
            raise RuntimeError(failure)
        tiles = {t: np.empty((len(mt), naux)) for t, mt in self.mt.items()}
        for c0 in range(0, naux, self.block):
            c1 = min(c0 + self.block, naux)
            slab = root_slab(root, slice(c0, c1), slice(0, naux), comm)
            self.held['metric_slab'] = max(self.held.get('metric_slab', 0),
                                           int(slab.nbytes))
            for t, mt in self.mt.items():
                tiles[t][:, c0:c1] = mt @ slab.T     # rows of B B^T: columns
        del root
        return self._contiguous(tiles, naux)

    def _contiguous(self, tiles, ncol):
        """D's owned tiles moved to this rank's contiguous rows verbatim,
        both sizes recorded in `held`."""
        self.held['D_tiles'] = sum(int(a.nbytes) for a in tiles.values())
        out = cyclic_tiles_to_blocks(tiles, self.npts, self.block, ncol,
                                     self.comm)
        self.held['D_rows'] = int(out.nbytes)
        return out


class FitTiles:
    """This rank's M^T tiles of a row fit one stage already made, read-only,
    with what they are the fit of: the molecule and auxiliary basis (their
    integral content), the points, the tile edge, the estimator's settings
    and the rank layout they were fitted over, and that fit's memory record.

    `fit_rows(tiles=)` reads them in place of fitting where they are the fit
    it was asked for (`row_fit`): a row fit is a function of these inputs
    and of the pair columns it kept (`kept`), and its tiles are the same bits
    at every rank count, so the rows are the ones a second fit would make.
    The distributed ISDF-K SCF hands its own out
    (`DistributedISDFJK.fit_tiles`), and the gradient chain and the energy
    route's factor stage read the SCF's fit instead of repeating it.
    `test_set` names the fit the tiles are (`IsdfNumerics.test_set`): the
    AO-product row fit (`ao_product_fit.ao_product_fit_rows`) hands tiles
    out the same way, and neither fit reads the other's.
    """

    def __init__(self, mol, auxmol, coords, block, mt, comm, held, settings,
                 kept=None, test_set=ISDF_DUCHEMIN_BLASE):
        self.test_set = str(test_set)
        self.keys = (content_key(mol), content_key(auxmol))
        self.kept = None if kept is None else _read_only(kept)
        self.coords = _read_only(coords)
        self.block = int(block)
        self.mt = {int(t): _read_only(a) for t, a in mt.items()}
        self.ranks = ((1, 0) if comm is None
                      else (comm.Get_size(), comm.Get_rank()))
        self.held = dict(held)
        # (l_max_second, pair_tol, regularization, block_memory_gb) of the
        # fit (`fit_settings`)
        l_max_second, pair_tol, regularization, block_memory_gb = settings
        self.settings = (int(l_max_second), float(pair_tol),
                         float(regularization), float(block_memory_gb))

    def row_fit(self, mol, auxmol, coords, block, comm, settings,
                layout=None, test_set=ISDF_DUCHEMIN_BLASE):
        """The `RowFit` `fit_rows` would return for this call, read from
        these tiles, or None where the call asks for another fit: another
        test set, molecule, basis, point, tile edge, setting or rank layout,
        or a frozen pair `layout` other than the columns these tiles kept.

        The collocation over this rank's contiguous rows is evaluated tile
        by tile, the calls the fit's own Gram pass makes for it, and the
        memory record is the fit's with `reused_MT_tiles`, the bytes read here.
        """
        ranks = (1, 0) if comm is None else (comm.Get_size(), comm.Get_rank())
        l_max, tol, reg, gb = settings
        if (str(test_set) != self.test_set or ranks != self.ranks
                or int(block) != self.block
                or (int(l_max), float(tol), float(reg), float(gb))
                != self.settings
                or (content_key(mol), content_key(auxmol)) != self.keys
                or not np.array_equal(coords, self.coords)):
            return None
        if layout is not None:
            second, w = second_factor_columns(mol, int(l_max))
            if self.kept is None or not np.array_equal(
                    frozen_columns(layout, second, w, mol.nao_nr()),
                    self.kept):
                return None
        nk = len(coords)
        e0, e1 = row_extension(nk, block, ranks[1], ranks[0])
        X_ext = np.empty((e1 - e0, mol.nao_nr()))
        for k0 in range(e0, e1, block):
            k1 = min(k0 + block, nk)
            X_ext[k0 - e0:k1 - e0] = tile_collocation(mol, coords[k0:k1])
        held = dict(self.held, X_ext=int(X_ext.nbytes),
                    reused_MT_tiles=total_bytes(self.mt.values()))
        return RowFit(nk, block, comm, dict(self.mt), X_ext, (e0, e1), held,
                      kept=self.kept)


class UnrepresentedOrbitals(RuntimeError):
    """Orbital densities the separable-RI factors miss beyond the refusal
    bound (`refuse_unrepresented_orbitals`): `orbitals` the indices of the
    refused ones, worst first, and `residuals` the relative residual of every
    orbital measured."""

    def __init__(self, message, orbitals, residuals):
        super().__init__(message)
        self.orbitals, self.residuals = orbitals, residuals


class KeptIntegrals:
    """(mu nu|P) of a shell block's kept pairs alone, for the row fit's pass,
    or with `intor` and `comp` their derivative integrals, for its adjoint;
    `block` is a whole block, for the replicated fit's pass.

    Only the nu shells holding a kept pair are evaluated, in runs of
    consecutive shells cut so that no call holds more pairs than the block
    keeps: the block's integrals never exceed twice its kept pairs, where the
    whole block over every nu shell and its l <= 2 copy holds (nao + n2) naux
    per mu. The concatenated basis, its AO offsets and libcint's optimizer
    are built once for the pass, since `aux_e2` rebuilds all three per call
    and a block makes one call per run. The optimizer is the one a
    whole-block call builds (`getints3c` over bas[:max(i1, j1)], every
    orbital shell): its per-pair data exist only below a primitive count and
    libcint evaluates a triplet another way without them, so a call over
    fewer nu shells building its own could change what a triplet computes.
    With it every kept value is the bits the whole-block call gives it.
    """

    def __init__(self, mol, auxmol, intor='int3c2e', comp=1):
        self.intor = mol._add_suffix(intor)
        self.comp = int(comp)
        self.atm, self.bas, self.env = gto.mole.conc_env(
            mol._atm, mol._bas, mol._env,
            auxmol._atm, auxmol._bas, auxmol._env)
        self.ao_loc = gto.moleintor.make_loc(self.bas, self.intor)
        self.cintopt = gto.moleintor.make_cintopt(
            self.atm, self.bas[:mol.nbas], self.env, self.intor)
        self.aux = (mol.nbas, mol.nbas + auxmol.nbas)
        self.naux = auxmol.nao_nr()
        self.shell_of = np.repeat(np.arange(mol.nbas),
                                  np.diff(self.ao_loc[:mol.nbas + 1]))

    def __call__(self, shells, mu, nu):
        """((len(mu), naux) C order, or (comp, len(mu), naux) for a
        derivative integral of `comp` components; bytes of the largest call).

        shells: the block's (sh0, sh1); mu, nu: its kept pairs' AO indices
        in the block's column order, mu in the block, nu in the l <= 2 set.
        """
        sh0, sh1 = shells
        ao_loc = self.ao_loc
        nu_shell = self.shell_of[nu]
        # nu AOs one call may carry: its pairs never outnumber the kept ones
        cap = max(len(mu) // int(ao_loc[sh1] - ao_loc[sh0]), 1)
        runs, j0 = [], None
        for j in np.unique(nu_shell):
            if j0 is None:
                j0 = j1 = j
            elif j != j1 + 1 or ao_loc[j + 1] - ao_loc[j0] > cap:
                runs.append((j0, j1 + 1))
                j0 = j1 = j
            else:
                j1 = j
        runs.append((j0, j1 + 1))
        comp = self.comp
        out = np.empty(((len(mu), self.naux) if comp == 1
                        else (comp, len(mu), self.naux)))
        mu_local = mu - ao_loc[sh0]
        call = 0
        for j0, j1 in runs:
            with blas_single_threaded():             # libcint's OpenMP only
                e3c = gto.moleintor.getints3c(
                    self.intor, self.atm, self.bas, self.env,
                    (sh0, sh1, j0, j1) + self.aux, comp=comp, aosym='s1',
                    ao_loc=ao_loc, cintopt=self.cintopt)  # ([x,] mu, nu, P)
            call = max(call, int(e3c.nbytes))
            rows = np.flatnonzero((nu_shell >= j0) & (nu_shell < j1))
            for i in np.unique(mu_local[rows]):      # one mu's run at a time
                r = rows[mu_local[rows] == i]
                if comp == 1:
                    out[r] = e3c[i, nu[r] - ao_loc[j0]]
                else:
                    out[:, r] = e3c[:, i, nu[r] - ao_loc[j0]]
            del e3c
        return out, call

    def block(self, shells):
        """(mu nu|P) of a shell block over every nu shell, (a, nao, naux) F
        order: the bits `aux_e2` gives, from the environment built once
        rather than once per call."""
        with blas_single_threaded():                 # libcint's OpenMP only
            return gto.moleintor.getints3c(
                self.intor, self.atm, self.bas, self.env,
                tuple(shells) + (0, self.aux[0]) + self.aux, comp=self.comp,
                aosym='s1', ao_loc=self.ao_loc, cintopt=self.cintopt)


def auxmol_key(auxmol):
    """A hashable identity for an auxiliary basis, for caching on its content.

    Never `id(auxmol)`: python may reuse a collected object's id, and a cache
    keyed that way would hand back another basis's result.
    """
    return (auxmol.nbas, auxmol.nao,
            auxmol._bas.tobytes(), auxmol._env.tobytes())


def content_key(mol):
    """A molecule's geometry and basis by content: its atoms, shells and the
    environment they point into, without pyscf's global slots (the rinv
    origin and range-separation omega a context sets and restores)."""
    return (mol._atm.tobytes(), mol._bas.tobytes(),
            mol._env[gto.mole.PTR_ENV_START:].tobytes())


def _read_only(a):
    """A view of `a` that refuses writes."""
    view = np.asarray(a).view()
    view.flags.writeable = False
    return view


def lebedev_subshells():
    """A1, A2, A3, B1 as unit vectors, from the nesting L3 = A1,
    L5 = A1+A2, L7 = A1+A2+A3, L11 = A1+A2+A3+B1 (their Sec. II D).

    Verified against pyscf's tables: 6, 14, 26, 50 points, so the shells hold
    6, 8, 12 and 24 directions.
    """
    grids = {}
    for order in (3, 5, 7, 11):
        g = gen_grid.MakeAngularGrid(gen_grid.LEBEDEV_ORDER[order])
        grids[order] = g[:, :3]

    def _new(bigger, smaller):
        keep = [i for i, p in enumerate(bigger)
                if not np.any(np.all(np.abs(smaller - p) < 1e-10, axis=1))]
        return bigger[keep]

    a1 = grids[3]
    a2 = _new(grids[5], a1)
    a3 = _new(grids[7], grids[5])
    b1 = _new(grids[11], grids[7])
    return {'A1': a1, 'A2': a2, 'A3': a3, 'B1': b1}


_SHELLS = None


def subshells():
    """`lebedev_subshells`, built once: fixed direction tables, no reason to rebuild."""
    global _SHELLS
    if _SHELLS is None:
        _SHELLS = lebedev_subshells()
    return _SHELLS


def atomic_points(radii, centre=(0.0, 0.0, 0.0), origin=False):
    """Grid for one atom: each Lebedev sub-shell replicated at its own radii.

    radii : {'A1': [r, ...], 'A2': [...], 'A3': [...], 'B1': [...]}
    origin : include the nucleus itself as a point. Their published tables
        (SI Tables S8-S11) all start with a bare `0.0 0.0 0.0` entry, so the
        nuclear cusp gets its own sample; leaving it out costs accuracy where
        the co-densities are largest.

    The shell sizes and the radii are the only optimization variables, as in
    their Sec. II D.
    """
    global _SHELLS
    if _SHELLS is None:
        _SHELLS = lebedev_subshells()
    out = [np.zeros((1, 3))] if origin else []
    for name, rs in radii.items():
        for r in np.atleast_1d(rs):
            out.append(_SHELLS[name] * float(r))
    return np.vstack(out) + np.asarray(centre) if out else np.zeros((0, 3))


PUBLISHED_COUNTS = {'H': (5, 5, 4, 2), 'C': (9, 9, 7, 4),
                    'N': (9, 8, 8, 4), 'O': (9, 9, 7, 4)}


def published_grids():
    """The optimized atomic grids of Duchemin & Blase, JCP 150, 174120 (2019),
    supporting information Tables S8-S11.

    Optimized for **cc-pVTZ / cc-pVTZ-RI**; H, C, N, O only. Sizes 167 (H),
    307 (C), 311 (N), 307 (O), matching the paper's quoted "320 points for each
    C, N and O atom and 180 points for the H atom".

    These are literature values: they carry no exchange-probe score and
    nothing here ranks them. They live in the one radii table as ordinary
    rows, at the counts in `PUBLISHED_COUNTS` and with `origin` set, and read
    back through `atomic_grid` like any other row. Their counts appear nowhere
    else in the table, so they are reached only by asking for them, never as a
    default.

    Returns {element: (radii dict, include_origin)}.

    Read by the tests alone: the published grids are the oracle the radii
    optimizer is gated against.
    """
    out = {}
    for el, counts in PUBLISHED_COUNTS.items():
        out[el] = atomic_grid(el, 'cc-pvtz', 'cc-pvtz-ri',
                              dict(zip(SHELL_ORDER, counts)))
    return out


def ao_l_labels(mol):
    """Angular momentum of every AO, for the s/p emphasis weights."""
    l = []
    for ib in range(mol.nbas):
        li = mol.bas_angular(ib)
        ndeg = 2 * li + 1
        l += [li] * (ndeg * mol.bas_nctr(ib))
    return np.array(l)


def second_factor_columns(mol, l_max):
    """(second, w): the AOs of angular momentum up to `l_max` (the fit's
    l_max_second) that form the test set's second factor, and their angular
    weights."""
    l_ao = ao_l_labels(mol)
    second = np.where(l_ao <= l_max)[0]
    return second, np.array([ANGULAR_WEIGHTS.get(l_ao[j], 1.0) for j in second])


def ao_shells(mol):
    """(nao,) the shell index of every AO."""
    return np.repeat(np.arange(mol.nbas), np.diff(mol.ao_loc_nr()))


def shell_pair_peaks(mol, X, second, w):
    """(peaks, norms): of the points whose AO values are the rows of `X`,
    peaks[I, J] = max_k n_I(r_k) n_J(r_k) w_J for every shell I and every
    shell J of the second factor (`second`, its weights `w`, `shell_pair_mask`
    for the order), and norms[I] = max_k n_I(r_k), where n_I(r) is the norm
    of shell I's components at r, sqrt(sum_m chi_m(r)^2): the same for any
    orientation of the shell, so a function of the geometry alone where the
    points turn with the molecule. A maximum: exact over tiles of points,
    in any order (`reduce_max`)."""
    X = np.asarray(X)
    if not len(X):
        nsec = len(np.unique(ao_shells(mol)[second]))
        return np.zeros((mol.nbas, nsec)), np.zeros(mol.nbas)
    loc = mol.ao_loc_nr()
    sec_sh, first = np.unique(ao_shells(mol)[second], return_index=True)
    w_sec = np.asarray(w)[first]
    peaks = np.zeros((mol.nbas, len(sec_sh)))
    norms = np.zeros(mol.nbas)
    step = _chunk_rows(mol.nbas * len(sec_sh))
    for c0 in range(0, len(X), step):
        sq = X[c0:c0 + step] ** 2
        n = np.sqrt(np.add.reduceat(sq, loc[:-1], axis=1))       # (k, nbas)
        np.maximum(norms, n.max(axis=0), out=norms)
        prod = n[:, :, None] * (n[:, sec_sh] * w_sec)[:, None, :]
        np.maximum(peaks, prod.max(axis=0), out=peaks)
    return peaks, norms


def shell_pair_mask(mol, peaks, norms, second, w, numerics=None):
    """(nao * n2,) bool, pair rho = (mu, j) at mu * n2 + j: every component
    pair of a shell pair (I, J) kept where peaks[I, J] (`shell_pair_peaks`)
    exceeds pair_tol (`fit_settings` of `numerics`) x the reference
    max_I norms[I] x max_J w_J norms[J].
    A whole shell pair is kept or dropped, and on norms, so a rotation of the
    molecule, which mixes a shell's components, keeps the same pairs; an s-s
    pair is the per-AO test it replaces."""
    pair_tol, = fit_settings(numerics, 'pair_tol')
    sh = ao_shells(mol)
    sec_sh, first = np.unique(sh[second], return_index=True)
    w_sec = np.asarray(w)[first]
    ref = float(norms.max() * (w_sec * norms[sec_sh]).max())
    keep = peaks > pair_tol * ref
    col = np.searchsorted(sec_sh, sh[second])
    return np.ascontiguousarray(keep[sh][:, col]).ravel()


def shell_pair_screen(mol, X, second, w, numerics=None, comm=None):
    """`shell_pair_mask` of the points whose AO values are `X` (this rank's
    rows; the peaks max-reduced over `comm`, so the mask is the same at every
    rank count and block size)."""
    peaks, norms = shell_pair_peaks(mol, X, second, w)
    if comm is not None:
        reduce_max(peaks, comm)
        reduce_max(norms, comm)
    return shell_pair_mask(mol, peaks, norms, second, w, numerics)


def ao_blocks(mol, nk, n2, naux, block_memory_gb):
    """Shell ranges (sh0, sh1) the first AO index is cut into, ascending in mu.

    One block of mu costs nk*|mu|*n2 for the co-density plus |mu|*nao*naux for
    its three-centre integrals, and `block_memory_gb` caps that working set.
    Ascending mu is what keeps the columns of D and F aligned with the test-set
    order, so the blocks are a partition of the pair index and nothing else.

    Cost per block grows with the block's AO count, and a shell's AO count is
    2l+1 times its contraction depth, so the blocks of one molecule are ragged
    by up to the s-to-f ratio.
    """
    per_mu = (nk * n2 + mol.nao_nr() * naux) * 8
    max_mu = fits(block_memory_gb, per_mu)
    ao_loc = mol.ao_loc_nr()
    blocks, sh0 = [], 0
    for sh in range(1, mol.nbas + 1):
        if ao_loc[sh] - ao_loc[sh0] >= max_mu or sh == mol.nbas:
            blocks.append((sh0, sh))
            sh0 = sh
        if sh0 >= mol.nbas:
            break
    return blocks


def build_D_F(mol, auxmol, coords, numerics=None):
    """The two matrices of their eq 7.

    D[k, rho] : test co-density rho evaluated at r_k
    F[beta, rho] : its RI-V fitting coefficients, sum_gamma [V^-1]_{beta gamma} (gamma|rho)

    Test set {rho} = ({alpha} x {alpha'}_{l<=2}) U {beta} (their eq 11), with the
    s/p emphasis applied to the second AO index.

    Pair screening is what makes the scheme cubic. Duchemin & Blase: "due
    to the localization properties of the atomic orbitals, the number of atomic
    orbital products scales linearly with system size". Delesma et al. implement
    it as "only include pairs ij where the atomic orbitals have a significant
    overlap". The screen is on the pair density the grid actually samples,
    taken a whole shell pair at a time on the norms of its components
    (`shell_pair_mask`), so a rotation of the molecule keeps the same pairs.

    Blocked over the first AO index, because the unscreened intermediates do
    not fit: D_ao is n_k x n_ao x n_second and the three-centre array
    naux x n_ao x n_second. Only one block of each exists at a time, and the
    screen, taken once over the whole grid, is read per block so the
    surviving columns are all that accumulate. Column order is preserved (blocks in ascending mu), so D and F
    stay aligned.

    The fit's choices are `numerics`' (`fit_settings`: l_max_second,
    pair_tol; None for the defaults). Its working set `block_memory_gb`
    (`LayoutNumerics.fit_gb`) caps the per-block working set and is both a
    memory and a speed knob. The total integral work does not depend on how the index is
    cut, but the number of `aux_e2` calls does, and each call rebuilds a
    shell-pair list over mol.nbas x auxmol.nbas: invisible on a small molecule,
    dominant on a large one, where a small budget means thousands of calls.
    It does not change the answer: M agrees to 3e-9 relative between a single
    block and 2-AO blocks at pair_tol=1e-10. Lower it when peak memory is the
    constraint.
    """
    l_max_second, pair_tol, block_memory_gb = fit_settings(
        numerics, 'l_max_second', 'pair_tol', 'block_memory_gb')
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    nk = len(coords)
    ao = ao_values(mol, coords)                  # (nk, nao)
    aux_on_grid = ao_values(auxmol, coords)      # (nk, naux)

    second, w = second_factor_columns(mol, l_max_second)
    n2 = len(second)

    V = auxmol.intor('int2c2e', aosym='s1')
    lu = scipy.linalg.lu_factor(V)
    # whole shell pairs, on component norms (`shell_pair_mask`)
    screen = shell_pair_screen(mol, ao, second, w, numerics)

    ao_loc = mol.ao_loc_nr()
    blocks = ao_blocks(mol, nk, n2, naux, block_memory_gb)

    D_parts, F_parts = [], []
    for sh0, sh1 in blocks:
        a0, a1 = ao_loc[sh0], ao_loc[sh1]
        D_blk = (ao[:, a0:a1, None] * ao[:, None, second]).reshape(nk, -1)
        D_blk *= np.tile(w, a1 - a0)[None, :]
        # Column maxima without materializing |D_blk|: two reductions over the
        # existing array allocate nothing, where np.abs would make two
        # n_k x n_rho temporaries.
        keep = screen[a0 * n2:a1 * n2]
        if not keep.any():
            continue
        with blas_single_threaded():                     # libcint's OpenMP only
            e3c = df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1',
                                   shls_slice=(sh0, sh1, 0, mol.nbas,
                                               0, auxmol.nbas))
        e3c = e3c.reshape(a1 - a0, nao, naux)[:, second, :].reshape(-1, naux)
        F_blk = scipy.linalg.lu_solve(lu, e3c[keep].T)
        F_blk *= np.tile(w, a1 - a0)[keep][None, :]
        D_parts.append(D_blk[:, keep])
        F_parts.append(F_blk)
        del D_blk, e3c, F_blk

    # auxiliary-function block: F^V_beta(gamma) = delta, since (V^-1 V) = I
    D = np.hstack(D_parts + [aux_on_grid])
    F = np.hstack(F_parts + [np.eye(naux)])
    return D, F


def fit_M_streaming(mol, auxmol, coords, numerics=None,
                    progress=False, comm=None, timings=None,
                    fit='replicated', block=None, layout=None, tiles=None):
    """M without ever holding D or F.

    `build_D_F` + `fit_M` is the readable form and stays the reference, but it
    materializes D as n_k x n_rho, which even screened and blocked is the
    largest array in the whole method.

    It is also unnecessary. Everything fit_M does contracts over rho:

        S  = D D^T        (n_k x n_k)
        FD = F D^T        (n_aux x n_k)
        row norms of D are diag(S), so the balancing comes free

    and both are sums over blocks of rho. So the blocks can be accumulated and
    discarded, leaving a peak of one block plus S and FD.

    Returns M identical to fit_M(*build_D_F(...)) up to floating-point summation
    order.

    comm distributes the three-centre pass over ranks: the blocks of the mu
    index are independent (one `aux_e2` call, one LU solve, one contraction
    into F D^T), so a rank accumulates its own blocks and the pass ends in one
    all-reduce of F D^T, (naux, nk). Everything else (the Gram matrix, the
    Cholesky solve) is replicated, so every rank returns the same M and no
    caller has to know whether a comm was passed. None is `current_comm()`.
    The points are a `lockstep` of rank 0's at entry, in place: a caller that
    placed them itself (an `eigh` for the atomic frames, a run-time radius
    search) may hold other last bits on another rank, and the stripes of two
    grids do not add. An audited run compares the digest of M on the way out
    (`mpi_grid.agreement`), which says whether the replicated Cholesky tail
    repeated bitwise across the ranks.

    The accumulator is replicated, not distributed: every rank holds the full
    (naux, nk) array. That is the price of one reduction instead of a
    redistribution, and it is what makes the pass the only part worth
    splitting.

    The distributed answer is not bitwise the serial one: rank-ordered partial
    sums reorder the additions of a sum whose terms are the same. That is
    3e-16 relative on the accumulator, pure rounding; the Cholesky solve then
    amplifies it by the conditioning of the balanced Gram matrix, which
    tests/test_isdf_fit_ranks.py measures and bounds.

    fit='rows' returns a `RowFit` instead of M: the same estimator with no
    nk-indexed array whole on any rank and every step in fixed tiles of
    `block` points (`FIT_CHOLESKY_BLOCK` when None), so that its rows are
    bitwise identical at every rank count (see `fit_rows`). The default,
    'replicated', is the path described here; `block` and `tiles` (a
    `FitTiles` of this fit, read instead of fitting) are read only by
    'rows'.

    layout: a frozen `fit_test_set_layout` (mu, nu, weight), the pair columns
    F D^T keeps, in place of the screen at these points, read by both
    realizations: a walk keeps the reference geometry's pairs, where
    screening again at every geometry steps the surface when a pair crosses
    `pair_tol`. The geometry's own layout gives the screened fit's bits.
    The Gram matrix runs over every product pair either way.

    timings: dict, filled at phase boundaries, never read; the clock reads
    touch no bit of M. `fit_collocation` covers the one-time, replicated setup
    before the Gram matrix and the three-centre pass: the AO and auxiliary
    collocation, the test-set index/weight selection, the auxiliary Coulomb
    metric's LU factorization and the screening threshold. `fit_integrals` is
    the three-centre pass this rank walked, and `fit_blocks`/
    `fit_blocks_total` the blocks this rank walked and the blocks there are.
    `fit_integrals_reduce` is the one collective that closes the pass: the
    (naux, nk) reduction, the replicated auxiliary-block addition and the
    scalar reduction of the screening tally. `fit_gram` is the Gram matrix
    plus its balancing (row-normalize, regularize), both O(n_k^2) passes over
    the same array. `fit_cholesky` is `FD *= d` and the one LAPACK `posv`
    call, which factors and solves together, so `fit_solve` is always 0.0
    here; the key is kept so the set of keys does not depend on how the solve
    is realized.
    """
    l_max_second, pair_tol, regularization, block_memory_gb = fit_settings(
        numerics, 'l_max_second', 'pair_tol', 'regularization',
        'block_memory_gb')
    if fit not in ('replicated', 'rows'):
        raise ValueError(f"fit={fit!r}: 'replicated' or 'rows'")
    if fit == 'rows':
        return fit_rows(mol, auxmol, coords, numerics=numerics,
                        progress=progress, comm=comm, timings=timings,
                        block=block,
                        layout=layout, tiles=tiles)
    comm = current_comm() if comm is None else comm
    rank, nranks = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    if nranks > 1:
        coords = lockstep(coords, comm)
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    nk = len(coords)
    _t = time.time()
    ao = ao_values(mol, coords)
    aux_on_grid = ao_values(auxmol, coords)

    second, w = second_factor_columns(mol, l_max_second)
    n2 = len(second)
    frozen = None if layout is None else frozen_columns(layout, second, w,
                                                          nao)

    def _say(msg):
        # The factorization can run for hours; without progress lines a run
        # inside it looks hung.
        if progress and rank == 0:
            print(f'[isdf {time.strftime("%H:%M:%S")}] {msg}', flush=True)

    _say(f'fit start: nk={nk} nao={nao} naux={naux} n2={n2} '
         f'block_memory_gb={block_memory_gb} pair_tol={pair_tol:.0e} '
         f'l_max_second={l_max_second} regularization={regularization:.0e}')

    V = auxmol.intor('int2c2e', aosym='s1')
    lu = scipy.linalg.lu_factor(V)
    if timings is not None:
        timings['fit_collocation'] = time.time() - _t

    # S = D D^T without forming D. The test-pair index is a product basis,
    # rho = (mu, j), and the angular weight depends only on the second index, so
    #
    #   S[k,l] = sum_mu sum_j w_j^2 chi_mu(r_k) chi_j(r_k) chi_mu(r_l) chi_j(r_l)
    #          = [sum_mu chi_mu(r_k) chi_mu(r_l)] * [sum_j w_j^2 chi_j(r_k) chi_j(r_l)]
    #          = (A A^T) .* (B B^T)                            elementwise
    #
    # Two GEMMs costing n_k^2 (n_ao + n_2) in place of one costing n_k^2 n_rho
    # with n_rho = n_ao n_2, a factor n_ao n_2 / (n_ao + n_2), about n_ao/2.
    # S runs over every product pair and FD over the screened ones: a screened
    # pair keeps its row of the Gram matrix and is fitted to a zero right-hand
    # side. That is the estimator, the one `fit_rows` and the gradient chain
    # realize too; screening the Gram as well is another least-squares problem
    # (2.0e-4 of D away on ethylene/cc-pVDZ, 72 of 2304 pairs screened).
    #
    # Only the lower block triangle is built (S is a Gram matrix), and its
    # transpose balanced into the upper one, halving what is left.
    # Row-blocked, so neither GEMM buffer ever reaches n_k x n_k.
    _t = time.time()
    A = np.ascontiguousarray(ao)
    B = np.ascontiguousarray(ao[:, second] * w[None, :])
    S = np.zeros((nk, nk))
    FD = np.zeros((naux, nk))
    rows = fits(block_memory_gb, 2 * nk * 8, cap=nk)
    # The GEMMs are BLAS's; the Hadamard product, the auxiliary sum, the
    # transpose and the balancing are O(n_k^2) element-wise passes numpy runs
    # on one core, so they run in `row_map`'s threads, each element the same
    # operations in the same order.
    threads = openmp_threads()
    _gram_lower(S, A, B, aux_on_grid, rows, threads)
    if timings is not None:
        timings['fit_gram'] = time.time() - _t
    _say(f'Gram matrix built ({nk}x{nk}, {S.nbytes / BYTES_PER_GB:.1f} GB)')

    # FD = F D^T still goes block by block with the pair screening: F is a
    # fitting coefficient, not a product, so it has none of S's structure.
    _t = time.time()
    ao_loc = mol.ao_loc_nr()
    blocks = ao_blocks(mol, nk, n2, naux, block_memory_gb)
    # Round-robin, not contiguous: a block's cost grows with the AOs it holds
    # and a shell holds 2l+1 per contraction, so the blocks of one molecule are
    # ragged, and they are ordered by atom, so contiguous slices would hand
    # one rank the heavy atoms and another the hydrogens.
    # Nothing here wants contiguity: each block is an independent int3c2e call
    # contracted into the same accumulator, with no slab GEMM to keep whole.
    mine = partition(len(blocks), rank, nranks)
    # The integrals are libcint's OpenMP and the solve and product BLAS's;
    # numpy's element-wise work (the co-densities, their screen, the kept
    # (mu nu|P) rows, the accumulation) runs on one core unless cut, so it
    # runs in `row_map`'s threads a slab of rows at a time, each element the
    # same product, on A: a slab of pyscf's F-order `ao` is strided.

    _say(f'three-centre pass: {len(blocks)} blocks of '
         f'<={max(ao_loc[s1] - ao_loc[s0] for s0, s1 in blocks)} AOs over '
         f'{nranks} rank(s) (mol.nbas={mol.nbas}, auxmol.nbas={auxmol.nbas}); '
         f'each block is one int3c2e call on an optimizer built once, its '
         f'element-wise work on {threads} thread(s)')
    _t_blocks = time.time()
    _n_kept = [0]
    # the frozen layout, else whole shell pairs on component norms
    screen = (frozen if frozen is not None
              else shell_pair_screen(mol, ao, second, w, numerics))
    integrals = KeptIntegrals(mol, auxmol)
    product = np.empty_like(FD)
    for _done, _ib in enumerate(mine):
        sh0, sh1 = blocks[_ib]
        if progress and len(mine) > 20 and _done and _done % max(1, len(mine) // 10) == 0:
            _el = time.time() - _t_blocks
            _say(f'  block {_done}/{len(mine)}  {_el:.0f} s elapsed, '
                 f'~{_el * (len(mine) - _done) / _done:.0f} s left')
        a0, a1 = ao_loc[sh0], ao_loc[sh1]
        keep = screen[a0 * n2:a1 * n2]
        if not keep.any():
            continue
        kept = np.flatnonzero(keep)
        _n_kept[0] += len(kept)
        D_blk = _pair_columns(A, a0 + kept // n2, second[kept % n2],
                              w[kept % n2], threads)
        rhs = _kept_integrals(integrals.block((sh0, sh1)), kept // n2,
                              second[kept % n2], threads)
        F_blk = scipy.linalg.lu_solve(lu, rhs.T, overwrite_b=True)
        F_blk *= w[kept % n2][None, :]
        np.matmul(F_blk, D_blk.T, out=product)
        _accumulate(FD, product, threads)
        del D_blk, rhs, F_blk
    del product, integrals
    if timings is not None:
        timings['fit_integrals'] = time.time() - _t
        timings['fit_blocks'] = len(mine)
        timings['fit_blocks_total'] = len(blocks)

    # The one collective of the fit. Every rank started from zeros and touched
    # only its own blocks, so the sum over ranks is the serial sum with its
    # additions reordered; the auxiliary block is added after, replicated, so
    # it enters once.
    _t = time.time()
    reduce_sum(FD, comm)
    _accumulate(FD, aux_on_grid.T, threads)
    # Screening is reported over the whole test set, not over this rank's share.
    _kept = int(reduce_sum(np.array([_n_kept[0]]), comm)[0])
    if timings is not None:
        timings['fit_integrals_reduce'] = time.time() - _t
    _say(f'three-centre pass done in {time.time() - _t_blocks:.0f} s; '
         f'{_kept:,} of {nao * n2:,} columns survived screening '
         f'({100 * _kept / max(nao * n2, 1):.1f}%); Cholesky solve next '
         f'({nk}x{nk})')

    # Balancing is the same O(n_k^2) order as building S, so its cost is added
    # to `fit_gram`.
    _t = time.time()
    scale = np.sqrt(np.clip(np.diag(S), 0.0, None))
    scale[scale == 0] = 1.0
    d = 1.0 / scale
    # Balance in place, S[r, c] d_r d_c: `G = (S * d[:, None]) * d[None, :]`
    # would allocate two more n_k x n_k arrays (90 GB each at n_k ~ 106k).
    # Only the diagonal blocks and what lies right of them are balanced, the
    # lower block triangle's transpose written there first: that is the lower
    # triangle of the F-order view `posv` factors, and LAPACK never
    # references the rest.
    _balanced_upper(S, d, rows, threads)
    G = S
    G[np.diag_indices_from(G)] += regularization
    if timings is not None:
        timings['fit_gram'] += time.time() - _t

    # Straight to LAPACK, not scipy.linalg.solve. G is symmetric positive
    # definite (a Gram matrix plus a Tikhonov shift), so one Cholesky solves
    # it, but `solve(..., overwrite_a=True)` does not overwrite: on scipy
    # 1.15.3 G comes back unmodified, so scipy copied it (newer scipy routes
    # through `_batched_linalg`, no better), and that copy is a second Gram
    # matrix.
    #
    # `posv` factors and solves in place. Both arrays are passed as .T, which
    # for a C-contiguous array is an F-contiguous view: G is symmetric so G.T
    # is G, and FD is dead after this. One call factors and solves, so
    # `fit_cholesky` carries it and `fit_solve` is always 0.0.
    _t = time.time()
    _scale_columns(FD, d, threads)
    posv = scipy.linalg.lapack.get_lapack_funcs('posv', (G, FD))
    _, Y, info = posv(G.T, FD.T, lower=1, overwrite_a=1, overwrite_b=1)
    if info != 0:
        raise np.linalg.LinAlgError(
            f'Cholesky of the balanced Gram matrix failed at leading minor '
            f'{info}: it is not positive definite, which for a Gram matrix plus '
            f'a {regularization:g} shift means the grid is degenerate -- points '
            'coincide, or a whole sub-shell collapsed onto one radius.')
    if timings is not None:
        timings['fit_cholesky'] = time.time() - _t
        timings['fit_solve'] = 0.0
    _say('fit done')
    M = Y.T                          # (naux, nk) C order, scaled in place
    _scale_columns(M, d, threads)
    if nranks > 1:
        agreement(M, comm, audit_only=True, label='fit_M_streaming output')
    return M


def fit_M_whole(mol, auxmol, coords, layout):
    """`fit_M_streaming` on the frozen pair `layout`, run whole on this rank:
    inside a distributed region every rank repeats the serial fit, its bits,
    and the caller locksteps the result."""
    with distributed(None):
        return fit_M_streaming(mol, auxmol, coords, layout=layout)


def fit_rows(mol, auxmol, coords, numerics=None,
             progress=False, comm=None, timings=None, block=None,
             layout=None, tiles=None):
    """`fit_M_streaming`'s estimator with the grid index distributed: M^T as
    this rank's block-cyclic tiles of `block` points (a `RowFit`).

    Every nk-indexed array exists only as the tiles a rank owns (tile t, rank
    t % size): the Gram matrix's lower-triangle tiles, the right-hand side
    F D^T, the solve, the collocation. Every arithmetic step is one call of a
    shape fixed by the tile indices alone, so a rank count changes who makes a
    call and never its shape, and the result is bitwise the one-rank result:

      Gram     S_ik = (X_i X_k^T) o (B_i B_k^T) + P_i P_k^T for i >= k, i
               owned, with X, B = X[:, l <= 2] w and P the auxiliary
               collocation evaluated one tile at a time, the column tiles
               streamed (every rank evaluates each once); balanced by
               diag(S), gathered.
      pass     every rank walks every shell block of `ao_blocks`, largest
               first: its screening maxima over its own points, max-reduced
               (exact at any rank count); the block's fitting coefficients
               F_b = V^-1 (Q|rho) on one rank, in rounds of one block per
               rank, with the replicated fit's own arithmetic on the (Q|rho)
               of the pairs the block keeps, evaluated alone
               (`KeptIntegrals`, the whole-block call's bits); F_b broadcast;
               each rank adds D_b[tile] F_b^T into its tiles of (F D^T)^T in
               the fixed block order. F moves and the accumulator does not:
               a reduction of per-rank partials is neither rows-only nor
               bitwise across rank counts, and the contraction does
               2 nk/size flops per double of F received.
      Cholesky right-looking over the tiles: the owner of tile j factors it
               (dpotrf), broadcasts it and its solved right-hand side block;
               every rank solves its rows of the panel (trsm), updates its
               right-hand sides, gathers the panel and updates its trailing
               tiles one row tile per GEMM. The forward substitution rides
               in the same sweep; the backward one runs from the panels the
               owners keep, each solved block broadcast by its owner.

    The factor is not the replicated fit's bits -- another blocking of the
    same Cholesky and other GEMM shapes -- but a deterministic realization of
    the same estimator, within a few of its own reassociation responses
    (`FIT_REASSOCIATION_K`). On one rank the same tiles run with no
    collective.

    block: tile edge in grid points, `FIT_CHOLESKY_BLOCK` when None.
    layout: a frozen `fit_test_set_layout` (mu, nu, weight), the pair columns
    F D^T keeps, in place of the screen at these points: a walk keeps the
    reference geometry's pairs, where screening again at every geometry
    steps the surface when a pair crosses `pair_tol`. The geometry's own
    layout gives the screened fit's bits; None screens here.
    tiles: a `FitTiles` another stage holds, read in place of fitting where
    it is this fit (`FitTiles.row_fit`: the same molecule, auxiliary
    basis, points, tile edge, settings and ranks, and the same pair columns,
    `layout`'s or with layout None the screen here), and ignored otherwise;
    the RowFit's `held` then carries `reused_MT_tiles`.
    timings: the keys of `fit_M_streaming`. `fit_collocation` is the metric's
    LU and the test-set labels; the collocation streams through `fit_gram`,
    which includes the balancing; `fit_integrals` is the whole pass and
    `fit_integrals_reduce` its collectives (the screening maxima and the
    coefficient broadcasts); `fit_cholesky` the factorization; `fit_solve`
    both substitutions; `fit_blocks` the blocks whose coefficients this rank
    computed; read from `tiles`, `fit_collocation` is the collocation of
    this rank's rows and `fit_reused_tiles` the tiles read.
    """
    l_max_second, pair_tol, regularization, block_memory_gb = fit_settings(
        numerics, 'l_max_second', 'pair_tol', 'regularization',
        'block_memory_gb')
    comm = current_comm() if comm is None else comm
    rank, nranks = ((0, 1) if comm is None
                    else (comm.Get_rank(), comm.Get_size()))
    if nranks > 1:
        coords = lockstep(coords, comm)
    block = tile_edge(block)
    if tiles is not None:
        _t = time.time()
        handed = tiles.row_fit(mol, auxmol, coords, block, comm,
                               (l_max_second, pair_tol, regularization,
                                block_memory_gb), layout=layout)
        if handed is not None:
            if timings is not None:
                timings['fit_collocation'] = time.time() - _t
                timings['fit_reused_tiles'] = len(handed.mt)
            if progress and rank == 0:
                print(f'[isdf {time.strftime("%H:%M:%S")}] row fit read from '
                      f'the {len(tiles.mt)} tiles handed in', flush=True)
            return handed
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    nk = len(coords)
    tiles, owners, (e0, e1) = row_layout(nk, block, comm)
    ntiles = len(tiles)
    mine = owners[rank]
    hold = Held(('metric_lu', 'X_rows', 'B_rows', 'aux_rows', 'X_ext',
                 'stream_tile', 'S_rows', 'FD_rows', 'shell_block', 'F_block',
                 'panel'))

    def _say(msg):
        # Same reason as `fit_M_streaming`: hours at production size.
        if progress and rank == 0:
            print(f'[isdf {time.strftime("%H:%M:%S")}] {msg}', flush=True)

    _say(f'row-distributed fit: nk={nk} in {ntiles} tiles of {block} over '
         f'{nranks} rank(s), nao={nao} naux={naux}')
    _t = time.time()
    second, w = second_factor_columns(mol, l_max_second)
    n2 = len(second)
    lu = scipy.linalg.lu_factor(auxmol.intor('int2c2e', aosym='s1'))
    if nranks > 1:
        # F_b is computed on one rank and read by all: one metric, rank 0's.
        lu = lockstep(lu, comm, check=True)
    hold('metric_lu', lu[0].nbytes)
    if timings is not None:
        timings['fit_collocation'] = time.time() - _t

    # Gram tiles, lower triangle, the collocation streamed by column tile.
    _t = time.time()
    S, d, X_own, B_own, P_own, X_ext, _ = gram_tiles(
        mol, auxmol, coords, tiles, owners, rank, second, w,
        regularization, (e0, e1), comm, hold)
    del B_own, P_own
    if timings is not None:
        timings['fit_gram'] = time.time() - _t
    _say(f'Gram tiles built: {total_bytes(S.values()) / BYTES_PER_GB:.2f} GB on rank 0')

    # The three-centre pass: F moves, each rank accumulates its own points.
    _t = time.time()
    t_comm = 0.0
    ao_loc = mol.ao_loc_nr()
    integrals = KeptIntegrals(mol, auxmol)
    frozen = None if layout is None else frozen_columns(layout, second, w,
                                                          nao)
    blocks = ao_blocks(mol, nk, n2, naux, block_memory_gb)
    kept_mask = (frozen if frozen is not None
                 else np.zeros(nao * n2, dtype=bool))
    width = [ao_loc[s1] - ao_loc[s0] for s0, s1 in blocks]
    # Largest first, so a round's blocks cost alike; the order is fixed by the
    # molecule alone and is the order every point accumulates in.
    order = sorted(range(len(blocks)), key=lambda ib: (-width[ib], ib))
    R = {i: np.zeros((tiles[i][1] - tiles[i][0], naux)) for i in mine}
    hold('FD_rows', total_bytes(R.values()))
    n_mine = n_kept = 0
    # the co-densities in `row_map`'s threads, as in the replicated pass
    threads = openmp_threads()
    # the frozen layout, else whole shell pairs on component norms over every
    # rank's tiles (`shell_pair_screen`), one reduction
    if frozen is not None:
        screen = frozen
    else:
        sec = len(np.unique(ao_shells(mol)[second]))
        peaks, norms = np.zeros((mol.nbas, sec)), np.zeros(mol.nbas)
        for i in mine:
            pk, nm = shell_pair_peaks(mol, X_own[i], second, w)
            np.maximum(peaks, pk, out=peaks)
            np.maximum(norms, nm, out=norms)
        _tc = time.time()
        reduce_max(peaks, comm)
        reduce_max(norms, comm)
        t_comm += time.time() - _tc
        screen = shell_pair_mask(mol, peaks, norms, second, w, numerics)
    for c0 in range(0, len(order), nranks):
        batch = order[c0:c0 + nranks]
        spans = [(ao_loc[blocks[ib][0]], ao_loc[blocks[ib][1]])
                 for ib in batch]
        keeps = [screen[a0 * n2:a1 * n2] for a0, a1 in spans]
        if frozen is None:
            for (a0, a1), keep in zip(spans, keeps):
                kept_mask[a0 * n2:a1 * n2] = keep
        F_own = None
        if rank < len(batch):
            n_mine += 1
            keep = keeps[rank]
            if keep.any():
                F_own = block_coefficients(integrals, lu, blocks[batch[rank]],
                                            spans[rank][0], keep, second, w,
                                            hold)
        for pos, keep in enumerate(keeps):
            kept = np.flatnonzero(keep)
            if not len(kept):
                continue
            n_kept += len(kept)
            Ft = F_own if pos == rank else np.empty((len(kept), naux))
            hold('F_block', Ft.nbytes + (0 if F_own is None or pos == rank
                                         else F_own.nbytes))
            _tc = time.time()
            broadcast_rows(Ft, pos, comm)
            t_comm += time.time() - _tc
            mu = spans[pos][0] + kept // n2
            nu = second[kept % n2]
            wk = w[kept % n2]
            for i in mine:
                D_t = _pair_columns(X_own[i], mu, nu, wk, threads)
                R[i] += D_t @ Ft
                del D_t
            del Ft
        F_own = None
    del X_own, lu, integrals
    for i in mine:
        # auxiliary-function block, F = identity, added last as in the
        # replicated pass
        R[i] += tile_collocation(auxmol, coords[slice(*tiles[i])])
        R[i] *= d[slice(*tiles[i]), None]
    if timings is not None:
        timings['fit_integrals'] = time.time() - _t
        timings['fit_integrals_reduce'] = t_comm
        timings['fit_blocks'] = n_mine
        timings['fit_blocks_total'] = len(blocks)
    _say(f'three-centre pass done: {len(blocks)} blocks, {n_kept:,} of '
         f'{nao * n2:,} columns survived screening')

    # Right-looking Cholesky, the forward substitution in the same sweep,
    # then the backward one, each update's subtraction in `row_map`'s threads.
    _t = time.time()
    clock = {'solve': 0.0}
    diagonal, panels = cholesky_tiles(S, tiles, owners, rank, comm, [R],
                                      regularization, hold, threads=threads,
                                      clock=clock)
    _ts = time.time()
    backward_tiles(diagonal, panels, R, tiles, owners, rank, comm, keep=False,
                   threads=threads)
    for i in mine:
        R[i] *= d[slice(*tiles[i]), None]
    t_solve = clock['solve'] + time.time() - _ts
    if timings is not None:
        timings['fit_cholesky'] = time.time() - _t - t_solve
        timings['fit_solve'] = t_solve
    _say('row-distributed fit done')
    return RowFit(nk, block, comm, R, X_ext, (e0, e1), dict(hold),
                  kept=kept_mask)


def rows_transpose_product(rows, r0, x_bar, block=None, comm=None):
    """Y = X^T X_bar, (X's ncol, X_bar's ncol), from this rank's
    `contiguous_block` rows of X, starting at grid row r0, with X_bar whole
    on every rank or as
    `GridTileRows` in these tiles, each tile then broadcast by its owner
    beside the X tile (the same values into the same calls, so the same
    bits).

    The grid index runs in fixed tiles of `block` points; each tile of X is
    broadcast from the ranks whose rows hold it, and each rank adds
    X_bar[tile, slab]^T X[tile] into its own slabs of Y^T's rows (slab s of
    `block` columns to rank s % size) in tile order; the slabs are then
    gathered verbatim. So no rank holds X whole, nothing is summed across
    ranks, and Y is the same bits at every rank count (not the bits of the
    whole product X^T X_bar, another blocking of the same sum).
    """
    block = FIT_CHOLESKY_BLOCK if block is None else int(block)
    size = 1 if comm is None else comm.Get_size()
    rank = 0 if comm is None else comm.Get_rank()
    nk, ncol = x_bar.shape
    nrow = rows.shape[1]
    tiled = is_tiled(x_bar)
    if tiled and x_bar.block != block:
        raise ValueError(f'X_bar is held in tiles of {x_bar.block} points and '
                         f'the product runs in tiles of {block}')
    bounds = [contiguous_block(nk, r, size) for r in range(size)]
    slabs = [(c0, min(c0 + block, ncol)) for c0 in range(0, ncol, block)]
    mine = [slab for s, slab in enumerate(slabs) if s % size == rank]
    yt = np.zeros((ncol, nrow))
    for t0 in range(0, nk, block):
        t1 = min(t0 + block, nk)
        tile = np.empty((t1 - t0, nrow))
        for r, (s0, s1) in enumerate(bounds):
            lo, hi = max(t0, s0), min(t1, s1)
            if hi > lo:
                piece = (np.ascontiguousarray(rows[lo - r0:hi - r0])
                         if r == rank else np.empty((hi - lo, nrow)))
                broadcast_rows(piece, r, comm)
                tile[lo - t0:hi - t0] = piece
        xb = x_bar.broadcast_tile(t0 // block) if tiled else x_bar[t0:t1]
        for c0, c1 in mine:
            yt[c0:c1] += xb[:, c0:c1].T @ tile
        del tile, xb
    allgather_ranges(yt, [[slab for s, slab in enumerate(slabs)
                           if s % size == r] for r in range(size)], comm)
    return yt.T


def gram_tiles(mol, auxmol, coords, tiles, owners, rank, second, w,
                regularization, ext, comm, hold):
    """(S, d, X, B, P, X_ext, screen_ref) of `fit_rows`: the balanced,
    regularized Gram tiles S_ik = (X_i X_k^T) o (B_i B_k^T) + P_i P_k^T
    (i >= k) of the row tiles rank `rank` owns, with the collocation of
    its tiles, the rows [ext) of X and the screening reference; the
    column tiles are streamed, each evaluated once by every rank."""
    nao, nk = mol.nao_nr(), len(coords)
    mine = owners[rank]
    e0, e1 = ext
    X_own, B_own, P_own = {}, {}, {}
    for t in mine:
        X_own[t] = tile_collocation(mol, coords[slice(*tiles[t])])
        B_own[t] = X_own[t][:, second] * w[None, :]
        P_own[t] = tile_collocation(auxmol, coords[slice(*tiles[t])])
    hold('X_rows', total_bytes(X_own.values()))
    hold('B_rows', total_bytes(B_own.values()))
    hold('aux_rows', total_bytes(P_own.values()))
    X_ext = np.empty((e1 - e0, nao))
    hold('X_ext', X_ext.nbytes)
    s_ao = np.zeros(nao)                 # max_k |chi_mu(r_k)|, for the screen
    # S[i]: row tile i's live columns, [0, end of tile i) until the sweep
    S = {i: np.empty((tiles[i][1] - tiles[i][0], tiles[i][1])) for i in mine}
    for k, (k0, k1) in enumerate(tiles):
        if k in X_own:
            X_k, B_k, P_k = X_own[k], B_own[k], P_own[k]
        else:
            X_k = tile_collocation(mol, coords[k0:k1])
            B_k = X_k[:, second] * w[None, :]
            P_k = tile_collocation(auxmol, coords[k0:k1])
            hold('stream_tile', total_bytes((X_k, B_k, P_k)))
        np.maximum(s_ao, np.abs(X_k).max(axis=0), out=s_ao)
        if k0 < e1 and k1 > e0:
            X_ext[k0 - e0:k1 - e0] = X_k
        for i in mine:
            if i >= k:
                G = X_own[i] @ X_k.T
                G *= B_own[i] @ B_k.T
                G += P_own[i] @ P_k.T
                S[i][:, k0:k1] = G
        del X_k, B_k, P_k
    hold('S_rows', total_bytes(S.values()))
    # the per-AO reference of the screen before shell pairs, kept in the
    # return for the adjoint's call shape; the screen is `shell_pair_mask`.
    screen_ref = float(s_ao.max() * (w * s_ao[second]).max())
    diag = np.zeros(nk)
    for i in mine:
        diag[slice(*tiles[i])] = np.diagonal(S[i][:, slice(*tiles[i])])
    allgather_ranges(diag, [[tiles[t] for t in own] for own in owners], comm)
    scale = np.sqrt(np.clip(diag, 0.0, None))
    scale[scale == 0] = 1.0
    d = 1.0 / scale
    for i in mine:
        i0, i1 = tiles[i]
        S[i] *= d[i0:i1, None]
        S[i] *= d[None, :i1]
        S[i][:, i0:i1][np.diag_indices(i1 - i0)] += regularization
    return S, d, X_own, B_own, P_own, X_ext, screen_ref


def cholesky_tiles(S, tiles, owners, rank, comm, rhs_sets, regularization,
                    hold, threads=1, clock=None):
    """(diagonal, panels): the right-looking Cholesky of the balanced Gram
    tiles S (consumed) every row fit runs, with the forward substitution of
    each right-hand side of `rhs_sets` riding in the sweep, and the factor
    kept for later solves: the diagonal block and the gathered panel below
    it of every tile this rank owns.

    The owner of tile j (j % size) factors it (dpotrf), broadcasts it and
    each solved right-hand side block; every rank solves its rows of the
    panel (trsm), updates its right-hand sides, gathers the panel and
    updates its trailing tiles one row tile per GEMM. Every call's shape is
    fixed by the tiles alone, so the factor is the same bits at every rank
    count. The GEMMs are BLAS's; each update's subtraction -- one flop an
    element against the GEMM's 2 `block`, which on a pool is as slow as the
    GEMM -- runs elementwise on `threads` threads (`row_map`), the same
    difference an element at any thread count. clock: a dict whose 'solve'
    gains the seconds of the forward substitution."""
    nk, nranks = tiles[-1][1], len(owners)
    mine = owners[rank]
    ncols = [broadcast(next(iter(rhs.values())).shape[1] if rhs else 0, comm)
             for rhs in rhs_sets]
    diagonal, panels = {}, {}
    for j, (j0, j1) in enumerate(tiles):
        owner = j % nranks
        LT = np.empty((j1 - j0, j1 - j0))
        info = 0
        if rank == owner:
            # row tile j is down to its diagonal block
            L, info = scipy.linalg.lapack.dpotrf(S.pop(j), lower=1, clean=1)
            LT = L.T                                 # C order, L in F order
        info = broadcast(info, comm, root=owner)
        if info != 0:
            raise np.linalg.LinAlgError(
                f'Cholesky of the balanced Gram matrix failed at leading '
                f'minor {j0 + info}: it is not positive definite, which for a '
                f'Gram matrix plus a {regularization:g} shift means the grid '
                'is degenerate -- points coincide, or a whole sub-shell '
                'collapsed onto one radius.')
        broadcast_rows(LT, owner, comm)
        L = LT.T
        _ts = time.time()
        ys = []
        for rhs, ncol in zip(rhs_sets, ncols):
            y = rhs[j] if rank == owner else np.empty((j1 - j0, ncol))
            if rank == owner:
                trsm(L, y.T, side=1, trans_a=1)         # y^T L^T = R_j^T
            broadcast_rows(y, owner, comm)
            ys.append(y)
        if rank == owner:
            diagonal[j] = L
        if clock is not None:
            clock['solve'] += time.time() - _ts
        below = [i for i in mine if i > j]
        Lcol = {}
        for i in below:
            Lcol[i] = np.ascontiguousarray(S[i][:, :j1 - j0])
            trsm(L, Lcol[i].T, side=0, trans_a=0)       # L L_ij^T = S_ij^T
        _ts = time.time()
        for rhs, y in zip(rhs_sets, ys):
            for i in below:
                _subtract(rhs[i], Lcol[i] @ y, threads)
        if clock is not None:
            clock['solve'] += time.time() - _ts
        del ys
        panel = np.empty((nk - j1, j1 - j0))
        for i in below:
            panel[tiles[i][0] - j1:tiles[i][1] - j1] = Lcol[i]
        allgather_ranges(panel, [[(tiles[i][0] - j1, tiles[i][1] - j1)
                                  for i in own if i > j] for own in owners],
                         comm)
        for i in below:
            # one GEMM per row tile; the consumed column block is dropped
            U = Lcol.pop(i) @ panel[:tiles[i][1] - j1].T
            S[i] = _difference(S[i][:, j1 - j0:], U, threads)
            del U
        if rank == owner:
            panels[j] = panel
        hold('panel', panel.nbytes)
        hold('S_rows', total_bytes(S.values()) + total_bytes(panels.values())
             + total_bytes(diagonal.values()))
        del panel
    return diagonal, panels


def forward_tiles(diagonal, panels, rhs, tiles, owners, rank, comm, hold):
    """rhs <- L^-1 rhs on the kept factor: the owner of tile j solves its
    block and broadcasts it with its panel, and every rank updates its tiles
    below with the call `cholesky_tiles` makes there."""
    nk, nranks = tiles[-1][1], len(owners)
    mine = owners[rank]
    ncol = next(iter(rhs.values())).shape[1] if rhs else 0
    ncol = broadcast(ncol, comm)
    for j, (j0, j1) in enumerate(tiles):
        owner = j % nranks
        y = rhs[j] if rank == owner else np.empty((j1 - j0, ncol))
        if rank == owner:
            trsm(diagonal[j], y.T, side=1, trans_a=1)
        broadcast_rows(y, owner, comm)
        panel = panels[j] if rank == owner else np.empty((nk - j1, j1 - j0))
        broadcast_rows(panel, owner, comm)
        hold('panel', panel.nbytes)
        for i in mine:
            if i > j:
                rhs[i] -= panel[tiles[i][0] - j1:tiles[i][1] - j1] @ y
        del y, panel


def backward_tiles(diagonal, panels, rhs, tiles, owners, rank, comm,
                    keep=True, threads=1):
    """rhs <- L^-T rhs on the kept factor of `cholesky_tiles`:
    z_j = L_jj^-T (y_j - sum_{k>j} L_kj^T z_k), each solved block broadcast
    by its owner and pushed into the rows that own a panel, the subtraction
    on `threads` threads as there. keep=False drops the factor as it goes."""
    nranks = len(owners)
    mine = owners[rank]
    ncol = next(iter(rhs.values())).shape[1] if rhs else 0
    ncol = broadcast(ncol, comm)
    for j in reversed(range(len(tiles))):
        j0, j1 = tiles[j]
        owner = j % nranks
        z = rhs[j] if rank == owner else np.empty((j1 - j0, ncol))
        if rank == owner:
            trsm(diagonal[j] if keep else diagonal.pop(j), z.T, side=1,
                  trans_a=0)                            # z^T L = y^T
            if not keep:
                panels.pop(j, None)
        broadcast_rows(z, owner, comm)
        for i in mine:
            if i < j:
                i1 = tiles[i][1]
                _subtract(rhs[i], panels[i][j0 - i1:j1 - i1].T @ z, threads)
        del z


def block_coefficients(integrals, lu, shells, a0, keep, second, w, hold):
    """F_b^T = (V^-1 (Q|rho) w)^T, (kept, naux) C order, of one shell block's
    kept pairs rho = (mu, nu): the arithmetic of the replicated pass on the
    integrals `KeptIntegrals` evaluates for them alone."""
    n2 = len(second)
    kept = np.flatnonzero(keep)
    E, call = integrals(shells, a0 + kept // n2, second[kept % n2])
    hold('shell_block', E.nbytes + call)
    # solved in place: E^T is the F-order right-hand side
    F_b = scipy.linalg.lu_solve(lu, E.T, overwrite_b=True)
    F_b *= np.tile(w, len(keep) // n2)[keep][None, :]
    return np.ascontiguousarray(F_b.T)


def _chunk_rows(ncol):
    """Rows of `ncol` doubles in one `FIT_ROW_CHUNK_BYTES` slab, at least 1."""
    return max(FIT_ROW_CHUNK_BYTES // (8 * max(int(ncol), 1)), 1)


def _pair_peaks(X, a0, a1, second, w, threads):
    """max_k |D[k, (mu, j)]| of a shell block's test co-densities
    D = X[:, mu] X[:, second[j]] w_j, mu in [a0, a1), one slab of rows of X
    at a time on `threads` threads, so the block is never whole.

    The bits np.maximum(D.max(0), -D.min(0)) gives the whole block, from one
    product and one maximum an element instead of two products and two
    extrema: |fl(fl(a b) w)| = fl(fl(|a| |b|) |w|), rounding being symmetric,
    and x -> fl(x |w|) is monotone, so the maximum over k is taken before the
    weight and the weight applied to the maxima alone; a maximum is exact in
    any order.
    """
    na, n2 = a1 - a0, len(second)
    whole = n2 == X.shape[1] and np.array_equal(second, np.arange(n2))
    step = _chunk_rows(na * n2)

    def peaks(r0, r1):
        buf = np.empty((min(step, r1 - r0), na, n2))
        hi = None
        for c0 in range(r0, r1, step):
            c1 = min(c0 + step, r1)
            rows = np.abs(X[c0:c1])
            pair = rows if whole else rows[:, second]
            prod = np.multiply(rows[:, a0:a1, None], pair[:, None, :],
                               out=buf[:c1 - c0]).reshape(c1 - c0, -1)
            if hi is None:
                hi = prod.max(axis=0)
            else:
                np.maximum(hi, prod.max(axis=0), out=hi)
        return hi

    parts = row_map(peaks, len(X), threads)
    hi = parts[0]
    for h in parts[1:]:
        np.maximum(hi, h, out=hi)
    return hi * np.tile(np.abs(w), na)


def _pair_columns(X, mu, nu, wk, threads):
    """D[:, kept] = X[:, mu] X[:, nu] wk, a block's kept test co-densities,
    (rows, kept) C order, one slab of rows at a time on `threads` threads:
    the elements the whole block holds for those columns. The kept pairs come
    in runs of one mu, so a run is one column times its nu columns."""
    out = np.empty((len(X), len(mu)))
    starts = np.flatnonzero(np.r_[True, mu[1:] != mu[:-1]])
    runs = list(zip(starts, np.r_[starts[1:], len(mu)]))
    step = _chunk_rows(len(mu))

    def fill(r0, r1):
        for c0 in range(r0, r1, step):
            c1 = min(c0 + step, r1)
            rows = np.ascontiguousarray(X[c0:c1])
            for s, e in runs:
                np.multiply(rows[:, mu[s], None], rows[:, nu[s:e]],
                            out=out[c0:c1, s:e])
            out[c0:c1] *= wk

    row_map(fill, len(X), threads)
    return out


def _kept_integrals(e3c, i, nu, threads):
    """(kept, naux) C order, row c the (i_c nu_c|P) of a block's (a, nao,
    naux) F-order integrals: one gather in slabs of P, each reading the
    contiguous (nu, i) planes of its P, on `threads` threads."""
    a, nao, naux = e3c.shape
    planes = e3c.T.reshape(naux, nao * a)      # a view: libcint writes P last
    flat = nu * a + i
    out = np.empty((len(flat), naux))
    step = _chunk_rows(len(flat))

    def fill(p0, p1):
        for q0 in range(p0, p1, step):
            q1 = min(q0 + step, p1)
            out[:, q0:q1] = np.take(planes[q0:q1], flat, axis=1).T

    row_map(fill, naux, threads)
    return out


def _accumulate(acc, part, threads):
    """acc += part, element by element, rows on `threads` threads."""
    def add(r0, r1):
        np.add(acc[r0:r1], part[r0:r1], out=acc[r0:r1])

    row_map(add, len(acc), threads)


def _subtract(acc, part, threads):
    """acc -= part, element by element, rows on `threads` threads."""
    def sub(r0, r1):
        np.subtract(acc[r0:r1], part[r0:r1], out=acc[r0:r1])

    row_map(sub, len(acc), threads)


def _difference(a, b, threads):
    """a - b, a new C-order array, rows on `threads` threads."""
    out = np.empty(b.shape)

    def sub(r0, r1):
        np.subtract(a[r0:r1], b[r0:r1], out=out[r0:r1])

    row_map(sub, len(out), threads)
    return out


def _scale_columns(X, d, threads):
    """X *= d[None, :], element by element, rows on `threads` threads."""
    def scale(r0, r1):
        np.multiply(X[r0:r1], d[None, :], out=X[r0:r1])

    row_map(scale, len(X), threads)


def _gram_lower(S, A, B, P, rows, threads):
    """S's lower block triangle over row blocks of `rows`,
    (A A^T) o (B B^T) + P P^T: the first product written by BLAS into S
    itself, the other two into two buffers made once, then combined a slab
    of rows at a time on `threads` threads, each element the three whole
    products' bits, multiplied and then added."""
    nk = len(S)
    buffers = np.empty((2, min(rows, nk), nk))
    for i0 in range(0, nk, rows):
        i1 = min(i0 + rows, nk)
        out = S[i0:i1, :i1]
        q, x = buffers[0, :i1 - i0, :i1], buffers[1, :i1 - i0, :i1]
        np.matmul(A[i0:i1], A[:i1].T, out=out)
        np.matmul(B[i0:i1], B[:i1].T, out=q)
        np.matmul(P[i0:i1], P[:i1].T, out=x)       # auxiliary block
        _hadamard_sum(out, q, x, threads)


def _hadamard_sum(out, q, x, threads):
    """out = out o q + x, element by element, a slab of rows at a time on
    `threads` threads: the product rounded, then the sum."""
    step = _chunk_rows(out.shape[1])

    def combine(r0, r1):
        for c0 in range(r0, r1, step):
            c1 = min(c0 + step, r1)
            np.multiply(out[c0:c1], q[c0:c1], out=out[c0:c1])
            np.add(out[c0:c1], x[c0:c1], out=out[c0:c1])

    row_map(combine, len(out), threads)


def _balanced_upper(S, d, rows, threads):
    """S[r, c] d_r d_c over the diagonal blocks of `_gram_lower`'s `rows` and
    everything right of them, which is first the lower block triangle's
    transpose: the bits the whole mirror and then the row and the column
    scaling give there. Rows on `threads` threads, each writing its own and
    reading only columns left of the blocks still to come."""
    nk = len(S)
    for i0 in range(0, nk, rows):
        i1 = min(i0 + rows, nk)

        def balance(r0, r1):
            _balance_rows(S, d, i0 + r0, i0 + r1, i0, i1)

        row_map(balance, i1 - i0, threads)


def _balance_rows(S, d, r0, r1, i0, i1):
    """Rows [r0, r1) of `_balanced_upper` in the diagonal block [i0, i1), in
    square tiles of `FIT_TRANSPOSE_TILE`, so a transposed read stays in
    cache."""
    tile = FIT_TRANSPOSE_TILE
    for t0 in range(r0, r1, tile):
        t1 = min(t0 + tile, r1)
        rows = d[t0:t1, None]
        own = S[t0:t1, i0:i1]
        np.multiply(own, rows, out=own)
        np.multiply(own, d[None, i0:i1], out=own)
        for c0 in range(i1, len(S), tile):
            c1 = min(c0 + tile, len(S))
            out = S[t0:t1, c0:c1]
            np.multiply(S[c0:c1, t0:t1].T, rows, out=out)
            np.multiply(out, d[None, c0:c1], out=out)


def total_bytes(arrays):
    """Bytes of the arrays held together."""
    return sum(int(a.nbytes) for a in arrays)


def frozen_columns(layout, second, w, nao):
    """The kept mask over the pair index mu * n2 + (position of nu in
    `second`) of a frozen `fit_test_set_layout`, checked against this test set:
    its nu in the l <= l_max_second set, its weights this set's."""
    mu, nu, weight = (np.asarray(a) for a in layout)
    at = np.full(nao, -1)
    at[second] = np.arange(len(second))
    if len(nu) and (at[nu].min() < 0 or not np.array_equal(weight,
                                                           w[at[nu]])):
        raise ValueError('the frozen layout is not a subsequence of this '
                         'test set: a second index outside l <= l_max_second '
                         'or another angular weighting')
    out = np.zeros(nao * len(second), dtype=bool)
    out[mu * len(second) + at[nu]] = True
    return out

def ao_values(mol, coords):
    """chi_mu(r_k): the spherical AOs (or auxiliary functions) of `mol` at
    `coords`, shape (nk, nao). The separable fits are built on spherical
    functions, so a Cartesian basis is refused by name instead of failing
    later on a shape."""
    if getattr(mol, 'cart', False):
        raise ValueError(
            'the ISDF collocation evaluates spherical functions and this '
            'molecule has cart=True; build it with cart=False')
    return mol.eval_gto('GTOval_sph', coords)


def tile_collocation(mol, coords):
    """chi_mu(r_k) on one tile of points, C order: the one call every rank
    makes for that tile, so its bits do not depend on who makes it."""
    return np.ascontiguousarray(ao_values(mol, coords))


def trsm(L, bt, side, trans_a):
    """bt <- op(L)^-1 bt (side 0) or bt op(L)^-1 (side 1), L lower
    triangular in F order and bt an F-order view of a tile's rows: BLAS
    solves into the caller's own memory."""
    x = scipy.linalg.blas.dtrsm(1.0, L, bt, side=side, lower=1,
                                trans_a=trans_a, overwrite_b=1)
    if not np.shares_memory(x, bt):
        bt[...] = x


def root_slab(matrix, rows, cols, comm):
    """Rank 0's `matrix[rows, cols]` on every rank, C order: one broadcast,
    `matrix` read on rank 0 alone. A read-only `matrix` (a root
    `MetricEigensystems` keeps) gives rank 0 a copy, since the broadcast
    writes the rows it moved into rank 0's slab too (`broadcast_rows` over
    several nodes)."""
    shape = (rows.stop - rows.start, cols.stop - cols.start)
    if comm is None or comm.Get_rank() == 0:
        part = matrix[rows, cols]
        slab = (np.ascontiguousarray(part) if part.flags.writeable
                else np.array(part, order='C'))
    else:
        slab = np.empty(shape)
    return broadcast_rows(slab, 0, comm)

def _balanced_gram(D, numerics):
    """(Dt, d, G) of the estimator: the rows of D balanced to unit length
    (d their inverse norms, 1 for a zero row) and their Gram matrix with the
    Tikhonov floor on its diagonal."""
    regularization, = fit_settings(numerics, 'regularization')
    scale = np.sqrt(np.einsum('kr,kr->k', D, D))
    scale[scale == 0] = 1.0
    d = 1.0 / scale
    Dt = D * d[:, None]
    G = Dt @ Dt.T
    G[np.diag_indices_from(G)] += regularization
    return Dt, d, G


def fit_M(D, F, numerics=None):
    """Their eqs 8-9: balanced, Tikhonov-regularized least-squares estimator.

    The Gram matrix is solved with a Cholesky factorization, not inverted:
    an explicit inverse at cond(G) ~ 2e8 costs digits, and production's
    default `fit_M_streaming` solves too. Cost is one (nk x nk) Gram matrix,
    one factorization and two products -- O(N^3) with the test set linear in
    system size. D is explicit, so the estimator is whatever columns D and F
    carry: the fit adjoints formed whole rebuild `fit_M_streaming`'s estimator
    with it from D over every product pair and F zero on the screened ones.
    """
    Dt, d, G = _balanced_gram(D, numerics)
    cho = scipy.linalg.cho_factor(G, lower=True)
    return scipy.linalg.cho_solve(cho, (F @ Dt.T).T).T * d[None, :]


def build_separable_ri(mol, coords, auxbasis=None, auxmol=None,
                       numerics=None, streaming=True, comm=None, timings=None,
                       with_Z=True):
    """Returns (X, Z, M) with X[k, mu] = chi_mu(r_k) and Z = M^T V M.

    with_Z=False returns None for Z: an (nk, nk) array and 2 nk^2 naux +
    2 nk naux^2 flops on every rank, for a caller that forms D = M^T V^1/2
    instead and never reads it.

    X is returned grid-major, matching `space_time.py`.

    `numerics` is forwarded to whichever of the two paths runs; its working
    set (`LayoutNumerics.fit_gb`, `fit_settings`' block_memory_gb) caps
    their per-block working set and is the only handle on the peak, so it has
    to be reachable from here -- see `fit_M_streaming` for what it does and
    does not buy.

    streaming=True accumulates D D^T and F D^T blockwise instead of holding D
    (n_k x n_rho) and F. The two agree to the accuracy of the linear solve
    (8e-9 relative on water, `fit_M`'s explicit inverse against a Cholesky
    solve on the same regularized Gram matrix; the streaming path is the
    better conditioned of the two). streaming=False keeps the reference path,
    which `fit_error_coulomb` and the radius optimizer use.

    comm spreads the streaming path's three-centre pass over ranks, striping
    the shell-pair blocks and reducing one (naux, nk) accumulator, which every
    rank holds in full. Each rank comes back with the same X, Z and M. None is
    `current_comm()`; without either nothing is probed and no collective is
    called. The reference path (streaming=False) ignores it and every rank
    builds the whole fit, since its output is a concatenation over blocks
    rather than a sum.

    timings: dict, forwarded into `fit_M_streaming` for its own phases; this
    function adds `fit_assembly`, the V-metric rebuild and Z = M^T V M where
    `with_Z` asks for them, and the returned X's collocation.
    `separable_factors` adds its own tail (the dressed metric, the MO/AO
    projections, `replicate_factors`) onto the same key. The reference path
    (streaming=False) fills nothing beyond that.
    """
    comm = current_comm() if comm is None else comm
    if auxmol is None:
        auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    if streaming:
        M = fit_M_streaming(mol, auxmol, coords, numerics=numerics,
                            comm=comm, timings=timings)
    else:
        D, F = build_D_F(mol, auxmol, coords, numerics=numerics)
        M = fit_M(D, F, numerics)                        # (naux, nk)
    _t = time.time()
    Z = None
    if with_Z:
        V = auxmol.intor('int2c2e', aosym='s1')
        Z = M.T @ V @ M
    X = ao_values(mol, coords)                   # (nk, nao)
    if timings is not None:
        timings['fit_assembly'] = time.time() - _t
    return X, Z, M


def fit_test_set_layout(mol, coords, numerics=None):
    """(mu, nu, weight) of the AO-pair columns `build_D_F` keeps, in its order.

    The test set is (all AOs) x (AOs with l <= l_max_second), angular-weighted
    on the second index and screened a whole shell pair at a time on the
    pair density the grid samples, max_k n_I(r_k) n_J(r_k) w_J > pair_tol x a
    global reference, n_I the norm of shell I's components
    (`shell_pair_mask`). The screen is taken over the whole grid, so the
    column set does not depend on how `build_D_F` blocks the first index nor
    on the molecule's orientation, and the order is ascending mu then
    ascending position in the second set.

    The auxiliary block that follows carries F = identity, so it
    contributes nothing through F and only a collocation through D.

    Screening is a discrete choice and is frozen with everything else: a
    differentiated column set must be the reference geometry's, or the surface
    steps where a pair crosses the tolerance.
    """
    l_max_second, pair_tol = fit_settings(numerics, 'l_max_second', 'pair_tol')
    ao = ao_values(mol, coords)
    second, w = second_factor_columns(mol, l_max_second)
    kept = np.flatnonzero(shell_pair_screen(mol, ao, second, w, numerics))
    n2 = len(second)
    return kept // n2, second[kept % n2], w[kept % n2]


def screened_layout(mol, coords, numerics=None,
                    comm=None, block=None):
    """`fit_test_set_layout` from each rank's grid tiles, the whole collocation
    never formed: the shell-pair maxima of `fit_rows`' own screen
    (`shell_pair_peaks`) over this rank's tiles of `block` points (tile t on rank t % size), max-reduced, which is
    exact, so the layout is the same arrays at every rank count."""
    l_max_second, pair_tol = fit_settings(numerics, 'l_max_second', 'pair_tol')
    comm = current_comm() if comm is None else comm
    rank, nranks = ((0, 1) if comm is None
                    else (comm.Get_rank(), comm.Get_size()))
    block = FIT_CHOLESKY_BLOCK if block is None else int(block)
    if nranks > 1:
        coords = lockstep(coords, comm)
    nao, nk = mol.nao_nr(), len(coords)
    second, w = second_factor_columns(mol, l_max_second)
    n2 = len(second)
    sec = len(np.unique(ao_shells(mol)[second]))
    peaks, norms = np.zeros((mol.nbas, sec)), np.zeros(mol.nbas)
    for t in partition(-(-nk // block), rank, nranks):
        X_t = tile_collocation(mol, coords[t * block:min((t + 1) * block,
                                                          nk)])
        pk, nm = shell_pair_peaks(mol, X_t, second, w)
        np.maximum(peaks, pk, out=peaks)
        np.maximum(norms, nm, out=norms)
        del X_t
    reduce_max(peaks, comm)
    reduce_max(norms, comm)
    kept = np.flatnonzero(shell_pair_mask(mol, peaks, norms, second, w,
                                          numerics))
    return kept // n2, second[kept % n2], w[kept % n2]


def fit_test_set_D(mol, auxmol, coords, layout):
    """The D of `build_D_F` rebuilt from a frozen layout: pairs then auxiliaries.

    Filled in blocks of `FIT_CHOLESKY_BLOCK` pair columns, so no transient
    of the whole pair width is formed beside D; each element is the same
    product. D keeps the collocations' memory order (pyscf's is grid-fastest),
    which is the order every product of the fit reads it in.
    """
    mu, nu, w = layout
    ao = ao_values(mol, coords)
    aux = ao_values(auxmol, coords)
    npair = len(mu)
    D = np.empty((ao.shape[0], npair + aux.shape[1]),
                 order='F' if ao.flags.f_contiguous else 'C')
    for c0 in range(0, npair, FIT_CHOLESKY_BLOCK):
        c1 = min(c0 + FIT_CHOLESKY_BLOCK, npair)
        D[:, c0:c1] = ao[:, mu[c0:c1]] * ao[:, nu[c0:c1]] * w[None, c0:c1]
    D[:, npair:] = aux
    return D


def aux_metric_sqrt(auxmol=None, environment=None, V=None):
    """V^(1/2) of the auxiliary Coulomb metric: the gauge D = M^T V^(1/2) is built in.

    An environment substitutes v -> v + vtilde, and the interaction enters the
    factorization only through this metric (Z = D D^T fits pair densities
    against V), so dressing it is the whole substitution (Duchemin, Jacquemin
    and Blase, J. Chem. Phys. 144, 164106 (2016), Eq. 16; the DF analogue is
    SolventScreening.whitened_transform). The least-squares fit itself keeps
    the bare metric; only the gauge is dressed. v + vtilde is still a positive
    kernel, so a negative eigenvalue means the discretized reaction field
    over-screens the bare interaction and is an error, not a truncation.

    environment: anything with `aux_kernel(auxmol)`, returning vtilde_PQ or
    None when nothing screens (src.environments.environment). V: the bare (P|Q), if
    already formed -- or any symmetric two-centre metric, the attenuated one
    of a range-separated exchange among them, whose numerical null space is
    dropped the same way (auxmol then only for an environment).
    """
    V = auxmol.intor('int2c2e', aosym='s1') if V is None else V
    kernel = None if environment is None else environment.aux_kernel(auxmol)
    if kernel is not None:
        V = V + kernel
    entry = metric_eigensystem(V)
    w, v = entry['w'], entry['v']
    keep = metric_spectrum(w, kernel is not None)
    root = entry.get('root')
    if root is None:
        root = (v[:, keep] * np.sqrt(w[keep])) @ v[:, keep].T
        _keep_root(entry, root)
    return root.copy()


#: the recent metric eigensystems by content, `metric_eigensystem`'s
_METRIC_ROOTS = OrderedDict()
_METRIC_ROOTS_LOCK = threading.Lock()


def metric_eigensystem(M):
    """{'w', 'v'} = `lapack_safe_eigh` of the symmetric metric M (and
    'root', once `aux_metric_sqrt` has formed it), read-only, kept by M's
    bytes: the same matrix gets the same arrays, so a repeat is the first
    call's bits without its eigendecomposition.

    The recent ones up to METRIC_ROOT_CACHE_BYTES are kept, the oldest
    dropped first; one larger than that is formed and not kept. The key is
    the content, not the objects that made it, so nothing goes stale when
    the geometry, the basis or the environment moves. Shared by threads (the
    simulated ranks), under a lock.
    """
    M = np.ascontiguousarray(M, dtype=float)
    key = (M.shape, hashlib.blake2b(M.data, digest_size=32).digest())
    with _METRIC_ROOTS_LOCK:
        entry = _METRIC_ROOTS.get(key)
        if entry is not None:
            _METRIC_ROOTS.move_to_end(key)
            return entry
    w, v = lapack_safe_eigh(M)
    for a in (w, v):
        a.setflags(write=False)
    entry = {'w': w, 'v': v, 'key': key}
    if 2 * v.nbytes <= METRIC_ROOT_CACHE_BYTES:
        with _METRIC_ROOTS_LOCK:
            entry = _METRIC_ROOTS.setdefault(key, entry)
            _trim_metric_roots()
    return entry


def _keep_root(entry, root):
    """Keep `aux_metric_sqrt`'s root beside its eigensystem."""
    root.setflags(write=False)
    with _METRIC_ROOTS_LOCK:
        if entry['key'] in _METRIC_ROOTS:
            entry.setdefault('root', root)
            _trim_metric_roots()


def _trim_metric_roots():
    """Drop the oldest eigensystems past METRIC_ROOT_CACHE_BYTES (the lock
    held)."""
    def size(e):
        return sum(e[k].nbytes for k in ('w', 'v', 'root') if k in e)
    total = sum(size(e) for e in _METRIC_ROOTS.values())
    while total > METRIC_ROOT_CACHE_BYTES and len(_METRIC_ROOTS) > 1:
        total -= size(_METRIC_ROOTS.popitem(last=False)[1])


def metric_eigenpairs(auxmol, environment=None, comm=None, numerics=None):
    """(w, Z, dressed): the eigensystem of V + vtilde (V where `environment`
    is None or dresses nothing) from LAPACK's dsyevr, which overwrites the
    metric and returns the eigenvectors Z beside it with workspace linear in
    naux. The one call `metric_root` and the root adjoints decompose an
    auxiliary metric with.

    comm: a communicator whose ranks share eigensolves
    (`shares_eigensolves`) makes this a collective: the metric is formed on
    rank 0 and solved by every rank together where `elpa_eigh` takes it
    (numerics.layout.shared_eigensolve_min, None: its default; its gauge),
    else by dsyevr on rank 0; the result is rank 0's, (None, None, False)
    elsewhere, and a failure to form the metric raises on every rank."""
    shared = shares_eigensolves(comm)
    rank = comm.Get_rank() if shared else 0
    V, dressed, failure = None, False, None
    if rank == 0:
        try:
            V = np.asfortranarray(auxmol.intor('int2c2e', aosym='s1'))
            kernel = (None if environment is None
                      else environment.aux_kernel(auxmol))
            dressed = kernel is not None
            if dressed:
                V += kernel
                del kernel
        except (RuntimeError, np.linalg.LinAlgError) as err:
            if not shared:
                raise
            failure = str(err)
    if shared:
        failure = broadcast(failure, comm)
        if failure is not None:
            raise RuntimeError(failure)
        solved = elpa_eigh(V, comm, numerics=numerics)
        if rank != 0:
            return None, None, False
        if solved is not None:
            return solved[0], solved[1], dressed
    w, Z = scipy.linalg.eigh(V, lower=True, overwrite_a=True,
                             check_finite=False, driver='evr')
    return w, Z, dressed


def metric_root(auxmol, environment=None, eigensystems=None, comm=None,
                numerics=None):
    """(V + vtilde)^1/2 in `aux_metric_sqrt`'s gauge, and the most bytes of
    (naux, naux) arrays it held at once: two, where `numpy.linalg.eigh` and
    that function's tail hold up to seven (three while it keeps Z).

    The eigenvectors Z of `metric_eigenpairs` are scaled to B = Z w^1/4
    over the kept spectrum and the root is B B^T. Another eigensolver than
    `aux_metric_sqrt`'s, so the same root to rounding, not its bits.

    eigensystems: a `MetricEigensystems` holding the root and its
    eigensystem for later calls on the same metric (the fit's adjoint): a
    root it holds is returned as it is, with the bytes it keeps of that
    metric (Z and the root, two), one it lacks is formed and kept there, the
    same bits either way. None forms the root and keeps nothing.

    comm, numerics: `metric_eigenpairs`'. Over ranks that share eigensolves
    this is a collective whose root and eigensystem are rank 0's (it reads
    and keeps `eigensystems` there) and (None, 0) elsewhere.
    """
    shared = shares_eigensolves(comm)
    first = not shared or comm.Get_rank() == 0
    kept = (eigensystems.get(auxmol, environment)
            if first and eigensystems is not None else None)
    if broadcast(kept is not None, comm) if shared else kept is not None:
        return ((kept[2], kept[1].nbytes + kept[2].nbytes) if first
                else (None, 0))
    w, Z, dressed = metric_eigenpairs(auxmol, environment,
                                      comm if shared else None, numerics)
    if Z is None:
        return None, 0
    held = 2 * Z.nbytes
    keep = metric_spectrum(w, dressed)
    B = Z if eigensystems is None else Z.copy(order='K')
    B *= np.sqrt(np.sqrt(np.where(keep, w, 0.0)))[None, :]
    root = B @ B.T
    if eigensystems is None:
        return root, max(held, B.nbytes + root.nbytes)
    del B
    eigensystems.put(auxmol, environment, w, Z, root)
    return root, max(held, 3 * root.nbytes)


class MetricEigensystems:
    """The eigensystems (w, Z) of an auxiliary metric V and of each dressed
    V + vtilde that `metric_root` formed a root from, with that root, on the
    rank that formed them (rank 0 of a row fit; empty elsewhere), so that
    the adjoint of the same fit reads them (`isdf_fit_adjoint`) instead of
    decomposing the same matrix again: they are the output of the call it
    would make, `metric_eigenpairs`, on the same matrix.

    Keyed by the environment object that dresses the metric (None: bare) at
    one auxiliary molecule; a molecule of other content is refused, since
    the metric is a function of the geometry. The arrays are read-only.
    """

    def __init__(self):
        self._molecule = None
        self._held = []

    def _check(self, auxmol):
        key = content_key(auxmol)
        if self._molecule is None:
            self._molecule = key
        elif key != self._molecule:
            raise ValueError('these metric eigensystems belong to another '
                             'auxiliary molecule (geometry or basis)')

    def put(self, auxmol, environment, w, Z, root):
        """Keep (w, Z) and the root of the metric dressed by `environment`."""
        self._check(auxmol)
        if self.get(auxmol, environment) is not None:
            raise ValueError(f'the metric of {environment!r} is held already')
        self._held.append((environment, _read_only(w), _read_only(Z),
                           _read_only(root)))

    def get(self, auxmol, environment):
        """(w, Z, root) of the metric dressed by `environment`, or None."""
        self._check(auxmol)
        for env, w, Z, root in self._held:
            if env is environment:
                return w, Z, root
        return None

    def nbytes(self):
        """The bytes this rank holds here."""
        return sum(w.nbytes + Z.nbytes + root.nbytes
                   for _, w, Z, root in self._held)


def metric_spectrum(w, dressed):
    """The eigenvalues w of an auxiliary metric that its square root keeps.

    Below `AUX_METRIC_ROOT_FLOOR` of the largest a direction is the numerical
    null space and is dropped. A dressed metric v + vtilde is still a
    positive kernel, so a negative eigenvalue past
    `AUX_METRIC_INDEFINITE_TOL` is refused.
    """
    if dressed and w.min() < -AUX_METRIC_INDEFINITE_TOL * w.max():
        raise RuntimeError(
            f"the screened auxiliary metric v + vtilde is indefinite "
            f"(smallest eigenvalue {w.min():.3e}): the reaction field "
            f"over-screens the bare interaction. Check eps and the cavity "
            f"(lebedev_order / vdw_scale).")
    return w > AUX_METRIC_ROOT_FLOOR * w.max()


def _ri_density_projections(mol, auxmol, orbitals, comm=None):
    """(P|pp) of the density |phi_p|^2 of each column of `orbitals`, the
    three-centre integrals streamed over auxiliary shell blocks. Over the
    ranks of `comm` each rank takes every size-th block, makes its rows and
    sends them to rank 0, which alone holds the whole (naux, n) and returns
    it; every other rank holds its own rows only and returns None (the one
    rank that solves the fit reads it, `orbital_density_residual`). Each row
    is made on one rank and travels verbatim, so rank 0 holds the
    one-process bits at any rank count."""
    nao, n = orbitals.shape
    offs = auxmol.ao_loc_nr()
    per_function = max(1, THREE_CENTER_BLOCK_BYTES // (8 * nao * nao))
    many = comm is not None and comm.Get_size() > 1
    rank, size = (comm.Get_rank(), comm.Get_size()) if many else (0, 1)
    runs = list(shell_runs(offs, per_function))
    owner = [block % size for block in range(len(runs))]
    mine = [block for block in range(len(runs)) if owner[block] == rank]
    rows = sum(int(offs[runs[b][1]] - offs[runs[b][0]]) for b in mine)
    own = np.zeros((rows, n))
    r0 = 0
    for block in mine:
        s0, s1 = runs[block]
        g = df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1',
                             shls_slice=(0, mol.nbas, 0, mol.nbas, s0, s1))
        g = g.reshape(nao, nao, -1)
        for q in range(g.shape[2]):
            own[r0 + q] = np.einsum('mp,mp->p', orbitals,
                                    g[:, :, q] @ orbitals)
        r0 += g.shape[2]
        g = None
    if not many:
        return own
    width = [sum(int(offs[runs[b][1]] - offs[runs[b][0]])
                 for b in range(len(runs)) if owner[b] == r)
             for r in range(size)]
    empty = np.empty((0, n))
    send = [own if r == 0 else empty for r in range(size)]
    shapes = [(width[r], n) if rank == 0 else (0, n) for r in range(size)]
    got = exchange_blocks(send, shapes, comm)
    own = send = None
    if rank != 0:
        return None
    out = np.empty((auxmol.nao_nr(), n))
    for r in range(size):
        r0 = 0
        for block in range(len(runs)):
            if owner[block] != r:
                continue
            s0, s1 = runs[block]
            c0, c1 = int(offs[s0]), int(offs[s1])
            out[c0:c1] = got[r][r0:r0 + c1 - c0]
            r0 += c1 - c0
    return out


def residual_solve_bytes(naux, norb, root_formed, dressed=False):
    """Bytes the one rank that solves `orbital_density_residual`'s RI fit
    allocates: the metric V, factorized in place, and with `root_formed` its
    eigensystem, root and the root's copy (`aux_metric_sqrt`), naux^2 each,
    and with `dressed` the environment's kernel and V + vtilde, two more;
    the projections, solved in place, the RI factors and the fitted ones,
    (naux, norb) each."""
    squares = 1 + (3 if root_formed else 0) + (2 if dressed else 0)
    return 8 * (squares * naux * naux + 3 * naux * norb)


def orbital_density_residual(mol, auxmol, orbitals, X_ao, D, root=None,
                             fitted=None, comm=None, environment=None):
    """(relative, absolute) Coulomb-norm error of the separable-RI factors on
    the density |phi_p|^2 of each column of `orbitals` (AO coefficients):

        B_p^ISDF = D^T (X_ao phi_p)^2,   B_p^RI = root V^-1 (P|pp)
        absolute = ||B_p^ISDF - B_p^RI||^2 (Ha)
        relative = absolute / ||B_p^RI||^2

    against the RI-V fit on the same auxiliary basis, the target of the
    Duchemin-Blase estimator (J. Chem. Phys. 150, 174120 (2019), eq 6). The fit
    is made on AO-pair densities, so a near-null AO combination of overlap
    eigenvalue w, which enters an S-normalized orbital with a coefficient up to
    w^-1/2, carries the fit's AO-pair error into the orbital density amplified
    by up to 1/w. root: the metric root D was formed with (the bare
    `aux_metric_sqrt` when None; a dressed one for D in a continuum).
    environment: in place of root, the environment whose dressed root D was
    formed with, `aux_metric_sqrt(auxmol, environment)` formed on the solving
    rank alone (a caller over ranks then forms no root of its own); one of
    root and environment, not both.
    fitted: B_p^ISDF already formed, (naux, norb), by a caller that holds the
    factors as grid rows and has summed them over the ranks
    (`refuse_unrepresented_factors`); X_ao and D are not read then.
    comm: divides the three-centre pass of B_p^RI over its ranks. The fit
    itself, V^-1 on the (naux, naux) metric, is solved once, on rank 0 with
    its node's CPUs (`on_root_with_node_cpus`), and its residuals are rank
    0's on every rank: the other ranks form no metric, and the result is the
    serial one's bits at any rank count. root, environment and fitted are
    read on rank 0 only. Before it allocates, that rank's working set
    (`residual_solve_bytes`) is held against `mol.max_memory`; past it every
    rank raises MemoryError, none dies in the allocation.
    """
    if root is not None and environment is not None:
        raise ValueError('orbital_density_residual takes the metric root or '
                         'the environment it is formed with, not both')
    orbitals = np.asarray(orbitals, float)
    out = _ri_density_projections(mol, auxmol, orbitals, comm)

    def solve():
        naux, norb = out.shape
        need = residual_solve_bytes(naux, norb, root is None,
                                    environment is not None)
        if need / 1e6 > mol.max_memory:
            return (f'the RI fit of the orbital-density check needs '
                    f'{need / 1e6:.1f} MB on the one rank that solves it '
                    f'(naux {naux}: the metric {8e-6 * naux * naux:.1f} MB'
                    f'{", its eigensystem and root three more" if root is None else ""}'
                    f'; {norb} orbitals: three (naux, norb) arrays), above '
                    f'max_memory {mol.max_memory:.1f} MB. Give the job more '
                    f'memory per rank (fewer ranks per node), or raise '
                    f'max_memory where the node holds it.')
        V = auxmol.intor('int2c2e', aosym='s1')
        r = aux_metric_sqrt(auxmol, environment, V=V) if root is None \
            else root
        b_ri = r @ scipy.linalg.solve(V, out, assume_a='pos',
                                      overwrite_a=True, overwrite_b=True)
        del V
        b_fit = D.T @ (X_ao @ orbitals) ** 2 if fitted is None else fitted
        absolute = ((b_fit - b_ri) ** 2).sum(axis=0)
        return absolute / (b_ri ** 2).sum(axis=0), absolute

    many = comm is not None and comm.Get_size() > 1
    result = broadcast(on_root_with_node_cpus(solve, comm), comm) if many \
        else solve()
    if isinstance(result, str):
        raise MemoryError(result)
    return result


def represented_span(mol, auxmol, X_ao, D, root=None,
                     tol=ISDF_DENSITY_RESIDUAL_TOL,
                     floor=ISDF_SPAN_OVERLAP_FLOOR):
    """(basis, record): the AO directions the separable-RI factors represent.

    basis: (nao, m), the S-normalized overlap eigenfunctions u / sqrt(w) whose
    densities the fit misses by at most `tol` (relative,
    `orbital_density_residual`) and whose eigenvalue w exceeds `floor`, so
    basis^T S basis = 1. A mean field solved in it (`isdf_jk.solve_in_span`)
    holds no orbital that reaches a direction the factors miss. The floor drops
    near-null eigenfunctions whose own density happens to fit: products of two
    of them, with coefficients near w^-1/2, still do not.
    record: counts kept and dropped, the smallest kept and largest dropped
    eigenvalue.

    The span is set by the grid and its radii, not by the basis alone: at the
    same counts two radii rows of one basis can differ by two orders of
    magnitude on these directions, and a denser row can do worse.
    """
    w, U = np.linalg.eigh(mol.intor('int1e_ovlp'))
    phi = U / np.sqrt(w)
    rel, _ = orbital_density_residual(mol, auxmol, phi, X_ao, D, root)
    keep = (rel <= tol) & (w > floor)
    record = {'n_kept': int(keep.sum()), 'n_dropped': int((~keep).sum()),
              'smallest_kept_eigenvalue': float(w[keep].min()),
              'largest_dropped_eigenvalue':
                  float(w[~keep].max()) if (~keep).any() else 0.0,
              'tol': float(tol), 'floor': float(floor)}
    return phi[:, keep], record


def unrepresented_remedy(solvent):
    """What applies where the factors miss orbital densities: in the gas
    phase the density-fitted route in the full basis (a DF mean field and
    solve_bse_df), which has no such directions to miss; in a solvent, whose
    run has no density-fitted realization (it is refused there), a finer
    parent grid (a larger `pivot_points`, or a denser radii row)."""
    if solvent:
        return ('In a solvent the density-fitted realization is not '
                'available (it is gas-phase only): use a finer parent grid '
                '(a larger pivot_points, or a denser radii row).')
    return ('In the gas phase run the density-fitted route in the full '
            'basis (a DF mean field and solve_bse_df), which has no such '
            'directions to miss.')


def refuse_unrepresented_orbitals(mol, auxmol, mo_coeff, X_ao, D, root=None,
                                  tol=ISDF_ORBITAL_RESIDUAL_TOL, fitted=None,
                                  nocc=None, comm=None, environment=None,
                                  solvent=None):
    """Refuse orbitals whose densities the separable-RI factors miss by more
    than `tol` (relative, `orbital_density_residual`); returns the residuals
    (relative, absolute) when every orbital passes.

    Those orbitals carry near-null AO combinations with large coefficients,
    and a BSE kernel built on them binds spurious pairs below the gap or turns
    (A - B) indefinite with no other sign. A larger grid is no remedy (a
    denser row of the same radii table can represent these directions worse),
    and no span is cut by refusal (the 1e-3 span moves PXZ-TRZ aug-cc-pVDZ T1
    by -29 and dEST by +30 meV against DF in the full basis): the molecule
    runs on the density-fitted route in the full basis.

    The refusal (`UnrepresentedOrbitals`) names the refused orbitals, worst
    first (occupied or virtual where `nocc` is given), with each one's
    residual and coefficient norm. fitted, comm, environment:
    `orbital_density_residual`'s. solvent: whether the run screens, which
    picks the remedy the refusal names (`unrepresented_remedy`); None reads
    it from `environment` (gas where there is none). A metric root says
    nothing about it: the bare root of a gas-phase run is a root too.
    """
    rel, absolute = orbital_density_residual(mol, auxmol, mo_coeff, X_ao, D,
                                             root, fitted=fitted, comm=comm,
                                             environment=environment)
    if comm is not None and comm.Get_size() > 1:
        # one verdict: rank 0's residuals on every rank
        rel, absolute = lockstep((rel, absolute), comm)
    bad = np.flatnonzero(rel > tol)
    if bad.size:
        bad = bad[np.argsort(-rel[bad], kind='stable')]
        norms = np.linalg.norm(mo_coeff, axis=0)

        def kind(p):
            return ('' if nocc is None else
                    ' occupied' if p < nocc else ' virtual')

        named = ', '.join(f'{int(p)}{kind(p)} ({rel[p]:.3g}, |C| '
                          f'{norms[p]:.3g})'
                          for p in bad[:ISDF_REFUSED_ORBITALS_NAMED])
        more = ('' if bad.size <= ISDF_REFUSED_ORBITALS_NAMED else
                f' and {bad.size - ISDF_REFUSED_ORBITALS_NAMED} more')
        dressed = (bool(solvent) if solvent is not None else
                   environment is not None
                   and getattr(environment, 'screens', True))
        raise UnrepresentedOrbitals(
            f'the separable-RI factors do not represent {bad.size} of '
            f'{rel.size} orbital densities (relative Coulomb residual above '
            f'{tol:g}; worst orbital {int(bad[0])}: {rel[bad[0]]:.3g}, '
            f'coefficient norm {norms[bad[0]]:.3g}; summed error '
            f'{absolute[bad].sum():.3g} Ha). Refused orbitals (residual, '
            f'coefficient norm): {named}{more}. Their near-null AO '
            f'combinations are beyond the fit, and a BSE on them binds '
            f'spurious pairs. {unrepresented_remedy(dressed)} The basis is '
            f'never cut by refusal. The bound ISDF_ORBITAL_RESIDUAL_TOL is a '
            f'bar, not a keyword.',
            [int(p) for p in bad], rel)
    return rel, absolute


def refuse_unrepresented_factors(mol, auxmol, mo_coeff, x_mo, d, root=None,
                                 tol=ISDF_ORBITAL_RESIDUAL_TOL, nocc=None,
                                 comm=None, environment=None, solvent=None):
    """`refuse_unrepresented_orbitals` on the factors as a chain or a front
    end holds them: X_mo = X_ao C of `mo_coeff` and D in the gauge of the
    metric root `root` (bare when None), whole (replicated over `comm`), or
    this rank's grid rows of both as `SlicedFactors` (d None reads x_mo's D).
    The fitted densities D^T X_mo^2 are summed over the grid rows in tiles,
    and over the ranks where the factors are rows; the three-centre pass of
    the RI densities is divided over `comm` (the factors' own where they are
    rows); the verdict is rank 0's on every rank. environment: in place of
    root, as `orbital_density_residual` takes it (the dressed root formed on
    rank 0 alone). solvent: `refuse_unrepresented_orbitals`'.
    """
    rows = is_sliced(x_mo)
    if rows:
        comm = x_mo.comm
        d = x_mo.D if d is None else d
        x_mo = x_mo.X_mo
    if is_sliced(d):
        d = d.D
    x_mo, d = np.asarray(x_mo), np.asarray(d)
    fitted = np.zeros((d.shape[1], x_mo.shape[1]))
    for r0 in range(0, len(x_mo), ISDF_FITTED_DENSITY_ROWS):
        r1 = r0 + ISDF_FITTED_DENSITY_ROWS
        fitted += d[r0:r1].T @ x_mo[r0:r1] ** 2
    if rows:
        reduce_sum(fitted, comm)
    return refuse_unrepresented_orbitals(mol, auxmol, mo_coeff, None, None,
                                         root=root, tol=tol, fitted=fitted,
                                         nocc=nocc, comm=comm,
                                         environment=environment,
                                         solvent=solvent)


def fit_error_coulomb(mol, auxmol, coords, M=None, numerics=None):
    """Their eq 10 objective: ||F^RS(rho) - F^V(rho)|| in the Coulomb metric,
    which is what the grid radii are optimized against.
    """
    D, F = build_D_F(mol, auxmol, coords, numerics=numerics)
    if M is None:
        M = fit_M(D, F, numerics)
    V = auxmol.intor('int2c2e', aosym='s1')
    R = M @ D - F                                        # (naux, nrho)
    return float(np.sqrt(np.einsum('br,bc,cr->', R, V, R)))


# ---------------------------------------------------------------------------
# Offline, per-element grid optimization (their eq 10)
# ---------------------------------------------------------------------------
#
# "The optimized {rk} sets are generated for isolated atoms, once for every
# chemical species and their associated atomic basis sets. These atomic grids
# are then duplicated according to the molecule geometry."
#
# Structure: each Lebedev sub-shell is replicated at its own set of radii, so
# the cheap 6-point A1 shell can afford many radial samples while the 24-point
# B1 shell gets few. Giving every shell the same radii wastes most of the
# budget on B1 and needs 5-20x the auxiliary basis size; with per-shell counts
# the target is ~3x.
#
# The only variables are the number of radii per shell (fixed by the caller,
# since it sets the grid size) and their lengths (optimized here).


#: Order of the sub-shells in the flat optimization vector. One spelling: a
#: gradient concatenated in a different order is silently a different variable.
SHELL_ORDER = ('A1', 'A2', 'A3', 'B1')


def shell_tuple(per_shell):
    """{shell: count} as a tuple in `SHELL_ORDER`."""
    return tuple(int(per_shell[sh]) for sh in SHELL_ORDER)


def radii_from_flat(x, counts):
    out, i = {}, 0
    for name in SHELL_ORDER:
        n = counts.get(name, 0)
        if n:
            out[name] = np.exp(x[i:i + n])
            i += n
    return out


def flat_from_radii(radii):
    return np.concatenate([np.log(radii[n]) for n in SHELL_ORDER
                           if n in radii and len(np.atleast_1d(radii[n]))])


def collapsed_shells(shell_radii, floor=ISDF_RADII_MIN_GAP):
    """[(sub-shell, r_lo, r_hi)] for every pair of neighbouring radii of one
    sub-shell closer than `floor` (relative, r_hi / r_lo - 1): shells the fit
    cannot tell apart (ISDF_RADII_MIN_GAP says why), empty for a sound grid.
    A gap at the floor to 1e-9 relative is at the floor (`SeparatedRadii`
    places gaps exactly there, to round-off)."""
    out = []
    for name, rs in shell_radii.items():
        r = np.sort(np.atleast_1d(np.asarray(rs, float)))
        for lo, hi in zip(r[:-1], r[1:]):
            if hi < lo * (1.0 + floor) * (1.0 - 1e-9):
                out.append((name, float(lo), float(hi)))
    return out


class ResolvabilityWarp:
    """The coordinate t(ln r) in which `SeparatedRadii` keeps its floor:
    dt/d ln r = min(1, sqrt(a(r) / ISDF_RADII_RESOLVABILITY_REF)), a(r) the
    pair coefficient of ISDF_RADII_MIN_GAP (1 - c = a delta^2 for two points
    on one ray at r and r(1 + delta)), measured on the isolated atom `atom`
    with its fit set `auxatom` over [r_lo, r_hi] Bohr. A gap of
    ln(1 + floor) in t is the floor where shells resolve as well as valence
    shells and proportionally wider where they resolve worse (near the
    nucleus, in a diffuse tail), never narrower. Identity where a >= ref.

    a is measured at `n` log-spaced radii at delta = 1e-2 (the quadratic
    regime: 1e-3 and 1e-2 agree to 3 % on carbon), log-interpolated
    monotonically (PCHIP) and integrated; `fwd`, `inv` and `dinv` are PCHIP
    maps of the integral and its inverse, so `inv` is smooth and its
    derivative is the one `SeparatedRadii.chain` uses."""

    DELTA = 1e-2

    def __init__(self, atom, auxatom, r_lo, r_hi, n=61, numerics=None):
        from scipy.interpolate import PchipInterpolator
        x = np.linspace(np.log(r_lo), np.log(r_hi), n)
        r = np.exp(x)
        ray = np.array([1.0, 0.0, 0.0])
        pts = np.concatenate([np.outer(r, ray), np.outer(r * (1 + self.DELTA), ray)])
        D = np.asarray(build_D_F(atom, auxatom, pts, numerics=numerics)[0])
        a_, b_ = D[:n], D[n:]
        c = np.einsum('ij,ij->i', a_, b_) / (np.linalg.norm(a_, axis=1)
                                             * np.linalg.norm(b_, axis=1))
        a = np.maximum(1.0 - c, 1e-300) / self.DELTA ** 2
        self.a = dict(zip(map(float, r), map(float, a)))
        log_s = PchipInterpolator(x, np.minimum(
            0.0, 0.5 * np.log(a / ISDF_RADII_RESOLVABILITY_REF)))
        xf = np.linspace(x[0], x[-1], 20 * (n - 1) + 1)
        sf = np.exp(log_s(xf))
        tf = np.concatenate([[0.0], np.cumsum(0.5 * (sf[1:] + sf[:-1]) * np.diff(xf))])
        tf = tf + x[0]              # t(ln r_lo) = ln r_lo
        self._fwd = PchipInterpolator(xf, tf)
        self._inv = PchipInterpolator(tf, xf)
        self._dinv = self._inv.derivative()
        self.x_lo, self.x_hi = float(x[0]), float(x[-1])

    def _check(self, x):
        if np.any(np.asarray(x) < self.x_lo - 1e-12) or np.any(np.asarray(x) > self.x_hi + 1e-12):
            raise ValueError('a radius outside the range the warp was measured on')

    def fwd(self, lnr):
        self._check(lnr)
        return self._fwd(lnr)

    def inv(self, t):
        return self._inv(t)

    def dinv(self, t):
        return self._dinv(t)


class SeparatedRadii:
    """The radii search's variables: per sub-shell, sorted radii in
    [r_min, r_max] with neighbouring radii at least a factor 1 + floor apart,
    as an unconstrained vector, so no descent can reach a collapsed grid.

    For a sub-shell of n radii, with t = ln r (or `warp`'s t(ln r),
    `ResolvabilityWarp`), L = t(r_max) - t(r_min), g = ln(1 + floor) and the
    slack S = L - (n - 1) g shared out by a softmax over n + 1 bins (the last
    one fixed at weight exp(0), the headroom under r_max):

        t_j = t(r_min) + j g + S sum_{k <= j} p_k,   p = softmax(w, 0).

    Every vector decodes to a grid inside the box with every gap >= floor in
    t, so >= floor in r where the warp is the identity and wider where it is
    not; `encode` maps a grid back (radii sorted, clipped into the box, gaps
    below the floor widened), `chain` turns dF/d ln r into dF/dw.
    """

    #: bound on |w|: keeps exp(w) finite; exp(-40) of the slack is 0 to
    #: double precision, so the bound is never what sets a radius
    W_BOUND = 40.0

    def __init__(self, shell_counts, r_min, r_max, floor=ISDF_RADII_MIN_GAP, warp=None):
        self.counts = {n: int(shell_counts.get(n, 0)) for n in SHELL_ORDER
                       if int(shell_counts.get(n, 0))}
        self.warp = warp
        self.lo = float(self._t(np.log(r_min)))
        self.L = float(self._t(np.log(r_max))) - self.lo
        self.g = np.log1p(floor)
        for name, n in self.counts.items():
            if (n - 1) * self.g >= self.L:
                raise ValueError(
                    f'{n} {name} radii cannot be {floor:g} apart (relative'
                    + (', resolvability-weighted' if warp is not None else '')
                    + f') in [{r_min:g}, {r_max:g}] Bohr: widen the box or ask '
                    f'for fewer radii')
        self.size = sum(self.counts.values())

    def _t(self, lnr):
        return lnr if self.warp is None else self.warp.fwd(lnr)

    def _lnr(self, t):
        return t if self.warp is None else self.warp.inv(t)

    @property
    def bounds(self):
        return [(-self.W_BOUND, self.W_BOUND)] * self.size

    def _split(self, x):
        out, i = {}, 0
        for name, n in self.counts.items():
            out[name] = np.asarray(x[i:i + n], float)
            i += n
        return out

    def _p(self, w):
        z = np.append(w, 0.0)
        e = np.exp(z - z.max())
        return e / e.sum()

    def _tj(self, w):
        n = len(w)
        p = self._p(w)
        S = self.L - (n - 1) * self.g
        # never past the box's end in t by round-off
        return np.minimum(self.lo + np.arange(n) * self.g + S * np.cumsum(p[:n]),
                          self.lo + self.L), p, S

    def decode(self, x):
        """{sub-shell: sorted radii} of the vector `x`."""
        return {name: np.exp(self._lnr(self._tj(w)[0]))
                for name, w in self._split(x).items()}

    def encode(self, shell_radii):
        """The vector of `shell_radii` ({sub-shell: radii}), sorted and
        clipped into the box, gaps below the floor widened."""
        x = []
        eps = 1e-12
        lo_r, hi_r = self._lnr(self.lo), self._lnr(self.lo + self.L)
        for name, n in self.counts.items():
            r = np.sort(np.atleast_1d(np.asarray(shell_radii[name], float)))
            if len(r) != n:
                raise ValueError(f'{name}: {len(r)} radii, {n} expected')
            S = self.L - (n - 1) * self.g
            lr = np.clip(self._t(np.clip(np.log(r), lo_r, hi_r)) - self.lo, 0.0, self.L)
            q = np.empty(n + 1)
            q[0] = lr[0]
            q[1:n] = np.diff(lr) - self.g
            q = np.maximum(q, eps * S)
            q[n] = max(S - q[:n].sum(), eps * S)
            p = q / q.sum()
            x.append(np.log(p[:n]) - np.log(p[n]))
        return np.concatenate(x) if x else np.zeros(0)

    def chain(self, x, d_lnr):
        """dF/dx from dF/d ln r ({sub-shell: per sorted radius})."""
        out = []
        for name, w in self._split(x).items():
            t, p, S = self._tj(w)
            gl = np.asarray(d_lnr[name], float)
            if self.warp is not None:
                gl = gl * self.warp.dinv(t)          # dF/dt = dF/d ln r d ln r/dt
            # d t_j / d p_k = S for k <= j: dF/dp_k = S sum_{j >= k} gl_j
            gp = np.append(S * np.cumsum(gl[::-1])[::-1], 0.0)
            gz = p * (gp - p @ gp)          # softmax Jacobian
            out.append(gz[:len(w)])
        return np.concatenate(out) if out else np.zeros(0)


#: Radial shapes for the multi-start search, as (lo, hi, curvature) triples.
#: The objective is multi-modal and start diversity is what helps. One descent
#: per shape, carbon/cc-pVDZ at 148 counts, the first six:
#:
#:     7.59e-02   4.50e-04   3.03e-03   1.03e-01   1.47e-02   2.61e-02
#:
#: Shape 0 is the plain geometric ladder, so n_start=1 is a single descent,
#: the worst of the six.
_START_SHAPES = ((2.0, 0.80, 1.00), (1.0, 0.80, 1.00), (4.0, 0.80, 1.00),
                 (0.5, 0.80, 1.00), (2.0, 0.50, 1.00), (2.0, 1.00, 1.00),
                 (2.0, 0.80, 1.60), (2.0, 0.80, 0.62), (1.0, 0.50, 1.60),
                 (4.0, 1.00, 0.62), (0.5, 0.50, 1.30), (8.0, 0.80, 0.80),
                 (1.5, 0.65, 1.90), (3.0, 0.90, 0.45), (0.8, 0.75, 1.15),
                 (6.0, 0.60, 1.45))


def start_radii(counts, r_min, r_max, k):
    """Starting radii for descent `k`: a geometric ladder, warped.

    r_i = lo (hi/lo)^((i/(n-1))^p), so p > 1 crowds the samples inwards where
    the co-density is largest and p < 1 pushes them out. Cycles the table if
    more starts are asked for than it holds.
    """
    lo_f, hi_f, p = _START_SHAPES[k % len(_START_SHAPES)]
    lo, hi = r_min * lo_f, r_max * hi_f
    out = {}
    for name, n in counts.items():
        if not n:
            continue
        t = np.zeros(1) if n == 1 else np.linspace(0.0, 1.0, n)
        out[name] = lo * (hi / lo) ** (t ** p)
    return out


#: Radial search box per element, Bohr, for a multi-start search. The single
#: geometric descent searches in `SINGLE_DESCENT_R_MAX`, the box every cached
#: and shipped grid was searched in. Second-row values are measured: benzene's 23x exchange gain was
#: found at 5.0, and widening to 16 made it worse. Magnesium's density reaches
#: ~14 Bohr (its fit error is flat in point count and 8x better at 16, radii
#: out to 13.7; Mg(OH)2 exchange error 0.72 -> 0.19 mHa/atom); the other
#: diffuse-valence elements (groups 1-2, period 3) are given the same prior
#: without a measurement of their own. Published carbon's largest A1 radius,
#: 5.295, already lies outside the single-descent box.
ELEMENT_R_MAX = {'H': 5.0, 'He': 5.0,
                 'B': 5.0, 'C': 5.0, 'N': 5.0, 'O': 5.0, 'F': 5.0, 'Ne': 5.0,
                 'Li': 16.0, 'Be': 16.0, 'Na': 16.0, 'Mg': 16.0,
                 'K': 20.0, 'Ca': 20.0,
                 'Al': 12.0, 'Si': 12.0, 'P': 12.0, 'S': 12.0, 'Cl': 12.0,
                 'Ar': 12.0}


def search_r_max(element, n_start=1, r_max=None):
    """The box a radii search runs in: explicit, SINGLE_DESCENT_R_MAX for one descent, else per element."""
    if r_max is not None:
        return float(r_max)
    return SINGLE_DESCENT_R_MAX if n_start == 1 else ELEMENT_R_MAX.get(element, 12.0)


RADII_TABLE_SCHEMA = 2


def shipped_radii():
    """The radii table: one row per grid a caller can ask for.

    Optimized atomic radii travel with the source, not in a scratch cache:
    `optimize_atomic_radii`'s on-disk cache is gitignored and the optimizer is
    a local descent whose result is not reproducible (see the note on the
    cache below), so without the table a clean checkout lands on other grids
    (BSE roots moved by 6.5-8.7 meV
    between a populated and an empty cache). The table does not make a bad
    grid good, which is why each row carries the `fit_error` and the
    `score_mHa_per_atom` it was accepted at: a fit error approaching 1 is a
    fit that has failed, not a grid that is merely coarse.

    Rows are keyed on the physics (`element|basis|auxbasis|A1,A2,A3,B1`) and
    nothing else. The optimizer recipe that found a grid (`n_start`, `r_max`)
    is recorded per row under `optimizer` but is not part of the key: it is
    how a grid was found, not what was asked for.

    Returns {key: row}; use `shipped_radii_lookup` rather than indexing.
    """
    path = os.path.join(os.path.dirname(__file__), 'data', 'optimized_radii.json')
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        raw = json.load(fh)
    schema = raw.get('schema')
    if schema != RADII_TABLE_SCHEMA:
        raise ValueError(
            f'{path} declares schema {schema!r}, and this code reads '
            f'{RADII_TABLE_SCHEMA}. A pre-consolidation table is keyed on the '
            f'optimizer recipe as well as the physics, so reading it here '
            f'would miss on every lookup and silently re-optimize instead.')
    return raw['rows']


def single_basis_name(basis):
    """The one basis name a whole molecule carries, for a per-basis setting.

    Accuracy levels are defined per basis name; a dict whose elements all name
    the same set is that set, and a genuinely mixed one has no level.
    """
    if not isinstance(basis, dict):
        return str(basis).strip().lower()
    names = {element_basis_name(basis, el) for el in basis}
    if len(names) != 1:
        raise ValueError(f'accuracy levels are defined per basis name, and this '
                         f'per-element basis mixes {sorted(names)}; pass four '
                         f'explicit shell counts instead.')
    return names.pop()


def validated_levels(basis):
    """{level: counts} validated at `basis`. Levels are defined per basis
    name; a per-element basis has a level where every set it names has that
    level at the same four counts (aug-cc-pVDZ and cc-pVDZ agree at G1-G3),
    so each element takes its own table row at one count tuple. A level whose
    counts differ between the sets is absent: no one grid is that level."""
    if not isinstance(basis, dict):
        return ISDF_GRID_ACCURACY.get(single_basis_name(basis), {})
    tables = [ISDF_GRID_ACCURACY.get(element_basis_name(basis, el), {})
              for el in basis]
    return {level: counts for level, counts in tables[0].items()
            if all(t.get(level) == counts for t in tables[1:])}


def shipped_key(element, basis, auxbasis, counts):
    """Table key: the physics, and nothing about how the grid was found."""
    return (f'{pure_element(element)}|{element_basis_name(basis, element)}|'
            f'{element_basis_name(auxbasis, element)}|') + \
           ','.join(str(int((counts or {}).get(name, 0))) for name in SHELL_ORDER)


def _tabulated_counts(element, basis, auxbasis):
    """The count tuples the table holds for this atom, with their point counts.

    What a caller needs when its own tuple missed: the miss is almost always a
    tuple nobody ever optimized rather than a corrupt table.
    """
    out = []
    auxbasis = element_auxbasis(element, basis, auxbasis)
    for key, row in shipped_radii().items():
        el, bas, aux, counts = key.split('|')
        if (el, bas, aux) != (pure_element(element), element_basis_name(basis, element),
                              element_basis_name(auxbasis, element)):
            continue
        out.append((row['points'], f'({counts}) {row["points"]} pts'
                                   + ('' if row.get('gated', True)
                                      else ' [ungated]')))
    return [text for _, text in sorted(out)] or 'none for this element and basis'


def shipped_radii_lookup(element, basis, auxbasis, counts):
    """(radii, fit_error, origin) from the table, or None.

    `origin` comes back because it is part of the grid, not of the recipe: a
    row carrying it places one extra point at the nucleus, so honouring the
    radii while dropping the flag builds a 306-point grid where the row
    describes a 307-point one. Only the transcribed Duchemin & Blase rows set
    it, and they are the rows most likely to be asked for by someone
    reproducing a published number.
    """
    auxbasis = element_auxbasis(element, basis, auxbasis)
    row = shipped_radii().get(shipped_key(element, basis, auxbasis, counts))
    if row is None:
        return None
    return ({k: np.array(v) for k, v in row['radii'].items()},
            row['fit_error'], bool(row.get('origin', False)))


#: The table row a grid lookup reads, as the resolved grid names it: the
#: basis, its auxiliary set and the shell counts. Built once by the caller
#: that resolved the grid from the run's `Numerics` (`resolve_grid`,
#: `atomic_grid`, ...), so the counts never travel apart from their row.
GridKey = namedtuple('GridKey', 'basis auxbasis counts')


def core_filled(z, shell_radii):
    """One sub-shell's radii `shell_radii` with the core of an element of charge `z`
    filled in: an innermost radius ISDF_CORE_R_INNER_Z / z, and inside
    ISDF_CORE_R_OUTER every gap between neighbours wider than a factor
    ISDF_CORE_RATIO split into equal log steps no wider than it. The row's
    own radii are kept (the shipped Br def2-TZVPP row has no radius between
    0.057 and 0.22 Bohr on A1, where its n = 2 shell is)."""
    r = np.sort(np.atleast_1d(np.asarray(shell_radii, dtype=float)))
    r_in = ISDF_CORE_R_INNER_Z / float(z)
    knots = np.unique(np.concatenate([[r_in], r[r > r_in]]))
    out = [knots[:1]]
    for a, b in zip(knots[:-1], knots[1:]):
        if a < ISDF_CORE_R_OUTER and b / a > ISDF_CORE_RATIO * (1 + 1e-12):
            n = int(np.ceil(np.log(b / a) / np.log(ISDF_CORE_RATIO)))
            out.append(np.exp(np.linspace(np.log(a), np.log(b), n + 1))[1:])
        else:
            out.append([b])
    return np.concatenate(out)


def analog_row(analog, key):
    """(radii, fit_error, origin) of `analog`'s row at the counts of `key`
    (a `GridKey`): at its basis (with that basis's paired auxiliary set, not
    the key's) where the table holds one, else at another basis with the
    same counts -- the same augmentation first, then by name
    -- since the counts set the grid's resolution and the basis only tunes
    it; None where no basis holds the analog at these counts."""
    basis, counts = key.basis, key.counts
    want = ','.join(str(int((counts or {}).get(n, 0))) for n in SHELL_ORDER)
    held = sorted({key.split('|')[1] for key in shipped_radii()
                   if key.split('|')[0] == analog and key.split('|')[3] == want})
    aug = basis.startswith('aug-')
    order = sorted(held, key=lambda b: (b != basis, b.startswith('aug-') != aug, b))
    for b in order:
        hit = shipped_radii_lookup(analog, b, paired_auxbasis(b), counts)
        if hit is not None:
            return hit
    return None


def heavy_element_grid(element, key):
    """(radii, fit_error, origin) of an element past argon (Z >
    ISDF_HEAVY_Z), or None where neither it nor its analog has a row: the
    table's row at `key` (a `GridKey`), else its analog's (ISDF_HEAVY_ANALOG) scaled by
    the ratio of their Bragg radii. Its core is filled in the pivot parent
    (`core_filled`, `ao_product_fit.parent_layout`), not here: on a fit over
    every point of the grid the core shells make the fit ill-conditioned
    (selenoformaldehyde collapses, CBr2S +187 mHa), where the pivot keeps a
    well-conditioned subset of them."""
    from pyscf.data import elements as pyscf_elements
    from pyscf.data.radii import BRAGG
    el = pure_element(element)
    z = pyscf_elements.charge(el)
    hit = shipped_radii_lookup(element, *key)
    if hit is None:
        analog = ISDF_HEAVY_ANALOG.get(el)
        if analog is None:
            return None
        base = analog_row(analog, key._replace(
            basis=element_basis_name(key.basis, element)))
        if base is None:
            return None
        scale = BRAGG[z] / BRAGG[pyscf_elements.charge(analog)]
        hit = ({k: scale * np.asarray(v, dtype=float) for k, v in base[0].items()},
               base[1], base[2])
    return hit


def grid_row(element, key):
    """(radii, fit_error, origin) of the atomic grid an element takes at
    `key` (a `GridKey`: basis, auxbasis, counts), or None: the table's row up to argon, the
    core-extended grid of `heavy_element_grid` past it. Every grid builder
    reads this; `shipped_radii_lookup` is the table alone."""
    from pyscf.data import elements as pyscf_elements
    if pyscf_elements.charge(pure_element(element)) > ISDF_HEAVY_Z:
        return heavy_element_grid(element, key)
    return shipped_radii_lookup(element, *key)


def atomic_grid(element, basis, auxbasis=None, counts=None):
    """The one lookup for a tabulated atomic grid. Returns (radii, origin).

    What a grid builder needs, as opposed to `optimize_atomic_radii`, which is
    the optimizer and takes recipe arguments this does not: the radii and
    whether the nuclear cusp is sampled, which together are the grid.
    """
    auxbasis = auxbasis or paired_auxbasis(basis)
    hit = grid_row(element, GridKey(basis, auxbasis, counts))
    if hit is None:
        raise KeyError(
            f'no tabulated grid for {element}/{basis}/{auxbasis} at counts '
            f'{sorted((counts or {}).items())}. Held for this element and '
            f'basis: {_tabulated_counts(element, basis, auxbasis)}.'
            + missing_row_hint(element, basis, auxbasis, counts))
    radii, _, origin = hit
    return radii, origin


class UntabulatedISDFGrid(ValueError):
    """An ISDF grid asked for at (element, basis, auxbasis, counts) the
    shipped radii table holds no row for, without the run-time grid declared
    (`IsdfNumerics.runtime_radii`, the `runtime_radii` keyword)."""


def runtime_atomic_radii(element, basis, auxbasis, counts, n_start=1,
                         runtime_radii=False):
    """(radii, fit_error, origin): the shipped row, or a declared run-time
    optimization.

    A missing row is refused (`UntabulatedISDFGrid`): a re-optimized grid
    lands on one local minimum of a multi-modal surface, nothing validated
    it, and it is not reproducible from a clean checkout. `runtime_radii`
    True declares it (a tool building a row, a test of the search); the
    search then runs in the element's box (`search_r_max` of a multi-start
    search, `ELEMENT_R_MAX`) rather than the 5 Bohr a single descent
    defaults to. The two coincide for H and the second row; for the
    diffuse-valence elements (lithium, magnesium) the 5 Bohr box cuts the
    density off. The real remedy is a row in the table.
    """
    hit = grid_row(element, GridKey(basis, auxbasis, counts))
    if hit is not None:
        return hit
    if not runtime_radii:
        raise UntabulatedISDFGrid(
            f'no tabulated ISDF grid for {element}/{basis}/{auxbasis} at '
            f'counts {sorted((counts or {}).items())} (held: '
            f'{_tabulated_counts(element, basis, auxbasis)}). A grid '
            f're-optimized at run time is not a validated one and is not '
            f'reproducible from a clean checkout: ask for a tabulated level '
            f'or counts, add the row to the table, or declare the run-time '
            f'grid (IsdfNumerics(runtime_radii=True), or runtime_radii=True).'
            + missing_row_hint(element, basis, auxbasis, counts))
    if element != pure_element(element):
        # a per-atom key: the optimizer reads the element and its own sets
        auxbasis = element_basis_name(element_auxbasis(element, basis, auxbasis),
                                      element)
        basis = element_basis_name(basis, element)
        element = pure_element(element)
    r_max = search_r_max(element, n_start=max(int(n_start), 2))
    radii, fit_error = optimize_atomic_radii(element, basis, auxbasis,
                                             counts=counts, n_start=n_start,
                                             r_max=r_max)
    return radii, fit_error, False


def _radii_settings(counts, r_min, r_max, l_max_second, regularization,
                    maxiter, seed, basin_hopping, temperature, step,
                    n_start=1, origin=False):
    """Every argument that changes the radii this optimizer returns.

    All of them belong in the cache key: leaving one out does not cause a
    miss, it causes a silent hit on a grid optimized under different
    settings.
    """
    out = ({'n_start': int(n_start), 'origin': bool(origin)}
           if (n_start != 1 or origin) else {})
    return {**out, 'min_gap': ISDF_RADII_MIN_GAP,
            'resolvability_ref': ISDF_RADII_RESOLVABILITY_REF,
            'counts': sorted((counts or {}).items()), 'r_min': r_min,
            'r_max': r_max, 'l_max_second': l_max_second,
            'regularization': regularization, 'maxiter': maxiter, 'seed': seed,
            'basin_hopping': basin_hopping, 'temperature': temperature,
            'step': step}


def write_json_atomic(path, payload):
    """Write `payload` to `path` so that no reader can ever see a partial file.

    `open(path, 'w')` truncates before it writes, so a concurrent reader sees an
    empty or half-written file; writing to a temporary in the same directory and
    renaming is atomic on POSIX.

    The temporary's name must be unique across machines, not merely across
    processes: a pid repeats on another machine of the same job, so two ranks
    sharing a filesystem would open the same pid-named temporary and the
    rename would publish a torn file. `mkstemp` creates the file with O_EXCL
    under a name no other writer can hold.
    """
    directory = os.path.dirname(path) or '.'
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=os.path.basename(path) + '.',
                               suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as fh:
            json.dump(payload, fh, indent=1)
        os.replace(tmp, path)
    except BaseException:
        # a private name is only unique while it exists, so a failed write
        # removes its temporary
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _radii_cache_path(element, basis, auxbasis, settings):
    key = json.dumps([element, element_basis_name(basis, element),
                      element_basis_name(auxbasis, element), settings],
                     sort_keys=True)
    tag = hashlib.sha1(key.encode()).hexdigest()[:12]
    d = os.path.join(os.path.dirname(__file__), 'data', 'radii_cache')
    return os.path.join(d, f'{element}_{tag}.json')


def optimize_atomic_radii(element, basis, auxbasis, counts=None,
                          r_min=0.05, r_max=None, numerics=None,
                          maxiter=200, seed=0, verbose=False,
                          basin_hopping=0, temperature=0.5, step=0.35,
                          n_start=1, origin=False, return_candidates=False):
    """Minimize their eq 10 over the radii of one isolated atom.

    Returns (radii dict, final Coulomb-metric fit error). Run once per
    (element, basis, auxbasis) and cache -- this is the whole reason the
    per-molecule step stays O(N^3).

    Optimizes log-radii so positivity is automatic and the search is
    scale-free. basin_hopping=0 does a single L-BFGS-B descent from a geometric
    start; a positive value runs that many basin-hopping restarts on top, which
    is what the paper does ("a basin-hopping mechanism coupled to a limited
    memory Broyden-Fletcher-Goldfarb-Shanno algorithm"). The objective is
    multi-modal in the radii, so the plain local descent lands well above the
    published grids' accuracy.

    n_start:  local descents from different radial shapes, best kept. This is
        the knob that matters: the single geometric descent returns carbon's A3
        as 0.199, 0.202 (duplicates wasting 12 of its 36 points, at fit error
        7.59e-02), where four starts reach 4.66e-04, for four times an offline
        cost paid once per (element, basis, counts). See `_START_SHAPES`.
    origin:   optimize with the nuclear cusp sampled, as every published table
        does. Worth 2.2-5.5x on those tables, and ~1.00x if added to radii
        optimized without it (a grid with no cusp point already spends a
        radius near zero doing that job).
    return_candidates: also return every start's (radii, fit_error). The fit
        error does not predict the exchange error (two carbon grids at
        4.50e-04 differ 2.4x in |dE_x| on benzene), so a caller with a better
        criterion (the exchange-energy error on a probe) can choose among the local
        minima itself. The cache holds the best by fit error.

    r_max:    None selects the box by `search_r_max`: SINGLE_DESCENT_R_MAX
        (5.0) for a single descent, `ELEMENT_R_MAX[element]` for a multi-start
        search. The single-descent box excludes published carbon's largest A1
        radius (5.295) and magnesium's density altogether; a single descent
        searches in it because every cached and shipped grid was searched in it,
        and their keys depend on it.
    """
    l_max_second, regularization = fit_settings(
        numerics, 'l_max_second', 'regularization')

    require_grid(counts, None, 'optimize_atomic_radii')

    # Cache on disk: besides saving the recomputation, the result is not
    # reproducible across thread counts. The objective is evaluated with
    # threaded BLAS and differentiated numerically, so a different reduction
    # order moves L-BFGS-B onto a different local minimum (water/cc-pVDZ: grid
    # checksum 1401.302 at one thread against 1403.094 at eight, and a
    # quasiparticle energy differing by 1.1 meV). Caching pins whichever grid
    # was found first; runs that must agree across machines should use the
    # shipped table.
    # The shipped table is consulted before the cache: the cache is
    # per-machine scratch and the table is the version-controlled answer.
    r_max = search_r_max(element, n_start, r_max)
    settings = _radii_settings(counts, r_min, r_max, l_max_second, regularization,
                               maxiter, seed, basin_hopping, temperature, step,
                               n_start, origin)
    # Neither the table nor the cache holds the runners-up, so a caller that
    # wants every candidate has to run the search; the table and cache still
    # receive its best-by-fit result on the way out.
    hit = shipped_radii_lookup(element, basis, auxbasis, counts)
    if hit is not None and not return_candidates:
        radii, fit_error, row_origin = hit
        # The row's cusp flag is part of the grid, so it cannot be quietly
        # overridden by the argument: handing these radii back under
        # origin=False builds a grid one point smaller than the row describes.
        if row_origin != bool(origin):
            raise ValueError(
                f'the tabulated grid for {element}/{basis}/{auxbasis} at counts '
                f'{sorted((counts or {}).items())} has origin={row_origin} and '
                f'origin={bool(origin)} was asked for. The cusp point is part '
                f'of the grid, not of the recipe, so the two are different '
                f'grids at different point counts. Use `atomic_grid(...)`, '
                f'which returns the row\'s flag alongside its radii.')
        return radii, fit_error

    cache = _radii_cache_path(element, basis, element_auxbasis(element, basis, auxbasis),
                              settings)
    if os.path.exists(cache) and not return_candidates:
        # Tolerate a damaged cache rather than trusting it. A truncated or
        # half-written file is not hypothetical: a job array starts every task
        # at once and they all optimize the same H and C radii into the same
        # path. Anything unreadable is treated as a miss and recomputed.
        try:
            with open(cache) as fh:
                d = json.load(fh)
            return {k: np.array(v) for k, v in d['radii'].items()}, d['fit_error']
        except (ValueError, KeyError, OSError):
            pass
    # The fit involves only basis functions, never the electron count, but
    # gto.M still insists on a consistent spin for an odd-Z atom.
    atom = gto.M(atom=f'{element} 0 0 0', basis=basis, verbose=0,
                 spin=gto.charge(element) % 2)
    auxatom = df.addons.make_auxmol(atom, auxbasis=element_auxbasis(element, basis, auxbasis))

    # sorted radii at least ISDF_RADII_MIN_GAP apart, wider where shells
    # resolve worse: a collapsed grid is out of reach (`SeparatedRadii`,
    # `ResolvabilityWarp`)
    space = SeparatedRadii(counts, r_min, r_max,
                           warp=ResolvabilityWarp(atom, auxatom, r_min, r_max,
                                                  numerics=numerics))
    decode = space.decode
    bounds = space.bounds
    starts = [space.encode(start_radii(counts, r_min, r_max, k))
              for k in range(max(1, n_start))]

    def objective(x):
        try:
            return fit_error_coulomb(atom, auxatom,
                                     atomic_points(decode(x), origin=origin),
                                     numerics=numerics)
        except np.linalg.LinAlgError:
            return 1e6

    kw = dict(method='L-BFGS-B', bounds=bounds, options={'maxiter': maxiter})
    res, candidates = None, []
    for x0 in starts:
        if basin_hopping:
            r = basinhopping(objective, x0, niter=basin_hopping,
                             T=temperature, stepsize=step,
                             minimizer_kwargs=kw, seed=seed)
        else:
            r = minimize(objective, x0, **kw)
        candidates.append((decode(r.x), float(r.fun)))
        if res is None or r.fun < res.fun:
            res = r
    radii = decode(res.x)
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        # Every rank of a distributed run that misses the table optimizes the
        # same radii into the same path, from as many machines as the job
        # holds.
        write_json_atomic(cache, {
            'element': element, 'basis': element_basis_name(basis, element),
            'auxbasis': element_basis_name(auxbasis, element), 'counts': counts,
            'settings': settings, 'fit_error': float(res.fun),
            'radii': {k: list(map(float, v)) for k, v in radii.items()}})
    except OSError:
        pass                    # a read-only checkout must not break the run
    if verbose:
        npts = sum(len(_SHELLS[n]) * len(r) for n, r in radii.items())
        print(f'  {element}: {npts} points, {len(starts)} start(s), '
              f'fit err {res.fun:.3e}')
    if return_candidates:
        return radii, float(res.fun), candidates
    return radii, float(res.fun)


def grid_points_per_atom(counts):
    """Interpolation points one atom contributes: |A1| A1 + |A2| A2 + ... .

    The sub-shell sizes come from `subshells()` rather than the literals
    6/8/12/24, so the count and the directions cannot drift apart.
    """
    shells = subshells()
    return sum(len(shells[name]) * int(counts.get(name, 0))
               for name in SHELL_ORDER)


def _explicit_counts(spec):
    """Four shell counts from 'a,b,c,d', a sequence of four, or a dict.

    The dict form is keyed either on the shell names the fit uses or on the
    positions 0..3 of `SHELL_ORDER`; both spell the same grid.
    """
    if isinstance(spec, dict):
        if set(spec) == set(SHELL_ORDER):
            return {name: int(spec[name]) for name in SHELL_ORDER}
        if set(spec) == set(range(len(SHELL_ORDER))):
            return {name: int(spec[i]) for i, name in enumerate(SHELL_ORDER)}
        raise ValueError(
            f'grid counts {spec!r}: a dict must be keyed on '
            f'{list(SHELL_ORDER)} or on 0..{len(SHELL_ORDER) - 1}.')
    if isinstance(spec, str):
        values = [v for v in spec.replace(' ', '').split(',') if v]
    else:
        try:
            values = list(spec)
        except TypeError:
            raise ValueError(
                f'grid {spec!r}: give an accuracy level, or shell counts as '
                f'"A1,A2,A3,B1", a sequence of {len(SHELL_ORDER)} or a dict.')
    if len(values) != len(SHELL_ORDER):
        raise ValueError(
            f'grid counts {spec!r}: {len(SHELL_ORDER)} numbers are needed, '
            f'one per Lebedev sub-shell {list(SHELL_ORDER)}, and '
            f'{len(values)} were given.')
    try:
        return {name: int(v) for name, v in zip(SHELL_ORDER, values)}
    except (TypeError, ValueError):
        raise ValueError(f'grid counts {spec!r}: every entry must be an integer.')


def resolve_isdf_grid(grid, basis, elements=(), auxbasis=None,
                      n_start=ISDF_GRID_N_START):
    """The one named way to ask for an interpolation grid. Returns (counts, n_start).

    grid: an accuracy level of `ISDF_GRID_ACCURACY` ('G1' < 8 meV, 'G2'
        < 4 meV, 'G3' < 2 meV on the three lowest BSE roots against
        `solve_bse_df`) or four explicit shell counts as 'A1,A2,A3,B1', a
        sequence, or a {shell: count} dict.
    elements: the atoms the grid will be placed on. Each is required to have a
        row in the shipped radii table, because a missing row does not make the
        run slower, it makes it a different grid: the radii are then
        re-optimized at run time onto another local minimum of a multi-modal
        surface, which no validation describes.

    `n_start` is returned alongside the counts as the recipe to re-optimize
    with should a caller go on to build a row the table does not hold. It is
    not needed to read one: the table is keyed on the physics alone, so a
    lookup asks for (element, basis, auxbasis, counts) and nothing else.

    Coverage is per element, so the check below is per element rather than
    per basis, and a molecule can be refused at a level its basis validates.

    There is no fallback. An accuracy level absent at a basis was never
    measured there, and the measured ladder is not monotone, so a nearby
    level, a larger count or another basis is not a safer grid.
    """
    if grid is None:
        raise ValueError(
            'no grid asked for: pass an accuracy level of ISDF_GRID_ACCURACY '
            'or four shell counts.')
    if isinstance(grid, str) and ',' not in grid:
        level = grid.strip().upper()
        validated = validated_levels(basis)
        if level not in validated:
            raise ValueError(
                f'grid does not exist: no interpolation grid is validated at '
                f'accuracy {grid!r} for {basis}. '
                + (f'{ISDF_HESSIAN_MIN_GRID} is the grid a finite-difference '
                   f'Hessian of an ISDF-K mean field was validated on, and no '
                   f'Hessian grid is validated at {basis}. '
                   if level == ISDF_HESSIAN_MIN_GRID else '')
                + (f'Validated at {basis}: {", ".join(sorted(validated))}.'
                   if validated else
                   f'Nothing is validated at {basis} at any accuracy; bases '
                   f'that have a level: {", ".join(sorted(ISDF_GRID_ACCURACY))}.')
                + f' A missing level was never measured, so there is nothing '
                  f'to fall back to -- score and optimize a grid table entry '
                  f'first, or pass four explicit shell counts.')
        counts = dict(zip(SHELL_ORDER, validated[level]))
        asked = f'which is what accuracy {level} asks for at {basis}'
    else:
        counts = _explicit_counts(grid)
        asked = 'which is what was asked for explicitly'
    auxbasis = auxbasis or paired_auxbasis(basis)
    # The counts naming a grid and the table holding one are two questions: a
    # level validated at a basis can still have no row for one of these
    # elements. The lookup is the physics key, so this asks what a fitting run
    # will ask.
    shape = ','.join(str(counts[name]) for name in SHELL_ORDER)
    missing = []
    for element in sorted(set(elements)):
        if grid_row(element, GridKey(basis, auxbasis, counts)) is None:
            held = _tabulated_counts(element, basis, auxbasis)
            missing.append(f'{element}: '
                           + (held if isinstance(held, str) else ', '.join(held)))
    if missing:
        raise KeyError(
            f'grid does not exist: the shipped radii table has no row at '
            f'({shape}) for '
            f'{", ".join(m.split(":")[0] for m in missing)} at '
            f'{basis}/{auxbasis}, {asked}'
            + '. Re-optimizing at run time is hours per element and lands on a '
              'different local minimum from every tabulated row, so the result '
              'would be neither cheap nor the grid that was scored. What the '
              'table does hold, with the recipe each row was found under -- '
            + '; '.join(missing))
    return counts, n_start


def grid_identity(level, basis, elements, auxbasis=None, counts=None,
                  radii=None):
    """What an interpolation grid IS at `elements`: {level, counts,
    radii_sha256}, the one stamp a checkpoint or record carries for its grid.

    A level is a NAME for rows of the shipped table, and a re-cut table can put
    other counts under the same name, so a stamp of the name alone would resume
    or compare a run on another grid without a word. `counts` is each element's
    four shell counts and `radii_sha256` the sha256 of the radii it places:
    each element's table row (radii and the origin flag; a row the table does
    not hold hashes as missing), or the radii handed in. `level` is the name
    asked for (None for explicit counts or radii), resolved here through
    `resolve_isdf_grid` when no counts are given. Compare two with
    `refuse_other_grid`.
    """
    auxbasis = auxbasis or paired_auxbasis(basis)
    elements = sorted(set(elements))
    if counts is None and radii is None:
        counts, _ = resolve_isdf_grid(level, basis, elements,
                                      auxbasis=auxbasis)
    if radii is not None:
        rows = {'radii': json.loads(json.dumps(
            radii, sort_keys=True, default=lambda a: np.asarray(a).tolist()))}
    else:
        rows = {}
        for el in elements:
            hit = grid_row(el, GridKey(basis, auxbasis, counts))
            rows[el] = (None if hit is None else
                        [{k: np.asarray(v).tolist()
                          for k, v in sorted(hit[0].items())}, hit[2]])
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode())
    return {'level': None if level is None else str(level),
            'counts': (None if counts is None else
                       {el: [int(counts[sh]) for sh in SHELL_ORDER]
                        for el in elements}),
            'radii_sha256': digest.hexdigest()}


def resolve_grid(mol, isdf, where='resolve_grid'):
    """(radii, origins, counts, n_start): the one decision of which
    interpolation grid an `IsdfNumerics` section names for `mol` -- its
    level (grid_accuracy below), counts, radii, n_start (1 where None),
    auxbasis (the paired set where None) and runtime_radii. The grid is one
    object, so a field naming it is never dropped; each combination has one
    outcome:

      grid_accuracy alone   `resolve_isdf_grid` sets `counts` and `n_start`.
      grid_accuracy+counts  equal -> proceed; different -> ValueError. One
                            request cannot be two grids, and resolving to
                            either side hands back a factorization nobody
                            asked for.
      counts alone          tabulated -> the row; not tabulated -> refused
                            (`UntabulatedISDFGrid`) unless `runtime_radii`
                            declares a run-time re-optimization
                            (`runtime_atomic_radii`) onto another local
                            minimum of a multi-modal surface, which is a grid
                            nothing validated.
      radii alone           the radii are the grid; no row is consulted.
      radii+counts          where a row exists for those counts the two must
                            agree to `ISDF_RADII_MATCH_TOL` or the call is
                            refused, and the row's `origin` is honoured -- it
                            places one extra point at the nucleus, so dropping
                            it builds a 306-point carbon grid where a
                            Duchemin-Blase row describes 307.
      nothing               refused (`require_grid`, naming `where`).

    origins: per element, whether the grid samples the nuclear cusp.
    """
    auxbasis = isdf.auxbasis or paired_auxbasis(mol.basis)
    counts, radii, grid_accuracy = isdf.counts, isdf.radii, isdf.level
    n_start = 1 if isdf.n_start is None else isdf.n_start
    elements = elements_of(mol)
    if grid_accuracy is not None:
        level_counts, n_start = resolve_isdf_grid(grid_accuracy, mol.basis,
                                                  elements, auxbasis=auxbasis)
        if counts is not None and ({k: int(v) for k, v in dict(counts).items()}
                                   != {k: int(v) for k, v in level_counts.items()}):
            raise ValueError(
                f'two grids asked for: counts {dict(sorted(dict(counts).items()))} '
                f'and grid_accuracy {grid_accuracy!r}, which is '
                f'{dict(sorted(level_counts.items()))} at {mol.basis}. Pass one '
                f'or the other -- the level is not a hint that a count may '
                f'override, and every energy built on the grid not asked for '
                f'would be of a functional nobody requested.')
        counts = level_counts
    require_grid(counts, radii, where)
    if radii is None:
        radii, origins = {}, {}
        for el in elements:
            # One table, one lookup, at the counts asked for. Rows carrying the
            # published cc-pVTZ grids live in it at their own counts, so
            # reaching them means asking for them.
            radii[el], _, origins[el] = runtime_atomic_radii(
                el, mol.basis, auxbasis, counts, n_start=n_start,
                runtime_radii=isdf.runtime_radii)
        return radii, origins, counts, n_start
    # Explicit radii are the grid and are honoured. Where the caller also
    # named counts the table may describe the same grid, and then the two
    # specifications have to agree: `origin` belongs to the row, not to the
    # recipe, so a matching row brings its nuclear point with it.
    origins = {el: False for el in radii}
    against_table = sorted(set(elements) & set(radii)) if counts is not None else []
    for el in against_table:
        hit = grid_row(el, GridKey(mol.basis, auxbasis, counts))
        if hit is None:
            continue                 # no row at these counts: nothing to contradict
        table_radii, _, origins[el] = hit
        for shell in sorted(set(table_radii) | set(radii[el])):
            mine = np.atleast_1d(np.asarray(radii[el].get(shell, []),
                                            dtype=float))
            theirs = np.atleast_1d(np.asarray(table_radii.get(shell, []),
                                              dtype=float))
            if (mine.shape != theirs.shape
                    or np.any(np.abs(mine - theirs) > ISDF_RADII_MATCH_TOL)):
                off = ('' if mine.shape != theirs.shape else
                       f', worst by {np.abs(mine - theirs).max():.3g} Bohr')
                raise ValueError(
                    f'{el} radii contradict the shipped grid at counts '
                    f'{dict(sorted(dict(counts).items()))}: this call passes '
                    f'{shell}={np.array2string(mine, precision=12)} where the '
                    f'table row holds '
                    f'{np.array2string(theirs, precision=12)} (they must '
                    f'agree to {ISDF_RADII_MATCH_TOL:g} Bohr{off}). Drop '
                    f'`radii` to build the tabulated row, or drop `counts` '
                    f'to build the radii you passed; the two are different '
                    f'grids and nothing here can choose between them.')
    return radii, origins, counts, n_start


def require_grid(counts, radii, where):
    """Refuse an interpolation grid nobody asked for: neither counts nor
    radii (a level is resolved into counts before this). There is no default
    grid: one nobody validated is a different factorization, not a coarse
    one."""
    if counts is None and radii is None:
        raise ValueError(
            f'{where}: no ISDF grid asked for. Pass the counts of a '
            f'validated level (grid_accuracy= where the call takes it, else '
            f'resolve_isdf_grid; SURFACE_GRID_ACCURACY is the surfaces\' '
            f'default) or radii=.')


def describe_grid(identity):
    """A `grid_identity` (or a stamp holding less) in words, for a refusal."""
    if identity is None:
        return ('no grid identity (written before grids were stamped, so '
                'which grid it stands on cannot be told)')
    if not isinstance(identity, dict):
        return repr(identity)
    level = identity.get('level')
    if 'radii_sha256' not in identity:
        return (f'the level name {level!r} alone (its counts and radii were '
                f'not stamped, so which grid it stands on cannot be told)')
    counts = identity.get('counts') or {}
    shells = '; '.join(f'{el} {",".join(str(n) for n in c)}'
                       for el, c in sorted(counts.items()))
    return (f'{level or "explicit"} ({shells or "no counts"}; radii sha256 '
            f'{str(identity["radii_sha256"])[:12]})')


def refuse_other_grid(stored, want, where):
    """Raise unless the grid `stored` in the checkpoint or record `where` is
    the grid `want` this run would use, naming both.

    Both are `grid_identity` stamps compared whole (level, counts and radii
    digest); a stamp missing, or holding only a name, is refused too, since a
    name has stood for two grids. A JSON round trip of either side compares
    equal to the original.
    """
    if stored == want:
        return
    raise RuntimeError(
        f'{where} stands on the ISDF grid {describe_grid(stored)}, and this '
        f'run would use {describe_grid(want)}: a resumed or compared stage '
        f'would mix two grids. Point the run at a fresh directory, or ask '
        f'for the grid it used (a level whose counts were re-cut '
        f'names another grid; the earlier one may sit under another name).')


# ---------------------------------------------------------------------------
# Covariant atomic frames
# ---------------------------------------------------------------------------
#
# The Lebedev sub-shells are fixed lab-frame direction sets, so placing them at
# rotated atomic positions gives grid(R.M) != R.grid(M): the centres rotate, the
# directions do not (GW HOMO over 24 orientations: 0.36 meV std for H2O and
# 2.87 meV for N2). Duchemin & Blase absorbed this by averaging over 40 random
# orientations.
#
# Orienting each atom's shells in a frame built from its neighbours removes it
# instead of averaging it: if the frame is covariant, so is the whole grid.
#
# The frame comes from the weighted second moment of the neighbour directions,
#     T_i = sum_j w(r_ij) d_ij d_ij^T,
# which satisfies T(R.M) = R T(M) R^T, so its eigenvectors rotate correctly.
# Eigenvector signs are fixed against the generic reference directions
# `_FRAME_SIGN_REFS` (see `atomic_frames`), since eigh's sign convention is
# arbitrary. Degenerate eigenvalues leave the frame undetermined within a
# subspace; that is reported rather than silently resolved.

FRAME_DECAY = 3.0          # bohr; smooth neighbour weighting
_FRAME_DEGEN = 1e-6         # relative eigenvalue gap below which a frame is flagged
_FRAME_COINCIDENT = 1e-8    # bohr; a neighbour closer than this is the atom itself
_FRAME_SCALE_FLOOR = 1e-30  # floor of the largest eigenvalue a gap is scaled by

#: Reference directions that fix the sign of each frame axis. Three linearly
#: independent generic directions (cyclic shifts of 1, 1/phi, 1/phi^2; circulant
#: determinant 0.58), so no axis can be perpendicular to all three and the sign
#: rule is total. Not axis-aligned: a Cartesian reference is perpendicular to
#: the symmetry axes of the molecules that need this.
_FRAME_SIGN_REFS = np.array([[1.0, 0.6180339887498949, 0.38196601125010515],
                             [0.38196601125010515, 1.0, 0.6180339887498949],
                             [0.6180339887498949, 0.38196601125010515, 1.0]])
_FRAME_SIGN_REFS /= np.linalg.norm(_FRAME_SIGN_REFS, axis=1)[:, None]


def _neighbour_tensor(coords, i, decay):
    """(keep, r, u, w, T) of atom i: the indices of the other atoms, every
    distance, their unit vectors and weights w = exp(-r / decay), and
    T_i = sum_j w u u^T; u, w and T are None for an isolated atom."""
    d = coords - coords[i]
    r = np.linalg.norm(d, axis=1)
    keep = np.flatnonzero(r > _FRAME_COINCIDENT)
    if len(keep) == 0:
        return keep, r, None, None, None
    u = d[keep] / r[keep, None]
    w = np.exp(-r[keep] / decay)
    return keep, r, u, w, np.einsum('j,ja,jb->ab', w, u, u)


def atomic_frames(mol, decay=FRAME_DECAY, degeneracy_tol=_FRAME_DEGEN):
    """Per-atom orthonormal frames, covariant under a global rotation.

    Returns (frames, degenerate) with frames of shape (natm, 3, 3) whose rows
    are the frame axes, and `degenerate` a boolean array flagging atoms whose
    neighbour environment does not determine a frame (isolated atoms, and the
    axial degeneracy of a diatomic). For those the lab frame is used, which is
    harmless when the environment is symmetric enough to cause the
    degeneracy in the first place.

    The axes as lines are covariant under a global rotation, and that is what
    places the grid: signs only permute rows (see the sign block below). Axis
    signs come from fixed generic references, so the frame is a deterministic
    function of the geometry (reproducible across LAPACK builds) but not a
    continuous one, and no convention could be.

    A linear molecule (`body_frame.is_linear`: second principal spread at
    most BODY_FRAME_LINEAR_BEND of the first) takes one frame for every atom,
    its principal axis u first, then `body_frame.normal_to(u)` and their
    cross product, every atom flagged degenerate (its twist about the axis
    is a convention, not a function of the environment): the clouds then
    carry the rotations by 90 degrees about the axis that the pivot closes
    its points under (`ao_product_fit.pivot_orbits`) and the body frame
    reads its twist modulo (`body_frame.BodyFrame`).
    """
    coords = np.asarray(mol.atom_coords())
    natm = len(coords)
    if natm >= 2 and is_linear(coords):
        u = principal_axis(coords)
        e1 = normal_to(u)
        axial = np.array([u, e1, np.cross(u, e1)])
        return (np.repeat(axial[None], natm, axis=0),
                np.ones(natm, dtype=bool))
    frames = np.zeros((natm, 3, 3))
    degenerate = np.zeros(natm, dtype=bool)

    for i in range(natm):
        _, _, _, _, T = _neighbour_tensor(coords, i, decay)
        if T is None:
            frames[i] = np.eye(3); degenerate[i] = True
            continue
        evals, evecs = np.linalg.eigh(T)
        order = np.argsort(-evals)
        evals, evecs = evals[order], evecs[:, order]

        # A degenerate pair leaves the frame undetermined within that subspace,
        # but the axes outside it are still determined and must be kept: the
        # lab frame wholesale would throw away the molecular axis of a
        # diatomic, the direction that matters. Complete the degenerate
        # subspace from a fixed reference projected into it, a deterministic
        # function of the determined axes, so the result is covariant up to a
        # rotation within the degenerate subspace, which is a symmetry of the
        # environment that created the degeneracy.
        scale = max(evals[0], _FRAME_SCALE_FLOOR)
        axes = evecs.T.copy()                       # rows are axes
        gaps = np.diff(evals) / scale
        degen_pair = np.abs(gaps) < degeneracy_tol
        if degen_pair.any():
            degenerate[i] = True
            k = int(np.argmax(degen_pair))          # axes k, k+1 are mixed
            fixed = axes[k - 1] if k > 0 else None
            if fixed is None:                       # top pair degenerate: anchor
                fixed = axes[2]                     # on the determined third axis
            ref = np.array([1.0, 0.0, 0.0])
            if abs(ref @ fixed) > 0.9:
                ref = np.array([0.0, 1.0, 0.0])
            e_a = ref - (ref @ fixed) * fixed
            n_a = np.linalg.norm(e_a)
            if n_a < 1e-10:
                frames[i] = np.eye(3)
                continue
            e_a /= n_a
            e_b = np.cross(fixed, e_a)
            if k > 0:
                axes = np.vstack([fixed, e_a, e_b])
            else:
                axes = np.vstack([e_a, e_b, fixed])

        # An axis sign is pure gauge: each Lebedev sub-shell is an orbit of the
        # octahedral group, so negating an axis maps the shell onto itself and
        # only permutes grid rows. It must therefore be deterministic, not
        # physical, and an environment moment sum_j w_j (dhat_j . e_k)^3, with
        # the first moment as fallback, is neither: both vanish identically for
        # an axis with no neighbour projection (the out-of-plane axis of any
        # planar environment), leaving eigh's sign, which no LAPACK build
        # promises to reproduce.
        # No convention is continuous everywhere (equivariance at a symmetric
        # geometry would force an axis to equal its own negative), so generic
        # references put the unavoidable jump on a generic set rather than on
        # the symmetric configurations molecules actually sit at.
        for k in range(3):
            overlap = _FRAME_SIGN_REFS @ axes[k]
            if overlap[int(np.argmax(np.abs(overlap)))] < 0:
                axes[k] = -axes[k]
        if np.linalg.det(axes) < 0:                 # keep it a proper rotation
            axes[2] = -axes[2]
        frames[i] = axes
    return frames, degenerate


def frame_turning(coords, decay=FRAME_DECAY):
    """(gap, rate), per atom: the smallest relative gap between consecutive
    eigenvalues of the neighbour tensor `atomic_frames` diagonalizes, and the
    fastest rate (rad/Bohr) its frame axes turn at under any one nuclear
    coordinate.

    First-order perturbation of T_i = sum_j w(r_ij) u_ij u_ij^T: the axis a
    turns by (sum_b omega_ab^2)^(1/2) per Bohr, omega_ab = e_a^T dT e_b /
    (lambda_b - lambda_a), with dT/dR_j = -(w / decay) u_x u u^T +
    (w / r) (p_x u^T + u p_x^T), p = 1 - u u^T, and dT_i/dR_i = -sum_j. An
    exactly degenerate pair gives an infinite rate: the frame is not
    determined there at all.
    """
    coords = np.asarray(coords, dtype=float)
    natm = len(coords)
    gap, rate = np.zeros(natm), np.zeros(natm)
    eye = np.eye(3)
    for i in range(natm):
        keep, r, u, w, T = _neighbour_tensor(coords, i, decay)
        if T is None:
            gap[i], rate[i] = 0.0, np.inf
            continue
        lam, e = np.linalg.eigh(T)
        lam, e = lam[::-1], e[:, ::-1]
        gap[i] = np.abs(np.diff(lam)).min() / max(lam[0], _FRAME_SCALE_FLOOR)
        dT = np.zeros((natm, 3, 3, 3))
        for k, j in enumerate(keep):
            p = eye - np.outer(u[k], u[k])
            for x in range(3):
                dT[j, x] = (-w[k] / decay * u[k, x] * np.outer(u[k], u[k])
                            + w[k] / r[j] * (np.outer(p[:, x], u[k])
                                             + np.outer(u[k], p[:, x])))
        dT[i] = -dT[keep].sum(axis=0)
        g = np.einsum('ak,jxab,bl->jxkl', e, dT, e)
        den = lam[None, :] - lam[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            om = np.where(eye[None, None] > 0, 0.0, g / den[None, None])
        rate[i] = float(np.sqrt((om ** 2).sum(axis=-1)).max())
    return gap, rate


def frame_turning_record(mol, bar=FRAME_TURNING_RATE_BAR):
    """The turning report of `mol`'s covariant ISDF frames (`frame_turning`):
    the largest rate, the bar, and every atom above it with its symbol,
    relative gap and rate, fastest first. A report, not a refusal."""
    gap, rate = frame_turning(mol.atom_coords())
    above = [int(i) for i in np.argsort(-rate) if rate[i] > bar]
    return {'bar_rad_per_bohr': float(bar),
            'max_rate_rad_per_bohr': float(rate.max()),
            'above_bar': [{'atom': i, 'symbol': mol.atom_pure_symbol(i),
                           'gap': float(gap[i]), 'rate': float(rate[i])}
                          for i in above]}


def molecular_points_covariant(mol, radii_by_element, origin_by_element=None,
                               decay=FRAME_DECAY, return_info=False):
    """The superposition of atomic grids, each atom's shells rotated into its
    local frame.

    Same point count and same radii; only the shell orientations change, so the
    cost and the accuracy at a given grid size are unaffected, and
    `grid(R.M) = R.grid(M)` holds.
    """
    global _SHELLS
    if _SHELLS is None:
        _SHELLS = lebedev_subshells()
    frames, degenerate = atomic_frames(mol, decay=decay)
    out = points_on_frames(mol, radii_by_element, origin_by_element, frames)
    return (out, frames, degenerate) if return_info else out


def points_on_frames(mol, radii, origins, frames):
    """`molecular_points_covariant`'s points with the frames given, (natm, 3,
    3) rows the axes: the same expression, so equal frames give the same bits."""
    out = []
    for ia in range(mol.natm):
        sym = grid_key(mol, ia)
        pts = atomic_points(radii[sym], centre=(0.0, 0.0, 0.0),
                            origin=(origins or {}).get(sym, False))
        out.append(pts @ frames[ia] + mol.atom_coord(ia))
    return np.vstack(out)
