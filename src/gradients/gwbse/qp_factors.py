"""The factors a quasiparticle-set pass reads, behind one interface.

`qp_space_time.QPSetPass` reads the interaction in four shapes: proj(tau) by
auxiliary rows, the slices B_p = B[:, p, :] of its states, the particle-hole
block C_ov = B[:, occ, virt] of the explicit residues, and on the way back
the adjoints of all three. Everything else it does -- the contour-deformation
contractions, the pole model, the roots, the quasiparticle Hamiltonian --
reads only those objects, so it is the same code on any factorization.

`SeparableFactors` is the ISDF chain's (X_mo, D): each method is the call the
pass made on them before this interface existed, with the same arguments in
the same order, so its bits are unchanged. `DensityFittedFactors` is the
density-fitted factor B (`gradients.rpa.df_factorization`): proj(tau) on the
same time grid (`LinearResponse.df_space_time`), the slices and C_ov read off
B, and their adjoints added into one B_bar. It runs on one rank.

The adjoints come back as the pair the ISDF chain carries, (X_bar, D_bar),
or as (B_bar, None) on the density-fitted factor.
"""
import numpy as np

from src.Base.numerics.constants import FIT_CHOLESKY_BLOCK
from src.Base.factorization.factor_storage import (audit_view, is_sliced,
                                                   whole_shape)
from src.Base.factorization.sliced_factors import GridTileRows, whole_factor
from src.Base.utils.parallel.mpi_grid import (OwnedSlices, contiguous_block,
                                              partition, reduce_sum)
from src.SingleReference.GW.imaginary_time import (density_fitted_tau_points,
                                                   screened_interaction_rows,
                                                   self_energy_tau_points)
from src.SingleReference.LinearResponse.df_space_time import (
    df_chi0_direct, df_chi0_frequency, df_polarizability_tau,
    particle_hole_factor)
from src.SingleReference.LinearResponse.space_time import (
    ProjRows, chi0_frequency_rows, dyson_screening, grid_factor_tiles,
    layout_numerics, layout_tile_gb, polarizability_projected_rows,
    polarizability_tile_rows, three_index_ov)
from src.Base.utils.grids.time_frequency import (DIRECT_FREQUENCY_METHOD,
                                                 TimeFrequencyGrid)
from src.gradients.rpa.df_space_time_adjoint import (
    df_chi0_backward, df_chi0_direct_backward,
    df_polarizability_backward_slabs, df_self_energy_backward)
from src.gradients.rpa.space_time_adjoint import (
    factor_tiles, polarizability_backward, polarizability_backward_rows,
    self_energy_backward_tiles, three_index_ov_backward, three_index_ov_backward_tiles,
    three_index_slice_backward, three_index_slice_backward_rows)


def qp_factors(X, D):
    """The interface for the factors a pass was handed: a
    `DensityFittedFactors` as it is (D None), else the separable pair."""
    if isinstance(X, DensityFittedFactors):
        if D is not None:
            raise ValueError('a density-fitted factor has no second factor')
        return X
    return SeparableFactors(X, D)


class SeparableFactors:
    """The ISDF chain's (X_mo, D), as the pass read them: whole, or as this
    rank's grid rows (`SlicedFactors`, X and D on X's rows) read by tiles and
    never gathered whole (`by_rows`). `tile_gb`: the pass's tile budget, set
    by the pass on the object it built. `on_tiles`, set by the pass on every
    rank count, one included: every layout, whole or sliced, reads the
    factors in the fixed grid tiles the static screening uses
    (`grid_factor_tiles`), proj(tau) summed over them in tile order and the
    C_ov adjoint taken tile by tile, so every call's shape is set by the grid
    alone and whole and sliced factors give the serial bits at every rank
    count. Off, the whole-factor kernels run: their sums are associated
    otherwise, a few ulp apart, which the pole model's fit carries into its
    roots and adjoints some thousand times larger. `half_pairs`: the
    self-energy is built from half of the tile pairs
    (`self_energy_tau_points`), the same matrices to rounding."""

    tile_gb = None
    on_tiles = False
    half_pairs = False

    def __init__(self, X, D):
        self.X_in, self.D_in = X, D
        self.whole = {}
        # the factors as this rank's grid rows: every pass reads them by
        # tiles and none gathers them whole
        self.by_rows = is_sliced(X) and (is_sliced(D) or D is X)
        # what the reverse pass read the factors as, and their tiles
        self.used = None
        self.tiles = None

    @property
    def key(self):
        """What a tape compares by identity: the factor objects."""
        return self.X_in, self.D_in

    def audited(self):
        return audit_view(self.X_in), audit_view(self.D_in)

    def factors(self):
        """X_mo and D whole, gathered at the first call that reads them: on
        whole arrays, and on sliced factors read by a whole-array pass (an
        adjoint handed back whole, `rows_block` None)."""
        if not self.whole:
            self.whole['X'] = whole_factor(self.X_in, 'X_mo')
            self.whole['D'] = whole_factor(self.D_in, 'D')
        return self.whole['X'], self.whole['D']

    def for_rows(self):
        """(X, D) for a kernel that reads them a tile of rows at a time:
        sliced factors as they are, whole arrays gathered once."""
        return (self.X_in, self.D_in) if self.by_rows else self.factors()

    def proj_rows(self, eps, nocc, tau_points, mu, comm=None):
        if self.on_tiles:
            return self._proj_by_tiles(eps, nocc, tau_points, mu, comm)
        X, D = self.factors()
        return polarizability_projected_rows(X, D, eps, nocc, tau_points,
                                             mu=mu,
                                             tile_memory_gb=self.tile_gb,
                                             comm=comm)

    def _proj_by_tiles(self, eps, nocc, tau_points, mu, comm=None):
        """proj(tau) as `ProjRows`, serially and over ranks: the fixed grid
        tiles' sweep (`polarizability_tile_rows`), each rank holding its tiles of
        [X_mo | D] and one streamed tile, never either factor whole, and each
        point summed over the tiles in tile order (`ordered=True`): the
        one-rank tile sum at every rank count, whole factors or sliced. It
        re-associates the whole-factor sweep's sum."""
        rank, nranks = ((0, 1) if comm is None
                        else (comm.Get_rank(), comm.Get_size()))
        tiled = grid_factor_tiles(
            self.X_in, None if self.D_in is self.X_in else self.D_in,
            eps, nocc, mu, comm, layout_numerics(self.tile_gb))
        naux = tiled.naux
        r0, r1 = contiguous_block(naux, rank, nranks)
        rows = np.empty((len(tau_points), r1 - r0, naux))
        for k, part in polarizability_tile_rows(tiled, tau_points, comm,
                                                ordered=True):
            rows[k] = part
        return ProjRows(rows, naux, comm)

    def slices(self, states, comm=None):
        from src.gradients.gwbse.qp_space_time import slices_over_ranks
        X, D = self.for_rows()
        return slices_over_ranks(X, D, states, self.tile_gb, comm)

    def ov(self, eps, nocc, columns):
        return three_index_ov(*self.for_rows(), eps, nocc,
                              tile_gb=self.tile_gb, columns=columns)

    def zero_adjoints(self, naux, rows_block, eps, nocc, comm=None):
        # tiled adjoints at every rank count: the factors read from this
        # rank's tiles of the adjoint's layout, whole or sliced, so the C_ov
        # adjoint's calls are the tiles' whatever the layout, and sliced
        # factors are never gathered
        tiled = self.on_tiles and rows_block is not None
        if tiled:
            X, D = self.X_in, self.D_in
            self.tiles = factor_tiles(X, D, eps, nocc, rows_block, comm)
        else:
            X, D = self.factors()
        self.used = (X, D)
        npts, nmo = whole_shape(X, 'X_mo')
        if rows_block is None:
            return [np.zeros_like(X), np.zeros_like(D)]
        return [GridTileRows.zeros(npts, nmo, rows_block, comm),
                GridTileRows.zeros(npts, naux, rows_block, comm)]

    def ov_backward(self, bars, eps, nocc, Cov_bar, columns, reduced,
                    comm=None):
        if self.tiles is not None:
            three_index_ov_backward_tiles(
                self.tiles, eps, nocc, Cov_bar, (bars[0], bars[1]),
                layout_numerics(self.tile_gb), columns=columns, comm=comm)
            return
        X, D = self.used
        X3, D3 = three_index_ov_backward(X, D, eps, nocc, Cov_bar,
                                         tile_gb=self.tile_gb,
                                         columns=columns)
        if reduced:
            # each rank's pairs: their sum is every rank's
            reduce_sum(X3, comm)
            reduce_sum(D3, comm)
        bars[0] += X3
        bars[1] += D3

    def slice_backward(self, bars, p, Bp_bar, rows_block):
        X, D = self.used
        if rows_block is None:
            three_index_slice_backward(X, D, p, Bp_bar, tile_gb=self.tile_gb,
                                       out=(bars[0], bars[1]))
        else:
            three_index_slice_backward_rows(X, D, p, Bp_bar,
                                            (bars[0], bars[1]),
                                            tiles=self.tiles)

    def proj_backward(self, bars, proj_bar, eps, nocc, grid, mu, tau_indices,
                      rows_block, nranks, comm=None):
        """eps_bar of the sweep; the factors' adjoints added into `bars`."""
        X, D = self.used
        if rows_block is not None:
            # the sweep reads the gathered X_mo through column views of its
            # branches, so no copy of either stands beside it
            e2, Xs, Ds = polarizability_backward_rows(proj_bar, X, D, eps,
                                                      nocc, grid, mu=mu,
                                                      block=rows_block,
                                                      comm=comm)
        else:
            e2, Xs, Ds = polarizability_backward(proj_bar, X, D, eps, nocc,
                                                 grid, mu=mu,
                                                 tile_gb=self.tile_gb,
                                                 tau_indices=tau_indices)
            if nranks > 1:
                for arr in (e2, Xs, Ds):
                    reduce_sum(arr, comm)
        bars[0] += Xs
        bars[1] += Ds
        return e2

    def grid_tiles(self, eps, nocc, mu, comm=None, block=None):
        """`TiledFactors` of the pair, its energies measured from mu."""
        return grid_factor_tiles(
            self.X_in, None if self.D_in is self.X_in else self.D_in, eps,
            nocc, mu, comm, layout_numerics(self.tile_gb), block=block)

    def chi0_rows(self, eps, nocc, grid, comm=None):
        """chi0(i.omega) on the grid's frequencies, `ProjRows` over them."""
        return chi0_frequency_rows(
            self.X_in, self.D_in, eps, nocc, grid, comm=comm,
            tile_memory_gb=self.tile_gb,
            tiles=self.grid_tiles(eps, nocc, None, comm))

    def chi0_backward(self, bars, chi0_bar, eps, nocc, grid, rows_block,
                      comm=None):
        """eps_bar of an adjoint on `chi0_rows`, {frequency: whole matrix}
        of this rank's frequencies; the factors' adjoints into `bars`."""
        nranks = 1 if comm is None else comm.Get_size()
        proj_bar = screened_interaction_rows(
            chi0_bar, np.asarray(grid.cosft_wt).T, whole_shape(self.D_in, 'D')[1],
            comm)
        return self.proj_backward(bars, proj_bar, eps, nocc, grid, None, None,
                                  rows_block, nranks, comm)

    def self_energy_points(self, Wt, eps, nocc, tau_points, mu, comm=None):
        """This rank's (k, Sigma^<, Sigma^>), whole MO matrices: the one
        self-energy build per tau point."""
        return self_energy_tau_points(self.grid_tiles(eps, nocc, mu, comm),
                                      Wt, tau_points, half=self.half_pairs)

    def self_energy_backward(self, bars, Wt, eps, nocc, tau_points, mu, seeds,
                             rows_block, comm=None):
        """(eps_bar, Wt_bar) of the seeds on `self_energy_points`; the
        factors' adjoints added into `bars`."""
        if self.tiles is None:
            tiled = self.grid_tiles(
                eps, nocc, mu, comm,
                FIT_CHOLESKY_BLOCK if rows_block is None else rows_block)
        else:
            tiled = self.tiles._replace(e_o=eps[:nocc] - mu,
                                        e_v=eps[nocc:] - mu)
        e2, Xs, Ds, Wt_bar = self_energy_backward_tiles(tiled, Wt, tau_points,
                                                        seeds, comm)
        if rows_block is None:
            # serially the tiles' rows are the whole array
            Xs, Ds = Xs.rows, Ds.rows
        bars[0] += Xs
        bars[1] += Ds
        return e2, Wt_bar

    def zero_result(self):
        """Read-only broadcasts of one zero in the factors' whole shapes:
        a forward solve returns no adjoint pair."""
        return (np.broadcast_to(np.zeros(()), whole_shape(self.X_in, 'X_mo')),
                np.broadcast_to(np.zeros(()), whole_shape(self.D_in, 'D')))

    @staticmethod
    def result(bars):
        return bars[0], bars[1]


def direct_frequency_grid(nu_points, nu_weights):
    """The grid a pass on chi0 summed directly in frequency reads: its
    "time" axis IS the frequency axis and the transform onto it is the
    identity, so the pass's contractions read chi0(i.nu) where they read
    sum_tau cosft[nu, tau] proj(tau), and nothing else changes."""
    nu = np.asarray(nu_points, float)
    return TimeFrequencyGrid(nu, np.asarray(nu_weights, float), nu,
                             np.asarray(nu_weights, float),
                             cosft_wt=np.eye(len(nu)),
                             method=DIRECT_FREQUENCY_METHOD)


def is_density_fitted(x_mo):
    """Whether a chain stage was handed the density-fitted factor's handle
    (`DensityFittedFactors`) where the separable chain hands X_mo."""
    return isinstance(x_mo, DensityFittedFactors)


class DensityFittedFactors:
    """The density-fitted factor B (`df_factorization.DFFactors`) as a pass
    reads it, on one rank.

    direct: chi0 summed directly at the frequencies of the grid the pass is
    handed (`direct_frequency_grid`), no time grid -- the density-fitted
    production mode; else proj(tau) on the pass's time grid, the separable
    chain's quadrature (the ISDF benchmark's mode)."""

    #: what a methods-level routine reads instead of importing this class
    density_fitted = True

    def __init__(self, factors, direct=False):
        self.f = factors
        self.direct = bool(direct)

    def require_direct_grid(self, grid):
        """A direct pass reads its grid's axis as frequencies: the transform
        must be the identity (`direct_frequency_grid`)."""
        c = np.asarray(grid.cosft_wt)
        if c.shape[0] != c.shape[1] or not np.array_equal(c, np.eye(len(c))):
            raise ValueError('chi0 summed directly needs the direct frequency '
                             'grid (`direct_frequency_grid`), whose transform '
                             'is the identity')

    @property
    def key(self):
        return self.f, None

    def audited(self):
        return self.f.B, None

    @property
    def B(self):
        return self.f.B

    @staticmethod
    def require_one_rank(what, comm=None):
        if comm is not None and comm.Get_size() > 1:
            raise ValueError(f'the density-fitted {what} runs on one rank; '
                             'the factor is held whole')

    def proj_rows(self, eps, nocc, tau_points, mu, comm=None):
        self.require_one_rank('quasiparticle set', comm)
        if self.direct:
            # the axis is the frequencies (`direct_frequency_grid`)
            return ProjRows(df_chi0_direct(self.B, eps, nocc, tau_points),
                            self.B.shape[0])
        return ProjRows(df_polarizability_tau(self.B, eps, nocc, tau_points),
                        self.B.shape[0])

    def slices(self, states, comm=None):
        self.require_one_rank('quasiparticle set', comm)
        out = OwnedSlices(len(states), self.B.shape[::2], comm)
        for i in out.mine():
            out.put(i, np.array(self.B[:, int(states[i]), :]))
        return out

    def ov(self, eps, nocc, columns):
        if columns is not None:
            raise ValueError('the density-fitted C_ov is held whole')
        return particle_hole_factor(self.B, nocc)

    def zero_adjoints(self, naux, rows_block, eps, nocc, comm=None):
        if rows_block is not None:
            raise ValueError('the density-fitted adjoint is held whole')
        return [np.zeros_like(self.B)]

    def ov_backward(self, bars, eps, nocc, Cov_bar, columns, reduced,
                    comm=None):
        nvirt = self.B.shape[1] - nocc
        bars[0][:, :nocc, nocc:] += Cov_bar.reshape(-1, nocc, nvirt)

    def slice_backward(self, bars, p, Bp_bar, rows_block):
        bars[0][:, p, :] += Bp_bar

    def proj_backward(self, bars, proj_bar, eps, nocc, grid, mu, tau_indices,
                      rows_block, nranks, comm=None):
        slabs = (proj_bar.tau_slices(tau_indices)
                 if isinstance(proj_bar, ProjRows)
                 else ((k, proj_bar[k]) for k in range(len(grid.tau_points))))
        if self.direct:
            self.require_direct_grid(grid)
            nu = np.asarray(grid.tau_points)
            chi0_bar = np.zeros((len(nu),) + (self.B.shape[0],) * 2)
            for k, slab in slabs:
                chi0_bar[k] = slab
            e2, B_bar = df_chi0_direct_backward(chi0_bar, self.B, eps, nocc,
                                                nu)
        else:
            e2, B_bar = df_polarizability_backward_slabs(
                slabs, self.B, eps, nocc, grid.tau_points)
        bars[0] += B_bar
        return e2

    def chi0_rows(self, eps, nocc, grid, comm=None):
        self.require_one_rank('self-energy at zero frequency', comm)
        chi0 = (df_chi0_direct(self.B, eps, nocc, grid.omega_points)
                if self.direct else
                df_chi0_frequency(self.B, eps, nocc, grid))
        return ProjRows(chi0, self.B.shape[0])

    def chi0_backward(self, bars, chi0_bar, eps, nocc, grid, rows_block,
                      comm=None):
        whole = np.stack([chi0_bar[k] for k in range(len(chi0_bar))])
        e2, B_bar = (
            df_chi0_direct_backward(whole, self.B, eps, nocc,
                                    grid.omega_points)
            if self.direct else
            df_chi0_backward(whole, self.B, eps, nocc, grid))
        bars[0] += B_bar
        return e2

    def self_energy_points(self, Wt, eps, nocc, tau_points, mu, comm=None):
        return density_fitted_tau_points(self.B, Wt.rows, eps, nocc,
                                         tau_points, mu)

    def self_energy_backward(self, bars, Wt, eps, nocc, tau_points, mu, seeds,
                             rows_block, comm=None):
        e2, B_bar, Wt_bar = df_self_energy_backward(
            self.B, Wt.rows, eps, nocc, tau_points, mu, seeds)
        bars[0] += B_bar
        return e2, ProjRows(Wt_bar, self.B.shape[0])

    def zero_result(self):
        return np.broadcast_to(np.zeros(()), self.B.shape), None

    @staticmethod
    def result(bars):
        return bars[0], None


def read_on_tiles(factors, numerics, half_pairs=False):
    """The separable factors read in the grid tiles of the run's `numerics`,
    on every rank count (`SeparableFactors.on_tiles`, `half_pairs`); the
    density-fitted factor has none. A continued self-energy keeps every
    pair: its fit magnifies the rounding the half sum moves."""
    if isinstance(factors, SeparableFactors):
        factors.tile_gb = layout_tile_gb(numerics)
        factors.on_tiles = True
        factors.half_pairs = half_pairs


def axis_screening(factors, eps, nocc, grid, comm=None):
    """(W - 1 at this rank's frequencies {k: matrix}, W(tau) by rows), what a
    self-energy on the imaginary axis is built from. grid: the quadratures,
    chi0 the time-frequency grid of chi0 and to_tau (ntau, nfreq) the
    transform of W - 1 to the time points."""
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    chi0 = factors.chi0_rows(eps, nocc, grid.chi0, comm)
    naux = chi0.naux
    screened = {k: dyson_screening(c, None, correlation=True)
                for k, c in chi0.gather_slices(
                    partition(chi0.shape[0], rank, size))}
    del chi0
    return screened, screened_interaction_rows(screened, grid.to_tau, naux,
                                               comm)


def self_energy_adjoint(factors, screened, w_tau, eps, nocc, grid, mu, seeds,
                        rows_block=None, comm=None):
    """(eps_bar, e_sigma, bars) of the adjoints seeds(k) on Sigma^< and
    Sigma^> at the time points grid.tau: through the one self-energy build
    onto the factors and W(tau), and through W onto chi0. screened, w_tau:
    `axis_screening`. e_sigma is the self-energy's own part of eps_bar, whose
    propagators read eps - mu; bars the factors' adjoints, in tiles of
    `rows_block` grid points over ranks."""
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    naux = w_tau.naux
    bars = factors.zero_adjoints(naux, rows_block, eps, nocc, comm)
    e_sigma, w_bar = factors.self_energy_backward(
        bars, w_tau, eps, nocc, grid.tau, mu, seeds, rows_block, comm)
    # W(tau) = sum_nu c [W(nu) - 1]: back to each frequency's whole adjoint
    # on its owner, and through the inversion, W W_bar W
    w_nu = screened_interaction_rows(
        {k: a.copy() for k, a in w_bar.gather_slices(
            partition(len(grid.tau), rank, size))}, grid.to_tau.T, naux, comm)
    chi0_bar = {}
    for k, a in w_nu.gather_slices(
            partition(grid.to_tau.shape[1], rank, size)):
        w = screened[k] + np.eye(naux)
        a = w @ (0.5 * (a + a.T)) @ w
        chi0_bar[k] = 0.5 * (a + a.T)
    del w_nu, w_bar
    return (e_sigma + factors.chi0_backward(bars, chi0_bar, eps, nocc,
                                            grid.chi0, rows_block, comm),
            e_sigma, bars)
