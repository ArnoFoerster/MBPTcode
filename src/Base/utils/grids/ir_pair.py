"""One imaginary-time axis for the fermionic and the bosonic IR grid of a calculation.

`TimeFrequencyGrid.ir` gives each statistics its own transforms, split into the even and odd
sectors in tau. A two-particle calculation needs products of G and W at the same tau and the
values of both at any tau: `IRPair` carries everything on the tau points of the fermion grid,
as whole functions on (0, beta), and keeps the Matsubara points of both grids. The basis
functions u_l are those of one kernel, whatever the statistics, so one set of them expands
fermionic and bosonic functions alike; only their transforms uhat_l differ.
"""
import numpy as np

from src.Base.utils.grids.matsubara import IRBasis, matsubara_frequencies
from src.Base.utils.parallel.mpi_grid import broadcast, current_comm

# largest difference of the two statistics' u_l at which they count as one basis
SHARED_BASIS_TOL = 1e-9


class IRPair:
    """
    The tau points of an IR basis, the Matsubara points of both statistics, and the
    linear maps between them, each a fixed matrix built once:

        to_matsubara(f, stat)   tau values -> values at that statistics' iw_n
        to_tau(f, stat)         Matsubara values (n >= 0) -> tau values
        reflect(f)              f(tau) -> f(beta - tau)
        at_beta(f)              f(tau) -> f(beta^-)
        product_sum(trace)      (1/beta) sum_n Tr[a(iw_n) b(iw_n)] of two fermionic a, b
        tau_map(t, stat)        the matrix to values at any t in (-beta, beta)
        resample(n, f, stat)    values at the Matsubara indices n -> at this grid's
        from_tau(tau, f)        values at other tau points -> at this grid's

    The coefficients follow `IRBasis`: f(tau) = sum_l g_l u_l(x) with tau =
    beta (x + 1) / 2, and f(iw_n) = (beta/2) sum_l g_l uhat_l(n).

    grid_f, grid_b: the 'fermion' and 'boson' `TimeFrequencyGrid.ir` of one beta and
    omega_max; None on every rank but the first of a distributed calculation, which
    hands its grids to the others: an IR basis is not bit-reproducible between
    processes (threaded SVD), and every rank must transform with one grid.
    """

    def __init__(self, grid_f, grid_b):
        comm = current_comm()
        state = None
        if comm is None or comm.Get_rank() == 0:
            state = self._build(grid_f, grid_b)
        self.__dict__.update(broadcast(state, comm))

    @staticmethod
    def _build(grid_f, grid_b):
        for grid, stat in ((grid_f, 'fermion'), (grid_b, 'boson')):
            if grid.meta.get('statistics') != stat:
                raise ValueError(f"IRPair: expected the {stat} IR grid, got "
                                 f"{grid.meta.get('statistics')!r}")
        beta, omega_max = float(grid_f.meta['beta']), float(grid_f.meta['omega_max'])
        if (beta, omega_max) != (float(grid_b.meta['beta']), float(grid_b.meta['omega_max'])):
            raise ValueError('IRPair: the two grids differ in beta or omega_max')
        basis = {'fermion': grid_f.meta['basis'], 'boson': grid_b.meta['basis']}
        fb, bb = basis['fermion'], basis['boson']
        if fb.u.shape != bb.u.shape or not np.allclose(fb.u, bb.u, rtol=0,
                                                       atol=SHARED_BASIS_TOL):
            raise RuntimeError('IRPair: the fermionic and bosonic bases do not share their '
                               'tau functions, so one tau axis cannot carry both')
        n = {'fermion': np.asarray(grid_f.meta['n_matsubara']),
             'boson': np.asarray(grid_b.meta['n_matsubara'])}
        if n['boson'][0] != 0:
            raise RuntimeError('IRPair: the bosonic sampling set lacks Omega = 0')
        return IRPair._maps(beta, omega_max, basis, n, np.asarray(grid_f.tau_points))

    @classmethod
    def with_tail_sampling(cls, beta, omega_max, eps):
        """The pair of one beta and omega_max on the Matsubara points of
        `IRBasis.tail_matsubara_sampling`, for a cycle that feeds G(tau) back; built on
        rank 0 of a distributed calculation, as the constructor does."""
        comm = current_comm()
        state = None
        if comm is None or comm.Get_rank() == 0:
            basis = {stat: IRBasis(beta * omega_max, eps=eps, statistics=stat)
                     for stat in ('fermion', 'boson')}
            if not np.allclose(basis['fermion'].u, basis['boson'].u, rtol=0,
                               atol=SHARED_BASIS_TOL):
                raise RuntimeError('IRPair: the fermionic and bosonic bases do not share their '
                                   'tau functions, so one tau axis cannot carry both')
            tau = 0.5 * beta * (basis['fermion'].default_tau_sampling() + 1.0)
            state = cls._maps(float(beta), float(omega_max), basis,
                              {stat: b.tail_matsubara_sampling() for stat, b in basis.items()}, tau)
        pair = cls.__new__(cls)
        pair.__dict__.update(broadcast(state, comm))
        return pair

    @staticmethod
    def _maps(beta, omega_max, basis, n, tau):
        fb = basis['fermion']
        x = 2.0 * tau / beta - 1.0
        U = fb.u_at(x).T                                         # (ntau, L)
        fit_tau = np.linalg.pinv(U)                              # (L, ntau)
        state = {'beta': beta, 'omega_max': omega_max, 'basis': basis, 'n': n,
                 'tau': tau, 'iw': {}, 'to_iw': {}, '_from_iw': {},
                 '_u_tau': U, '_fit_tau': fit_tau,
                 'reflect_matrix': fb.u_at(-x).T @ fit_tau,
                 'beta_row': (fb.u_at(np.array([1.0])).T @ fit_tau)[0]}
        # int_{-1}^{1} u_l(x) u_m(-x) dx on the basis's own quadrature
        overlap = (fb.u * fb.wx) @ fb.u_at(-fb.x).T
        state['_product'] = -0.5 * beta * fit_tau.T @ overlap @ fit_tau
        for stat, b in basis.items():
            A = b.uhat(n[stat]).T                                # (nw, L)
            state['iw'][stat] = matsubara_frequencies(n[stat], beta, stat)
            state['to_iw'][stat] = 0.5 * beta * A @ fit_tau
            state['_from_iw'][stat] = (2.0 / beta) * U @ _stacked_fit(A)   # (ntau, 2 nw)
        return state

    @property
    def ntau(self):
        return len(self.tau)

    def nw(self, stat='fermion'):
        return len(self.n[stat])

    def to_matsubara(self, f_tau, stat):
        """(ntau, ...) real -> (nw, ...) complex."""
        return np.tensordot(self.to_iw[stat], f_tau, axes=1)

    def to_tau(self, f_iw, stat):
        """(nw, ...) complex on n >= 0 -> (ntau, ...) real. Real-in-tau data
        only: the negative half is the complex conjugate."""
        stacked = np.concatenate([f_iw.real, f_iw.imag], axis=0)
        return np.tensordot(self._from_iw[stat], stacked, axes=1)

    def to_tau_weights(self, stat):
        """(wr, wi) with to_tau(f)[k] = sum_n wr[k,n] Re f_n + wi[k,n] Im f_n."""
        nw = self.nw(stat)
        return self._from_iw[stat][:, :nw], self._from_iw[stat][:, nw:]

    def tau_map(self, t, stat):
        """(len t, ntau) matrix taking values on the tau points to values at
        any t in (-beta, beta), through the IR expansion, continued by
        f(t - beta) = -f(t) (fermion) or f(t) (boson)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        neg = t < 0
        x = 2.0 * np.where(neg, t + self.beta, t) / self.beta - 1.0
        E = self.basis['fermion'].u_at(x).T @ self._fit_tau
        if stat == 'fermion':
            E[neg] *= -1.0
        return E

    def resample(self, n, f_iw, stat):
        """Real-in-tau data given at the Matsubara indices n >= 0 -> its values at this
        grid's sampling points of `stat`; the data itself where the indices agree."""
        n = np.asarray(n)
        if np.array_equal(n, self.n[stat]):
            return f_iw
        A = self.basis[stat].uhat(n).T
        g = np.tensordot(_stacked_fit(A), np.concatenate([f_iw.real, f_iw.imag]), axes=1)
        return np.tensordot(self.basis[stat].uhat(self.n[stat]).T, g, axes=1)

    def from_tau(self, tau, f_tau):
        """Values given at the tau points of another sampling of this basis -> at this grid's;
        the data itself where the points agree."""
        tau = np.asarray(tau)
        if np.array_equal(tau, self.tau):
            return f_tau
        U = self.basis['fermion'].u_at(2.0 * tau / self.beta - 1.0).T
        return np.tensordot(self._u_tau @ np.linalg.pinv(U), f_tau, axes=1)

    def reflect(self, f_tau):
        return np.tensordot(self.reflect_matrix, f_tau, axes=1)

    def at_beta(self, f_tau):
        return np.tensordot(self.beta_row, f_tau, axes=1)

    def product_sum(self, trace):
        """(1/beta) sum_n Tr[a(iw_n) b(iw_n)] = -int_0^beta dtau Tr[a(beta - tau) b(tau)] of two
        fermionic functions, from trace[k, m] = Tr[a(tau_k) b(tau_m)].

        The integral is exact for any two functions the basis holds. Their product need not be
        one of them, so a sum over the sampling points fitted back to tau is not."""
        return float(np.einsum('km,km->', self._product, trace).real)

    def __repr__(self):
        return (f'IRPair(beta={self.beta:g}, omega_max={self.omega_max:.4g}, '
                f'ntau={self.ntau}, nw_f={self.nw("fermion")}, nw_b={self.nw("boson")})')


def _stacked_fit(A):
    """The least-squares map from the stacked real and imaginary parts of values A g to
    the real coefficients g, (L, 2 nw)."""
    return np.linalg.pinv(np.vstack([A.real, A.imag]))
