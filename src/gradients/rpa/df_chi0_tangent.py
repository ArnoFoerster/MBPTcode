"""chi0 on the density-fitted factor, its inverse 1 - chi0 and its adjoint, on
`Dual`s: the second-order twin of `df_space_time_adjoint`, and the dRPA
correlation energy's target for the analytic Hessian.

Either way chi0 is taken, summed directly in imaginary frequency or on the
separable chain's time grid, it is

    chi0_k = 2 sum_ia f_k(d_ia) b_ia b_ia^T,     d_ia = e_a - e_i,

    direct:     f_k(d) = -2 d / (d^2 + w_k^2)
    time grid:  f_k(d) = -sum_tau c_k,tau exp(-d tau)

so one pass serves both, with f, f' and f'' the only difference.
"""
import numpy as np

from src.gradients.dual import Dual, lift, matmul


class PairKernel:
    """f_k(d) and its first two derivatives at every point k of an axis."""

    def __init__(self, omega=None, tau=None, transform=None):
        """omega: the frequencies of the direct sum; or tau and transform
        (npoints, ntau), the time grid and its map onto the points."""
        self.omega = None if omega is None else np.asarray(omega, float)
        self.tau = None if tau is None else np.asarray(tau, float)
        self.transform = transform
        self.npoints = (len(self.omega) if tau is None
                        else np.asarray(transform).shape[0])

    @classmethod
    def of(cls, grid, direct):
        """The kernel of a chain's `TimeFrequencyGrid` at its frequencies."""
        if direct:
            return cls(omega=grid.omega_points)
        return cls(tau=grid.tau_points, transform=np.asarray(grid.cosft_wt))

    def __call__(self, k, d):
        if self.tau is None:
            u = d * d + self.omega[k] ** 2
            return (-2.0 * d / u, -2.0 / u + 4.0 * d * d / u ** 2,
                    12.0 * d / u ** 2 - 16.0 * d ** 3 / u ** 3)
        e = np.exp(-np.multiply.outer(self.tau, d))
        c = self.transform[k]
        return (-(c @ e), (c * self.tau) @ e, -((c * self.tau ** 2) @ e))


class PairSpace:
    """b_ia, (naux, nov), and d_ia of (eps, B), Duals or arrays."""

    def __init__(self, eps, B, nocc):
        eps, B = lift(eps), lift(B)
        self.naux, self.norb, self.nocc = B.v.shape[0], B.v.shape[1], nocc

        def ov(x):
            return None if x is None else np.ascontiguousarray(
                x[:, :nocc, nocc:]).reshape(self.naux, -1)

        def gaps(e):
            return None if e is None else (e[None, nocc:]
                                           - e[:nocc, None]).ravel()
        self.b = Dual(ov(B.v), ov(B.t))
        self.d = Dual(gaps(eps.v), gaps(eps.t))

    def chi0(self, kernel, k):
        f, f1, _ = kernel(k, self.d.v)
        b = self.b
        t = None
        if b.t is not None or self.d.t is not None:
            half = (b.t * (2.0 * f) if b.t is not None
                    else np.zeros_like(b.v))
            if self.d.t is not None:
                half = half + b.v * (f1 * self.d.t)
            t = half @ b.v.T
            t = t + t.T
        return Dual(2.0 * (b.v * f) @ b.v.T, t)

    def screening(self, kernel, k):
        """[1 - chi0_k]^-1."""
        chi0 = self.chi0(kernel, k)
        s = np.linalg.inv(np.eye(self.naux) - chi0.v)
        s = 0.5 * (s + s.T)
        return Dual(s, None if chi0.t is None else s @ chi0.t @ s)

    def adjoint(self):
        return PairAdjoint(self)


class PairAdjoint:
    """The adjoint of chi0's points gathered on b and d (`add`), and handed
    back on (eps, B) (`result`)."""

    def __init__(self, space):
        self.s = space
        self.b, self.d = lift(0.0), lift(0.0)

    def add(self, kernel, k, chi0_bar):
        """chi0_bar: a symmetric Dual on chi0_k."""
        s = self.s
        f, f1, f2 = kernel(k, s.d.v)
        q = matmul(chi0_bar, s.b)
        self.b = self.b + 4.0 * (q * s.d.apply(f, f1))
        self.d = self.d + 2.0 * ((s.b * q).sum(axis=0) * s.d.apply(f1, f2))

    def result(self):
        """(eps_bar, B_bar) Duals, B_bar the occupied-virtual block of B's
        shape."""
        s, o = self.s, self.s.nocc

        def put(x):
            if x is None:
                return None
            out = np.zeros((s.naux, s.norb, s.norb))
            out[:, :o, o:] = x.reshape(s.naux, o, -1)
            return out

        def gaps(x):
            if x is None:
                return None
            m, e = x.reshape(o, -1), np.zeros(s.norb)
            e[o:] += m.sum(axis=0)
            e[:o] -= m.sum(axis=1)
            return e
        return (Dual(gaps(self.d.v), gaps(self.d.t)),
                Dual(put(self.b.v), put(self.b.t)))


class DRPATarget:
    """E_c^dRPA = sum_k w_k / (2 pi) [ln det(1 - chi0_k) + tr chi0_k] as a
    target of `df_correlation.FactorCorrelation`; it reads no static
    shift."""

    def __init__(self, eps, B, nocc, grid, direct):
        self.eps, self.B, self.nocc = np.asarray(eps, float), B, nocc
        self.kernel = PairKernel.of(grid, direct)
        self.weights = np.asarray(grid.omega_weights) / (2.0 * np.pi)

    def _adjoints(self, eps, B):
        space = PairSpace(eps, B, self.nocc)
        out, eye = space.adjoint(), np.eye(space.naux)
        for k, w in enumerate(self.weights):
            out.add(self.kernel, k, w * (eye - space.screening(self.kernel,
                                                               k)))
        return out.result()

    def partials(self):
        e, b = self._adjoints(self.eps, self.B)
        return e.v, b.v, None

    def tangent(self, deps, dB, dO):
        e, b = self._adjoints(Dual(self.eps, deps), Dual(self.B, dB))
        return e.t, b.t, None
