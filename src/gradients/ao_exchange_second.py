"""The interpolated exchange on an AO-product fit and its first and second
nuclear derivatives at fixed AO densities, on the fit's own (`ao_fit_second`).

With the fit's collocation X and coefficients M, and U = sum_w c_w V_w the
two-centre metrics of the exchange's channels (w = 0 the bare one, V),

    K[B] = X^T [(X B X^T) o Z] X,     Z = M^T U M,
    Tr[A K[B]] = sum_gh Z o W_A o W_B,   W_A = X A X^T,

whose adjoints at fixed A and B are

    T = W_A o W_B,   M_bar = 2 U M T,   U_bar = M T M^T,
    X_bar = 2 [(Z o W_B) X A + (Z o W_A) X B].

The bare channel's share of U_bar joins the fit's V; an attenuated metric
enters nowhere else, and closes on its own derivative integrals.
"""
import copy

import numpy as np

from src.gradients.ao_fit_second import FitAdjoint
from src.gradients.df_second_derivative import two_centre_second


class _Metric:
    """An attenuated two-centre metric and its nuclear derivatives."""

    def __init__(self, auxmol, omega):
        self.auxmol, self.omega = auxmol, omega
        with auxmol.with_range_coulomb(omega):
            self.V = auxmol.intor('int2c2e', aosym='s1')
            self.v1 = auxmol.intor('int2c2e_ip1', comp=3)

    def second(self, Q):
        with self.auxmol.with_range_coulomb(self.omega):
            return two_centre_second(self.auxmol, Q)


class AOProductExchange:
    """K of the channels [(omega, weight)] on `fit`, a `FitDerivatives`
    (module docstring). Along a direction v (natm, 3):

      matrix(v, X)             K^v[X],
      fixed_second(A, B)       the part of Tr[A K^xy[B]] formed once,
      columns(v, held, pairs)  its part along v for held = (A, B), plus
                               Tr[A K^x[B]] over the pairs,
      rest()                   what `columns` left out, for each of its
                               calls in order (`FitAdjoint.rest`)."""

    def __init__(self, fit, channels):
        self.fit = fit
        self._metrics = {}
        self._set(channels)

    def _set(self, channels):
        self.weight = sum(w for o, w in channels if o == 0.0)
        self.attenuated = []
        U = self.weight * self.fit.V
        for o, w in channels:
            if o != 0.0:
                if o not in self._metrics:
                    self._metrics[o] = _Metric(self.fit.auxmol, o)
                self.attenuated.append((w, self._metrics[o]))
                U = U + w * self._metrics[o].V
        self.U = U
        self.UM = U @ self.fit.M
        self.Z = self.fit.M.T @ self.UM
        self._held = self._along = None
        self._ran = []

    def with_channels(self, channels):
        """The same exchange with other channels, on the same fit."""
        out = copy.copy(self)
        out._set(channels)
        return out

    def expect(self, directions):
        self.fit.expect(directions)

    # ---------------------------------------------------------- the operator
    def _tangents(self, v):
        """(the fit's tangents, dU, dZ) along v, held for the last one."""
        t = self.fit.along(v)
        if self._along is None or self._along[0] is not t:
            dU = self.weight * t.V
            for w, m in self.attenuated:
                dU = dU + w * self.fit.metric_along(t.v, m.v1)
            dZ = t.M.T @ self.UM
            dZ += dZ.T
            dZ += self.fit.M.T @ (dU @ self.fit.M)
            self._along = (t, dU, dZ)
        return self._along

    def _dressed(self, P):
        """W = X P X^T."""
        X = self.fit.X
        return X @ P @ X.T

    def _dressed_along(self, t, P):
        w = t.X @ P @ self.fit.X.T
        return w + w.T

    def matrix(self, v, P):
        """K^v[P], P symmetric."""
        t, _, dZ = self._tangents(v)
        X, W = self.fit.X, self._dressed(P)
        half = t.X.T @ ((W * self.Z) @ X)
        return half + half.T + X.T @ (
            (self._dressed_along(t, P) * self.Z + W * dZ) @ X)

    # ---------------------------------------------- the energy Tr[A K[B]]
    def _hold(self, A, B):
        """The adjoints of Tr[A K[B]] and their reverse pass through the
        fit, kept for the last pair."""
        held = self._held
        if (held is None or not np.array_equal(held['A'], A)
                or not np.array_equal(held['B'], B)):
            X, M = self.fit.X, self.fit.M
            WA, WB = self._dressed(A), self._dressed(B)
            T = WA * WB
            MT = M @ T
            Q = MT @ M.T
            X_bar = 2.0 * ((self.Z * WB) @ (X @ A) + (self.Z * WA) @ (X @ B))
            held = self._held = dict(
                A=A.copy(), B=B.copy(), WA=WA, WB=WB, T=T, MT=MT, Q=Q,
                adjoint=FitAdjoint(self.fit, X_bar, 2.0 * self.UM @ T,
                                   self.weight * Q))
        return held

    def force(self, A, B):
        """(natm, 3): Tr[A K^x[B]]."""
        held = self._hold(A, B)
        out = held['adjoint'].force()
        for w, m in self.attenuated:
            out += w * self._on_metric(m, held['Q'])
        return out

    def _on_metric(self, m, Q):
        out = np.zeros((self.fit.mol.natm, 3))
        np.add.at(out, self.fit.on, -2.0 * np.einsum('xPQ,PQ->Px', m.v1, Q))
        return out

    def fixed_second(self, A, B):
        """(natm, natm, 3, 3) (class docstring)."""
        if not (np.any(A) and np.any(B)):
            return 0.0
        held = self._hold(A, B)
        out = held['adjoint'].second()
        for w, m in self.attenuated:
            out = out + w * m.second(held['Q'])
        return out

    def columns(self, v, held, pairs):
        """(natm, 3) (class docstring)."""
        pairs = [(A, B) for A, B in pairs if np.any(A) and np.any(B)]
        run = bool(pairs) or (np.any(held[0]) and np.any(held[1]))
        self._ran.append(run)
        if not run:
            return np.zeros((self.fit.mol.natm, 3))
        h = self._hold(*held)
        t, dU, dZ = self._tangents(v)
        X, M, Z = self.fit.X, self.fit.M, self.Z
        A, B, WA, WB = h['A'], h['B'], h['WA'], h['WB']
        dWA, dWB = self._dressed_along(t, A), self._dressed_along(t, B)
        dT = dWA * WB + WA * dWB
        dX_bar = ((dZ * WB + Z * dWB) @ (X @ A) + (Z * WB) @ (t.X @ A)
                  + (dZ * WA + Z * dWA) @ (X @ B) + (Z * WA) @ (t.X @ B))
        for P, R in pairs:
            WP, WR = self._dressed(P), self._dressed(R)
            dT += WP * WR
            dX_bar += (Z * WR) @ (X @ P) + (Z * WP) @ (X @ R)
        dM_bar = 2.0 * ((dU @ M + self.U @ t.M) @ h['T'] + self.UM @ dT)
        dQ = h['MT'] @ t.M.T
        dQ += dQ.T
        dQ += M @ dT @ M.T
        out = h['adjoint'].column(t, 2.0 * dX_bar, dM_bar, self.weight * dQ)
        for w, m in self.attenuated:
            out += w * self._on_metric(m, dQ)
        return out

    def rest(self):
        """(calls, natm, 3) (class docstring)."""
        natm = self.fit.mol.natm
        found = iter(() if self._held is None
                     else self._held['adjoint'].rest())
        out = [next(found) if run else np.zeros((natm, 3))
               for run in self._ran]
        self._ran = []
        return np.array(out).reshape(-1, natm, 3)
