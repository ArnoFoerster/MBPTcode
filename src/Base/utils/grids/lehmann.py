"""
Discrete Lehmann representation (Kaye, Chen, Parcollet, PRB 105, 235115
(2022)) on [0, beta] and the running imaginary-time integrals it makes
possible.

    f(t) = sum_j c_j K(t, w_j),   K(t, w) = -exp(-w t) / (1 + exp(-beta w)),

for 0 < t < beta, continued by f(t - beta) = s f(t) (s = -1 fermion, +1
boson). With the kernel factorized in each time ordering, a double integral
int dt2 int dt3 F(t2) f(t2 - t3) H(t3) becomes, pole by pole, the running
integrals

    I>(x) = int_0^x dt K(x - t, w) H(t),    I<(x) = s int_x^beta dt K(x - t + beta, w) H(t),

evaluated on a panel grid by recursions whose every exponential is at most
one, the integral over a panel done by product integration (H interpolated on
the panel's Gauss-Legendre nodes, the exponential integrated exactly).
"""
import os
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import qr

from src.Base.numerics.constants import (DLR_MU_POINTS, DLR_MU_SWITCH, DLR_PANEL_POINTS,
                                         DLR_RUNNING_BLOCK)
from src.Base.utils.parallel.threads import openmp_threads, row_map


class PanelGrid:
    """Gauss-Legendre panels on [0, beta] with the given interior breakpoints,
    graded towards every breakpoint. Nodes in increasing
    order; panels[p] = (a, b, slice of the panel's nodes)."""

    def __init__(self, breaks, beta, h0, npts, ratio):
        b = np.unique(np.clip(np.concatenate([[0.0, beta], breaks]), 0.0, beta))
        x, w, panels, start = [], [], [], 0
        g, gw = leggauss(npts)
        for lo, hi in zip(b[:-1], b[1:]):
            length = hi - lo
            left, h = [0.0], h0
            while left[-1] + h < 0.5 * length:
                left.append(left[-1] + h)
                h *= ratio
            left = np.array(left + [0.5 * length])
            edges = lo + np.concatenate([left, length - left[-2::-1]])
            for a, c in zip(edges[:-1], edges[1:]):
                x.append(0.5 * (a + c) + 0.5 * (c - a) * g)
                w.append(0.5 * (c - a) * gw)
                panels.append((a, c, slice(start, start + npts)))
                start += npts
        self.beta = beta
        self.x = np.concatenate(x)
        self.w = np.concatenate(w)
        self.panels = panels
        self.npts = npts
        self.g = g
        # Lagrange basis on the reference GL nodes, through Legendre polynomials
        self.Vinv = np.linalg.inv(legvander(g, npts - 1))

    def basis(self, a, b, t):
        """Lagrange basis of panel [a, b] at points t: (len t, npts)."""
        s = (2.0 * np.asarray(t) - a - b) / (b - a)
        return legvander(s, self.npts - 1) @ self.Vinv


class RunningSet:
    """I>(x_k) + I<(x_k) of many poles w at once on a PanelGrid with the loop
    over poles inside the array operations. The panel moments do not depend
    on the statistics, which only signs I<; one set serves both.

    Every panel step of either recursion is one form,

        T = S f_panel + E (x) acc,    acc <- a acc + F f_panel,

    with the factors c = 1 / (1 + e^{-beta |w|}) and the exponential weights
    of each pole folded into S (r, q, q), E (r, q), a (r) and F (r, q) once,
    here; T is written into I> or added into I<. The columns are taken in
    blocks of DLR_RUNNING_BLOCK doubles of T, so the steps run in cache and
    the result is written once and updated once."""

    def __init__(self, grid, w):
        self.grid = grid
        self.w = np.asarray(w, dtype=float)
        self.groups = []
        beta = grid.beta
        for up in (True, False):
            idx = np.flatnonzero((self.w >= 0) == up)
            if len(idx) == 0:
                continue
            lam = np.abs(self.w[idx])
            c = 1.0 / (1.0 + np.exp(-beta * lam))
            one = np.ones_like(lam)
            steps = []
            for a, b, sl in grid.panels:
                xs = grid.x[sl]
                aa, bb = np.full(len(xs), a), np.full(len(xs), b)
                S_gt = _moments_set(grid, a, b, aa, xs, lam, up)
                F = _moments_set(grid, a, b, aa[:1], bb[:1], lam, up)[:, 0]
                S_lt = _moments_set(grid, a, b, xs, bb, lam, up)
                decay = np.exp(-lam * (b - a))
                if up:
                    # I>: forward, decays from below; I<: backward, weighted from beta
                    forward = (-c[:, None, None] * S_gt,
                               -c[:, None] * np.exp(-np.outer(lam, xs - a)), decay, F)
                    scale = np.exp(-lam * (beta - b))
                    E = -c[:, None] * np.exp(-np.outer(lam, xs))
                    backward = (E[:, :, None] * scale[:, None, None] * S_lt, E, one,
                                scale[:, None] * F)
                else:
                    # I>: forward, weighted by exp(-lam t); I<: backward, decays from above
                    scale = np.exp(-lam * a)
                    E = -c[:, None] * np.exp(-np.outer(lam, beta - xs))
                    forward = (E[:, :, None] * scale[:, None, None] * S_gt, E, one,
                               scale[:, None] * F)
                    backward = (-c[:, None, None] * S_lt,
                                -c[:, None] * np.exp(-np.outer(lam, b - xs)), decay, F)
                steps.append((forward, backward))
            self.groups.append((idx, steps))

    def apply(self, f, stat, poles=slice(None), threads=None, poles_last=False):
        """I> + I< for f (N, ...) of the poles w[poles] (a slice): (r, N, ...),
        or with poles_last=True (N, ..., r); stat 'fermion' or 'boson' sets s
        in I<. The recursions are element-wise work, so the columns of f are
        cut over `threads` Python threads (default `_element_threads`,
        `threads.row_map`); every column is made by the same operations at
        any count."""
        sign = -1.0 if stat == 'fermion' else 1.0
        N, tail = f.shape[0], f.shape[1:]
        fm = f.reshape(N, -1)
        start, stop, _ = poles.indices(len(self.w))
        r, dtype = stop - start, np.result_type(f, float)
        if poles_last:
            res = np.empty((N, fm.shape[1], r), dtype=dtype)
            row_map(lambda c0, c1: self._apply(fm[:, c0:c1], res[:, c0:c1], sign,
                                               start, stop, True),
                    fm.shape[1], _element_threads() if threads is None else threads)
            return res.reshape((N,) + tail + (r,))
        res = np.empty((r, N, fm.shape[1]), dtype=dtype)
        row_map(lambda c0, c1: self._apply(fm[:, c0:c1], res[:, :, c0:c1], sign,
                                           start, stop),
                fm.shape[1], _element_threads() if threads is None else threads)
        return res.reshape((r, N) + tail)

    def _apply(self, fm, res, sign, start, stop, poles_last=False):
        """`apply` on the columns fm (N, M), written into res (r, N, M), or
        (N, M, r) with poles_last."""
        M = fm.shape[1]
        q = self.grid.npts
        panels = self.grid.panels
        for idx_all, steps_all in self.groups:
            keep = (idx_all >= start) & (idx_all < stop)
            if not np.any(keep):
                continue
            idx, r = idx_all[keep] - start, int(keep.sum())
            steps = [tuple(tuple(m[keep] for m in step) for step in pair)
                     for pair in steps_all]
            width = max(1, DLR_RUNNING_BLOCK // (r * q))
            for c0 in range(0, M, width):
                cols = slice(c0, min(M, c0 + width))
                f = fm[:, cols]
                for back in (False, True):
                    acc = np.zeros((r, f.shape[1]), dtype=res.dtype)
                    order = zip(panels[::-1], steps[::-1]) if back else zip(panels, steps)
                    for (_, _, sl), pair in order:
                        S, E, a, F = pair[back]
                        fp = f[sl]
                        T = np.matmul(S, fp)
                        T += E[:, :, None] * acc[:, None, :]
                        if back and sign < 0:
                            np.negative(T, out=T)
                        if poles_last:
                            T = T.transpose(1, 2, 0)
                            if back:
                                res[sl, cols, idx] += T
                            else:
                                res[sl, cols, idx] = T
                        elif back:
                            res[idx, sl, cols] += T
                        else:
                            res[idx, sl, cols] = T
                        acc *= a[:, None]
                        acc += F @ fp


def kernel(t, w, beta):
    """K(t, w) for 0 <= t <= beta, any real w, without overflow: (len t, len w)."""
    t = np.asarray(t, dtype=float)[:, None]
    w = np.asarray(w, dtype=float)[None, :]
    pos = w >= 0
    out = np.empty(np.broadcast(t, w).shape)
    wp = np.where(pos, w, 0.0)
    wn = np.where(pos, 0.0, w)
    kp = -np.exp(-wp * t) / (1.0 + np.exp(-beta * wp))
    kn = -np.exp(wn * (beta - t)) / (1.0 + np.exp(beta * wn))
    out[...] = np.where(pos, kp, kn)
    return out


def _graded_panels(lo, hi, h0, ratio, npts):
    """GL nodes/weights on [lo, hi], panels growing by `ratio` from h0 at both ends."""
    length = hi - lo
    left, h = [0.0], h0
    while left[-1] + h < 0.5 * length:
        left.append(left[-1] + h)
        h *= ratio
    left = np.array(left + [0.5 * length])
    edges = lo + np.concatenate([left, length - left[-2::-1]])
    x, wq = leggauss(npts)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * wq).ravel()


def even_kernel(t, w, beta):
    """K(t, w) + K(t, -w) for w > 0, K(t, 0) at w = 0: the basis of a bosonic
    f(t) = f(beta - t), (len t, len w)."""
    w = np.asarray(w, dtype=float)
    K = kernel(t, w, beta) + kernel(t, -w, beta)
    K[:, w == 0] *= 0.5
    return K


def even_pairs(w):
    """The poles (w, -w) of nonnegative even-DLR frequencies w in one list,
    and the slice of that list each w owns."""
    out, groups = [], []
    for x in np.asarray(w, dtype=float):
        start = len(out)
        out += [x] if x == 0 else [x, -x]
        groups.append((start, len(out)))
    return np.array(out), groups


def poles(beta, omega_max, eps, even=False):
    """DLR frequencies for Lambda = beta omega_max at tolerance eps, by a pivoted
    QR of the kernel on fine tau and omega grids (rows L2-weighted); with
    even=True the nonnegative ones of `even_kernel`."""
    t, wt = _graded_panels(0.0, beta, 0.1 / omega_max, 2.0, DLR_PANEL_POINTS)
    # omega: graded towards 0 from both sides, out to +-omega_max
    wpos, _ = _graded_panels(0.0, 2.0 * omega_max, 0.1 / beta, 2.0, DLR_PANEL_POINTS)
    wpos = wpos[wpos <= omega_max]
    w = wpos if even else np.concatenate([-wpos[::-1], wpos])
    K = (even_kernel if even else kernel)(t, w, beta) * np.sqrt(wt)[:, None]
    _, R, piv = qr(K, mode='economic', pivoting=True)
    d = np.abs(np.diag(R))
    r = int(np.sum(d > eps * d[0]))
    return np.sort(w[piv[:r]])


def fit(values_at, w, beta, even=False):
    """DLR coefficients c (r, ...) from a function evaluable on any t in [0, beta]
    (values_at(t) -> (len t, ...)), by least squares on a fine graded grid;
    even=True in the basis of `even_kernel`."""
    omega_max = float(np.max(np.abs(w)))
    t, wt = _graded_panels(0.0, beta, 0.05 / max(omega_max, 1.0 / beta), 2.0, DLR_PANEL_POINTS)
    A = (even_kernel if even else kernel)(t, w, beta) * np.sqrt(wt)[:, None]
    F = values_at(t)
    shape = F.shape[1:]
    rhs = F.reshape(len(t), -1) * np.sqrt(wt)[:, None]
    c, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return c.reshape((len(w),) + shape)


def evaluate(c, w, beta, t, stat):
    """sum_j c_j K(t, w_j) for t in (-beta, beta), continued with the statistics."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    neg = t < 0
    tt = np.where(neg, t + beta, t)
    K = kernel(tt, w, beta)
    out = np.tensordot(K, c, axes=1)
    if stat == 'fermion':
        out[neg] *= -1.0
    return out


def _element_threads():
    """Threads for element-wise work: the OpenMP pool's count, or
    OMP_NUM_THREADS where the pool cannot be read (no threadpoolctl)."""
    return max(openmp_threads(), int(os.environ.get('OMP_NUM_THREADS', '1') or 1))


@lru_cache(maxsize=None)
def _gauss(q):
    """Gauss-Legendre nodes and weights on [-1, 1], computed once per order."""
    g, gw = leggauss(q)
    g.setflags(write=False)
    gw.setflags(write=False)
    return g, gw


@lru_cache(maxsize=None)
def _monomial_inverse(q):
    """Values at the q Gauss-Legendre points of [0, 1] -> monomial coefficients."""
    sig = 0.5 * (_gauss(q)[0] + 1.0)
    out = np.linalg.inv(sig[:, None] ** np.arange(q))
    out.setflags(write=False)
    return out


def _mu(x, q):
    """mu_m(x) = int_0^1 exp(-x s) s^m ds, m < q, for an array x >= 0: (len x, q);
    Gauss-Legendre for x < DLR_MU_SWITCH, the upward recursion (stable for x > m) above."""
    x = np.asarray(x, dtype=float)
    out = np.empty((len(x), q))
    small = x < DLR_MU_SWITCH
    if np.any(small):
        g, gw = _gauss(DLR_MU_POINTS)
        s, ws = 0.5 * (g + 1.0), 0.5 * gw
        out[small] = (ws * np.exp(-np.outer(x[small], s))) @ (s[:, None] ** np.arange(q))
    if np.any(~small):
        xl = x[~small]
        ex = np.exp(-xl)
        m = (1.0 - ex) / xl
        out[~small, 0] = m
        for k in range(1, q):
            m = (k * m - ex) / xl
            out[~small, k] = m
    return out


def _moments_set(grid, a, b, u, v, lams, ref_upper):
    """int_u^v exp(-lam |t - ref|) l_i(t) dt for the Lagrange basis l_i of panel
    [a, b], every rate lam at once, ref = v (ref_upper) or u, by the monomial
    moments of the interpolant in the scaled distance from ref:
    (len lams, len u, npts)."""
    q = grid.npts
    L = np.asarray(v, dtype=float) - np.asarray(u, dtype=float)
    ref = np.asarray(v if ref_upper else u, dtype=float)
    sgn = -1.0 if ref_upper else 1.0
    sig = 0.5 * (_gauss(q)[0] + 1.0)
    Vinv = _monomial_inverse(q)
    t = ref[:, None] + sgn * L[:, None] * sig[None, :]
    E = grid.basis(a, b, t.ravel()).reshape(len(L), q, q)
    coef = np.einsum('mj,kji->kmi', Vinv, E)                     # (K, m, i)
    lams = np.asarray(lams, dtype=float)
    mu = _mu(np.outer(lams, L).ravel(), q).reshape(len(lams), len(L), q)
    return L[None, :, None] * np.einsum('rkm,kmi->rki', mu, coef)
