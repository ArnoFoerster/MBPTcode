"""The non-symmetric folded Davidson: fixed points w = lambda(w) of a frequency-dependent (folded) operator, and
single roots of a fixed one.

A folded operator A(w) = S + U (w - D)^-1 W with D diagonal (CC2 with its doubles folded onto the singles) is known
through the images of each trial vector v: S v and frequency images F_n v, with
    A(w) v ~ S v + sum_n c_n(w) F_n v
for weights c_n(w) the caller's model gives: the Lagrange basis of Chebyshev nodes w_p with F_p v the fold at the
nodes (folded_davidson; the interpolation error falls like (|w - w_p| / dist(w, poles of (w - D)^-1))^P), or the
powers (wc - w)^n with F_n the Taylor coefficients about wc (model_root; no F_n: a fixed operator). The subspace
problem is then solved at any w without new products, and the roots are finished by an exact solve at their own w by
the caller.

FoldedSubspace holds the orthonormal trial vectors and their images in Rows (host memory, or a mapped file past the
host budget: Solvers.rows), adds vectors by two classical Gram-Schmidt passes (unit length first when `normalize`:
a small late residual is a new direction, not a linear dependence), and gives the projected matrices and the Ritz
vector and image of subspace coefficients. Its two drivers:

- folded_davidson: the nstates lowest fixed points in one subspace; the t-th root is the fixed point of the t-th
  lowest (real part) eigenvalue of the projected model, found by a secant in w; a full subspace is compressed onto
  the current Ritz vectors, the images following by the same combination (no new products).
- model_root: one root, the Ritz vector closest to the previous one among those apart from the vectors to avoid, w
  the fixed point of the projected model; a full subspace restarts thick on the current and previous Ritz vectors
  and the vectors to avoid.

Both precondition the residual by (w - diag + PRECONDITIONER_SHIFT)^-1 and read their cycle caps, subspace sizes
and tolerances from Numerics.cc3 (max_cycle, max_space, omega_max_iter, subspace_omega_tol, folded_res_tol). Not
for symmetric problems (Solvers.davidson.solve_symmetric).
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import FOLDED_LINDEP_TOL, PRECONDITIONER_SHIFT
from src.Base.numerics.numerics import numerics_or_default
from src.Solvers.rows import Rows, diis_directory, host_budget_gb, solver_store


class FoldedNotConverged(RuntimeWarning):
    """The interpolated folded Davidson or a subspace fixed point stopped short of its tolerance; the last roots
    are kept (they only start the exact solves that follow)."""


def overlap(x, y):
    """|cos| of the angle between two vectors."""
    return abs(float(np.dot(x, y))) / (np.linalg.norm(x) * np.linalg.norm(y))


def closest_root(count, overlap_with, prev, avoid):
    """Index of the root (of `count`) whose vector is closest to prev, apart from the roots whose overlap with one of the
    vectors to avoid is above 0.5 (all roots if none is left); overlap_with(k, v) the overlap of root k with v."""
    ok = [k for k in range(count) if all(overlap_with(k, a) <= 0.5 for a in avoid)] or list(range(count))
    return max(ok, key=lambda k: overlap_with(k, prev))


class FoldedSubspace:
    """Orthonormal trial vectors with their images, images(v) = (S v, [F_n v]), each kind stacked in one Rows of
    `capacity` rows (grown if needed) in host memory or in a mapped file of `store`."""

    def __init__(self, images, capacity, store=None, normalize=True):
        self.images, self.normalize = images, normalize
        self.basis, self.s, self.f = Rows(capacity, store), Rows(capacity, store), Rows(capacity, store)

    def __len__(self):
        return len(self.basis)

    def add(self, vectors):
        """Each vector orthogonalized against the subspace (two passes) and kept with its images unless it falls
        below FOLDED_LINDEP_TOL."""
        for v in vectors:
            v = np.array(v, dtype=float)
            if self.normalize:
                v = v / np.linalg.norm(v)
            for _ in range(2):
                for q in self.basis:
                    v -= np.dot(q, v) * q
            norm = np.linalg.norm(v)
            if norm > FOLDED_LINDEP_TOL:
                v /= norm
                sv, fv = self.images(v)
                self.basis.append(v)
                self.s.append(sv)
                self.f.append(np.asarray(fv, dtype=float).reshape(-1, v.size))

    def matrices(self):
        """(V, V (S V)^T, [V (F_n V)^T]): the trial vectors and the projected images."""
        vm = self.basis.view()
        h0 = vm @ self.s.view().T
        hn = np.einsum('in,jkn->kij', vm, self.f.view())
        return vm, h0, hn

    def ritz(self, y, weights):
        """(x, A(w) x) of the subspace coefficients y at the model weights c_n(w): x = y V, S x + sum_n c_n F_n x."""
        x = y @ self.basis.view()
        return x, y @ self.s.view() + np.einsum('j,k,jkn->n', y, weights, self.f.view())

    def replace(self, basis, s, f):
        """The subspace set to new vectors and their images (combinations of the kept ones, made apart from them)."""
        for rows, arr in zip((self.basis, self.s, self.f), (basis, s, f)):
            rows.replace(arr)


def chebyshev_nodes(lo, hi, p):
    """p Chebyshev nodes of the first kind on [lo, hi]."""
    k = np.arange(p)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos((2 * k + 1) * np.pi / (2 * p))


def lagrange_weights(nodes, w):
    """l_p(w) for the Lagrange basis of the nodes."""
    out = np.ones(len(nodes))
    for p, wp in enumerate(nodes):
        for q, wq in enumerate(nodes):
            if q != p:
                out[p] *= (w - wq) / (wp - wq)
    return out


def _fixed_point(h0, hp, nodes, t, w, num):
    """Fixed point w = lambda_t(w) of the projected model and its right eigenvector (secant in w, at most
    num.omega_max_iter steps to num.subspace_omega_tol; num the cc3 section)."""
    hist = []
    for _ in range(num.omega_max_iter):
        h = h0 + np.tensordot(lagrange_weights(nodes, w), hp, axes=1)
        lam, vec = np.linalg.eig(h)
        order = np.argsort(lam.real)
        lam_t, y = float(lam[order[t]].real), vec[:, order[t]].real
        g = lam_t - w
        hist.append((w, g))
        if abs(g) < num.subspace_omega_tol:
            return lam_t, y
        if len(hist) > 1 and hist[-1][1] != hist[-2][1]:
            (w0, g0), (w1, g1) = hist[-2], hist[-1]
            w = w1 - g1 * (w1 - w0) / (g1 - g0)
        else:
            w = lam_t
    flag('ee_cc3_folded_not_converged', f'folded subspace fixed point {t} not self-consistent (|lambda - w| '
         f'{abs(g):.2e}); the last one is kept', FoldedNotConverged)
    return lam_t, y


def folded_davidson(images, nodes, diag, x0, nstates, numerics=None):
    """The nstates lowest fixed points of the interpolated folded operator: [(w, x)] sorted by w, each at residual
    norm below the cc3 section's folded_res_tol (within its max_cycle iterations on at most max_space vectors).

    images(v) -> (S v, [F_p v for p]); x0: start vectors (at least nstates); numerics: the run's (None: defaults)."""
    num = numerics_or_default(numerics).cc3
    tol, max_cycle, max_space = num.folded_res_tol, num.max_cycle, num.max_space
    space = FoldedSubspace(images, max(max_space, len(x0)), normalize=False)
    space.add(x0)
    ws = [None] * nstates
    for cycle in range(max_cycle):
        vm, h0, hp = space.matrices()
        roots, residuals = [], []
        for t in range(nstates):
            w0 = ws[t] if ws[t] is not None else float(np.sort(np.linalg.eigvals(h0 + hp.mean(0)).real)[t])
            w, y = _fixed_point(h0, hp, nodes, t, w0, num)
            ws[t] = w
            x, sigma = space.ritz(y, lagrange_weights(nodes, w))
            roots.append((w, x / np.linalg.norm(x)))
            residuals.append((sigma - w * x) / np.linalg.norm(x))
        if max(np.linalg.norm(r) for r in residuals) < tol:
            return sorted(roots, key=lambda r: r[0])
        new = [r / (w - diag + PRECONDITIONER_SHIFT) for (w, _), r in zip(roots, residuals) if np.linalg.norm(r) >= tol]
        if len(space) + len(new) > max_space:
            # compress onto the Ritz vectors; their images are the same combinations of the stored ones
            q = np.linalg.qr(np.array([x for _, x in roots]).T)[0]
            comb = vm @ q
            space.replace(q.T, comb.T @ space.s.view(), np.einsum('jk,jpn->kpn', comb, space.f.view()))
        space.add(new)
    flag('ee_cc3_folded_not_converged', f'folded Davidson not converged in {max_cycle} cycles (largest residual '
         f'{max(np.linalg.norm(r) for r in residuals):.2e}); the last roots are kept', FoldedNotConverged)
    return sorted(roots, key=lambda r: r[0])


def model_root(images, wc, x0, diag, avoid, res_tol, diis_dir=None, numerics=None):
    """Davidson for one root of the model A(w) = S + sum_n (wc - w)^n F_n, images(v) = (S v, [F_n v]) (no F_n:
    a fixed operator): w the fixed point of the projected model, the Ritz vector the one closest to the previous one
    among those apart from the vectors to avoid. Returns (w, x, residual norm): below res_tol, else the last Ritz
    pair after the cc3 section's max_cycle cycles (the caller flags it); a thick restart at its max_space vectors, the
    projected fixed point to subspace_omega_tol within omega_max_iter steps (numerics: the run's; None: defaults).
    The subspace is in host memory, or in a mapped file of diis_directory(diis_dir) where it (with the copies a cycle
    makes) would pass the host budget."""
    num = numerics_or_default(numerics).cc3
    cap = num.max_space + len(avoid) + 2
    store = solver_store(4 * cap, diag.size, host_budget_gb(), diis_directory(diis_dir))
    space = FoldedSubspace(images, cap, store)
    space.add([x0] + list(avoid))
    prev, w, y_prev = x0, wc, None
    for cycle in range(num.max_cycle):
        vm, h0, hn = space.matrices()
        for _ in range(num.omega_max_iter):
            c = (wc - w) ** np.arange(len(hn))
            lam, vec = np.linalg.eig(h0 + np.tensordot(c, hn, axes=1))
            xs = vec.real.T @ vm
            k = closest_root(len(lam), lambda k, v: overlap(xs[k], v), prev, avoid)
            done = abs(lam[k].real - w) < num.subspace_omega_tol
            w = float(lam[k].real)
            if done:
                break
        y = vec[:, k].real
        x, sigma = space.ritz(y, (wc - w) ** np.arange(len(hn)))
        norm = np.linalg.norm(x)
        res = (sigma - w * x) / norm
        prev = x / norm
        if np.linalg.norm(res) < res_tol:
            return w, prev, float(np.linalg.norm(res))
        if len(space) >= num.max_space:
            # thick restart on the current and the previous Ritz vector and the vectors to avoid, all in the
            # span; the images follow by the same combinations (no new products)
            cols = [y] + ([np.pad(y_prev, (0, len(y) - len(y_prev)))] if y_prev is not None else [])
            cols += [vm @ a for a in avoid]
            q = np.linalg.qr(np.array(cols).T)[0]
            space.replace(q.T @ vm, q.T @ space.s.view(), np.einsum('jm,jkn->mkn', q, space.f.view()))
            y_prev = None
        else:
            y_prev = y
        space.add([res / (w - diag + PRECONDITIONER_SHIFT)])
    return w, prev, float(np.linalg.norm(res))
