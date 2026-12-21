"""The one distributed non-symmetric Davidson: one root of a non-Hermitian, possibly omega-dependent operator,
followed by its weight on a target unit vector or on a guess vector, with the trial space split by rows over the
ranks.

Problem-agnostic: the caller gives a matvec callback on plain arrays (numpy, or cupy for device arrays), the diagonal
and a collectives object (`src.Base.utils.parallel.collectives`); nothing here knows what the operator is.

Operator interface
------------------
* matvec(x) is omega-free. It returns either one image y = A x, or a stack (y_0, ..., y_K) of the order-n images of
  an operator polynomial in omega, A(omega) = sum_n omega^n F_n, y_n = F_n x. A linear problem returns y (K = 0).
* With LocalRows the callback is matvec_local(x_full): the allgathered padded vector in, this rank's m rows of the
  image (or of each order) out.
* A non-polynomial operator may take omega as a keyword (`omega_keyword=True`: matvec(x, omega=...)), never required,
  and may pass a caller-owned `rebuild(omega)` hook, called once per outer iteration with the current Ritz value: it
  returns None (nothing changed), True (every stored image stale) or the indices of the stale subspace vectors. The
  solver drops the stale vectors with their images and projections and takes the current Ritz vector as its next
  trial vector; it never recomputes the images of kept vectors on its own.
* precond(r, omega, x) -> correction, a caller callback (it may be an inner solver); default r / (diag - omega) with
  |diag - omega| floored.

Iteration
---------
Rank r holds rows [r m, (r + 1) m) of every subspace vector V_i and of its images W_n,i (padding rows zero, with a
diagonal of DIST_DAVIDSON_PAD_DIAGONAL), or the rows a `LocalRows` assigns it. All ranks run in lockstep:

    P_n = V^T W_n, k x k per order, grown by one row and column per added vector (one sum of K+1 times 2k+1 numbers,
        plus the target component of the new vector: its element at the target index, or its overlap with the
        normalized guess vector);
    H(omega) = sum_n omega^n P_n; omega solved self-consistently inside the subspace (no new matvecs): the Ritz pair
        (e, c) of H(omega) with real e and the largest weight on the target vector (eigenvector following, the
        overlap in subspace coordinates), omega <- e, until omega stops moving (linear: one eigensolve);
    x = V c, r = sum_n omega^n W_n c - omega x, |r| by one sum;
    correction t = precond(r, omega, x), classical Gram-Schmidt twice against V (CGS2), appended.

Thick restart when the subspace is full: the current and the previous Ritz vectors are kept, by a rotation of the
stored matrices (V, every W_n, every P_n) with the orthonormal factor of their subspace coefficients; no matvec and
no product of full vectors beyond the rotation. With store='device' the subspace lives in the array module of the
collectives (on the GPU for cupy) and only k x k matrices reach the host; store='host' keeps it in numpy and copies
each trial vector to the device and its images back (`stats` counts the bytes and time of those copies). The
storage is one rows object (`Solvers.rows.SlabRows`).

Tolerance contract (as `Solvers.davidson`): `tol_residual` is a RESIDUAL NORM and binds; a root counts as converged
when |r| <= tol_residual and its Ritz value moved by less than `tol_eig` in the last step. A root that does not
converge in DIST_DAVIDSON_MAX_CYCLE steps, or whose correction became linearly dependent on the subspace, is
returned with converged=False and the named flag 'distributed_davidson_not_converged'.

Root identity: the followed root is the Ritz vector with the largest squared overlap with the target unit vector
(`target=i`) or with a guess vector (`guess=g`, this rank's rows, normalized here). A guess that resembles the wanted
state (a lower-level eigenvector, say) pins it where a single element does not: a strongly mixed state spreads its
weight over many elements. At return, `FollowedRoot.weight` is the followed root's squared overlap and
`competing_weight` / `competing_e` the largest one among the other real Ritz vectors of the final subspace (one
nearly parallel to the followed root is the same state); when
competing_weight exceeds DIST_DAVIDSON_FOLLOW_TIE_RATIO times weight, the named flag
'distributed_davidson_follow_near_tie' says that the target does not pin the root. The `target=i` path is unchanged
by these additions, bit for bit.

Not a replacement for pyscf's davidson_nosym1 in CC/ccsdt/eom/eom.py (lowest roots, one process): this solver
follows one root at a time and scales the subspace over the ranks' memory; on one rank with numpy it gives the same
root.

Why not the folded core (Solvers/folded_davidson.py, FoldedSubspace on Solvers.rows): the operator model is the same
kind (images F_n x of a polynomial in omega, the subspace problem solved at any omega without new products), but
here every trial vector is split by rows over the ranks, so every inner product, norm and Gram-Schmidt pass is a
collective sum, while FoldedSubspace takes them on whole host vectors; the subspace may live on the device (CuPy),
which Rows (host memory or a mapped file) does not hold; and the root is followed by its weight on a target vector,
not picked as the t-th lowest. The stored subspace (`SlabRows`) is one preallocated (max_space x m) slab per kind,
rotated in place on a thick restart; Rows grows by appends and would turn that rotation into one copy per row.
"""
import time
from dataclasses import dataclass

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (DAVIDSON_TOL_RESIDUAL, DIST_DAVIDSON_DENOMINATOR_FLOOR,
                                         DIST_DAVIDSON_KEEP, DIST_DAVIDSON_LINDEP, DIST_DAVIDSON_MAX_CYCLE,
                                         DIST_DAVIDSON_MAX_SPACE, DIST_DAVIDSON_OMEGA_MAX_CYCLE,
                                         DIST_DAVIDSON_PAD_DIAGONAL, DIST_DAVIDSON_RITZ_IMAG_TOL,
                                         DIST_DAVIDSON_TOL_EIG)
from src.Base.numerics.constants import DIST_DAVIDSON_FOLLOW_TIE_RATIO
from src.Base.utils.parallel.collectives import to_host
from src.Solvers.rows import SlabRows


class LocalRows:
    """Caller-defined row ownership: each rank's segment padded to m rows. matvec_local(x_full) maps the allgathered
    padded vector (size * m) to this rank's m rows of the image (or a stack of per-order images); diag_local is this
    rank's n_local diagonal entries. Global index g < n_lead_local of rank 0 is its local row g."""

    def __init__(self, m, n_local, diag_local, matvec_local, n_lead_local=0):
        self.m, self.n_local, self.n_lead_local = m, n_local, n_lead_local
        self.diag_local, self.matvec_local = diag_local, matvec_local


@dataclass
class FollowedRoot:
    """e: Ritz value (= omega at self-consistency); x: this rank's rows of the unit Ritz vector; residual: |r|;
    n_iter: Davidson steps. weight: x's squared overlap with the target (or guess) vector; competing_weight and
    competing_e: the largest such overlap among the other real Ritz vectors of the final subspace not nearly parallel
    to x, and its Ritz value
    (0 and nan when there is none)."""
    e: float
    x: object
    residual: float
    n_iter: int
    converged: bool
    weight: float = float('nan')
    competing_weight: float = float('nan')
    competing_e: float = float('nan')


def subspace_eig(h):
    """Eigenvalues and right eigenvectors of the small projected matrix (host numpy). One function, so a device or
    library eigensolver can take its place."""
    return np.linalg.eig(h)


class DistributedDavidson:
    """coll: collectives (rank, size, xp, sum, allgather). dim: length of the vector. matvec(x_full) -> y_full or a
    stack of per-order images, on arrays of coll.xp (every rank, same x); diag: host array of length dim. local: a
    LocalRows instead (then matvec and diag are not used). store: 'device' or 'host'. omega_keyword: call the matvec
    as matvec(x, omega=...). precond(r, omega, x): the correction (default diagonal)."""

    def __init__(self, coll, dim, matvec=None, diag=None, max_space=DIST_DAVIDSON_MAX_SPACE, local=None,
                 store='device', omega_keyword=False, precond=None):
        if local is None and (matvec is None or diag is None):
            raise ValueError('DistributedDavidson needs matvec and diag, or local rows')
        if max_space < DIST_DAVIDSON_KEEP + 2:
            raise ValueError(f'max_space must be at least {DIST_DAVIDSON_KEEP + 2}, not {max_space}')
        self.coll, self.dim, self.xp = coll, dim, coll.xp
        self.local, self.matvec, self.omega_keyword = local, matvec, omega_keyword
        if local is None:
            self.m = -(-dim // coll.size)
            self.lo = coll.rank * self.m
            self.hi = min(dim, self.lo + self.m)
            d = np.full(self.m, DIST_DAVIDSON_PAD_DIAGONAL)
            d[:self.hi - self.lo] = to_host(diag)[self.lo:self.hi]
        else:
            self.m = local.m
            self.lo = coll.rank * self.m
            self.hi = self.lo + local.n_local
            d = np.full(self.m, DIST_DAVIDSON_PAD_DIAGONAL)
            d[:local.n_local] = to_host(local.diag_local)
        self.rows = SlabRows(store, self.xp, max_space, self.m)
        self.am = self.rows.am
        self.diag = self.am.asarray(d)
        self.precond = precond if precond is not None else self._diagonal_precond
        self.max_space = max_space
        self.P = None                              # per-order k x k projections, host
        self.vh = np.zeros(max_space)              # target component of each V_i (or its overlap with the guess)
        self._guess = None                         # this rank's rows of the normalized guess vector, if following one
        self.k = 0
        self.stats = dict(n_matvec=0, matvec_s=0.0, davidson_s=0.0, restarts=0, dropped=0, max_space=max_space,
                          h2d_s=0.0, h2d_bytes=0, d2h_s=0.0, d2h_bytes=0)

    # -- helpers on local rows ------------------------------------------------------------------------------
    def _sum(self, a):
        """Sum over the ranks of a small array, returned on the host."""
        a = self.xp.ascontiguousarray(self.xp.asarray(a), dtype=np.float64)
        self.coll.sum(a)
        return to_host(a)

    def _target_local(self, target):
        return target - self.lo if target is not None and self.lo <= target < self.hi else None

    def _diagonal_precond(self, r, omega, x):
        d = self.diag - omega
        d[self.am.abs(d) < DIST_DAVIDSON_DENOMINATOR_FLOOR] = DIST_DAVIDSON_DENOMINATOR_FLOOR
        return r / d

    @staticmethod
    def _orders(y):
        """The per-order images of a matvec result: a list of 1-d arrays."""
        if isinstance(y, (list, tuple)):
            return list(y)
        if getattr(y, 'ndim', 1) == 2:
            return [y[n] for n in range(y.shape[0])]
        return [y]

    def _call(self, xin, omega):
        fn = self.local.matvec_local if self.local is not None else self.matvec
        return fn(xin, omega=omega) if self.omega_keyword else fn(xin)

    def _apply(self, v, omega):
        """This rank's rows of every order's image of v (a list, in the store's module)."""
        t0 = time.perf_counter()
        copies = self.am is np and self.xp is not np        # host store, device matvec: count the copies
        if copies:
            t1 = time.perf_counter()
            vd = self.xp.asarray(v)
            self.stats['h2d_s'] += time.perf_counter() - t1
            self.stats['h2d_bytes'] += int(v.nbytes)
        else:
            vd = v
        if self.local is not None:
            ys = self._orders(self._call(self.coll.allgather(vd), omega))
        else:
            full = self.coll.allgather(vd)[:self.dim]
            ys = [y[self.lo:self.hi] for y in self._orders(self._call(full, omega))]
        out = []
        for y in ys:
            if copies:
                t1 = time.perf_counter()
                y = to_host(y)
                self.stats['d2h_s'] += time.perf_counter() - t1
                self.stats['d2h_bytes'] += int(y.nbytes)
            if self.local is None:
                o = self.am.zeros(self.m)
                o[:self.hi - self.lo] = y
                y = o
            out.append(y)
        self.stats['n_matvec'] += 1
        self.stats['matvec_s'] += time.perf_counter() - t0
        return out

    def _orth(self, t):
        """t orthonormalized against V[:k] (classical Gram-Schmidt, twice); None if linearly dependent."""
        k, V = self.k, self.rows.V
        n0 = np.sqrt(self._sum(self.am.dot(t, t).reshape(1))[0])
        if n0 == 0.0:
            return None
        t = t / n0
        for _ in range(2):
            if k:
                c = self.am.asarray(self._sum(V[:k] @ t))
                t = t - c @ V[:k]
        nrm = np.sqrt(self._sum(self.am.dot(t, t).reshape(1))[0])
        if nrm < DIST_DAVIDSON_LINDEP:
            return None
        return t / nrm

    def _append(self, v, ws, target):
        k, V = self.k, self.rows.V
        self.rows.ensure_orders(len(ws))
        if self.P is None:
            self.P = [np.zeros((self.max_space, self.max_space)) for _ in ws]
        V[k] = v
        tl = self._target_local(target)
        parts = []
        for W, w in zip(self.rows.W, ws):
            W[k] = w
            parts += [V[:k + 1] @ w, W[:k] @ v]
        if self._guess is not None:
            parts.append(self.am.dot(self._guess, v).reshape(1))
        else:
            parts.append((v[tl] if tl is not None else self.am.zeros(())).reshape(1))
        s = self._sum(self.am.concatenate(parts))
        for n, P in enumerate(self.P):
            off = n * (2 * k + 1)
            P[:k + 1, k] = s[off:off + k + 1]
            P[k, :k] = s[off + k + 1:off + 2 * k + 1]
        self.vh[k] = s[-1]
        self.k = k + 1

    def _pick_at(self, h, ref=None):
        """Ritz pair of h: real value, largest weight on the target (or, given `ref`, on that subspace vector)."""
        k = self.k
        w, y = subspace_eig(h)
        real = np.flatnonzero(np.abs(w.imag) < DIST_DAVIDSON_RITZ_IMAG_TOL)
        if real.size == 0:
            real = np.argsort(np.abs(w.imag))[:1]
        yr = y[:, real].real
        ov = ((self.vh[:k] if ref is None else ref) @ yr) ** 2 / np.sum(yr ** 2, axis=0)
        j = real[np.argmax(ov)]
        yy = y[:, j].real
        return float(w[j].real), yy / np.linalg.norm(yy)

    def _h(self, omega):
        k = self.k
        h = self.P[0][:k, :k]
        for n in range(1, len(self.P)):
            h = h + omega ** n * self.P[n][:k, :k]
        return h

    def _pick(self, omega, tol_eig):
        """Self-consistent Ritz pair of H(omega) inside the subspace (linear: one eigensolve)."""
        if len(self.P) == 1:
            return self._pick_at(self.P[0][:self.k, :self.k])
        # secant on f(omega) = e(omega) - omega, started by one fixed-point step; after the first eigensolve the
        # root is followed by its overlap with the previous Ritz vector (subspace coordinates), so f stays one branch
        prev, y = None, None
        for _ in range(DIST_DAVIDSON_OMEGA_MAX_CYCLE):
            e, y = self._pick_at(self._h(omega), ref=y)
            f = e - omega
            if abs(f) < tol_eig:
                break
            if prev is None or f == prev[1]:
                nxt = e
            else:
                nxt = omega - f * (omega - prev[0]) / (f - prev[1])
            prev, omega = (omega, f), nxt
        return e, y

    def _rotate(self, Q):
        """Subspace -> V Q (Q: k x q, orthonormal columns), images and projections rotated the same way."""
        k, q = self.k, Q.shape[1]
        Qd = self.am.asarray(Q.T)
        rows = self.rows
        rows.V[:q] = Qd @ rows.V[:k]
        rows.V[q:k] = 0.0
        for W, P in zip(rows.W, self.P):
            W[:q] = Qd @ W[:k]
            W[q:k] = 0.0
            P[:q, :q] = Q.T @ P[:k, :k] @ Q
        self.vh[:q] = Q.T @ self.vh[:k]
        self.k = q

    def _restart(self, keep):
        Q, _ = np.linalg.qr(np.column_stack(keep))
        self._rotate(Q)
        self.stats['restarts'] += 1

    def _drop(self, stale):
        """Remove the stale subspace vectors (their images and projections with them)."""
        k = self.k
        if stale is True:
            stale = np.arange(k)
        keep = np.setdiff1d(np.arange(k), np.asarray(stale, dtype=int))
        self._rotate(np.eye(k)[:, keep])
        self.stats['dropped'] += k - keep.size

    # -- driver ---------------------------------------------------------------------------------------------
    def follow(self, target=None, tol_residual=DAVIDSON_TOL_RESIDUAL, tol_eig=DIST_DAVIDSON_TOL_EIG, x0=None,
               omega0=None, rebuild=None, label='distributed Davidson', guess=None):
        """The root following unit vector `target` (global index), or vector `guess` (this rank's rows, padded with
        zeros to m; normalized here), by largest squared overlap. Started from x0 (this rank's rows), else from the
        target or guess. omega0: the first omega (default the target's diagonal entry, or the guess's diagonal
        expectation value); rebuild(omega): the caller's operator update (module docstring). Exactly one of target
        and guess."""
        if (target is None) == (guess is None):
            raise ValueError('follow needs exactly one of target (an index) and guess (a vector)')
        t_start = time.perf_counter()
        self.k = 0
        self._guess = None
        if guess is not None:
            g = self.am.zeros(self.m)
            g[:np.size(guess)] = self.am.asarray(guess, dtype=np.float64).ravel()
            nrm = float(np.sqrt(self._sum(self.am.dot(g, g).reshape(1))[0]))
            if not nrm > 0.0:
                raise ValueError('follow: the guess vector is zero')
            self._guess = g / nrm
            if omega0 is None:
                omega0 = float(self._sum(self.am.dot(self.diag, self._guess ** 2).reshape(1))[0])
            t = self._guess if x0 is None else self.am.asarray(x0)
        elif x0 is None:
            t = self.am.zeros(self.m)
            tl = self._target_local(target)
            if tl is not None:
                t[tl] = 1.0
        else:
            t = self.am.asarray(x0)
        if omega0 is None:
            tl = self._target_local(target)
            omega0 = float(self._sum(np.asarray([float(self.diag[tl]) if tl is not None else 0.0]))[0])
        omega = float(omega0)
        e, x, rn, it = np.nan, None, np.inf, 0
        e_old, y_old, conv = None, None, False
        trials = [t]
        for it in range(DIST_DAVIDSON_MAX_CYCLE):
            added = 0
            for t in trials:
                t = self._orth(t)
                if t is not None:
                    self._append(t, self._apply(t, omega), target)
                    added += 1
            if not added:
                break
            e, y = self._pick(omega, tol_eig)
            omega = e
            yd = self.am.asarray(y)
            x = yd @ self.rows.V[:self.k]
            if len(self.P) == 1:
                r = yd @ self.rows.W[0][:self.k] - e * x
            else:
                r = -e * x
                for n, W in enumerate(self.rows.W):
                    r = r + e ** n * (yd @ W[:self.k])
            rn = float(np.sqrt(self._sum(self.am.dot(r, r).reshape(1))[0]))
            de = abs(e - e_old) if e_old is not None else np.inf
            if de < tol_eig and rn <= tol_residual:
                conv = True
                break
            stale = rebuild(e) if rebuild is not None else None
            if stale is not None and stale is not False and np.size(stale) and self.k:
                t = self.precond(r, e, x)
                self._drop(stale)
                if self.k > self.max_space - 2:    # room for the two trial vectors below
                    self._rotate(np.eye(self.k)[:, :self.max_space - 2])
                # the Ritz vector, re-applied by the rebuilt operator, and its correction
                trials = [x, t]
                e_old, y_old = e, None
                continue
            t = self.precond(r, e, x)
            trials = [t]
            if self.k == self.max_space:
                keep = [y] + ([np.concatenate([y_old, np.zeros(self.k - y_old.size)])]
                              if y_old is not None else [])
                if len(keep) == 2:
                    # previous Ritz vector minus its component along the current one (a well conditioned pair)
                    keep[1] = keep[1] - (keep[1] @ keep[0]) * keep[0]
                    if np.linalg.norm(keep[1]) < DIST_DAVIDSON_DENOMINATOR_FLOOR:
                        keep = keep[:1]
                keep = keep[:DIST_DAVIDSON_KEEP]
                self._restart(keep)
                y = np.eye(len(keep), 1).ravel()
            trials = [t]
            e_old, y_old = e, y
        self.stats['davidson_s'] += time.perf_counter() - t_start         # includes the matvecs (matvec_s)
        what = f'index {target}' if guess is None else 'the guess vector'
        if not conv:
            flag('distributed_davidson_not_converged',
                 f'{label}: the root following {what} stopped at |r| = {rn:.2e} after {it + 1} steps '
                 f'(tolerance {tol_residual:g}); its value is the last Ritz value', RuntimeWarning, stacklevel=2)
        weight, competing_weight, competing_e = self._identity(e)
        if competing_weight > DIST_DAVIDSON_FOLLOW_TIE_RATIO * weight:
            flag('distributed_davidson_follow_near_tie',
                 f'{label}: the root at {e:.10g} following {what} has squared overlap {weight:.3g} with it, and the '
                 f'root at {competing_e:.10g} has {competing_weight:.3g} (more than {DIST_DAVIDSON_FOLLOW_TIE_RATIO} '
                 f'of it): the target does not pin which root is followed', RuntimeWarning, stacklevel=2)
        self._guess = None
        return FollowedRoot(e=e, x=x, residual=rn, n_iter=it + 1, converged=conv, weight=weight,
                            competing_weight=competing_weight, competing_e=competing_e)

    def _identity(self, e):
        """(weight, competing_weight, competing_e) at Ritz value e: the squared overlaps with the target (or guess)
        of the real Ritz vectors of H(e) in the final subspace, for the one at e and for the largest of the others
        (0 and nan when there is none); a Ritz vector nearly parallel to the followed one does not compete. Host k x k
        work only."""
        if not self.k or not np.isfinite(e):
            return float('nan'), 0.0, float('nan')
        w, y = subspace_eig(self._h(e))
        real = np.flatnonzero(np.abs(w.imag) < DIST_DAVIDSON_RITZ_IMAG_TOL)
        if real.size == 0:
            return float('nan'), 0.0, float('nan')
        yr = y[:, real].real
        yr = yr / np.linalg.norm(yr, axis=0)
        ov = (self.vh[:self.k] @ yr) ** 2
        own = int(np.argmin(np.abs(w[real].real - e)))
        # a Ritz vector nearly parallel to the followed one (squared cosine above 1 - DIST_DAVIDSON_FOLLOW_TIE_RATIO;
        # the right eigenvectors of a non-normal subspace matrix need not be orthogonal) is the same state
        distinct = (yr.T @ yr[:, own]) ** 2 <= 1.0 - DIST_DAVIDSON_FOLLOW_TIE_RATIO
        others = np.flatnonzero(distinct)
        if others.size == 0:
            return float(ov[own]), 0.0, float('nan')
        j = others[np.argmax(ov[others])]
        return float(ov[own]), float(ov[j]), float(w[real[j]].real)

    def weights(self, x, target, n_lead):
        """(sum of x^2 over the first n_lead global rows, x^2 on `target`) of a unit vector given by this rank's rows.
        With LocalRows the lead block is rank 0's first n_lead_local rows and n_lead is not used."""
        lo, hi = self.lo, self.hi
        if self.local is not None:
            n_lead, hi = self.local.n_lead_local, lo + self.local.n_lead_local
        a = 0.0 if lo >= n_lead else float(self.am.sum(x[:min(n_lead, hi) - lo] ** 2))
        tl = self._target_local(target)
        b = float(x[tl] ** 2) if tl is not None else 0.0
        s = self._sum(np.asarray([a, b]))
        return float(s[0]), float(s[1])
