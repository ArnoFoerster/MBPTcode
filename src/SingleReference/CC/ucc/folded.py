"""The folded self-energy of a Hermitian UCC matrix in pole form: sigma(omega) seen on the orbital (or 1h) space.

A Hermitian matrix M over a primary space P (the 1h block of the non-Dyson cation matrix, or the orbital vectors of
the Dyson matrix, listed first) and its satellites folds onto P as

    H_eff(Omega) = M_PP + M_PS (Omega - M_SS)^-1 M_SP,

an energy-dependent Hamiltonian on P whose roots Omega = eig H_eff(Omega) are the eigenvalues of M with weight on P
(Loewdin partitioning). Block Lanczos on M from the unit vectors of P gives A_0 = M_PP as its first diagonal block; the
later blocks are a Krylov representation of M_SS seen from M_SP, and diagonalizing them gives H_eff in pole form,

    H_eff(Omega) = S + sum_k w_k w_k^T / (Omega - lambda_k),

with real poles and rank-one positive semidefinite residues: causal by construction, no analytic continuation. For
the non-Dyson cation matrix Omega is the cation variable (roots are IPs, M_PP the 1h block); for the Dyson matrix it
is the physical variable omega and H_eff(omega) = F + U~ (omega - C~)^-1 U~^T = f + Sigma(omega) on all orbitals
(roots are minus the IPs and minus the EAs).

    fold, info = folded_self_energy(solver)       # an IPUCC or a DysonUCC with a solved ground state
    roots, weights = fold.roots()                 # every root and its weight on P
    root, z = fold.diagonal_root(p)               # the root of Omega = H_eff,pp(Omega) of largest weight

The Lanczos stops when H_eff(i nu) on a fixed imaginary grid and the roots with weight above ucc.fold_weight_min no
longer move (ucc.fold_sigma_tol, ucc.fold_root_tol) or after ucc.fold_max_steps blocks; a fold that stopped short is
kept and flagged 'ucc_fold_unconverged'.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (UCC_FOLD_CHECK_EVERY, UCC_FOLD_CHECK_NU_HA, UCC_FOLD_DEFLATION_TOL,
                                         UCC_FOLD_DIAG_BISECT_STEPS, UCC_FOLD_DIAG_BLOCK, UCC_FOLD_DIAG_REFINE,
                                         UCC_FOLD_DIAG_WINDOW_HA, UCC_FOLD_DIAG_Z_MIN, UCC_FOLD_POLE_MERGE_TOL,
                                         UCC_FOLD_RESIDUE_FLOOR)
from src.Base.numerics.numerics import numerics_or_default
from src.SingleReference.CC.ucc.dyson import DysonUCC
from src.SingleReference.CC.ucc.ucc import IPUCC


class FoldNotConverged(RuntimeWarning):
    """The block Lanczos of the folded self-energy stopped after ucc.fold_max_steps blocks with H_eff(i nu) or a root
    of weight still moving: the pole form is that of the last block, info['converged'] is False and the named flag
    'ucc_fold_unconverged' is raised."""


class DiagonalRootLight(RuntimeWarning):
    """The diagonal equation of an orbital has no root holding at least UCC_FOLD_DIAG_Z_MIN of it, even with every
    interval between its poles bracketed: the heaviest root is returned with its Z and the named flag
    'ucc_fold_diagonal_root_light' is raised (a satellite-dominated orbital, or couplings of several Hartree)."""


@dataclass
class PoleForm:
    """H_eff(z) = static + residues diag(1 / (z - poles)) residues^T on the primary space."""
    static: np.ndarray       # (n_p, n_p), symmetric
    poles: np.ndarray        # (n_poles,)
    residues: np.ndarray     # (n_p, n_poles); column k is w_k
    root_tol: float          # Hartree, the bracketing tolerance of diagonal_root
    numerical_flags: list = field(default_factory=list)

    def __call__(self, z):
        """H_eff at one (real or complex) z."""
        return self.static + (self.residues / (z - self.poles)) @ self.residues.T

    def dynamic(self, z):
        """H_eff(z) - static: the frequency-dependent part alone."""
        return (self.residues / (z - self.poles)) @ self.residues.T

    def upfolded(self):
        """Arrowhead matrix [[static, W], [W^T, diag(poles)]]: its eigenvalues are the roots of Omega = eig H_eff."""
        n_p = self.static.shape[0]
        a = np.zeros((n_p + self.poles.size,) * 2)
        a[:n_p, :n_p] = self.static
        a[:n_p, n_p:] = self.residues
        a[n_p:, :n_p] = self.residues.T
        a[n_p:, n_p:] = np.diag(self.poles)
        return a

    def roots(self):
        """All roots (ascending) and their weights, the squared norm of each upfolded eigenvector on the primary
        space."""
        e, v = eigh(self.upfolded())
        return e, np.sum(v[:self.static.shape[0]] ** 2, axis=0)

    def diagonal_root(self, p):
        """(root, weight Z) of the diagonal equation Omega = H_eff,pp(Omega) of largest weight.

        f(Omega) = Omega - S_pp - sum_k w_pk^2 / (Omega - lambda_k) rises monotonically between neighbouring poles, so
        each interval holds one root; every interval within UCC_FOLD_DIAG_WINDOW_HA of S_pp is bracketed (vectorized
        bisection, then Brent on the UCC_FOLD_DIAG_REFINE heaviest) and the root of largest Z = 1 / f'(Omega) wins.
        The two unbounded end intervals and the intervals next to the window are bracketed too. When the best Z is
        below UCC_FOLD_DIAG_Z_MIN every interval is bracketed; when it stays below, the heaviest root is returned and
        flagged 'ucc_fold_diagonal_root_light' (into self.numerical_flags)."""
        s0 = float(self.static[p, p])
        w2 = self.residues[p] ** 2
        keep = w2 > UCC_FOLD_RESIDUE_FLOOR * max(float(np.max(w2, initial=0.0)), np.finfo(float).tiny)
        order = np.argsort(self.poles[keep])
        lam, w2 = self.poles[keep][order], w2[keep][order]
        if lam.size == 0:                                   # no coupled pole: the static energy, all of the orbital
            return s0, 1.0
        # degenerate poles (symmetry partners) merge into one with the summed squared residue: no empty intervals
        start = np.concatenate([[True], np.diff(lam) > UCC_FOLD_POLE_MERGE_TOL])
        group = np.cumsum(start) - 1
        lam, w2 = lam[start], np.bincount(group, weights=w2)

        def f(x):
            return x - s0 - np.sum(w2 / (x - lam))

        edges = np.concatenate([[-np.inf], lam, [np.inf]])

        def heaviest(intervals):
            brackets = []
            for j in intervals:
                try:
                    brackets.append(_inside(edges[j], edges[j + 1], s0, f))
                except ValueError:
                    # a root within one machine step of a pole has weight ~ (ulp / w)^2: never the quasiparticle
                    continue
            brackets = np.array(brackets)
            _, z = _bisect_secular(brackets, s0, lam, w2)
            best = None
            for j in np.argsort(z)[::-1][:UCC_FOLD_DIAG_REFINE]:
                r = brentq(f, *brackets[j], xtol=self.root_tol, rtol=4 * np.finfo(float).eps)
                zr = 1.0 / (1.0 + np.sum(w2 / (r - lam) ** 2))
                if best is None or zr > best[1]:
                    best = (float(r), float(zr))
            return best

        j0 = int(np.searchsorted(lam, s0 - UCC_FOLD_DIAG_WINDOW_HA))
        j1 = int(np.searchsorted(lam, s0 + UCC_FOLD_DIAG_WINDOW_HA))
        best = heaviest(sorted({0, lam.size} | set(range(max(j0 - 1, 0), min(j1 + 1, lam.size) + 1))))
        if best[1] < UCC_FOLD_DIAG_Z_MIN:
            best = max(best, heaviest(range(lam.size + 1)), key=lambda b: b[1])
            if best[1] < UCC_FOLD_DIAG_Z_MIN:
                flag('ucc_fold_diagonal_root_light',
                     f'diagonal root of orbital {p}: the heaviest root {best[0]:.8f} Ha holds Z = {best[1]:.3f} of '
                     f'the orbital, below {UCC_FOLD_DIAG_Z_MIN}, with every interval between its poles bracketed. '
                     'It is returned; the orbital has no quasiparticle root in the diagonal approximation.',
                     DiagonalRootLight, into=self.numerical_flags)
        return best


def folded_self_energy(solver, root_window=None):
    """(PoleForm, info) of the folded self-energy of an IPUCC (onto the 1h space, cation variable) or a DysonUCC (onto
    the orbital vectors, physical variable; the Lanczos runs on doublets, matvec_doublet) with a solved ground state.
    root_window: the roots whose convergence is watched, Hartree: an upper bound, a (lo, hi) pair, or None for every
    root with weight. The tolerances are the solver's numerics (its `ucc` section)."""
    if not isinstance(solver, (DysonUCC, IPUCC)):
        raise TypeError(f'{type(solver).__name__}: an IPUCC or a DysonUCC')
    if isinstance(solver, DysonUCC):
        if solver.e0 is None:
            raise RuntimeError('solve_ground() first')
        return fold_hermitian(solver.matvec_doublet, solver.n, solver.dim, solver.numerics, root_window,
                              solver.numerical_flags)
    if solver.ground is None:
        raise RuntimeError('solve_ground() first')
    return fold_hermitian(solver.matvec, solver.blocks[0].size, solver.dim, solver.numerics, root_window,
                          solver.numerical_flags)


def fold_hermitian(matvec, n_p, dim, numerics=None, root_window=None, into=None):
    """Pole form of the fold of the Hermitian matrix behind `matvec` (primary space: its first n_p rows) onto the
    primary space, and info: products, blocks, Krylov dimension, whether it converged (module docstring). An
    unconverged fold's flag goes to info['numerical_flags'] and to the list `into` (the solver's flags)."""
    num = numerics_or_default(numerics).ucc
    nu = np.logspace(np.log10(UCC_FOLD_CHECK_NU_HA[0]), np.log10(UCC_FOLD_CHECK_NU_HA[1]), UCC_FOLD_CHECK_NU_HA[2])
    q0 = np.zeros((dim, n_p))
    q0[np.arange(n_p), np.arange(n_p)] = 1.0
    Q, A, B = [q0], [], []
    previous, previous_sigma, sigma_ok, roots_ok, exhausted = None, None, False, False, False
    for step in range(num.fold_max_steps):
        w = np.column_stack([matvec(Q[-1][:, c]) for c in range(Q[-1].shape[1])])
        a = Q[-1].T @ w
        A.append(0.5 * (a + a.T))
        # full reorthogonalization, twice (Kahan: twice is enough)
        for _ in range(2):
            for q in Q:
                w -= q @ (q.T @ w)
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        keep = s > UCC_FOLD_DEFLATION_TOL * max(1.0, s[0] if s.size else 0.0)
        exhausted = not np.any(keep)
        if (step + 1) % UCC_FOLD_CHECK_EVERY == 0 or exhausted:
            T = _assemble(A, B)
            ritz, current = _principal_roots(T, n_p, root_window, num.fold_weight_min)
            sigma = np.array([_pole_form(T, A[0], n_p, num.fold_root_tol).dynamic(1j * x) for x in nu])
            d_sigma = np.inf if previous_sigma is None else float(np.max(np.abs(sigma - previous_sigma)))
            # every root of weight sits on a Ritz value of the previous check: a satellite whose weight crosses
            # fold_weight_min does not restart the count, a root still moving does
            roots_ok = previous is not None and all(np.min(np.abs(previous - e)) < num.fold_root_tol for e in current)
            sigma_ok = d_sigma < num.fold_sigma_tol
            if (roots_ok and sigma_ok) or exhausted:
                break
            previous, previous_sigma = ritz, sigma
        B.append(s[keep, None] * vt[keep])
        Q.append(u[:, keep])
    converged = exhausted or (roots_ok and sigma_ok)
    T = _assemble(A, B)
    info = {'n_matvec': int(sum(q.shape[1] for q in Q)), 'n_blocks': len(A), 'krylov_dim': int(T.shape[0]),
            'converged': bool(converged)}
    info['numerical_flags'] = []
    if not converged:
        flag('ucc_fold_unconverged',
             f'folded self-energy not converged in {num.fold_max_steps} Lanczos blocks (H_eff(i nu) settled: '
             f'{sigma_ok}, roots of weight settled: {roots_ok}). The pole form is that of the last block; raise '
             'ucc.fold_max_steps.', FoldNotConverged, into=info['numerical_flags'])
        if into is not None:
            into.extend(info['numerical_flags'])
    return _pole_form(T, A[0], n_p, num.fold_root_tol), info


def _assemble(A, B):
    """Block tridiagonal T from the diagonal blocks A and the sub-diagonal blocks B (B[j] couples block j to j+1)."""
    sizes = [a.shape[0] for a in A]
    off = np.concatenate([[0], np.cumsum(sizes)])
    T = np.zeros((off[-1], off[-1]))
    for j, a in enumerate(A):
        T[off[j]:off[j + 1], off[j]:off[j + 1]] = a
        if j < len(A) - 1:
            T[off[j + 1]:off[j + 2], off[j]:off[j + 1]] = B[j]
            T[off[j]:off[j + 1], off[j + 1]:off[j + 2]] = B[j].T
    return T


def _pole_form(T, static, n_p, root_tol):
    """Pole form of the fold from the block tridiagonal T: the tail T[n_p:, n_p:] diagonalized, coupled by
    T[:n_p, n_p:]."""
    lam, V = eigh(T[n_p:, n_p:])
    return PoleForm(static.copy(), lam, T[:n_p, n_p:] @ V, root_tol)


def _principal_roots(T, n_p, root_window, weight_min):
    """All eigenvalues of T, and those with weight above weight_min on the first n_p basis vectors."""
    e, v = eigh(T)
    keep = np.sum(v[:n_p] ** 2, axis=0) > weight_min
    if root_window is not None:
        lo, hi = root_window if np.ndim(root_window) else (-np.inf, root_window)
        keep &= (e >= lo) & (e <= hi)
    return e, e[keep]


def _bisect_secular(brackets, s0, lam, w2):
    """Approximate roots of the increasing f(x) = x - s0 - sum w2 / (x - lam) in many brackets at once (bisection),
    with their weights Z = 1 / f'(x)."""
    a, b = brackets[:, 0].copy(), brackets[:, 1].copy()
    rows = max(1, UCC_FOLD_DIAG_BLOCK // max(lam.size, 1))

    def blocked(g, x):
        return np.concatenate([g(x[i:i + rows, None] - lam) for i in range(0, x.size, rows)])
    for _ in range(UCC_FOLD_DIAG_BISECT_STEPS):
        m = 0.5 * (a + b)
        fm = m - s0 - blocked(lambda d: np.sum(w2 / d, axis=1), m)
        a, b = np.where(fm < 0.0, m, a), np.where(fm < 0.0, b, m)
    x = 0.5 * (a + b)
    return x, 1.0 / (1.0 + blocked(lambda d: np.sum(w2 / d ** 2, axis=1), x))


def _inside(lo, hi, s0, f):
    """Bracket of the root of the increasing f between the poles lo < hi (either may be infinite): f(a) < 0 < f(b).

    Next to a finite pole f diverges (to -inf above it, +inf below it), so one machine step inside brackets; an
    infinite side is walked out from s0 in doubling steps."""
    a = np.nextafter(lo, np.inf) if np.isfinite(lo) else min(s0, hi) - 1.0
    span = 1.0
    while f(a) >= 0.0:
        if np.isfinite(lo):
            raise ValueError(f'no sign change above the pole at {lo!r}: residue below resolution')
        span *= 2.0
        a = min(s0, hi) - span
    b = np.nextafter(hi, -np.inf) if np.isfinite(hi) else max(s0, lo) + 1.0
    span = 1.0
    while f(b) <= 0.0:
        if np.isfinite(hi):
            raise ValueError(f'no sign change below the pole at {hi!r}: residue below resolution')
        span *= 2.0
        b = max(s0, lo) + span
    return a, b
