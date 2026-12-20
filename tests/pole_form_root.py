"""The root of largest weight of the diagonal equation of a pole form (a test reference).

For a PoleForm (src/SingleReference/CC/ucc/folded.py) with one primary orbital p the equation Omega = H_eff,pp(Omega) is
a secular equation with one root per interval between neighbouring poles; diagonal_root(form, p) brackets those
intervals and returns the root of largest weight. The production fold gives roots() from the upfolded matrix instead.
"""
import numpy as np
from scipy.optimize import brentq

from src.Base.numerical_flags import flag

# poles whose squared residue on the orbital is below UCC_FOLD_RESIDUE_FLOOR times the largest are dropped; every
# interval between neighbouring poles within UCC_FOLD_DIAG_WINDOW_HA of the static energy is bracketed by
# UCC_FOLD_DIAG_BISECT_STEPS halvings with the secular sums in blocks of at most UCC_FOLD_DIAG_BLOCK (interval x pole)
# elements, the UCC_FOLD_DIAG_REFINE roots of largest weight are refined to the root tolerance of the form; poles
# closer than UCC_FOLD_POLE_MERGE_TOL (Ha) are one pole (symmetry partners). A best root holding less than
# UCC_FOLD_DIAG_Z_MIN of its orbital sends the search to every interval.
UCC_FOLD_RESIDUE_FLOOR = 1e-14
UCC_FOLD_DIAG_WINDOW_HA = 1.0
UCC_FOLD_DIAG_REFINE = 4
UCC_FOLD_DIAG_BISECT_STEPS = 30
UCC_FOLD_DIAG_BLOCK = 2 ** 22
UCC_FOLD_POLE_MERGE_TOL = 1e-12
UCC_FOLD_DIAG_Z_MIN = 0.5


class DiagonalRootLight(RuntimeWarning):
    """The diagonal equation of an orbital has no root holding at least UCC_FOLD_DIAG_Z_MIN of it, even with every
    interval between its poles bracketed: the heaviest root is returned with its Z and the named flag
    'ucc_fold_diagonal_root_light' is raised (a satellite-dominated orbital, or couplings of several Hartree)."""


def diagonal_root(form, p):
    """(root, weight Z) of the diagonal equation Omega = H_eff,pp(Omega) of largest weight.

    f(Omega) = Omega - S_pp - sum_k w_pk^2 / (Omega - lambda_k) rises monotonically between neighbouring poles, so
    each interval holds one root; every interval within UCC_FOLD_DIAG_WINDOW_HA of S_pp is bracketed (vectorized
    bisection, then Brent on the UCC_FOLD_DIAG_REFINE heaviest) and the root of largest Z = 1 / f'(Omega) wins.
    The two unbounded end intervals and the intervals next to the window are bracketed too. When the best Z is
    below UCC_FOLD_DIAG_Z_MIN every interval is bracketed; when it stays below, the heaviest root is returned and
    flagged 'ucc_fold_diagonal_root_light' (into form.numerical_flags)."""
    s0 = float(form.static[p, p])
    w2 = form.residues[p] ** 2
    keep = w2 > UCC_FOLD_RESIDUE_FLOOR * max(float(np.max(w2, initial=0.0)), np.finfo(float).tiny)
    order = np.argsort(form.poles[keep])
    lam, w2 = form.poles[keep][order], w2[keep][order]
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
            r = brentq(f, *brackets[j], xtol=form.root_tol, rtol=4 * np.finfo(float).eps)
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
                 DiagonalRootLight, into=form.numerical_flags)
    return best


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
