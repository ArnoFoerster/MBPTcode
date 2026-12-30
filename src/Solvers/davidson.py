"""The one symmetric Davidson eigensolver: both ADC routes -- charged (IP/EA,
root-following) and neutral (ee, lowest-k) --, the Tamm-Dancoff BSE and the
(A - B) probe of the Casida problem.

The iteration itself is pyscf's lib.davidson1. What lives here is the
problem-agnostic setup its callers would otherwise duplicate: the Jacobi-Davidson
preconditioner, the overlap `pick` that root-follows a reference vector, the
lowest-diagonal seeding, and one tolerance contract.

Tolerance contract: `tol_residual` is a RESIDUAL NORM everywhere, and it is
the binding criterion. pyscf's own eigenvalue tolerance (`tol_eig` here, its
`tol`) defaults to the same number, which for a symmetric operator is the
looser of the two -- the Ritz-value error goes as |r|^2/gap, so a root that
meets the residual stopped moving long before. Pass `tol_eig` to decouple
them. This is deliberately NOT pyscf's own convention, where `tol` is the
eigenvalue tolerance and the residual tolerance is its SQUARE ROOT, so
conv_tol=1e-6 there silently means |r| <= 1e-3.

Not the solver for the eigenproblems that are not symmetric, each of which
keeps its own loop: the full Casida/BSE problem (LinearResponse/davidson.py) is
paired, its symmetric forms need (A - B)^1/2, which a matrix-free action does
not give, and its trial space is split by pair rows over the ranks; the
upfolded BSE (BSE/bse_upfolded.py) is non-symmetric with possibly complex
roots; EOM-CC (CC/eom.py, pyscf davidson_nosym1) is non-Hermitian
biorthogonal. The one distributed non-symmetric solver (one followed root,
rows over the ranks, omega-dependent operators) is distributed_davidson.py,
under the same tolerance contract.
"""

import dataclasses

import numpy as np
import scipy.linalg
from pyscf import lib as pyscf_lib
from pyscf.lib.linalg_helper import LinearDependenceError

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (DAVIDSON_COMPLETION_SEED,
                                         DAVIDSON_COMPLETION_SHIFT,
                                         DAVIDSON_DENOMINATOR_FLOOR,
                                         DAVIDSON_FOLLOW_OVERLAP_TIE,
                                         DAVIDSON_GUESS_DEG_TOL,
                                         DAVIDSON_LINDEP_CEILING,
                                         DAVIDSON_LINDEP_FLOOR,
                                         DAVIDSON_MAX_CYCLE,
                                         DAVIDSON_NULL_DIRECTION,
                                         DAVIDSON_TOL_RESIDUAL,
                                         HARMONIC_DAVIDSON_DROP, HARMONIC_DAVIDSON_KEPT)


# a progress line of solve_harmonic every this many iterations
HARMONIC_LOG_EVERY = 25


def jacobi_davidson_precond(diag, floor=DAVIDSON_DENOMINATOR_FLOOR):
    """Diagonal (K) preconditioner with the Jacobi-Davidson projection:

        t = K^-1 r - alpha K^-1 u,   alpha = (u.K^-1 r) / (u.K^-1 u)

    i.e. the plain diagonal correction with its component along the Ritz
    vector u removed. That component is the one Davidson cannot use -- u is
    already in the subspace -- and leaving it in is the classic stagnation
    mode on operators whose off-diagonal is small compared to the spread of
    the diagonal, which is exactly the shape of an ADC 2h1p/2p1h block.

    floor clamps |diag - e| so a configuration sitting on the Ritz value does
    not produce an infinite correction.

    One pyscf quirk to know: davidson1 calls precond(r_k, e[0], u_k) -- the
    residual and Ritz vector of root k, but the LOWEST Ritz value for every
    root. The projection is therefore always exact (it uses u_k) while the
    shift is only exact for the lowest root. Preconditioning cannot move a
    converged eigenpair, so this costs iterations on the upper roots, never
    accuracy.
    """
    diag = np.asarray(diag, float)

    def precond(dx, e, x0):
        d = diag - e
        d = np.where(np.abs(d) < floor, floor, d)
        Kr = np.asarray(dx) / d
        u = np.asarray(x0)
        Ku = u / d
        uKu = float(u @ Ku)
        if abs(uKu) > 1e-300:
            Kr = Kr - ((u @ Kr) / uKu) * Ku
        return Kr

    return precond


def overlap_pick(ref):
    """A davidson1 `pick` that root-FOLLOWS: at every step take the nroots
    Ritz vectors with the largest |overlap| onto the fixed reference `ref`,
    rather than the algebraically lowest.

    This is how the charged-ADC route targets a specific quasiparticle (the
    Koopmans unit vector on the HOMO row, or a downfolded/satellite seed)
    instead of whatever happens to be lowest. The selected roots are returned
    sorted ascending in energy, which is the order davidson1 then reports.

    An (n, m) `ref` follows the span of its columns: a Ritz vector's overlap
    is the norm of its projection onto that span (a warm start that carries
    the previous root beside the original seed). Overlaps within
    DAVIDSON_FOLLOW_OVERLAP_TIE of each other are a tie, taken lowest energy
    first: asked for more roots than the reference spans, the rest have
    overlap ~0 (a degenerate spin partner, an uncoupled sector), and an
    unbroken tie would re-pick them at random from one step to the next.
    """
    ref = np.asarray(ref, float)
    span = np.linalg.qr(ref)[0] if ref.ndim == 2 else ref[:, None]

    def pick(w, v, nroots, envs):
        xs = envs['xs']
        ref_coeff = np.array([span.T @ x for x in xs])          # (nx, m)
        overlap = np.linalg.norm(ref_coeff.T @ v, axis=0)
        key = np.round(overlap / DAVIDSON_FOLLOW_OVERLAP_TIE)
        idx = np.lexsort((w, -key))[:nroots]
        order = idx[np.argsort(w[idx])]
        return w[order], v[:, order], order

    return pick


def cluster_extended_count(sorted_diag, count, limit, deg_tol=DAVIDSON_GUESS_DEG_TOL):
    """(n, truncated): `count` entries of the ascending `sorted_diag`, extended
    past the cut for as long as the next entry stays within `deg_tol` of the
    last one kept, up to `limit` entries. The members of a degenerate set are
    different configurations in different irreps, so a cut through one loses
    whole symmetry blocks. truncated: `limit` stopped the extension inside a
    cluster."""
    size = len(sorted_diag)
    n = min(count, size)
    cut = sorted_diag[n - 1] + deg_tol
    n_max = min(max(limit, n), size)
    while n < n_max and sorted_diag[n] <= cut:
        n += 1
    return n, bool(n == n_max < size and sorted_diag[n] <= cut)


def seed_limit(count):
    """The most unit-vector seeds a degenerate cluster may extend the guess of
    `count` roots to (`cluster_extended_count`): 4 count, at least 20.
    pyscf's real_eig sizes its trial-space holders at max(4 nroots,
    2 space_inc) in the worst (memory-starved) case, with space_inc at least
    min(20, n_pair // 2), and a guess wider than that overruns them."""
    return max(4 * count, 20)


def diagonal_seeds(diag, count, limit=None, counters=None, warn=True):
    """Unit vectors on the lowest entries of `diag` -- the zeroth-order guess
    for the lowest roots: `count` of them, extended through a degenerate
    cluster the cut would split (`cluster_extended_count`) up to `limit`
    (default `seed_limit`). A cut that `limit` still leaves inside a cluster is
    warned about (unless warn=False) and named in `counters['guess_truncated']`. Seeding wider than
    nroots is deliberate: a bare-nroots seed can collapse a degenerate pair,
    because the members of a degenerate set are generally distinct
    configurations and one seed can only open one of them."""
    diag = np.asarray(diag, float)
    count = max(1, min(int(count), diag.size))
    order = np.argsort(diag)
    count, truncated = cluster_extended_count(
        diag[order], count, seed_limit(count) if limit is None else limit)
    if truncated:
        if counters is not None:
            counters['guess_truncated'] = True
    if truncated and warn:
        flag('davidson_guess_truncated',
             f'Davidson seeds cut at {count} vectors inside a cluster of '
             f'diagonal entries degenerate to {DAVIDSON_GUESS_DEG_TOL:g} Ha, so '
             'the cut may split a degenerate set and lose the symmetry blocks '
             'its other members would have opened. Ask for fewer roots and '
             'check the roots stop moving.', RuntimeWarning, stacklevel=3)
    seeds = np.zeros((count, diag.size))
    seeds[np.arange(count), order[:count]] = 1.0
    return [seeds[i] for i in range(count)]


def _as_guess_list(x0, n):
    """Normalized column list from an (n,) or (n, m) guess, dropping null
    columns. Returns None if nothing usable survives."""
    x0 = np.asarray(x0, float)
    x0 = x0.reshape(n, -1) if x0.ndim > 1 else x0.reshape(n, 1)
    out = []
    for j in range(x0.shape[1]):
        nrm = np.linalg.norm(x0[:, j])
        if nrm > 1e-12:
            out.append(x0[:, j] / nrm)
    return out or None


def _default_subspace(nroots):
    """Trial vectors to hold by default.

    Generous on purpose. davidson1 restarts by collapsing onto the nroots Ritz
    vectors alone, so a subspace only a little wider than the seed restarts
    almost immediately and then again and again, re-climbing from nroots every
    time. That is not a slow convergence, it is a stalled one: an ee-ADC(2)
    channel that stays unconverged at 6*nroots+20 converges at 10*nroots+30 in
    a small fraction of the matrix-vector products.

    Memory-limited callers pass max_subspace explicitly; that is what the knob
    is for, and the cost of turning it down is exactly the thrashing above.
    """
    return max(10 * nroots + 30, 60)


def _lindep_for(tol_residual, floor=DAVIDSON_LINDEP_FLOOR,
                ceiling=DAVIDSON_LINDEP_CEILING):
    """davidson1's linear-dependence threshold, scaled to the residual asked
    for.

    This is not tuning. davidson1 reuses `lindep` for a second, unrelated
    test: a root that has NOT converged but whose residual satisfies
    |r|^2 <= lindep has its correction vector dropped as linearly dependent,
    and when every root is dropped the solver breaks out reporting whatever
    it has. lindep therefore puts a hard floor of sqrt(lindep) on the
    residual any root can ever reach -- 1e-7 at pyscf's default 1e-14. Ask
    for |r| <= 1e-8 with that default and the solve stalls at ~1e-7 and tells
    you it did not converge, forever, however many cycles it is given.

    So the threshold has to follow the tolerance: two orders below |r|^2,
    never looser than pyscf's own default, and floored well above double
    precision round-off (a vector orthogonalized to a squared norm of 1e-22
    still has ~6 honest digits left, and davidson1 projects out the existing
    subspace only once per correction rather than twice).
    """
    return float(max(floor, min(ceiling, 1e-2 * tol_residual ** 2)))


def solve_symmetric(matvec, diag, nroots=1, x0=None, pick=None,
                    tol_residual=DAVIDSON_TOL_RESIDUAL, tol_eig=None,
                    max_cycle=DAVIDSON_MAX_CYCLE,
                    max_subspace=None, precond=None, lindep=None, verbose=0,
                    warn_unconverged=True, label='Davidson', max_memory=None,
                    complete_lowest=True):
    """The `nroots` lowest eigenpairs of a real symmetric matrix-free
    operator -- or, with `pick`, the `nroots` it selects.

    matvec: callable (n,) -> (n,), or anything with a .matvec. ONE vector at a
        time; davidson1 is handed a list wrapper. An object with a `.matmat`,
        (n, m) -> (n, m), is handed each batch of trial vectors at once.
    diag: (n,) the operator's (approximate) diagonal. Used for the
        preconditioner AND, when x0 is None, for the seeds. It must be the
        diagonal of the operator `matvec` ACTUALLY applies -- if the caller
        shifts or projects inside matvec, the shifted diagonal is the one that
        belongs here.
    nroots: how many eigenpairs, clamped to n.
    x0: optional (n,) or (n, m) guess, used verbatim -- the caller owns its
        width. None seeds 2*nroots+4 lowest-diagonal unit vectors.
    pick: optional davidson1 `pick`; see overlap_pick. None takes the lowest.
    tol_residual / tol_eig: see the module docstring. The residual binds.
    max_subspace: cap on the number of trial vectors held. Storage peaks at
        roughly TWICE this, because davidson1 keeps the operator's image (ax)
        alongside the subspace (xs) -- at a doubles vector of no^2 nv^2 that
        factor is the difference between fitting in memory and not. The
        DEFAULT is sized for convergence, not for memory; this argument is the
        memory answer, and setting it low is paid for in matrix-vector
        products (see _default_subspace).
    max_memory: MB davidson1 may hold its subspace in. Above it the subspace
        goes to HDF5 files under PYSCF_TMPDIR, and the disk traffic can cost
        more than the matrix-vector products. It bounds the subspace only, so
        a caller holding other arrays passes what they leave free. None keeps
        davidson1's own default, pyscf's 4000 MB.
    max_cycle: davidson1 restarts by collapsing the subspace onto the nroots
        Ritz vectors alone, so it re-climbs out of a restart slowly and wants
        a generous budget.
    precond: override the default Jacobi-Davidson preconditioner.
    lindep: davidson1's linear-dependence threshold, on SQUARED norms. It is
        scaled with tol_residual by default and you almost certainly want
        that -- see _lindep_for.

    complete_lowest: without `pick`, a converged set is certified to be the
        LOWEST nroots, not only eigenpairs: a copy of a degenerate level the
        subspace never reached (floating point does not leave an invariant
        subspace the start missed) sits below the top root unseen. So the
        lowest root of the operator on the complement of X (X lifted above
        the top root) is solved, from seeded random directions off X, and
        merged while it lies below the top root, at most nroots + 1 rounds
        (_complete_lowest). If that solve does not converge or no round
        certifies the set, every conv is set False. False skips it (the
        complement solve itself).

    Returns (e, X, conv): e (nroots,) ascending, X (n, nroots) columns
    matching e, conv (nroots,) bool. conv is a real flag -- check it.
    """
    block = getattr(matvec, 'matmat', None)
    matvec = matvec.matvec if hasattr(matvec, 'matvec') else matvec
    diag = np.asarray(diag, float).ravel()
    n = diag.size
    nroots = max(1, min(int(nroots), n))
    if tol_eig is None:
        tol_eig = tol_residual
    if max_subspace is None:
        max_subspace = _default_subspace(nroots)
    max_subspace = int(min(max_subspace, n))
    if n > max_subspace < 3 * nroots + 4:
        flag('davidson_subspace_crowded',
            f'{label}: max_subspace={max_subspace} leaves almost no room above '
            f'the {nroots} Ritz vectors a restart collapses to, so the solve '
            'will restart continuously and may never converge. Raise it, or '
            'ask for fewer roots.', RuntimeWarning, stacklevel=3)
    # davidson1 inflates its own max_space by 4*(nroots-1) and holds nroots
    # more Ritz vectors on top of it, so the trial vectors actually held
    # number max_space + 4*(nroots-1) + nroots. Invert that, so max_subspace
    # means what it says.
    max_space = max(nroots, max_subspace - nroots - 4 * (nroots - 1))
    if lindep is None:
        lindep = _lindep_for(tol_residual)

    guess = _as_guess_list(x0, n) if x0 is not None else None
    if guess is None:
        # wider than nroots for degenerate clusters, but never so wide that
        # the seed alone crowds the subspace into restarting immediately
        seed_room = max(nroots, max_subspace // 2)
        # the subspace's room is the limit here, and a cluster wider than it
        # is opened by the corrections, so the cut is not a warning
        guess = diagonal_seeds(diag, min(n, 2 * nroots + 4, seed_room),
                               limit=seed_room, warn=False)
    own_precond = precond
    if precond is None:
        precond = jacobi_davidson_precond(diag)

    def aop(xs):
        if block is not None and len(xs) > 1:
            # one product for the whole batch: an operator whose cost is
            # dominated by vector-independent work shares it
            Y = block(np.column_stack([np.asarray(x).ravel() for x in xs]))
            return [Y[:, k] for k in range(Y.shape[1])]
        return [matvec(x) for x in xs]

    try:
        conv, e, c = pyscf_lib.davidson1(
            aop, guess, precond, nroots=nroots, pick=pick,
            tol=tol_eig, tol_residual=tol_residual, lindep=lindep,
            max_cycle=max_cycle, max_space=max_space, verbose=verbose,
            **({} if max_memory is None else {'max_memory': max_memory}))
    except LinearDependenceError as exc:
        # The trial subspace has spanned everything reachable, which at these
        # dimensions means the operator is small enough that iterating on it
        # was never the right call.
        raise RuntimeError(
            f'{label}: the trial subspace went linearly dependent before '
            f'{nroots} roots converged on a dimension-{n} operator. Below a '
            'few thousand configurations, Davidson exhausts the space long '
            'before it converges -- build the supermatrix and diagonalize it '
            'densely instead (matrix_free=False, or the route driver\'s '
            'dense_limit).') from exc

    e = np.atleast_1d(np.asarray(e, float))
    c = np.asarray(c)
    if c.ndim == 1:
        c = c[None, :]
    conv = np.atleast_1d(np.asarray(conv, bool))
    # davidson1 can return fewer roots than asked for (it says so on its own
    # logger and then hands back what it has); keep conv aligned with e.
    if conv.size < e.size:
        conv = np.concatenate([conv, np.zeros(e.size - conv.size, bool)])
    conv = conv[:e.size]

    order = np.argsort(e)
    e, X, conv = e[order], c[order].T, conv[order]

    if complete_lowest and pick is None and conv.all() and e.size < n:
        e, X, conv = _complete_lowest(
            matvec, block, diag, e, X, warn_unconverged, dict(
                tol_residual=tol_residual, tol_eig=tol_eig, max_cycle=max_cycle,
                max_subspace=max_subspace, precond=own_precond, lindep=lindep,
                verbose=verbose, label=label + ' (complement)',
                max_memory=max_memory))
        if not conv.all():
            return e, X, conv               # _complete_lowest said why

    if warn_unconverged and not conv.all():
        stuck = np.flatnonzero(~conv)
        flag('davidson_not_converged',
            f'{label} left {stuck.size} of {e.size} roots unconverged after '
            f'{max_cycle} cycles at |r| <= {tol_residual:g} (roots '
            f'{stuck.tolist()}); their energies are whatever the last '
            'subspace happened to give. Raise max_cycle or max_subspace, or '
            'loosen the tolerance.', RuntimeWarning, stacklevel=3)
    return e, X, conv


class _Deflated:
    """A on the complement of the orthonormal columns of X, with X lifted to
    `lift`: P A P + lift X X^T, P = 1 - X X^T. A batch goes through `block`
    when the operator has one.

    `matmat` is a property, never a bound method stored on the instance: that
    would make every instance a reference cycle, which keeps the operator it
    deflates (and what that operator holds) alive until the cycle collector
    runs instead of until the solve returns."""

    def __init__(self, matvec, block, X, lift):
        self.X, self.lift, self._mv, self._block = X, lift, matvec, block

    @property
    def matmat(self):
        if self._block is None:
            raise AttributeError('matmat: the operator has no block form')
        return self._matmat

    def _matmat(self, V):
        X = self.X
        C = X.T @ V
        AV = self._block(V - X @ C)
        return AV - X @ (X.T @ AV) + self.lift * (X @ C)

    def matvec(self, v):
        X = self.X
        v = np.asarray(v).ravel()
        c = X.T @ v
        Av = np.asarray(self._mv(v - X @ c)).ravel()
        return Av - X @ (X.T @ Av) + self.lift * (X @ c)


def _off(V, X):
    """The columns of V projected off X (twice) and normalized; null ones dropped."""
    V = V - X @ (X.T @ V)
    V = V - X @ (X.T @ V)
    nrm = np.linalg.norm(V, axis=0)
    keep = nrm > DAVIDSON_NULL_DIRECTION
    return V[:, keep] / nrm[keep]


def completed_lowest(matvec, diag, e, X, tol_residual=DAVIDSON_TOL_RESIDUAL,
                     max_subspace=None, max_memory=None, label='Davidson'):
    """(e, X, why): solve_symmetric's check that a set is the lowest, on
    eigenpairs solved elsewhere: e (k,) ascending, X (n, k) orthonormal
    columns, converged to `tol_residual`. The arguments are
    solve_symmetric's; the check runs for at most DAVIDSON_MAX_CYCLE cycles,
    whatever the solve before it was given. A set that passes comes back as
    it is, the same arrays; one that misses a lower root comes back with that
    root in the place of its top one. why: None where the set returned is
    certified, else what stopped the check (`_completed`)."""
    block = getattr(matvec, 'matmat', None)
    matvec = matvec.matvec if hasattr(matvec, 'matvec') else matvec
    diag = np.asarray(diag, float).ravel()
    room = _default_subspace(X.shape[1])
    room = int(min(room if max_subspace is None else min(room, max_subspace),
                   diag.size))
    return _completed(matvec, block, diag, e, X, dict(
        tol_residual=tol_residual, tol_eig=tol_residual,
        max_cycle=DAVIDSON_MAX_CYCLE, max_subspace=room, precond=None,
        lindep=_lindep_for(tol_residual), verbose=0,
        label=label + ' (complement)', max_memory=max_memory))


def _complete_lowest(matvec, block, diag, e, X, warn, opts):
    """(e, X, conv) of solve_symmetric's lowest-k set after `_completed`:
    conv all True where it is certified, else all False, warned about."""
    e, X, why = _completed(matvec, block, diag, e, X, opts)
    if why is not None and warn:
        flag('davidson_lowest_not_certified',
            f"{opts['label']}: the {len(e)} converged roots are not certified "
            f'to be the lowest ({why}); all reported unconverged.',
            RuntimeWarning, stacklevel=3)
    return e, X, np.full(len(e), why is None)


def _lowest_from_random(op, diag, top, x0, opts):
    """solve_symmetric for the lowest root of `op` alone, from the random
    vectors x0, every correction aimed below `top` and the diagonal's minimum
    until the root has settled (`_completed`)."""
    shift = DAVIDSON_COMPLETION_SHIFT
    aim = min(top, diag.min()) - shift
    correct = opts['precond'] or jacobi_davidson_precond(diag)

    def precond(r, theta, x):
        settled = np.linalg.norm(r) < shift
        return correct(r, theta if settled else min(theta, aim), x)

    return solve_symmetric(op, diag, nroots=1, x0=x0, warn_unconverged=False,
                           complete_lowest=False, **{**opts, 'precond': precond})


def lowest_from_random(op, diag, count, tol_residual, max_subspace=None,
                       max_memory=None, label='Davidson'):
    """(mu, y, converged): the lowest eigenpair of a symmetric `op` (matvec
    and matmat) whose sign is asked for, from `count` random vectors and no
    unit vector, for at most DAVIDSON_MAX_CYCLE cycles: the search of
    `completed_lowest` on an operator that is deflated already."""
    diag = np.asarray(diag, float).ravel()
    room = _default_subspace(count)
    room = int(min(room if max_subspace is None else min(room, max_subspace),
                   diag.size))
    x0 = np.linalg.qr(np.random.default_rng(DAVIDSON_COMPLETION_SEED)
                      .standard_normal((diag.size, count)))[0]
    mu, y, converged = _lowest_from_random(op, diag, 0.0, x0, dict(
        tol_residual=tol_residual, tol_eig=tol_residual,
        max_cycle=DAVIDSON_MAX_CYCLE, max_subspace=room, precond=None,
        lindep=_lindep_for(tol_residual), verbose=0, label=label,
        max_memory=max_memory))
    return float(mu[0]), np.asarray(y)[:, 0], bool(np.all(converged))


def _completed(matvec, block, diag, e, X, opts):
    """(e, X, why) of a converged lowest-k set, completed: the lowest
    root of A on the complement of X (X lifted above the top root) replaces the
    top root when it lies below it by more than tol_residual (so an exactly
    degenerate copy at the top is not swapped back and forth); repeated until
    a complement solve certifies the set, at most k + 1 rounds. One root per
    round: the decision needs only the lowest, and a many-root complement
    solve stalls at tight tolerance when its roots span a wide range. why:
    None for a certified set, else that a complement solve did not converge
    or that no round certified it.

    The start is k random vectors and no unit vector. A one-root solve refines
    its lowest Ritz vector alone, so a unit vector that is an eigenvector, or
    nearly one, converges before the random vectors have shown a lower root of
    another symmetry block.

    A random vector's Ritz value starts in the middle of the spectrum, and a
    correction r / (d - aim) aimed at a level converges to one near it. d is
    the diagonal of the deflated operator, which has no eigenvalue above its
    smallest element: aimed DAVIDSON_COMPLETION_SHIFT below that element and
    the top root the correction is positive on every configuration and leads
    downwards, and once the residual norm is below the shift the root has
    settled and the aim is its Ritz value.

    A certificate from random vectors is no proof: a start with almost no
    weight on the missed root can converge past it."""
    n, k = X.shape
    tol = opts['tol_residual']
    rng = np.random.default_rng(DAVIDSON_COMPLETION_SEED)
    for _ in range(k + 1):
        if n - k < 1:
            return e, X, None
        top = e[-1]
        lift = top + abs(top) + (top - e[0]) + 1.0
        mu, Y, cconv = _lowest_from_random(
            _Deflated(matvec, block, X, lift), diag + X ** 2 @ (lift - e), top,
            _off(rng.standard_normal((n, k)), X), opts)
        if not cconv.all():
            return e, X, 'the solve on their complement did not converge'
        if mu[0] >= top - tol:
            return e, X, None
        y = np.asarray(Y)[:, 0]
        y = y - X @ (X.T @ y)
        y = y / np.linalg.norm(y)
        w_all = np.append(e, mu[0])
        X_all = np.column_stack([X, y])
        order = np.argsort(w_all, kind='stable')[:k]
        e, X = w_all[order], X_all[:, order]
    return e, X, f'{k + 1} rounds of merging did not end in a certificate'


def solve_harmonic(matvec, diag, x0, shift, n_wanted, ucc, project=None, log=None):
    """The n_wanted eigenpairs of a real symmetric matrix-free operator just below `shift`, interior roots of its
    spectrum: the most negative eigenvalues of (A - shift)^-1, an extremal problem, by harmonic Ritz vectors of the
    subspace (Morgan, Linear Algebra Appl. 154, 289 (1991); Paige, Parlett, van der Vorst, Numer. Linear Algebra
    Appl. 2, 115 (1995)), so a spurious interior Ritz value never enters. Eigenvalues are the Rayleigh quotients of
    those vectors; corrections are Davidson-preconditioned with diag, aimed at shift until a root's Weinstein
    interval lies below it and at the root's Rayleigh quotient after that.

    matvec: (n,) -> (n,), one vector at a time. x0: the start vectors. ucc: the UCCNumerics section (a root is
    converged at residual norm satellite_residual_tol and eigenvalue change satellite_eig_tol within
    satellite_max_cycle iterations; the space holds max(satellite_max_subspace, harmonic_space_per_root * n_wanted)
    vectors and a restart keeps harmonic_keep_per_root harmonic Ritz vectors per root). project maps a vector into
    the solved space (an irrep, a spin sector); log gets the largest residual norm now and then. Where x0 holds fewer
    than n_wanted independent vectors, unit vectors complete it, the diagonal elements nearest below shift first.
    Returns (converged, eigenvalues, vectors, residual norms) of at most n_wanted roots, every eigenvalue below shift:
    fewer than n_wanted where fewer were found there. The harmonic Ritz vectors that fill the missing places come from
    the top of the spectrum and are never returned; the search for more roots goes on until they converge too or
    satellite_max_cycle is reached. Each root returned is judged by its own residual, and that none is missing is for
    harmonic_gap_probe(whole=True) or a dense check to say."""
    project = (lambda v: v) if project is None else project
    diag = np.asarray(diag, dtype=float)
    max_space = max(ucc.satellite_max_subspace, ucc.harmonic_space_per_root * n_wanted)
    dim = len(diag)
    V = np.empty((max_space, dim))
    W = np.empty((max_space, dim))
    H = np.zeros((max_space, max_space))     # V A V^T
    WW = np.zeros((max_space, max_space))    # (A V)(A V)^T
    m = 0

    def add(vs):
        nonlocal m
        for v in vs:
            v = project(np.asarray(v, dtype=float))
            left, norm = 1.0, np.linalg.norm(v)
            if norm == 0.0 or m == max_space:
                continue
            # What is left of a direction that lies almost in the space is partly rounding, which is not in the solved
            # space, where alone the operator is symmetric: project and orthogonalize it again at unit length, until a
            # pass takes little away. Once the space is the whole solved space nothing is left of any direction.
            while True:
                v = project(v / norm)
                v = v - V[:m].T @ (V[:m] @ v)
                norm = np.linalg.norm(v)
                left *= norm
                if left < HARMONIC_DAVIDSON_DROP or norm > HARMONIC_DAVIDSON_KEPT:
                    break
            if left < HARMONIC_DAVIDSON_DROP:
                continue
            V[m] = v / norm
            W[m] = matvec(V[m])
            H[m, :m + 1] = H[:m + 1, m] = V[:m + 1] @ W[m]
            WW[m, :m + 1] = WW[:m + 1, m] = W[:m + 1] @ W[m]
            m += 1

    add(x0)
    if m < n_wanted:
        # after this the space is smaller than n_wanted only where the solved space is
        for j in np.lexsort((np.abs(diag - shift), diag >= shift)):
            v = project(np.eye(1, dim, j)[0])
            if np.linalg.norm(v) > HARMONIC_DAVIDSON_DROP:
                add([v])
            if m == n_wanted:
                break
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0), [], np.zeros(0)
    rho_old = np.full(min(m, n_wanted), np.inf)
    for it in range(ucc.satellite_max_cycle):
        Hs = 0.5 * (H[:m, :m] + H[:m, :m].T)
        # (A V - s V)^T (A V - s V) y = nu (V^T (A - s) V) y, nu = theta - s: the most negative 1 / nu first
        G = WW[:m, :m] - 2.0 * shift * Hs + shift ** 2 * np.eye(m)
        Yall = scipy.linalg.eigh(Hs - shift * np.eye(m), G)[1]
        Y = Yall[:, :n_wanted] / np.linalg.norm(Yall[:, :n_wanted], axis=0)
        k = Y.shape[1]
        rho = np.einsum('ik,ij,jk->k', Y, Hs, Y)
        X = Y.T @ V[:m]
        R = Y.T @ W[:m] - rho[:, None] * X
        rnorm = np.linalg.norm(R, axis=1)
        conv = (rnorm < ucc.satellite_residual_tol) & (np.abs(rho - rho_old) < ucc.satellite_eig_tol)
        rho_old = rho
        if log is not None and it % HARMONIC_LOG_EVERY == 0:
            log(f'  iteration {it}: subspace {m}, {int(conv.sum())}/{k} converged, largest residual {rnorm.max():.2e}, '
                f'residuals {" ".join(f"{r:.1e}" for r in rnorm)}')
        if conv.all():
            break
        new = []
        for j in np.flatnonzero(~conv):
            # aim at the shift until the Weinstein interval [rho - r, rho + r] lies below it, then at rho: aimed at a
            # Rayleigh quotient far below the shift, a poor start converges to roots near that quotient instead
            d = diag - (rho[j] if rho[j] + rnorm[j] < shift else shift)
            d[np.abs(d) < DAVIDSON_DENOMINATOR_FLOOR] = DAVIDSON_DENOMINATOR_FLOOR
            new.append(R[j] / d)
        if m + len(new) > max_space:
            # restart on the harmonic Ritz vectors of the most negative 1 / nu (no new products)
            Q, _ = np.linalg.qr(Yall[:, :min(m, ucc.harmonic_keep_per_root * n_wanted)])
            V[:Q.shape[1]], W[:Q.shape[1]] = Q.T @ V[:m], Q.T @ W[:m]
            H[:Q.shape[1], :Q.shape[1]] = Q.T @ Hs @ Q
            WW[:Q.shape[1], :Q.shape[1]] = Q.T @ WW[:m, :m] @ Q
            m = Q.shape[1]
        add(new)
    # a harmonic Ritz value 1 / nu has the sign of rho - shift, and the space never has more negative ones than the
    # operator has eigenvalues below shift
    below = rho < shift
    if log is not None and not below.all():
        log(f'  {int(below.sum())} of {n_wanted} roots found below the shift; the search for more '
            + ('converged' if conv[~below].all() else 'stopped unconverged'))
    return conv[below], rho[below], list(X[below]), rnorm[below]


def harmonic_gap_probe(matvec, diag, shift, rho, X, rnorm, ucc, project=None, whole=False):
    """Look for an exact eigenvalue that a converged solve_harmonic set (eigenvalues rho, vectors X, residual norms
    rnorm) left out of the window it covers, [min(rho), shift): one more harmonic root just below shift of the
    operator deflated by X, started from the ucc.harmonic_gap_probe_seeds diagonal elements nearest below shift, for
    at most ucc.harmonic_gap_probe_cycles iterations. The deflated operator is symmetric, so it has an eigenvalue
    within the probe's residual norm of the probe's Rayleigh quotient; when that interval, widened by the largest
    converged residual norm (the deflation is by approximate eigenvectors), lies inside the window, the converged set
    missed an eigenvalue there. whole: the set claims every eigenvalue below shift (solve_harmonic returned fewer roots
    than it was asked for), so the window has no lower end. A probe that finds nothing proves nothing; a dense check of
    a small block is the certificate. Costs at most harmonic_gap_probe_cycles x seeds products; changes nothing in rho
    or X.
    Returns dict(missed, value, residual, converged, products)."""
    project = (lambda v: v) if project is None else project
    diag = np.asarray(diag, dtype=float)
    none = dict(missed=False, value=None, residual=None, converged=False, products=0)
    if ucc.harmonic_gap_probe_cycles == 0 or (len(rho) == 0 and not whole):
        return none
    Q, _ = np.linalg.qr(np.asarray(X, dtype=float).reshape(len(rho), len(diag)).T)
    products = [0]

    def deflate(v):
        v = project(np.asarray(v, dtype=float))
        for _ in range(2):
            v = v - Q @ (Q.T @ v)
        return v

    def deflated(v):
        products[0] += 1
        return deflate(matvec(deflate(v)))

    below = np.flatnonzero(diag < shift)
    seeds = []
    for j in below[np.argsort(shift - diag[below], kind='stable')]:
        v = deflate(np.eye(1, len(diag), j)[0])
        if np.linalg.norm(v) > HARMONIC_DAVIDSON_DROP:
            seeds.append(v)
        if len(seeds) == ucc.harmonic_gap_probe_seeds:
            break
    if not seeds:
        return none
    probe = dataclasses.replace(ucc, satellite_max_cycle=ucc.harmonic_gap_probe_cycles)
    conv, value, _, res = solve_harmonic(deflated, diag, seeds, shift, 1, probe, project=deflate)
    if len(value) == 0:
        # nothing below the shift was found on the complement
        return dict(none, products=products[0])
    value, res = float(value[0]), float(res[0])
    margin = float(np.max(rnorm, initial=0.0))
    missed = bool(value + res + margin < shift and (whole or value - res - margin > float(np.min(rho))))
    return dict(missed=missed, value=value, residual=res, converged=bool(conv[0]), products=products[0])
