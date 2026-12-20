"""Doubles fold of the EE-ADC operator: the singles problem at its own frequency.

At block order o_dd = 0 (levels adc2 and gf2) the doubles block of the EE-ADC
supermatrix is the bare diagonal D_ijab = ε_a + ε_b - ε_i - ε_j, so the doubles
can be eliminated without approximation: the supermatrix eigenproblem

    sum_jb M_ia,jb y_jb + sum_K V_K,ia Y_K = ω y_ia ,
    sum_jb V_K,jb y_jb + D_K Y_K = ω Y_K

gives Y_K = sum_jb V_K,jb y_jb / (ω - D_K) and sum_jb A_eff(ω)_ia,jb y_jb = ω y_ia,

    A_eff(ω)_ia,jb = M_ia,jb - sum_K V_K,ia V_K,jb / (D_K - ω) ,

with ia, jb the singles and K the doubles of the flat adc2 layout, in whose
metric the supermatrix is symmetric (K is a spin-resolved (k, l, c, d)). Level
gw (ee_gw_pieces, eq 66: BSE@GW with one doubles set) has the same shape with
K = (k, c, m) per spin block, a particle-hole pair times a screening mode,
D_kcm = Ω_m + ε_c - ε_k, and the plain sum over its blocks as the doubles norm
(pieces['dnorm2']). Level dbse2 (ee_dbse2_pieces, eq 71 of Monino and Loos) puts
two copies of its doubles on one diagonal with the metric η = diag(+1, -1): its
'Vt' is the η-transpose of V and its dnorm2 the signed norm |Z+|² - |Z-|², so the
derivative below carries both signs and T1 may exceed 1.
For the eigenpair (λ(ω), y) of A_eff(ω) with sum_ia y_ia² = 1,

    dλ/dω = -sum_K (sum_jb V_K,jb y_jb)² / (D_K - ω)²,
    T1 = 1 / (1 - dλ/dω)      (the singles weight of the full eigenvector),

and self-consistency λ(ω) = ω is reached by default in one Davidson whose roots
carry their own ω (solver='davidson', _davidson_omega), each root then polished
by Newton, or per root by Newton alone (solver='newton'),

    ω_{k+1} = ω_k + (λ(ω_k) - ω_k) T1(ω_k),

with a fixed-point fallback ω_{k+1} = λ(ω_k), DIIS-accelerated, when T1 falls
under t_min (a doubles element near ω makes the derivative unreliable). This
is the shape of Turbomole's RI-CC2 solver on the ADC operator; the doubles
vector exists only inside one matvec. fold_step takes the first-order step of Monino
and Loos eqs 40 to 43 once from a static start with the vector frozen; for a unit
eigenvector of A_static it is that Newton step.

Flat singles vectors here are the singles segments of ee_r_sigma's layout,
length 2 no nv (aa block then bb block); with a spin channel, the channel basis
of ee_spin_adapt.channel_basis at the singles layout (level 'adc1').

References
----------
E. Monino and P.-F. Loos, J. Chem. Phys. 159, 034105 (2023), eq 53 (gf2), eq 66
(gw), eqs 40 to 43 (fold_step).
C. Hättig and F. Weigend, J. Chem. Phys. (2000), doi:10.1063/1.1290013 (the
folded-doubles solver of RI-CC2).
"""
import contextvars
import time
import warnings

import numpy as np

from src.SingleReference.ADC.eeADC import ee_r_sigma as _r
from src.SingleReference.ADC.eeADC.ee_spin_blocks import SB
from src.Base.numerics.constants import (EE_FOLD_AEFF_SEED_RESIDUAL,
                                         EE_FOLD_BLOCK_AEFF_SEED_RESIDUAL, EE_FOLD_BLOCK_BRACKET,
                                         EE_FOLD_BLOCK_BUFFER, EE_FOLD_BLOCK_FOLD_BOUND,
                                         EE_FOLD_BLOCK_LINDEP, EE_FOLD_BLOCK_MARGIN,
                                         EE_FOLD_BLOCK_MAX_ITER, EE_FOLD_BLOCK_MAX_MOVES,
                                         EE_FOLD_BLOCK_MAX_NODES, EE_FOLD_BLOCK_MODEL_RESIDUAL,
                                         EE_FOLD_BLOCK_NODE_TARGET, EE_FOLD_CHECK_RESIDUAL,
                                         EE_FOLD_CHECK_SEEDS, EE_FOLD_CHECK_SHIFT,
                                         EE_FOLD_COUNT_ROUNDS, EE_FOLD_DEGENERATE,
                                         EE_FOLD_DUPLICATE, EE_FOLD_FOLLOW, EE_FOLD_HEARTBEAT,
                                         EE_FOLD_INNER_CAP, EE_FOLD_INNER_RATIO,
                                         EE_FOLD_MODEL_ROOT_MAX_ITER, EE_FOLD_MODEL_ROOT_STEP,
                                         EE_FOLD_M_SEED_RESIDUAL, EE_FOLD_RECENTRE,
                                         EE_FOLD_SEED_RESIDUAL, EE_FOLD_SEED_SPLIT, EE_FOLD_SPAN)
from src.Base.utils.linear_algebra.orthogonalization import extend_orthonormal
from src.Solvers.davidson import (diagonal_seeds, jacobi_davidson_precond,
                                  overlap_pick, solve_symmetric)

FOLD_LEVELS = ('adc2', 'gf2', 'gw', 'dbse2')
_CHANNEL = {'singlet': +1.0, 'triplet': -1.0}
# the progress record of the solve_folded call in flight at verbose >= 1, else None
_TRACE = contextvars.ContextVar('ee_fold_trace', default=None)
# the named flags of the solve_folded call in flight (FoldResult.flags), else None
_FLAGS = contextvars.ContextVar('ee_fold_flags', default=None)


class _Trace:
    """Elapsed time and matvec count of one solve_folded call, stamped on every line
    it prints, so a run killed mid-solve shows its phase and how long that ran."""

    def __init__(self, label):
        self.label = label
        self.t0 = self.beat = time.perf_counter()
        self.nmv = 0

    def say(self, text, label=None):
        print(f'{label or self.label} {text}   [t = '
              f'{time.perf_counter() - self.t0:.1f} s, mv = {self.nmv}]', flush=True)


def _count(k):
    """k applications of the operator against the traced call in flight, if any."""
    tr = _TRACE.get()
    if tr is not None:
        tr.nmv += k


def _say(label, text):
    """One progress line: stamped inside a traced call, plain otherwise."""
    tr = _TRACE.get()
    if tr is None:
        print(f'{label} {text}', flush=True)
    else:
        tr.say(text, label)


def _flag(name, text, stacklevel):
    """Warn `text` and write it, as the named flag `name`, into the flags of the
    solve_folded call in flight (FoldResult.flags): a numerical event of the
    solve warns, is flagged and the solve carries on (the library's rule:
    refuse bad inputs, warn about numerical events)."""
    warnings.warn(text, RuntimeWarning, stacklevel=stacklevel + 1)
    flags = _FLAGS.get()
    if flags is not None:
        flags.append({'flag': name, 'message': text})


def _solve(matvec, diag, report=True, **kw):
    """solve_symmetric, its matvecs counted against the traced call in flight: a
    heartbeat every EE_FOLD_HEARTBEAT s inside the solve, and with report one line when it
    returns; untraced, solve_symmetric alone."""
    tr = _TRACE.get()
    if tr is None:
        return solve_symmetric(matvec, diag, **kw)
    lab = kw.get('label', '')
    phase = lab[len(tr.label):].strip() if lab.startswith(tr.label) else lab
    n0, t0 = tr.nmv, time.perf_counter()

    def beat(k):
        tr.nmv += k
        now = time.perf_counter()
        if now - tr.beat >= EE_FOLD_HEARTBEAT:
            tr.beat = now
            tr.say(f'{phase}: running, {tr.nmv - n0} matvecs, {now - t0:.1f} s')

    def counted(u):
        beat(1)
        return matvec(u)

    if hasattr(matvec, 'matmat'):
        # a batch in one product, as solve_symmetric hands an operator that has one
        def matmat(U):
            beat(U.shape[1])
            return matvec.matmat(U)
        counted.matmat = matmat
    e, X, conv = solve_symmetric(counted, diag, **kw)
    if report:
        w = np.asarray(e, float)
        tr.say(f'{phase}: {w.size} root(s) from {w.min():.8f} to {w.max():.8f} Ha, '
               f'{tr.nmv - n0} matvecs, {time.perf_counter() - t0:.1f} s, '
               f'{int(np.count_nonzero(conv))} converged')
    return e, X, conv


def singles_flat_to_sb(u, no, nv):
    """Flat singles vector, shape (2 no nv,), aa then bb -> SB {'aa', 'bb'} of
    shape (no, nv), index order (i, a)."""
    return _r.to_blocks(np.asarray(u, float), no, nv, 'adc1')[0]


def singles_sb_to_flat(w1, no, nv):
    """SB singles {'aa', 'bb'} shape (no, nv) -> flat vector, shape (2 no nv,)."""
    return _r.from_blocks(w1, SB(), no, nv, 'adc1')


def doubles_sb_to_flat(W, no, nv):
    """SB doubles -> the doubles segment of the adc2 layout, shape
    (2 n_same + n_mixed,), in the metric the full eigenvector is normalised in."""
    n_s = no * nv
    return _r.from_blocks(SB(), W, no, nv, 'adc2')[2 * n_s:]


def _check_level(pieces):
    if pieces.get('operator') is not None:
        # an operator (ee_ri_fold) carries its own spin channel and levels
        return
    if pieces['level'] not in FOLD_LEVELS:
        raise ValueError(f"the fold needs a bare-diagonal doubles block; level="
                         f"{pieces['level']!r} is not one of {FOLD_LEVELS}")
    if pieces['level'] in ('gw', 'dbse2') and pieces.get('dnorm2') is None:
        # the adc2 flat layout would read none of these doubles blocks
        raise ValueError(f"level={pieces['level']!r} needs pieces['dnorm2'], the norm "
                         "of its own doubles layout")


def _check_vector(u, n):
    u = np.asarray(u)
    if np.iscomplexobj(u):
        raise ValueError('the fold is real symmetric; a complex vector was passed')
    u = u.ravel()
    if u.size != n:
        raise ValueError(f'singles vector of length {u.size}, expected {n}')
    return u.astype(float, copy=False)


def folded_operator(pieces, omega, spin=None):
    """A_eff(ω) on flat singles vectors, one spin channel or both.

    Parameters
    ----------
    pieces : dict
        From ``build_operator(..., pieces=True)``: 'M' (SB, blocks of shape
        (no, nv, no, nv), index order (i, a, j, b)), 'V' (SB singles, blocks
        (no, nv), (i, a) -> SB doubles, blocks (no, no, nv, nv), (i, j, a, b), or,
        at level gw, blocks 'aa' and 'bb' of shape (no, nv, nm), (k, c, m)),
        'Vt' (the reverse map), 'D' (ndarray, shape (no, no, nv, nv), index
        order (i, j, a, b), or, at level gw, shape (no, nv, nm), index order
        (k, c, m)), 'level', 'no', 'nv', 'be'; 'dnorm2' (optional: SB doubles
        -> float sum_K Y_K², for a doubles layout other than adc2's; the signed
        |Z+|² - |Z-|² at level dbse2);
        'dense_limit' (optional int, default 0: solve_folded's dense_limit when
        the caller passes None); 'K' (optional: the fused kernel
        K(y1, omega, powers) -> (ws, dn2) with y1 an SB singles vector, ws[i]
        the SB singles sum_K V_K,ia (V y1)_K / (D_K - ω)^powers[i] and dn2 the
        float sum_K (V y1)_K² / (D_K - ω)², for a pieces set that streams the
        doubles instead of forming V(y1); powers may be empty);
        'fold_diagonal' (optional: ω -> (n,), a model of the fold's diagonal
        on the channel's vectors, read by the block solve as an operator's
        fold_diagonal).
    omega : float or None
        Frequency in Hartree; None gives the bare singles block M.
    spin : {'singlet', 'triplet', None}
        Restrict to one eigenspace of the alpha<->beta flip.

    Returns
    -------
    matvec : callable
        u (n,) -> A_eff(ω) u (n,), n = 2 no nv or the channel's size.
    dmatvec : callable
        u (n,) -> sum_K (sum_jb V_K,jb u_jb)² / (D_K - ω)² (a float; the pieces'
        signed dnorm2 at level dbse2), so that dλ/dω = -dmatvec(y) for a unit
        eigenvector y; 0.0 when omega is None.
        dmatvec(u, vector=True) -> dA_eff/dω u = -V^T (D - ω)^-2 V u (n,), so
        that u @ dmatvec(u, vector=True) == -dmatvec(u); zeros when omega is
        None.
    diag_s : ndarray, shape (n,)
        Diagonal of M on the channel's representative entries (preconditioner).
    embed, restrict : callables
        Channel basis -> full singles vector and back; identities for spin=None.
    """
    _check_level(pieces)
    if pieces.get('operator') is not None:
        return _operator_folded(pieces, omega, spin)
    no, nv, be = pieces['no'], pieces['nv'], pieces['be']
    M, V, Vt, D = pieces['M'], pieces['V'], pieces['Vt'], pieces['D']
    dnorm2 = pieces.get('dnorm2')
    n_full = 2 * no * nv
    if spin is None:
        def embed(u):
            return np.asarray(u, float)

        def restrict(v):
            return np.asarray(v, float)
        reps = np.arange(n_full)
    else:
        if spin not in _CHANNEL:
            raise ValueError(f"spin={spin!r}; expected 'singlet', 'triplet' or None")
        from src.SingleReference.ADC.eeADC.ee_spin_adapt import channel_basis
        embed, restrict, reps = channel_basis(n_full, no, nv, 'adc1',
                                              _CHANNEL[spin])
    n = reps.size
    # diag of M on the singles layout: M_ia,ia of the aa and the bb block
    m_diag = np.concatenate([np.einsum('iaia->ia', M.get('aaaa')).ravel(),
                             np.einsum('iaia->ia', M.get('bbbb')).ravel()])
    diag_s = m_diag[reps]
    denom = None if omega is None else D - omega        # (D - ω), sign kept
    kernel = pieces.get('K')

    def apply(y1, powers):
        # ws[i] = sum_K V_K,ia (V y1)_K / (D_K - ω)^p for p in powers, and
        # dn2 = sum_K (V y1)_K² / (D_K - ω)²; a pieces['K'] does both in one pass
        if kernel is not None:
            return kernel(y1, omega, powers)
        Y = be.divide(V(y1), denom)                       # (V y1)_K / (D_K - ω)
        ws = []
        for p in powers:
            Yp = Y
            for _ in range(p - 1):
                Yp = be.divide(Yp, denom)                 # one more (D_K - ω)
            ws.append(Vt(Yp))
        if dnorm2 is not None:
            # sum_K Y_K² in the pieces' own doubles layout
            return ws, float(dnorm2(Y))
        Yf = doubles_sb_to_flat(Y, no, nv)
        return ws, float(Yf @ Yf)

    def matvec(u):
        u = _check_vector(u, n)
        y1 = singles_flat_to_sb(embed(u), no, nv)
        w1 = be.ein('iajb,jb->ia', M, y1)                 # sum_jb M_ia,jb y_jb
        if denom is not None:
            # - sum_K V_K,ia (sum_jb V_K,jb y_jb) / (D_K - ω) : the folded doubles
            w1 = w1 - apply(y1, (1,))[0][0]
        return restrict(singles_sb_to_flat(w1, no, nv))

    def dmatvec(u, vector=False):
        if denom is None:
            return np.zeros(n) if vector else 0.0
        u = _check_vector(u, n)
        y1 = singles_flat_to_sb(embed(u), no, nv)
        if vector:
            # - sum_K V_K,ia (sum_jb V_K,jb y_jb) / (D_K - ω)² : dA_eff/dω applied to u
            w2 = apply(y1, (2,))[0][0]
            return -restrict(singles_sb_to_flat(w2, no, nv))
        # sum_K (sum_jb V_K,jb y_jb)² / (D_K - ω)², no coupling back to the singles
        return apply(y1, ())[1]

    return matvec, dmatvec, diag_s, embed, restrict


def _operator_folded(pieces, omega, spin):
    """folded_operator for pieces carrying an operator (ee_ri_fold.RIFoldADC2):
    it acts on its own spin channel, whose basis is the alpha block of the
    flip pairs (ee_spin_adapt.channel_basis at level 'adc1'), so embed and
    restrict are those of that basis and the matvec has a block form."""
    from src.SingleReference.ADC.eeADC.ee_spin_adapt import channel_basis
    from src.SingleReference.ADC.eeADC.ee_ri_fold import FoldedMatvec
    op = pieces['operator']
    if spin != op.spin:
        raise ValueError(f"the operator solves the {op.spin} channel; spin="
                         f"{spin!r} asked")
    no, nv = pieces['no'], pieces['nv']
    embed, restrict, _ = channel_basis(2 * no * nv, no, nv, 'adc1',
                                       _CHANNEL[spin])
    mv = FoldedMatvec(op, omega)

    def dmatvec(u, vector=False):
        if omega is None:
            return np.zeros(op.n) if vector else 0.0
        u = _check_vector(u, op.n)
        if vector:
            # dA_eff/dω u = -C (D - ω)^-2 C^T u, the operator's derivative image
            return op.fold_images(u[:, None], [omega], derivative=[True])[1][0][:, 0]
        return float(op.doubles_dot(u, omega, u, omega))

    return mv, dmatvec, op.diag.copy(), embed, restrict


def _d_min(pieces):
    """The lowest doubles energy min_K D_K."""
    if pieces.get('operator') is not None:
        return float(pieces['d_min'])
    return float(np.min(pieces['D']))


def _fold_model(pieces):
    """ω -> (n,), the model of the fold's diagonal: the operator's
    (fold_diagonal), else pieces['fold_diagonal']; None without one."""
    op = pieces.get('operator')
    if op is not None:
        return getattr(op, 'fold_diagonal', None)
    return pieces.get('fold_diagonal')


def dense_effective(matvec, n):
    """A_eff as an (n, n) array from n unit-vector matvecs, symmetrised."""
    A = np.column_stack([matvec(np.eye(n)[:, k]) for k in range(n)])
    return 0.5 * (A + A.T)


class FoldResult:
    """Per-root results of solve_folded.

    omega : ndarray, shape (nout,), Hartree, ascending
    y : ndarray, shape (n, nout), unit singles vectors in the channel basis
    x1 : ndarray, shape (n, nout), sqrt(T1) y, the singles part of the unit full
        eigenvector; embed(x1[:, r]) is the full flat spin-orbital singles vector
    t1 : ndarray, shape (nout,), singles weights in (0, 1], above 1 at level dbse2 on
        a rising branch (dnorm2 < 0)
    level : ndarray, shape (nout,), int, the level of each root; the partners of a
        degenerate level share its index and its omega, and a seed level that
        A_eff splits gives each of its roots a level of its own
    steps : ndarray, shape (nout,), outer iterations used; for a 'davidson' root
        those of its exact polish, the Davidson's cycles printed by the trace
    loop : list of str, 'newton', 'fixed', 'index' (solved by branch index) or
        'davidson' (found by the root-wise Davidson, then polished) per root
    converged : ndarray, shape (nout,), bool
    embed : callable, channel vector -> full flat singles vector
    flags : list of {'flag': name, 'message': text}, the call's numerical events
        (each also a RuntimeWarning): roots_missing, roots_not_converged,
        root_not_converged, level_not_converged, branch_root_not_converged,
        model_roots_not_converged, model_branch_unsolved, root_crossing,
        level_crossing, level_split, branches_split, duplicate_root_dropped,
        block_reaches_doubles, roots_above_doubles_unchecked; empty for a clean
        solve

    nout >= nroots unless a RuntimeWarning reports roots not found: a degenerate
    level cut by nroots comes back whole. Level indices need not be consecutive:
    roots solved past the cut and copies of one root are dropped.
    """

    def __init__(self, omega, y, t1, steps, loop, converged, embed, level,
                 flags=None):
        self.omega, self.y, self.t1 = omega, y, t1
        self.steps, self.loop, self.converged = steps, loop, converged
        self.embed = embed
        self.flags = list(flags or [])
        self.level = np.asarray(level, int)
        self.x1 = y * np.sqrt(t1)[None, :]


class _Shifted:
    """u -> M u + d u for a diagonal d (n,), with M's block form where it has one.

    `matmat` is a property, not a closure over self stored on self, so an
    instance is no reference cycle and releases M when it goes (`_Deflated`)."""

    def __init__(self, mv, d):
        self.mv, self.d = mv, np.asarray(d, float)

    @property
    def matmat(self):
        if not hasattr(self.mv, 'matmat'):
            raise AttributeError('matmat: M has no block form')
        return self._matmat

    def _matmat(self, U):
        return self.mv.matmat(U) + self.d[:, None] * U

    def __call__(self, u):
        return self.mv(u) + self.d * np.ravel(u)


def _matmat(mv, U):
    """sum_q A_pq U_qr for every column of U (n, m), in one block where mv has one."""
    if hasattr(mv, 'matmat'):
        return mv.matmat(U)
    return np.column_stack([mv(U[:, r]) for r in range(U.shape[1])])


def _diis_step(hist_omega, hist_err):
    """Pulay step on the scalar history: ω_next = sum_k c_k λ_k, λ_k = ω_k + e_k,
    with the c_k of least norm under sum_k c_k = 1 and sum_k c_k e_k = 0.

    One residual per step makes the Pulay matrix e_k e_l rank one, so from three
    entries on its bordered system is singular. The least-norm weights are
    c_k = a + b e_k, which make ω_next the least-squares line λ = α + β e over
    the history, taken at e = 0: the secant step for two entries, λ for one."""
    e = np.asarray(hist_err, float)
    lam = np.asarray(hist_omega, float) + e
    de = e - e.mean()
    var = float(de @ de)                   # sum_k (e_k - ē)²
    if var == 0.0:                         # one entry, or residuals that stay put
        return float(lam[-1])
    beta = float(de @ (lam - lam.mean())) / var
    return float(lam.mean() - beta * e.mean())


def _levels(e, tol=EE_FOLD_DEGENERATE):
    """(start, stop) runs of ascending values e, shape (m,), whose spread, max minus
    min, is at most tol: the degenerate levels, a lone value being a level of one."""
    runs, start = [], 0
    for k in range(1, len(e) + 1):
        if k == len(e) or e[k] - e[start] > tol:
            runs.append((start, k))
            start = k
    return runs


def _doubles_dot(pieces, Ya, Yb):
    """sum_K Ya_K Yb_K over SB doubles, in the metric of the full eigenvector."""
    if pieces.get('operator') is not None:
        # images of an operator's pieces are kept as (u, omega), never formed
        return float(pieces['operator'].doubles_dot(Ya[0], Ya[1], Yb[0], Yb[1]))
    dnorm2 = pieces.get('dnorm2')
    if dnorm2 is not None:
        # polarisation: <a, b> = (|a + b|² - |a - b|²) / 4
        return 0.25 * (float(dnorm2(Ya + Yb)) - float(dnorm2(Ya - Yb)))
    no, nv = pieces['no'], pieces['nv']
    # sum_K Ya_K Yb_K on the flat adc2 layout
    return float(doubles_sb_to_flat(Ya, no, nv) @ doubles_sb_to_flat(Yb, no, nv))


def _doubles_image(pieces, u, omega, embed):
    """Ỹ_K = sum_jb V_K,jb u_jb / (ω - D_K) of a channel vector u, SB doubles."""
    if pieces.get('operator') is not None:
        # the image itself is doubles-sized: keep (u, omega), from which
        # the operator rebuilds the overlap of two images tile by tile
        return (np.asarray(u, float).ravel(), float(omega))
    no, nv, be = pieces['no'], pieces['nv'], pieces['be']
    y1 = singles_flat_to_sb(embed(u), no, nv)
    return be.divide(pieces['V'](y1), omega - pieces['D'])


def _duplicates(omega, y, t1, Yt, dot, tol_omega):
    """Pairs (r, s), r < s, of roots that landed on one root: |ω_r - ω_s| below
    2 tol_omega, tol_omega the caller's half-window (two copies of a root
    converged to tol_omega differ by up to 2 tol_omega), and a
    full-vector overlap

        |x_r · x_s| = sqrt(T1_r T1_s) |y_r · y_s + Ỹ_r · Ỹ_s|

    above EE_FOLD_DUPLICATE; it vanishes for distinct roots at any T1, where the singles
    overlap alone need not. omega, t1: shape (nout,); y: shape (n, nout), unit
    singles in the channel basis; Yt: the roots' Ỹ (_doubles_image), indexed by
    root, read only for roots within that window of another;
    dot: the doubles inner product (_doubles_dot)."""
    out = []
    for s in range(len(omega)):
        for r in range(s):
            if abs(omega[s] - omega[r]) >= 2.0 * tol_omega:
                continue
            ov = np.sqrt(t1[r] * t1[s]) * abs(float(y[:, r] @ y[:, s])
                                              + dot(Yt[r], Yt[s]))
            if ov > EE_FOLD_DUPLICATE:
                out.append((r, s))
    return out


def _duplicate_drop(r, s, converged):
    """Of two copies r < s of one root, the one to mark unconverged: r when s alone
    converged, so a converged copy is kept, else s (converged: shape (nout,))."""
    return r if converged[s] and not converged[r] else s


def _eig_at(pieces, omega, spin, ref, dense, tol_residual, label):
    """(λ, y, T1, embed, conv) of A_eff(ω): the eigenpair of maximal overlap with
    ref (n,), by eigh below dense_limit, else by Davidson; conv whether the
    eigensolve reached tol_residual (eigh: True)."""
    matvec, dmatvec, diag_s, embed, restrict = folded_operator(pieces, omega, spin)
    n = diag_s.size
    if dense:
        # sum_q A_pq v_qm = w_m v_pm, A built from n matvecs
        A = dense_effective(matvec, n)
        w, v = np.linalg.eigh(A)
        k = int(np.argmax(np.abs(ref @ v)))
        # a degenerate eigenspace has no preferred basis: follow ref's
        # projection onto it, y_p = sum_m v_pm sum_q v_qm ref_q over the m
        # with w_m = w_k, so partners seeded orthogonal stay orthogonal
        cl = np.abs(w - w[k]) < EE_FOLD_DEGENERATE
        lam, y, conv = float(w[k]), v[:, cl] @ (v[:, cl].T @ ref), True
    else:
        # sum_q A_pq x_q = λ x_p by Davidson on the matvec, A never built;
        # overlap_pick ranks Ritz vectors by |<ref|x>|; past the followed
        # root that ranking is noise and never converges, so follow one
        e, X, conv = _solve(matvec, diag_s, report=False, nroots=1, x0=ref,
                            pick=overlap_pick(ref),
                            tol_residual=tol_residual, label=label)
        lam, y, conv = float(e[0]), np.asarray(X[:, 0], float), bool(np.all(conv))
    y = y / np.linalg.norm(y)
    ov = abs(float(ref @ y))
    if ov < 0.5:
        _flag('root_crossing', f'{label}: root crossing, overlap with the previous '
              f'vector {ov:.3f} at omega = {omega:.6f} Ha; the picked vector is kept',
              stacklevel=3)
    t1 = 1.0 / (1.0 + dmatvec(y))
    return lam, y, t1, embed, conv


def fold_step(pieces, omega0, spin, x, static=None):
    """The first-order dynamical step of Monino and Loos (eqs 40 to 43),

        ω = ω0 + ζ (x·A_eff(ω0)·x − x·A_static·x),
        ζ = 1 / (1 − x·(dA_eff/dω)(ω0)·x)
          = 1 / (1 + sum_K (sum_jb V_K,jb x_jb)² / (D_K − ω0)²),

    QuAcK's dynamical-TDA correction (ζ is _eig_at's T1 at (ω0, x)); for x a unit
    eigenvector of A_static and static = ω0 it is the Newton step of λ(ω) = ω with
    the vector held at x. x enters as given, so a unit TDA eigenvector gives the TDA
    step and QuAcK's Casida X in the metric X·X − Y·Y = 1 the ABBA step (QuAcK's
    first-order formula, not a Newton step), its factor X·X = 1 + Y·Y the caller's
    to report; on a signed level ζ is not confined to (0, 1]: each term of the sum
    over K carries the sign of its doubles copy, as T1 does.

    Parameters
    ----------
    pieces : dict
        folded_operator's pieces, any level.
    omega0 : float
        Start frequency in Hartree, below min_K D_K.
    spin : {'singlet', 'triplet', None}
        The channel x lives in.
    x : ndarray, shape (n,)
        Start vector x_jb in the channel basis (folded_operator's), n = 2 no nv or
        the channel's size; not normalised here.
    static : float or None
        x·A_static·x in Hartree; None means ω0, x a unit eigenvector of A_static
        with eigenvalue ω0.

    Returns
    -------
    omega : float
        ω, Hartree.
    zeta : float
        ζ, dimensionless.
    delta : float
        x·A_eff(ω0)·x − static, Hartree, so that omega = omega0 + zeta delta.

    Raises
    ------
    ValueError
        omega0 at or above min_K D_K, or x of another length than n.

    Warns
    -----
    RuntimeWarning
        1 − x·(dA_eff/dω)(ω0)·x ≤ 0, possible on a signed level: ζ is infinite
        (at exactly 0) or negative and the step points away from the root.

    Notes
    -----
    A_eff(ω) of the module docstring; A_static_ia,jb the matrix x was solved from:
        δ = sum_ia,jb x_ia (A_eff(ω0)_ia,jb − A_static_ia,jb) x_jb ,
        ζ = 1 / (1 + sum_K (sum_jb V_K,jb x_jb)² / (D_K − ω0)²) .
    """
    d_min = _d_min(pieces)
    if omega0 >= d_min:
        msg = (f'omega0 = {omega0:.6f} Ha at or above min D = {d_min:.6f} Ha; the '
               'step needs omega0 below the doubles')
        raise ValueError(msg)
    matvec, dmatvec, diag_s, embed, restrict = folded_operator(pieces, omega0, spin)
    x = _check_vector(x, diag_s.size)
    if static is None:
        static = omega0
    # δ = sum_ia,jb x_ia A_eff(ω0)_ia,jb x_jb − x·A_static·x
    delta = float(x @ matvec(x)) - static
    # the scalar dmatvec is -x·(dA_eff/dω)·x, the negative of x @ dmatvec(x, True)
    g = 1.0 + dmatvec(x)
    if g <= 0.0:
        warnings.warn(f'1 + dmatvec(x) = {g:.3e} <= 0 at omega0 = {omega0:.6f} Ha: '
                      'zeta is infinite or negative, the step points away from the '
                      'root', RuntimeWarning, stacklevel=2)
    zeta = np.inf if g == 0.0 else 1.0 / g
    return omega0 + zeta * delta, zeta, delta


def _subspace_pick(Y):
    """A davidson1 `pick` keeping the nroots Ritz vectors of largest projection
    |Y^T x|² onto span(Y), Y (n, g) orthonormal, sorted ascending; the score is the
    same for any basis of span(Y), unlike overlap_pick's with one vector."""
    Y = np.asarray(Y, float)

    def pick(w, v, nroots, envs):
        xs = envs['xs']
        # R_ck = sum_p Y_pc (xs_k)_p, the trial vectors on span(Y)
        R = np.array([[float(Y[:, c] @ x) for x in xs] for c in range(Y.shape[1])])
        # score_m = sum_c (sum_k R_ck v_km)², Ritz vector m projected on span(Y)
        score = np.sum((R @ v) ** 2, axis=0)
        idx = np.argsort(-score)[:nroots]
        order = idx[np.argsort(w[idx])]
        return w[order], v[:, order], order

    return pick


def _model_roots(H0, H1, om0, nroots, d_min, tol):
    """At most nroots roots of the subspace model H(ω) = H0 + (ω - om0) H1, lowest
    first; _davidson_omega passes the subspace dimension, so every branch below
    d_min is solved and the caller cuts.

    H0, H1 : ndarray, shape (m, m), symmetric: Q^T A_eff(om0) Q and Q^T A'(om0) Q
    om0 : float, the frequency the images were taken at
    d_min : float, the lowest doubles energy; a root at or above it, to tol, is
        dropped
    tol : float, a root is accepted where |λ_j(ω) - ω| < tol; a branch that does
        not reach it ends the search there, flagged 'model_branch_unsolved' (the
        count check solves what is missing by index)

    Every branch λ_j(ω) of H(ω), j the sorted index, is followed from om0. Its
    slope c_j^T H1 c_j is at most s_max, the largest eigenvalue of H1 (≤ 0 where the
    doubles carry a positive metric; small and positive on a rising branch of the
    signed fold, whose T1 exceeds 1). For s_max < 1, g(ω) = λ_j(ω) - ω falls with
    slope ≤ s_max - 1 < 0, the root is unique and lies between ω and
    ω + g(ω) / (1 - s_max) for every ω: Newton ω + g / (1 - c_j^T H1 c_j) inside
    the bracket so narrowed ([ω, ω + g] where s_max ≤ 0), bisection where a step
    leaves it (a kink where two
    branches of H(ω) cross exactly). A model with s_max ≥ 1 keeps the bracket
    [ω, ω + g] and may drop its branches. λ_j ≤ λ_j+1 at every ω, so the roots rise
    with j: the first branch whose root reaches d_min ends the search. Returns oms
    (r,) ascending, r ≤ nroots, and C (m, r), the subspace eigenvectors at the roots.
    """
    m = H0.shape[0]
    # the bracket's reach on a rising branch (0 < s_max < 1), 1/(1 - s_max): g falls
    # at least at that rate; [ω, ω + g] where the metric is positive, as before
    s_max = float(np.linalg.eigvalsh(H1).max())
    reach = 1.0 / (1.0 - s_max) if 0.0 < s_max < 1.0 else 1.0
    found = []
    for j in range(m):
        if len(found) == nroots:
            break
        om, lo, hi = om0, -np.inf, np.inf
        for _ in range(200):
            w, v = np.linalg.eigh(H0 + (om - om0) * H1)
            c = v[:, j]
            g = float(w[j]) - om
            if abs(g) < tol:
                break
            # the root lies in [ω, ω + g reach] for g > 0, in [ω + g reach, ω] for
            # g < 0
            lo, hi = (max(lo, min(om, om + g * reach)),
                      min(hi, max(om, om + g * reach)))
            nxt = om + g / (1.0 - float(c @ H1 @ c))      # Newton on λ_j(ω) - ω
            om = nxt if lo < nxt < hi else 0.5 * (lo + hi)
        if not abs(g) < tol:
            # a skipped branch would shift every later root's index (and NaN
            # compares False both ways): the roots below it are returned
            _flag('model_branch_unsolved', f'model branch {j} of {m} not solved: '
                  f'|lambda - omega| = {abs(g):.1e} >= tol {tol:.1e} after 200 '
                  'steps; the model roots below it are kept', stacklevel=2)
            break
        if om >= d_min - tol:
            # a root within tol of d_min cannot be told from one at it
            break
        found.append((om, c))
    # partners of a level, each to tol, need not come out ascending
    found.sort(key=lambda t: t[0])
    if not found:
        return np.empty(0), np.empty((m, 0))
    return np.array([t[0] for t in found]), np.column_stack([t[1] for t in found])


def _orth_append(Q, cols, drop=1e-8):
    """Q (n, m) with the columns of cols (n, c) appended, each orthonormalised
    against Q and the columns before it; a column that lies in the span to drop
    relative is skipped. Returns (Q_new (n, m + added), added)."""
    added = 0
    for g in np.reshape(cols, (Q.shape[0], -1)).T:
        # g_p - sum_j Q_pj (sum_q Q_qj g_q), twice; kept unless it lies in span Q
        r = g - Q @ (Q.T @ g)
        r -= Q @ (Q.T @ r)
        if np.linalg.norm(r) > drop * max(np.linalg.norm(g), 1e-300):
            Q = np.column_stack([Q, r / np.linalg.norm(r)])
            added += 1
    return Q, added


def _davidson_omega(pieces, spin, X0, nroots, d_min, tol_residual, tol_omega,
                    max_subspace, max_cycle, label):
    """The nroots lowest roots of λ(ω) = ω by one Davidson whose roots carry their
    own frequencies.

    The subspace Q holds the images S0 = A_eff(om0) Q and S1 = A'(om0) Q at one
    centre om0, so the model H(ω) = Q^T A_eff(om0) Q + (ω - om0) Q^T A'(om0) Q is
    exact to first order in ω - om0, and _model_roots solves it for every root at
    its own ω. The roots followed are the nroots lowest, the rest of a level they
    cut, and each of the next EE_FOLD_FOLLOW whose residual bound overlaps the nroots-th
    root's, so a level cut by nroots is followed whole while the model splits it.
    Each adds its model residual to Q through the Jacobi-Davidson correction on
    M's diagonal, and the vectors of a level (_levels) come from one eigh at its
    mean ω, orthonormal. When the median of the nroots lowest roots lies farther
    than EE_FOLD_RECENTRE from om0 the centre moves there and every image is rebuilt; Q
    collapses onto the roots' vectors, their images rotated, when it would pass
    max_subspace, so the roots and their new directions may pass it. Convergence
    is the model residual below tol_residual and the roots moving less than
    tol_omega between cycles; a root away from om0 keeps the model's second-order
    error, so the caller polishes each root exactly. An exit before convergence,
    the cycle budget spent or no new direction left, warns when a model residual
    stays at or above tol_residual. Every application of A_eff, A' and M counts
    against the traced call, which prints one line per cycle.

    X0 : ndarray, shape (n, m0), start vectors, whole levels of M's seeds
    d_min : float, the lowest doubles energy; model roots at or above it are dropped
    Returns oms (r,) ascending, X (n, r) unit vectors, conv (r,) bool and the
    cycles used: the levels that start below nroots, r < nroots when the model
    has fewer roots below d_min.
    """
    n = X0.shape[0]
    tr = _TRACE.get()

    def counted(k):
        if tr is not None:
            tr.nmv += k

    def note(text):
        if tr is not None:
            tr.say(text, label)

    m0 = folded_operator(pieces, None, spin)[0]
    # whole levels of M: residuals keep a level's symmetry, so a partner the start
    # lacks enters late or never, and a random vector would split the level
    Q, _ = _orth_append(np.empty((n, 0)), X0)
    # first centre: the lowest Ritz value of M on the start
    MQ = np.column_stack([m0(Q[:, k]) for k in range(Q.shape[1])])
    counted(Q.shape[1])
    om0 = float(np.linalg.eigvalsh(0.5 * (Q.T @ MQ + MQ.T @ Q))[0])
    S0 = S1 = np.empty((n, 0))
    oms_prev = None
    # two model roots apart by more than tol_omega are two levels, each solved at
    # its own root (the model resolves them, below); the cut keeps the count's
    # width EE_FOLD_DEGENERATE, so a partner within it comes back whole
    width = min(EE_FOLD_DEGENERATE, tol_omega)

    def below(oms, X, conv, rn, cycle, why=None):
        # the levels that start below nroots; a root followed past them is distinct
        k = max(b for a, b in _levels(oms) if a < nroots)
        # a residual met in a space that cannot grow is converged; a root that
        # only moved past tol_omega is left to the polish
        bad = np.flatnonzero(rn[:k] >= tol_residual) if why else np.empty(0, int)
        if bad.size:
            _flag('model_roots_not_converged',
                  f'{label}: {bad.size} of {k} model root(s) not converged after '
                  f'{cycle} cycle(s), {why}; largest model residual '
                  f'{rn[bad].max():.1e}; the exact polish starts from them',
                  stacklevel=5)
        return oms[:k], X[:, :k], conv[:k], cycle

    for cycle in range(1, max_cycle + 1):
        matvec, dmatvec, diag_s, _, _ = folded_operator(pieces, om0, spin)
        # images of the columns not yet imaged at this centre, both from one pass
        # of the doubles where the matvec has one (an operator's `both`)
        fresh = Q[:, S0.shape[1]:]
        if fresh.shape[1]:
            both = getattr(matvec, 'both', None)
            if both is not None:
                A0, A1 = both(fresh)
            else:
                A0 = np.column_stack([matvec(q) for q in fresh.T])
                A1 = np.column_stack([dmatvec(q, vector=True) for q in fresh.T])
            S0, S1 = np.column_stack([S0, A0]), np.column_stack([S1, A1])
            counted(2 * fresh.shape[1])
        H0, H1 = Q.T @ S0, Q.T @ S1
        H0, H1 = 0.5 * (H0 + H0.T), 0.5 * (H1 + H1.T)
        # roots to a tenth of the level width, so _levels can tell a level apart
        oms, C = _model_roots(H0, H1, om0, Q.shape[1], d_min,
                              0.1 * min(tol_omega, EE_FOLD_DEGENERATE))
        if oms.size == 0:
            note(f'cycle {cycle}: {Q.shape[1]} vectors, centre {om0:.6f}, no model '
                 'root below the lowest doubles energy')
            return oms, np.empty((n, 0)), np.zeros(0, bool), cycle
        # model residual norms |S0 c_r + (ω_r - om0) S1 c_r - ω_r Q c_r|
        rn = np.linalg.norm(S0 @ C + S1 @ (C * (oms - om0)) - (Q @ C) * oms, axis=0)
        # the nroots lowest roots, the rest of a level they cut, and each of the
        # next EE_FOLD_FOLLOW whose root may be degenerate with the cut root: distance
        # within the sum of the two residual norms, each bounding its root's error.
        # A partner that converges late is followed until it joins the level or
        # leaves the window
        c = min(nroots, oms.size) - 1
        r = c + 1
        while r < oms.size and (oms[r] - oms[r - 1] <= EE_FOLD_DEGENERATE or (
                r <= c + EE_FOLD_FOLLOW and oms[r] - oms[c] <= rn[r] + rn[c] + EE_FOLD_DEGENERATE)):
            r += 1
        oms, C = oms[:r], C[:, :r]
        for a, b in _levels(oms, width):
            if b - a > 1:
                # one orthonormal set per level: branches a..b-1 at the mean root
                w_l = oms[a:b].mean()
                C[:, a:b] = np.linalg.eigh(H0 + (w_l - om0) * H1)[1][:, a:b]
        X = Q @ C
        # model residual (H(ω_r) - ω_r) x_r = S0 c_r + (ω_r - om0) S1 c_r - ω_r x_r
        R = S0 @ C + S1 @ (C * (oms - om0)) - X * oms
        rn = np.linalg.norm(R, axis=0)
        moved = (np.full(oms.size, np.inf) if oms_prev is None
                 or oms_prev.size != oms.size else np.abs(oms - oms_prev))
        conv = (rn < tol_residual) & (moved < tol_omega)
        note(f'cycle {cycle}: {Q.shape[1]} vectors, centre {om0:.6f}, roots '
             + ' '.join(f'{o:.8f}' for o in oms)
             + ', |r| ' + ' '.join(f'{r:.1e}' for r in rn))
        oms_prev = oms
        if conv.all():
            return below(oms, X, conv, rn, cycle)
        # M's diagonal at each root's own ω, its component along the root removed
        # (the tree's Davidson correction, which keeps a converging root moving)
        precond = jacobi_davidson_precond(diag_s)
        new = [precond(R[:, r], oms[r], X[:, r]) for r in np.flatnonzero(~conv)]
        if Q.shape[1] + len(new) > max_subspace:
            # collapse onto the roots' vectors, Q_c = Q G in the old span; their
            # images at this centre are the stored ones rotated, A Q_c = (A Q) G
            Qc, _ = _orth_append(np.empty((n, 0)), X)
            G = Q.T @ Qc
            Q, S0, S1 = Qc, S0 @ G, S1 @ G
        Q, added = _orth_append(Q, np.column_stack(new))
        # the nroots lowest set the centre: a root followed past them, a collapse's
        # leftover among them, would swing it and rebuild every image for nothing
        centre = float(np.median(oms[:nroots]))
        if abs(centre - om0) > EE_FOLD_RECENTRE:
            # the roots moved away: a new centre, every image rebuilt
            om0, S0, S1 = centre, np.empty((n, 0)), np.empty((n, 0))
        elif added == 0:
            return below(oms, X, conv, rn, cycle, 'no new direction left')
    return below(oms, X, conv, rn, max_cycle, 'its cycle budget spent')


def _eig_level(pieces, omega, spin, Y, dense, tol_residual, label):
    """The g eigenpairs of A_eff(ω) of largest projection onto span(Y), Y (n, g)
    orthonormal. Returns λ (g,), Z (n, g) the eigenvectors, ZR (n, g) = Z rotated
    onto Y by the orthogonal Procrustes R, T1 (g,) of the columns of ZR, and
    whether the eigensolve reached tol_residual (eigh: True)."""
    matvec, dmatvec, diag_s, _, _ = folded_operator(pieces, omega, spin)
    n, g = Y.shape
    if dense:
        # sum_q A_pq v_qm = w_m v_pm, A built from n matvecs
        w, v = np.linalg.eigh(dense_effective(matvec, n))
        score = np.sum((Y.T @ v) ** 2, axis=0)    # sum_c (sum_p Y_pc v_pm)²
        k = np.sort(np.argsort(-score)[:g])
        lam, Z, conv = w[k], v[:, k], True
    else:
        # sum_q A_pq x_qm = λ_m x_pm for the g Ritz vectors of largest projection
        lam, Z, conv = _solve(matvec, diag_s, report=False, nroots=g, x0=Y,
                              pick=_subspace_pick(Y),
                              tol_residual=tol_residual, label=label)
        lam, Z, conv = np.asarray(lam, float), np.asarray(Z, float), bool(np.all(conv))
    # sum_p Z_pk Y_pc = sum_j U_kj s_j Wt_jc; the orthogonal R_kc = sum_j U_kj Wt_jc
    # minimises sum_pc (sum_k Z_pk R_kc - Y_pc)², and ZR_pc = sum_k Z_pk R_kc
    U, s, Wt = np.linalg.svd(Z.T @ Y)
    if s.min() < 0.5:
        # the per-root path's crossing test, for a subspace: the worst-kept
        # direction of span(Y) overlaps the new span by s_min
        _flag('level_crossing', f'{label}: level crossing, smallest overlap of the '
              f'level with its previous span {s.min():.3f} at omega = {omega:.6f} '
              'Ha; the picked vectors are kept', stacklevel=3)
    ZR = Z @ (U @ Wt)
    t1 = np.array([1.0 / (1.0 + dmatvec(ZR[:, j])) for j in range(g)])
    return lam, Z, ZR, t1, conv


def _iterate(step, om, tol_omega, t_min, max_newton, max_fixed, label, verbose):
    """λ(ω) = ω for one root or one level: step(ω, tight) -> (λ, T1, state,
    exact), exact when the eigensolve ran to tol_residual and reached it, which
    tight asks for; Newton ω + (λ - ω) T1 while T1 >= t_min, else the DIIS fixed
    point. A loose step inside tol_omega is followed by one tight step from its
    update, which is the one that may converge; a tight step whose eigensolve
    did not reach tol_residual ends the root unconverged. Returns (λ, T1, state, steps, loop,
    converged, |λ - ω|) of the last step."""
    mode, hist_o, hist_e, k, tight = 'newton', [], [], 0, False
    while True:
        lam, t1, state, exact = step(om, tight)
        err = lam - om
        k += 1
        if verbose:
            _say(label, f'step {k} ({mode}): omega = {om:.8f} '
                        f'lambda = {lam:.8f} T1 = {t1:.4f}')
        if abs(err) < tol_omega and exact:
            return lam, t1, state, k, mode, True, abs(err)
        if tight and not exact:
            return lam, t1, state, k, mode, False, abs(err)
        # within tol_omega on a loose eigensolve: one tight step, off the budget
        tight = abs(err) < tol_omega
        if mode == 'newton' and t1 < t_min:
            mode, hist_o, hist_e = 'fixed', [], []
        if mode == 'newton':
            if k >= max_newton and not tight:
                return lam, t1, state, k, mode, False, abs(err)
            om = om + err * t1                         # Newton on λ(ω) - ω
        else:
            hist_o.append(om)
            hist_e.append(err)
            hist_o, hist_e = hist_o[-6:], hist_e[-6:]
            if k >= max_newton + max_fixed and not tight:
                return lam, t1, state, k, mode, False, abs(err)
            om = _diis_step(hist_o, hist_e)


def _inner_tol(err, tol_residual):
    """The residual of a Newton step's eigensolve: EE_FOLD_INNER_RATIO times the
    previous step's |λ - ω| (err; None before the first), at most EE_FOLD_INNER_CAP,
    never below tol_residual. The Ritz value's error goes as |r|²/gap, so
    this keeps it well under the Newton step's own error while ω is far from
    the root; within a factor 1/EE_FOLD_INNER_RATIO of tol_residual the loose solve
    saves too little to pay for the tight step that must follow it, and gives
    way to tol_residual."""
    tol = EE_FOLD_INNER_CAP if err is None else min(EE_FOLD_INNER_CAP, EE_FOLD_INNER_RATIO * err)
    return tol if tol * EE_FOLD_INNER_RATIO > tol_residual else tol_residual


def _root_step(pieces, spin, y, dense, tol_residual, label, close=False):
    """step(ω, tight) for one root, following the previous vector, its
    eigensolve to _inner_tol, or to tol_residual when tight (eigh: exact); close
    (a start already near the root, as the root-wise Davidson hands over) takes
    tol_residual from the first step."""
    st = {'ref': y, 'err': 0.0 if close else None}

    def step(om, tight):
        tol = tol_residual if tight else _inner_tol(st['err'], tol_residual)
        lam, yk, t1, _, conv = _eig_at(pieces, om, spin, st['ref'], dense, tol, label)
        st['ref'], st['err'] = yk, abs(lam - om)
        return lam, t1, yk, dense or (tol <= tol_residual and conv)

    return step


def _level_step(pieces, spin, Y, dense, tol_residual, label, close=False):
    """step(ω, tight) for a level: the mean eigenvalue and the mean T1 of its
    partners, its eigensolve and close as _root_step's."""
    st = {'ref': Y, 'err': 0.0 if close else None}

    def step(om, tight):
        tol = tol_residual if tight else _inner_tol(st['err'], tol_residual)
        lam, Z, ZR, t1, conv = _eig_level(pieces, om, spin, st['ref'], dense, tol,
                                          label)
        st['ref'], st['err'] = ZR, abs(float(lam.mean()) - om)
        return (float(lam.mean()), float(t1.mean()), (lam, Z, ZR, t1),
                dense or (tol <= tol_residual and conv))

    return step


def _seed_levels(pieces, spin, m0, diag_s, n, nroots, dense, tol_residual, label,
                 note=None, at_fold=True):
    """Seeds, lowest first, e (ns,) and X (n, ns), and the levels among them that
    start below nroots, a level cut by nroots whole.

    Dense branch: the eigenpairs of M. Davidson branch with at_fold: the eigenpairs
    of A_eff(ω*), whose order below min_K D_K is the order of the roots (the
    count's argument in solve_folded), where M's need not be: M's second-order
    singles block and the folded doubles shift its states by different
    amounts. ω* is the median of M's nroots lowest, solved to EE_FOLD_M_SEED_RESIDUAL,
    lowered by the doubles shift of M's lowest, (e_0 - λ_0(e_0)) T1; A_eff(ω*)
    is solved to EE_FOLD_AEFF_SEED_RESIDUAL, re-solved to EE_FOLD_SEED_RESIDUAL when two
    seeds lie within EE_FOLD_SEED_SPLIT, so that the levels (spread EE_FOLD_DEGENERATE) are
    told apart, and widened until the last level that starts below nroots ends
    before the last seed; e is λ_j(ω*), the first ω of each root's Newton.
    Without at_fold, for a solver whose subspace carries the fold itself: the
    eigenpairs of M to EE_FOLD_SEED_RESIDUAL, widened the same way. With note the seeds
    are a start only: seeds left unconverged go to note as one line, not to
    solve_symmetric's warning."""
    if dense:
        # sum_q M_pq v_qr = w_r v_pr, M built from n matvecs
        e, X = np.linalg.eigh(dense_effective(m0, n))
        return e, X, [(a, b) for a, b in _levels(e) if a < nroots]

    def solved(mv, diag, ns, tol, tag, cols=None):
        # sum_q A_pq x_qr = e_r x_pr, the ns lowest by Davidson
        x0 = {} if cols is None else {'x0': _guess(cols, diag, ns + 4)}
        e, X, conv = _solve(mv, diag, nroots=ns, tol_residual=tol, label=label + tag,
                            warn_unconverged=note is None, **x0)
        if note is not None and not np.all(conv):
            note(f'{tag.strip()}: {int(np.count_nonzero(~np.asarray(conv, bool)))} of '
                 f'{ns} left unconverged, a start only; the model roots carry their '
                 'own residuals')
        return np.asarray(e, float), np.asarray(X, float)

    if not at_fold:
        extra = 2
        while True:
            ns = min(nroots + extra, n)
            e, X = solved(m0, diag_s, ns, min(tol_residual, EE_FOLD_SEED_RESIDUAL), ' seeds')
            runs = [(a, b) for a, b in _levels(e) if a < nroots]
            if runs[-1][1] < ns or ns == n:
                return e, X, runs
            extra *= 2
    ns = min(nroots + 2, n)
    # the ns lowest of M, loosely: they only place ω*
    e_m, X_m = solved(m0, diag_s, ns, max(tol_residual, EE_FOLD_M_SEED_RESIDUAL),
                      ' seeds of M')
    # the doubles shift of the lowest: one Newton step from e_0
    lam0, _, t10, _, _ = _eig_at(pieces, float(e_m[0]), spin, X_m[:, 0], dense,
                                 max(tol_residual, EE_FOLD_M_SEED_RESIDUAL), label)
    w_star = float(np.median(e_m[:nroots])) - (float(e_m[0]) - lam0) * t10
    if w_star >= _d_min(pieces):
        w_star = float(e_m[0]) + (lam0 - float(e_m[0])) * t10
    matvec, _, diag_w, _, _ = folded_operator(pieces, w_star, spin)
    tol = max(tol_residual, EE_FOLD_AEFF_SEED_RESIDUAL)
    cols = X_m
    while True:
        # sum_q A_pq(ω*) x_qr = λ_r x_pr, the ns lowest
        e, X = solved(matvec, diag_w, ns, tol, ' seeds', cols)
        if tol > EE_FOLD_SEED_RESIDUAL and np.any(np.diff(e) < EE_FOLD_SEED_SPLIT):
            tol, cols = min(tol_residual, EE_FOLD_SEED_RESIDUAL), X
            continue
        runs = [(a, b) for a, b in _levels(e) if a < nroots]
        if runs[-1][1] < ns or ns == n:
            return e, X, runs
        cols, ns = X, min(2 * ns, n)


def _guess(cols, diag_s, width):
    """An orthonormal Davidson start, shape (n, m ≤ width): the columns cols (n, c)
    first, then one fixed random vector, which has a component in every block the
    others miss, then the unit vectors on the lowest entries of diag_s; a vector
    in the span of those before it is skipped and the next seed takes its place."""
    n = diag_s.size
    width = min(width, n)
    rng = np.random.default_rng(0)
    cand = (list(np.reshape(cols, (n, -1)).T[:width - 1]) + [rng.standard_normal(n)]
            + diagonal_seeds(diag_s, min(n, 2 * width)))
    return extend_orthonormal(np.empty((n, 0)), cand, rtol=EE_FOLD_SPAN, limit=width)


def _lowest_beside(matvec, diag_s, V, w0, top, tol_residual, label, extra=None,
                   walk=True):
    """The lowest eigenpair (μ, z (n,)) of A_eff off the span of V (n, m), its
    columns orthonormal near-eigenvectors with eigenvalues ≥ w0: Davidson on
    A' = A_eff + σ V V^T, σ = top - w0 + 1 Ha, which lifts them 1 Ha above top,
    to residual max(tol_residual, EE_FOLD_CHECK_RESIDUAL): the Ritz value bounds
    μ from above, so a value at or below top is a branch there at any residual.
    μ > top says A_eff has no eigenvalue at or below top off span V. Two
    searches, off span V: from the columns of extra (n, e) (the caller's best
    guesses of the next branches; none by default), a random vector and the unit
    vectors on the EE_FOLD_CHECK_SEEDS lowest entries of the lifted diagonal,
    with the Jacobi-Davidson correction; then, if that finds μ above top, from
    the random vector alone with the shifted diagonal correction, which walks
    down M's diagonal (not with walk False). The two searches are the check of
    each other: neither runs the eigensolver's own search off its converged
    vector. Returns (μ, z, walked), walked True when the walk ran and found μ
    at or below top, which the seeded search had not."""
    n = diag_s.size
    sigma = top - w0 + 1.0

    def lifted(u):
        # sum_q A'_pq u_q = sum_q A_pq u_q + σ sum_j V_pj (sum_q V_qj u_q)
        return matvec(u) + sigma * (V @ (V.T @ u))

    diag = diag_s + sigma * np.sum(V ** 2, axis=1)

    def walker(res, e, u):
        # res_p / (d_p - e + shift): the Jacobi-Davidson projection amplifies the
        # configurations whose diagonal of M sits at e and walks down M's diagonal
        # past a state that A_eff pulls far below it; without the shift the
        # correction equals u where A_eff is diagonal, and the solve stalls
        d = diag - e + EE_FOLD_CHECK_SHIFT
        return np.asarray(res) / np.where(np.abs(d) < 1e-8, 1e-8, d)

    # a new vector per span: in a degenerate level the previous vector's whole
    # component went to the partner it found, which V now holds
    r = np.random.default_rng(V.shape[1]).standard_normal(n)
    first = [] if extra is None else list(np.reshape(extra, (n, -1)).T)
    # the guesses and the low configurations carry a missed low state directly,
    # which the random vector holds at weight ~ n^(-1/2) only and can converge
    # past, and the projected correction converges them fast; the random vector
    # alone walks down M's diagonal to a state A_eff pulls far below its
    # configurations, which the low seeds never reach
    searches = [(first + [r] + diagonal_seeds(diag, EE_FOLD_CHECK_SEEDS),
                 jacobi_davidson_precond(diag))]
    if walk:
        searches.append(([r], walker))
    for i, (cand, precond) in enumerate(searches):
        # sum_q A'_pq z_q = μ z_p, the lowest, by Davidson from the start
        mu, z, _ = _solve(lifted, diag, nroots=1,
                          x0=extend_orthonormal(V, cand, rtol=EE_FOLD_SPAN),
                          precond=precond,
                          tol_residual=max(tol_residual, EE_FOLD_CHECK_RESIDUAL),
                          label=label + ' check', complete_lowest=False)
        if float(mu[0]) <= top:
            break
    return float(mu[0]), np.asarray(z, float)[:, 0], i == 1 and float(mu[0]) <= top


def _lowest_at(pieces, omega, spin, k, dense, tol_residual, label, cols, tol=None,
               check=False):
    """The k lowest eigenpairs of A_eff(ω), λ (m,) ascending and X (n, m),
    dmatvec at ω, and conv (m,), whether each reached tol_residual; with tol also every one with λ_j ≤ ω + tol (m ≥ k). Davidson
    starts from cols (n, c), vectors expected near that span, padded by _guess;
    with tol it widens from its own Ritz vectors until the highest returned lies
    above ω + tol, and with check a search off their span (_lowest_beside) then
    looks for an eigenvalue at or below ω + tol the start hid, which joins the
    next start."""
    matvec, dmatvec, diag_s, _, _ = folded_operator(pieces, omega, spin)
    n = diag_s.size
    k = min(k, n)
    if dense:
        # sum_q A_pq v_qm = w_m v_pm, A built from n matvecs
        w, v = np.linalg.eigh(dense_effective(matvec, n))
        conv = np.ones(w.size, bool)
    else:
        while True:
            # sum_q A_pq x_qm = w_m x_pm, the k lowest by Davidson
            w, v, conv = _solve(matvec, diag_s, nroots=k,
                             x0=_guess(cols, diag_s, 2 * k + 4),
                             tol_residual=tol_residual,
                             label=label + ' count')
            w, v = np.asarray(w, float), np.asarray(v, float)
            conv = np.asarray(conv, bool)
            if tol is None or k == n:
                break
            if w[-1] <= omega + tol:
                cols, k = v, min(2 * k, n)
                continue
            if not check:
                break
            # a start whose vectors are exact eigenvectors converges at once
            # and can hide a branch below ω + tol: look for one off span v
            mu, z, _ = _lowest_beside(matvec, diag_s, v, float(w[0]), omega + tol,
                                      tol_residual, label)
            if mu > omega + tol:
                break
            cols, k = np.column_stack([v, z]), k + 1
    m = k if tol is None else max(k, int(np.count_nonzero(w <= omega + tol)))
    return w[:m], v[:, :m], dmatvec, conv[:m]


def _index_solve(pieces, spin, a, b, om, lo, hi, X, dense, tol_residual, tol_omega,
                 max_steps, label, verbose):
    """The root of the branches a..b-1 of A_eff, counted from the lowest (one
    branch, or a degenerate group solved at one ω): λ̄(ω) = ω, λ̄ the mean of
    λ_j(ω) over the group. Below min_K D_K λ̄(ω) - ω falls strictly, so the root
    is unique and stays inside [lo, hi]; Newton ω + (λ̄ - ω) T̄1 from om,
    bisection when a step leaves the bracket, a stop (unconverged) once the bracket
    is narrower than tol_omega, where the eigensolver's precision limits |λ̄ - ω|.
    X (n, c): the cut's eigenvectors, the first Davidson start and part of every
    later one, beside the previous step's. Returns λ_j (g,), Z (n, g), T1 (g,),
    steps, converged and |λ̄ - ω| of the last step; converged also needs the
    last step's eigensolve to have reached tol_residual."""
    k, X_c = 0, X
    while True:
        # a branch the Newton point moved out of the b lowest is found again from
        # the cut's vectors, where it was low
        lam, X, dmv, inner = _lowest_at(pieces, om, spin, b, dense, tol_residual,
                                        label, np.column_stack([X, X_c]) if k else X)
        lam, Z, inner = lam[a:b], X[:, a:b], bool(np.all(inner[a:b]))
        # T1_j = 1 / (1 + sum_K Y_Kj²), Y the doubles image of the unit y_j
        t1 = np.array([1.0 / (1.0 + dmv(Z[:, j])) for j in range(b - a)])
        err = float(lam.mean()) - om
        k += 1
        if verbose:
            _say(label, f'branch {a} step {k} (index): omega = {om:.8f} '
                        f'lambda = {lam.mean():.8f} T1 = {t1.mean():.4f}')
        if abs(err) < tol_omega or k >= max_steps:
            return lam, Z, t1, k, abs(err) < tol_omega and inner, abs(err)
        lo, hi = (om, hi) if err > 0 else (lo, om)
        if hi - lo < tol_omega:
            return lam, Z, t1, k, False, abs(err)
        nxt = om + err * float(t1.mean())          # Newton on λ̄(ω) - ω
        om = nxt if lo < nxt < hi else 0.5 * (lo + hi)


def _node_images(pieces, spin):
    """images(U, nodes) -> (M U, F), U (n, m), F (p, n, m) with
    F[q] = A_eff(nodes[q]) U - M U: the operator's own, where it has one,
    else from folded_operator at each frequency."""
    op = pieces.get('operator')
    if op is not None:
        return op.fold_images
    m0 = folded_operator(pieces, None, spin)[0]

    def images(U, nodes):
        MU = _matmat(m0, U)
        F = np.empty((len(nodes),) + MU.shape)
        for q, w in enumerate(nodes):
            F[q] = _matmat(folded_operator(pieces, float(w), spin)[0], U) - MU
        return MU, F

    return images


def _chebyshev_nodes(lo, hi, p):
    """The p Chebyshev points of [lo, hi]."""
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos(
        (2 * np.arange(p) + 1) * np.pi / (2 * p))


def _node_count(lo, hi, d_min, tol_omega, fold):
    """Nodes on [lo, hi] for which the interpolated fold, of size up to fold
    (Hartree), is within EE_FOLD_BLOCK_NODE_TARGET tol_omega: relative error
    2 (h/2)^p / (d - h)^p for every pole at or above d_min (constants.py)."""
    h, d = 0.5 * (hi - lo), d_min - 0.5 * (lo + hi)
    p = 2
    while (p < EE_FOLD_BLOCK_MAX_NODES and 2.0 * (h / (2.0 * (d - h))) ** p
           * fold > EE_FOLD_BLOCK_NODE_TARGET * tol_omega):
        p += 1
    return p


def _lagrange(nodes, w):
    """(l, dl): the Lagrange basis polynomials on nodes at w, and dl/dw."""
    p = nodes.size
    l, dl = np.empty(p), np.empty(p)
    for j in range(p):
        x = np.delete(nodes, j)
        den = np.prod(nodes[j] - x)
        f = w - x
        l[j] = np.prod(f) / den
        # d/dw prod_k (w - x_k) = sum_i prod_{k != i} (w - x_k)
        dl[j] = sum(np.prod(np.delete(f, i)) for i in range(p - 1)) / den
    return l, dl


def _model_root(Mk, Fk, nodes, r, w0, lo, hi):
    """The root λ_r(ω) = ω of the subspace model, λ_r the r-th eigenvalue of
    Mk + sum_q l_q(ω) Fk_q: Newton from w0, bisection once a bracket inside
    [lo, hi] is known and a step leaves it. Returns ω, the Ritz coefficients
    c (k,), the weights l (p,) at ω."""
    a, b, w = lo, hi, w0
    for _ in range(EE_FOLD_MODEL_ROOT_MAX_ITER):
        l, dl = _lagrange(nodes, w)
        e, v = np.linalg.eigh(Mk + np.tensordot(l, Fk, 1))
        c = v[:, r]
        g = e[r] - w
        # dg/dω = c (sum_q dl_q Fk_q) c - 1 < 0 below min D
        dg = float(c @ np.tensordot(dl, Fk, 1) @ c) - 1.0
        if g > 0:
            a = max(a, w)
        else:
            b = min(b, w)
        nxt = w - g / dg
        if not a < nxt < b:
            nxt = 0.5 * (a + b)
        if abs(nxt - w) <= EE_FOLD_MODEL_ROOT_STEP * max(1.0, abs(w)):
            break
        w = nxt
    return w, c, l


def _block_roots(pieces, spin, X0, nroots, k, lo, hi, fold, tol_residual, tol_omega,
                 label, verbose):
    """The nroots lowest folded roots by one block Davidson from the columns of
    X0, ω_r and y_r (n, k) for the k lowest branches (nroots of them asked, the
    rest carried as Ritz pairs that add no corrections); fold bounds
    |y A_fold y| for the node count.

    Every trial vector v enters with M v and F(ω_q) v at the Chebyshev nodes
    ω_q of [lo, hi] (_node_count of them), so the subspace model
    A(ω) = V^T M V + sum_q l_q(ω) V^T F_q V holds every root at its own ω;
    root r is λ_r(ω) = ω of the model, its residual
    (M + sum_q l_q(ω_r) F_q) y_r - ω_r y_r, its correction the Jacobi-Davidson
    one on diag(M) + y_r F(ω_r) y_r, plus, where the operator models the fold's
    diagonal (fold_diagonal), that model's spread over the configurations at
    ω_r (its y_r average taken off, so the root's own fold sets the level): the
    configurations the doubles pull furthest down are corrected where the fold
    puts them. Near-degenerate roots share the subspace,
    so no root follows a vector of its partner's. An asked root that leaves
    [lo, hi] widens the window to it (EE_FOLD_BLOCK_MARGIN beyond), and a
    root whose fold y_r F y_r needs more nodes than the window has raises
    their count; either restarts from the k Ritz vectors, at most
    EE_FOLD_BLOCK_MAX_MOVES times; a window reaching min_K D_K stops there. Stops when the nroots
    lowest have residual below tol_residual and ω moved less than tol_omega.
    Returns ω (k,), Y (n, k), the iterations and ritz(ω, m), the m lowest
    eigenvectors of the subspace model at ω."""
    _, _, diag_s, _, _ = folded_operator(pieces, None, spin)
    images = _node_images(pieces, spin)
    d_min = _d_min(pieces)
    fold_diag = _fold_model(pieces)
    V, om, moves, moved = X0, None, 0, True
    for it in range(1, EE_FOLD_BLOCK_MAX_ITER + 1):
        if moved:
            nodes = _chebyshev_nodes(lo, hi, _node_count(lo, hi, d_min, tol_omega,
                                                         fold))
            h = 0.5 * (hi - lo)
            V = np.linalg.qr(V)[0]
            MV, FV = images(V, nodes)
            _count(V.shape[1] * (1 + nodes.size))
        moved = False
        Mk, Fk = _project(V, MV, FV)
        if om is None:
            l0, _ = _lagrange(nodes, 0.5 * (lo + hi))
            om = np.linalg.eigvalsh(Mk + np.tensordot(l0, Fk, 1))[:k]
        om, C, res, folds, conv, new = _block_model_roots(
            V, MV, FV, Mk, Fk, nodes, om, k, nroots, lo - EE_FOLD_BLOCK_BRACKET * h,
            hi + EE_FOLD_BLOCK_BRACKET * h, diag_s, tol_residual, tol_omega, fold_diag)
        # the subspace C belongs to: a move or new corrections replace V below
        Vc, MVc, FVc, nodes_c = V, MV, FV, nodes
        if verbose:
            _say(label, f'block {it}: {V.shape[1]} vectors, {nodes.size} nodes, '
                        f'max residual {res[:nroots].max():.1e}')
        if conv[:nroots].all():
            break
        bound = EE_FOLD_BLOCK_FOLD_BOUND * float(np.abs(folds).max())
        window = _block_window(om[:nroots], bound, lo, hi, nodes.size, d_min,
                               tol_omega) if moves < EE_FOLD_BLOCK_MAX_MOVES else None
        if window is not None:
            # move the nodes to the roots and restart from the k Ritz vectors
            lo, hi = window
            if hi >= d_min:
                break
            fold = max(fold, bound)
            V, moved, moves = V @ np.column_stack(C), True, moves + 1
            continue
        grown = _block_extend(V, MV, FV, new, images, nodes)
        if grown is None:
            break
        V, MV, FV = grown
    Y = Vc @ np.column_stack(C)

    def ritz(w, m):
        # the m lowest eigenvectors of the model at w, (n, m)
        l, _ = _lagrange(nodes_c, w)
        A = Vc.T @ (MVc + np.tensordot(l, FVc, 1))
        return Vc @ np.linalg.eigh(0.5 * (A + A.T))[1][:, :m]

    return om, Y, it, ritz


def _project(V, MV, FV):
    """(V^T M V, V^T F_q V) from the stored images, symmetrised against rounding."""
    Mk = V.T @ MV
    Mk = 0.5 * (Mk + Mk.T)
    Fk = np.einsum('pk,qpl->qkl', V, FV)
    Fk = 0.5 * (Fk + Fk.transpose(0, 2, 1))
    return Mk, Fk


def _block_model_roots(V, MV, FV, Mk, Fk, nodes, om_prev, k, nroots, lo, hi, diag_s,
                       tol_residual, tol_omega, fold_diag=None):
    """(ω, C, |r|, folds, converged, corrections) of the k lowest roots of the
    subspace model, each sought in [lo, hi] from om_prev; the Jacobi-Davidson
    corrections of the unconverged among the nroots asked, on diag_s plus the
    root's fold y F y and, with fold_diag (ω -> (n,), the operator's model of
    the fold's diagonal), that model's spread at ω about its y average."""
    new, C, res, folds = [], [], np.empty(k), np.zeros(nroots)
    conv = np.zeros(k, bool)
    om = np.empty(k)
    for r in range(k):
        om[r], c, l = _model_root(Mk, Fk, nodes, r, om_prev[r], lo, hi)
        y = V @ c
        # (M + sum_q l_q F_q) y - ω y from the stored images
        rv = MV @ c + np.tensordot(l, FV, 1) @ c - om[r] * y
        res[r] = np.linalg.norm(rv)
        C.append(c)
        conv[r] = res[r] < tol_residual and abs(om[r] - om_prev[r]) < tol_omega
        if r < nroots:
            # the root's fold y F(ω_r) y, which the node count must cover
            folds[r] = float(c @ np.tensordot(l, Fk, 1) @ c)
            if not conv[r]:
                d = diag_s + folds[r]
                if fold_diag is not None:
                    # sum_p y_p² f_p for a unit y: the model's level, replaced by the root's own fold
                    f = fold_diag(float(om[r]))
                    d = d + f - float(y @ (f * y)) / float(y @ y)
                new.append(jacobi_davidson_precond(d)(rv, om[r], y))
    return om, C, res, folds, conv, new


def _block_window(om, bound, lo, hi, nnodes, d_min, tol_omega):
    """The moved window (lo, hi) when the asked roots om left [lo, hi] (widened
    by EE_FOLD_BLOCK_MARGIN beyond them) or their fold bound needs more than
    nnodes nodes, else None: outside the window the interpolant extrapolates,
    and a fold beyond the one the nodes were counted for is not resolved."""
    outside = om.min() < lo or om.max() > hi
    if not (outside or _node_count(lo, hi, d_min, tol_omega, bound) > nnodes):
        return None
    if outside:
        lo = min(lo, float(om.min()) - EE_FOLD_BLOCK_MARGIN)
        hi = max(hi, float(om.max()) + EE_FOLD_BLOCK_MARGIN)
    return lo, hi


def _block_extend(V, MV, FV, new, images, nodes):
    """(V, M V, F V) grown by the corrections new, made orthonormal to V and to
    each other (twice), with their images; None when none survives."""
    Z = extend_orthonormal(V, new, atol=EE_FOLD_BLOCK_LINDEP)
    if Z.shape[1] == 0:
        return None
    MZ, FZ = images(Z, nodes)
    _count(Z.shape[1] * (1 + nodes.size))
    return (np.column_stack([V, Z]), np.column_stack([MV, MZ]),
            np.concatenate([FV, FZ], axis=2))


def _exact_roots(pieces, spin, om, Y):
    """λ_r = y_r A_eff(ω_r) y_r, the residual |A_eff(ω_r) y_r - ω_r y_r| and
    T1 at each column's own ω, from exact products, y_r normalised."""
    Y = Y / np.linalg.norm(Y, axis=0)
    _count(om.size)
    op = pieces.get('operator')
    if op is not None:
        AY, nrm = op.apply(Y, om)
    else:
        AY, nrm = np.empty_like(Y), np.empty(om.size)
        for r, w in enumerate(om):
            mv, dmv, _, _, _ = folded_operator(pieces, float(w), spin)
            AY[:, r], nrm[r] = mv(Y[:, r]), dmv(Y[:, r])
    lam = np.einsum('pk,pk->k', Y, AY)
    res = np.linalg.norm(AY - Y * om, axis=0)
    return lam, res, 1.0 / (1.0 + nrm), Y


class _Roots:
    """The roots of one solve_folded call, appended as its levels are solved
    (one entry per root in each list, copy marking a duplicate's copy), and the
    call's settings, with the per-root, per-level and per-branch solves that
    append to them."""

    def __init__(self, pieces, spin, n, dense, embed, tol_omega, tol_residual,
                 t_min, max_newton, max_fixed, verbose):
        self.pieces, self.spin, self.n, self.dense, self.embed = (pieces, spin, n,
                                                                  dense, embed)
        self.tol_omega, self.tol_residual, self.verbose = tol_omega, tol_residual, verbose
        self.max_newton, self.max_fixed = max_newton, max_fixed
        self.label = f'ee-ADC fold ({spin or "both"})'
        self.trace = _TRACE.get()
        self.kw = dict(tol_omega=tol_omega, t_min=t_min, max_newton=max_newton,
                       max_fixed=max_fixed, verbose=verbose)
        # the count check's window: a level spreads by up to EE_FOLD_DEGENERATE
        self.window = max(2.0 * tol_omega, EE_FOLD_DEGENERATE)
        (self.omega, self.y, self.t1, self.level, self.steps, self.loop,
         self.converged, self.copy) = ([] for _ in range(8))
        self.nlev = 0

    def short(self, text, stacklevel):
        """A root set that is short or unchecked: warned about and flagged
        'roots_missing', and what was found is returned (a short root set
        is a numerical event; a caller that
        cannot go on without a missing root refuses itself, as the state
        models do)."""
        _flag('roots_missing', f'{self.label}: {text}', stacklevel=stacklevel + 1)

    def note(self, text):
        if self.trace is not None:
            self.trace.say(text)

    def add(self, om, y, t1, lv, steps, loop, conv):
        """Append one root."""
        for out, v in zip((self.omega, self.y, self.t1, self.level, self.steps,
                           self.loop, self.converged, self.copy),
                          (om, y, t1, lv, steps, loop, conv, False)):
            out.append(v)

    def new_level(self):
        """The next level index."""
        lv, self.nlev = self.nlev, self.nlev + 1
        return lv

    def solve_root(self, om, y, lv, k0=0, close=False):
        """λ(ω) = ω on the root's own followed vector, from ω = om."""
        step = _root_step(self.pieces, self.spin, y, self.dense, self.tol_residual,
                          self.label, close)
        lam, t1, yk, k, mode, conv, err = _iterate(
            step, om, label=f'{self.label} root {len(self.omega)}', **self.kw)
        if not conv:
            # named by ω: the result is re-sorted, so the seed index is not the
            # caller's index
            _flag('root_not_converged', f'{self.label}: the root at omega = '
                  f'{lam:.8f} Ha not converged after {k} steps ({mode}), '
                  f'|lambda - omega| = {err:.2e} Ha', stacklevel=5)
        self.add(lam, yk, t1, lv, k + k0, mode, conv)

    def solve_seeds(self, e, X, runs, close=False):
        """Solve the levels runs, (start, stop) into the seeds e (m,), X (n, m);
        close for seeds already near their roots (_root_step)."""
        label = self.label
        for a, b in runs:
            lv = self.new_level()
            if b - a == 1:
                # λ(ω) = ω on the root's own followed vector
                self.solve_root(float(e[a]), X[:, a], lv, close=close)
                continue
            # λ̄(ω) = ω, λ̄ the mean of the b - a eigenvalues of largest projection
            # onto the span of the level's seeds X[:, a:b]
            step = _level_step(self.pieces, self.spin, X[:, a:b], self.dense,
                               self.tol_residual, label, close)
            lbar, _, (lam, Z, ZR, t1), k, mode, conv, err = _iterate(
                step, float(e[a:b].mean()), label=f'{label} level {lv}', **self.kw)
            if conv and lam.max() - lam.min() > EE_FOLD_DEGENERATE:
                _flag('level_split', f'{label}: level {lv} at omega = {lbar:.8f} '
                      f'Ha split by {lam.max() - lam.min():.1e} Ha in A_eff, not '
                      'degenerate; re-solved per root, each a level of its own',
                      stacklevel=4)
                # λ_j(ω) = ω per root, each from the level's final eigenvector
                # Z_pj; no partners, one level each, the joint steps counted too
                for j in range(b - a):
                    if j:
                        lv = self.new_level()
                    self.solve_root(float(lam[j]), Z[:, j], lv, k0=k)
                continue
            if not conv:
                _flag('level_not_converged', f'{label}: level {lv} at omega = '
                      f'{lbar:.8f} Ha not converged after {k} steps ({mode}), '
                      f'|lambda - omega| = {err:.2e} Ha', stacklevel=4)
            for j in range(b - a):
                self.add(lbar, ZR[:, j], t1[j], lv, k, mode, conv)

    def mark_copies(self):
        """Mark the later copy of two roots that landed on one root, and warn."""
        om, Y = np.asarray(self.omega), np.column_stack(self.y)
        # two copies differ by up to 2 tol_omega, and on the Davidson branch also
        # by the eigenvalue error |r|²/gap, which in a collapsing pair passes
        # tol_omega: the window is the larger of 2 tol_omega and tol_residual.
        # An image is a whole doubles vector: build it only for a root within
        # the window of another, the only pairs _duplicates compares
        half = max(self.tol_omega, 0.5 * self.tol_residual)
        near = {i for s in range(om.size) for r in range(s)
                if abs(om[s] - om[r]) < 2.0 * half for i in (r, s)}
        Yt = {r: _doubles_image(self.pieces, Y[:, r], om[r], self.embed) for r in near}
        for r, s in _duplicates(om, Y, np.asarray(self.t1), Yt,
                                lambda Ya, Yb: _doubles_dot(self.pieces, Ya, Yb), half):
            if self.copy[r] or self.copy[s]:
                continue
            drop = _duplicate_drop(r, s, self.converged)
            keep = r + s - drop
            _flag('duplicate_root_dropped', f'{self.label}: two roots landed on one '
                  f'root, at omega = {om[keep]:.8f} and {om[drop]:.8f} Ha; the copy '
                  f'at {om[drop]:.8f} Ha dropped', stacklevel=4)
            self.converged[drop], self.copy[drop] = False, True

    def live(self):
        """The roots that are not copies, ascending in ω."""
        return sorted((r for r in range(len(self.omega)) if not self.copy[r]),
                      key=lambda r: self.omega[r])

    def count_below(self, om, k, cols, check=False):
        """(N_lo, N, λ, X, dmatvec): N_lo the branches of A_eff(om) with
        λ_j(om) < om - window, their roots below om's window; N those with
        λ_j(om) ≤ om + window, their roots at or below om; λ, X the lowest
        eigenpairs, at least k; check searches off the count's span."""
        tol = self.window
        lam, X, dmv, _ = _lowest_at(self.pieces, om, self.spin, k, self.dense,
                                    self.tol_residual, self.label, cols, tol, check)
        return (int(np.count_nonzero(lam < om - tol)),
                int(np.count_nonzero(lam <= om + tol)), lam, X, dmv)

    def solve_index(self, a, b, lam_c, X_c, dmv_c, cut):
        """Solve branches a..b-1 (0-based) by index from their eigenpairs at the
        cut, λ_j(ω_c) = lam_c[j], x_j = X_c[:, j]; append them as one level."""
        label, budget = self.label, self.max_newton + self.max_fixed
        lam_g = float(lam_c[a:b].mean())
        t1_g = float(np.mean([1.0 / (1.0 + dmv_c(X_c[:, j])) for j in range(a, b)]))
        # the root lies between λ̄(ω_c) and ω_c; Newton from the cut to start
        lam, Z, t1, k, conv, err = _index_solve(
            self.pieces, self.spin, a, b, cut + (lam_g - cut) * t1_g, min(lam_g, cut),
            max(lam_g, cut), X_c, self.dense, self.tol_residual, self.tol_omega,
            budget, label, self.verbose)
        if conv and lam.max() - lam.min() > EE_FOLD_DEGENERATE:
            _flag('branches_split', f'{label}: branches {a} to {b - 1} split by '
                  f'{lam.max() - lam.min():.1e} Ha in A_eff, not degenerate; '
                  're-solved per branch', stacklevel=4)
            for j in range(a, b):
                self.solve_index(j, j + 1, lam_c, X_c, dmv_c, cut)
            return
        if not conv:
            why = ('' if k >= budget else '; its bracket closed '
                   'first, so tol_residual limits it')
            _flag('branch_root_not_converged', f'{label}: the root of branch {a} at '
                  f'omega = {lam.mean():.8f} Ha not converged after {k} steps '
                  f'(index), |lambda - omega| = {err:.2e} Ha{why}', stacklevel=4)
        lv = self.new_level()
        for j in range(b - a):
            self.add(float(lam.mean()), Z[:, j], t1[j], lv, k, 'index', conv)


def _solve_block(R, m0, diag_s, nroots, start=None, full_check=False):
    """All nroots at once (_block_roots), appended to the _Roots R; False when
    the window reaches min_K D_K, where the interpolation has no bound. start,
    full_check: solve_folded's, the seeds in place of M's and the walk on a
    warm solve."""
    pieces, spin, n, label = R.pieces, R.spin, R.n, R.label
    tol_omega, tol_residual, verbose = R.tol_omega, R.tol_residual, R.verbose
    k = min(nroots + EE_FOLD_BLOCK_BUFFER, n)
    if start is not None:
        # a neighbouring problem's roots, orthonormal and padded to k (_guess),
        # e their M Rayleigh quotients
        X_m = _guess(np.asarray(start, float), diag_s, k)
        e_m = np.einsum('pr,pr->r', X_m, _matmat(m0, X_m))
    else:
        # sum_q M_pq x_qr = e_r x_pr, the k lowest, loosely: the start
        e_m, X_m, _ = _solve(m0, diag_s, nroots=k,
                             tol_residual=max(tol_residual, EE_FOLD_M_SEED_RESIDUAL),
                             label=label + ' seeds of M')
        e_m, X_m = np.asarray(e_m, float), np.asarray(X_m, float)
    fold_diag = _fold_model(pieces)
    if fold_diag is not None and start is None:
        # the doubles pull some configurations (charge transfer) far below
        # where M puts them: the seeds are the k lowest of M plus the
        # model of the fold's diagonal, e their M Rayleigh quotients
        d = fold_diag(float(np.median(e_m[:nroots])))
        _, X_m, _ = _solve(_Shifted(m0, d), diag_s + d, nroots=k,
                           tol_residual=max(tol_residual, EE_FOLD_M_SEED_RESIDUAL),
                           label=label + ' seeds of M + fold model')
        X_m = np.asarray(X_m, float)
        e_m = np.einsum('pr,pr->r', X_m, _matmat(m0, X_m))
    # one exact Newton step per asked seed, ω_1 = e + (λ(e) - e) T1(e);
    # λ(e) - e = y A_fold(e) y is the seed's fold
    lam, _, t1, _ = _exact_roots(pieces, spin, e_m[:nroots], X_m[:, :nroots])
    fold = lam - e_m[:nroots]
    w1 = e_m[:nroots] + fold * t1
    if fold_diag is not None and start is None:
        # sum_q A_pq(ω_s) x_qr = λ_r x_pr, the k lowest at the seeds' median first
        # step, loosely, from the model's seeds: a state the fold pulls down that
        # the model misses enters here, at one product per vector, not the
        # block's 1 + p; the window then comes from these
        w_s = float(np.median(w1))
        mv_s = folded_operator(pieces, w_s, spin)[0]
        d_s = diag_s + fold_diag(w_s)
        _, X_m, _ = _solve(mv_s, d_s, nroots=k, x0=_guess(X_m, d_s, k + 2),
                           tol_residual=max(tol_residual, EE_FOLD_BLOCK_AEFF_SEED_RESIDUAL),
                           label=label + ' seeds of A_eff', warn_unconverged=False,
                           complete_lowest=False)
        X_m = np.asarray(X_m, float)
        e_m = np.einsum('pr,pr->r', X_m, _matmat(m0, X_m))
        lam, _, t1, _ = _exact_roots(pieces, spin, e_m[:nroots], X_m[:, :nroots])
        fold = lam - e_m[:nroots]
        w1 = e_m[:nroots] + fold * t1
    lo, hi = w1.min() - EE_FOLD_BLOCK_MARGIN, w1.max() + EE_FOLD_BLOCK_MARGIN
    if hi >= _d_min(pieces):
        _flag('block_reaches_doubles', f'{label}: the roots reach the lowest '
              f'doubles energy {_d_min(pieces):.6f} Ha; solved per root',
              stacklevel=3)
        return False
    fold = EE_FOLD_BLOCK_FOLD_BOUND * float(np.abs(fold).max())
    win = max(2.0 * tol_omega, EE_FOLD_DEGENERATE)
    X0 = X_m
    for rnd in range(EE_FOLD_COUNT_ROUNDS + 1):
        # the model converges below tol_residual, leaving the rest to the
        # interpolation error the exact check sees
        om, Y, it, ritz = _block_roots(pieces, spin, X0, nroots, k, lo, hi, fold,
                                       EE_FOLD_BLOCK_MODEL_RESIDUAL * tol_residual,
                                       tol_omega, label, verbose)
        # a degenerate level cut by nroots comes back whole
        nr = nroots
        while nr < om.size and om[nr] - om[nr - 1] <= EE_FOLD_DEGENERATE:
            nr += 1
        # completeness: below min_K D_K the roots at or below ω_c number the
        # eigenvalues of A_eff(ω_c) at or below it; one off the span of the
        # found roots (the model's eigenvectors at ω_c) is a branch the
        # block's start missed, which a Davidson from a random vector finds
        cut = float(om[nr - 1])
        # the model's next eigenvectors at ω_c, the branches the block carried
        # past nroots, start the search
        X_c = ritz(cut, k)
        # a start leaves the random-vector walk to the cold solve where the
        # operator models the fold's diagonal: the seeded search then starts on
        # the lowest of M plus the model at ω_c, where a state the fold pulls
        # below its configurations (charge transfer) that the start never held
        # sits; without the model only the walk reaches it. full_check runs
        # the walk as well, for a state the model does not see
        warm = start is not None and fold_diag is not None
        mu, z, walked = _lowest_beside(folded_operator(pieces, cut, spin)[0],
                                       diag_s + fold_diag(cut) if warm else diag_s,
                                       X_c[:, :nr], float(om[0]), cut + win,
                                       tol_residual, label, extra=X_c[:, nr:],
                                       walk=not warm or full_check)
        if verbose:
            _say(label, f'check: mu - cut {mu - cut:.2e} Ha, window {win:.1e}')
        if walked and start is not None:
            # only the walk found it: the start held no trace of it and a warm
            # solve without the walk would have missed it, as earlier ones may
            _flag('fold_root_crossed', f'{label}: a branch at or below omega = '
                  f'{cut:.8f} Ha (mu {mu:.8f} Ha) that the start lacked and only '
                  'the random-vector walk found: a state crossed into the roots',
                  stacklevel=3)
        if mu > cut + win:
            break
        if rnd == EE_FOLD_COUNT_ROUNDS:
            R.short(f'a branch at or below omega = {cut:.8f} Ha is still outside '
                     f'the block after {rnd} restarts', stacklevel=3)
            break
        # its root lies in [μ, ω_c]; one exact Newton step from ω_c places
        # the window, and the block restarts with it
        lz, _, tz, _ = _exact_roots(pieces, spin, np.array([cut]), z[:, None])
        wz = cut + (float(lz[0]) - cut) * float(tz[0])
        X0, lo = np.column_stack([Y, z]), min(lo, wz - EE_FOLD_BLOCK_MARGIN)
    lam, res, t1, Y = _exact_roots(pieces, spin, om[:nr], Y[:, :nr])
    for a, b in _levels(om[:nr]):
        lv = None
        for r in range(a, b):
            if abs(lam[r] - om[r]) < tol_omega and res[r] < tol_residual:
                if lv is None:
                    lv = R.new_level()
                R.add(float(om[r]), Y[:, r], t1[r], lv, it, 'block', True)
                continue
            # λ(ω) = ω by Newton on this root's own followed vector
            R.solve_root(float(om[r]), Y[:, r], R.new_level(), k0=it)
    return True


def solve_folded(pieces, nroots, spin=None, tol_omega=1e-6, tol_residual=1e-6,
                 t_min=0.3, max_newton=12, max_fixed=30, dense_limit=None,
                 verbose=0, solver='davidson', start=None, full_check=False):
    """The nroots lowest folded roots, each level at its own frequency.

    solver 'davidson' (the default): from the seeds below, one Davidson in the
    singles space whose roots carry their own ω (a first-order model of A_eff about
    a moving centre, _davidson_omega) finds the levels that start below nroots;
    each is then polished exactly as the seeds are below, per root or per level,
    with loop 'davidson', and the count check verifies the roots found and solves
    by index any branch the Davidson skipped. With fewer model roots below min_K D_K
    than nroots the seeds are solved as by solver 'newton', which solves each seed
    level by its own Newton loop.

    solver 'block' (Davidson branch only; the dense branch solves as 'newton')
    solves them together (_block_roots): the nroots + EE_FOLD_BLOCK_BUFFER lowest of M, loosely, or,
    where the operator models the fold's diagonal (fold_diagonal), of M plus that
    model, which ranks the configurations the doubles pull furthest down where
    the fold puts them, and from those the k lowest of A_eff at the median of
    their first exact Newton steps, loosely (EE_FOLD_BLOCK_AEFF_SEED_RESIDUAL),
    which brings in a state the model misses at one product per vector, start
    one block Davidson whose trial vectors carry the
    folded doubles at Chebyshev frequencies spanning the roots (the window: one
    exact Newton step of each seed, widened by EE_FOLD_BLOCK_MARGIN); each root is λ_r(ω) = ω
    of the interpolated subspace model. A root is converged only by an exact
    product at its own ω (|λ - ω| < tol_omega, residual < tol_residual); one that
    fails, or a window that reaches min_K D_K, goes to the per-root Newton below
    from the block's vector (loop 'block' for the others). Completeness: a
    Davidson off the span of the found roots (_lowest_beside at the highest root
    ω_c), from the block model's next eigenvectors at ω_c with a random vector and
    the lowest diagonal unit vectors and then (without a start) from the random
    vector alone, looks
    for an eigenvalue of A_eff(ω_c) at or below ω_c; one it finds restarts the
    block with it. The count below is not run.

    Seeds: for n ≤ dense_limit the eigenpairs of the bare singles block M on the
    channel (eigh). On the Davidson branch, for solver 'newton', the lowest
    eigenpairs of A_eff(ω*), ω* near the roots (M's seeds solved loosely, lowered
    by the doubles shift of the lowest), to residual EE_FOLD_AEFF_SEED_RESIDUAL and to EE_FOLD_SEED_RESIDUAL when two
    lie within EE_FOLD_SEED_SPLIT (_seed_levels): below min_K D_K the order of A_eff's eigenvalues
    at one ω is the order of the roots, so these seeds start each root on its own
    branch where M's, reordered by the fold, need not. For solver 'davidson' the
    lowest eigenpairs of M to residual EE_FOLD_SEED_RESIDUAL, whose subspace then carries the fold.
    Both are grouped into levels whose eigenvalues spread by at most EE_FOLD_DEGENERATE. A
    level of one is solved per root: λ, y at ω_k by eigh or Davidson with overlap
    following, the Davidson to residual min(EE_FOLD_INNER_CAP, EE_FOLD_INNER_RATIO |λ - ω| of the
    previous step), never below tol_residual, then the Newton step
    ω_{k+1} = ω_k + (λ - ω_k) T1 while T1 ≥ t_min, else the DIIS-accelerated fixed
    point ω_{k+1} = λ; a loose step inside tol_omega is followed by one more at
    tol_residual, which alone may converge. A level of g > 1 is solved jointly:
    one ω, the g eigenpairs
    of A_eff(ω) of largest projection onto the span of its partners, rotated onto
    them (orthogonal Procrustes), Newton on the mean eigenvalue with the mean T1;
    the partners come back at one ω, orthonormal, with one level index, their T1
    equal to the vectors' accuracy (on the Davidson branch set by tol_residual). A level whose partners leave their previous
    span (overlap below EE_FOLD_DUPLICATE) warns, as a root crossing does. A level whose g
    eigenvalues spread by more than EE_FOLD_DEGENERATE at convergence is re-solved per root,
    with a RuntimeWarning. nroots = 0 returns an empty result. Stops at
    |λ - ω| < tol_omega (on the default branch two model roots within the smaller
    of EE_FOLD_DEGENERATE and tol_omega are one level solved at its mean); a root or a level
    that exhausts max_newton (then
    max_fixed) steps, or whose last eigensolve did not reach tol_residual, is
    unconverged, warned about and flagged (FoldResult.flags). A level cut
    by nroots comes back whole: up to g - 1 roots more than asked. Two roots that
    land on one root (|Δω| below the larger of 2 tol_omega and tol_residual,
    full-vector overlap above EE_FOLD_DUPLICATE) warn, and one copy is dropped from the result,
    the stalled one if the other converged, else the later; while ω_c (below)
    lies under min_K D_K, the count check then solves the root it missed.
    Warnings name a root by its ω and a level by
    its FoldResult.level index, since the result is sorted by ω; a split level's
    roots count its joint steps in their own.

    Completeness (solvers 'davidson' and 'newton'): below min_K D_K each
    eigenvalue λ_j(ω) of
    A_eff(ω), counted from the lowest, has slope dλ/dω < 1 (≤ 0 for a positive
    metric), so λ_j(ω) = ω has one root ω_j, and
    ω_1 ≤ ω_2 ≤ ...: the folded roots at or below ω number the λ_j(ω) ≤ ω, and
    the nroots lowest roots are those of branches 1 to nroots. The fold can
    reorder the seeds of M, so at ω_c, the nroots-th lowest root found, the
    branches below the window max(2 tol_omega, EE_FOLD_DEGENERATE) T1 around ω_c are
    compared with the roots found there; a branch inside the window is
    degenerate with ω_c to that resolution. When roots are missing, or fewer
    than nroots were found, each root found gets its branch index from the
    branches below its own window, or, where that window holds more branches
    than roots, from the window branches its vector projects onto most; every
    branch up to nroots that no root covers is solved by its index: Newton on
    λ_j(ω) - ω inside the
    bracket between λ_j(ω_c) and ω_c, bisection when a step leaves it, a group of
    branches degenerate at ω_c at one ω (loop 'index'). At most EE_FOLD_COUNT_ROUNDS rounds, then
    the call warns and returns what it found, flagged 'roots_missing' (refuse
    inputs, warn numerics), as it does when more roots
    are found at or below ω_c than the count admits, when an index solve lands on
    a root already found, when the block leaves a branch outside and when fewer
    than nroots roots come back; a root set with an unconverged root is flagged
    'roots_not_converged'. A channel that holds fewer than nroots states is
    refused (ValueError). With ω_c at or above min_K D_K the count runs
    at the highest root found below min_K D_K and checks the branches up to it; a
    result reaching min_K D_K warns that the roots from there up are not checked.
    Roots solved past the cut are dropped. The Davidson solves of the count start from
    the roots found, one random vector and M's lowest diagonal entries; where those are
    exact eigenvectors of A_eff the solve converges at once and can hide a branch, so at
    the first cut, the highest, a second Davidson off the span of the count's
    vectors, from a random vector with M's lowest diagonal entries and then from the
    random vector alone, looks for an eigenvalue in the window or below it;
    one it finds joins the count's start, and the count's vectors join the start of
    every per-root count and of every step of the index solve.

    Limits: the vectors of two distinct roots split by δ are determined to about
    tol_residual/δ on the Davidson branch, and to the ω error times |dA/dω|/δ on
    either, so a pair closer than the ω accuracy has ill-determined vectors; a
    near-degeneracy the fold creates, absent from M, can collapse two seeds onto one
    root, which the duplicate check reports.

    Parameters
    ----------
    pieces : dict, from ``build_operator(..., pieces=True)`` at adc2 or gf2, or
        ``ee_gw_pieces.build_pieces_gw`` (level gw).
    nroots : int
    spin : {'singlet', 'triplet', None}
    tol_omega, tol_residual : float, Hartree and residual norm.
    t_min : float, singles weight below which the fixed-point loop takes over.
    max_newton, max_fixed : int, step budgets per root or level; max_newton also
        sets the default solver's cycle budget, 50 per step and at least 50.
    dense_limit : int or None, channel size at or below which A_eff is built and
        eigh'd; None takes pieces['dense_limit'], 0 (Davidson at every size) when
        the pieces set none.
    verbose : int, 1 prints one line per outer step, per eigensolve outside the
        steps (seeds, count, check), per count round and per Davidson cycle, each
        stamped with the call's elapsed time and matvec count (each application of
        M, A_eff or A_eff' inside an eigensolve or the root-wise Davidson; the dense
        branch's builds and the scalar A_eff' passes for T1 are not counted), and
        inside a long eigensolve a line at most every EE_FOLD_HEARTBEAT (600) s.
    start : ndarray (n, m) or None, solver 'block' only: the roots of a
        neighbouring problem (the same channel at a nearby field or geometry),
        whose span replaces the seeds of M as the block's start; the window and
        the block are as without it. Where the operator models the fold's
        diagonal the completeness check runs its seeded search alone, on the
        lowest of M plus the model: the start carries the neighbouring problem's
        branches, a branch that reaches the roots arrives through the block's
        next Ritz vectors, and a state the fold pulls below its configurations
        (charge transfer) that the start never held sits low on the model's
        diagonal; the random-vector walk down M's diagonal is the cold solve's.
        Without the model the check runs both searches, as cold. Unread on the
        dense branch.
    full_check : bool, with start: the check runs the random-vector walk as
        well, as cold, which finds a state the model does not see (one spread
        over many configurations); a branch that only the walk finds is flagged
        'fold_root_crossed' (the start lacked it, so a warm solve without the
        walk would have missed it).
    solver : {'davidson', 'newton', 'block'}, the root-wise Davidson, the
        per-level Newton loops from the seeds, or the block Davidson over images
        at Chebyshev frequencies (its trace counts each image at a node as one
        application); on an operator's pieces (pieces['operator']) the
        Davidson images A_eff and dA_eff/dω together, from one pass of the
        doubles per new direction (the operator's `both`).

    Returns
    -------
    FoldResult, its `flags` the call's numerical events by name (each also a
    RuntimeWarning); a caller that takes a missing root returns NaN for it,
    flagged (ee_follow.root_missing).
    """
    # one trace per call, reset however the call ends, so no later solve inherits it
    token = _TRACE.set(_Trace(f'ee-ADC fold ({spin or "both"})') if verbose else None)
    flags = []
    flag_token = _FLAGS.set(flags)
    try:
        return _solve_folded(pieces, nroots, spin, tol_omega, tol_residual, t_min,
                             max_newton, max_fixed, dense_limit, verbose, solver,
                             flags, start, full_check)
    finally:
        _TRACE.reset(token)
        _FLAGS.reset(flag_token)


def check_roots(pieces, spin, omega, Y, tol_omega, tol_residual,
                label='ee-ADC fold'):
    """The completeness check of solved roots, both searches as cold: omega (m,)
    and Y (n, m), the roots of a solve_folded call on pieces. Below min_K D_K the
    roots at or below ω_c = max omega number the eigenvalues of A_eff(ω_c) at or
    below it, so an eigenvalue μ of A_eff(ω_c) off span Y at or below ω_c + win
    (win = max(2 tol_omega, EE_FOLD_DEGENERATE)) is a branch the solve missed
    (_lowest_beside, its seeded search and the random-vector walk). Returns
    (μ, ω_c + win): μ at or below the second is a missed branch."""
    omega = np.asarray(omega, float)
    cut = float(omega.max())
    win = max(2.0 * tol_omega, EE_FOLD_DEGENERATE)
    _, _, diag_s, _, _ = folded_operator(pieces, None, spin)
    # the roots' span: A_eff(ω_c) lifts it, whatever basis spans it
    V = np.linalg.qr(np.asarray(Y, float))[0]
    mu, _, _ = _lowest_beside(folded_operator(pieces, cut, spin)[0], diag_s, V,
                              float(omega.min()), cut + win, tol_residual, label,
                              walk=True)
    return mu, cut + win


def _solve_folded(pieces, nroots, spin, tol_omega, tol_residual, t_min, max_newton,
                  max_fixed, dense_limit, verbose, solver, flags, start=None,
                  full_check=False):
    """solve_folded inside its trace; the arguments are solve_folded's, flags
    the call's named flags (FoldResult.flags)."""
    _check_level(pieces)
    if solver not in ('davidson', 'newton', 'block'):
        raise ValueError(f"solver={solver!r}; expected 'davidson', 'newton' or "
                         "'block'")
    if start is not None and solver != 'block':
        raise ValueError(f"start is read by solver='block' only, not {solver!r}")
    m0, _, diag_s, embed, _ = folded_operator(pieces, None, spin)
    n = diag_s.size
    if dense_limit is None:
        dense_limit = pieces.get('dense_limit', 0)
    dense = n <= dense_limit
    nroots = int(nroots)
    if nroots < 0:
        raise ValueError(f'nroots={nroots}; expected a count >= 0')
    if nroots == 0:
        return FoldResult(np.empty(0), np.empty((n, 0)), np.empty(0),
                          np.zeros(0, int), [], np.zeros(0, bool), embed,
                          np.empty(0, int), flags)
    if n < nroots:
        raise ValueError(f'the {spin or "combined"} channel holds {n} states, fewer '
                         f'than nroots={nroots}: lower nroots')
    R = _Roots(pieces, spin, n, dense, embed, tol_omega, tol_residual, t_min,
               max_newton, max_fixed, verbose)
    R.note(f'start: {n} singles, nroots {nroots}, {"dense" if dense else "Davidson"}, '
           f'tol_omega {tol_omega:g}, tol_residual {tol_residual:g}, solver {solver}')
    block = not dense and solver == 'block' and _solve_block(R, m0, diag_s, nroots,
                                                             start, full_check)
    if not block:
        # the Davidson starts from whole levels as far as it may follow past
        # nroots: residuals keep a level's symmetry, so a partner the start
        # lacks enters late; 'block' falls back to the Newton seeds
        dav = solver == 'davidson'
        e0, X0, runs = _seed_levels(pieces, spin, m0, diag_s, n,
                                    nroots + dav * EE_FOLD_FOLLOW, dense,
                                    tol_residual, R.label,
                                    note=R.note if dav else None, at_fold=not dav)
        if not dav:
            R.solve_seeds(e0, X0, runs)
        else:
            # the seed levels it may follow, not every eigenvector the dense branch has
            oms, X, conv_d, cycles = _davidson_omega(
                pieces, spin, X0[:, :runs[-1][1]], nroots, _d_min(pieces),
                tol_residual, tol_omega, max(8 * nroots, 24), max(max_newton, 1) * 50,
                R.label + ' davidson')
            R.note(f'davidson: {oms.size} root(s) in {cycles} cycle(s), '
                 f'{int(np.count_nonzero(conv_d))} converged in the model')
            if oms.size < nroots:
                # fewer model roots below min D than asked: the branches past them are
                # not ordered there, so each seed level goes to its own Newton loop
                R.solve_seeds(e0, X0, [(a, b) for a, b in runs if a < nroots])
            else:
                # exact polish from the model roots: λ(ω) = ω per root, or per level
                # on its partners' span
                first = len(R.omega)
                R.solve_seeds(oms, X, _levels(oms, min(EE_FOLD_DEGENERATE, tol_omega)),
                            close=True)
                R.loop[first:] = ['davidson'] * (len(R.loop) - first)
    R.mark_copies()
    # the count check: below min_K D_K the folded roots at or below ω number the
    # eigenvalues λ_j(ω) ≤ ω of A_eff(ω), and the j-th lowest root is the root
    # of the j-th branch; a branch no root found covers is solved by its index.
    # A level spreads by up to EE_FOLD_DEGENERATE and is solved at its mean, so the
    # window holds that spread too
    tol = R.window
    d_min = _d_min(pieces)
    R.note(f'{len(R.live())} root(s) from the seeds; lowest doubles energy {d_min:.8f} Ha')
    for rnd in range(0 if block else EE_FOLD_COUNT_ROUNDS + 1):
        L = R.live()
        found = np.array([R.omega[r] for r in L])
        t1f = np.array([R.t1[r] for r in L])
        cut = float(found[min(nroots, found.size) - 1])
        deficit = max(nroots - found.size, 0)
        upto = nroots
        if cut >= d_min:
            # the branch order holds below min_K D_K only: count at the highest
            # root found below it, which checks the branches up to that root
            below = found[found < d_min]
            if below.size == 0:
                R.note('count skipped: no root found below the lowest doubles energy')
                break
            cut, deficit = float(below[-1]), 0
            upto = None
        # λ_j(ω_c) - ω_c ≈ (ω_j - ω_c) / T1_j: a branch whose root lies within
        # tol T1_j of ω_c falls in the window; count the found roots the same way
        nf_lo = int(np.count_nonzero(found < cut - tol * t1f))
        nf = int(np.count_nonzero(found <= cut + tol * t1f))
        Yl = np.column_stack([R.y[r] for r in L])
        # the first cut is the highest: a branch below a later cut lies below it,
        # and one the search finds there is solved and joins every later start
        nb_lo, nb, lam, X, dmv = R.count_below(cut, max(nroots, nf + 1), Yl,
                                             check=rnd == 0)
        R.note(f'count round {rnd} at cut {cut:.8f} Ha: branches {nb_lo} below its '
             f'window, {nb} at or below it; roots found {nf_lo} and {nf}; '
             f'deficit {deficit}')
        if nf > nb:
            R.short(f'{nf} roots found at or below omega = {cut:.8f} Ha where A_eff '
                     f'has {nb}: a copy inside the duplicate window, or an '
                     'unconverged root', stacklevel=3)
        # a branch inside the cut's window is degenerate with the cut root to the
        # window's resolution: missing only when roots are short of nroots
        if nb_lo <= nf_lo and not deficit:
            break
        # the branch index of each found root: the branches below its window, a
        # group of roots within tol taking the next ones
        covered, a = set(), 0
        while a < found.size and found[a] <= cut + tol * t1f[a]:
            b = a + 1
            while b < found.size and found[b] - found[a] <= tol:
                b += 1
            # the cut's eigenvectors in the start carry what its search found
            c, c_hi, _, Xf, _ = R.count_below(float(found[a]), b + 1,
                                            np.column_stack([Yl[:, :b], X]))
            if c_hi - c > b - a:
                # the window holds a branch no root of the group found: the group
                # takes the window branches its vectors project onto most,
                # p_j = sum_r (sum_p Xf_pj Yl_pr)², r over the group
                p = np.sum((Xf[:, c:c_hi].T @ Yl[:, a:b]) ** 2, axis=1)
                covered.update(int(c + j) for j in np.argsort(p)[::-1][:b - a])
            else:
                covered.update(range(c, c + b - a))
            a = b
        missing = [j for j in range(nb if upto is None else upto)
                   if j not in covered]
        if rnd == EE_FOLD_COUNT_ROUNDS or not missing:
            R.short(f'{len(missing) or nb_lo - nf_lo + deficit} of the {nroots} '
                     f'lowest roots not found after {rnd} round(s)', stacklevel=3)
            break
        # consecutive missing branches degenerate at the cut form one group, and
        # a group takes its degenerate partners past nroots too: a level whole
        groups = []
        for j in missing:
            if not groups or j >= groups[-1][1]:
                groups.append([j, j + 1])
            while groups[-1][1] < lam.size and groups[-1][1] not in covered and \
                    lam[groups[-1][1]] - lam[groups[-1][0]] <= EE_FOLD_DEGENERATE:
                groups[-1][1] += 1
        R.note(f'count round {rnd}: branches {missing} missing, solved by index as '
             f'groups {groups}')
        before = len(L)
        for a, b in groups:
            R.solve_index(a, b, lam, X, dmv, cut)
        R.mark_copies()
        if len(R.live()) == before:
            R.short(f'the branches {missing} solved by index landed on roots already '
                     'found; stopped, their roots missing from the result',
                     stacklevel=3)
            break
    # the nroots lowest roots, copies left out, a level cut by nroots whole;
    # roots solved past the cut are dropped
    L = R.live()
    top = R.omega[L[min(nroots, len(L)) - 1]]
    if top >= d_min:
        short = (f'; {nroots - len(L)} root(s) short of nroots' if len(L) < nroots
                 else '')
        _flag('roots_above_doubles_unchecked', f'{R.label}: omega = {top:.8f} Ha '
              f'lies at or above the lowest doubles energy {d_min:.8f} Ha; the roots '
              f'from there up are not checked by the count{short}', stacklevel=3)
    sel = np.asarray([r for r in L if R.omega[r] <= top], int)
    R.note(f'returns {sel.size} root(s), '
         f'{int(np.count_nonzero(np.asarray(R.converged, bool)[sel]))} converged')
    # a short or unconverged root set is flagged; the caller decides whether it
    # can go on without what is missing
    if sel.size < nroots:
        R.short(f'{sel.size} of the {nroots} lowest roots found', stacklevel=2)
    conv = np.asarray(R.converged, bool)[sel]
    if not conv.all():
        _flag('roots_not_converged', f'{R.label}: root(s) '
              f'{np.flatnonzero(~conv).tolist()} of {conv.size} not converged',
              stacklevel=3)
    return FoldResult(np.asarray(R.omega)[sel], np.column_stack(R.y)[:, sel],
                      np.asarray(R.t1)[sel], np.asarray(R.steps, int)[sel],
                      [R.loop[i] for i in sel], conv, embed,
                      np.asarray(R.level, int)[sel], flags)
