"""The fragment partition of a Hermitian singles operator: diabatic states,
their effective Hamiltonian, and the self-energy that dresses it -- for any
method behind the one `SinglesOperator` protocol (GW-BSE in
`src.gradients.gwbse.fragment_bse`, ADC(2) in `src.gradients.adc.fragment_adc2`).

In the fragment-localized orbitals of `src.fragments.localization` every
electron-hole pair (i, a) is local to one fragment or moves charge from the
hole's fragment to the electron's. A DIABATIC STATE is the lowest eigenvector
(or several) of the operator restricted to one such block: a SITE state for a
local block (K, K), a CHARGE-TRANSFER diabat for a block (K, L). The chosen
diabats span P; Q is everything else -- the other charge-transfer
configurations and the higher local excitations alike -- and is eliminated
EXACTLY at a fixed energy Omega_0 (Feshbach / Loewdin partitioning).

ONE FORM FOR EVERY OPERATOR. The singles problem is written as a symmetric
pencil,

    K v = Omega S v ,

with S = 1 for a Hermitian operator on the excitations alone (the
Tamm-Dancoff BSE, ADC(2)), and for the full BSE v = (X, Y),
K = [[A, B], [B, A]] and the metric S = diag(1, -1). K is positive definite
for a stable reference, and the diabats are normalized in the metric,
v^T S v = 1 (X^T X - Y^T Y = 1). Q is the complement of P that is ORTHOGONAL
IN THE METRIC (P^T S Q = 0); then the metric has no P-Q block, the
elimination is a Schur complement of the symmetric matrix K - Omega S, and

    A_eff(Omega) = K_PP + Sigma(Omega) ,
    Sigma(Omega) = -K_PQ (K_QQ - Omega S_QQ)^-1 K_QP .

A root of A_eff(Omega) c = Omega c with complete Q is an eigenvalue of the full
problem, and its P weight is Z = [1 - c^T dA_eff/dOmega c]^-1; that is the
identity the tests check. For the full BSE, Q contains the diabats'
de-excitation partners (Y, X) as well, so A_eff stays one (n_p, n_p) matrix of
excitations, with the partners folded into Sigma at Omega_0; in the
Tamm-Dancoff limit the partners decouple and A_eff is
A_PP + A_PQ (Omega - A_QQ)^-1 A_QP. The diabatic quantities a vibronic model
needs are A_eff(Omega_0) (site and charge-transfer energies on the diagonal,
effective couplings off it), its P block K_PP, and dA_eff/dOmega, which says
how far the energy-independent matrix is from exact.

AN ENERGY-DEPENDENT OPERATOR. A method whose singles operator is itself the
fold of a larger space -- ADC(2), whose diagonal doubles block folds into
K(Omega) = M + C (Omega - D)^-1 C^T -- hands over K at Omega_0
(`SinglesOperator.omega`) and its derivative dK/dOmega there. Eliminating
Q = (the other singles + the folded space) at Omega_0 is the fold followed by
the Feshbach step above on K(Omega_0), so A_eff(Omega_0) is the same formula;
the Omega dependence of the fold adds to the slope,

    dA_eff/dOmega = u^T (dK/dOmega) u - y^T S y ,   u = p + y ,

and K_PP is then the P block of K(Omega_0), the fold's dressing of P included.

THE RESOLVENT VECTORS. For each diabat p_a, y_a in Q solves
(K - Omega_0 S) y_a = -K p_a projected on Q. Then Sigma_ab(Omega_0) =
p_a^T K y_b, dA_eff_ab/dOmega = -y_a^T S y_b (+ u_a^T dK/dOmega u_b), and the
nuclear derivative of A_eff at fixed Omega_0 is u_a^T dK u_b with
u_a = p_a + y_a -- a derivative of the full matrix contracted with two fixed
vectors, which is what a method's reverse pass can take as a seed
(`src.gradients.fragment_diabatic`).

THE POLE GUARD. Omega_0 must lie below the lowest positive eigenvalue of the
pencil on Q: then K_QQ - Omega_0 S_QQ is positive definite (it is at
Omega = 0, and turns singular first there), the resolvent is a
conjugate-gradient solve, and Sigma has no pole between the diabats and Q. A
charge-transfer configuration that comes close to the site energies belongs in
P as an explicit diabat, never in Q; the partition refuses otherwise.
Above the dense limit the guard is a Davidson on Q to a residual of
FRAGMENT_GUARD_TOL, and one that stops short still decides when it can: a
Ritz value bounds the lowest eigenvalue from above, so one below the test
point is a refusal for certain, and one above it by more than its residual
passes with a warning. The resolvent's conjugate gradients check the same
property again on the way: a direction of non-positive curvature means
K_QQ - Omega_0 S_QQ is not positive definite, and the partition refuses.

DENSE AND MATRIX-FREE ARE ONE CODE PATH. Everything here works through the
operator's `apply`, rotating into and out of the local basis on the way.
Above `dense_limit` rows, Tamm-Dancoff-like block eigenpairs come from the
shared symmetric Davidson, full-BSE ones from a Davidson on the
(A + B, A - B) pair, and the resolvent from conjugate gradients.

THE SINGLES OPERATOR PROTOCOL. What the partition reads of an operator, and
all it reads:

    nocc, n_ov, dim      occupied orbitals, pairs, rows (n_ov or 2 n_ov)
    tda                  True: S = 1 on n_ov rows; False: the (X, Y) pencil
    spin                 'singlet' or 'triplet': the channel of the diabats
    metric               (dim,) the diagonal of S
    eps                  (nmo,) the orbital energies whose differences
                         e_a - e_i are the zeroth-order diagonal (the
                         fragment-canonical working basis, `FragmentCanonical`)
    dense                the (dim, dim) matrix K, or None (matrix-free)
    apply(x)             K x for x (dim, k), canonical pair basis
    omega                None for an energy-independent K; else the Omega_0
                         K is taken at
    apply_domega(x)      dK/dOmega x at `omega` (read only when omega is set)

THE ORBITALS. The partition reads `nocc`, `pair_labels()`, `to_local` and
`to_canonical` of the localized orbitals. Three functions know how the pairs
are laid out: `pair_count`, `diabat_phase` and `working_basis`. As written
they take the pairs to be the product of one occupied and one virtual set, a
molecule's; an orbital class with another layout registers its own
(`functools.singledispatch`; `src.fragments.kpoint_pairs`, where the pairs are
a sum over k-points of products).

WHAT IS NOT HERE. No nuclear derivatives: those are
`src.gradients.fragment_diabatic`, and their finite-difference reference is
`tests/fragment_diabatic_fd.py`.
"""
from dataclasses import dataclass, field
from functools import singledispatch

import numpy as np
from scipy.linalg import eigh, null_space

from src.Base.numerics.constants import (FRAGMENT_CG_MAX_ITER,
                                         FRAGMENT_DAVIDSON_EXTRA_ROOTS,
                                         FRAGMENT_DAVIDSON_MAX_CYCLE,
                                         FRAGMENT_GUARD_MAX_CYCLE,
                                         FRAGMENT_GUARD_NEWTON_TOL,
                                         FRAGMENT_GUARD_TOL,
                                         FRAGMENT_PHASE_SEED,
                                         FRAGMENT_POLE_MARGIN,
                                         FRAGMENT_POLE_NEWTON_STEPS,
                                         FRAGMENT_PRECONDITIONER_FLOOR,
                                         FRAGMENT_SOLVE_TOL,
                                         FRAGMENT_DENSE_MAX,
                                         FRAGMENT_MATRIX_FREE_DENSE_MAX)
from src.Base.numerical_flags import flag
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel.mpi_grid import lockstep
from src.fragments.checkpoint import digest
from src.SingleReference.LinearResponse.casida import casida_solve
from src.SingleReference.LinearResponse.davidson import run_davidson
from src.Solvers.davidson import solve_symmetric


def dense_limit(operator):
    """Rows up to which a block of `operator` is solved densely:
    FRAGMENT_DENSE_MAX with the matrix at hand, FRAGMENT_MATRIX_FREE_DENSE_MAX
    matrix-free, where forming a block costs one action per row."""
    return (FRAGMENT_DENSE_MAX if operator.dense is not None
            else FRAGMENT_MATRIX_FREE_DENSE_MAX)


@singledispatch
def pair_count(orbitals):
    """n_ov, the electron-hole pairs of the localized orbitals."""
    return orbitals.nocc * orbitals.nvir


def _halves(rotate, orbitals, v):
    v = np.asarray(v, float)
    n_ov = pair_count(orbitals)
    if v.shape[0] == n_ov:
        return rotate(v)
    if v.shape[0] != 2 * n_ov:
        raise ValueError(f'{v.shape[0]} rows is neither n_ov = {n_ov} nor '
                         f'2 n_ov')
    return np.vstack([rotate(v[:n_ov]), rotate(v[n_ov:])])


def to_local(orbitals, v):
    """(dim, k) canonical -> local, a full-BSE vector's X and Y halves alike
    (both carry the pair index ia and rotate the same way)."""
    return _halves(orbitals.to_local, orbitals, v)


def to_canonical(orbitals, v):
    """(dim, k) local -> canonical; the inverse of `to_local`."""
    return _halves(orbitals.to_canonical, orbitals, v)


def split_xy(v, n_ov):
    """(X, Y) of a stacked vector or block; Y = 0 for a Tamm-Dancoff one."""
    v = np.asarray(v, float)
    if v.shape[0] == n_ov:
        return v, np.zeros_like(v)
    return v[:n_ov], v[n_ov:]


@singledispatch
def diabat_phase(orbitals, v):
    """+1 or -1: the sign that makes a^T T b positive, where T = C_occ (X + Y)
    C_vir^T is the AO transition density of the local-basis vector `v` (X
    stacked on Y for the full BSE) and a, b are two fixed generic AO vectors
    drawn from FRAGMENT_PHASE_SEED.

    T does not depend on the local orbitals' signs, order or rotations inside
    a fragment, so the sign survives a local orbital whose own sign symmetry
    leaves to the last bits (ethylene's pi*). a^T T b of generic a and b has
    no zero that symmetry forces, and it changes smoothly with the nuclei.
    a and b are fixed in the Cartesian frame, so the sign follows the
    molecule's orientation and can change only through a zero of a^T T b;
    energies and |couplings| are invariant.
    """
    x, y = split_xy(np.asarray(v, float), orbitals.nocc * orbitals.nvir)
    t = (x + y).reshape(orbitals.nocc, orbitals.nvir)
    a, b = np.random.default_rng(FRAGMENT_PHASE_SEED).standard_normal(
        (2, orbitals.c_occ.shape[0]))
    overlap = float((orbitals.c_occ.T @ a) @ t @ (orbitals.c_vir.T @ b))
    return 1.0 if overlap >= 0.0 else -1.0


class FragmentCanonical:
    """The partition's working basis: each fragment's local occupied and
    virtual orbitals rotated among themselves to diagonalize the
    zeroth-order Fock block (the operator's `eps`: quasiparticle energies for
    GW-BSE, Hartree-Fock ones for ADC(2)).

    The Fock matrix of Pipek-Mezey orbitals is far from diagonal inside a
    fragment, so F_aa - F_ii there is a poor Davidson seed and
    preconditioner. Rotations inside one fragment change no diabatic quantity
    and map every pair block onto itself, so the partition is solved here, on
    the exact zeroth-order diagonal e_a - e_i, and its vectors are returned
    in the local basis.

    The basis does not depend on which local orbitals the localization
    returned inside a fragment (it fixes each fragment's subspace, the
    orbitals inside it only up to a rotation that follows the arithmetic's
    rounding): within a fragment it is the eigenbasis of the Fock block,
    each orbital signed so that its largest coefficient over the mean
    field's orbitals is positive (`mo_vectors`). It is unique where the
    fragment's zeroth-order energies are distinct; a degenerate pair keeps
    a rotation the local orbitals choose.
    """

    def __init__(self, orbitals, eps):
        eps = np.asarray(eps, float)
        n = orbitals.nocc
        self.nocc, self.nvir = n, orbitals.nvir
        self.r_occ, self.e_occ = self._rotate(orbitals.u_occ, eps[:n],
                                              orbitals.occ_labels)
        self.r_vir, self.e_vir = self._rotate(orbitals.u_vir, eps[n:],
                                              orbitals.vir_labels)
        self.v_occ = orbitals.u_occ @ self.r_occ
        self.v_vir = orbitals.u_vir @ self.r_vir

    @staticmethod
    def _rotate(u, eps, labels):
        f = u.T @ (eps[:, None] * u)
        r = np.zeros_like(f)
        e = np.zeros(len(f))
        for k in np.unique(labels):
            idx = np.flatnonzero(labels == k)
            w, v = np.linalg.eigh(f[np.ix_(idx, idx)])
            r[np.ix_(idx, idx)] = v
            e[idx] = w
        # each working orbital's sign: its largest coefficient over the mean
        # field's orbitals positive, whatever local orbitals it came from
        m = u @ r
        top = np.abs(m).argmax(axis=0)
        r *= np.where(m[top, np.arange(m.shape[1])] < 0.0, -1.0, 1.0)[None, :]
        return r, e

    def mo_vectors(self):
        """(occupied, virtual) working orbitals over the mean field's
        orbitals, (nocc, nocc) and (nvir, nvir): what the basis is,
        independently of the local orbitals it was formed from."""
        return self.v_occ, self.v_vir

    def diagonal(self):
        """(n_ov,) e_a - e_i: the zeroth-order part of K, exactly."""
        return (self.e_vir[None, :] - self.e_occ[:, None]).ravel()

    def _pairs(self, x, a, b):
        n_ov = self.nocc * self.nvir
        out = []
        for h in range(x.shape[0] // n_ov):
            z = x[h * n_ov:(h + 1) * n_ov].reshape(self.nocc, self.nvir, -1)
            out.append(np.einsum('ij,jbk,ab->iak', a, z, b,
                                 optimize=True).reshape(n_ov, -1))
        return np.vstack(out)

    def to_local(self, x):
        """(dim, k) working -> local, a full-BSE vector's halves alike."""
        return self._pairs(np.asarray(x, float), self.r_occ, self.r_vir)

    def from_local(self, x):
        """(dim, k) local -> working; the transpose of `to_local`."""
        return self._pairs(np.asarray(x, float), self.r_occ.T, self.r_vir.T)


@singledispatch
def working_basis(orbitals, eps):
    """The basis the partition is solved in, with the members of
    `FragmentCanonical`: `to_local`, `from_local`, `diagonal`, `mo_vectors`."""
    return FragmentCanonical(orbitals, eps)


def flag_numerics(flags, name, text, **detail):
    """Warn `text` and record `detail` under `name` in the dict `flags` (None:
    warn only), and raise the named flag into the `collecting` block in flight
    (`numerical_flags.flag`): the one way a solve of this module that stopped
    short reports it, its last iterate kept (the policy: refuse inputs, warn
    numerics). Called on every rank with rank 0's verdict."""
    if flags is not None:
        flags[name] = dict(detail)
    flag(name, text, RuntimeWarning, stacklevel=3)


def _lowest(apply, diag, n, dim, tol, x0=None, dense_max=FRAGMENT_DENSE_MAX,
            flags=None):
    """(values, vectors) of the n lowest eigenpairs of a symmetric operator:
    dense up to `dense_max` rows (`dense_limit`), above it the shared
    symmetric Davidson, started from `x0` when given and root-driven over
    ranks (`root_driven_solve`). A Davidson that stops short keeps its last
    Ritz pairs and is flagged 'block_eigenpairs_not_converged'
    (`flag_numerics`)."""
    if dim <= dense_max:
        m = apply(np.eye(dim))
        w, v = np.linalg.eigh(0.5 * (m + m.T))
        return w[:n], v[:, :n]

    def solve(act):
        e, x, conv = solve_symmetric(
            lambda v: act(np.reshape(v, (dim, 1)))[:, 0],
            np.asarray(diag, float), nroots=n, x0=x0, tol_residual=tol,
            max_cycle=FRAGMENT_DAVIDSON_MAX_CYCLE, label='fragment diabats')
        return np.asarray(e, float), np.ascontiguousarray(x), bool(np.all(conv))
    w, v, converged = root_driven_solve(solve, apply, dim)
    if not converged:
        flag_numerics(flags, 'block_eigenpairs_not_converged',
                      f'fragment diabats: the block eigenpairs did not '
                      f'converge to {tol}; the last Ritz pairs are kept',
                      tol=float(tol))
    return w, v


def _guard_lowest(apply, diag, dim, x0=None, tol=FRAGMENT_GUARD_TOL,
                  dense_max=FRAGMENT_DENSE_MAX):
    """(theta, x, |r|, converged) for the lowest eigenpair of a symmetric
    operator, as the pole guard needs it: dense up to `dense_max` rows (exact,
    |r| = 0), above it the shared symmetric Davidson, root-driven over ranks.
    It does not raise when the Davidson stops short: theta is then the lowest
    Ritz value, an upper bound to the lowest eigenvalue, and |r| its residual
    norm, which is what the caller's verdict reads."""
    if dim <= dense_max:
        m = apply(np.eye(dim))
        w, v = np.linalg.eigh(0.5 * (m + m.T))
        return float(w[0]), v[:, 0], 0.0, True

    def solve(act):
        def mv(v):
            return act(np.reshape(v, (dim, 1)))[:, 0]
        e, x, conv = solve_symmetric(
            mv, np.asarray(diag, float), nroots=1, x0=x0, tol_residual=tol,
            max_cycle=FRAGMENT_GUARD_MAX_CYCLE,
            label='pole guard', warn_unconverged=False)
        x = np.ascontiguousarray(x[:, 0])
        rnorm = float(np.linalg.norm(mv(x) - e[0] * x))
        return float(e[0]), x, rnorm, bool(conv[0])
    return root_driven_solve(solve, apply, dim)


def _lowest_pencil(apply, diag, n, m, tol, dense_max=FRAGMENT_DENSE_MAX,
                   flags=None):
    """(values, vectors) of the n lowest positive roots of a full BSE on m
    pairs; `apply` acts on stacked (2m, k) blocks, `diag` (m,) estimates A's
    diagonal, and the vectors come stacked (X, Y) with X^T X - Y^T Y = 1.
    Dense up to `dense_max` rows (`dense_limit`), `_casida_davidson` above,
    root-driven over ranks (`root_driven_solve`)."""
    if 2 * m <= dense_max:
        k = apply(np.eye(2 * m))
        k = 0.5 * (k + k.T)
        w, x, y = casida_solve(k[:m, :m], k[:m, m:])
        return w[:n], np.vstack([x[:, :n], y[:, :n]])
    w, v, res = root_driven_solve(
        lambda act: _casida_davidson(act, diag, n, m, tol), apply, 2 * m)
    if res >= tol:
        flag_numerics(flags, 'block_eigenpairs_not_converged',
                      f'fragment diabats: the full-BSE block eigenpairs did '
                      f'not converge to {tol} (residual {res:.2e}); the last '
                      f'Ritz pairs are kept', tol=float(tol), residual=res)
    return w, v


def _batched_cg(apply, rhs, prec, tol, maxiter=FRAGMENT_CG_MAX_ITER,
                flags=None):
    """Conjugate gradients on every column of `rhs` at once, one block action
    per iteration. A column stops once its residual is below tol |rhs|; the
    stopping mask is rank 0's (`lockstep`), so every rank applies the
    operator to the same columns. Columns still above tol after `maxiter`
    keep their last iterate and are flagged 'resolvent_not_converged'
    (`flag_numerics`); a direction of non-positive curvature is a pole of
    Sigma at or below Omega_0, an input the partition cannot take, and is
    refused."""
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = prec(r)
    p = z.copy()
    rz = np.einsum('ij,ij->j', r, z)
    bnorm = np.linalg.norm(rhs, axis=0)
    bnorm[bnorm == 0.0] = 1.0
    active = lockstep(np.linalg.norm(r, axis=0) > tol * bnorm, check=True)
    for _ in range(maxiter):
        if not active.any():
            return x
        idx = np.flatnonzero(active)
        ap = apply(p[:, idx])
        pap = np.einsum('ij,ij->j', p[:, idx], ap)
        # rank 0's verdict, so every rank leaves the loop together
        if lockstep(bool((pap <= 0.0).any())):
            raise ValueError(
                'the resolvent met a direction of non-positive curvature: '
                'K_QQ - Omega_0 S_QQ is not positive definite, so Sigma has '
                'a pole at or below Omega_0. Make the configuration that '
                'comes close an explicit diabat (sites / ct) or lower '
                'Omega_0.')
        alpha = rz[idx] / pap
        x[:, idx] += p[:, idx] * alpha
        r[:, idx] -= ap * alpha
        znew = prec(r[:, idx])
        rz_new = np.einsum('ij,ij->j', r[:, idx], znew)
        p[:, idx] = znew + p[:, idx] * (rz_new / rz[idx])
        rz[idx] = rz_new
        active = lockstep(np.linalg.norm(r, axis=0) > tol * bnorm, check=True)
    flag_numerics(flags, 'resolvent_not_converged',
                  f'resolvent solve did not converge in {maxiter} iterations '
                  f'({int(active.sum())} columns left above {tol}); their last '
                  f'iterate is kept', columns=int(active.sum()), tol=float(tol))
    return x


def _casida_davidson(apply, diag, n, m, tol,
                     max_cycle=FRAGMENT_DAVIDSON_MAX_CYCLE):
    """The n lowest roots of a full BSE on m pairs by the one Casida Davidson
    (`davidson.run_davidson`): its block action is one application of K to
    [x; 0], which returns (A x, B x); its corrections divide by the bare
    quasiparticle diagonal `diag` (the kernel's diagonal is not at hand
    matrix-free, and a projected local partition has no screened one); and
    FRAGMENT_DAVIDSON_EXTRA_ROOTS Ritz pairs are carried above the n asked
    for, since a root just above the last one otherwise leaves the subspace
    at each restart. Returns (Omega, stacked (X, Y), the largest residual
    max |r_X|, |r_Y| of the n roots); one above tol keeps its last Ritz
    pairs (`_lowest_pencil` flags it)."""
    diag = np.asarray(diag, float)

    def apply_ab(z):
        cols = np.ascontiguousarray(z.reshape(len(z), m).T)
        k = apply(np.vstack([cols, np.zeros_like(cols)]))
        return k[:m].T.reshape(z.shape), k[m:].T.reshape(z.shape)

    om, x, y = run_davidson(apply_ab, diag.reshape(1, m), n, tol, max_cycle,
                            None, preconditioner='bare',
                            extra_roots=FRAGMENT_DAVIDSON_EXTRA_ROOTS)
    om, x, y = om[:n], x[:, :n], y[:, :n]
    k = apply(np.vstack([x, y]))
    r_x = k[:m] - x * om                              # A X + B Y - X Omega
    r_y = k[m:] + y * om                              # B X + A Y + Y Omega
    res = np.maximum(np.abs(r_x).max(axis=0), np.abs(r_y).max(axis=0))
    return om, np.vstack([x, y]), float(res.max())


class DiabatProjector:
    """The projector on Q, the complement of the diabats orthogonal in the
    metric: Pi = 1 - P (S P)^+ projects on it along P, and P^+ S P = 1 makes
    Pi idempotent.

    p: (dim, n_p) vectors with P^+ S P = 1, of any origin and in any basis;
    metric: (dim,) the diagonal of S in that basis. Real or complex.
    """

    def __init__(self, p, metric):
        self.p = p
        self.sp = metric[:, None] * p

    def project(self, x):
        """Pi x: the part of a vector in Q."""
        return x - self.p @ (self.sp.conj().T @ x)

    def project_t(self, x):
        """Pi^+ x: the same for what K or S makes of a vector."""
        return x - self.sp @ (self.p.conj().T @ x)


@dataclass
class FragmentPartition:
    """Diabats, A_eff(Omega_0), and the vectors its derivative needs.

    sites: {fragment index: number of site states}; ct: {(hole fragment,
    electron fragment): number of charge-transfer diabats}. Diabats are
    ordered sites first (by fragment), then charge transfer, each block's
    states by energy; `labels` names them. Vectors are (dim, n_p): n_ov rows
    in the Tamm-Dancoff approximation, the stacked (X, Y) for the full BSE.
    """
    operator: object               # a SinglesOperator (module docstring)
    orbitals: object
    omega0: float
    labels: list
    p_local: np.ndarray            # (dim, n_p) diabats, local basis
    y_local: np.ndarray            # (dim, n_p) resolvent vectors, local basis
    a_pp: np.ndarray               # (n_p, n_p) P block of K(Omega_0)
    sigma: np.ndarray              # (n_p, n_p) Sigma(Omega_0)
    dsigma: np.ndarray             # (n_p, n_p) dA_eff/dOmega at Omega_0
    q_lowest: float                # lowest positive eigenvalue on Q
    block_energies: list = field(default_factory=list)
    gaps: np.ndarray = None        # each diabat's gap to its block neighbours
    block_rows: list = field(default_factory=list)   # each diabat's block rows
    # the pole guard's numerical events (the policy: refuse inputs, warn
    # numerics): 'q_lowest_unconverged', the residual and
    # tolerance of a Davidson on Q that stopped short and still decided
    guard_flags: dict = field(default_factory=dict)

    @property
    def tda(self):
        return self.operator.tda

    @property
    def metric(self):
        return self.operator.metric

    @property
    def a_eff(self):
        return self.a_pp + self.sigma

    @property
    def u_local(self):
        """u_a = p_a + y_a: the nuclear derivative of A_eff_ab is u_a^T dK u_b."""
        return self.p_local + self.y_local

    def p_canonical(self):
        return to_canonical(self.orbitals, self.p_local)

    def xy(self, v):
        """(X, Y) halves of a stacked block; Y = 0 in the Tamm-Dancoff case."""
        return split_xy(v, self.operator.n_ov)

    @classmethod
    def build(cls, operator, orbitals, sites, ct=None, omega0=None,
              tol=FRAGMENT_SOLVE_TOL, margin=FRAGMENT_POLE_MARGIN,
              progress=None, checkpoint=None):
        """`progress`, a callable taking one string, hears each stage.
        An energy-dependent operator (`omega` set) is taken at its own
        Omega_0: `omega0` None takes it, any other value is refused.
        `checkpoint`, a `fragments.checkpoint.PartitionCheckpoint`, restores
        the block eigenpairs, the pole guard and the resolvent from files of
        the same problem and saves what it has to solve (a stage that raised
        a numerical flag is not saved)."""
        say = progress if progress is not None else (lambda msg: None)
        ct = {} if ct is None else dict(ct)
        if orbitals.nocc != operator.nocc:
            raise ValueError('orbitals and operator disagree on nocc')
        if operator.omega is not None:
            if omega0 is None:
                omega0 = float(operator.omega)
            elif float(omega0) != float(operator.omega):
                raise ValueError(
                    f'the operator is K(Omega) at Omega = {operator.omega!r} '
                    f'Ha; omega0 = {omega0!r} asks for another energy: build '
                    f'the operator at that Omega_0')
        hole, elec = orbitals.pair_labels()
        tda, n_ov, dim = operator.tda, operator.n_ov, operator.dim
        sig = operator.metric

        # every solve below runs in the fragment-canonical working basis
        # (`FragmentCanonical`); p and y return to the local basis at the end
        work = working_basis(orbitals, operator.eps)

        def k_loc(x):
            x = to_canonical(orbitals, work.to_local(x))
            return work.from_local(to_local(orbitals, operator.apply(x)))

        d_ov = work.diagonal()
        dense_max = dense_limit(operator)
        diag = d_ov if tda else np.concatenate([d_ov, d_ov])

        if checkpoint is not None:
            checkpoint.bind(operator, orbitals, operator.eps, sites, ct,
                            dict(tol=tol, margin=margin, dense_max=dense_max),
                            work)

        blocks = [((k, k), n, f'site {k}') for k, n in sorted(sites.items())]
        blocks += [((k, l), n, f'ct {k}->{l}') for (k, l), n in
                   sorted(ct.items())]
        p_cols, labels, block_energies, gaps, block_rows = [], [], [], [], []
        guard_flags = {}
        for ib, ((k, l), n, name) in enumerate(blocks):
            idx = np.flatnonzero((hole == k) & (elec == l))
            if idx.size < n:
                raise ValueError(f'{name}: block has {idx.size} pairs, '
                                 f'{n} states asked for')
            rows = idx if tda else np.concatenate([idx, idx + n_ov])

            def block_apply(x, rows=rows):
                full = np.zeros((dim, x.shape[1]))
                full[rows] = x
                return k_loc(full)[rows]
            n_get = min(n + 1, idx.size)
            stage = f'block_{ib}'
            here = dict(name=name, n=n, n_get=n_get, rows=int(idx.size))
            saved = (None if checkpoint is None
                     else checkpoint.load(stage, **here))
            if saved is not None:
                w, v = saved['w'], saved['v']
                say(f'{name}: restored from the checkpoint')
            else:
                before = dict(guard_flags)
                if tda:
                    w, v = _lowest(block_apply, d_ov[idx], n_get, idx.size,
                                   tol, dense_max=dense_max,
                                   flags=guard_flags)
                else:
                    w, v = _lowest_pencil(block_apply, d_ov[idx], n_get,
                                          idx.size, tol, dense_max=dense_max,
                                          flags=guard_flags)
                w, v = lockstep((np.asarray(w, float),
                                 np.ascontiguousarray(v)), check=True)
                if checkpoint is not None and guard_flags == before:
                    checkpoint.save(stage, extra=here, w=w, v=v)
            for s in range(n):
                others = np.delete(w, s)
                gaps.append(float(np.abs(others - w[s]).min())
                            if others.size else np.inf)
                col = np.zeros(dim)
                col[rows] = v[:, s]
                # the phase is the transition density's (`diabat_phase`),
                # whatever basis the block was solved in
                col *= diabat_phase(orbitals, work.to_local(col[:, None])[:, 0])
                p_cols.append(col)
                labels.append(f'{name}.{s}')
                block_rows.append(rows)
            block_energies.append((name, w[:n]))
            say(f'{name}: {idx.size} pairs, lowest {np.round(w[:n], 6)} Ha')
        p = np.array(p_cols).T
        kp = k_loc(p)
        a_pp = p.T @ kp
        a_pp = 0.5 * (a_pp + a_pp.T)
        if omega0 is None:
            # the mean of each site's lowest state: with two states per site
            # the mean of all sits between the two bands, next to whichever
            # stayed in Q
            omega0 = float(np.mean([e[0] for name, e in block_energies
                                    if name.startswith('site')]))

        # Q is the complement of the diabats orthogonal in the metric
        q_space = DiabatProjector(p, sig)
        sp, proj, proj_t = q_space.sp, q_space.project, q_space.project_t

        def shifted(x, om):
            """Pi^T (K - om S) Pi x: the Q block of the pencil at om."""
            px = proj(x)
            return proj_t(k_loc(px) - om * sig[:, None] * px)

        # what the guard and the resolvent depend on beyond the problem's key
        solved = dict(omega0=float(omega0), p=digest(p))
        saved = (None if checkpoint is None
                 else checkpoint.load('guard', **solved))
        if saved is not None:
            q_low = float(saved['q_low'])
            say('pole guard on Q: restored from the checkpoint')
        else:
            say(f'pole guard on Q ({dim} rows), Omega_0 = {omega0:.6f} Ha')
            before = dict(guard_flags)
            q_low = lockstep(float(cls._q_lowest(
                k_loc, shifted, proj, sig, sp, diag, dim, tda, omega0, margin,
                tol, dense_max, say=say, flags=guard_flags)))
            if checkpoint is not None and guard_flags == before:
                checkpoint.save('guard', extra=solved, q_low=q_low)
        say(f'lowest positive eigenvalue on Q {q_low:.6f} Ha')
        if not omega0 < q_low - margin:
            raise ValueError(
                f'Omega_0 = {omega0:.6f} Ha is not below the lowest positive '
                f'eigenvalue on Q ({q_low:.6f} Ha) by the margin {margin}: '
                f'Sigma has a pole there. Make the configuration that comes '
                f'close an explicit diabat (sites / ct) or lower Omega_0.')

        rhs = -proj_t(kp)                   # Pi^T (K - Omega_0 S) y = -Pi^T K p
        saved = (None if checkpoint is None
                 else checkpoint.load('resolvent', **solved))
        before = dict(guard_flags)
        if saved is not None:
            y = saved['y']
            say('resolvent: restored from the checkpoint')
        elif dim <= dense_max:
            # + p p^T fills the null space Pi leaves, without touching the
            # solution: the right-hand side is orthogonal to p
            m = shifted(np.eye(dim), omega0) + p @ p.T
            y = proj(np.linalg.solve(0.5 * (m + m.T), rhs))
        else:
            prec_d = np.maximum(diag - omega0 * sig,
                                FRAGMENT_PRECONDITIONER_FLOOR)
            say(f'resolvent: {rhs.shape[1]} columns, batched conjugate gradients')
            # Pi D^-1 Pi^T: symmetric, and positive on the range the
            # residuals live in
            y = proj(_batched_cg(lambda x: shifted(x, omega0), rhs,
                                 lambda x: proj(proj_t(x) / prec_d[:, None]),
                                 tol, flags=guard_flags))
        y = lockstep(np.ascontiguousarray(y), check=True)
        if (checkpoint is not None and saved is None
                and guard_flags == before):
            checkpoint.save('resolvent', extra=solved, y=y)
        sigma = -rhs.T @ y                          # p_a^T K y_b
        sigma = 0.5 * (sigma + sigma.T)
        dsigma = -(y.T @ (sig[:, None] * y))
        if operator.omega is not None:
            # the fold's own slope: + u^T dK/dOmega u (module docstring)
            u = p + y
            du = work.from_local(to_local(orbitals, operator.apply_domega(
                to_canonical(orbitals, work.to_local(u)))))
            dk = u.T @ du
            dsigma = dsigma + 0.5 * (dk + dk.T)
        p, y = work.to_local(p), work.to_local(y)
        return cls(operator=operator, orbitals=orbitals, omega0=float(omega0),
                   labels=labels, p_local=p, y_local=y, a_pp=a_pp,
                   sigma=sigma, dsigma=dsigma, q_lowest=q_low,
                   block_energies=block_energies, gaps=np.array(gaps),
                   block_rows=block_rows, guard_flags=guard_flags)

    @staticmethod
    def _q_lowest(k_loc, shifted, proj, sig, sp, diag, dim, tda, omega0,
                  margin, tol, dense_max=FRAGMENT_DENSE_MAX, say=None,
                  flags=None):
        """The lowest positive eigenvalue of the pencil on Q.

        Through H(om) = Pi^T (K - om S) Pi + c (S p)(S p)^T, whose lowest
        eigenvalue is positive exactly when K_QQ - om S_QQ is positive definite
        (the second term lifts P and vanishes on Q). Tamm-Dancoff: H(0)'s
        lowest eigenvalue is the answer. Full BSE: dense, the pencil on an
        explicit Q basis; iteratively, H(Omega_0 + margin) is checked
        positive -- the guard itself -- and Newton on its lowest eigenvalue,
        d mu / d om = -(Pi x)^T S (Pi x), locates the eigenvalue.

        A Davidson that stops short of FRAGMENT_GUARD_TOL still decides when
        its Ritz value theta (an upper bound to the lowest eigenvalue) and
        residual |r| allow it: theta below the test point is a refusal, theta
        above it by more than |r| a pass, with a warning, and the returned
        value is the estimate from that one solve. Otherwise it raises.
        `flags`, a dict, receives such a pass as 'q_lowest_unconverged'
        (FragmentPartition.guard_flags).
        """
        say = say if say is not None else (lambda msg: None)
        if not tda and dim <= dense_max:
            q = null_space(sp.T)
            kq = q.T @ k_loc(q)
            mq = q.T @ (sig[:, None] * q)
            mu = eigh(0.5 * (mq + mq.T), 0.5 * (kq + kq.T), eigvals_only=True)
            return float(1.0 / mu.max())

        def lowest(om, x0=None):
            big = float(np.abs(diag).max()) + abs(om)

            def h(x):
                return shifted(x, om) + big * (sp @ (sp.T @ x))
            return _guard_lowest(h, diag - om * sig
                                 + big * (sp ** 2).sum(axis=1), dim, x0=x0,
                                 tol=max(tol, FRAGMENT_GUARD_TOL),
                                 dense_max=dense_max)

        def short(theta, rnorm, test):
            """The verdict of a Davidson that stopped short at `test`:
            'below' (certain), 'above' (theta - |r| clears it) or raise."""
            if theta < test:
                return 'below'
            if theta - rnorm > test:
                flag_numerics(
                    flags, 'q_lowest_unconverged',
                    f'pole guard: the Davidson on Q stopped at |r| = '
                    f'{rnorm:.1e} above {max(tol, FRAGMENT_GUARD_TOL):.0e}; '
                    f'its Ritz value {theta:.6f} clears {test:.6f} by more '
                    'than the residual, and the resolvent checks positive '
                    'definiteness again', residual=float(rnorm),
                    tol=float(max(tol, FRAGMENT_GUARD_TOL)))
                return 'above'
            raise RuntimeError(
                f'pole guard: the Davidson on Q stopped at Ritz value '
                f'{theta:.6f}, |r| = {rnorm:.1e}, which cannot decide against '
                f'{test:.6f}')

        if tda:
            theta, _, rnorm, conv = lowest(0.0)
            say(f'pole guard: lowest on Q {theta:.6f} Ha, |r| {rnorm:.1e}, '
                f'converged {conv}')
            if not conv:
                short(theta, rnorm, omega0 + margin)
            return theta
        om = omega0 + margin
        mu, x, rnorm, conv = lowest(om)
        say(f'pole guard: lowest of the shifted pencil at {om:.6f} Ha is '
            f'{mu:.3e}, |r| {rnorm:.1e}, converged {conv}')
        # an unconverged pass takes one Newton estimate and no further
        # solve: the verdict is decided, the value only reported
        solve_on = conv or short(mu, rnorm, 0.0) == 'below'
        # The sign of mu at Omega_0 + margin decides the guard; Newton,
        # each Davidson warm-started from the last eigenvector, locates the
        # eigenvalue a refusal names. mu and x are rank 0's
        # (`root_driven_solve`), and so are the slope and the stop, so every
        # rank runs the same steps.
        for _ in range(FRAGMENT_POLE_NEWTON_STEPS):
            px = proj(x[:, None])[:, 0]
            slope = lockstep(-float(px @ (sig * px)))
            if slope >= 0.0:
                break
            step = -mu / slope
            om += step
            if not solve_on:
                break
            mu, x, rnorm, conv = lowest(om, x)
            if lockstep(bool(abs(step) < FRAGMENT_GUARD_NEWTON_TOL)):
                break
            if not conv:
                # Newton only sharpens the reported value; an unconverged
                # step ends it at the last estimate
                say(f'pole guard: Newton stopped at {om:.6f} Ha, |r| '
                    f'{rnorm:.1e}')
                break
        else:
            flag_numerics(flags, 'pole_guard_newton_not_converged',
                          f'pole guard: Newton on the shifted pencil took '
                          f'{FRAGMENT_POLE_NEWTON_STEPS} steps without its '
                          f'step falling below {FRAGMENT_GUARD_NEWTON_TOL}; the '
                          f'last estimate {om:.6f} Ha is reported',
                          omega=float(om))
        return om
