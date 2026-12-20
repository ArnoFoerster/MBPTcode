"""STEOM-type G0W0: the line-wise Bloch decoupling of the quasi-boson G0W0
problem on a window of orbitals, and the static quasiparticle Hamiltonian it
gives, on a boson basis whose size grows linearly with the system.

The quasi-boson G0W0 problem (`quasi_boson.QPqb`; Dyson scale, holes
negative) couples the orbitals p to orbital-plus-boson satellites
kappa = (k, S) with couplings W_{p,kappa} = W^S_pk and satellite energies

    d_(k,S) = eps_k - Omega_S (k occupied),  eps_k + Omega_S (k virtual).

The ground-state transformation removes the opposite-ordering satellites
(a particle coupled to a hole satellite, a hole to a particle one) at second
order. What they leave is a static one-body term at the row orbital's
reference energy (`opposite_ordering`),

    h^T_ab = sum_(k occ, S) W^S_ak W^S_kb / (eps_a - d_(k,S))   (a, b virtual)
    h^T_ij = sum_(c vir, S) W^S_ic W^S_cj / (eps_i - d_(c,S))   (i, j occupied),

zero between occupied and virtual orbitals. Each line then couples only to its
own satellites: the hole line (occupied orbitals) to the hole satellites
(k occupied), the particle line (virtual orbitals) to the particle ones
(k virtual), with the one-body part f = F + h^T on its own block of F (the
occupied-virtual block of F is left out). F = diag(eps) + <p|Sigma_x - v_xc|q>.

WINDOW. Each orbital u of a line has a weight w_u from its distance to the
line's frontier reference energy, x_u = eps_HOMO - eps_u (holes), eps_u -
eps_LUMO (particles) (`SmoothWindow`; core 0, buffer 2 eV):

    w = 1 (x <= core),  1 - (6 t^5 - 15 t^4 + 10 t^3), t = (x - core)/buffer,
    0 (x >= core + buffer),

twice continuously differentiable in eps. The orbitals P of nonzero weight
are decoupled from the line's satellites by the weighted Bloch (Riccati)
equation

    X = M o (f_PP + W_P S_B),  M_ut = w_u (u != t), 1 (u = t),
    S_(kappa, m) = sum_m' [B G]_(kappa, m') r^{-1}_(m', .)

in the eigenbasis X = r diag(lam) r^{-1}, B = W_P^T r and G_(kappa, m) = 1 /
(lam_m - d_kappa). On the core (every w = 1) it is the exact Bloch equation;
an orbital at w = 0 drops out of every other column's equation. It is solved
by Newton from the static block (`bloch_window`); the step operator splits
over the eigen-columns into blocks of size n_P, solved densely for small
windows and by GMRES on their action for large ones (all n_P^2 elements at
once where weights are below 1; there S_B is solved row by row through the
Schur form of X, `row_solve`, never through its eigenvectors). Every column q of the line mixes its Bloch
amplitudes with first-order ones at one energy mu in the gap,

    S_(k,S),q = w_q S_B,(k,S),q + (1 - w_q) W^S_kq / (mu - d_(k,S)),

mu the mean of the softmax energies (`soft_extreme`, tau 0.25 eV) of the
hole line's top and the particle line's bottom eigenvalues of X, so no
denominator vanishes while the gap is open. The quasiparticle Hamiltonian of
a line is f + W S over all its orbitals (`line_hamiltonian`); there is none
between the lines. The amplitudes the neutral kernel takes
(`LineHamiltonian.amplitudes`) mix the same way with the zero-energy-transfer
ones, w_q S_B + (1 - w_q) W^S_kq / (+-Omega_S). An index window P (weight 1
on P, 0 elsewhere, mu at the extreme eigenvalues) is the same construction
with a step in place of the smooth weight; the tests use it as a check.

The bosons are a `ProjectedBosons`: energies Omega_S and a factor rho with
W^S_pq = sqrt(2) sum_K B^K_pq rho^S_K, B the three-index factors. Three
sources give one:

  from_subspace   the grid-subspace RPA of `LinearResponse.space_time_subspace`
                  (space-time vectors), rho = R (xi + eta); n_S <= M ~ 14 n;
  from_auxiliary  AB-G0W0 (`auxiliary_bosons`), rho = C_ov C_ab (X+Y);
  from_dense      every RPA mode of `QPqb` with its couplings as they are (the
                  validation reference; n_S = ov).

Cost with n_S ~ N: h^T o v^2 n_S + o^2 v n_S, the window couplings
n_P n n_aux n_S, one Newton step n n_S n_P^2 (GMRES columns), the line
Hamiltonians o^3 n_S + v^3 n_S, all streamed over the internal orbital k (no
(n, n, n_S) array). No energy denominator is factorized; the interval in
which every denominator of a column has one sign is reported
(`laplace_interval`).

`bloch_window` with sector=None decouples every satellite from the window at
once (the full upfolded problem), which the tests use as an exactness check.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from src.Base.numerics.constants import HARTREE_TO_EV

#: Newton on the window stops below this max|residual| (Ha)
BLOCH_CONV_TOL = 1e-12
#: Newton steps before continuation in the coupling strength takes over
BLOCH_MAX_ITER = 50
#: Newton steps at one coupling strength of the continuation
BLOCH_CONTINUATION_ITER = 25
#: largest and smallest step in the coupling strength of the continuation
BLOCH_CONTINUATION_STEP = 0.05
BLOCH_CONTINUATION_MIN_STEP = 1e-4
#: a coupling counts for the significant gap above this fraction of the root's norm
BLOCH_GAP_COUPLING = 1e-4
#: windows up to this size solve each Newton column densely (n_Q n_P^2 per
#: column); larger ones by GMRES on the operator's action (n_Q n_P per product),
#: so that a window growing with the system stays at n_Q n_P^2 per step
BLOCH_DENSE_NEWTON_MAX = 16
#: relative residual of a GMRES Newton column, and its iteration cap
BLOCH_KRYLOV_RTOL = 1e-12
BLOCH_KRYLOV_MAXITER = 200
#: internal orbitals per block of the streamed sums over satellites
FBAR_K_BLOCK = 16


# --------------------------------------------------------------------- bosons
#: the smooth window (`SmoothWindow`): an orbital within STEOM_WINDOW_CORE
#: of its line's frontier energy is decoupled exactly, the weight falls to zero
#: over the next STEOM_WINDOW_BUFFER, and mu is the softmax average of each
#: line's window energies at temperature STEOM_MU_TAU (Ha)
STEOM_WINDOW_CORE = 0.0
STEOM_WINDOW_BUFFER = 2.0 / HARTREE_TO_EV
STEOM_MU_TAU = 0.25 / HARTREE_TO_EV


@dataclass(frozen=True)
class SmoothWindow:
    """The energy window of the STEOM decoupling (module docstring, WINDOW).

    core, buffer (Ha): an orbital at distance x from its line's frontier
    reference energy (eps_HOMO - eps_i on the hole line, eps_a - eps_LUMO on the
    particle line) has weight w = 1 for x <= core, the quintic smoothstep
    1 - (6 t^5 - 15 t^4 + 10 t^3), t = (x - core) / buffer, inside the buffer,
    and 0 beyond. tau (Ha): the temperature of the softmax mu; None takes each
    line's extreme window energy."""
    core: float = STEOM_WINDOW_CORE
    buffer: float = STEOM_WINDOW_BUFFER
    tau: Optional[float] = STEOM_MU_TAU

    def distances(self, eps, nocc):
        eps = np.asarray(eps, float)
        return np.concatenate([eps[nocc - 1] - eps[:nocc], eps[nocc:] - eps[nocc]])

    def weights(self, eps, nocc):
        """(w, dw/dx) per orbital."""
        t = (self.distances(eps, nocc) - self.core) / self.buffer
        tc = np.clip(t, 0.0, 1.0)
        inside = (t > 0.0) & (t < 1.0)
        slope = np.where(inside, -30.0 * tc ** 2 * (1.0 - tc) ** 2 / self.buffer, 0.0)
        return 1.0 - tc ** 3 * (10.0 - 15.0 * tc + 6.0 * tc ** 2), slope


def window_weights(window, eps, nocc):
    """(w, dw/dx, tau) of a `SmoothWindow`, or of an index window P: weight 1 on
    P, 0 elsewhere, no slope, mu at the extreme window energies (tau None)."""
    if isinstance(window, SmoothWindow):
        return (*window.weights(eps, nocc), window.tau)
    w = np.zeros(len(eps))
    w[np.asarray(window, int)] = 1.0
    return w, np.zeros(len(eps)), None


def soft_extreme(lam, sign, tau):
    """(e, de/dlam): the softmax average sum_k p_k lam_k, p = softmax(sign lam /
    tau), of a line's window energies (sign +1: the top, holes; -1: the bottom,
    particles); tau None: the extreme itself."""
    lam = np.asarray(lam, float)
    if tau is None:
        k = int(np.argmax(sign * lam))
        g = np.zeros_like(lam)
        g[k] = 1.0
        return float(lam[k]), g
    z = sign * (lam - lam[int(np.argmax(sign * lam))]) / tau
    pk = np.exp(z) / np.sum(np.exp(z))
    e = float(pk @ lam)
    return e, pk * (1.0 + sign * (lam - e) / tau)


@dataclass(frozen=True)
class ProjectedBosons:
    """Boson energies and couplings of the quasi-boson G0W0 matrix.

    eps (n,), nocc, F (n, n): the reference energies and the static one-body
    matrix diag(eps) + <Sigma_x - v_xc>. omega (n_S,). Couplings either as the
    factor pair (coeff_df (n_aux, n, n), rho (n_aux, n_S)), W^S_pq =
    sqrt(2) B_pq . rho^S, or explicit (wnu (n, n, n_S)). record: where the
    bosons came from."""
    eps: np.ndarray
    nocc: int
    F: np.ndarray
    omega: np.ndarray
    rho: Optional[np.ndarray] = None
    coeff_df: Optional[np.ndarray] = None
    wnu: Optional[np.ndarray] = None
    record: dict = field(default_factory=dict)

    def __post_init__(self):
        if (self.wnu is None) == (self.rho is None or self.coeff_df is None):
            raise ValueError('ProjectedBosons needs either wnu or both coeff_df and rho')

    @property
    def norb(self):
        return len(self.eps)

    @property
    def nbos(self):
        return self.omega.size

    def satellites(self, k):
        """d_(k,S), (len(k), n_S): the satellite energies of internal orbitals k."""
        k = np.atleast_1d(k)
        sign = np.where(k < self.nocc, 1.0, -1.0)
        return self.eps[k][:, None] - sign[:, None] * self.omega[None, :]

    def couplings(self, rows, cols=None):
        """W^S_pk, (len(rows), len(cols), n_S); cols defaults to every orbital."""
        rows = np.atleast_1d(rows)
        cols = np.arange(self.norb) if cols is None else np.atleast_1d(cols)
        if self.wnu is not None:
            return self.wnu[np.ix_(rows, cols)]
        b = self.coeff_df[:, rows][:, :, cols]                     # (K, r, c)
        naux = b.shape[0]
        out = np.sqrt(2.0) * (b.reshape(naux, -1).T @ self.rho)
        return out.reshape(len(rows), len(cols), self.nbos)

    def laplace_interval(self):
        """(lo, hi): the energies e at which e - d_(k,S) has one sign over every
        hole satellite (e > lo) and every particle satellite (e < hi)."""
        om1 = float(self.omega.min())
        return (float(self.eps[self.nocc - 1]) - om1, float(self.eps[self.nocc]) + om1)

    # -- constructors -----------------------------------------------------
    @classmethod
    def from_subspace(cls, eps, nocc, F, coeff_df, spectrum):
        """From a `space_time_subspace.SubspaceSpectrum` of RPA screening on the
        same factors: rho = R (xi + eta)."""
        rho = spectrum.hartree @ (spectrum.xi + spectrum.eta)
        return cls(np.asarray(eps, float), int(nocc), np.asarray(F, float),
                   np.asarray(spectrum.omega, float), rho=rho, coeff_df=coeff_df,
                   record=dict(source='subspace', **spectrum.record))

    @classmethod
    def from_auxiliary(cls, eps, nocc, F, coeff_df, n_bosons=None):
        """AB-G0W0 bosons (`auxiliary_bosons`) on the factors coeff_df."""
        from src.SingleReference.GW.auxiliary_bosons import ab_basis, ab_bosons
        eps = np.asarray(eps, float)
        naux = coeff_df.shape[0]
        c_ov = np.ascontiguousarray(coeff_df[:, :nocc, nocc:]).reshape(naux, -1)
        d = (eps[nocc:][None, :] - eps[:nocc][:, None]).ravel()
        c_ab = ab_basis(c_ov, n_bosons=n_bosons)
        om, xy = ab_bosons(c_ov, d, c_ab)
        return cls(eps, int(nocc), np.asarray(F, float), np.asarray(om, float),
                   rho=(c_ov @ c_ab) @ xy, coeff_df=coeff_df,
                   record=dict(source='auxiliary', nbos=int(om.size)))

    @classmethod
    def from_dense(cls, qp, F):
        """Every RPA mode of a `QPqb`, its couplings Wnu as they are."""
        return cls(qp.eps, qp.nocc, np.asarray(F, float), qp.omega, wnu=qp.Wnu,
                   record=dict(source='dense', nbos=int(qp.omega.size)))


def static_fock(mf, mol):
    """F = diag(eps) + <p|Sigma_x - v_xc|q> on the mean field's orbitals
    (`qp_solve.static_exchange_mean_field_matrix`, zero on HF)."""
    from src.SingleReference.GW.qp_solve import static_exchange_mean_field_matrix
    return np.diag(mf.mo_energy) + static_exchange_mean_field_matrix(mf, mol)


def subspace_bosons(mf, mol, numerics, F=None, points_file=None):
    """`ProjectedBosons` of a closed-shell mean field from the grid-subspace RPA
    numerics.isdf names, on the mean field's own DF factors."""
    from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
    from src.SingleReference.LinearResponse.space_time_subspace import subspace_solution
    nocc = mol.nelectron // 2
    eps = np.asarray(mf.mo_energy, float)
    coeff = get_density_fitting_coefficients(mol, mf)
    spectrum = subspace_solution(mol, mf.mo_coeff, eps, nocc, coeff, None, numerics,
                                 points_file=points_file)
    F = static_fock(mf, mol) if F is None else F
    return ProjectedBosons.from_subspace(eps, nocc, F, coeff, spectrum)


# --------------------------------------------------------------------- outside the window
def window_assignment(bloch):
    """{orbital: eigenvalue of H_PP whose right eigenvector weighs most on it}."""
    return {int(p): float(bloch.lam[int(np.argmax(np.abs(bloch.r[m])))].real)
            for m, p in enumerate(bloch.P)}


# --------------------------------------------------------------------- Bloch on the window
@dataclass
class WindowBloch:
    """The Bloch solution on the window P.

    H (n_P, n_P) the decoupled block; ks the internal orbitals of the
    satellites it was decoupled from; S (len(ks), n_S, n_P) its amplitudes
    S_((k,S), m); lam, r, rinv its eigen-decomposition; niter, residual,
    history of the Newton solve (continuation steps where it was needed);
    p_weight (each root's weight on the window), gap_significant and gap_all
    (its smallest distance to a satellite it couples to, and to any), H_dc
    (the des Cloizeaux Hermitian form of the block)."""
    P: np.ndarray
    ks: np.ndarray
    H: np.ndarray
    S: np.ndarray
    lam: np.ndarray
    r: np.ndarray
    rinv: np.ndarray
    niter: int
    residual: float
    history: list
    p_weight: np.ndarray
    gap_significant: np.ndarray
    gap_all: np.ndarray
    H_dc: np.ndarray
    continuation_steps: int = 0


def _sigma(H, WP, d):
    lam, r = np.linalg.eig(H)
    rinv = np.linalg.inv(r)
    G = 1.0 / (lam[None, :] - d[:, None])                         # (nQ, nP)
    B = WP.T @ r                                                  # (nQ, nP)
    S = (B * G) @ rinv
    return WP @ S, S, lam, r, rinv, G, B


def _newton(H0, FPP, WP, d, continuation=False):
    """Newton on R(H) = F_PP + Sigma(H) - H from H0, to BLOCH_CONV_TOL, in at
    most BLOCH_MAX_ITER steps (BLOCH_CONTINUATION_ITER inside a continuation)."""
    tol = BLOCH_CONV_TOL
    max_iter = BLOCH_CONTINUATION_ITER if continuation else BLOCH_MAX_ITER
    H = np.array(H0, dtype=complex)
    nP = H.shape[0]
    I = np.eye(nP)
    hist = []
    for it in range(max_iter + 1):
        Sig, S, lam, r, rinv, G, B = _sigma(H, WP, d)
        R = FPP + Sig - H
        res = float(np.max(np.abs(R)))
        hist.append(res)
        if res < tol or (res < 1e3 * tol and len(hist) > 3 and res > 0.5 * min(hist[:-1])):
            return H, (S, lam, r, rinv, G, B), it, res, hist
        if it == max_iter:
            raise RuntimeError(f'Bloch Newton not converged: {hist}')
        Rt = rinv @ R @ r
        A = (rinv @ WP).T                                         # (nQ, nP)
        BG = B * G
        E = np.empty_like(Rt)
        for n in range(nP):
            E[:, n] = _newton_column(A, G[:, n], BG, Rt[:, n], I)
        dH = r @ E @ rinv
        step = 1.0
        for _ in range(8):
            Hn = H + step * dH
            Rn = FPP + _sigma(Hn, WP, d)[0] - Hn
            if np.max(np.abs(Rn)) < res or step < 1e-2:
                break
            step *= 0.5
        H = Hn
    raise AssertionError('unreachable')


def row_solve(A, d, R):
    """Y with Y_k (A - d_k I) = R_k for every row k: A (n_P, n_P), d (n_Q,), R
    (n_Q, n_P). Through the complex Schur form A = Z T Z^H, one triangular
    solve per row (n_Q n_P^2 in all), no eigenvector inverse: stable where A
    has nearly equal eigenvalues. Real where A, d and R are."""
    from scipy.linalg import schur
    T, Z = schur(np.asarray(A, dtype=complex), output='complex')
    V = np.asarray(R) @ Z
    U = np.empty(V.shape, dtype=complex)
    for j in range(T.shape[0]):
        U[:, j] = (V[:, j] - U[:, :j] @ T[:j, j]) / (T[j, j] - d)
    Y = U @ Z.conj().T
    real = not (np.iscomplexobj(A) or np.iscomplexobj(R) or np.iscomplexobj(d))
    return Y.real if real else Y


def _newton_weighted(H0, FPP, WP, d, M, continuation=False):
    """Newton on R(X) = M o (F_PP + W_P S_B(X)) - X, the weighted Bloch
    equation, from H0, S_B row by row (s_k (X - d_k) = W_k^T, `row_solve`):
    the step solves dX - M o (W_P dS(dX)) = R on all n_P^2 elements, dS_k =
    -(S_B dX)_k (X - d_k)^-1, by GMRES on its action (dense where GMRES does
    not converge)."""
    tol = BLOCH_CONV_TOL
    max_iter = BLOCH_CONTINUATION_ITER if continuation else BLOCH_MAX_ITER
    X = np.array(H0, dtype=complex)
    nP = X.shape[0]
    hist = []

    def residual(X):
        S = row_solve(X, d, WP.T.astype(complex))
        return M * (FPP + WP @ S) - X, S

    R, S = residual(X)
    for it in range(max_iter + 1):
        res = float(np.max(np.abs(R)))
        hist.append(res)
        if res < tol or (res < 1e3 * tol and len(hist) > 3 and res > 0.5 * min(hist[:-1])):
            lam, r = np.linalg.eig(X)
            rinv = np.linalg.inv(r)
            G = 1.0 / (lam[None, :] - d[:, None])
            return X, (S, lam, r, rinv, G, WP.T @ r), it, res, hist

        def jac(v, X=X, S=S):
            dX = v.reshape(nP, nP)
            dS = row_solve(X, d, -(S @ dX))
            return (dX - M * (WP @ dS)).ravel()

        op = LinearOperator((nP * nP, nP * nP), matvec=jac, dtype=complex)
        e, info = gmres(op, R.ravel(), rtol=BLOCH_KRYLOV_RTOL, atol=0.0, restart=nP * nP,
                        maxiter=BLOCH_KRYLOV_MAXITER)
        if info != 0:
            J = np.column_stack([jac(c) for c in np.eye(nP * nP, dtype=complex)])
            e = np.linalg.solve(J, R.ravel())
        dX = e.reshape(nP, nP)
        step = 1.0
        for _ in range(8):
            Xn = X + step * dX
            Rn, Sn = residual(Xn)
            if np.max(np.abs(Rn)) < res or step < 1e-2:
                break
            step *= 0.5
        X, R, S = Xn, Rn, Sn
        if it == max_iter:
            break
    raise RuntimeError(f'weighted Bloch Newton not converged: {hist}')


def _newton_column(A, g, BG, rhs, I):
    """e solving (1 + A^T diag(g) BG) e = rhs, the Newton block of one
    eigen-column: dense up to BLOCH_DENSE_NEWTON_MAX window orbitals, else
    GMRES on its action, with the dense solve where GMRES does not converge."""
    nP = rhs.size
    if nP > BLOCH_DENSE_NEWTON_MAX:
        op = LinearOperator((nP, nP), matvec=lambda v: v + A.T @ (g * (BG @ v)),
                            dtype=np.result_type(A, BG, rhs))
        e, info = gmres(op, rhs, rtol=BLOCH_KRYLOV_RTOL, atol=0.0, restart=nP,
                        maxiter=BLOCH_KRYLOV_MAXITER)
        if info == 0:
            return e
    return np.linalg.solve(I + A.T @ (g[:, None] * BG), rhs)


#: the satellites each line couples to
SECTORS = ('hole', 'particle')


def sector_orbitals(bosons, sector):
    """The orbitals of a line, which are also the internal orbitals of its
    satellites: occupied for 'hole', virtual for 'particle', all for None."""
    if sector is None:
        return np.arange(bosons.norb)
    if sector not in SECTORS:
        raise ValueError(f'sector={sector!r}: one of {SECTORS} or None')
    return (np.arange(bosons.nocc) if sector == 'hole'
            else np.arange(bosons.nocc, bosons.norb))


def bloch_window(bosons, P, sector=None, F=None, continuation=True, M=None):
    """`WindowBloch` on the orbitals P with the one-body matrix F (default
    bosons.F), decoupled from the satellites of `sector` (None: every
    satellite). Newton from the static block; where it fails, continuation in
    the coupling strength alpha W from H = F_PP. M (n_P, n_P): the weight mask
    of a smooth window, H = M o (F_PP + W_P S) (module docstring, WINDOW);
    None: every weight 1."""
    P = np.asarray(P)
    ks = sector_orbitals(bosons, sector)
    nS = bosons.nbos
    F = bosons.F if F is None else F
    WP = bosons.couplings(P, ks).reshape(P.size, ks.size * nS)    # (nP, nQ)
    d = bosons.satellites(ks).ravel()                             # kappa = k nS + S
    FPP = F[np.ix_(P, P)]
    Sst = WP.T / (bosons.eps[P][None, :] - d[:, None])
    steps = 0
    if M is None:
        newton = _newton
        H0 = FPP + WP @ Sst
    else:
        def newton(H, FPP, WP, d, continuation=False):
            return _newton_weighted(H, FPP, WP, d, M, continuation)
        H0 = M * (FPP + WP @ Sst)
    try:
        H, parts, it, res, hist = newton(H0, FPP, WP, d)
    except (RuntimeError, np.linalg.LinAlgError):
        if not continuation:
            raise
        dalpha, min_dalpha = BLOCH_CONTINUATION_STEP, BLOCH_CONTINUATION_MIN_STEP
        H, alpha, da, it_total = (FPP if M is None else M * FPP).astype(complex), 0.0, dalpha, 0
        while alpha < 1.0:
            a_new = min(1.0, alpha + da)
            try:
                H, parts, it, res, hist = newton(H, FPP, a_new * WP, d, continuation=True)
            except (RuntimeError, np.linalg.LinAlgError):
                da *= 0.5
                if da < min_dalpha:
                    raise RuntimeError(f'Bloch continuation stuck at alpha = {alpha:.5f}')
                continue
            alpha, steps, it_total = a_new, steps + 1, it_total + it
            da = min(dalpha, 2 * da)
        it = it_total
    S, lam, r, rinv, G, B = parts
    if np.max(np.abs(H.imag)) < 1e-10 and np.max(np.abs(lam.imag)) < 1e-10:
        H, S, lam, r, rinv, G, B = (x.real for x in (H, S, lam, r, rinv, G, B))
    diag = _diagnostics(lam, r, G, B, d)
    return WindowBloch(P=P, ks=ks, H=H, S=S.reshape(ks.size, nS, P.size), lam=lam, r=r,
                       rinv=rinv, niter=it, residual=res, history=hist,
                       continuation_steps=steps, **diag)


def _diagnostics(lam, r, G, B, d, thresh=BLOCH_GAP_COUPLING):
    """P-weights, smallest gaps and the des Cloizeaux form of the decoupled block."""
    q = B * G
    nP2 = np.sum(np.abs(r) ** 2, axis=0)
    nQ2 = np.sum(np.abs(q) ** 2, axis=0)
    coup = np.abs(B) / np.sqrt(nP2)[None, :]
    gaps = np.abs(lam[None, :] - d[:, None])
    Cn = r / np.sqrt(nP2 + nQ2)[None, :]
    w, V = np.linalg.eigh(Cn.conj().T @ Cn)
    O = Cn @ (V @ np.diag(w ** -0.5) @ V.conj().T)
    return dict(p_weight=nP2 / (nP2 + nQ2),
                gap_significant=np.where(coup > thresh, gaps, np.inf).min(axis=0),
                gap_all=gaps.min(axis=0), H_dc=O @ np.diag(lam) @ O.conj().T)


# --------------------------------------------------------------------- F-bar
# --------------------------------------------------------------------- line Hamiltonians
def opposite_ordering(bosons, k_block=FBAR_K_BLOCK):
    """h^T (n, n): the static one-body term the opposite-ordering satellites
    leave on each line, at the row orbital's reference energy (module
    docstring); zero between occupied and virtual orbitals. Not symmetric."""
    n, o = bosons.norb, bosons.nocc
    hT = np.zeros((n, n))
    for rows, sector in ((np.arange(o, n), 'hole'), (np.arange(o), 'particle')):
        ks = sector_orbitals(bosons, sector)
        er = bosons.eps[rows]
        for k0 in range(0, ks.size, k_block):
            kb = ks[k0:k0 + k_block]
            Wk = bosons.couplings(rows, kb).transpose(1, 0, 2)    # (k, rows, S)
            dk = bosons.satellites(kb)                            # (k, S)
            for j in range(kb.size):
                hT[np.ix_(rows, rows)] += (Wk[j] / (er[:, None] - dk[j][None, :])) @ Wk[j].T
    return hT


@dataclass
class LineHamiltonian:
    """The static quasiparticle Hamiltonian H (n, n) of both lines, h^T, the
    window solution of each line (`bloch`: {'hole': WindowBloch,
    'particle': WindowBloch}), mu, the bosons and a record."""
    H: np.ndarray
    hT: np.ndarray
    bloch: dict
    mu: float
    bosons: ProjectedBosons
    record: dict
    weights: np.ndarray = None
    slopes: np.ndarray = None
    window: object = None
    tau: Optional[float] = None

    def amplitudes(self, k_rows, q_cols):
        """S_((k,S), q), (len(k), n_S, len(q)), the neutral kernel's
        amplitudes: w_q times the Bloch amplitudes of its line (zero for the
        satellites of the other line) plus (1 - w_q) times the
        zero-energy-transfer ones, W^S_kq / (+Omega_S) for occupied k,
        W^S_kq / (-Omega_S) for virtual k; w_q the column's window weight."""
        b = self.bosons
        k_rows, q_cols = np.atleast_1d(k_rows), np.atleast_1d(q_cols)
        sign = np.where(k_rows < b.nocc, 1.0, -1.0)
        out = (b.couplings(k_rows, q_cols)
               / (sign[:, None, None] * b.omega[None, None, :])).transpose(0, 2, 1)
        for bl in self.bloch.values():
            pos = {int(p): m for m, p in enumerate(bl.P)}
            kpos = {int(k): m for m, k in enumerate(bl.ks)}
            for j, q in enumerate(q_cols):
                if int(q) in pos:
                    w = self.weights[int(q)]
                    for i, k in enumerate(k_rows):
                        sb = bl.S[kpos[int(k)], :, pos[int(q)]].real if int(k) in kpos else 0.0
                        out[i, :, j] = sb if w == 1.0 else w * sb + (1.0 - w) * out[i, :, j]
        return out

    def qp_energies(self):
        """{window orbital: eigenvalue of its line's block whose right
        eigenvector weighs most on it}."""
        out = {}
        for bl in self.bloch.values():
            out.update(window_assignment(bl))
        return out


def line_hamiltonian(bosons, window, mu=None, couple=True, k_block=FBAR_K_BLOCK):
    """`LineHamiltonian` on `window` (module docstring, WINDOW): a
    `SmoothWindow`, or an index window P (weight 1 on P, 0 elsewhere, mu at the
    extreme window energies). Per line, the weighted Bloch block of f = F + h^T
    on its orbitals of nonzero weight, and f + W S on every column, S = w s_B +
    (1 - w) s^mu; couple=False (index windows only) drops the elements between
    window and outside orbitals (a diagnostic, not the method). mu: default
    the mean of the hole line's top and the particle line's bottom softmax
    energies; each line needs at least one window orbital then."""
    n = bosons.norb
    w_all, slopes, tau = window_weights(window, bosons.eps, bosons.nocc)
    binary = not isinstance(window, SmoothWindow)
    if not (binary or couple):
        raise ValueError('couple=False is a diagnostic of index windows')
    hT = opposite_ordering(bosons, k_block)
    f = np.array(bosons.F, dtype=float) + hT
    lines = {}
    for sector in SECTORS:
        rows = sector_orbitals(bosons, sector)
        Ps = rows[w_all[rows] > 0.0]
        wa = w_all[Ps]
        M = None
        if not np.all(wa == 1.0):
            M = np.where(np.eye(Ps.size, dtype=bool), 1.0, wa[:, None] * np.ones(Ps.size))
        lines[sector] = (rows, Ps, bloch_window(bosons, Ps, sector=sector, F=f, M=M)
                         if Ps.size else None)
    if mu is None:
        if lines['hole'][2] is None or lines['particle'][2] is None:
            raise ValueError('mu at the gap needs window orbitals on both lines; '
                             'pass mu or widen the window')
        mu = 0.5 * (soft_extreme(np.asarray(lines['hole'][2].lam).real, 1.0, tau)[0]
                    + soft_extreme(np.asarray(lines['particle'][2].lam).real, -1.0, tau)[0])
    mu = float(mu)
    H = np.zeros((n, n))
    record = dict(window=(repr(window) if not binary else [int(p) for p in window]),
                  nbos=bosons.nbos, mu=mu, couple=couple,
                  hT_max=float(np.abs(hT).max()), laplace_interval=list(bosons.laplace_interval()),
                  sectors={}, bosons=bosons.record)
    for sector, (rows, Ps, bl) in lines.items():
        loc = np.flatnonzero(np.isin(rows, Ps))
        out = np.setdiff1d(np.arange(rows.size), loc)
        wl = w_all[rows]
        Hs = f[np.ix_(rows, rows)].copy()
        min_mu = np.inf
        for k0 in range(0, rows.size, k_block):
            kb = rows[k0:k0 + k_block]
            Wk = bosons.couplings(rows, kb).transpose(1, 0, 2)    # (k, rows, S)
            dk = bosons.satellites(kb)
            for j in range(kb.size):
                den = mu - dk[j]
                min_mu = min(min_mu, float(np.abs(den).min()))
                if binary:
                    Hs[:, out] += (Wk[j] / den[None, :]) @ Wk[j][out].T
                    if bl is not None:
                        Hs[:, loc] += Wk[j] @ bl.S[k0 + j].real
                else:
                    Hs += (Wk[j] / den[None, :]) @ (Wk[j] * (1.0 - wl)[:, None]).T
                    if bl is not None:
                        Hs[:, loc] += Wk[j] @ (bl.S[k0 + j].real * wl[loc][None, :])
        if bl is not None and binary:
            Hs[np.ix_(loc, loc)] = bl.H.real
            if not couple:
                Hs[np.ix_(loc, out)] = 0.0
                Hs[np.ix_(out, loc)] = 0.0
        H[np.ix_(rows, rows)] = Hs
        record['sectors'][sector] = dict(
            P=[int(p) for p in Ps], weights=[float(x) for x in w_all[Ps]],
            min_abs_mu_minus_d=min_mu,
            **({} if bl is None else dict(
                lam=sorted(float(x) for x in np.asarray(bl.lam).real),
                p_weight=[float(x) for x in np.asarray(bl.p_weight).real],
                min_abs_denominator_window=float(np.min(bl.gap_significant)),
                residual=float(bl.residual), niter=int(bl.niter),
                continuation_steps=int(bl.continuation_steps))))
    bloch = {sec: bl for sec, (_, _, bl) in lines.items() if bl is not None}
    return LineHamiltonian(H, hT, bloch, mu, bosons, record, weights=w_all, slopes=slopes,
                           window=window, tau=tau)
