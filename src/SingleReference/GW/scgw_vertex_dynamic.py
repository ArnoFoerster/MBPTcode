"""
The first-order dynamical vertex around the static BSE of GWGammaInf, on the
tau route of `scgw_vertex_bse.TauBSE`: no n^2 x n^2 matrix is ever held.

The static kernel and closing K = 2v - W0, C = 2v - closing(W0) become
time-dependent through the direct line, W0 delta(tau) -> W0 delta(tau) + dW(tau),

    dW(tau) = W~(tau) - delta(tau) int_0^beta W~,

W~ the BSE screening of the same static BSE (screening='bse') or the RPA one
('rpa'). To first order in dW, with L_s = (1 - L0 K)^-1 L0 the static BSE
propagator and, at every bosonic Omega_m,

    U = B (1 + L_s K),    V = C + K L_s C,    U L0 = B L_s = Y,

the self-energy gains sym(dSigma^A + dSigma^B):

    dSigma^B_pq(tau) = sum_P [B^P G(tau)]_ps [U R V]^P_sq(tau),
        R = L0 dK L0 (the rung between bare pairs, + sign of L0 W~ L0),
    dSigma^A_pq(tau) = int dt1 dt2 sum_P [B^P G(tau - t2)]_ps U^P_ab(tau - t1)
                       G_av(t1) G_wb(t2 - t1) (ws|dW(t2)|vq),

each with its static part subtracted through the delta in dW:
U L0 closing(X0) and Y Xx L0 V, X0 = W~(Omega = 0), Xx its ladder.
How each piece is applied
-------------------------
* U = B + Y K and V row by row: K and C through the Hartree and exchange
  maps of `TauBSE`, L_s by its GMRES (`TauBSE.propagate`), the rows Y
  the ones the static vertex has just solved.
* The rung R(tau) = sum_x w_x sum_S P^S(x) (x) C^S(x),
      P^S(x) = G(tau - x) B^S G(x),
      C^S(x) = sum_j sum_T w^j_ST [I>_j + I<_j][Q^T](x),
      Q^T(x) = G(x - tau)^T B^T G(-x)^T,
  W~ in its discrete Lehmann representation and the second time integral as
  running integrals (`lehmann.RunningSet`). W~(t) = W~(beta - t) is real
  symmetric, so its poles come in pairs +-w_j with one coefficient
  (`lehmann.even_kernel`), and with G(t) symmetric too R_ef,gh(beta - tau) =
  R_fe,hg(tau): one rung serves tau and beta - tau, on a sampling set made
  symmetric under the mirror. R(tau) is assembled tile by tile, [(e g),
  (f h)] = P^T C over the stacked (node, aux) index, 2 naux N n^4 per tau
  point, against 6 M n^2 per row and node for matrix-free rows on an ISDF
  grid of M points; the U rows outnumber n^2 / 3M by orders of magnitude.
  The tiles of a run of columns h are kept for every tau point and summed
  into R(iW_m) = sum_k T_mk R(t_k), which meets the rows once per frequency
  (8 naux n^4 per Omega_m, not 2 nrow n^4 per tau point); R itself is never
  held whole.
* dSigma^A on the panel nodes of each tau: G(t2 - t1) in its DLR makes the
  t1 integral running integrals of G(t1)^T U~(tau - t1) (outer line minus
  its bare part, plus the bare one at t1 = tau), and the closing with
  W~(t2) is an exchange: through B and the eigenvectors of W~(t2) above
  `rank_tol` of its largest, row by row (4 rho n^3) or, cheaper
  for all naux rows at once, as the closing matrix of W~(t2) assembled once
  per node (2 rho n^4) and applied (2 naux n^4); or on the ISDF grid of
  `TauBSE` where that is cheaper still.
* The running-integral recursions are element-wise work, which numpy does
  on one core: `lehmann.RunningSet.apply` cuts their columns over threads.

For an unrestricted `TauBSE` (rows Y_s per spin) every piece keeps the
spin of its lines: U_s = B + sum_s' (Y_s' . B) B - E(Y_s), the rung R^s of
G^s between the bare pairs of spin s, V on the coupled rows of both spins
(the static BSE couples them through v), and dSigma^A_s from U_s and G^s
alone; the screened line is the spin-summed response.

The static parts use the same exchange maps as the dynamical ones, so
dW -> 0 gives zero to round-off. Over MPI the rung is split over the
columns h, every rank assembling P for every tau point and applying its
columns of R(iW_m) to all U rows; dSigma^A over tau points; the V rows
over the (frequency, row block) tasks of the static solve, each GMRES
started from the last build's solution where the caller keeps one.
"""
import time

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (SCGW_VERTEX_DEGENERACY_TOL,
                                         SCGW_VERTEX_DEGENERACY_TOL_ISDF, SCGW_WMAX_FACTOR)
from src.Base.utils.grids import lehmann
from src.Base.utils.parallel.mpi_grid import (contiguous_block, current_comm, lockstep,
                                              reduce_sum)


class VertexCutsDegenerateSet(RuntimeWarning):
    """A truncation of the scGW vertex keeps a part of a degenerate set only."""


def flag_degenerate_cut(name, values, cut, isdf=False):
    """Flag the truncation scgw_vertex.<name> when its cut between the sorted eigenvalues
    values[:cut] and values[cut:] falls inside a degenerate set. isdf: the matrix was built on
    interpolation points, which split the set. The text is the same at every build, so that a
    record and Python's default filter keep it once."""
    tol = SCGW_VERTEX_DEGENERACY_TOL_ISDF if isdf else SCGW_VERTEX_DEGENERACY_TOL
    if 0 < cut < len(values) and abs(values[cut - 1] - values[cut]) < tol:
        flag('scgw_vertex_degenerate_cut',
             f'scgw_vertex.{name} cuts through a set of eigenvalues equal to '
             f'{tol:.0e}: which of their vectors are kept depends on '
             'rounding, and the result may break the symmetry of the molecule. Another '
             f'{name} keeps the set whole.', VertexCutsDegenerateSet)


class _Exchange:
    """E(Y)_vw = sum_tu Y_tu (tv|X|uw) = sum_k lam_k (Bk Y Bk)_vw for rows Y,
    X = sum_k lam_k u_k u_k^T kept to |lam_k| > floor, Bk = sum_P u_kP B^P;
    the closing with X is E(Y)^T."""

    def __init__(self, B, X, floor, memory_gb):
        """X: the matrix, or its (eigenvalues, eigenvectors)."""
        lam, vec = X if isinstance(X, tuple) else np.linalg.eigh(0.5 * (X + X.T))
        keep = np.abs(lam) > floor
        self.lam, self.n = lam[keep], B.shape[1]
        self.Bk = np.ascontiguousarray(np.tensordot(vec[:, keep].T, B, axes=1))
        self.memory_gb = memory_gb

    def __call__(self, Y):
        if np.iscomplexobj(Y):
            return self(Y.real) + 1j * self(Y.imag)
        n, rho, nrow = self.n, len(self.lam), len(Y)
        out = np.zeros(Y.shape)
        if rho == 0:
            return out
        left = self.Bk.reshape(rho * n, n)                      # (k v), t
        right = (self.lam[:, None, None] * self.Bk).reshape(rho * n, n)
        rows = max(1, int(self.memory_gb * 1e9 / (16.0 * rho * n * n)))
        for a in range(0, nrow, rows):
            Ya = Y[a:a + rows]
            na = len(Ya)
            T = left @ Ya.transpose(1, 0, 2).reshape(n, na * n)  # (k v), (r u)
            T = T.reshape(rho, n, na, n).transpose(2, 1, 0, 3).reshape(na * n, rho * n)
            out[a:a + na] = (T @ right).reshape(na, n, n)
        return out

    def closing(self, Y):
        """E(Y)^T for real rows Y (nrow, n, n): row by row (4 rho n^3 each), or
        when cheaper by the closing matrix [(v w), (s q)] = sum_k lam_k
        Bk_ws Bk_vq assembled in s blocks (2 rho n^4) and applied to all rows
        at once (2 nrow n^4)."""
        n, rho, nrow = self.n, len(self.lam), len(Y)
        if rho == 0 or (rho + nrow) * n >= 2 * rho * nrow:
            return self(Y).transpose(0, 2, 1)
        out = np.empty(Y.shape)
        # k, v, q -> v, k, q: one (w s) x q product per v lands in (v w), (s q)
        right = np.ascontiguousarray((self.lam[:, None, None] * self.Bk).transpose(1, 0, 2))
        sb = max(1, min(n, int(self.memory_gb * 1e9 / (16.0 * n ** 3))))
        Yf = Y.reshape(nrow, n * n)
        for s0, s1 in _chunks(n, sb):
            left = self.Bk[:, :, s0:s1].reshape(rho, -1).T          # (w s), k
            tile = np.matmul(left[None], right)                     # v, (w s), q
            out[:, s0:s1] = (Yf @ tile.reshape(n * n, -1)).reshape(nrow, s1 - s0, n)
        return out


class _GridExchange:
    """E(Y) = X^T [(X Y X^T) o (D W D^T)] X on interpolation points X (M, n)
    with factors D (M, naux), the ISDF form of `_Exchange`."""

    def __init__(self, isdf, W, memory_gb):
        self.X, D = isdf
        self.Z = D @ W @ D.T
        self.rows = max(1, int(memory_gb * 1e9 / (16 * self.Z.size)))

    def __call__(self, Y):
        if np.iscomplexobj(Y):
            return self(Y.real) + 1j * self(Y.imag)
        X, out = self.X, np.empty(Y.shape)
        for a in range(0, len(Y), self.rows):
            A = np.matmul(X, np.matmul(Y[a:a + self.rows], X.T))
            A *= self.Z
            out[a:a + self.rows] = np.matmul(X.T, np.matmul(A, X))
        return out


class _Panels:
    """The panel grid of every external time (breakpoints 0, tau, beta) and
    its running-integral moments, built when first asked for."""

    def __init__(self, grid, taus, poles, quad):
        self.beta, self.taus, self.poles, self.quad = grid.beta, taus, poles, quad
        self._built = {}
        h0, npts, ratio = quad
        self.sizes = [len(lehmann.PanelGrid([t], grid.beta, h0, npts, ratio).x)
                      for t in taus]
        self.nmax = max(self.sizes)

    def __getitem__(self, k):
        if k not in self._built:
            h0, npts, ratio = self.quad
            pg = lehmann.PanelGrid([self.taus[k]], self.beta, h0, npts, ratio)
            self._built[k] = (pg, lehmann.RunningSet(pg, self.poles))
        return self._built[k]


def first_order_vertex(bse, W0, Y, screening='bse', W_iw=None, guess=None,
                       closing='auto', timings=None, verbose=False):
    """
    sym(dSigma^A + dSigma^B) (ntau, n, n) in the orbital basis of `bse`,
    (nspin, ntau, n, n) for an unrestricted one.

    bse: the `TauBSE` of the static vertex, screened with its kernel's W0.
    Y: {(True, m, r0, r1): rows B L_s(iW_m)} of this rank's tasks, as the
        static vertex solved them with W0.
    screening: 'bse' (W~ = 2 Y B^T, so dW integrates to zero at the BSE
        fixed point) or 'rpa' (W~ = W_iw, the RPA one, (nw, naux, naux)).
    The settings are those of `bse` (`ScGWVertexNumerics`): gmres_tol for the L_s
    solves in V, dlr_eps, rank_tol, memory_gb, and the time quadrature quad_points,
    quad_ratio with the first panel h0 = SCGW_WMAX_FACTOR / omega_max.
    guess: a dict {(m, r0, r1): rows} of the propagated V rows of an earlier
        build, the GMRES starts; updated with this build's.
    line_rank: keep the screened line on the leading eigenvectors of
        W~(Omega = 0) only, by |eigenvalue| (an int, or a float in (0, 1] as a
        fraction of naux): dW -> P dW P in the rung, the dSigma^A closing and
        their static parts alike, so line_rank = naux is the complete line.
    closing: the exchange of the dSigma^A closing, 'grid' (on the ISDF grid
        of bse), 'aux' (through B) or 'auto', the cheaper.
    timings: a dict that receives the seconds of every stage.
    verbose: print every stage's seconds as it ends (rank 0).
    """
    comm = current_comm()
    verbose = verbose and (comm is None or comm.Get_rank() == 0)
    grid, B = bse.grid, bse.B
    naux, n, nw = bse.naux, bse.n, grid.nw('boson')
    Bf = bse.Bf
    Gs = bse.G if bse.unrestricted else bse.G[None]              # G per spin
    nspin = len(Gs)
    settings = bse.settings
    line_rank, memory_gb = settings.line_rank, settings.memory_gb
    quad = (SCGW_WMAX_FACTOR / grid.omega_max, settings.quad_points, settings.quad_ratio)
    timings = {} if timings is None else timings
    clock = time.time()

    def lap(name):
        nonlocal clock
        timings[name] = timings.get(name, 0.0) + time.time() - clock
        if verbose:
            print(f'    dynamical vertex: {name} {time.time() - clock:.1f} s', flush=True)
        clock = time.time()

    bse.screen(W0)
    # row blocks by kind: True exact, 'born' / False the truncated ladder of
    # `pair_space_self_energy_tau` exact_rows, which V then propagates alike
    kind = {(key[1], key[2], key[3]): key[0] for key in Y}
    rows = {(m, r0, r1): Y[(kind[m, r0, r1], m, r0, r1)].reshape((r1 - r0,) + bse.row_shape)
            for m, r0, r1 in sorted(kind)}

    # the screened line W~(iW_m), real symmetric, and X0 = int W~
    if screening == 'bse':
        W_iw = np.zeros((nw, naux, naux), dtype=complex)
        for (m, r0, r1), y in rows.items():
            W_iw[m, r0:r1] = bse.screening_rows(y.reshape(r1 - r0, -1))
        reduce_sum(W_iw, comm)
    elif screening != 'rpa' or W_iw is None:
        raise ValueError("screening='bse', or 'rpa' with its W_iw")
    W_iw = 0.5 * (W_iw + W_iw.transpose(0, 2, 1)).real
    # the legs of the screened line: B, or its leading eigenvectors at Omega = 0
    Bw, isdf_w = B, bse.isdf
    if line_rank is not None:
        kline = (int(round(line_rank * naux)) if isinstance(line_rank, float)
                 else int(line_rank))
        if not 0 <= kline <= naux:
            raise ValueError(f'line_rank={line_rank!r} is outside 0..{naux}')
        if kline == 0:                                           # dW = 0
            return np.zeros((nspin, grid.ntau, n, n) if bse.unrestricted
                            else (grid.ntau, n, n))
        lam, Q = np.linalg.eigh(W_iw[0])
        order = np.argsort(-np.abs(lam), kind='stable')
        flag_degenerate_cut('line_rank', np.abs(lam)[order], kline, isdf=isdf_w is not None)
        Q = Q[:, order[:kline]]
        W_iw = np.einsum('Pk,mPQ,Ql->mkl', Q, W_iw, Q, optimize=True)
        Bw = np.ascontiguousarray(np.tensordot(Q.T, B, axes=1))
        isdf_w = None if bse.isdf is None else (bse.isdf[0], bse.isdf[1] @ Q)
    X0 = W_iw[0]
    W_tau = grid.to_tau(W_iw, 'boson')

    # U = B + Y K on every rank, and U~ = U - B on the tau points
    U = np.zeros((nw, naux, nspin * n * n), dtype=complex)
    for (m, r0, r1), y in rows.items():
        U[m, r0:r1] = (bse.hartree(y) - bse.exchange(y)).reshape(r1 - r0, -1)
    reduce_sum(U, comm)
    U_tau = grid.to_tau(U, 'boson').reshape(grid.ntau, naux, nspin, n * n)
    U += Bf if nspin == 1 else np.tile(Bf, nspin)
    Ur = np.concatenate([U.real, U.imag]).reshape(2 * nw * naux, nspin, n, n)
    del U
    lap('U')

    # the closing of dSigma^A: on the ISDF grid where cheaper than through B
    if closing == 'auto':
        closing_on_grid = bse.isdf is not None and (
            len(bse.isdf[0]) * (n + len(bse.isdf[0])) < naux * n * n)
    elif closing in ('grid', 'aux'):
        closing_on_grid = closing == 'grid'
        if closing_on_grid and bse.isdf is None:
            raise ValueError("closing='grid' needs an ISDF backend")
    else:
        raise ValueError(f"closing={closing!r}: 'auto', 'grid' or 'aux'")

    # static parts: the closing and the ladder of X0 on the rows Y
    ladder0 = _Exchange(Bw, X0, 0.0, memory_gb)
    closing0 = (_GridExchange(isdf_w, X0, memory_gb) if closing_on_grid
                else ladder0)
    static = {}
    sigma = np.zeros((nspin, grid.ntau, n, n))
    for (m, r0, r1), y in rows.items():
        e = _per_block(ladder0, y)
        static[m, r0, r1] = bse.apply_L0(e, m).reshape(r1 - r0, -1)
        if closing0 is not ladder0:
            e = _per_block(closing0, y)
        for s, es in enumerate(_spin_blocks(e, nspin)):
            _add_rows(sigma[s], grid, Gs[s], B[r0:r1], m, -es.transpose(0, 2, 1))
    lap('static')

    # dSigma^B: U R on every Omega_m, then V on this rank's rows; the DLR
    # poles are a pivoting decision, rank 0's on every rank
    w_even = lockstep(lehmann.poles(grid.beta, grid.omega_max, settings.dlr_eps, even=True))
    W_coef = lockstep(lehmann.fit(lambda t: _at(grid, W_tau, t, 'boson'), w_even,
                              grid.beta, even=True))
    # the rung of each spin between its own bare pairs
    Z = [_rung_rows(grid, Gs[s], Bw, np.ascontiguousarray(Ur[:, s]), w_even, W_coef,
                    quad, memory_gb) for s in range(nspin)]
    Z = Z[0] if nspin == 1 else np.concatenate(Z, axis=-1)
    del Ur
    lap('rung')
    guess = {} if guess is None else guess
    for (m, r0, r1), y in rows.items():
        z = Z[m, r0:r1] - static.pop((m, r0, r1))
        zV = _apply_V(bse, z, m, guess, (m, r0, r1), kind[m, r0, r1])
        for s, zs in enumerate(_spin_blocks(zV, nspin)):
            _add_rows(sigma[s], grid, Gs[s], B[r0:r1], m, zs)
    del Z
    lap('V')

    # dSigma^A: the closing with the dynamical line on the panel nodes
    poles = lockstep(lehmann.poles(grid.beta, grid.omega_max, settings.dlr_eps))
    panels = _Panels(grid, grid.tau, poles, quad)
    floor = settings.rank_tol * max([float(np.abs(np.linalg.eigvalsh(w)).max(initial=0.0))
                            for w in W_tau])
    for s, G in enumerate(Gs):
        G_coef = lockstep(lehmann.fit(lambda t: _at(grid, G, t, 'fermion'), poles,
                                  grid.beta))
        sigma[s] += _g3w2(grid, G, B, U_tau[:, :, s], W_tau, panels, G_coef,
                          isdf_w if closing_on_grid else None, floor, memory_gb, Bw=Bw)
    lap('A')
    reduce_sum(sigma, comm)
    sigma = 0.5 * (sigma + sigma.transpose(0, 1, 3, 2))
    return sigma if bse.unrestricted else sigma[0]


def _at(grid, f_tau, t, stat):
    """f (ntau, ...) at any t in (-beta, beta) through the IR expansion."""
    E = grid.tau_map(t, stat)
    return (E @ f_tau.reshape(grid.ntau, -1)).reshape((len(E),) + f_tau.shape[1:])


def _add_rows(sigma, grid, G, B, m, Z):
    """sigma(tau_k) += sum_P B^P G(tau_k) [w^r_km Re + w^i_km Im] Z^P for the
    rows Z (nrow, n, n) of one bosonic sampling point m."""
    n, nrow = G.shape[1], len(Z)
    Z = Z.reshape(nrow, n, n)
    wr, wi = grid.to_tau_weights('boson')
    Bt = np.ascontiguousarray(B.transpose(1, 0, 2)).reshape(n, nrow * n)
    for k in range(grid.ntau):
        Zk = wr[k, m] * Z.real + wi[k, m] * Z.imag
        sigma[k] += Bt @ np.matmul(G[k], Zk).reshape(nrow * n, n)


def _apply_V(bse, z, m, guess, key, kind=True):
    """Rows z V(iW_m) = [z + (z K) L_s] C, (nrow, n, n) or (nrow, nspin, n, n);
    the L_s solve starts from guess[key] and leaves its solution there. kind
    'born' / False: L_s truncated as the rows' own (`TauBSE.propagate_ladder`)."""
    nrow = len(z)
    z = z.reshape((nrow,) + bse.row_shape)
    zK = bse.hartree(z) - bse.exchange(z)
    if kind is True:
        guess[key] = bse.propagate(zK.reshape(nrow, -1), m, guess.get(key))
        zL = guess[key]
    else:
        zL = bse.propagate_ladder(zK.reshape(nrow, -1), m, born=kind == 'born')
    y = z + zL.reshape((nrow,) + bse.row_shape)
    return bse.hartree(y) - bse.exchange(y).swapaxes(-1, -2)


def _per_block(f, rows):
    """f on rows (nrow, n, n), or on every spin block of (nrow, nspin, n, n)."""
    if rows.ndim == 3:
        return f(rows)
    return f(rows.reshape((-1,) + rows.shape[2:])).reshape(rows.shape)


def _spin_blocks(rows, nspin):
    """The rows of each spin: [rows] closed shell, rows[:, s] unrestricted."""
    return [rows] if nspin == 1 and rows.ndim == 3 else [rows[:, s] for s in range(nspin)]


def _chunks(total, per):
    return [(a, min(total, a + per)) for a in range(0, total, max(1, per))]


def _running_sum(running, f, coef, groups, stat, budget, right=False):
    """sum_c coef[c] sum_{j in groups[c]} [I>_j + I<_j][f], f (N, a, b):
    coef[c] (a, a) on the left, or with right=True (b, b) transposed on the
    right; poles in chunks of at most `budget` doubles of running integrals."""
    out = np.zeros(f.shape)
    per = max(1, int(budget // f.size))
    c0 = 0
    while c0 < len(groups):
        c1 = c0 + 1
        while c1 < len(groups) and groups[c1][1] - groups[c0][0] <= per:
            c1 += 1
        start = groups[c0][0]
        stop = groups[c1 - 1][1]
        if right and stop - start == c1 - c0:
            # one pole per coefficient: sum_j I_j coef_j^T as a single product
            # over the stacked (b, j) index, the poles laid out last
            I = running.apply(f, stat, poles=slice(start, stop), poles_last=True)
            N, a, b, r = I.shape
            out += (I.reshape(N * a, b * r)
                    @ coef[c0:c1].transpose(2, 0, 1).reshape(b * r, b)).reshape(f.shape)
            c0 = c1
            continue
        I = running.apply(f, stat, poles=slice(start, stop))
        for c in range(c0, c1):
            a, b = groups[c]
            Ic = I[a - start] if b == a + 1 else I[a - start:b - start].sum(axis=0)
            out += np.matmul(Ic, coef[c].T) if right else np.matmul(coef[c], Ic)
        c0 = c1
    return out


def _sandwich(G_hole, Bm, G_back, h):
    """[G_hole(x)^T B^T G_back(x)^T][f, h] for every node x and aux row T,
    (N, naux, n nh); Bm = B (naux n, n)."""
    N, n = G_hole.shape[0], G_hole.shape[1]
    naux, nh = Bm.shape[0] // n, len(h)
    out = np.empty((N, naux, n, nh))
    for i in range(N):
        BG = (Bm @ G_back[i][h].T).reshape(naux, n, nh)            # T, d, h
        out[i] = (G_hole[i].T @ BG.transpose(1, 0, 2).reshape(n, naux * nh)
                  ).reshape(n, naux, nh).transpose(1, 0, 2)
    return out.reshape(N, naux, n * nh)


def _mirror_sampling(grid):
    """The tau points made symmetric under tau -> beta - tau, and the map
    (nw, ntau) from values there to the bosonic Matsubara sampling points,
    through the same IR basis."""
    t = 0.5 * (grid.tau + grid.beta - grid.tau[::-1])
    b = grid.basis['boson']
    fit = np.linalg.pinv(b.u_at(2.0 * t / grid.beta - 1.0).T)
    return t, 0.5 * grid.beta * b.uhat(grid.n['boson']).T @ fit


def _rung_rows(grid, G, B, Ur, w_even, W_coef, quad, memory_gb, pairs=None,
               fold=None):
    """
    Z_m = U_m R(iW_m), (nw, naux, n^2), on every rank, from the real rows
    Ur = [Re U; Im U] (2 nw naux, n, n), R the rung of
    W~ = sum_j W_coef[j] [K(., w_j) + K(., -w_j)] (`first_order_vertex`).

    R(iW_m) = sum_k T_mk R(t_k) on the mirror-symmetric tau points, and
    R(beta - t_k) is R(t_k) with (e f) and (g h) swapped, so one tile serves a
    mirror pair. Each rank owns a run of the columns h: for every tau pair it
    assembles R(t_k)[(e f), (g h)] in (e block) tiles and keeps them, then
    sums R(iW_m) from the kept tiles a few frequencies at a time and applies
    it to U_m and to U_m^T (the mirror). The rows meet nw products instead of
    ntau; columns beyond the tile budget go in further passes, each assembling
    its own tiles. pairs: the mirror pairs (k, ntau - 1 - k) to sum, by k
    (default all); fold: force w^j folded into B (True) or applied after the
    running integrals (False); the default takes the cheaper, folded when
    2 n < naux.
    """
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    ntau, nw = grid.ntau, grid.nw('boson')
    naux, n = B.shape[0], B.shape[1]
    nrow = Ur.shape[0] // (2 * nw)                               # rows of U
    taus, T = _mirror_sampling(grid)
    poles, groups = lehmann.even_pairs(w_even)
    panels = _Panels(grid, taus, poles, quad)
    budget = memory_gb * 1e9 / 8.0
    pairs = list(range((ntau + 1) // 2)) if pairs is None else list(pairs)
    # Matsubara weights of each kept tile: direct, and mirror (none for the
    # self-mirror point)
    Tdir = T[:, pairs]
    Tmir = np.stack([T[:, ntau - 1 - k] if ntau - 1 - k != k
                     else np.zeros(nw, dtype=T.dtype) for k in pairs], axis=1)
    lo, hi = contiguous_block(n, rank, size)
    per_col = max(len(pairs) * n ** 3, 4 * panels.nmax * naux * n)
    npass = -(-(hi - lo) // max(1, int(budget // per_col)))
    Bm = B.reshape(naux * n, n)
    Ba = np.ascontiguousarray(B.transpose(1, 0, 2)).reshape(n, naux * n)  # a, (S c)
    fold = 2 * n < naux if fold is None else fold
    folded = (np.tensordot(W_coef, B, axes=1).reshape(len(W_coef), naux * n, n)
              if fold else None)
    Z = np.zeros((nw, nrow, n, n), dtype=complex)
    for cols in np.array_split(np.arange(lo, hi), max(1, npass)):
        if not len(cols):
            continue
        h = slice(cols[0], cols[-1] + 1)
        nh = len(cols)
        tiles = np.empty((len(pairs), n, n, n, nh))           # k, e, f, g, h
        for idx, k in enumerate(pairs):
            pg, running = panels[k]
            x, N = pg.x, len(pg.x)
            tau = taus[k]
            G_left, G_right = _at(grid, G, tau - x, 'fermion'), _at(grid, G, x, 'fermion')
            G_hole, G_back = _at(grid, G, x - tau, 'fermion'), _at(grid, G, -x, 'fermion')
            # C^S = sum_j sum_T w^j_ST I_j[Q^T], Q^T(x) = G(x - tau)^T B^T G(-x)^T
            if folded is None:
                C = _running_sum(running, _sandwich(G_hole, Bm, G_back, cols), W_coef,
                                 groups, 'boson', budget / 2)
            else:
                C = np.zeros((N, naux, n * nh))
                for c, (a, b) in enumerate(groups):
                    C += running.apply(_sandwich(G_hole, folded[c], G_back, cols), 'boson',
                                       poles=slice(a, b)).sum(axis=0)
            C = C.reshape(N * naux, n * nh)
            eb = max(1, min(n, int(budget // (4 * N * naux * n))))
            for e0, e1 in _chunks(n, eb):
                # w_x P^S(x)[e, g] = w_x [G(tau - x) B^S G(x)][e, g], node by node
                P = np.empty((N, naux, e1 - e0, n))
                for i in range(N):
                    GB = (G_left[i][e0:e1] @ Ba).reshape(e1 - e0, naux, n).transpose(1, 0, 2)
                    P[i] = (GB.reshape(-1, n) @ (pg.w[i] * G_right[i])).reshape(naux, e1 - e0, n)
                tile = (P.reshape(N * naux, -1).T @ C).reshape(e1 - e0, n, n, nh)
                del P
                tiles[idx, e0:e1] = tile.transpose(0, 2, 1, 3)  # (e g), (f h) -> e, f, g, h
            del C
        _apply_rung(Z, Ur, tiles.reshape(len(pairs), -1), Tdir, Tmir, h, budget)
        del tiles
    reduce_sum(Z, comm)
    return Z.reshape(nw, nrow, n * n)


def _apply_rung(Z, Ur, tiles, Tdir, Tmir, h, budget):
    """Z_m[:, :, h] += U_m R_m and Z_m[:, h, :] += (U_m^T R'_m)^T for the
    columns h, R_m = sum_k Tdir_mk tile_k and R'_m with Tmir, the tiles
    (npair, n^2 n nh) of R(t_k)[(e f), (g h)]; a few frequencies at a time."""
    nw, naux, n = Z.shape[0], Z.shape[1], Z.shape[2]
    nh = h.stop - h.start
    width = n * n * n * nh
    mb = max(1, int(budget // (8 * width)))
    for m0, m1 in _chunks(nw, mb):
        for Tw, mirror in ((Tdir, False), (Tmir, True)):
            Rr = (Tw.real[m0:m1] @ tiles).reshape(m1 - m0, n * n, n * nh)
            Ri = (Tw.imag[m0:m1] @ tiles).reshape(m1 - m0, n * n, n * nh)
            for m in range(m0, m1):
                Ure = Ur[m * naux:(m + 1) * naux]
                Uim = Ur[(nw + m) * naux:(nw + m + 1) * naux]
                if mirror:
                    Ure, Uim = Ure.transpose(0, 2, 1), Uim.transpose(0, 2, 1)
                Ure = Ure.reshape(naux, n * n)
                Uim = Uim.reshape(naux, n * n)
                out = ((Ure @ Rr[m - m0] - Uim @ Ri[m - m0])
                       + 1j * (Ure @ Ri[m - m0] + Uim @ Rr[m - m0])).reshape(naux, n, nh)
                if mirror:
                    Z[m][:, h, :] += out.transpose(0, 2, 1)
                else:
                    Z[m][:, :, h] += out


def _g3w2(grid, G, B, U_tau, W_tau, panels, G_coef, isdf, floor, memory_gb,
          taus=None, Bw=None):
    """
    dSigma^A with the smooth W~(t2) in the closing line (this rank's part),
    on the nodes x of each tau,

        O^P(x) = G(tau)^T B^P G(x - tau)^T
                 + sum_j [I>_j - I<_j][G(.)^T U~^P(tau - .)](x) g^jT,
        dSigma^A(tau) = sum_x w_x sum_P B^P G(tau - x) E_W~(x)(O^P(x))^T,

    E on the ISDF grid isdf = (X, D), or through B and the eigenpairs of
    W~(x) above floor (isdf None), at each node once for all aux rows, so
    O is held whole per tau point (N naux n^2); tau points dealt to the ranks
    by node count; taus: the tau points to sum (default all); Bw: the legs of
    W~ when its basis is not that of B (default B).
    """
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    ntau = grid.ntau
    naux, n = B.shape[0], B.shape[1]
    budget = memory_gb * 1e9 / 8.0
    taus = range(ntau) if taus is None else taus
    groups = [(j, j + 1) for j in range(len(G_coef))]
    sigma = np.zeros((ntau, n, n))
    U_tau = U_tau.reshape(ntau, naux, n, n)
    Bt = np.ascontiguousarray(B.transpose(1, 0, 2)).reshape(n, naux * n)
    for k in _longest_first(list(taus), [panels.sizes[k] for k in taus], rank, size):
        tau = grid.tau[k]
        pg, running = panels[k]
        x, N = pg.x, len(pg.x)
        # O^P(x) for every aux row: the closing at a node then serves all rows
        # with one closing matrix; built in aux blocks for the running sums
        O = np.empty((N, naux, n, n))
        G_in = _at(grid, G, x, 'fermion').transpose(0, 2, 1)[:, None]
        G_out = _at(grid, G, x - tau, 'fermion').transpose(0, 2, 1)[:, None]
        GB = np.matmul(G[k].T, B)
        nb = max(1, min(naux, int(budget // (6 * N * n * n))))
        for P0, P1 in _chunks(naux, nb):
            nbk = P1 - P0
            Ohat = np.matmul(G_in, _at(grid, U_tau[:, P0:P1], tau - x, 'boson'))
            O[:, P0:P1] = np.matmul(GB[P0:P1][None], G_out)
            O[:, P0:P1] += _running_sum(running, Ohat.reshape(N, nbk * n, n), G_coef,
                                        groups, 'fermion', budget / 2,
                                        right=True).reshape(N, nbk, n, n)
            del Ohat
        W_x = _at(grid, W_tau, x, 'boson')
        lam, vec = np.linalg.eigh(W_x) if isdf is None else (None, None)
        G_x = _at(grid, G, tau - x, 'fermion')
        acc = np.zeros((naux, n, n))
        for i in range(N):
            if isdf is None and not np.any(np.abs(lam[i]) > floor):
                continue                                      # W~(x) below the floor
            E = (_GridExchange(isdf, W_x[i], memory_gb) if isdf is not None
                 else _Exchange(B if Bw is None else Bw, (lam[i], vec[i]), floor,
                                memory_gb))
            F = (E.closing(O[i]) if isdf is None
                 else E(O[i]).transpose(0, 2, 1))
            acc += pg.w[i] * np.matmul(G_x[i], F)
        del O
        sigma[k] += Bt @ acc.reshape(naux * n, n)
    return sigma


def _longest_first(tasks, cost, rank, size):
    """This rank's share of `tasks`, dealt longest first to the least loaded
    rank (ties to the lowest), the same on every rank."""
    load = np.zeros(size)
    mine = []
    for i in sorted(range(len(tasks)), key=lambda i: (-cost[i], i)):
        r = int(np.argmin(load))
        load[r] += cost[i]
        if r == rank:
            mine.append(tasks[i])
    return mine
