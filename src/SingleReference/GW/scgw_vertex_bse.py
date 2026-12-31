"""The static-kernel BSE of a dressed G and the GWGammaInf self-energy it gives, the
kernels of the vertex-corrected scGW (`GW.scgw_vertex`).

In an orthonormal orbital basis, with L the singlet two-particle propagator of G,

    L0_{pq,rs}(tau) = G_pr(tau) G_sq(-tau)
    L(iW) = [1 - L0(iW) K]^-1 L0(iW),     K_{tu,vw} = 2 (tu|vw) - (tv|W0|uw)
    Sigma_pq(tau) = -sum_rs G_rs(tau) sum (pr|tu) L_{tu,vw}(tau) [2 (vw|sq) - (ws|W0|vq)]

on two routes that agree to the GMRES tolerance:

    pair_space_self_energy      dense: one (n^2, n^2) solve per bosonic frequency, O(n^6)
    pair_space_self_energy_tau  rows of B L by GMRES, L0 applied in imaginary time
                                (`TauBSE`), O(naux n^2) memory per task

`bse_static_screening` (dense) and `bse_static_screening_tau` iterate W0 to the fixed point
of the BSE's own density response. G is real in imaginary time, (ntau, n, n) for a closed
shell and (nspin, ntau, n, n) with one orbital set for both spins; the grid is an `IRPair`,
the settings a `ScGWVertexNumerics` section. Over MPI the frequencies (dense) or the
(frequency, row block) tasks (tau) are dealt to the ranks of `current_comm()`.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import LinearOperator, gmres

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (SCGW_VERTEX_GMRES_RESTART,
                                         SCGW_VERTEX_GMRES_RESTARTS)
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, lockstep, partition,
                                              reduce_sum)


class VertexGMRESNotConverged(RuntimeWarning):
    """GMRES for rows of the static BSE stopped above its tolerance."""


class BSEScreeningNotConverged(RuntimeWarning):
    """The static screening from the BSE response did not reach its fixed point."""


def _flag_screening(settings, step):
    flag('scgw_bse_screening_unconverged',
         f'BSE screening not converged in {settings.screening_max_cycle} solves at Omega = 0 '
         f'(last max |dW0| = {step:.2e}); the last iterate is used. The static BSE of this G '
         'may be near an instability.', BSEScreeningNotConverged)


def l0_matsubara(T_m, G, G_minus):
    """L0_{pq,rs}(iW_m) = sum_k T_mk G_pr(tau_k) G_sq(-tau_k) as one product,
    (n^2 x ntau)(ntau x n^2) over the (pr), (sq) pairs, then reordered."""
    n = G.shape[1]
    Gv = G.reshape(len(G), n * n)
    Gm = G_minus.reshape(len(G), n * n)
    L0 = (Gv.T * T_m) @ Gm                                   # [(p r), (s q)]
    return np.ascontiguousarray(
        L0.reshape(n, n, n, n).transpose(0, 3, 1, 2)).reshape(n * n, n * n)


class _PairBlock:
    """
    One symmetry block of ordered pairs (p q) -> p n + q (in spin block s:
    s n^2 + p n + q), closed under the swap (p q) <-> (q p), and its real
    orthogonal transform Q to the swap-even (diagonal pairs and
    (pq + qp)/sqrt2) and swap-odd ((pq - qp)/sqrt2)
    combinations. For real orbitals and a real symmetric G(tau) the swap P
    gives P L0(iW) P = L0(iW)^*, while K and the Coulomb factors commute with
    P; with D = diag(1_even, i_odd) the BSE Q^T (1 - L0 K) Q = D (1 - R K') D^-1
    is real (R: Re L0 on the diagonal blocks, -Im / +Im on the even-odd /
    odd-even blocks), so each frequency costs one real factorization.
    """

    def __init__(self, idx, n, nspin=1):
        self.idx = idx
        s, pq = np.divmod(idx, n * n)        # pair (p q) of spin s at s n^2 + p n + q
        p, q = np.divmod(pq, n)
        pos = np.full(nspin * n * n, -1)
        pos[idx] = np.arange(len(idx))
        self.d = np.flatnonzero(p == q)
        self.a = np.flatnonzero(p < q)
        self.b = pos[s[self.a] * n * n + q[self.a] * n + p[self.a]]
        if np.any(self.b < 0):
            raise ValueError('pair block not closed under (p q) <-> (q p)')
        self.neven = len(self.d) + len(self.a)

    def cols(self, M):
        """M Q, columns ordered even then odd."""
        r = np.sqrt(0.5)
        Ma, Mb = M[..., self.a], M[..., self.b]
        return np.concatenate([M[..., self.d], r * (Ma + Mb), r * (Ma - Mb)],
                              axis=-1)

    def both(self, M):
        """Q^T M Q."""
        return self.cols(self.cols(M).swapaxes(-1, -2)).swapaxes(-1, -2)

    def uncols(self, M):
        """M Q^T, back to the ordered pairs of the block."""
        r = np.sqrt(0.5)
        ne, nd = self.neven, len(self.d)
        out = np.empty(M.shape[:-1] + (len(self.idx),), dtype=M.dtype)
        out[..., self.d] = M[..., :nd]
        out[..., self.a] = r * (M[..., nd:ne] + M[..., ne:])
        out[..., self.b] = r * (M[..., nd:ne] - M[..., ne:])
        return out

    def propagator_rows(self, L0b, Kp, Bp):
        """Y = B L of the block (naux, npair), complex, L = (1 - L0 K)^-1 L0,
        from L0 on the block's ordered pairs, K' = Q^T K Q and B' = B Q."""
        ne, naux = self.neven, Bp.shape[0]
        Lp = self.both(L0b)
        R = Lp.real.copy()
        R[:ne, ne:] = -Lp.imag[:ne, ne:]
        R[ne:, :ne] = Lp.imag[ne:, :ne]
        F = np.zeros((2 * naux, len(self.idx)))
        F[:naux, :ne] = Bp[:, :ne]
        F[naux:, ne:] = Bp[:, ne:]
        A = np.eye(len(self.idx)) - R @ Kp
        S = np.linalg.solve(A.T, F.T).T @ R              # F (1 - R K')^-1 R
        Y = np.empty((naux, len(self.idx)), dtype=complex)
        Y[:, :ne] = S[:naux, :ne] + 1j * S[naux:, :ne]
        Y[:, ne:] = S[naux:, ne:] - 1j * S[:naux, ne:]
        return self.uncols(Y)


def _pair_block(n, keep=None, nspin=1):
    """The ordered pairs of `nspin` spin blocks, optionally restricted to
    `keep` (closed under (p q) <-> (q p)), as one `_PairBlock`."""
    return _PairBlock(np.arange(nspin * n * n) if keep is None else np.sort(keep),
                      n, nspin)


def _vertex_parts(vertex, parts):
    """(rung, closing): the W0 exchange in the kernel of L, and in the closing of Sigma."""
    return vertex and parts in ('both', 'rung'), vertex and parts in ('both', 'closing')


def pair_space_self_energy(grid, G, B, W0, vertex, keep=None, mirror=False, parts='both'):
    """
    Sigma_pq(tau) of Eq. sigma_orb in one orthonormal orbital set: the BSE in
    its n^2 ordered pairs and the tau-domain contraction. vertex=False drops
    both exchange terms (the kernel's and the closing's), which is GW on the
    RPA L of the same pairs. G (ntau, n, n), B (naux, n, n).

    mirror=True adds sym(Sigma_x - Sigma_x^(2)), Sigma_x the exchange-closing
    (vertex) term and Sigma_x^(2) its L = L0 part: every vertex diagram beyond
    second order then enters with its mirror image at full weight instead of
    the half that the symmetrization gives each. parts='rung' keeps the W0
    exchange in the kernel of L only (GW with the BSE response), 'closing' in
    the closing of Sigma only (the vertex on the RPA L).

    The BSE is solved in real arithmetic through the (p q) <-> (q p)
    symmetry of the pair space (`_PairBlock`), which is exact. A G of shape
    (nspin, ntau, n, n) is unrestricted (`_pair_space_self_energy_spin`).
    """
    if G.ndim == 4:
        if keep is not None:
            raise NotImplementedError('kept pairs need a closed-shell G')
        if parts != 'both':
            raise NotImplementedError("parts needs a closed-shell G")
        return _pair_space_self_energy_spin(grid, G, B, W0, vertex, mirror)
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    n = B.shape[1]
    keep = None if keep is None else np.flatnonzero(keep.ravel())
    v4 = np.einsum('Ppq,Prs->pqrs', B, B, optimize=True)
    kernel, closing = 2.0 * v4, 2.0 * v4
    closing_x = None
    rung, vertex_closing = _vertex_parts(vertex, parts)
    if rung or vertex_closing:
        w4 = np.einsum('Ppq,PQ,Qrs->pqrs', B, W0, B, optimize=True)
        if rung:
            kernel = kernel - w4.transpose(0, 2, 1, 3)
        if vertex_closing:
            if mirror:
                closing_x = -np.einsum('wsvq->vwsq', w4).reshape(n * n, n * n)
            closing = closing - np.einsum('wsvq->vwsq', w4)
        del w4
    kernel = kernel.reshape(n * n, n * n)
    closing = closing.reshape(n * n, n * n)
    del v4

    # One bosonic frequency at a time. Sigma needs L only as Y = B L (B the
    # left Coulomb factor, rank naux), so the BSE is solved for naux right-hand
    # sides. YC = Y C is accumulated on the tau grid and
    # Sigma(tau_k) = -sum_P B^P G(tau_k) (YC)^P(tau_k).
    G_minus = -np.stack([grid.reflect(G)])[0]                  # G(-tau)
    own = partition(grid.nw('boson'), rank, size)
    T = grid.to_iw['boson']
    wr, wi = grid.to_tau_weights('boson')
    naux = B.shape[0]
    Bf = B.reshape(naux, n * n)
    blk = _pair_block(n, keep)
    ix = np.ix_(blk.idx, blk.idx)
    Kp = blk.both(kernel[ix])
    Bp = blk.cols(Bf[:, blk.idx])
    del kernel
    YC_tau = np.zeros((grid.ntau, naux, n * n))
    for m in own:
        L0 = l0_matsubara(T[m], G, G_minus)
        L0b = L0[ix]
        del L0
        Y = blk.propagator_rows(L0b, Kp, Bp)
        YC = Y @ closing[blk.idx]                                 # (naux, n^2)
        if closing_x is not None:                                 # Sigma_x - Sigma_x^(2)
            YC += (Y - Bf[:, blk.idx] @ L0b) @ closing_x[blk.idx]
        del L0b, Y
        YC_tau += (np.multiply.outer(wr[:, m], YC.real)
                   + np.multiply.outer(wi[:, m], YC.imag))
    sigma = np.empty((grid.ntau, n, n))
    for k in range(grid.ntau):
        sigma[k] = -np.einsum('Ppr,rs,Psq->pq', B, G[k],
                              YC_tau[k].reshape(naux, n, n), optimize=True)
    reduce_sum(sigma, comm)
    return 0.5 * (sigma + sigma.transpose(0, 2, 1))


def l0_spin_matsubara(T_m, G, G_minus):
    """L0(iW_m) of an unrestricted G (nspin, ntau, n, n) on the density pairs
    of every spin, block diagonal: L0^s = `l0_matsubara` of G^s."""
    nspin, n2 = len(G), G.shape[-1] ** 2
    L0 = np.zeros((nspin * n2, nspin * n2), dtype=complex)
    for s in range(nspin):
        blk = slice(s * n2, (s + 1) * n2)
        L0[blk, blk] = l0_matsubara(T_m, G[s], G_minus[s])
    return L0


def spin_pair_kernels(B, W0, vertex, nspin):
    """
    Kernel K and closing C of the unrestricted BSE on the density pairs
    (t u) of spin s, s n^2 + t n + u, from the spin-orbital ones,

        K_{s tu, s' vw} = (tu|vw) - delta_ss' (tv|W0|uw),
        C_{s' vw, s sq} = (vw|sq) - delta_s's (ws|W0|vq):

    v couples every pair of spins, the direct W0 line keeps the spins of
    both lines. With vertex=False the W0 parts are dropped; the third return
    is the closing's W0 part alone (None without the vertex).
    """
    n = B.shape[1]
    n2 = n * n
    v4 = np.einsum('Ppq,Prs->pqrs', B, B, optimize=True).reshape(n2, n2)
    kernel, closing = np.tile(v4, (nspin, nspin)), np.tile(v4, (nspin, nspin))
    closing_x = None
    if vertex:
        w4 = np.einsum('Ppq,PQ,Qrs->pqrs', B, W0, B, optimize=True)
        kx = w4.transpose(0, 2, 1, 3).reshape(n2, n2)
        cx = np.einsum('wsvq->vwsq', w4).reshape(n2, n2)
        closing_x = np.zeros_like(kernel)
        for s in range(nspin):
            blk = slice(s * n2, (s + 1) * n2)
            kernel[blk, blk] -= kx
            closing[blk, blk] -= cx
            closing_x[blk, blk] = -cx
    return kernel, closing, closing_x


def _pair_space_self_energy_spin(grid, G, B, W0, vertex, mirror=False):
    """
    `pair_space_self_energy` of an unrestricted G (nspin, ntau, n, n), one
    orthonormal orbital set for both spins. The BSE couples the density
    pairs of both spins through v (`spin_pair_kernels`), and is solved on
    the rows of B repeated on every spin block, Y_s = sum_s' B L^{s's}, so

        Sigma^s(tau_k) = -sum_P B^P G^s(tau_k) (Y C)^P_s(tau_k),
        (Y C)_s = sum_s' Y_s' . v - Y_s . (ws|W0|vq).

    Spin-flip pairs (t alpha, u beta) take no part: neither v nor the
    spin-diagonal G and W0 reach them from a density pair. Returns
    (nspin, ntau, n, n).
    """
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    nspin, n, naux = len(G), B.shape[1], B.shape[0]
    n2 = n * n
    kernel, closing, closing_x = spin_pair_kernels(B, W0, vertex, nspin)
    closing_x = closing_x if mirror and vertex else None
    G_minus = -np.stack([grid.reflect(g) for g in G])
    T = grid.to_iw['boson']
    wr, wi = grid.to_tau_weights('boson')
    rows = np.tile(B.reshape(naux, n2), (1, nspin))             # B on every spin
    blk = _pair_block(n, nspin=nspin)
    Kp = blk.both(kernel)
    Bp = blk.cols(rows)
    del kernel
    YC_tau = np.zeros((grid.ntau, naux, nspin * n2))
    for m in partition(grid.nw('boson'), rank, size):
        L0 = l0_spin_matsubara(T[m], G, G_minus)
        Y = blk.propagator_rows(L0, Kp, Bp)
        YC = Y @ closing
        if closing_x is not None:                                 # Sigma_x - Sigma_x^(2)
            YC += (Y - rows @ L0) @ closing_x
        YC_tau += (np.multiply.outer(wr[:, m], YC.real)
                   + np.multiply.outer(wi[:, m], YC.imag))
    sigma = np.empty((nspin, grid.ntau, n, n))
    for s in range(nspin):
        for k in range(grid.ntau):
            sigma[s, k] = -np.einsum(
                'Ppr,rs,Psq->pq', B, G[s, k],
                YC_tau[k, :, s * n2:(s + 1) * n2].reshape(naux, n, n), optimize=True)
    reduce_sum(sigma, comm)
    return 0.5 * (sigma + sigma.transpose(0, 1, 3, 2))


def bse_static_screening(grid, G, B, W0, settings):
    """
    The static screening from the BSE response itself, the fixed point of

        W0 = 1 + 2 B L(0) B^T,   L(0) = [1 - L0(0) K]^-1 L0(0),
        K_{tu,vw} = 2 (tu|vw) - (tv|W0|uw),

    in the orthonormal auxiliary metric (v = 1), started from the W0 given.
    L carries the 2v term, so 2 B L B^T is the reducible density response and
    W0 = v + v chi v needs no further Dyson step; with the W0 term dropped it
    is the RPA screening exactly. G (ntau, n, n) and B (naux, n, n) in one
    orthonormal orbital set spanning all orbitals. For an unrestricted G
    (nspin, ntau, n, n) the response is summed over both pairs of spins,
    W0 = 1 + sum_ss' B L^{ss'}(0) B^T, with the kernel of
    `spin_pair_kernels`.
    """
    if G.ndim == 4:
        return _bse_static_screening_spin(grid, G, B, W0, settings)
    n = B.shape[1]
    naux = B.shape[0]
    Bf = B.reshape(naux, n * n)
    G_minus = -grid.reflect(G)
    L0 = l0_matsubara(grid.to_iw['boson'][0], G, G_minus)
    hartree = 2.0 * Bf.T @ Bf
    blk = _pair_block(n)
    Bp = blk.cols(Bf)
    aux_eye = np.eye(naux)
    for _ in range(int(settings.screening_max_cycle)):
        w4 = np.einsum('Ppq,PQ,Qrs->prqs', B, W0, B,
                       optimize=True).reshape(n * n, n * n)
        Kp = blk.both(hartree - w4)
        del w4
        W_new = aux_eye + 2.0 * (blk.propagator_rows(L0, Kp, Bp) @ Bf.T).real
        W_new = 0.5 * (W_new + W_new.T)
        step = float(np.abs(W_new - W0).max())
        W0 = W_new
        if step < settings.screening_tol:
            return W0
    _flag_screening(settings, step)
    return W0


def _bse_static_screening_spin(grid, G, B, W0, settings):
    """`bse_static_screening` of an unrestricted G (nspin, ntau, n, n): the
    fixed point of W0 = 1 + sum_ss' B L^{ss'}(0) B^T, the kernel that of
    `spin_pair_kernels`."""
    nspin, n, naux = len(G), B.shape[1], B.shape[0]
    G_minus = -np.stack([grid.reflect(g) for g in G])
    L0 = l0_spin_matsubara(grid.to_iw['boson'][0], G, G_minus)
    rows = np.tile(B.reshape(naux, n * n), (1, nspin))         # B on every spin
    blk = _pair_block(n, nspin=nspin)
    Bp = blk.cols(rows)
    aux_eye = np.eye(naux)
    for _ in range(int(settings.screening_max_cycle)):
        Kp = blk.both(spin_pair_kernels(B, W0, True, nspin)[0])
        W_new = aux_eye + (blk.propagator_rows(L0, Kp, Bp) @ rows.T).real
        W_new = 0.5 * (W_new + W_new.T)
        step = float(np.abs(W_new - W0).max())
        W0 = W_new
        if step < settings.screening_tol:
            return W0
    _flag_screening(settings, step)
    return W0


class TauBSE:
    """
    The rows Y^P = B^P L of the static-kernel BSE of one G (B^P read as a row
    in pair space), without ever forming L or L0. From L = L0 + L K L0,

        Y(iW) = B L0(iW) + Y(iW) K L0(iW),

    solved by GMRES; every row P is an independent system, so the work is
    (bosonic frequency, block of rows) tasks, round-robin over the ranks. L0 is
    applied in imaginary time, where it is separable,

        (X L0)(iW_m) = sum_k T_mk  G(tau_k)^T X G(-tau_k)^T,

    and the exchange parts of the kernel and of the closing are one map,

        E(Y)_vw = sum_tu Y_tu (tv|W0|uw),     closing exchange = E(Y)^T,

    through B and the eigenvectors of W0 (O(naux^2 n^3) per row set) or, given
    isdf = (X, D) in this orbital basis, on the interpolation grid,

        E(Y) = X^T [(X Y X^T) o (D W0 D^T)] X,    O(M^2 n) per row.

    The grid of a separable RI holds more points than its products' numerical
    rank (10-20 % more for the acenes at the default tolerance): with
    exchange_tol > 0 E runs on the M' points S of `product_pivots`, the
    factors of every point projected onto theirs, D' = C_SS^-1 C_S: D with
    C = (X X^T) o (X X^T); the Hartree part and the rows keep the full B.

    W0 is any static screening in the auxiliary space of B (`screen`): the RPA
    one, or the BSE one this solver itself iterates to. Memory is O(naux n^2)
    per task instead of O(n^4) per frequency, and no n^2 x n^2 inverse is taken.

    An unrestricted G (nspin, ntau, n, n) makes every row a pair of spin
    blocks, Y_s = sum_s' B L^{s's} (nrow, nspin, n, n), and the coupled BSE

        Y_s(iW) = B L0^s(iW) + [sum_s' (Y_s' . B) B - E(Y_s)] L0^s(iW):

    L0 and the exchange act on each spin block with its own G, the Hartree
    part (factor 1 instead of the closed shell's 2) on their sum, so the
    Woodbury preconditioner still inverts all of v at once.

    pairs (n, n) bool restricts L to the kept ordered pairs P of a closed
    shell, L_P = (1 - P L0 P K P)^-1 P L0 P, the dense route's `keep`: the
    rows stay on P, and L0 and the kernel exchange are applied to them only.
    The orbitals are natural orbitals, most occupied first, and P lies in
    (all x O) u (O x all) for the leading block O, so every sandwich runs on
    rectangular blocks, 2 n n_O (n + n_O) per row instead of 2 n^3, where
    that is fewer (n_O < 0.62 n).
    """

    def __init__(self, grid, G, B, settings, isdf=None, pairs=None):
        self.grid, self.G, self.B, self.isdf = grid, G, B, isdf
        self.settings, exchange_tol = settings, settings.exchange_tol
        if isdf is not None and exchange_tol > 0:
            X, D = isdf
            own, L = product_pivots(X, exchange_tol)
            # rank 0's pivots and factors: a near-tie must not split the ranks
            S = broadcast(own, current_comm())
            Dx = (solve_triangular(L[S], L.T @ D, lower=True, trans='T')
                  if np.array_equal(S, own) else np.zeros((len(S), D.shape[1])))
            Dx = lockstep(Dx)
            self.isdf = (np.ascontiguousarray(X[S]), Dx)
        self.naux, self.n = B.shape[0], B.shape[1]
        self.Bf = B.reshape(self.naux, self.n * self.n)
        # closed shell: G (ntau, n, n), rows (n, n), K = 2v - W0; unrestricted:
        # G (nspin, ntau, n, n), rows (nspin, n, n), v once per spin pair
        self.unrestricted = G.ndim == 4
        self.nspin = len(G) if self.unrestricted else 1
        self.row_shape = ((self.nspin, self.n, self.n) if self.unrestricted
                          else (self.n, self.n))
        self.hfac = 1.0 if self.unrestricted else 2.0
        if self.unrestricted:
            self.Gm_T = np.stack([np.ascontiguousarray(
                (-grid.reflect(g)).transpose(0, 2, 1)) for g in G])
        else:
            G_minus = -np.stack([grid.reflect(G)])[0]
            self.Gm_T = np.ascontiguousarray(G_minus.transpose(0, 2, 1))
        self.T = grid.to_iw['boson']
        self.memory_gb = settings.memory_gb
        self._rpa = (None, None, None)
        self.mask, self.no = None, self.n
        if pairs is not None:
            if self.unrestricted:
                raise NotImplementedError('pairs needs a closed-shell G')
            t, u = np.nonzero(pairs)
            # every kept pair has an index below no
            self.no = int(np.minimum(t, u).max()) + 1 if len(t) else 1
            self.mask = pairs.astype(float)
        # the two blocks cost 2 n no (n + no) per row, the dense sandwich 2 n^3
        self.blocked = self.mask is not None and self.no * (self.n + self.no) < self.n ** 2

    def row_blocks(self, size):
        """The row blocks (r0, r1) of every frequency, enough for 2 tasks per rank."""
        nblock = max(1, -(-2 * size // self.grid.nw('boson')))
        edges = np.linspace(0, self.naux, min(nblock, self.naux) + 1).astype(int)
        return list(zip(edges[:-1], edges[1:]))

    def tasks(self, rank, size):
        """This rank's (m, (r0, r1)); the Omega = 0 block b is on rank b % size."""
        blocks = self.row_blocks(size)
        return [(m, b) for m in range(self.grid.nw('boson'))
                for b in blocks][rank::size]

    def screen(self, W0):
        """The static screening W0 (naux, naux) of the kernel and the closing."""
        if self.isdf is not None:
            X, D = self.isdf
            self.Z = D @ W0 @ D.T
            self.rows = max(1, int(self.memory_gb * 1e9 / (16 * self.Z.size)))
            return
        # (tv|W0|uw) = sum_k s_k Dw^k_tv Dw^k_uw, Dw^k = |lam_k|^1/2 U_k^T B
        lam, U = np.linalg.eigh(W0)
        self.sign = np.sign(lam)
        self.Dw = np.ascontiguousarray(np.einsum(
            'Pk,Prs->krs', U * np.sqrt(np.abs(lam)), self.B, optimize=True))

    @staticmethod
    def split(Y):
        """complex rows -> real stack [Re; Im], so every product stays real."""
        return np.concatenate([Y.real, Y.imag]) if np.iscomplexobj(Y) else Y

    @staticmethod
    def join(R, Y):
        if not np.iscomplexobj(Y):
            return R
        return R[:len(Y)] + 1j * R[len(Y):]

    def sandwich_T(self, Y, Lm, Rm):
        """(Lm^T Y Rm)^T = Rm^T Y^T Lm for every real row of Y, as two large
        products over the stacked rows."""
        n, nrow = self.n, len(Y)
        A = (Y.reshape(nrow * n, n) @ Rm).reshape(nrow, n, n)
        A = np.ascontiguousarray(A.transpose(0, 2, 1)).reshape(nrow * n, n)
        return (A @ Lm).reshape(nrow, n, n)

    def restrict(self, Y):
        """Rows Y (nrow, ...) set to zero outside the kept pairs."""
        if self.mask is None:
            return Y
        return (Y.reshape((len(Y), self.n, self.n)) * self.mask).reshape(Y.shape)

    def masked_sandwich(self, Y, Lm, Rm):
        """P o (Lm^T Y Rm) for real rows Y (nrow, n, n) on the kept pairs P,
        from the blocks Y[:, :, O] and Y[:, O, R] (R the rest), or from the
        dense sandwich where the blocks would cost more."""
        if not self.blocked:
            return self.sandwich_T(Y, Lm, Rm).transpose(0, 2, 1) * self.mask
        n, o, nrow = self.n, self.no, len(Y)
        r = n - o
        Yc = np.ascontiguousarray(Y[:, :, :o])                       # (nrow, n, o)
        Yr = np.ascontiguousarray(Y[:, :o, o:])                      # (nrow, o, r)
        # columns O: Lm^T (Y Rm[:, O])
        T1 = (Yc.reshape(nrow * n, o) @ Rm[:o, :o]).reshape(nrow, n, o)
        T1[:, :o] += (Yr.reshape(nrow * o, r) @ Rm[o:, :o]).reshape(nrow, o, o)
        T1 = np.ascontiguousarray(T1.transpose(0, 2, 1)).reshape(nrow * o, n)
        cols = (T1 @ Lm).reshape(nrow, o, n).transpose(0, 2, 1)
        # rows O: (Lm[:, O]^T Y) Rm
        T2 = np.empty((nrow, o, n))
        T2[:, :, :o] = (np.ascontiguousarray(Yc.transpose(0, 2, 1)).reshape(nrow * o, n)
                        @ Lm[:, :o]).reshape(nrow, o, o).transpose(0, 2, 1)
        T2[:, :, o:] = (np.ascontiguousarray(Yr.transpose(0, 2, 1)).reshape(nrow * r, o)
                        @ Lm[:o, :o]).reshape(nrow, r, o).transpose(0, 2, 1)
        out = np.zeros((nrow, n, n))
        out[:, :, :o] = cols
        out[:, :o, :] = (T2.reshape(nrow * o, n) @ Rm).reshape(nrow, o, n)
        out *= self.mask
        return out

    def kernel_exchange(self, Y):
        """E(Y) as the kernel of the BSE needs it: on the kept pairs only."""
        if self.mask is None:
            return self.exchange(Y)
        if self.isdf is not None:
            return self.restrict(self.exchange(Y))
        Ys = self.split(self.restrict(Y))
        acc = np.zeros(Ys.shape)
        for k, s in enumerate(self.sign):
            acc += s * self.masked_sandwich(Ys, self.Dw[k], self.Dw[k])
        return self.join(acc, Y)

    def exchange(self, Y):
        """E(Y)_vw = sum_tu Y_tu (tv|W0|uw) for rows Y (nrow, n, n), or for
        each spin block of rows (nrow, nspin, n, n)."""
        if Y.ndim == 4:
            return self.exchange(Y.reshape(-1, self.n, self.n)).reshape(Y.shape)
        if self.isdf is None:
            Ys = self.split(Y)
            acc = np.zeros(Ys.shape)
            for k, s in enumerate(self.sign):
                acc += s * self.sandwich_T(Ys, self.Dw[k], self.Dw[k])
            return self.join(np.ascontiguousarray(acc.transpose(0, 2, 1)), Y)
        # real rows: a complex Y would promote X and Z to complex products
        X, rows, Ys = self.isdf[0], self.rows, self.split(Y)
        out = np.empty(Ys.shape)
        for a in range(0, len(Ys), rows):
            A = np.matmul(X, np.matmul(Ys[a:a + rows], X.T))
            A *= self.Z
            out[a:a + rows] = np.matmul(X.T, np.matmul(A, X))
        return self.join(out, Y)

    def hartree(self, Y):
        """2 sum_tu Y_tu (tu|vw); unrestricted, sum_s' sum_tu Y_s',tu (tu|vw)
        on every spin block."""
        if not self.unrestricted:
            Ys = self.split(Y).reshape(-1, self.n * self.n)
            return 2.0 * self.join((Ys @ self.Bf.T) @ self.Bf, Y).reshape(Y.shape)
        density = self.split(Y).reshape(-1, self.nspin, self.n * self.n).sum(axis=1)
        H = self.join((density @ self.Bf.T) @ self.Bf, Y)
        return np.repeat(H[:, None], self.nspin, axis=1).reshape(Y.shape)

    def coulomb_rows(self, z):
        """z B^T for rows z (nrow, n^2), in real products; unrestricted, the
        spin blocks of z (nrow, nspin n^2) summed first."""
        if self.unrestricted:
            zs = self.split(z).reshape(-1, self.nspin, self.n * self.n).sum(axis=1)
            return self.join(zs @ self.Bf.T, z)
        return self.join(self.split(z) @ self.Bf.T, z)

    def screening_rows(self, y):
        """The rows sum_ss' B L^{ss'} B^T of the reducible density response,
        2 Y B^T of a closed shell, for raveled rows y."""
        if self.unrestricted:
            return y.reshape(len(y), self.nspin, -1).sum(axis=1) @ self.Bf.T
        return 2.0 * (y.reshape(len(y), -1) @ self.Bf.T)

    def _l0_rows(self, Y, m, G, Gm_T):
        """rows Y L0(iW_m) of one spin, Y (nrow, n, n)."""
        Ys = self.split(np.asarray(Y))
        acc = np.zeros(Ys.shape, dtype=complex)
        if self.mask is not None:
            Ys = Ys * self.mask
            for k in range(self.grid.ntau):
                acc += self.T[m, k] * self.masked_sandwich(Ys, G[k], Gm_T[k])
            if np.iscomplexobj(Y):
                return acc[:len(Y)] + 1j * acc[len(Y):]
            return acc
        for k in range(self.grid.ntau):
            acc += self.T[m, k] * self.sandwich_T(Ys, G[k], Gm_T[k])
        acc = acc.transpose(0, 2, 1)
        if np.iscomplexobj(Y):
            return acc[:len(Y)] + 1j * acc[len(Y):]
        return np.ascontiguousarray(acc)

    def apply_L0(self, Y, m):
        """rows Y L0(iW_m) = sum_k T_mk G(tau_k)^T Y G(-tau_k)^T, each spin
        block of unrestricted rows (nrow, nspin, n, n) with its own G."""
        if not self.unrestricted:
            return self._l0_rows(Y, m, self.G, self.Gm_T)
        return np.stack([self._l0_rows(np.ascontiguousarray(Y[:, s]), m, self.G[s],
                                       self.Gm_T[s]) for s in range(self.nspin)],
                        axis=1)

    def rpa(self, m):
        """(V, (1 - 2 V B^T)^-1 V) with V = B L0(iW_m); the last m is kept.
        Unrestricted: V = B L0^s on every spin block, (1 - sum_s V_s B^T)^-1 V."""
        if self._rpa[0] != m:
            if self.unrestricted:
                rows = np.repeat(self.B[:, None], self.nspin, axis=1)
                V = self.apply_L0(rows, m).reshape(self.naux, -1)
                VB = V.reshape(self.naux, self.nspin, -1).sum(axis=1) @ self.Bf.T
                Minv = np.linalg.inv(np.eye(self.naux) - VB)
            else:
                V = self.apply_L0(self.B, m).reshape(self.naux, -1)
                Minv = np.linalg.inv(np.eye(self.naux) - 2.0 * (V @ self.Bf.T))
            self._rpa = (m, V, Minv @ V)
        return self._rpa[1], self._rpa[2]

    def solve(self, tasks, vertex, guess=None, bubble=False):
        """
        {(vertex, m, r0, r1): Y rows, raveled} for `tasks`, GMRES started from
        guess[key] where it holds one. bubble=True also returns {key: B L0}.

        The Hartree part of K is rank naux, so the RPA operator
        M_R = 1 - 2 B^T B L0 (row action z -> z - 2 (z B^T) V, V = B L0) is
        inverted exactly by Woodbury,
            z M_R^-1 = z + 2 (z B^T) (1 - 2 V B^T)^-1 V,
        and is the right preconditioner: with Y = Yt M_R^-1 the BSE reads
            Yt + (Yt M_R^-1) Wx L0 = B L0,   (Y Wx) = E(Y),
        so GMRES sees only the exchange, and without the vertex Y = B L0 M_R^-1.
        Unrestricted, the 2 is 1 and z B^T sums the spin blocks (`rpa`).
        """
        n = self.n
        guess = guess or {}
        Y, bare = {}, {}
        by_m = {}
        for m, rows_m in tasks:
            by_m.setdefault(m, []).append(rows_m)
        for m, blocks in by_m.items():
            V, VB = self.rpa(m)

            def precond(z):
                return z + self.hfac * (self.coulomb_rows(z) @ VB)

            def forward(y):
                return y - self.hfac * (self.coulomb_rows(y) @ V)

            for r0, r1 in blocks:
                key = (vertex, m, r0, r1)
                rhs = V[r0:r1]
                if bubble:
                    bare[key] = rhs
                if not vertex:
                    Y[key] = precond(rhs).ravel()
                    continue
                prev = guess.get(key)
                x0 = rhs if prev is None else forward(prev.reshape(r1 - r0, -1))
                Y[key] = self._gmres(rhs, x0, m, precond,
                                     f'rows {r0}:{r1}').ravel()
        return (Y, bare) if bubble else Y

    def born(self, tasks):
        """
        {('born', m, r0, r1): rows} of B (L_RPA + L_RPA X L_RPA) for `tasks`:
        the RPA rows plus the first rung of the exchange ladder, X = -E, one
        Picard step of `solve`'s equation from Yt = B L0,
            Y = (B L0) M_R^-1 - [E((B L0) M_R^-1) L0] M_R^-1,
        no GMRES. The rows beyond the exact ones of a truncated vertex.
        """
        Y = {}
        by_m = {}
        for m, rows_m in tasks:
            by_m.setdefault(m, []).append(rows_m)
        for m, blocks in by_m.items():
            V, VB = self.rpa(m)

            def precond(z):
                return z + self.hfac * (self.coulomb_rows(z) @ VB)

            for r0, r1 in blocks:
                nrow = r1 - r0
                y_rpa = precond(V[r0:r1])
                ladder = self.apply_L0(self.kernel_exchange(
                    y_rpa.reshape((nrow,) + self.row_shape)), m).reshape(nrow, -1)
                Y[('born', m, r0, r1)] = (y_rpa - precond(ladder)).ravel()
        return Y

    def _gmres(self, rhs, x0, m, precond, label):
        """Rows Y (nrow, n^2) of Y (1 - K L0) = rhs at iW_m in the
        right-preconditioned form of `solve`, from the start x0 (in Yt)."""
        nrow = len(rhs)
        op = LinearOperator(
            (rhs.size, rhs.size), dtype=complex,
            matvec=lambda yt: (yt + self.apply_L0(
                self.kernel_exchange(precond(yt.reshape(nrow, -1)).reshape(
                    (nrow,) + self.row_shape)), m).ravel()))
        x0 = self.restrict(x0.reshape((nrow,) + self.row_shape))       # a start off P leaves P
        sol, info = gmres(op, rhs.ravel(), x0=x0.ravel(), rtol=self.settings.gmres_tol,
                          atol=0.0, restart=SCGW_VERTEX_GMRES_RESTART,
                          maxiter=SCGW_VERTEX_GMRES_RESTARTS)
        if info != 0:
            flag('scgw_vertex_gmres_unconverged',
                 f'GMRES for the BSE stopped above {self.settings.gmres_tol:.0e} at bosonic '
                 f'frequency {m}, {label} (info={info}); its last iterate is used.',
                 VertexGMRESNotConverged)
        return precond(sol.reshape(nrow, -1))

    def propagate(self, z, m, guess=None):
        """Rows z L_s(iW_m) (nrow, n^2) for any rows z, L_s = L0 (1 - K L0)^-1
        the static BSE propagator of the screening set by `screen`: the
        equation of `solve` with z L0 for B L0, GMRES started from the rows
        `guess` where given (an earlier solution)."""
        V, VB = self.rpa(m)
        nrow = len(z)
        rhs = self.apply_L0(z.reshape((nrow,) + self.row_shape), m).reshape(nrow, -1)

        def precond(y):
            return y + self.hfac * (self.coulomb_rows(y) @ VB)

        if guess is None:
            x0 = rhs
        else:
            # the earlier solution in the preconditioned variable, as `solve`
            prev = guess.reshape(nrow, -1)
            x0 = prev - self.hfac * (self.coulomb_rows(prev) @ V)
        return self._gmres(rhs, x0, m, precond, f'{nrow} propagated rows')

    def propagate_ladder(self, z, m, born=True):
        """Rows z L(iW_m) with L truncated to L_RPA (+ L_RPA X L_RPA with born),
        X = -E: `born` with z L0 for B L0, no GMRES."""
        V, VB = self.rpa(m)
        nrow = len(z)
        rhs = self.apply_L0(z.reshape((nrow,) + self.row_shape), m).reshape(nrow, -1)

        def precond(y):
            return y + self.hfac * (self.coulomb_rows(y) @ VB)

        y_rpa = precond(rhs)
        if not born:
            return y_rpa
        ladder = self.apply_L0(self.kernel_exchange(
            y_rpa.reshape((nrow,) + self.row_shape)), m).reshape(nrow, -1)
        return y_rpa - precond(ladder)


def product_pivots(X, cut):
    """
    Pivoted Cholesky of the product Gram C = (X X^T) o (X X^T) of grid points
    X (M, n) in an orthonormal orbital basis, C_PQ = <f_P|f_Q> for the pair
    vectors f_P(tv) = X_Pt X_Pv. Pivots are taken on the residual relative to
    each point's own C_PP, until every point's is <= cut, so the norm of f_P
    outside span{f_S} is <= cut^1/2 |f_P| for all P. Returns the pivots S and
    the factor L (M, |S|), C_S: = L[S] L^T exactly, L[S] lower triangular.
    """
    M = len(X)
    diag = np.einsum('Pt,Pt->P', X, X) ** 2
    res = diag.copy()
    diag = np.maximum(diag, np.finfo(float).tiny)
    cap = min(M, X.shape[1] * (X.shape[1] + 1) // 2)
    L = np.zeros((M, cap))
    S = []
    while len(S) < cap:
        p = int(np.argmax(res / diag))
        if res[p] <= cut * diag[p]:
            break
        k = len(S)
        col = ((X @ X[p]) ** 2 - L[:, :k] @ L[p, :k]) / np.sqrt(res[p])
        col[S] = 0.0
        L[:, k] = col
        res = np.maximum(res - col * col, 0.0)
        res[p] = 0.0
        S.append(p)
    return np.array(S, dtype=int), np.ascontiguousarray(L[:, :len(S)])


def bse_static_screening_tau(bse, W0, guess=None):
    """
    `bse_static_screening` on the tau route: the fixed point of

        W0 = 1 + 2 Re Y(0) B^T,    Y(0) = B L(0) with the kernel of W0,

    (unrestricted: 1 + sum_s Re Y_s(0) B^T, `TauBSE.screening_rows`),
    Y(0) the GMRES rows of `TauBSE` at Omega = 0, each solve started from the
    last. Returns W0 and the rows, which start the Omega = 0 tasks of the
    self-energy: they lie on the same ranks there.
    """
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    tasks = [(0, b) for i, b in enumerate(bse.row_blocks(size)) if i % size == rank]
    guess = dict(guess or {})
    aux_eye = np.eye(bse.naux)
    settings = bse.settings
    for _ in range(int(settings.screening_max_cycle)):
        bse.screen(W0)
        Y = bse.solve(tasks, True, guess)
        guess.update(Y)
        W_new = np.zeros((bse.naux, bse.naux))
        for (_, _, r0, r1), y in Y.items():
            W_new[r0:r1] = bse.screening_rows(y.reshape(r1 - r0, -1)).real
        reduce_sum(W_new, comm)
        W_new += aux_eye
        W_new = 0.5 * (W_new + W_new.T)
        step = float(np.abs(W_new - W0).max())
        W0 = W_new
        if step < settings.screening_tol:
            return W0, guess
    _flag_screening(settings, step)
    return W0, guess


def _row_range_tasks(bse, lo, hi, rank, size):
    """This rank's (m, (r0, r1)) over the rows lo:hi of every bosonic frequency,
    split like `TauBSE.row_blocks` (enough blocks for 2 tasks per rank)."""
    if hi <= lo:
        return []
    nw = bse.grid.nw('boson')
    nblock = min(max(1, -(-2 * size // nw)), hi - lo)
    edges = np.linspace(lo, hi, nblock + 1).astype(int)
    blocks = list(zip(edges[:-1], edges[1:]))
    return [(m, b) for m in range(nw) for b in blocks][rank::size]


def pair_space_self_energy_tau(bse, W0, vertex, guess=None, mirror=False, parts='both',
                               exact_rows=None, born=True):
    """
    The same Sigma as `pair_space_self_energy`, from the rows Y = B L of the
    `TauBSE` bse with the screening W0: every bosonic frequency is solved, Y
    is moved to the tau grid, and there

        (Y C)^P = 2 sum_vw Y^P_vw (vw|sq) - E(Y^P)^T,
        Sigma(tau_k) = -sum_P B^P G(tau_k) (Y C)^P(tau_k).

    mirror=True adds the exchange closing of Y - B L0 once more (Sigma_x -
    Sigma_x^(2)), the bubble B L0 being the GMRES right-hand side already at
    hand. guess: {(vertex, m, r0, r1): Y} from an earlier call, the GMRES
    start; the returned dict is the next one. parts: see
    `pair_space_self_energy`. Unrestricted, (Y C)_s =
    sum_s' Y_s' . v - E(Y_s)^T and Sigma (nspin, ntau, n, n) per spin.

    exact_rows=k truncates the ladder in the response: the rows 0:k (the
    caller orders them, `scgw_vertex.vertex_self_energy`, rows) are solved
    exactly, the rows k: get L_RPA, plus with born=True its first exchange
    rung (`TauBSE.born`). The closing is applied to every row in full.
    """
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    grid, G, B = bse.grid, bse.G, bse.B
    naux, n = bse.naux, bse.n
    bse.screen(W0)
    rung, closing = _vertex_parts(vertex, parts)
    mirror = mirror and closing
    if exact_rows is None:
        Y = bse.solve(bse.tasks(rank, size), rung, guess, bubble=mirror)
        Y, bare = Y if mirror else (Y, None)
    else:
        if mirror:
            raise NotImplementedError('exact_rows does not take mirror')
        k = int(exact_rows)
        Y = bse.solve(_row_range_tasks(bse, 0, k, rank, size), rung, guess)
        rest = _row_range_tasks(bse, k, naux, rank, size)
        Y.update(bse.born(rest) if (rung and born) else bse.solve(rest, False))
        bare = None

    wr, wi = grid.to_tau_weights('boson')
    shape = bse.row_shape
    sigma = np.zeros((bse.nspin, grid.ntau, n, n))
    own_P = partition(naux, rank, size)
    for k in range(grid.ntau):
        Y_k = np.zeros((naux,) + shape)
        X_k = np.zeros((naux,) + shape) if mirror else None
        for key, y in Y.items():
            r0, r1 = key[2], key[3]
            m = key[1]
            y = y.reshape((r1 - r0,) + shape)
            Y_k[r0:r1] += wr[k, m] * y.real + wi[k, m] * y.imag
            if mirror:
                x = 2.0 * y - bare[key].reshape((r1 - r0,) + shape)  # Y + (Y - B L0)
                X_k[r0:r1] += wr[k, m] * x.real + wi[k, m] * x.imag
        reduce_sum(Y_k, comm)
        Yp = Y_k[own_P]
        YC = bse.hartree(Yp)
        if closing:
            if mirror:
                reduce_sum(X_k, comm)
                Yp = X_k[own_P]
            YC -= bse.exchange(Yp).real.swapaxes(-1, -2)
        if not bse.unrestricted:
            sigma[0, k] = -np.einsum('Ppr,rs,Psq->pq', B[own_P], G[k], YC,
                                     optimize=True)
            continue
        for s in range(bse.nspin):
            sigma[s, k] = -np.einsum('Ppr,rs,Psq->pq', B[own_P], G[s, k], YC[:, s],
                                     optimize=True)
    reduce_sum(sigma, comm)
    sigma = 0.5 * (sigma + sigma.transpose(0, 1, 3, 2))
    return (sigma if bse.unrestricted else sigma[0]), Y
