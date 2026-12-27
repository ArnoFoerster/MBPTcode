"""The static GWGammaInf vertex of a dressed k-point Green's function from rows of the BSE
solution: no matrix in the pair space, so meshes whose momentum sectors are too large for
`pbc_scgw_vertex` stay within reach.

In canonically orthonormalized Bloch orbitals (n per k-point) a row Y of sector Q is one n x n
matrix Y_K per k-point, its first index at K+Q and its second at K. With the pair factors

    A_P(K t u) = B^{K+Q,K}_{P,tu},    C_P(K t u) = B^{K,K+Q}_{P,ut} = conj(A_P(K t u)),

the self-energy of the dense route needs of L only the rows M = C L K,

    Sigma^{K+Q}_pq(tau) = -(1/Nk) sum_P sum_rs A_P(K p r) G^K_rs(tau) M_P(K q s)(tau),

and Y = C L solves Y = C L0 + Y K L0 by GMRES (`GW.scgw_vertex_bse.TauBSE.solve`), where

    (Y L0(iW))_K = sum_k T(iW, tau_k) [G^{K+Q}(tau_k)]^T Y_K [G^K(-tau_k)]^T
    Y K          = (2/Nk) (Y A^T) C - E(Y) / Nk - h Y
    E(Y)_{K2}    = sum_{K1,l} s_l [D^{K1+Q,K2+Q}_l]^T Y_{K1} conj(D^{K1,K2}_l).

The D_l are the factors in the eigenvectors of W0^{K2-K1}, scaled by the root of |eigenvalue|, s_l
its sign, and h, chi eps^-1_00(q -> 0, 0) in a cubic crystal, is the head: one more auxiliary function
sqrt(Nk h) delta_ab at zero transfer.

G^k(tau) is Hermitian and not real, so Y(-iW) is not the conjugate of Y(iW): the swap of a pair,
which makes it so in a molecule, leads to sector -Q. Every frequency is solved at both signs, with
T(-iW, tau) = conj(T(iW, tau)).
"""
import numpy as np

from src.Base.numerics.constants import BYTES_PER_GB, SCGW_VERTEX_GMRES_RESTART
from src.Base.numerics.numerics import ScGWVertexNumerics
from src.Base.utils.parallel.mpi_grid import current_comm
from src.SingleReference.GW.scgw_vertex_bse import TauBSE
from src.SingleReference.Periodic.pbc_scgw_sigma import from_owners, static_screening_k

COMPLEX_BYTES = 16


def signed_bosons(grid):
    """(T, w) over the bosonic points 0, +W_1, +W_2, ..., -W_1, -W_2, ... of an `IRPair`:
    f(iW_j) = sum_k T[j, k] f(tau_k) and f(tau_k) = sum_j w[k, j] f(iW_j) for any complex f(tau)."""
    T = grid.to_iw['boson']
    wr, wi = grid.to_tau_weights('boson')
    half = 0.5 * (wr - 1j * wi)[:, 1:]
    return (np.concatenate([T, T[1:].conj()]),
            np.concatenate([wr[:, :1] + 0j, half, half.conj()], axis=1))


def screened_lines(grid, screening, G_tau, frames, head):
    """(D, s, h): D[q][k] = D^{k,k+q}_l (naux_q, n, n) with sum_l s[q][l] D_l,ab conj(D_l,cd) =
    sum_PR B_P,ab W0^q_PR conj(B_R,cd) in the orbitals `frames`, and the head h of the RPA
    screening W0 of G. Each transfer's lines are contracted by the rank whose factors W0^q belongs
    to (`static_screening_k`)."""
    W0, h = static_screening_k(grid, screening, G_tau, head)
    comm, signs = current_comm(), {}

    def lines(q):
        lam, U = np.linalg.eigh(0.5 * (W0[q] + W0[q].conj().T))
        signs[q] = np.sign(lam) + 0j
        U = U * np.sqrt(np.abs(lam))
        return np.stack([np.tensordot(U.T, orthonormal_factors(screening, frames, q, k), axes=1)
                         for k in range(screening.nkpts)])

    D = from_owners(lines, screening.nkpts, comm)
    return D, [s.real for s in from_owners(signs.get, screening.nkpts, comm)], h


def orthonormal_factors(screening, frames, q, k):
    """B^{k,k+q} in the orbitals `frames`, (naux_q, n, n)."""
    return frames[k].conj().T @ screening.B[q][k] @ frames[screening.kplus[q, k]]


class SectorTauBSE(TauBSE):
    """
    `TauBSE` of one momentum sector Q: its solver on rows (nrow, nk, n, n), with the maps of the
    module docstring. A frequency m counts the points of `signed_bosons`.

    kplus: [q, k] -> k + q. G, G_minus: G^k(tau) and G^k(-tau), (nk, ntau, n, n). A: the pair
    factors A_P(K t u), (naux, nk, n, n). settings: a `ScGWVertexNumerics`, of which gmres_tol and
    memory_gb are read.
    """

    def __init__(self, grid, kplus, Q, G, G_minus, A, settings):
        self.grid, self.kplus, self.kQ, self.settings = grid, kplus, kplus[Q], settings
        self.G, self.Gm_T = G, np.ascontiguousarray(G_minus.transpose(0, 1, 3, 2))
        self.naux, self.nk, self.n = A.shape[:3]
        self.A, self.C = A, A.conj()
        self.Af, self.Cf = (x.reshape(self.naux, -1) for x in (self.A, self.C))
        self.T, self.weights = signed_bosons(grid)
        self.row_shape = A.shape[1:]
        self.hfac = 2.0 / self.nk
        self.mask = None
        self.memory = settings.memory_gb * BYTES_PER_GB
        self.lines, self.head = None, 0.0
        self._rpa = (None, None, None)

    def screen(self, lines, head=0.0):
        """The static screening of the kernel: (D, s) of `screened_lines`, and its head."""
        self.lines, self.head = lines, head

    def row_blocks(self, count):
        """The rows cut into at least `count` blocks (r0, r1), and so many that the Krylov space
        of one fits the working set."""
        krylov = COMPLEX_BYTES * self.Af.shape[1] * (SCGW_VERTEX_GMRES_RESTART + 1)
        count = min(self.naux, max(count, int(np.ceil(self.naux * krylov / self.memory))))
        edges = np.linspace(0, self.naux, count + 1).astype(int)
        return list(zip(edges[:-1], edges[1:]))

    def tasks(self, count):
        """[(m, (r0, r1))] of every frequency, at least `count` of them where there are rows."""
        blocks = self.row_blocks(int(np.ceil(count / len(self.T))))
        return [(m, b) for m in range(len(self.T)) for b in blocks]

    def coulomb_rows(self, z):
        """z A^T for rows z (nrow, nk n^2)."""
        return z @ self.Af.T

    def hartree(self, Y):
        """(2/Nk) (Y A^T) C."""
        return self.hfac * (self.coulomb_rows(Y.reshape(len(Y), -1)) @ self.Cf).reshape(Y.shape)

    def apply_L0(self, Y, m):
        """Y L0(iW_m)."""
        out = np.empty(Y.shape, dtype=complex)
        for K, KQ in enumerate(self.kQ):
            rows = np.ascontiguousarray(Y[:, K])
            total = np.zeros(rows.shape, dtype=complex)
            for t, factor in enumerate(self.T[m]):
                total += factor * self.sandwich_T(rows, self.G[KQ, t], self.Gm_T[K, t])
            out[:, K] = total.transpose(0, 2, 1)
        return out

    def rpa(self, m):
        """(V, [1 - (2/Nk) V A^T]^-1 V) with V = C L0(iW_m); the last m is kept."""
        if self._rpa[0] != m:
            V = self.apply_L0(self.C, m).reshape(self.naux, -1)
            body = np.eye(self.naux) - self.hfac * self.coulomb_rows(V)
            self._rpa = (m, V, np.linalg.solve(body, V))
        return self._rpa[1], self._rpa[2]

    def exchange(self, Y):
        """E(Y) / Nk + h Y, the part of -K beyond the Hartree term. Both orders of the products are
        exact; the block of one pair of k-points is taken where it costs less and fits."""
        n, nrow = self.n, len(Y)
        out = np.zeros(Y.shape, dtype=complex)
        for qx, (D, sign) in enumerate(zip(*self.lines)):
            naux = len(sign)
            fits = COMPLEX_BYTES * n ** 4 <= self.memory
            cheaper = n * (naux + nrow) < 2 * naux * nrow
            apply = self.block_exchange if fits and cheaper else self.line_exchange
            for K1 in range(self.nk):
                out[:, self.kplus[qx, K1]] += apply(Y[:, K1], D[self.kQ[K1]], D[K1], sign)
        return out / self.nk + self.head * Y

    kernel_exchange = exchange

    def block_exchange(self, Y, left, right, sign):
        """sum_l s_l left_l^T Y conj(right_l) for rows Y (nrow, n, n), through the n^2 x n^2 matrix
        of the lines: n^4 (naux + nrow)."""
        n, naux = self.n, len(sign)
        X = (left.reshape(naux, -1) * sign[:, None]).T @ right.conj().reshape(naux, -1)
        X = X.reshape(n, n, n, n).transpose(0, 2, 1, 3).reshape(n * n, n * n)  # [(r t), (s u)] -> [(r s), (t u)]
        return (Y.reshape(len(Y), -1) @ X).reshape(Y.shape)

    def line_exchange(self, Y, left, right, sign):
        """The same line by line: 2 n^3 naux nrow, as many lines at a time as fit."""
        n, nrow = self.n, len(Y)
        rows, out = Y.reshape(nrow * n, n), np.zeros((nrow * n, n), dtype=complex)
        step = max(1, int(self.memory / (COMPLEX_BYTES * nrow * n * n)))
        for a in range(0, len(sign), step):
            s = sign[a:a + step]
            half = rows @ right[a:a + step].conj().transpose(1, 0, 2).reshape(n, -1)       # [i r, l u]
            half = half.reshape(nrow, n, len(s), n).transpose(0, 3, 2, 1).reshape(nrow * n, -1)   # [i u, l r]
            out += half @ (s[:, None, None] * left[a:a + step]).reshape(-1, n)             # [i u, t]
        return out.reshape(nrow, n, n).transpose(0, 2, 1)

    def closing_rows(self, m, block, vertex):
        """The rows M = Y K (nrow, nk, n, n) at iW_m, without the exchange if not `vertex`."""
        Y = self.solve([(m, block)], vertex)[(vertex, m) + tuple(block)]
        Y = Y.reshape((-1,) + self.row_shape)
        return self.hartree(Y) - self.exchange(Y) if vertex else self.hartree(Y)

    def add_self_energy(self, sigma, m, block, M, factor):
        """factor * -(1/Nk) sum_P A_P G^K(tau) M_P^T added to sigma[K+Q] (nk, ntau, n, n), for the
        rows M of one block at iW_m: their share of Sigma(tau), which is linear in M."""
        n = self.n
        A = self.A[slice(*block)]
        for K, KQ in enumerate(self.kQ):
            left = A[:, K].reshape(-1, n)                                                  # [P p, r]
            right = M[:, K].transpose(1, 0, 2).reshape(n, -1).T                            # [P s, q]
            for t, weight in enumerate(self.weights[:, m]):
                AG = (left @ self.G[K, t]).reshape(-1, n, n).transpose(1, 0, 2).reshape(n, -1)
                sigma[KQ, t] -= (factor * weight / self.nk) * (AG @ right)


def tau_sectors(grid, screening, G_tau, G, G_minus, frames, vertex, head):
    """This rank's share of the self-energy of `pbc_scgw_vertex.gw_gamma_inf_self_energy_k`, summed
    over the irreducible sectors with the weight of their stars, in the orbitals `frames`.

    G, G_minus: G^k(tau) and G^k(-tau) in these orbitals. The tasks (sector, frequency, block of
    rows) are independent and dealt round-robin over the ranks."""
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    settings = ScGWVertexNumerics(gmres_tol=screening.settings.vertex_gmres_tol,
                                  memory_gb=screening.settings.vertex_memory_gb)
    D, sign, h = screened_lines(grid, screening, G_tau, frames, head) if vertex else (None, None, 0.0)
    sectors, star = screening.symmetry.irreducible, screening.symmetry.star_size
    # A_P(K t u) = conj(B^{K,K+Q}_{P,ut}), of one rank for all
    factors = from_owners(lambda i: np.stack(
        [orthonormal_factors(screening, frames, sectors[i], k).conj().transpose(0, 2, 1)
         for k in range(screening.nkpts)], axis=1), len(sectors), comm)
    sigma = np.zeros(G.shape, dtype=complex)
    dealt = 0
    for Q, A in zip(sectors, factors):
        bse = SectorTauBSE(grid, screening.kplus, Q, G, G_minus, A, settings)
        if vertex:
            bse.screen((D, sign), h)
        tasks = bse.tasks(2 * size / len(sectors))
        for m, block in tasks[(rank - dealt) % size::size]:
            bse.add_self_energy(sigma, m, block, bse.closing_rows(m, block, vertex), star[Q])
        dealt += len(tasks)
    return sigma
