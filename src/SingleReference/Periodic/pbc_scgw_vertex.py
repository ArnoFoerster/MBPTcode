"""The static GWGammaInf vertex of a dressed k-point Green's function: dense in the pair space
of each momentum sector, the reference, or from rows of the BSE solution
(`pbc_scgw_vertex_tau`)."""
import numpy as np

from src.Base.utils.parallel.mpi_grid import contiguous_block, current_comm, reduce_sum
from src.SingleReference.Periodic.pbc_scgw_sigma import (from_owners, orthonormal_frames,
                                                         static_screening_k)
from src.SingleReference.Periodic.pbc_scgw_vertex_tau import tau_sectors


def l0_sector(T_m, G, G_minus, kQ):
    """L0 of transfer sector Q at one bosonic frequency, block-diagonal in K:
    L0_{(K t u),(K r s)} = sum_k T_mk G^{K+Q}_tr(tau_k) G^K_su(-tau_k);
    (nk, n^2, n^2) blocks."""
    nk, ntau, n = G.shape[0], G.shape[1], G.shape[2]
    out = np.empty((nk, n * n, n * n), dtype=complex)
    for K in range(nk):
        Gp = G[kQ[K]].reshape(ntau, n * n)                       # [(t r)]
        Gm = G_minus[K].reshape(ntau, n * n)                     # [(s u)]
        L = (Gp.T * T_m) @ Gm                                    # [(t r), (s u)]
        out[K] = L.reshape(n, n, n, n).transpose(0, 3, 1, 2).reshape(n * n, n * n)
    return out


def gw_gamma_inf_self_energy_k(grid, screening, G_tau, S, vertex=True, head=False):
    """
    The GWGammaInf correlation self-energy of a closed-shell G^k(tau): GW with
    the BSE response plus the static vertex, the periodic form of
    `GW.scgw_vertex.vertex_self_energy`, in the canonically orthonormalized
    Bloch orbitals of `orthonormal_frames` (n = the most any k-point keeps).

    The two-particle propagator conserves crystal momentum: a pair
    (t at K+Q, u at K) stands for the density c_u^dagger c_t of momentum Q,
    so the pair space splits into Nk sectors of Nk n^2 pairs each. In sector Q

        L0_{(K t u),(K r s)}(tau) = G^{K+Q}_tr(tau) G^K_su(-tau)
        K_{(K1 r s),(K2 t u)} = (1/Nk) [2 (r s|u t) - (r t|W0^{K2-K1}|u s)]
        L(iW) = [1 - L0(iW) K]^-1 L0(iW)
        Sigma^{K+Q}_pq(tau) = -(1/Nk) sum_rs G^K_rs(tau)
                               sum (p r|u t) L_{(K' t u),(K'' v w)}(tau) K_{(K'' v w),(K q s)}

    with (r s|u t) = sum_P B^{K1+Q,K1}_{P,rs} B^{K2,K2+Q}_{P,ut}: every density
    carrying +Q meets one carrying -Q. The order of the indices in each
    integral is fixed by these momenta, and with complex orbitals it matters:
    (r s|t u) and (r s|u t) are equal only for real ones. W0^q = v + W~^q(0)
    is the static RPA screening of the same G. vertex=False drops both W0
    terms, which is GW on the RPA L exactly. head=True adds the q -> 0 head of
    W0, which in orthonormal orbitals is -chi eps^-1_00(q -> 0, 0) times the unit
    matrix in K; the interaction (p r|u t) outside L has none, its integrand
    being odd in q to leading order.

    Sigma(tau) is complex, so L is needed at -iW as well: L(-iW) = L(iW)^dagger
    (G^k(tau) Hermitian), one more solve with the same matrix. Sigma is made
    Hermitian, as the molecular one is made symmetric. With vertex_solver
    'dense' of `screening.settings` a sector costs O((Nk n^2)^3) per bosonic
    frequency; 'tau' solves for rows of L by GMRES to vertex_gmres_tol and
    holds no matrix in pair space. With a k-mesh group in
    `screening` only the irreducible sectors are solved: sector SQ's share of
    Sigma^{Sk} is sector Q's share of Sigma^k rotated, so the star-weighted
    irreducible shares averaged over the group are the full Sigma
    (`pbc_symmetry`); W0 is still built at every transfer. The (sector,
    frequency) pairs are independent and split over ranks; each rank
    contracts its own into its share of Sigma, which is linear in L.
    """
    nk = G_tau.shape[0]
    frames = orthonormal_frames(S, screening.settings.lindep_tol)
    # orthonormal orbitals phi X^k: G~ = X^dagger S G S X, B~ = X^dagger B X,
    # and back Sigma = S X Sigma~ X^dagger S
    left = [x.conj().T @ s for x, s in zip(frames, S)]
    G = np.stack([np.einsum('mp,kpq,qn->kmn', left[k], G_tau[k], left[k].conj().T,
                            optimize=True) for k in range(nk)])
    G_minus = -np.stack([grid.reflect(g) for g in G])
    if len(screening.owned) < nk:
        raise ValueError('gw_gamma_inf_self_energy_k: every sector needs every '
                         'transfer; build KPointDFScreening(..., all_transfers=True)')
    sectors = tau_sectors if screening.settings.vertex_solver == 'tau' else dense_sectors
    sigma = reduce_sum(sectors(grid, screening, G_tau, G, G_minus, frames, vertex, head),
                       current_comm())
    sigma = 0.5 * (sigma + sigma.conj().transpose(0, 1, 3, 2))
    sigma = np.stack([np.einsum('mp,kpq,qn->kmn', left[k].conj().T, sigma[k], left[k],
                                optimize=True) for k in range(nk)])
    return screening.symmetry.symmetrize(sigma)


def dense_sectors(grid, screening, G_tau, G, G_minus, frames, vertex, head):
    """This rank's share of `gw_gamma_inf_self_energy_k` in the orbitals `frames`, from one
    solve in the pair space per irreducible sector and bosonic frequency. G, G_minus: G^k(tau)
    and G^k(-tau) in these orbitals."""
    comm = current_comm()
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    nk, n, kplus = len(G), G.shape[-1], screening.kplus
    # the factors of transfer q come from the rank that builds W0^q (`static_screening_k`)
    Bo = from_owners(lambda q: np.stack([frames[k].conj().T @ screening.B[q][k]
                                         @ frames[kplus[q, k]] for k in range(nk)]), nk, comm)
    W0, w_head = static_screening_k(grid, screening, G_tau, head) if vertex else (None, 0.0)

    T = grid.to_iw['boson']
    wr, wi = grid.to_tau_weights('boson')
    npair = nk * n * n
    eye = np.eye(npair)
    sigma = np.zeros((nk, grid.ntau, n, n), dtype=complex)
    # the irreducible sectors only, each weighted by its star; the group
    # average below completes the sum over Q (`pbc_symmetry`)
    sectors = screening.symmetry.irreducible
    star = screening.symmetry.star_size
    # (sector, m) pairs, sector-major, in contiguous runs: a rank builds the
    # kernel of one or two sectors and solves its own frequencies of them
    nw = grid.nw('boson')
    lo, hi = contiguous_block(len(sectors) * nw, rank, size)
    for i in range(lo // nw, (hi - 1) // nw + 1 if hi > lo else lo // nw):
        freqs = [m for m in range(nw) if lo <= i * nw + m < hi]
        Q = sectors[i]
        kQ = kplus[Q]
        # A_P[(K t u)] = B^{K+Q,K}_{P,tu} = conj(B^{K,K+Q}_{P,ut}), momentum -Q
        A3 = Bo[Q].conj().transpose(1, 0, 3, 2)                  # (naux, nk, n, n)
        naux = A3.shape[0]
        A = A3.reshape(naux, npair)
        kern = (2.0 / nk) * (A.T @ A.conj())
        if vertex:
            X = np.zeros((nk, n, n, nk, n, n), dtype=complex)
            for K1 in range(nk):
                for qx in range(nk):
                    K2 = kplus[qx, K1]
                    # (r t|W0^{K2-K1}|u s): B^{K1+Q,K2+Q}_rt W0 B^{K2,K1}_us
                    X[K1, :, :, K2] = np.einsum(
                        'Prt,PR,Rsu->rstu', Bo[qx][kQ[K1]], W0[qx],
                        Bo[qx][K1].conj(), optimize=True)
            # zero transfer: (r t|S)(S|u s) = delta_rt delta_us, times nk to undo 1/nk
            kern = kern - X.reshape(npair, npair) / nk - w_head * eye
            del X
        M_tau = np.zeros((grid.ntau, naux, npair), dtype=complex)
        for m in freqs:
            L0 = l0_sector(T[m], G, G_minus, kQ)
            L0f = np.zeros((npair, npair), dtype=complex)
            for K in range(nk):
                sl = slice(K * n * n, (K + 1) * n * n)
                L0f[sl, sl] = L0[K]
            del L0
            Amat = eye - L0f @ kern
            # M(iW) = conj(A) L K and M(-iW) = conj(A) L^dagger K = (L A^T)^dagger K
            Z = np.linalg.solve(Amat.T, A.conj().T).T            # conj(A) (1 - L0 K)^-1
            M_plus = (Z @ L0f) @ kern
            LAt = np.linalg.solve(Amat, L0f @ A.T)               # L A^T
            M_minus = LAt.conj().T @ kern
            re = 0.5 * (M_plus + M_minus.conj())                 # transforms of Re M(tau)
            im = -0.5j * (M_plus - M_minus.conj())               # and of Im M(tau)
            M_tau += (np.multiply.outer(wr[:, m], re.real + 1j * im.real)
                      + np.multiply.outer(wi[:, m], re.imag + 1j * im.imag))
        # Sigma is linear in M: this rank's frequencies give their share of it
        M_tau = M_tau.reshape(grid.ntau, naux, nk, n, n)
        for K in range(nk):
            for t in range(grid.ntau):
                # (B^{K+Q,K}_P G^K M_P[K]^T)_pq
                sigma[kQ[K], t] -= star[Q] * np.einsum(
                    'Ppr,rs,Pqs->pq', A3[:, K], G[K, t], M_tau[t, :, K],
                    optimize=True) / nk
    return sigma
