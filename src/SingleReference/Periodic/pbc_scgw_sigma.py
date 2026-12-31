"""Screening and GW self-energy of a dressed k-point Green's function, in Bloch atomic
orbitals on one IR time axis (`Base.utils.grids.ir_pair`): the building blocks of the
self-consistent cycle in `pbc_scgw`, after Yeh, Iskakov, Zgid and Gull, Phys. Rev. B 106,
235104 (2022).

    Pi^q(tau)    = (2/Nk) sum_k Tr[B^{k+q,k}_P G^k(tau) B^{k,k+q}_Q G^{k+q}(-tau)]
    W~^q(iW)     = [1 - Pi^q(iW)]^-1 - 1
    Sigma^k(tau) = -(1/Nk) sum_q B^{k,k+q}_P G^{k+q}(tau) W~^q_PQ(tau) B^{k+q,k}_Q

with B^{k1,k2}_{P,mu nu} the Gaussian density-fitting factors of the pair phi_mu^{k1*}
phi_nu^{k2} in the orthonormal Coulomb metric, so that (mu_k1 nu_k2 | la_k3 si_k4) =
sum_P B^{k1,k2}_P,mu nu B^{k3,k4}_P,la si when k1 - k2 + k3 - k4 = 0, and B^{k2,k1} =
(B^{k1,k2})^dagger per P. A pair of transfer +q always meets one of transfer -q across an
auxiliary index: Pi^q opens with B^{k+q,k} and closes with B^{k,k+q}. Swapping the two is
invisible on a mesh where every q equals -q, and only there.

The q = 0 divergence. The density-fitted Coulomb kernel has no G = 0 term at q = 0, so the
correlation misses the head of W~ there, an error that vanishes as Nk^-1/3. head=True adds it
(Eqs. 41-42 and A13 of the reference), with the Madelung constant chi of the exchange:

    dSigma^k(tau) = -chi [eps^-1_00(q -> 0, tau) - 1] S^k G^k(tau) S^k

for a cubic crystal; in general chi eps^-1_00 is the Madelung constant of the anisotropic screened interaction.

At every nonzero transfer the G = 0 plane wave rho^{k,k+q} = int e^{-iqr} phi_k^* phi_k+q
enters the polarizability as one more factor beside B^{k,k+q}, which gives

    eps^-1_00(q) = 1 + v_q [Pi_00 + Pi_0P (1 - Pi)^-1_PQ Pi_Q0],  v_q = 4 pi / (Omega q^2),

then extrapolated to q -> 0 by a fit over the smallest |q| shells (`pbc_head_limit`).

Complex data on a real time axis. G^k(tau), Pi^q(tau), W~^q(tau) and Sigma^k(tau) are Hermitian
at every tau. Their real symmetric and imaginary antisymmetric parts are each real in tau, so a
Matsubara function goes back to tau as to_tau[(f + f^T)/2] + i to_tau[(f - f^T)/(2i)]
(`hermitian_to_tau`).

Symmetry and ranks. Pi^q and W~^q are built at the irreducible transfers of the mesh's point
group and time reversal (`pbc_symmetry`); the star-weighted sum averaged over the group is the
full one. The transfers are dealt round-robin over the ranks, and a rank reads the factors of its
own transfers only.
"""
import numpy as np
from pyscf.pbc.tools import madelung

from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, lockstep, partition,
                                              reduce_sum, replicate)
from src.SingleReference.Periodic.pbc_gdf_build import FileGDF
from src.SingleReference.Periodic.pbc_head_limit import (head_limit, inverse_dielectric,
                                                         plane_wave_pairs)
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_symmetry import kmesh_symmetry


def on_rank_zero(build, shape):
    """build() evaluated on rank 0 alone and broadcast, as a complex array."""
    comm = current_comm()
    if comm is None or comm.Get_rank() == 0:
        out = np.ascontiguousarray(build(), dtype=complex).reshape(shape)
    else:
        out = np.empty(shape, dtype=complex)
    return lockstep(out, comm)


def canonical_orthogonalization(S, lindep_tol):
    """X (nao, m) with X^dagger S X = 1, spanning the eigenvectors of S whose
    eigenvalues exceed `lindep_tol` (`Numerics.pbc_scgw`): the orbital
    space a near-linearly-dependent periodic Gaussian basis can still resolve,
    the same rule as pyscf's k-point SCF. A direction of eigenvalue s enters G
    with weight 1/s and multiplies the density-fitting error of every
    integral by it."""
    e, v = np.linalg.eigh(S)
    keep = e > lindep_tol
    return v[:, keep] / np.sqrt(e[keep])


def orthonormal_frames(S, lindep_tol):
    """canonical_orthogonalization of every S^k, zero-padded to the largest
    kept dimension: one orbital count n for the pair space of every k-point,
    the padded orbitals carrying nothing. Rank 0's on every rank: an eigensolver
    turns a degenerate level of S^k as rounding decides, and matrices over the
    frames of two ranks do not add up."""
    comm, frames = current_comm(), None
    if comm is None or comm.Get_rank() == 0:
        X = [canonical_orthogonalization(s, lindep_tol) for s in S]
        n = max(x.shape[1] for x in X)
        frames = [np.pad(x, ((0, 0), (0, n - x.shape[1]))) for x in X]
    return broadcast(frames, comm)


class KPointDFScreening:
    """
    Pi^q(tau) and Sigma^k(tau) from the Gaussian density-fitting factors
    B[q][k] = B^{k,k+q} (naux_q, nao, nao) of a pyscf GDF object.
    O(Nk^2 naux nao^3) per tau point. With a `KMeshSymmetry` only the
    irreducible transfers are read and summed, each weighted by its star
    (`weight`), and every sum over q is completed by the group average
    (`pbc_symmetry`); the trivial group (symmetry=None) reads every q. Under
    MPI a rank reads only the transfers it owns (round-robin, `mine`), so the
    factors are spread over the ranks; B[q] is None for the others.
    all_transfers=True reads every q on every rank (the vertex needs them);
    with a group the GW parts still sum only the irreducible transfers.
    `factors` is where they come from
    (`pbc_gdf_build`): the GDF file of mf.with_df by default, or a
    DistributedGDF that builds them over the ranks without a file.
    It keeps the k-points and the overlaps, which say what crystal it is of, and in
    `numerical_flags` what was flagged about the factors, for the runs it is handed to; in `head_flags`
    what was flagged about the head, for those of them that use it.
    With head=True, for a three-dimensional cell only, it also holds, for every
    nonzero transfer, the G = 0 plane-wave pair density rho[q][k] at the
    minimal image of q, its |q| and the fit to q -> 0 (`limit`, a
    `HeadLimit`), and after each build eps^-1_00(q, iW) - 1 at every transfer
    (last_head_q) and its limit averaged over the directions (last_head).
    `settings` is the pbc_scgw section of the run's `Numerics`.
    """

    def __init__(self, mf, head=False, all_transfers=False, symmetry=None,
                 factors=None, numerics=None):
        self.settings = numerics_or_default(numerics).pbc_scgw
        cell, kpts = mf.cell, np.asarray(mf.kpts)
        nao = cell.nao_nr()
        self.head = bool(head)
        self.numerical_flags, self.head_flags = [], []
        with collecting(self.head_flags):
            self.limit = head_limit(cell, kpts, self.settings.head_shells) if head else None
        self.nkpts, self.kpts = len(kpts), kpts
        self.kplus = get_momentum_transfer_map(cell, kpts)        # [q, k] -> k + q
        self.symmetry = kmesh_symmetry(cell, kpts, False) if symmetry is None else symmetry
        self.transfers = self.symmetry.irreducible
        self.weight = self.symmetry.star_size.astype(float)
        self.owned = (np.arange(self.nkpts) if all_transfers
                      else self.transfers if current_comm() is None else self.mine())
        self.B = [None] * self.nkpts
        with collecting(self.numerical_flags):
            held = (FileGDF(mf.with_df) if factors is None else factors)(kpts, self.kplus, self.owned)
        for q in self.owned:
            self.B[q] = held.pop(q)
        self.last_head = self.last_head_q = None
        self.ovlp = on_rank_zero(mf.get_ovlp, (self.nkpts, nao, nao))
        if self.head:
            self.volume, self.qnorm = cell.vol, self.limit.qnorm
            self.rho = [None] * self.nkpts
            for q, qv in enumerate(self.limit.qvec):
                if self.qnorm[q] < 1e-10 or q not in self.owned:
                    continue
                self.rho[q] = plane_wave_pairs(cell, kpts[self.kplus[q]], qv)

    def mine(self):
        """The irreducible transfers this rank sums, round-robin over the
        ranks of the current communicator."""
        comm = current_comm()
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        return self.transfers[partition(len(self.transfers), rank, size)]

    def polarizability(self, q, G, G_minus, plane_wave=False):
        """Pi^q at one tau point from G^k(tau) and G^k(-tau), (nk, nao, nao);
        plane_wave=True appends the G = 0 plane wave as the last factor."""
        Bq, kq = self.B[q], self.kplus[q]
        if plane_wave:
            Bq = np.concatenate([Bq, self.rho[q][:, None]], axis=1)
        Pi = np.zeros((Bq.shape[1], Bq.shape[1]), dtype=complex)
        for k in range(self.nkpts):
            # B^{k+q,k}_P = (B^{k,k+q}_P)^dagger
            left = np.einsum('Pnm,nl->Pml', Bq[k].conj(), G[k], optimize=True)
            right = Bq[k] @ G_minus[kq[k]]
            Pi += np.einsum('Pml,Qlm->PQ', left, right, optimize=True)
        return (2.0 / self.nkpts) * Pi

    def self_energy(self, q, G, W):
        """This transfer's share of Sigma^k at one tau point, (nk, nao, nao)."""
        Bq, kq = self.B[q], self.kplus[q]
        out = np.empty(G.shape, dtype=complex)
        for k in range(self.nkpts):
            A = Bq[k] @ G[kq[k]]
            AW = np.einsum('PQ,Pml->Qml', W, A, optimize=True)
            out[k] = -np.einsum('Qml,Qnl->mn', AW, Bq[k].conj(), optimize=True)
        return out / self.nkpts

    def exchange(self, q, D):
        """This transfer's share of K^k[D] = (1/Nk) sum_q sum_P B^{k,k+q}_P
        D^{k+q} (B^{k,k+q}_P)^dagger, (nk, nao, nao): Sigma with W = 1, static."""
        Bq, kq = self.B[q], self.kplus[q]
        out = np.empty(D.shape, dtype=complex)
        for k in range(self.nkpts):
            A = (Bq[k] @ D[kq[k]]).transpose(1, 0, 2).reshape(len(D[k]), -1)
            out[k] = A @ Bq[k].conj().transpose(0, 2, 1).reshape(A.shape[1], -1)
        return out / self.nkpts

    def coulomb(self, D):
        """J^k[D] = (1/Nk) sum_k' sum_P B^{k,k}_P Tr[B^{k',k'}_P D^{k'}],
        (nk, nao, nao), from the q = 0 factors."""
        B0 = self.B[0]
        rho = np.einsum('kPab,kba->P', B0, D, optimize=True) / self.nkpts
        return np.einsum('P,kPmn->kmn', rho, B0, optimize=True)


def hermitian_to_tau(grid, f_iw, stat):
    """(nw, n, n) Matsubara values of a function Hermitian at every tau ->
    (ntau, n, n) complex, through its two real-in-tau parts."""
    sym = 0.5 * (f_iw + f_iw.transpose(0, 2, 1))
    anti = -0.5j * (f_iw - f_iw.transpose(0, 2, 1))
    return grid.to_tau(sym, stat) + 1j * grid.to_tau(anti, stat)


def reference_greens_function_k(grid, eps, C, mu):
    """G^k(tau) = -C e^{-(eps - mu) tau} (1 - f) C^dagger of a mean field,
    (nk, ntau, nao, nao)."""
    tau, beta = grid.tau, grid.beta
    out = []
    for e, c in zip(eps, C):
        x = e - mu
        # -(1 - f) e^{-x tau} = -e^{-x tau} / (1 + e^{-beta x}), without overflow
        soft = np.log1p(np.exp(-beta * np.abs(x)))[None, :]
        lw = np.where(x[None, :] >= 0, -x[None, :] * tau[:, None] - soft,
                      x[None, :] * (beta - tau[:, None]) - soft)
        out.append(-np.einsum('mp,kp,np->kmn', c, np.exp(lw), c.conj(),
                              optimize=True))
    return np.stack(out)


def density_matrix_k(grid, G_tau):
    """Per-spin density D^k = -G^k(beta^-), (nk, nao, nao)."""
    return -np.stack([grid.at_beta(g) for g in G_tau])


def gw_self_energy_k(grid, screening, G_tau, head=False):
    """
    Sigma^k(tau) = -(1/Nk) sum_q G^{k+q}(tau) W~^q(tau), with Pi^q and W~^q
    built from the same G. Each rank owns a round-robin share of the
    irreducible transfers; their star-weighted sum is completed by the group
    average. head=True adds the q -> 0 head of W~ (`head_correction_k`), from
    the plane-wave rows of the same Pi.
    """
    comm = current_comm()
    G_minus = -np.stack([grid.reflect(g) for g in G_tau])        # G(-tau) = -G(beta - tau)
    sigma = np.zeros(G_tau.shape, dtype=complex)
    eps_head = np.zeros((screening.nkpts, grid.nw('boson')), dtype=complex)
    for q in screening.mine():
        pw = head and screening.rho[q] is not None
        Pi = np.stack([screening.polarizability(q, G_tau[:, t], G_minus[:, t],
                                                plane_wave=pw)
                       for t in range(grid.ntau)])
        Pi_iw = grid.to_matsubara(Pi, 'boson')
        if pw:
            eps_head[q] = inverse_dielectric_head(Pi_iw, screening, q)
            Pi_iw = Pi_iw[:, :-1, :-1]
        eye = np.eye(Pi_iw.shape[1])
        W_iw = np.stack([np.linalg.solve(eye - p, eye) - eye for p in Pi_iw])
        W = hermitian_to_tau(grid, W_iw, 'boson')
        for t in range(grid.ntau):
            sigma[:, t] += screening.weight[q] * screening.self_energy(q, G_tau[:, t], W[t])
    sigma = screening.symmetry.symmetrize(reduce_sum(sigma, comm))
    if head:
        sigma += head_correction_k(grid, screening, G_tau, _head_on_stars(screening, eps_head))
    return sigma


def inverse_dielectric_head(Pi_iw, screening, q):
    """eps^-1_00(q, iW) - 1 = v_q [Pi_00 + Pi_0P (1 - Pi)^-1_PQ Pi_Q0] at every
    bosonic sampling frequency, from Pi with the plane wave as its last factor."""
    v = 4.0 * np.pi / (screening.volume * screening.qnorm[q] ** 2)

    def screened(m, x):
        return np.linalg.solve(np.eye(len(x)) - Pi_iw[m][:-1, :-1], x)

    return inverse_dielectric(v, Pi_iw, screened)


def _head_on_stars(screening, eps_head):
    """eps^-1_00(q) - 1 summed over the ranks and copied from each
    irreducible transfer to its star: a scalar of q is invariant on it."""
    return reduce_sum(eps_head, current_comm())[screening.symmetry.rep]


def head_correction_k(grid, screening, G_tau, eps_head):
    """dSigma^k(tau) = -dchi(tau) S^k G^k(tau) S^k, dchi the head of the screened
    minus that of the bare interaction (`HeadLimit.shift`); eps_head (nk, nw_b)
    holds eps^-1_00(q, iW) - 1 at every nonzero transfer."""
    head_iw = screening.limit.shift @ eps_head
    screening.last_head = screening.limit.average @ eps_head    # its mean over directions at q -> 0, for inspection
    screening.last_head_q = eps_head       # eps^-1_00(q, iW) - 1 at every transfer
    head_tau = grid.to_tau(head_iw[:, None], 'boson')[:, 0]
    S = screening.ovlp
    return np.stack([-head_tau[:, None, None]
                     * np.einsum('mp,kpq,qn->kmn', S[k], G_tau[k], S[k], optimize=True)
                     for k in range(len(G_tau))])


def from_owners(build, n, comm):
    """[build(i) for i in range(n)], complex arrays, each made by the rank that owns i
    (round-robin, `partition`) and handed to the others."""
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    own = {i: np.ascontiguousarray(build(i)) for i in partition(n, rank, size)}
    out = []
    for i in range(n):
        shape = broadcast(own[i].shape if i in own else None, comm, root=i % size)
        out.append(own[i] if i in own else np.empty(shape, dtype=complex))
        if size > 1:
            replicate(out[-1], comm=comm, root=i % size)
    return out


def static_screening_k(grid, screening, G_tau, head=False):
    """(W0, h): W0^q = [1 - Pi^q(iW = 0)]^-1 for every transfer q, in the orthonormal
    auxiliary metric, from the RPA polarizability of G, and the head h, chi eps^-1_00(q -> 0,
    iW = 0) in a cubic crystal, that W0 misses at q = 0 (0 without `head`): the interaction h S^k_mn S^k'_ls
    between two densities that carry no momentum. Over ranks W0^q belongs to the factors
    of the rank that owns q (`from_owners`): two fits of one transfer may differ by a rotation of
    the auxiliary functions, so it meets the factors of that rank only."""
    comm = current_comm()
    G_minus = -np.stack([grid.reflect(g) for g in G_tau])
    to_static = grid.to_iw['boson'][0]
    if len(screening.owned) < screening.nkpts:
        raise ValueError('static_screening_k returns W0 at every transfer; build '
                         'KPointDFScreening(..., all_transfers=True)')
    eps_head = np.zeros((screening.nkpts, 1), dtype=complex)

    def inverse(q):
        pw = head and screening.rho[q] is not None
        P0 = sum(to_static[t] * screening.polarizability(q, G_tau[:, t], G_minus[:, t],
                                                         plane_wave=pw)
                 for t in range(grid.ntau))
        if pw:
            eps_head[q] = inverse_dielectric_head(P0[None], screening, q)
            P0 = P0[:-1, :-1]
        return np.linalg.inv(np.eye(len(P0)) - P0)

    # every transfer: W0 lives in each transfer's own auxiliary basis, which
    # the group does not rotate
    W0 = from_owners(inverse, screening.nkpts, comm)
    if not head:
        return W0, 0.0
    shift = screening.limit.shift @ reduce_sum(eps_head, comm)[:, 0]
    return W0, screening.limit.madelung + float(shift.real)


def coulomb_exchange_k(screening, S, dm, chi=0.0):
    """
    (J^k[D], K^k[D]) of a density D from the density-fitting factors in
    memory, pyscf's GDF get_jk. chi is the Madelung constant of
    exxdiv='ewald' (0 for None): K gains chi S D S, the probe-charge
    correction of the q = 0 exchange. Each rank adds K of the irreducible
    transfers it owns, weighted by their stars, the owner of q = 0 adds J and
    the probe charge; K is completed by the group average (exact for a
    symmetric D) and the sum is on every rank.
    """
    comm = current_comm()
    mine = screening.mine()
    if 0 in mine and screening.B[0] is None:
        raise ValueError('coulomb_exchange_k: the q = 0 factors are not on their owner')
    JK = np.zeros((2,) + dm.shape, dtype=complex)
    for q in mine:
        JK[1] += screening.weight[q] * screening.exchange(q, dm)
        if q == 0:
            JK[0] = screening.coulomb(dm)
            JK[1] += chi * S @ dm @ S
    reduce_sum(JK, comm)
    return JK[0], screening.symmetry.symmetrize(JK[1])


def fock_matrix_k(screening, hcore, S, dm, chi=0.0):
    """F^k = h^k + J^k[2D] - K^k[2D]/2 from the factors in memory
    (`coulomb_exchange_k`), D the per-spin density."""
    vj, vk = coulomb_exchange_k(screening, S, 2.0 * dm, chi)
    return hcore + vj - 0.5 * vk


def exchange_madelung(mf):
    """chi of the mean field's exxdiv: pyscf's Madelung constant for 'ewald',
    0 for None; GDF supports no other."""
    if mf.exxdiv is None:
        return 0.0
    if mf.exxdiv != 'ewald':
        raise ValueError(f"exxdiv={mf.exxdiv!r}; 'ewald' or None")
    return float(madelung(mf.cell, np.asarray(mf.kpts)))
