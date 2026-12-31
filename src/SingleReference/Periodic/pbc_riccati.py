"""The k-point BSE in a space-time grid subspace (Riccati-THC).

The Riccati equation B + A T + T A + T B T = 0 of the BSE at transfer q with amplitudes in THC form, T = u Z u^H on

    u_{P,tau}(k i a) = phi_ik(r_P) phi_a,k+q(r_P)^* e^{-(e_a,k+q - e_ik) tau},

Galerkin-projected onto the span of the u, is the Casida problem of the projected A and B (Pimpel, Morales, Grueneis and
Pierce, arXiv:2611.26871, for the ring-CCD form). r_P runs over one unit cell. Folding a supercell calculation gives one
such vector per point of the cell and transfer, so the dimension at each q is set by the cell and does not grow with the
k-mesh, against nk nocc nvirt pairs of the dense problem.

The time-reversal-adapted B couples the same pair functions as A, so one subspace serves X and Y.

A and B are never stored in the pair space: each k-pair block is projected as it is made. This is the cheap order for a
small cell, nocc nvirt below the subspace dimension; for a large cell the exchange acts on the basis vectors through
`pbc_exchange_grid.GridExchange`.
"""
import numpy as np
from pyscf.pbc.dft.numint import KNumInt
from scipy.linalg import qr

from src.SingleReference.LinearResponse.casida import casida_eigensolve
from src.SingleReference.Periodic.pbc_casida import (build_bse_matrices, build_chi0_aux, pair_energies,
                                                     screened_direct_blocks)
from src.SingleReference.Periodic.pbc_occupations import occupied_counts, stacked_Lw


def uniform_points(cell, spacing):
    """Uniform grid of one cell with at most `spacing` (Bohr) between neighbours along each lattice vector."""
    a = cell.lattice_vectors()
    n = np.ceil(np.linalg.norm(a, axis=1) / spacing).astype(int)
    f = np.stack(np.meshgrid(*[np.arange(m) / m for m in n], indexing='ij'), axis=-1).reshape(-1, 3)
    return f @ a


def static_screening(dfints):
    """The static RPA W of every transfer by inversion, without an eigenvalue problem in the pair space."""
    out = []
    for kconserv in dfints.kconserv_pair:
        Pi = build_chi0_aux(dfints, kconserv, 0.0, mo_energy=dfints.mo_energy)
        out.append(np.linalg.inv(np.eye(len(Pi)) - Pi))
    return out


def local_excitons(A, B):
    """(Omega, X, Y) of one transfer on this rank alone: over MPI every rank has its own transfers, so the eigensolver must
    not spread a large problem over them."""
    return casida_eigensolve([A + B, A - B], factor='apb', local=True)[:3]


class SpaceTimeSubspace:
    """The BSE of every transfer in a subspace of `settings.per_orbital` times nmo space-time vectors.

    dfints: integrals of the BSE (with the static head, if any); mo_coeff: their orbitals (nk, nao, nmo). Occupations
    other than 2 and 0 are refused: the pair layout would count every partly filled orbital as full.
    settings: the pbc_dlin section of the run's `Numerics`. exchange: a `GridExchange` for the screened exchange,
    None for the k-pair blocks.
    """

    def __init__(self, dfints, mo_coeff, settings, exchange=None):
        occupied_counts(dfints.mo_occ)
        self.dfints, self.exchange, self.settings = dfints, exchange, settings
        self.size = int(np.ceil(settings.per_orbital * dfints.nmo))
        self.sketch = int(np.ceil(settings.sketch_oversample * self.size))
        ao = KNumInt().eval_ao(dfints.cell, uniform_points(dfints.cell, settings.subspace_spacing), dfints.kpts)
        self.phi = [x @ c for x, c in zip(ao, mo_coeff)]
        e, n = dfints.mo_energy, dfints.nocc
        self.gap = min(x[m] for x, m in zip(e, n)) - max(x[m - 1] for x, m in zip(e, n))
        if self.gap <= 0:
            raise ValueError('the space-time vectors need a gap')
        self.taus = np.asarray(settings.time_points) / self.gap

    def pair_values(self, q):
        """phi_ik(r_P) phi_a,k+q(r_P)^* in the pair layout of transfer q, (npair, npoint)."""
        d, kq = self.dfints, self.dfints.kconserv_pair[q]
        out = []
        for k in range(d.nkpts):
            o, v = self.phi[k][:, :d.nocc[k]], self.phi[kq[k]][:, d.nocc[kq[k]]:].conj()
            out.append((o[:, :, None] * v[:, None, :]).reshape(len(o), -1).T)
        return np.concatenate(out)

    def basis(self, q):
        """Orthonormal basis (npair, dim) of the vectors a column-pivoted QR picks from every point and time; the pairs
        weigh 1 / (e_a - e_i) in the choice. None if the pair space is no larger than the subspace."""
        delta = pair_energies(self.dfints, self.dfints.kconserv_pair[q], self.dfints.mo_energy)
        if len(delta) <= self.size:
            return None
        values = self.pair_values(q)
        damping = np.exp(-(delta - self.gap)[:, None] * self.taus)            # largest factor 1 at every time
        rng = np.random.default_rng(self.settings.sketch_seed)
        G = rng.standard_normal((self.sketch, len(delta))) / delta
        Z = np.concatenate([(G * f) @ values for f in damping.T], axis=1)
        pick = qr(Z, mode='r', pivoting=True, overwrite_a=True, check_finite=False)[1][:self.size]
        tau, point = np.divmod(pick, values.shape[1])
        Q, R = qr(values[:, point] * damping[:, tau], mode='economic', overwrite_a=True, check_finite=False)
        size = np.abs(np.diag(R))
        if size.min() < self.settings.dependence_min * size.max():
            raise RuntimeError(f'transfer {q}: the space-time vectors are linearly dependent; refine the grid')
        return Q

    def projected(self, q, W_all, Q):
        """Q^H A Q and Q^H B Q of the BSE at transfer q."""
        d = self.dfints
        kq = d.kconserv_pair[q]
        M, _, offsets = stacked_Lw(d, kq, weight_unit=2.0)[:3]
        w = 1.0 / d.nkpts
        hartree = M @ Q
        hartree = 2.0 * w * hartree.conj().T @ hartree
        A = Q.conj().T @ (pair_energies(d, kq, d.mo_energy)[:, None] * Q) + hartree
        B = hartree.copy()
        if self.exchange is not None:
            AQ, BQ = self.exchange.direct(q, Q, offsets)
        else:
            parts = [Q[offsets[k]:offsets[k + 1]] for k in range(d.nkpts)]
            AQ, BQ = np.zeros_like(Q), np.zeros_like(Q)
            for ki, kj, A_scr, B_scr in screened_direct_blocks(d, q, W_all):
                rows = slice(offsets[ki], offsets[ki + 1])
                AQ[rows] += A_scr @ parts[kj]
                BQ[rows] += B_scr @ parts[kj]
        A -= w * Q.conj().T @ AQ
        B -= w * Q.conj().T @ BQ
        return 0.5 * (A + A.conj().T), 0.5 * (B + B.conj().T)

    def solve(self, q, W_all):
        """(Omega, X, Y) of transfer q, X and Y back in the pair space (npair, dim)."""
        Q = self.basis(q)
        if Q is None:
            return local_excitons(*build_bse_matrices(self.dfints, q, W_all, mo_energy=self.dfints.mo_energy))
        Omega, x, y = local_excitons(*self.projected(q, W_all, Q))
        return Omega, Q @ x, Q @ y
