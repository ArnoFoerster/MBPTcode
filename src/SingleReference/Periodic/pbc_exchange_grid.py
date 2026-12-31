"""The screened exchange of the k-point BSE and of the vertex on interpolation points, with FFTs over the k-mesh.

The density-fitted factors of every transfer Q are fitted to products of orbitals on points r_mu of one unit cell,

    L^{k,k+Q}_{P,pq} = sum_mu zeta^Q_{P mu} phi_pk(r_mu)^* phi_q,k+Q(r_mu),

by least squares over all k, p and q. A screened integral then depends on k only through its orbitals and the transfer,

    (p k1, q k2|W|r k3, s k4) = sum_{mu nu} phi_p^* phi_q (r_mu) w^{k2-k1}_{mu nu} phi_r^* phi_s (r_nu),
    w^Q = (zeta^Q)^T W^Q* zeta^{-Q},

so the sums over pairs of k-points are convolutions of w with the amplitudes on the points,

    T^k_{mu nu} = sum_ia phi_a,k+q(r_mu) V_k,ia phi_ik(r_nu)^*.

One vector costs O(nk log nk M^2) for M points, against O(nk^2 (nocc nvirt)^2) from the k-pair blocks: the route for large
cells and dense meshes. The only approximation is the fit, `fit_error`.

`PointExchange` holds the convolutions, for w from any source, on the pairs of `pbc_occupations.transition_layout`: levels may be
partly filled. The antiresonant pairs are made of the complex conjugates of the same orbitals, so `direct` needs no relation between
the phases at k and at -k. The blocks of `pbc_casida` take the orbitals stored at -k, and agree where C(-k) = C(k)^*; so does
`vertex`, which is for a gap.
"""
import os

import numpy as np
import scipy.fft
from pyscf.pbc.dft.numint import KNumInt
from pyscf.pbc.lib.kpts_helper import conj_mapping

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import BYTES_PER_GB, PBC_DLIN_FIT_ERROR_MAX
from src.SingleReference.Periodic.pbc_integrals import zero_transfer
from src.SingleReference.Periodic.pbc_isdf import select_points_kpts
from src.SingleReference.Periodic.pbc_occupations import pair_blocks, transition_layout
from src.SingleReference.Periodic.pbc_symmetry import minus_transfer


class ExchangeFitInaccurate(RuntimeWarning):
    """The interpolation points do not reproduce the factors of the screened exchange well enough for the levels."""


def mesh_index(scaled):
    """(shape, position): the k-points, relative to the first one, as elements of a mesh of that shape, position[k] in C order."""
    scaled = np.asarray(scaled) - scaled[0]
    shape = tuple(len(np.unique(np.round(scaled[:, d] % 1.0, 6) % 1.0)) for d in range(3))
    index = np.round(scaled * shape).astype(int)
    if np.abs(index - scaled * shape).max() > 1e-6 or np.prod(shape) != len(scaled):
        raise ValueError('the k-points are not a uniform mesh')
    position = np.ravel_multi_index(tuple((index % shape).T), shape)
    if len(np.unique(position)) != len(scaled):
        raise ValueError('the k-points are not a uniform mesh')
    return shape, position


class PointExchange:
    """The convolutions of the module docstring.

    phi[k]: (M, nmo) the orbitals on the points; w[Q]: (M, M) the interaction of every transfer; kconserv_pair: that of
    `PBCDFIntegrals`; convolution_gb: the memory of the arrays of one batch of vectors, of which one vector is the least."""

    def __init__(self, cell, kpts, kconserv_pair, phi, w, convolution_gb):
        self.nkpts, self.kconserv_pair, self.phi = len(kpts), kconserv_pair, phi
        self.convolution_gb = convolution_gb
        self.minus = conj_mapping(cell, kpts)                    # of a k-point; -Q has its own index
        self.shape, self.position = mesh_index(cell.get_scaled_kpts(kpts))
        # sum_Q w^Q e^{+iQR}
        self.w_R = scipy.fft.ifftn(self._on_mesh(w), axes=(0, 1, 2), workers=self._workers()) * self.nkpts

    @staticmethod
    def _workers():
        return int(os.environ.get('OMP_NUM_THREADS', 0)) or None

    @property
    def npoints(self):
        return self.phi[0].shape[0]

    def _on_mesh(self, blocks):
        """Blocks per k-point as an array over the mesh (n1, n2, n3, ...)."""
        out = np.empty((len(blocks),) + blocks[0].shape, dtype=np.complex128)
        out[self.position] = blocks
        return out.reshape(self.shape + blocks[0].shape)

    def batches(self, n):
        per = max(1, int(self.convolution_gb * BYTES_PER_GB / (6 * 16 * self.nkpts * self.npoints ** 2)))
        return [slice(i, min(n, i + per)) for i in range(0, n, per)]

    def amplitude(self, q, V, offsets, blocks):
        """T^k of the vectors V (npair, nvec): (nk, nvec, M, M). blocks: the `pair_blocks` of the transfer."""
        kq = self.kconserv_pair[q]
        out = np.zeros((self.nkpts, V.shape[1], self.npoints, self.npoints), dtype=np.complex128)
        for k, pairs in enumerate(blocks):
            if pairs is not None:
                v = pairs.amplitudes(V[offsets[k]:offsets[k + 1]]).transpose(2, 1, 0)                # (vec, a, i)
                out[k] = (self.phi[kq[k]][:, pairs.electrons] @ v) @ self.phi[k][:, pairs.holes].conj().T
        return out

    def reversed(self, q, T):
        """The amplitude of the antiresonant pairs, (T^{-(k+q)})^T at k."""
        return T[self.minus[self.kconserv_pair[q]]].swapaxes(-1, -2)

    def convolve(self, T, vertex=False):
        """vertex False: sum_k' w^{k'-k} T^{k'}; True: sum_k' (w^{k-k'})^* T^{k'}."""
        axes, workers = (0, 1, 2), self._workers()
        X = scipy.fft.fftn(self._on_mesh(T), axes=axes, workers=workers, overwrite_x=True)
        X *= (self.w_R.conj() if vertex else self.w_R)[:, :, :, None]
        X = scipy.fft.ifftn(X, axes=axes, workers=workers, overwrite_x=True)
        return X.reshape(T.shape)[self.position]

    def elements(self, q, R, offsets, blocks):
        """(npair, nvec): sum_{mu nu} phi_a^*(mu) R^k(mu, nu) phi_i(nu) of every pair, with its weight."""
        kq = self.kconserv_pair[q]
        out = np.empty((offsets[-1], R.shape[1]), dtype=np.complex128)
        for k, pairs in enumerate(blocks):
            if pairs is not None:
                block = self.phi[kq[k]][:, pairs.electrons].conj().T @ (R[k] @ self.phi[k][:, pairs.holes])     # (vec, a, i)
                flat = block.transpose(2, 1, 0).reshape(-1, block.shape[0])
                out[offsets[k]:offsets[k + 1]] = pairs.scale[:, None] * flat[pairs.index]
        return out


class GridExchange(PointExchange):
    """W of every transfer on `settings.points_per_orbital` times nmo points, chosen by pivoted Cholesky from the uniform grid
    `coords` of one cell (`pbc_isdf.select_points_kpts`). fit_error: the relative error of the factors of every transfer, in the
    Frobenius norm, flagged above PBC_DLIN_FIT_ERROR_MAX. dfints and W_all: those of the BSE, with the static head, if any. settings: the
    pbc_dlin section of the run's `Numerics`."""

    def __init__(self, dfints, W_all, mo_coeff, coords, settings):
        self.dfints, self.settings = dfints, settings
        ao = KNumInt().eval_ao(dfints.cell, coords, dfints.kpts)
        phi = [x @ c for x, c in zip(ao, mo_coeff)]
        points = select_points_kpts(dfints.cell, dfints.kpts, phi, int(np.ceil(settings.points_per_orbital * dfints.nmo)))[0]
        self.phi = [p[points] for p in phi]                      # (M, nmo) per k
        minus_Q = minus_transfer(dfints.cell, dfints.kpts)
        self.zeta, self.fit_error = [], []
        A = [p @ p.conj().T for p in self.phi]
        for Q in range(dfints.nkpts):
            zeta, error = self._fit(Q, A, dfints.L[Q])
            self.zeta.append(zeta)
            self.fit_error.append(error)
        if not max(self.fit_error) <= PBC_DLIN_FIT_ERROR_MAX:
            flag('pbc_dlin_exchange_fit',
                 f'{len(points)} interpolation points reproduce the factors of the screened exchange to {max(self.fit_error):.1e} at the '
                 f'worst transfer; the levels can be off by about 0.5 eV times that. Raise pbc_dlin.points_per_orbital, or lower '
                 f'pbc_dlin.exchange_spacing where more points do not help.', ExchangeFitInaccurate)
        w = [self.zeta[Q].T @ W_all[Q].conj() @ self.zeta[minus_Q[Q]] for Q in range(dfints.nkpts)]
        super().__init__(dfints.cell, dfints.kpts, dfints.kconserv_pair, self.phi, w, settings.convolution_gb)

    def hartree_kernel(self):
        """(M, M) the bare interaction v at zero transfer, for the electron-hole exchange (`pbc_casida.exchange_factors`):
        (a i|j b) = sum_{mu nu} phi_a^* phi_i (r_mu) v_{mu nu} phi_j^* phi_b (r_nu)."""
        zero, own = zero_transfer(self.dfints), getattr(self.dfints, 'zero_exchange', None)
        zeta = self.zeta[zero]
        if own is not None:
            zeta = self._fit(zero, [p @ p.conj().T for p in self.phi], own)[0]
        return zeta.conj().T @ zeta

    def _fit(self, Q, A, factors):
        """(zeta^Q, its relative error) for the factors (nk, naux, nmo, nmo) of the transfer, from the normal equations
        zeta (D D^H) = L D^H, D the orbital products of the transfer."""
        d, kQ = self.dfints, self.dfints.kconserv_pair[Q]
        gram = sum(A[k].conj() * A[kQ[k]] for k in range(d.nkpts))
        rhs, norm = 0.0, 0.0
        for k in range(d.nkpts):
            L = factors[k]
            rhs = rhs + np.einsum('Ppm,mp->Pm', L @ self.phi[kQ[k]].conj().T, self.phi[k], optimize=True)
            norm += np.linalg.norm(L) ** 2
        scale = 1.0 / np.sqrt(np.diag(gram).real)
        value, vec = np.linalg.eigh(gram * np.outer(scale, scale))
        keep = value > self.settings.fit_cutoff * value[-1]
        half = (rhs * scale) @ (vec[:, keep] / np.sqrt(value[keep]))
        return ((half @ (vec[:, keep] / np.sqrt(value[keep])).conj().T) * scale,
                float(np.sqrt(max(norm - np.linalg.norm(half) ** 2, 0.0) / norm)))

    def fitted_factors(self):
        """L of every transfer in the layout of `PBCDFIntegrals`, from the fit."""
        d = self.dfints
        return [np.stack([np.einsum('Pm,mp,mq->Ppq', self.zeta[Q], self.phi[k].conj(), self.phi[d.kconserv_pair[Q, k]],
                                    optimize=True) for k in range(d.nkpts)]) for Q in range(d.nkpts)]

    def _blocks(self, q):
        return pair_blocks(transition_layout(self.dfints, self.kconserv_pair[q])[0])

    def direct(self, q, V, offsets):
        """(A_scr V, B_scr V) of `pbc_casida.screened_direct_blocks` for the vectors V (npair, nvec) of transfer q."""
        blocks, out = self._blocks(q), np.empty((2,) + V.shape, dtype=np.complex128)
        for part in self.batches(V.shape[1]):
            T = self.amplitude(q, V[:, part], offsets, blocks)
            for i, amplitude in enumerate((T, self.reversed(q, T))):
                out[i][:, part] = self.elements(q, self.convolve(amplitude), offsets, blocks)
        return out[0], out[1]

    def vertex(self, q, X, Y, offsets, kpts):
        """{kp: hole + particle} of `pbc_amplitudes.get_chi_b_vertex` for the target k-points `kpts`, (nstates, nmo, nmo).
        For occupations of 2 and 0."""
        d, blocks = self.dfints, self._blocks(q)
        kr = {kp: int(np.flatnonzero(d.kconserv_pair[q] == kp)[0]) for kp in kpts}
        out = {kp: np.empty((X.shape[1], d.nmo, d.nmo), dtype=np.complex128) for kp in kpts}
        for part in self.batches(X.shape[1]):
            TX, TY = (self.amplitude(q, Z[:, part], offsets, blocks) for Z in (X, Y))
            for virtual in (True, False):
                a, b = (TX, TY) if virtual else (TY, TX)
                R = self.convolve(a + self.reversed(q, b), vertex=True)
                for kp in kpts:
                    n = d.nocc[kr[kp]]
                    row = slice(n, d.nmo) if virtual else slice(0, n)
                    # sum phi_r(nu) R(mu, nu) phi_p^*(mu)
                    out[kp][part, row] = (self.phi[kr[kp]][:, row].T @ R[kr[kp]].swapaxes(-1, -2)) @ self.phi[kp].conj()
        return out
