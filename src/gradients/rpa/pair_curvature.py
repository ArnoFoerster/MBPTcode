"""The direct-RPA pair state along a magnetic direction, on a three-index
factor: the field side of `berry_curvature` without a matrix over pairs.

With v_I = sqrt(2) B_ia over the pairs I = ia, (naux, nov), the pair Hamiltonian
of (b, b+) and its resolvent are

    H = diag(d, d) + u u^T,   u = (v, v),      G(iw) = [iw s - H]^-1
      = G0 + L W L^T,   G0 = diag(g, g*),  g = 1 / (iw - d),
    L = G0 u,   W = [1 - u^T G0 u]^-1 ,        s = diag(1, -1).

Along an imaginary direction H gains i h, h = h_F + x u^T - u x^T: h_F the
antisymmetric Fock tangents f_vv, f_oo on the pairs, x = (-y, y) with
y_I = sqrt(2) b_ia the factor's. The pair densities change by

    [[n, m], [-m, -n]] = int dw/2pi G h G ,

and the pair state's curvature with a real direction H^R is

    int dw/2pi Tr[G h G s G H^R] / 2 ,

linear in H^R, so one pass over the frequencies gives its adjoints on the
orbital energies and on the factor for every nucleus at once.
nov naux^2 + nov naux (nocc + nvir) work a frequency.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class MagneticPairs:
    """One imaginary direction. density: (norb, norb), i times it the change
    of dE_c/dF, antisymmetric; theta (naux, nocc, nvir): i times it the change
    of dE_c/dB_ai / 2, the partial on the factor; eps_bar (norb,), B_bar (naux,
    nocc, nvir): the pair state's curvature with a real direction is
    eps_bar.deps + B_bar.dB_ia."""

    density: np.ndarray
    theta: np.ndarray
    eps_bar: np.ndarray
    B_bar: np.ndarray


class PairCurvature:
    """The pair state of (eps, B) on a frequency quadrature.

    eps: orbital energies; B: (naux, norb, norb) with (pq|rs) = sum_P B_pq
    B_rs, or its occupied-virtual block alone; omega, weights: a rule for
    int dw over the whole axis on its positive half."""

    def __init__(self, eps, B_ov, omega, weights):
        eps = np.asarray(eps, float)
        self.naux, self.nocc, self.nvir = B_ov.shape
        self.v = np.sqrt(2.0) * B_ov
        self.d = eps[None, self.nocc:] - eps[:self.nocc, None]
        self.omega = np.asarray(omega, float)
        self.weights = np.asarray(weights, float) / np.pi

    def _over_pairs(self, a, b):
        """(naux, naux): sum_I a_PI b_QI."""
        return a.reshape(self.naux, -1) @ b.reshape(self.naux, -1).T

    @staticmethod
    def _mix(m, a):
        """sum_Q m[P, Q] a[Q]."""
        return np.tensordot(m, a, axes=1)

    def theta(self):
        """dE_c/dB_ai / 2 at zero field, (naux, nocc, nvir)."""
        out = np.zeros_like(self.v)
        for w, wt in zip(self.omega, self.weights):
            g = 1.0 / (1j * w - self.d)
            pi = self._over_pairs(self.v * (2.0 * g.real), self.v)
            W = np.linalg.inv(np.eye(self.naux) - pi)
            out -= wt * self._mix(W - np.eye(self.naux), self.v * g.real)
        return out / np.sqrt(2.0)

    def magnetic(self, f, b_ov):
        """`MagneticPairs` of i f (norb, norb), the Fock matrix's change with
        no occupied-virtual element, and i b_ov (naux, nocc, nvir), the
        factor's."""
        o = self.nocc
        f_oo, f_vv, v = f[:o, :o], f[o:, o:], self.v
        y = np.sqrt(2.0) * b_ov
        eye = np.eye(self.naux)

        def fock(a):
            """(f_vv - f_oo) on the pairs."""
            return a @ f_vv.T - np.einsum('ji,Pja->Pia', f_oo, a)

        density = np.zeros((o + self.nvir,) * 2)
        theta, B_bar = np.zeros_like(v), np.zeros_like(v)
        d_bar = np.zeros_like(self.d)
        for w, wt in zip(self.omega, self.weights):
            g = 1.0 / (1j * w - self.d)
            G0 = (g, g.conj())
            L = [q * v for q in G0]
            W = np.linalg.inv(eye - self._over_pairs(v * (2.0 * g.real), v))
            R = [self._mix(W, q) for q in L]                    # G u

            def resolve(z):
                """G z of a two-component z."""
                pull = sum(self._over_pairs(p, q) for p, q in zip(z, L))
                pull = pull @ W
                return [q * p + self._mix(pull, l)
                        for q, p, l in zip(G0, z, L)]

            hL = [fock(L[0]), -fock(L[1])]
            # G h G = G0 h_F G0 + Z R^T - R Z^T; the first term's upper block
            # has both poles on one side and integrates to zero
            turn = sum(self._over_pairs(p, q) for p, q in zip(hL, L))
            Lx = sum(self._over_pairs(l, p) for l, p in zip(L, (-y, y)))
            Gx = resolve([-y, y])
            Z = [q * p + 0.5 * self._mix(turn, r) + x
                 for q, p, r, x in zip(G0, hL, R, Gx)]
            ZR = [np.einsum('Pia,Pib->ab', Z[0], R[0], optimize=True),
                  np.einsum('Pia,Pja->ij', Z[0], R[0], optimize=True)]
            density[o:, o:] += wt * (ZR[0] - ZR[0].T).real
            density[:o, :o] += wt * (ZR[1] - ZR[1].T).real
            # G h G u
            uR = W - eye
            uZ = sum(self._over_pairs(q, v) for q in Z)
            GhGu = [self._mix(uR.T, z) - self._mix(uZ.T, r)
                    for z, r in zip(Z, R)]
            # and the zero-field densities on the factor's own change
            own = self._mix((W @ Lx).T, L[0])
            theta += wt * (GhGu[0] + own).real

            # X = G h G s G on H^R = diag(dd) + u' u^T + u u'^T
            def ghg(z):
                """G h G z."""
                zR = sum(self._over_pairs(q, r) for q, r in zip(z, R))
                zZ = sum(self._over_pairs(q, r) for q, r in zip(z, Z))
                return [q * s * fock(q * p) + self._mix(zR, a)
                        - self._mix(zZ, r)
                        for q, s, p, a, r in zip(G0, (1.0, -1.0), z, Z, R)]

            right = ghg([R[0], -R[1]])
            whole = [q * s * fock(l) + p for q, s, l, p in zip(
                G0, (1.0, -1.0), L, GhGu)]
            left = resolve([whole[0], -whole[1]])
            B_bar += 0.25 * wt * sum(a - b for a, b in zip(right, left)).real
            # diagonal of (G h G) s G, G = G0 + R L^T
            for c, s in ((0, 1.0), (1, -1.0)):
                d_bar += 0.25 * wt * np.sum(right[c] * L[c], axis=0).real
        eps_bar = np.concatenate([-d_bar.sum(axis=1), d_bar.sum(axis=0)])
        return MagneticPairs(density=density, theta=theta / np.sqrt(2.0),
                             eps_bar=eps_bar, B_bar=np.sqrt(2.0) * B_bar)
