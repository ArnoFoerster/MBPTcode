"""The skeleton operators of a density-fitted mean field that an analytic
Hessian reads, on three-index integrals: the twin of
`hessian_engine.KohnShamPieces`, with no four-index tensor.

With J_ab,P = (ab|P), W = (P|Q)^-1 and K_P = sum_Q J_Q W_QP (each K_P an AO
matrix), the fitted Coulomb and exchange builds are

    J[X] = sum_P J_P c_P,   c = W (J : X),        K[X] = sum_P J_P X K_P.

Along a nuclear direction, dJ and dV the derivatives of J and (P|Q) at fixed
orbital coefficients and X symmetric,

    J^v[X] = sum_P dJ_P c_P + K_P (dJ_P : X - (dV c)_P)
    K^v[X] = T + T^T,   T = sum_P (dJ_P - (K dV)_P / 2) X K_P.

The two energies a Hessian contracts, E = Tr[A_j J[B]] + Tr[A_k K[B]] at fixed
symmetric densities, have the first derivative sum Gamma3 dJ + sum Gamma2 dV,

    Gamma3_P = A_j c^B_P + B c^A_P + A_k K_P B + B K_P A_k,
    Gamma2   = -(c^A c^B^T + c^B c^A^T) / 2 - sum_ab (A_k K_P B)_ab (K_Q)_ab,

so the second is Gamma3 and Gamma2 on the second-derivative integrals plus
their own change through J and W on the first-derivative ones: dc^X = W (dJ : X
- dV c^X) and dK_P = sum_Q (dJ - K dV)_Q W_QP.
"""
import numpy as np

from src.Base.factorization.isdf_jk import exchange_realization
from src.Base.pyscf.pyscf_interface import exchange_channels
from src.gradients.df_second_derivative import FittedIntegrals
from src.gradients.hessian_engine import KohnShamPieces
from src.gradients.isdf_second_derivative import InterpolatedExchange


def _pair_sym(g):
    """g + its transpose in the AO pair."""
    return g + g.transpose(1, 0, 2)


def _sandwich(A, K, B):
    """(nao, nao, naux): A K_P B for every P."""
    return np.einsum('ab,bcP,cd->adP', A, K, B, optimize=True)


class FittedKohnShamPieces(KohnShamPieces):
    """`KohnShamPieces` on the mean field's own density fit (module
    docstring); fit: its `FittedIntegrals`, in the auxiliary basis of
    mf.with_df."""

    def __init__(self, mf, tangents):
        self._common(mf, tangents)
        with_df = mf.with_df
        if with_df.auxmol is None:
            with_df.build()
        self.fit = FittedIntegrals(self.mol, with_df.auxmol)
        self._held = None

    def _along(self, v):
        """(dJ, dV, K dV) along v, held for the last direction."""
        if self._held is None or not np.array_equal(self._held[0], v):
            dJ, dV = self.fit.along(v)
            self._held = (np.array(v), dJ, dV, self.fit.K @ dV)
        return self._held[1:]

    def eri_along(self, v):
        raise NotImplementedError('the fitted pieces hold no four-index '
                                  'integral')

    contract = eri_along

    def _coefficients(self, X):
        """c^X = W (J : X)."""
        return np.einsum('abP,ab->P', self.fit.K, X, optimize=True)

    def coulomb1(self, v, X):
        """J^v[X]."""
        dJ, dV, _ = self._along(v)
        c = self._coefficients(X)
        dg = np.einsum('abP,ab->P', dJ, X, optimize=True)
        return dJ @ c + self.fit.K @ (dg - dV @ c)

    def jk1(self, v, X, with_j=True):
        K = self.fit.K
        dJ, _, KdV = self._along(v)
        j = self.coulomb1(v, X) if with_j else None
        t = np.einsum('acP,cd,bdP->ab', dJ - 0.5 * KdV, X, K, optimize=True)
        return j, t + t.T

    def _densities(self, A_j, A_k, B):
        """(Gamma3, Gamma2) of Tr[A_j J[B]] + Tr[A_k K[B]]."""
        K = self.fit.K
        g = _sandwich(A_k, K, B)
        g2 = -np.einsum('abP,abQ->PQ', g, K, optimize=True)
        g3 = _pair_sym(g)
        if A_j is not None:
            ca, cb = self._coefficients(A_j), self._coefficients(B)
            g3 += np.multiply.outer(A_j, cb) + np.multiply.outer(B, ca)
            g2 -= np.outer(ca, cb)
        return g3, 0.5 * (g2 + g2.T)

    def second_jk(self, A_j, A_k, B):
        """The second-derivative integrals' part alone; the products of first
        derivatives come with `columns`, direction by direction."""
        return self.fit.fixed_second(*self._densities(A_j, A_k, B))

    def _density_change(self, v, A_j, A_k, B):
        """The change of `_densities` through J and W along v."""
        K, W = self.fit.K, self.fit.W
        dJ, dV, KdV = self._along(v)
        dK = (dJ - KdV) @ W
        g, dg = _sandwich(A_k, K, B), _sandwich(A_k, dK, B)
        g2 = -(np.einsum('abP,abQ->PQ', dg, K, optimize=True)
               + np.einsum('abP,abQ->PQ', g, dK, optimize=True))
        g3 = _pair_sym(dg)
        if A_j is not None:
            ca, cb = self._coefficients(A_j), self._coefficients(B)
            dca, dcb = (W @ (np.einsum('abP,ab->P', dJ, X, optimize=True)
                             - dV @ c) for X, c in ((A_j, ca), (B, cb)))
            g3 += np.multiply.outer(A_j, dcb) + np.multiply.outer(B, dca)
            g2 -= np.outer(dca, cb) + np.outer(ca, dcb)
        return g3, 0.5 * (g2 + g2.T)

    def columns(self, v, held, terms):
        g3, g2 = self._density_change(v, *held)
        for term in terms:
            t3, t2 = self._densities(*term)
            g3 += t3
            g2 += t2
        return self.fit.first(g3, g2)


class InterpolatedKohnShamPieces(FittedKohnShamPieces):
    """`FittedKohnShamPieces` of an ISDF-K mean field: the Coulomb terms on
    its density fit, the exchange terms on its interpolation
    (`isdf_second_derivative.InterpolatedExchange`). A long-range channel
    stands on the same interpolation."""

    def __init__(self, mf, tangents):
        super().__init__(mf, tangents)
        self.zero = np.zeros((self.mol.nao, self.mol.nao))

    def _long_range(self, mf):
        self.exchange = InterpolatedExchange(mf)
        channels = exchange_channels(mf)
        if len(channels) == 1:
            return None
        omega, weight = channels[1]
        return weight, self.exchange.with_channels([(omega, 1.0)])

    def jk1(self, v, X, with_j=True):
        return (self.coulomb1(v, X) if with_j else None,
                self.exchange.matrix(v, X))

    def second_jk(self, A_j, A_k, B):
        return (super().second_jk(A_j, self.zero, B)
                + self.exchange.fixed_second(A_k, B))

    def expect(self, directions):
        self.exchange.expect(directions)

    def rest(self):
        out = self.exchange.rest()
        if self.long_range is not None:
            weight, exchange = self.long_range
            out = out + weight * exchange.rest()
        return out

    def columns(self, v, held, terms):
        A_j, A_k, B = held
        out = super().columns(v, (A_j, self.zero, B),
                              [(a_j, self.zero, b) for a_j, _, b in terms
                               if a_j is not None])
        return out + self.exchange.columns(v, (A_k, B),
                                           [(a, b) for _, a, b in terms])


def refuse_exact_integrals(mf, what):
    """Refuse a mean field on exact integrals: its skeleton is four-index."""
    if exchange_realization(mf) == 'exact':
        raise NotImplementedError(
            f'{what}: this Hessian stands on a density-fitted or ISDF-K mean '
            "field; exact integrals take the dense route (chi0='dense-qb')")


def skeleton_pieces(mf, tangents):
    """The mean field's skeleton operators on three-index quantities:
    `InterpolatedKohnShamPieces` on an ISDF-K mean field,
    `FittedKohnShamPieces` on a density-fitted one."""
    return (InterpolatedKohnShamPieces if exchange_realization(mf) == 'isdf'
            else FittedKohnShamPieces)(mf, tangents)
