"""The two-electron half of an analytic Hessian on the separable (ISDF)
factors: the twin of `df_correlation.FactorCorrelation` for

    B_Ppq = sum_g D_gP X_gp X_gq,      X_gp = phi_p(r_g),  D = M^T V^(1/2).

Every kernel of the separable chains is a function of X and D through this B
(chi0, W, the self-energy's contractions and the Casida matrix contract the
grid sums in another order), so the targets of the density-fitted route
(`df_chi0_tangent.DRPATarget`, `df_omega_tangent.DFOmegaTarget`) serve
unchanged, and an adjoint B_bar goes back to the factors as

    D_bar_gP = sum_pq B_bar_Ppq X_gp X_gq,
    X_bar_gp = 2 sum_P D_gP sum_q B_bar_Ppq X_gq.

Along a direction the factors' change at fixed orbital coefficients, dX and dD,
and the change of the fit's force at fixed adjoints are analytic on the
AO-product fit (`factor_tangents.FactorTangents`), and a difference of the fit
alone otherwise (`isdf_second_derivative.DisplacedFits`); `analytic_factors`
decides.
The orbitals' own change, the target's and the adjoints' are analytic.

B is held whole, naux norb^2 doubles, and the back-transforms are
npts naux norb^2 operations in matrix products, one auxiliary function at a
time: the storage of the density-fitted route, not the separable chains'.
"""
import weakref

import numpy as np

from src.Base.factorization.factor_storage import whole
from src.gradients.hessian_engine import WholeColumns
from src.gradients.isdf_second_derivative import DisplacedFits, one_rank
from src.gradients.rpa.df_correlation import orbital_bilinear, rotated
from src.gradients.rpa.df_factorization import symmetric_part
from src.gradients.rpa.factor_tangents import (FactorTangents,
                                              unsupported_factors)


def grid_contraction(D, X, Z):
    """(naux, n, n): sum_g D_gP X_gp Z_gq."""
    out = np.empty((D.shape[1], X.shape[1], Z.shape[1]))
    for P in range(D.shape[1]):
        out[P] = X.T @ (D[:, P, None] * Z)
    return out


class SeparableFactor:
    """X_mo, D and B of one mean field on one factorization."""

    def __init__(self, x_mo, d):
        self.X, self.D = whole(x_mo, 'X_mo'), whole(d, 'D')
        self.B = symmetric_part(grid_contraction(self.D, self.X, self.X))

    def pull_back(self, B_bar):
        """(X_bar, D_bar) of a symmetric B_bar."""
        return self._pull(self.D, self.X, self.X, B_bar)

    @staticmethod
    def _pull(D, X, Z, B_bar):
        """(2 sum_P D_gP (Z B_bar_P)_gp, sum_p (Z B_bar_P)_gp X_gp)."""
        x_bar, d_bar = np.zeros_like(X), np.empty_like(D)
        for P, b in enumerate(B_bar):
            t = Z @ b
            d_bar[:, P] = (t * X).sum(axis=1)
            x_bar += 2.0 * D[:, P, None] * t
        return x_bar, d_bar

    def tangent(self, dX, dD):
        """dB of dX (the whole change of X_mo) and dD."""
        t = grid_contraction(self.D, dX, self.X)
        return (symmetric_part(grid_contraction(dD, self.X, self.X))
                + t + t.transpose(0, 2, 1))

    def pull_back_tangent(self, dX, dD, B_bar, dB_bar):
        """The change of `pull_back` along (dX, dD, dB_bar)."""
        x1, d1 = self._pull(self.D, self.X, self.X, dB_bar)
        x2, d2 = self._pull(self.D, self.X, dX, B_bar)
        x3, _ = self._pull(dD, self.X, self.X, B_bar)
        return x1 + x2 + x3, d1 + 2.0 * d2


_FACTORS = weakref.WeakKeyDictionary()


def separable_factor(chain, mol, mf):
    """The `SeparableFactor` of `mf` on the chain's factorization, held while
    `mf` lives, so the halves of a composed surface share one."""
    held = _FACTORS.get(mf)
    if held is None or held[0]() is not chain.factorization:
        x_mo, d = chain.factors_at(mol, mf)[:2]
        held = (weakref.ref(chain.factorization), SeparableFactor(x_mo, d))
        _FACTORS[mf] = held
    return held[1]


def analytic_factors(chain, mol):
    """The `FactorTangents` of a chain's fit at `mol`, or None where they do
    not follow it (`unsupported_factors`) and the fit is differenced."""
    if unsupported_factors(chain, mol, chain.auxmol(mol)):
        return None
    return FactorTangents(chain, mol)


class SeparableCorrelation(WholeColumns):
    """The target's two-electron half on a separable chain (module
    docstring), as `lagrangian_hessian` reads it; target: as
    `FactorCorrelation`'s, on (eps, B, <p|Sigma_x - v_xc|q>)."""

    def __init__(self, chain, mol, mf, target):
        one_rank('the Hessian on separable factors')
        self.chain, self.mol, self.mf = chain, mol, mf
        self.f, self.target = separable_factor(chain, mol, mf), target
        eps_bar, B_bar, self.weights = target.partials()
        self.gammaF = np.diag(eps_bar)
        self.B_bar = symmetric_part(B_bar)
        self.X_bar, self.D_bar = self.f.pull_back(self.B_bar)
        self.analytic = analytic_factors(chain, mol)
        if self.analytic is not None:
            self.analytic.adjoints(self.X_bar @ mf.mo_coeff.T, self.D_bar)

    def rotation_gradient(self):
        return orbital_bilinear(self.f.B, self.B_bar)

    def second(self):
        """The factors' second derivatives at fixed adjoints; zero where the
        fit is differenced, whose own come direction by direction in
        `along`."""
        if self.analytic is not None:
            return self.analytic.second()
        n = self.mol.natm
        return np.zeros((n, n, 3, 3))

    def expect(self, directions):
        if self.analytic is not None:
            self.analytic.expect(directions)

    def rest(self):
        return None if self.analytic is None else self.analytic.rest()

    def _at(self, mol):
        """(mol, auxmol, points): one displaced geometry of the fit."""
        return mol, self.chain.auxmol(mol), self.chain.coords(mol)

    def _factors(self, at):
        """(X_mo at the reference's coefficients, D), side by side."""
        if self.chain.laid_out_in_rows():
            x_mo, d, _ = self.chain.row_fit_factors(at[0], self.mf, *at[1:])
        else:
            x_ao, d = self.chain.factors(*at)
            x_mo = x_ao @ self.mf.mo_coeff
        return np.hstack([x_mo, d])

    def _force(self, at, x_bar, d_bar):
        """(natm, 3): the fit's force of fixed adjoints on (X_mo, D), the
        orbital coefficients the reference's."""
        mol, auxmol, crd = at
        branches = (self.chain.row_fit_branches if self.chain.laid_out_in_rows()
                    else self.chain.whole_fit_branches)
        g_coll, g_fit = branches(mol, self.mf, auxmol, crd, x_bar, d_bar)[:2]
        return np.asarray(g_coll) + np.asarray(g_fit)

    def _factors_along(self, v):
        """(dX at the reference's coefficients, dD, and the column of an
        adjoint's tangent plus what `second` left out) along v."""
        C = self.mf.mo_coeff
        if self.analytic is not None:
            dX_ao, dD = self.analytic.along(v)
            return dX_ao @ C, dD, (
                lambda x_bar, d_bar: self.analytic.column(v, x_bar @ C.T,
                                                          d_bar))
        if not np.any(v):
            return (np.zeros_like(self.f.X), np.zeros_like(self.f.D),
                    lambda x_bar, d_bar: self._force(self._at(self.mol),
                                                     x_bar, d_bar))
        n = self.f.X.shape[1]
        fits = DisplacedFits(self.mol, v, self._at)
        moved = fits.derivative(self._factors)
        return moved[:, :n], moved[:, n:], (
            lambda x_bar, d_bar: self._force(self._at(self.mol), x_bar, d_bar)
            + fits.force(lambda at: self._force(at, self.X_bar, self.D_bar)))

    def along(self, v, U, dF, dO):
        """(d gammaF, dY, column (natm, 3), d shift weights or None) along v,
        as `FactorCorrelation.along`."""
        f = self.f
        dX, dD, column = self._factors_along(v)
        dB = f.tangent(dX, dD) + rotated(U, f.B)
        deps_bar, dB_bar, dw = self.target.tangent(np.diag(dF).copy(), dB, dO)
        dB_bar = symmetric_part(dB_bar)
        dY = (orbital_bilinear(dB, self.B_bar)
              + orbital_bilinear(f.B, dB_bar))
        # the adjoint on X_ao is X_bar C^T, and C moves by C U
        x_bar, d_bar = f.pull_back_tangent(dX + f.X @ U, dD, self.B_bar,
                                           dB_bar)
        return (np.diag(deps_bar), dY,
                column(x_bar + self.X_bar @ U.T, d_bar), dw)
