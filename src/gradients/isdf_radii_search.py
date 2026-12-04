"""The gradient of the atomic fit error in the interpolation radii.

One isolated atom's interpolation radii minimize the Coulomb-metric fit error
of its AO products (`separable_ri.fit_error_coulomb`, Duchemin and Blase,
J. Chem. Phys. 2019, eq 10). `fit_error_coulomb_grad` gives the error and its
derivative in every point: the fit adjoint (`isdf_derivatives.fit_adjoint`)
reverses the estimator, and one collocation-gradient evaluation turns the
point adjoint into dE/dr per point, with no build per variable.
`atomic_radii_adjoint` folds the point derivatives onto the radii of each
Lebedev sub-shell. The search that minimizes over the radii and ships the
table rows is `tools/isdf_grid/optimize_radii_table.py`.
"""
import numpy as np

from src.Base.factorization.separable_ri import (build_D_F, fit_M,
                                                 fit_test_set_D,
                                                 fit_test_set_layout, subshells)
from src.gradients.isdf_derivatives import fit_adjoint


def fit_error_coulomb_grad(mol, auxmol, coords, layout=None, F=None, V=None,
                           numerics=None):
    """(E, dE/dr_g) for `separable_ri.fit_error_coulomb`, the grid's objective.

    E = ||M D - F||_V, and of the three only D knows where the points are:
    F = V^-1 (gamma|rho) and V = (P|Q) are integrals over the two basis sets.
    So E^2 = Tr[R^T V R] with R = M D - F reverses as R_bar = 2 V R,
    M_bar = R_bar D^T, D_bar = M^T R_bar + (the fit's own adjoint), and

        dE/dr_g = (1/2E) sum_c D_bar[g,c] dD[g,c]/dr_g,

    one GTOval_ip_sph evaluation: the columns are w chi_mu(r_g) chi_nu(r_g)
    for the pairs and chi_P(r_g) for the auxiliaries. Row g of D depends on
    r_g alone, so the result is (n_k, 3), not a Jacobian.

    E comes from the Cholesky estimator (`separable_ri.fit_M`), so value and
    gradient are one realization; `fit_error_coulomb` forms the explicit
    inverse and differs from this in the ninth digit.

    `layout` freezes which AO pairs the test set holds (screening is a
    discrete choice, so a derivative is defined at a fixed column set); it
    travels with its F, whose columns are those pairs.
    """
    if (layout is None) != (F is None):
        raise ValueError('layout and F describe the same columns and must be '
                         'passed together; F built by screening at these '
                         'coordinates does not match a frozen layout.')
    if V is None:
        V = auxmol.intor('int2c2e', aosym='s1')
    if layout is None:
        layout = fit_test_set_layout(mol, coords, numerics=numerics)
        F = build_D_F(mol, auxmol, coords, numerics=numerics)[1]
    D = fit_test_set_D(mol, auxmol, coords, layout)
    M = fit_M(D, F, numerics)
    R = M @ D - F
    E = float(np.sqrt(np.einsum('br,bc,cr->', R, V, R)))

    R_bar = 2.0 * (V @ R)                                  # d(E^2)/dR
    D_bar = M.T @ R_bar                                    # R's explicit D
    D_bar += fit_adjoint(D, F, R_bar @ D.T, numerics)[0]   # and M's

    mu, nu, w = layout
    nao = mol.nao_nr()
    ao = mol.eval_gto('GTOval_sph', coords)
    g = mol.eval_gto('GTOval_ip_sph', coords)              # (3, nk, nao)
    gaux = auxmol.eval_gto('GTOval_ip_sph', coords)
    pair_bar = D_bar[:, :len(mu)] * w[None, :]

    # Fold the pair adjoint onto the AO index before meeting the gradients:
    # each column contributes chi_mu' chi_nu + chi_mu chi_nu', so each AO
    # collects the other one's collocation over the columns it appears in,
    # without forming (3, n_k, n_pair).
    S = np.zeros((len(coords), nao))
    for first, second in ((mu, nu), (nu, mu)):
        order = np.argsort(first, kind='stable')
        edges = np.searchsorted(first[order], np.arange(nao + 1))
        for m in range(nao):
            cols = order[edges[m]:edges[m + 1]]
            if len(cols):
                S[:, m] += np.einsum('kc,kc->k', pair_bar[:, cols],
                                     ao[:, second[cols]])
    P = (np.einsum('xkm,km->kx', g, S)
         + np.einsum('kc,xkc->kx', D_bar[:, len(mu):], gaux))
    return E, P / (2.0 * E)


def atomic_radii_adjoint(shell_radii, P, origin=False):
    """{shell: dE/dr_i} from a point adjoint P[g] = dE/dr_g on one atom.

    The reverse of `separable_ri.atomic_points`, walking its point list in the
    same order: r_g = r_i u_g with u_g a unit direction, so
    dE/dr_i = sum over that sub-shell at that radius of u_g . dE/dr_g. The
    cusp sample sits at the nucleus and carries no radius."""
    shells, out, k = subshells(), {}, (1 if origin else 0)
    for name, rs in shell_radii.items():
        u = shells[name]
        grad = np.empty(len(np.atleast_1d(rs)))
        for i in range(len(grad)):
            grad[i] = np.einsum('gx,gx->', u, P[k:k + len(u)])
            k += len(u)
        out[name] = grad
    return out
