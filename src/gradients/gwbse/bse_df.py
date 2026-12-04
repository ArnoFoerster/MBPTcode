"""BSE@GW on the density-fitted factor, and the adjoint of its roots.

The twin of `bse_isdf` on the density-fitted factor B (`df_factorization`):
the same Casida problem in the same variables,

    A[ia,jb] = delta_ij delta_ab (eps^QP_a - eps^QP_i) + kappa (ia|jb) - W_ij,ab
    B[ia,jb] = kappa (ia|jb) - W_aj,bi
    (ia|jb)  = sum_P B[P,i,a] B[P,j,b]
    W_ij,ab  = sum_PQ B[P,i,j] W_aux[P,Q] B[Q,a,b],   W_aux = [1 - chi0(0)]^-1

solved matrix-free by the density-fitted Davidson action
(`block_actions.df_block_action`, the action `solve_bse_df` drives), and
reversed by Hellmann-Feynman on its Casida vectors. On the separable factors
every block's adjoint must be closed over the grid (`b_block_backward`,
`_factorized_block_backward`); here the blocks B_ov, B_oo, B_vv and B_vo are
slices of B, so each adjoint is added into one B_bar of B's shape. The
algebra of each term is `bse_isdf.bse_backward`'s, term by term.

The static screening is chi0 at omega = 0, either on the time grid of the
separable chain (`df_space_time.df_chi0_frequency` on the one-point grid) or
summed directly (`df_chi0_direct`), and its adjoint is
`bse_isdf.screening_backward` followed by the matching chi0 adjoint.
"""
import numpy as np

from src.Base.numerics.constants import KAPPA
from src.SingleReference.LinearResponse.davidson import solve_casida_davidson
from src.SingleReference.LinearResponse.df_space_time import (
    df_chi0_direct, df_chi0_frequency)
from src.SingleReference.LinearResponse.linear_response import (
    LinearResponseSolver)
from src.gradients.gwbse.bse_isdf import screening_backward
from src.gradients.rpa.df_space_time_adjoint import (df_chi0_backward,
                                                     df_chi0_direct_backward)


def df_static_chi0(B, eps, nocc, w_grid=None):
    """chi0(0), (naux, naux): on the time grid `w_grid` (the one-point grid
    of the static screening), or summed directly with w_grid None."""
    if w_grid is None:
        return df_chi0_direct(B, eps, nocc, [0.0])[0]
    return df_chi0_frequency(B, eps, nocc, w_grid)[0]


def df_static_screening(B, eps, nocc, w_grid=None):
    """W_aux = [1 - chi0(0)]^-1 (`df_static_chi0`)."""
    chi0 = df_static_chi0(B, eps, nocc, w_grid)
    return np.linalg.inv(np.eye(chi0.shape[0]) - chi0)


def df_screening_backward(W_aux, W_aux_bar, B, eps, nocc, w_grid=None):
    """(eps_bar, B_bar) of an adjoint on W_aux through chi0(0)."""
    chi0_bar = screening_backward(W_aux, W_aux_bar)[None]
    if w_grid is None:
        return df_chi0_direct_backward(chi0_bar, B, eps, nocc, [0.0])
    return df_chi0_backward(chi0_bar, B, eps, nocc, w_grid)


def df_bse_solve(B, eps_qp, W_aux, nocc, numerics=None, spin='singlet',
                 tda=False, **kw):
    """(Omega, X, Y): the matrix-free density-fitted Davidson on B, the QP
    energies on the diagonal and W_aux in the kernel."""
    lr = LinearResponseSolver(np.asarray(eps_qp, float), coeff_df=B,
                              spin_mode='restricted')
    om, xn, yn = solve_casida_davidson(lr, nocc, numerics=numerics,
                                       polarizability='BSE', W_aux=W_aux,
                                       spin=spin, tda=tda, **kw)
    order = np.argsort(om)
    return om[order], xn[:, order], yn[:, order]


def df_bse_backward(n, B, eps_qp, W_aux, nocc, Xn, Yn, spin='singlet',
                    omega_bar=1.0, bra=None):
    """(eps_qp_bar, B_bar, W_aux_bar) of omega_bar * Omega_n, or with `bra`
    = m of the interstate element <m| dH |n> (`bse_isdf.bse_backward`'s
    terms, its blocks read off B)."""
    kappa = KAPPA[spin]
    nmo = B.shape[1]
    occ, virt = np.arange(nocc), np.arange(nocc, nmo)
    no, nv = nocc, nmo - nocc
    B_ov = np.ascontiguousarray(B[:, :nocc, nocc:]).reshape(-1, no * nv)
    B_oo, B_vv = B[:, :nocc, :nocc], B[:, nocc:, nocc:]
    m = n if bra is None else bra
    x, y = Xn[:, m], Yn[:, m]
    xk, yk = Xn[:, n], Yn[:, n]
    Xm, Ym = x.reshape(no, nv), y.reshape(no, nv)
    Xk, Yk = xk.reshape(no, nv), yk.reshape(no, nv)
    full = bool(np.any(Yn))

    eps_qp_bar = np.zeros(nmo)
    B_bar = np.zeros_like(B)
    W_aux_bar = np.zeros_like(W_aux)

    # (i) quasiparticle diagonal
    diag = omega_bar * (Xm * Xk + Ym * Yk)
    eps_qp_bar[virt] += diag.sum(axis=0)
    eps_qp_bar[occ] -= diag.sum(axis=1)

    # (ii) bare kernel, C^A + C^B = (x+y)(x+y)^T
    u, uk = x + y, xk + yk
    kw = kappa * omega_bar
    if kw:
        bov_bar = kw * (np.outer(B_ov @ u, uk) + np.outer(B_ov @ uk, u))
        B_bar[:, :nocc, nocc:] += bov_bar.reshape(-1, no, nv)

    # (iii) direct screened term, -W_ij,ab
    for T, Tk in ((Xm, Xk), (Ym, Yk)):
        if not (np.any(T) and np.any(Tk)):
            continue
        H = np.einsum('ia,Qab,jb->Qij', T, B_vv, Tk, optimize=True)
        G = np.einsum('ia,Pij,jb->Pab', T, B_oo, Tk, optimize=True)
        W_aux_bar -= omega_bar * np.einsum('Pij,Qij->PQ', B_oo, H,
                                           optimize=True)
        B_bar[:, :nocc, :nocc] -= omega_bar * np.einsum('PQ,Qij->Pij', W_aux,
                                                        H, optimize=True)
        B_bar[:, nocc:, nocc:] -= omega_bar * np.einsum('PQ,Pab->Qab', W_aux,
                                                        G, optimize=True)

    # (iv) swap term, -W_aj,bi, for a full BSE only
    if full:
        B_vo = B[:, nocc:, :nocc]
        g = np.zeros_like(B_vo)
        M1 = np.einsum('PQ,Qbi->Pbi', W_aux, B_vo, optimize=True)
        M2 = np.einsum('PQ,Paj->Qaj', W_aux, B_vo, optimize=True)
        for T1, T2 in ((Xm, Yk), (Ym, Xk)):
            K = np.einsum('ia,Paj,jb->Pib', T1, B_vo, T2, optimize=True)
            W_aux_bar -= omega_bar * np.einsum('Pib,Qbi->PQ', K, B_vo,
                                               optimize=True)
            g -= omega_bar * np.einsum('ia,jb,Pbi->Paj', T1, T2, M1,
                                       optimize=True)
            g -= omega_bar * np.einsum('ia,jb,Qaj->Qbi', T1, T2, M2,
                                       optimize=True)
        B_bar[:, nocc:, :nocc] += g
    return eps_qp_bar, B_bar, W_aux_bar


def df_interstate_backward(m, n, B, eps_qp, W_aux, nocc, Xn, Yn,
                           spin='singlet', omega_bar=1.0):
    """The symmetrized interstate element's adjoints, both orderings
    averaged (`bse_isdf.interstate_backward`)."""
    if m == n:
        raise ValueError('an interstate element needs two different roots; '
                         'use df_bse_backward for dOmega_n')
    out = None
    for bra, ket in ((m, n), (n, m)):
        part = df_bse_backward(ket, B, eps_qp, W_aux, nocc, Xn, Yn,
                               spin=spin, omega_bar=0.5 * omega_bar, bra=bra)
        out = part if out is None else tuple(a + b for a, b in zip(out, part))
    return out


def df_bse_blocks(B, eps_qp, W_aux, nocc, spin='singlet', bse_tda=False):
    """(A, B or None, {}): the dense Casida blocks on the density-fitted
    factor, for a pair space small enough to diagonalize
    (`bse_isdf.bse_blocks`' twin; the adjoint reads B itself, so no cache)."""
    kappa = KAPPA[spin]
    nmo = B.shape[1]
    no, nv = nocc, nmo - nocc
    eqp = np.asarray(eps_qp, float)
    Bov = np.ascontiguousarray(B[:, :no, no:]).reshape(-1, no * nv)
    W_ijab = np.einsum('Pij,PQ,Qab->ijab', B[:, :no, :no], W_aux,
                       B[:, no:, no:], optimize=True)
    d = (eqp[None, no:] - eqp[:no, None]).ravel()
    A = (np.diag(d) + kappa * Bov.T @ Bov
         - W_ijab.transpose(0, 2, 1, 3).reshape(no * nv, no * nv))
    if bse_tda:
        return A, None, {}
    Bvo = B[:, no:, :no]
    W_ajbi = np.einsum('Paj,PQ,Qbi->ajbi', Bvo, W_aux, Bvo, optimize=True)
    Bb = kappa * Bov.T @ Bov - np.einsum('ajbi->iajb', W_ajbi).reshape(
        no * nv, no * nv)
    return A, Bb, {}
