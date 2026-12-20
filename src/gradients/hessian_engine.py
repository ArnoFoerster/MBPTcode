"""Analytic nuclear Hessian of a correlated energy on the four-index route: the
forward-over-reverse twin of `grad_engine`.

`grad_engine` writes the correlation gradient as AO densities contracted with
first-derivative integrals,

    g_x = sum G_abcd (ab|cd)^x + sum gamma_ab h^x_ab + sum M_ab S^x_ab,

where gamma is the relaxed one-electron density, M the energy-weighted one
and G the two-particle density with the multiplier folded in. Those densities
are functions of the geometry, so

    H_xy = [sum G (ab|cd)^xy + gamma h^xy + M S^xy]        (fixed densities)
         + [sum dG/dy (ab|cd)^x + dgamma/dy h^x + dM/dy S^x]

The first bracket is `second_derivative_skeleton`; the second is the
gradient's own skeleton contraction applied to the densities' tangents. Those
tangents follow every stage of the gradient forward along y:

  1. the orbitals and MO integrals (`orbital_tangents.MOTangents`),
  2. the target's partials (gammaF, Gamma4) -- the target's own tangent,
  3. the Fock fold and the orbital-rotation gradient Y_E (bilinear in the
     densities and the integrals),
  4. the multiplier: antisym(dY_E + Y[fold(Lambda)](dF, deri)
     + Y[fold(dLambda)]) = 0, the gradient's own operator with a new
     right-hand side -- one solve per coordinate,
  5. the AO back-transform, whose orbitals move as C U.

No second-order orbital response is needed: the second derivative of the
orbitals never appears, because the gradient already holds them stationary.

A Hartree-Fock reference, with exact integrals or with integrals fitted in the
auxiliary basis the mean field itself is fitted in (`df_second_derivative`):
the fold, the multiplier's operator and the integral tangents are all the
Hartree-Fock ones here.
"""
import numpy as np

from src.Base.pyscf.pyscf_interface import xc_hybrid_coeff
from src.gradients.grad_engine import (permutation_sum, y_fold_lambda,
                                       ao_backtransform, fold_fock, orbital_Y,
                                       two_electron_skeleton)
from src.gradients.mean_field_response import fock_partial_Y
from src.gradients.multipliers import (close_lagrangian,
                                       solve_orbital_multipliers)
from src.gradients.one_electron import one_electron_skeleton
from src.gradients import xc_grid_jets
from src.gradients.orbital_tangents import (MOTangents, density_tangent,
                                            eri_derivative,
                                            full_response_hessian,
                                            is_kohn_sham, overlap_derivative)
from src.gradients.second_derivative_skeleton import (one_electron_second,
                                                      two_electron_second)
from src.SingleReference.common.mean_field_operators import (
    mean_field_static_operator)


def spread_four(G, U):
    """The MO-basis change of a four-index density whose AO back-transform's
    orbitals move by C U: sum_p U_tp G_pqrs on each position."""
    return (np.einsum('tp,pqrs->tqrs', U, G, optimize=True)
            + np.einsum('tq,pqrs->ptrs', U, G, optimize=True)
            + np.einsum('tr,pqrs->pqts', U, G, optimize=True)
            + np.einsum('ts,pqrs->pqrt', U, G, optimize=True))


def _sym(a):
    return 0.5 * (a + a.T)


class LagrangianState:
    """The gradient's Lagrangian at one geometry, kept for its tangents:
    the target's folded partials, the multiplier and the AO densities."""

    def __init__(self, mf, gammaF, Gamma4_E, eri_mo, numerics):
        C, eps = mf.mo_coeff, mf.mo_energy
        self.nocc = nocc = mf.mol.nelectron // 2
        self.h_mo = C.T @ mf.get_hcore() @ C
        self.F_mo = np.diag(eps)
        self.eri = eri_mo
        self.numerics = numerics
        G4 = Gamma4_E.copy()
        self.gh_E, _ = fold_fock(gammaF, nocc, G4)
        self.G4_E = G4.copy()                    # before the multiplier fold
        Y_E = orbital_Y(self.gh_E, G4, self.h_mo, eri_mo)
        c = close_lagrangian(self.y_fold, Y_E, eps, self.gh_E,
                             numerics=numerics)
        self.lam = c.lam
        fold_fock(c.lam, nocc, G4)
        self.G4 = G4
        self.gamma = self.gh_E + c.lam
        self.M = c.M

    def y_fold(self, lam):
        """Y[fold(Lambda)] at this geometry's integrals."""
        return y_fold_lambda(lam, self.F_mo, self.eri, self.nocc)

    def tangent(self, dgammaF, dGamma4_E, dh, deri, dF):
        """(dgamma, dM, dG4) in the MO basis along one coordinate, before
        the orbitals' own motion (`ao_tangents` adds it)."""
        nocc, eps = self.nocc, np.diag(self.F_mo)
        dG4 = dGamma4_E.copy()
        dgh_E, _ = fold_fock(dgammaF, nocc, dG4)
        dY_E = (orbital_Y(dgh_E, dG4, self.h_mo, self.eri)
                + orbital_Y(self.gh_E, self.G4_E, dh, deri))
        rhs = dY_E + y_fold_lambda(self.lam, dF, deri, nocc)
        dlam, _ = solve_orbital_multipliers(self.y_fold, rhs, eps,
                                            numerics=self.numerics)
        dY = rhs + self.y_fold(dlam)
        fold_fock(dlam, nocc, dG4)
        return dgh_E + dlam, -0.25 * (dY + dY.T), dG4

    def ao_tangents(self, C, U, dgamma, dM, dG4):
        """The AO densities' tangents: the MO tangents plus the motion C U of
        the orbitals they are back-transformed with."""
        dg = C @ (dgamma + U @ self.gamma + self.gamma @ U.T) @ C.T
        dm = C @ (dM + U @ self.M + self.M @ U.T) @ C.T
        dG = ao_backtransform(dG4 + spread_four(self.G4, U), C)
        return _sym(dg), _sym(dm), dG


def mean_field_hessian(mf, tangents):
    """(natm, natm, 3, 3): the Hartree-Fock (or Kohn-Sham) Hessian, pyscf's
    own assembly (`hess_elec` + `hess_nuc`) fed the orbital response of
    `tangents`, solved to the run's tolerance (`orbital_tangents`). pyscf's
    own response stops near 1e-7 and leaves its Hessian asymmetric at that
    level; the same rotations serve the correlation Hessian. On a Kohn-Sham
    mean field the grid moves with the atoms, as in its energy and force:
    the skeleton Fock derivative is the moving grid's
    (`orbital_tangents.skeleton_fock_derivatives`) and E_xc's fixed-density
    second derivative is corrected from pyscf's held grid to the moving one
    (`xc_grid_jets.energy`)."""
    C = mf.mo_coeff
    nocc = mf.mol.nelectron // 2
    mo1, e1 = [], []
    for iatm in range(mf.mol.natm):
        U = tangents.rotations[iatm]
        mo1.append(np.einsum('up,xpi->xui', C, U[:, :, :nocc]))
        e1.append(np.array([d[3][:nocc, :nocc]
                            for d in tangents.along_fock(iatm)]))
    hobj = full_response_hessian(mf)
    hess = (hobj.hess_elec(mf.mo_energy, C, mf.mo_occ, mo1=mo1, mo_e1=e1,
                           h1ao=tangents.f1)
            + hobj.hess_nuc())
    if is_kohn_sham(mf):
        # pyscf's fixed-density xc term holds the grid in place; the energy's
        # grid moves with the atoms
        args = (mf.mol, mf.grids, mf._numint, mf.xc, mf.make_rdm1())
        hess = (hess + xc_grid_jets.energy(*args, moving=True)[1]
                - xc_grid_jets.energy(*args, moving=False)[1])
    return hess


def correlation_hessian(mol, mf, gammaF, Gamma4_E, target_tangent, eri_mo, *,
                        numerics, tangents=None, fit=None):
    """(natm, natm, 3, 3): d2E_X/dR dR of the target whose MO partials are
    (gammaF, Gamma4_E), on a Hartree-Fock reference with exact integrals.

    target_tangent(dF_mo, deri_mo) -> (dgammaF, dGamma4_E): the target's
    partials along a change of the MO Fock matrix (general, not diagonal) and
    integrals. numerics: the run's `Numerics` (multiplier and orbital-response
    solves). tangents: a `MOTangents` of mf, built here if omitted.
    fit: None for exact integrals, or the `FittedIntegrals` eri_mo was fitted
    with (the mean field fitted in the same auxiliary basis).
    Add the mean field's own Hessian for a total.

    The twin of `grad_engine.correlation_gradients`' Hartree-Fock branch,
    which folds the Fock partial into the four-index density; a reference
    with a functional (`RKS(xc='HF')` included) goes, as its gradient does,
    to `kohn_sham_correlation_hessian`, the twin of
    `kohn_sham_correlation_gradients`. On a Hartree-Fock reference the two
    agree to rounding."""
    if xc_hybrid_coeff(mf)[0]:
        raise NotImplementedError(
            'correlation_hessian: the four-index route folds the Hartree-Fock '
            'Fock; a Kohn-Sham reference needs its own response kernel')
    C = mf.mo_coeff
    state = LagrangianState(mf, gammaF, Gamma4_E, eri_mo, numerics)
    tangents = (MOTangents(mf, eri_mo, numerics, fit=fit) if tangents is None
                else tangents)
    gamma_ao = _sym(C @ state.gamma @ C.T)
    M_ao = _sym(C @ state.M @ C.T)
    G_ao = ao_backtransform(state.G4, C)
    hess = one_electron_second(mol, mf, gamma_ao, M_ao)
    hess += (two_electron_second(mol, G_ao) if fit is None
             else fit.second(G_ao))
    # fitted route: the four-index first derivatives, contracted whole
    d_eri = (None if fit is None
             else [fit.eri_derivative(a) for a in range(mol.natm)])
    for b in range(mol.natm):
        cols = _tangent_columns(mol, mf, state, tangents.along(b),
                                target_tangent, fit, d_eri)
        hess[:, b] += cols.transpose(1, 2, 0)
    return hess


def _tangent_columns(mol, mf, state, directions, target_tangent, fit, d_eri):
    """(len(directions), natm, 3): the gradient's skeleton contracted with
    the densities' tangents along each direction (U, dh, deri, dF), the
    total-derivative half of a Hessian column."""
    C = mf.mo_coeff
    dg, dm, gbar = [], [], []
    for U, dh, deri, dF in directions:
        dgammaF, dGamma4_E = target_tangent(dF, deri)
        t = state.tangent(dgammaF, dGamma4_E, dh, deri, dF)
        g_ao, m_ao, G_ao_y = state.ao_tangents(C, U, *t)
        dg.append(g_ao)
        dm.append(m_ao)
        gbar.append(G_ao_y if fit is not None
                    else permutation_sum(G_ao_y))
    # first derivatives of the integrals contracted with the densities'
    # tangents along each direction
    if fit is None:
        two = two_electron_skeleton(mol, gbar)
    else:
        two = np.array([[[np.sum(g * d[x]) for x in range(3)]
                         for d in d_eri] for g in gbar])
    return two + one_electron_skeleton(mol, mf, dg, dm)


def correlation_hessian_vectors(mol, mf, gammaF, Gamma4_E, target_tangent,
                                eri_mo, vectors, *, numerics, tangents,
                                fit=None):
    """(3 natm, k): the correlation Hessian of `correlation_hessian` applied
    to k nuclear directions (columns of `vectors`, Cartesian, atom-major).

    The fixed-density second derivative is the whole (3 natm)^2 matrix,
    formed once; the densities' tangents, the target's and the multiplier's
    solve are taken along each direction alone (`MOTangents.along_vector`),
    so that part costs k directions and not 3 natm."""
    if xc_hybrid_coeff(mf)[0]:
        raise NotImplementedError(
            'correlation_hessian_vectors: the four-index route folds the '
            'Hartree-Fock Fock; a Kohn-Sham reference needs its own response '
            'kernel')
    vectors = np.asarray(vectors, float)
    natm = mol.natm
    if vectors.ndim != 2 or vectors.shape[0] != 3 * natm:
        raise ValueError(f'vectors: (3 natm, k) = ({3 * natm}, k), got '
                         f'{vectors.shape}')
    C = mf.mo_coeff
    state = LagrangianState(mf, gammaF, Gamma4_E, eri_mo, numerics)
    gamma_ao = _sym(C @ state.gamma @ C.T)
    M_ao = _sym(C @ state.M @ C.T)
    G_ao = ao_backtransform(state.G4, C)
    fixed = one_electron_second(mol, mf, gamma_ao, M_ao)
    fixed += (two_electron_second(mol, G_ao) if fit is None
              else fit.second(G_ao))
    fixed = fixed.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm)
    d_eri = (None if fit is None
             else [fit.eri_derivative(a) for a in range(natm)])
    out = fixed @ vectors
    for j in range(vectors.shape[1]):
        cols = _tangent_columns(mol, mf, state,
                                [tangents.along_vector(vectors[:, j])],
                                target_tangent, fit, d_eri)
        out[:, j] += cols[0].ravel()
    return out


# ---------------------------------------------------------------------------
# Kohn-Sham reference
# ---------------------------------------------------------------------------

def _weight_matrix(w):
    """The symmetric MO weight of a shift: diag(w) for a vector, the
    symmetric part of a matrix."""
    w = np.asarray(w, float)
    return np.diag(w) if w.ndim == 1 else 0.5 * (w + w.T)


def coulomb_density(A, B):
    """Gamma with sum Gamma (ab|cd)^x = Tr[A J^x[B]]."""
    return np.einsum('pq,rs->pqrs', A, B)


def exchange_density(A, B):
    """Gamma with sum Gamma (ab|cd)^x = Tr[A K^x[B]], K[B]_ab = (ac|bd) B_cd."""
    return np.einsum('pr,qs->pqrs', A, B)


class KohnShamPieces:
    """The skeleton operators a Kohn-Sham Hessian reads, per coordinate:
    the four-index first derivatives (exact or fitted), the overlap's, the
    skeleton Fock derivative and the moving grid's d v_xc."""

    def __init__(self, mf, tangents, fit=None):
        mol = mf.mol
        self.mf, self.mol = mf, mol
        self.d_eri = [eri_derivative(mol, a) if fit is None
                      else fit.eri_derivative(a) for a in range(mol.natm)]
        self.d_s = [overlap_derivative(mol, a) for a in range(mol.natm)]
        self.f1 = tangents.f1
        self.cx = xc_hybrid_coeff(mf)[1]
        self.ks = is_kohn_sham(mf)
        self.D = mf.make_rdm1()
        nao = mol.nao
        self.v1 = (xc_grid_jets.potential_matrix_derivative(
            mol, mf.grids, mf._numint, mf.xc, self.D) if self.ks
            else np.zeros((mol.natm, 3, nao, nao)))

    def jk1(self, b, x, X):
        """(J^y[X], K^y[X]) skeleton AO matrices along coordinate (b, x)."""
        d = self.d_eri[b][x]
        return (np.einsum('abcd,cd->ab', d, X, optimize=True),
                np.einsum('acbd,cd->ab', d, X, optimize=True))

    def contract(self, G):
        """(natm, 3): sum G (ab|cd)^x for every coordinate."""
        return np.array([[np.sum(d[x] * G) for x in range(3)]
                         for d in self.d_eri])

    def coulomb_exchange(self, A, B, cj, ck):
        """(natm, 3): cj Tr[A J^x[B]] + ck Tr[A K^x[B]] for every coordinate,
        without a four-index density."""
        return np.array([[cj * np.einsum('abcd,ab,cd->', d[x], A, B,
                                         optimize=True)
                          + ck * np.einsum('acbd,ab,cd->', d[x], A, B,
                                           optimize=True)
                          for x in range(3)] for d in self.d_eri])

    def one(self, gamma_ao, M_ao):
        """(natm, 3): Tr[gamma F^x] + Tr[M S^x] with the skeleton Fock."""
        return np.array([[np.sum(gamma_ao * f[x]) + np.sum(M_ao * s[x])
                          for x in range(3)]
                         for f, s in zip(self.f1, self.d_s)])

    def grid(self, name, *args):
        mf = self.mf
        return getattr(xc_grid_jets, name)(self.mol, mf.grids, mf._numint,
                                           mf.xc, *args)


def kohn_sham_correlation_hessian(mol, mf, gammaF, Gamma4_E, target_tangent,
                                  eri_mo, Y_extra, *, numerics, tangents,
                                  fit=None, shift_weights=None,
                                  double_counting=True):
    """(natm, natm, 3, 3): the Hessian of the correlated Lagrangian on a
    Kohn-Sham (or Hartree-Fock) reference, the twin of
    `grad_engine.kohn_sham_correlation_gradients` plus the exact-exchange
    double counting E_dc = E_HF[D] - E_KS[D] the dRPA ground state carries
    (`rpa.exchange_double_counting`; Y_extra its orbital-rotation gradient).

    The gradient it differentiates, with fixed AO densities,

        g_x = sum Gamma4_E (ab|cd)^x + Tr[gamma F^x] + Tr[M S^x] + E_dc^x[D]

    with F^x the skeleton Fock derivative (exchange at the reference's
    fraction c, the moving grid's v_xc), gamma = gammaF + Lambda relaxed on the
    reference's own response kernel G = J - c K/2 + f_xc, and
    E_dc^x = -(1 - c)/4 Tr[D K^x[D]] - E_xc^x[D]. Its total derivative adds
    to the fixed-density second derivatives the densities' tangents (the
    multiplier's from one solve per coordinate) and the density D's own:
    Tr[gamma (J^x - c K^x/2)[dD]] + d/dx Tr[gamma f_xc dD] for the Fock and
    Tr[dD O^x] for E_dc, O = Sigma_x - v_xc.

    A static shift E_s = sum_pq w_pq <p|O|q> rides along when shift_weights
    (w over the MO index, or a symmetric matrix of them) is given, the
    quasiparticle energies' Sigma_x - v_xc: the target then also reads the
    shifts' tangent, the MO matrix dO, and returns its weights' tangent,
    target_tangent(dF, dERI, dO) -> (d gammaF, d Gamma4, d w), and Y_extra
    must hold E_s's orbital-rotation gradient
    (`static_correction.qp_xc_correction_Y`). E_s is the Fock partial's
    pattern with O in place of the Fock matrix: its response
    R(x) = J(x) - K(x)/2 - G(x), its skeleton -(1 - c)/2 K^x - v_xc^x, and
    a fixed-density second derivative of each. double_counting=False drops
    E_dc, for a ground state that is the reference's own E_KS.

    Global hybrids and pure functionals (LDA, GGA), exact or fitted
    integrals; the mean field's own Hessian is `mean_field_hessian`.
    """
    C, eps = mf.mo_coeff, mf.mo_energy
    nocc = mol.nelectron // 2
    o = slice(0, nocc)
    F = np.diag(eps)
    h_mo = C.T @ mf.get_hcore() @ C
    zero = np.zeros_like(gammaF)
    p = KohnShamPieces(mf, tangents, fit)
    cx, D, G = p.cx, p.D, tangents.response
    second2e = (lambda X: two_electron_second(mol, X)) if fit is None \
        else fit.second

    def fpy(gam):
        return fock_partial_Y(mf, gam, nocc)

    gS = _sym(gammaF)
    Y_E = orbital_Y(zero, Gamma4_E, h_mo, eri_mo) + fpy(gammaF) + Y_extra
    c = close_lagrangian(fpy, Y_E, eps, gS, numerics=numerics)
    lam, gam, M = c.lam, c.gamma, c.M
    gam_ao, M_ao = _sym(C @ gam @ C.T), _sym(C @ M @ C.T)
    G4E_ao = ao_backtransform(Gamma4_E, C)
    O_ao = mean_field_static_operator(mf)
    Obar = C.T @ O_ao @ C

    # fixed densities, second-derivative integrals
    hess = (second2e(G4E_ao) + one_electron_second(mol, mf, gam_ao, M_ao)
            + second2e(coulomb_density(gam_ao, D)
                       - 0.5 * cx * exchange_density(gam_ao, D)))
    if double_counting:
        hess += second2e(-0.25 * (1.0 - cx) * exchange_density(D, D))
    if p.ks and double_counting:
        hess += (p.grid('potential', gam_ao, D)[1]
                 - p.grid('energy', D)[1])
    elif p.ks:
        hess += p.grid('potential', gam_ao, D)[1]
    if shift_weights is not None:
        ws = _weight_matrix(shift_weights)
        ws_ao = C @ ws @ C.T
        hess += second2e(-0.5 * (1.0 - cx) * exchange_density(ws_ao, D))
        if p.ks:
            hess -= p.grid('potential', ws_ao, D)[1]

        def respond(x):
            vj, vk = mf.get_jk(mol, x, hermi=1)
            return vj - 0.5 * vk - G(x)
        Q_s = C.T @ respond(ws_ao) @ C
        kmd_s = (p.grid('kernel_matrix_derivative', ws_ao, D) if p.ks
                 else None)

    # the Fock partial's orbital-rotation gradient and its tangent
    held = {}

    def fpy_parts(g):
        gs = _sym(g)
        g_ao = C @ gs @ C.T
        Q = C.T @ G(g_ao) @ C
        kmd = (p.grid('kernel_matrix_derivative', g_ao, D) if p.ks else None)
        return gs, g_ao, Q, kmd

    def dfpy(key, g, dg, U, dF, dD, b, x):
        if key not in held:
            held[key] = fpy_parts(g)
        gs, g_ao, Q, kmd = held[key]
        dgs = _sym(dg)
        dg_ao = C @ (dgs + U @ gs + gs @ U.T) @ C.T
        j1, k1 = p.jk1(b, x, g_ao)
        dG = G(dg_ao) + j1 - 0.5 * cx * k1
        if p.ks:
            dG = dG + kmd[b, x] + p.grid('kernel_density_matrix', g_ao, dD, D)
        out = 2.0 * dF @ gs + 2.0 * F @ dgs
        out[:, o] += 4.0 * (U.T @ Q + Q @ U + C.T @ dG @ C)[:, o]
        return out

    def static_operator_tangent(dD, b, x):
        """d O / dR along (b, x), O = Sigma_x - v_xc in the AO basis."""
        _, k1 = p.jk1(b, x, D)
        vj, vk = mf.get_jk(mol, dD, hermi=1)
        return (-0.5 * (1.0 - cx) * k1 - p.v1[b, x]
                + vj - 0.5 * vk - G(dD))

    def dyx(U, dD, b, x):
        if not double_counting or (not p.ks and cx == 1.0):
            return np.zeros_like(F)
        dO = static_operator_tangent(dD, b, x)
        out = np.zeros_like(F)
        out[:, o] = 4.0 * (U.T @ Obar + Obar @ U + C.T @ dO @ C)[:, o]
        return out

    def shift_columns(U, dD, b, x, dF, deri):
        """(target tangent, d Y of E_s, E_s's skeleton tangent) along (b, x)."""
        dObar = (U.T @ Obar + Obar @ U
                 + C.T @ static_operator_tangent(dD, b, x) @ C)
        dgF, dG4E, dw = target_tangent(dF, deri, dObar)
        dws = _weight_matrix(dw)
        dws_ao = _sym(C @ (dws + U @ ws + ws @ U.T) @ C.T)
        _, k1 = p.jk1(b, x, ws_ao)
        dR = respond(dws_ao) - 0.5 * (1.0 - cx) * k1
        if p.ks:
            dR = dR - kmd_s[b, x] - p.grid('kernel_density_matrix', ws_ao,
                                           dD, D)
        dY = 2.0 * dObar @ ws + 2.0 * Obar @ dws
        dY[:, o] += 4.0 * (U.T @ Q_s + Q_s @ U + C.T @ dR @ C)[:, o]
        col = (p.coulomb_exchange(dws_ao, D, 0.0, -0.5 * (1.0 - cx))
               + p.coulomb_exchange(ws_ao, dD, 0.0, -0.5 * (1.0 - cx)))
        if p.ks:
            col -= (np.einsum('axmn,mn->ax', p.v1, dws_ao)
                    + p.grid('kernel_gradient', ws_ao, dD, D))
        return (dgF, dG4E), dY, col

    for b in range(mol.natm):
        for x, (U, dh, deri, dF) in enumerate(tangents.along(b)):
            dD = density_tangent(C, U, nocc)
            if shift_weights is None:
                dgF, dG4E = target_tangent(dF, deri)
                dY_s, col_s = 0.0, 0.0
            else:
                (dgF, dG4E), dY_s, col_s = shift_columns(U, dD, b, x, dF,
                                                         deri)
            dY_E = (orbital_Y(zero, dG4E, h_mo, eri_mo)
                    + orbital_Y(zero, Gamma4_E, dh, deri)
                    + dfpy('F', gammaF, dgF, U, dF, dD, b, x)
                    + dyx(U, dD, b, x) + dY_s)
            rhs = dY_E + dfpy('L', lam, zero, U, dF, dD, b, x)
            dlam, _ = solve_orbital_multipliers(fpy, rhs, eps,
                                                numerics=numerics)
            dY = rhs + fpy(dlam)
            dM = -0.25 * (dY + dY.T)
            dgam = _sym(dgF) + dlam
            dgam_ao = _sym(C @ (dgam + U @ gam + gam @ U.T) @ C.T)
            dM_ao = _sym(C @ (dM + U @ M + M @ U.T) @ C.T)
            dG4E_ao = ao_backtransform(dG4E + spread_four(Gamma4_E, U), C)
            col = (p.contract(dG4E_ao) + p.one(dgam_ao, dM_ao)
                   + p.coulomb_exchange(gam_ao, dD, 1.0, -0.5 * cx))
            if double_counting:
                col += p.coulomb_exchange(dD, D, 0.0, -0.5 * (1.0 - cx))
            if p.ks and double_counting:
                col += (p.grid('kernel_gradient', gam_ao, dD, D)
                        - np.einsum('axmn,mn->ax', p.v1, dD))
            elif p.ks:
                col += p.grid('kernel_gradient', gam_ao, dD, D)
            hess[:, b, :, x] += col + col_s
    return hess
