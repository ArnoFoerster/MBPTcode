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

from src.Base.pyscf.dispersion import dispersion_hessian
from src.Base.pyscf.pyscf_interface import exchange_channels, xc_hybrid_coeff
from src.Base.utils.parallel.shared_columns import shared
from src.gradients.exchange_derivatives import (
    long_range_exchange, separate_exchange_derivatives)
from src.gradients.grad_engine import (permutation_sum, y_fold_lambda,
                                       ao_backtransform, fold_fock, orbital_Y,
                                       two_electron_skeleton)
from src.gradients.mean_field_response import fock_partial_Y
from src.gradients.multipliers import (close_lagrangian,
                                       solve_orbital_multipliers)
from src.gradients.one_electron import one_electron_skeleton
from src.gradients import xc_grid_derivatives
from src.gradients.orbital_tangents import (MOTangents, density_tangent,
                                            eri_derivative,
                                            grid_free_hessian,
                                            is_kohn_sham, mo_transform,
                                            overlap_derivative, rotate_four)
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
    (`orbital_tangents.skeleton_fock_derivatives`), and E_xc's fixed-density
    second derivative is `xc_grid_derivatives.energy`'s in place of the one
    pyscf takes on a held grid. The exchange pyscf does not
    differentiate, an ISDF-K mean field's and the long-range channel of a
    density-fitted one, adds -Tr[D K^xy[D]] / 4 (`exchange_derivatives`); its
    orbital response is in `tangents` either way. A functional that names a
    D3 or D4 correction carries it in its energy and force, and its second
    derivative is added here (`dispersion_hessian`): pyscf's own is in
    `kernel`, which this assembly does not call."""
    C = mf.mo_coeff
    nocc = mf.mol.nelectron // 2
    mo1, e1 = [], []
    for iatm in range(mf.mol.natm):
        U = tangents.rotations[iatm]
        mo1.append(np.einsum('up,xpi->xui', C, U[:, :, :nocc]))
        e1.append(np.array([d[3][:nocc, :nocc]
                            for d in tangents.along_fock(iatm)]))
    hobj = grid_free_hessian(mf)
    hess = (hobj.hess_elec(mf.mo_energy, C, mf.mo_occ, mo1=mo1, mo_e1=e1,
                           h1ao=tangents.f1)
            + hobj.hess_nuc())
    separate = separate_exchange_derivatives(mf)
    if separate is not None:
        hess = hess - 0.25 * separate[1]
    if is_kohn_sham(mf):
        hess = hess + xc_grid_derivatives.energy(
            mf.mol, mf.grids, mf._numint, mf.xc, mf.make_rdm1())[1]
    return hess + dispersion_hessian(mf)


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
        if not np.any(vectors[:, j]):
            continue                      # no displacement, no tangent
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


class WholeColumns:
    """What `lagrangian_hessian` tells its two-electron operators around the
    loop over the directions, for one whose columns come whole."""

    def expect(self, directions):
        """The directions (n, natm, 3) to come, in order."""

    def rest(self):
        """What the columns left out, one (natm, 3) per direction, or
        None."""


class KohnShamPieces(WholeColumns):
    """The skeleton operators a Kohn-Sham Hessian reads along a nuclear
    direction v (natm, 3): the four-index first derivatives (exact or
    fitted), the overlap's, the skeleton Fock derivative and the moving
    grid's d v_xc. `fitted_mean_field.FittedKohnShamPieces` is its twin on
    three-index integrals.

    `jk1`, `second_jk` and `columns` take the bare exchange K. The
    Lagrangian also carries the reference's own, K_ref = sum c_w K(w) over
    its channels (`exchange_channels`): `reference_jk1`, `energy_second` and
    `energy_columns` take both, an exchange density being the pair
    (on K, on K_ref), either None. The long-range channel of a range-separated
    hybrid stands on four-centre integrals (`exchange_derivatives`)."""

    def __init__(self, mf, tangents, fit=None):
        self._common(mf, tangents)
        self.fit = fit
        self.d_eri = [eri_derivative(self.mol, a) if fit is None
                      else fit.eri_derivative(a)
                      for a in range(self.mol.natm)]

    def _common(self, mf, tangents):
        self.mf, self.mol = mf, mf.mol
        mol = self.mol
        self.d_s = np.array([overlap_derivative(mol, a)
                             for a in range(mol.natm)])
        self.f1 = np.array([np.asarray(f) for f in tangents.f1])
        self.bare_weight = exchange_channels(mf)[0][1]
        self.long_range = self._long_range(mf)
        self.ks = is_kohn_sham(mf)
        self.D = mf.make_rdm1()
        nao = mol.nao
        self.v1 = (tangents.v1 if self.ks
                   else np.zeros((mol.natm, 3, nao, nao)))

    def _long_range(self, mf):
        """(weight, operator) of the reference's long-range exchange, or
        None."""
        held = long_range_exchange(mf)
        return None if held is None else (held[0], held[1].scoped())

    def whole_exchange(self):
        """Whether the reference's exchange is the whole bare one."""
        return self.bare_weight == 1.0 and self.long_range is None

    def reference_jk1(self, v, X, with_j=True):
        """(J^v[X], K^v[X], K_ref^v[X])."""
        j, k = self.jk1(v, X, with_j)
        k_ref = self.bare_weight * k
        if self.long_range is not None:
            weight, exchange = self.long_range
            k_ref = k_ref + weight * exchange.matrix(v, X)
        return j, k, k_ref

    def _bare(self, pair):
        """The density on K of an exchange pair."""
        full, ref = pair
        if ref is None:
            return np.zeros_like(self.D) if full is None else full
        ref = self.bare_weight * ref
        return ref if full is None else full + ref

    def energy_second(self, A_j, pair, B):
        """`second_jk` of Tr[A_j J[B]] + Tr[full K[B]] + Tr[ref K_ref[B]],
        pair = (full, ref)."""
        out = self.second_jk(A_j, self._bare(pair), B)
        if self.long_range is not None and pair[1] is not None:
            weight, exchange = self.long_range
            out = out + weight * exchange.fixed_second(pair[1], B)
        return out

    def energy_columns(self, v, held, terms):
        """`columns` with exchange pairs in place of the densities on K."""
        def bare(term):
            return term[0], self._bare(term[1]), term[2]
        out = self.columns(v, bare(held), [bare(t) for t in terms])
        if self.long_range is not None:
            weight, exchange = self.long_range
            zero = np.zeros_like(self.D)
            pairs = [(zero if ref is None else ref, B)
                     for _, (_, ref), B in [held] + list(terms)]
            out = out + weight * exchange.columns(v, pairs[0], pairs[1:])
        return out

    def eri_along(self, v):
        """The skeleton derivative of (ab|cd) along v."""
        return combined(v, self.d_eri)

    def jk1(self, v, X, with_j=True):
        """(J^v[X], K^v[X]) skeleton AO matrices along v; J None without
        with_j."""
        j, k = None, 0.0
        for a, x in zip(*np.nonzero(v)):
            d = self.d_eri[a][x]
            k = k + v[a, x] * np.einsum('acbd,cd->ab', d, X, optimize=True)
            if with_j:
                j = ((0.0 if j is None else j) + v[a, x]
                     * np.einsum('abcd,cd->ab', d, X, optimize=True))
        return j, k

    def contract(self, G):
        """(natm, 3): sum G (ab|cd)^x for every coordinate."""
        return np.array([[np.sum(d[x] * G) for x in range(3)]
                         for d in self.d_eri])

    def second_jk(self, A_j, A_k, B):
        """(natm, natm, 3, 3): the second-derivative integrals of
        Tr[A_j J[B]] + Tr[A_k K[B]] at fixed symmetric densities."""
        G = coulomb_density(A_j, B) + exchange_density(A_k, B)
        return (two_electron_second(self.mol, G) if self.fit is None
                else self.fit.second(G))

    def columns(self, v, held, terms):
        """(natm, 3): sum over terms (A_j, A_k, B) of Tr[A_j J^x[B]]
        + Tr[A_k K^x[B]] for every coordinate x (A_j may be None), and the
        part of the second derivative of `held`'s term along v that
        `second_jk` leaves out: none on four-index integrals."""
        out = np.zeros((self.mol.natm, 3))
        for A_j, A_k, B in terms:
            for a, d in enumerate(self.d_eri):
                for x in range(3):
                    out[a, x] += np.einsum('acbd,ab,cd->', d[x], A_k, B,
                                           optimize=True)
                    if A_j is not None:
                        out[a, x] += np.einsum('abcd,ab,cd->', d[x], A_j, B,
                                               optimize=True)
        return out

    def one(self, gamma_ao, M_ao):
        """(natm, 3): Tr[gamma F^x] + Tr[M S^x] with the skeleton Fock."""
        return (np.einsum('axmn,mn->ax', self.f1, gamma_ao, optimize=True)
                + np.einsum('axmn,mn->ax', self.d_s, M_ao, optimize=True))

    def grid(self, name, *args):
        mf = self.mf
        return getattr(xc_grid_derivatives, name)(
            self.mol, mf.grids, mf._numint, mf.xc, *args)


def combined(v, per_atom):
    """sum_ax v[a, x] per_atom[a][x] over the nonzero components of v."""
    out = 0.0
    for a, x in zip(*np.nonzero(v)):
        out = out + v[a, x] * per_atom[a][x]
    return out


class FourIndexCorrelation(WholeColumns):
    """The correlated energy's two-electron half of a Lagrangian Hessian on
    the four-index route: the two-particle density Gamma4_E contracted with
    (pq|rs), its orbital-rotation gradient and their tangents.
    `df_correlation.FactorCorrelation` is its twin on a three-index factor."""

    def __init__(self, mf, pieces, Gamma4_E, target_tangent, eri_mo):
        self.C, self.pieces = mf.mo_coeff, pieces
        self.G4, self.eri = Gamma4_E, eri_mo
        self.target_tangent = target_tangent
        self.zero = np.zeros((self.C.shape[1],) * 2)

    def rotation_gradient(self):
        return orbital_Y(self.zero, self.G4, self.zero, self.eri)

    def second(self):
        """(natm, natm, 3, 3) at fixed densities."""
        G = ao_backtransform(self.G4, self.C)
        p = self.pieces
        return (two_electron_second(p.mol, G) if p.fit is None
                else p.fit.second(G))

    def along(self, v, U, dF, dO):
        """(d gammaF, dY, column (natm, 3), d shift weights or None) along v:
        the target's Fock partial's tangent, the orbital-rotation gradient's
        and the skeleton contracted with the density's."""
        deri = (mo_transform(self.pieces.eri_along(v), self.C)
                + rotate_four(self.eri, U))
        out = (self.target_tangent(dF, deri) if dO is None
               else self.target_tangent(dF, deri, dO))
        dG4 = out[1]
        dY = (orbital_Y(self.zero, dG4, self.zero, self.eri)
              + orbital_Y(self.zero, self.G4, self.zero, deri))
        col = self.pieces.contract(ao_backtransform(
            dG4 + spread_four(self.G4, U), self.C))
        return out[0], dY, col, (None if dO is None else out[2])


def kohn_sham_correlation_hessian(mol, mf, gammaF, Gamma4_E, target_tangent,
                                  eri_mo, Y_extra, *, numerics, tangents,
                                  fit=None, shift_weights=None,
                                  double_counting=True):
    """(natm, natm, 3, 3): `lagrangian_hessian` on four-index integrals,
    exact or fitted (fit, a `FittedIntegrals`), of the target whose MO
    partials are (gammaF, Gamma4_E); target_tangent(dF, dERI[, dO]) ->
    (d gammaF, d Gamma4[, d shift weights])."""
    pieces = KohnShamPieces(mf, tangents, fit)
    return lagrangian_hessian(
        mol, mf, gammaF, FourIndexCorrelation(mf, pieces, Gamma4_E,
                                              target_tangent, eri_mo),
        pieces, Y_extra, numerics=numerics, tangents=tangents,
        shift_weights=shift_weights, double_counting=double_counting)


def lagrangian_hessian(mol, mf, gammaF, correlation, pieces, Y_extra, *,
                       numerics, tangents, shift_weights=None,
                       double_counting=True, vectors=None, fields=None):
    """(natm, natm, 3, 3): the Hessian of the correlated Lagrangian on a
    Kohn-Sham (or Hartree-Fock) reference, the twin of
    `grad_engine.kohn_sham_correlation_gradients` plus the exact-exchange
    double counting E_dc = E_HF[D] - E_KS[D] the dRPA ground state carries
    (`rpa.exchange_double_counting`; Y_extra its orbital-rotation gradient).
    With vectors, (3 natm, k) nuclear directions as columns (Cartesian,
    atom-major), the Hessian times them, (3 natm, k): the tangents, the
    target's and the multiplier's solve are taken along each direction
    alone. With fields, `FieldTangent`s of one-electron operators q (fixed in
    the atomic orbitals), the derivative of the gradient with each q's
    strength, (k, natm, 3).

    The gradient it differentiates, with fixed AO densities,

        g_x = E_2^x + Tr[gamma F^x] + Tr[M S^x] + E_dc^x[D]

    with E_2^x the correlation's own skeleton (`correlation`: a two-particle
    density on (ab|cd)^x, or three- and two-index ones on a fitted factor),
    F^x the skeleton Fock derivative (the reference's own exchange K_ref, the
    moving grid's v_xc), gamma = gammaF + Lambda relaxed on the
    reference's own response kernel G = J - K_ref/2 + f_xc, and
    E_dc^x = -Tr[D (K - K_ref)^x[D]] / 4 - E_xc^x[D]. K_ref is c K on a global
    hybrid and one weighted K(w) per channel on a range-separated one
    (`KohnShamPieces`). Its total derivative adds
    to the fixed-density second derivatives the densities' tangents and the
    density D's own:
    Tr[gamma (J - K_ref/2)^x[dD]] + d/dx Tr[gamma f_xc dD] for the Fock and
    Tr[dD O^x] for E_dc, O = Sigma_x - v_xc.

    A static shift E_s = sum_pq w_pq <p|O|q> rides along when shift_weights
    (w over the MO index, or a symmetric matrix of them) is given, the
    quasiparticle energies' Sigma_x - v_xc: the target then also reads the
    shifts' tangent, the MO matrix dO, and returns its weights' tangent, and
    Y_extra must hold E_s's orbital-rotation gradient
    (`static_correction.qp_xc_correction_Y`). E_s is the Fock partial's
    pattern with O in place of the Fock matrix: its response
    R(x) = J(x) - K(x)/2 - G(x), its skeleton -(K - K_ref)^x/2 - v_xc^x, and
    a fixed-density second derivative of each. double_counting=False drops
    E_dc, for a ground state that is the reference's own E_KS.

    The multiplier's tangent dLambda is not solved for in the canonical gauge
    (`MOTangents.canonical`). It enters g_x linearly, as Tr[dLambda F^x] +
    Tr[dM S^x], and along x the Fock matrix keeps its zero off-diagonal, so
    that Tr[dLambda F^x] = -sum U^x Y[dLambda]. With U^x = -S^x/2 + A^x, A^x
    antisymmetric, the symmetric part cancels dLambda's share of dM and
    antisym(Y[dLambda]) = -antisym(dY) leaves

        sum_pq A^x_pq dY_pq,

    dY the tangent of the orbital-rotation gradient at fixed Lambda. In
    another gauge dF is not diagonal, and dLambda is solved for, once per
    direction.

    correlation: `FourIndexCorrelation` or its three-index twin; pieces: the
    mean field's skeleton operators, `KohnShamPieces` or its three-index
    twin. Hybrids and pure functionals (LDA, GGA); the mean field's
    own Hessian is `mean_field_hessian`.
    """
    natm = mol.natm
    held = LagrangianColumns(mol, mf, gammaF, correlation, pieces, Y_extra,
                             numerics=numerics, tangents=tangents,
                             shift_weights=shift_weights,
                             double_counting=double_counting)
    if fields is not None:
        return held.columns([(np.zeros((natm, 3)), f) for f in fields])
    n = 3 * natm
    directions = (np.eye(n) if vectors is None else vectors).T.reshape(
        -1, natm, 3)
    # a zero direction displaces nothing: its column is zero
    moving = np.array([bool(np.any(v)) for v in directions], dtype=bool)
    columns = np.zeros(directions.shape)
    if moving.any():
        columns[moving] = held.columns(
            [(v, tangents.nuclear(v)) for v in directions[moving]])
    columns, hess = columns.reshape(-1, n).T, held.fixed()
    if vectors is not None:
        return hess.transpose(0, 2, 1, 3).reshape(n, n) @ vectors + columns
    return hess + columns.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)


def reference_columns(mf, tangents, along):
    """(k, natm, 3): the derivative of the mean field's own force with the
    strength of each one-electron operator, `along` their `FieldTangent`s:
    Tr[dD F^x] - Tr[dW S^x], W the energy-weighted density."""
    C, nocc = mf.mo_coeff, mf.mol.nelectron // 2
    Co, eps = C[:, :nocc], mf.mo_energy[:nocc]
    f1 = np.array([np.asarray(f) for f in tangents.f1])
    s1 = np.array([overlap_derivative(mf.mol, a) for a in range(mf.mol.natm)])
    out = []
    for f in along:
        half = 2.0 * (C @ f.rotation[:, :nocc] * eps) @ Co.T
        dW = half + half.T + 2.0 * Co @ f.fock[:nocc, :nocc] @ Co.T
        dD = density_tangent(C, f.rotation, nocc)
        out.append(np.einsum('axmn,mn->ax', f1, dD, optimize=True)
                   - np.einsum('axmn,mn->ax', s1, dW, optimize=True))
    return np.array(out).reshape(-1, mf.mol.natm, 3)


class LagrangianColumns:
    """The second derivative of `lagrangian_hessian`'s Lagrangian in its two
    halves: `fixed`, the second-derivative integrals on fixed densities, and
    `columns`, the change of the gradient's densities along any combination of
    a nuclear direction and a one-electron operator. The arguments are
    `lagrangian_hessian`'s; density: the AO density Tr[density h] of the
    Lagrangian's first derivative."""

    def __init__(self, mol, mf, gammaF, correlation, pieces, Y_extra, *,
                 numerics, tangents, shift_weights=None, double_counting=True):
        self.fixed, self.columns, self.density = _lagrangian_columns(
            mol, mf, gammaF, correlation, pieces, Y_extra, numerics=numerics,
            tangents=tangents, shift_weights=shift_weights,
            double_counting=double_counting)


def _lagrangian_columns(mol, mf, gammaF, correlation, pieces, Y_extra, *,
                        numerics, tangents, shift_weights, double_counting):
    """(fixed, columns, density) of `LagrangianColumns`."""
    C, eps = mf.mo_coeff, mf.mo_energy
    nocc = mol.nelectron // 2
    o = slice(0, nocc)
    F = np.diag(eps)
    p = pieces
    D, G = p.D, tangents.response

    def fpy(gam):
        return fock_partial_Y(mf, gam, nocc)

    gS = _sym(gammaF)
    Y_E = correlation.rotation_gradient() + fpy(gammaF) + Y_extra
    c = close_lagrangian(fpy, Y_E, eps, gS, numerics=numerics)
    gam, M = c.gamma, c.M
    gam_ao, M_ao = _sym(C @ gam @ C.T), _sym(C @ M @ C.T)
    antisym = 0.5 * (np.asarray(tangents.rotations)
                     - np.swapaxes(tangents.rotations, 2, 3))
    Obar = C.T @ mean_field_static_operator(mf) @ C

    def kernel_parts(g_ao):
        """f_xc[D] g's skeleton derivative and its change with D."""
        if not p.ks:
            return None, None
        return (p.grid('kernel_matrix_derivative', g_ao, D),
                p.grid('KernelCurvature', g_ao, D))

    # fixed densities, second-derivative integrals
    # (exchange pairs: the density on K, the one on K_ref)
    on_k, on_ref = None, -0.5 * gam_ao
    if shift_weights is not None:
        ws = _weight_matrix(shift_weights)
        ws_ao = C @ ws @ C.T
        on_k, on_ref = -0.5 * ws_ao, on_ref + 0.5 * ws_ao
    of_dD = (gam_ao, (on_k, on_ref))      # what a change of D meets
    if double_counting:
        on_k = -0.25 * D + (0.0 if on_k is None else on_k)
        on_ref = on_ref + 0.25 * D
    held_jk = (gam_ao, (on_k, on_ref), D)

    def fixed():
        """(natm, natm, 3, 3) at fixed densities."""
        hess = (correlation.second()
                + one_electron_second(mol, mf, gam_ao, M_ao)
                + p.energy_second(*held_jk))
        if p.ks:
            hess += p.grid('potential', gam_ao, D)[1]
            if double_counting:
                hess -= p.grid('energy', D)[1]
            if shift_weights is not None:
                hess -= p.grid('potential', ws_ao, D)[1]
        return hess

    if shift_weights is not None:
        def bare_response(x):
            vj, vk = mf.get_jk(mol, x, hermi=1)
            return vj - 0.5 * vk

    # G meets the relaxed Fock partial and, with the opposite sign, the shift
    # (R = J - K/2 - G): one density carries both
    on_G = gam_ao if shift_weights is None else gam_ao - ws_ao
    Q = G(on_G)
    if shift_weights is not None:
        Q = Q + bare_response(ws_ao)
    Q = C.T @ Q @ C
    kmd, curvature = kernel_parts(on_G)

    def static_tangent(U, dD, v, response):
        """dO along v in the MO basis, O = Sigma_x - v_xc, or None where the
        Lagrangian carries no term in it."""
        if shift_weights is None and (not double_counting
                                      or (not p.ks and p.whole_exchange())):
            return None
        _, k1, k_ref = p.reference_jk1(v, D, with_j=False)
        vj, vk = mf.get_jk(mol, dD, hermi=1)
        dO = -0.5 * (k1 - k_ref) - combined(v, p.v1) + vj - 0.5 * vk
        return (U.T @ Obar + Obar @ U + C.T @ dO @ C
                - response)

    def column(v, along, densities=None):
        """(natm, 3): everything but the fixed-density second derivative
        along v, `along` the orbitals' whole `FieldTangent` there; densities:
        a list that takes the change of `density`, for which dLambda is
        solved for in every gauge."""
        U, dF, response = along
        dD = density_tangent(C, U, nocc)
        dO = static_tangent(U, dD, v, response)
        dgF, dY_E, col, dw = correlation.along(
            v, U, dF, None if shift_weights is None else dO)
        # Tr[dA O^x] of the double counting and of the shift, K part
        dA_o = np.zeros_like(D)
        if double_counting:
            dA_o = dA_o + dD
            if dO is not None:
                dY_E = dY_E + 0.0
                dY_E[:, o] += 4.0 * dO[:, o]
        dgs = _sym(dgF)
        dg_ao = _sym(C @ (dgs + U @ gam + gam @ U.T) @ C.T)
        j1, _, k_ref = p.reference_jk1(v, gam_ao)
        dG, on_dG = j1 - 0.5 * k_ref, dg_ao
        rhs = dY_E + 2.0 * dF @ gam + 2.0 * F @ dgs
        if shift_weights is not None:
            dws = _weight_matrix(dw)
            dws_ao = _sym(C @ (dws + U @ ws + ws @ U.T) @ C.T)
            dA_o = dA_o + dws_ao
            _, k1, k_ref = p.reference_jk1(v, ws_ao, with_j=False)
            dG = dG + bare_response(dws_ao) - 0.5 * (k1 - k_ref)
            on_dG = dg_ao - dws_ao
            rhs = rhs + 2.0 * dO @ ws + 2.0 * Obar @ dws
        dG = dG + G(on_dG)
        if p.ks:
            dG = dG + combined(v, kmd) + curvature(dD)
            # Tr[gamma f_xc^x dD], gamma what f_xc meets
            col = col + np.einsum('axmn,mn->ax', kmd, dD, optimize=True)
        rhs[:, o] += 4.0 * (U.T @ Q + Q @ U + C.T @ dG @ C)[:, o]
        dgam, dY = dgs, rhs
        if tangents.is_canonical and densities is None:
            col = col + np.einsum('axpq,pq->ax', antisym, rhs, optimize=True)
        else:
            dlam, _ = solve_orbital_multipliers(fpy, rhs, eps,
                                                numerics=numerics)
            dgam, dY = dgs + dlam, rhs + fpy(dlam)
        dM = -0.25 * (dY + dY.T)
        dgam_ao = _sym(C @ (dgam + U @ gam + gam @ U.T) @ C.T)
        if densities is not None:
            densities.append(dgam_ao)
        dM_ao = _sym(C @ (dM + U @ M + M @ U.T) @ C.T)
        col = (col + p.one(dgam_ao, dM_ao)
               + p.energy_columns(v, held_jk, [
                   of_dD + (dD,), (None, (-0.5 * dA_o, 0.5 * dA_o), D)]))
        if p.ks:
            col = col - np.einsum('axmn,mn->ax', p.v1, dA_o, optimize=True)
        return col

    def columns(along, densities=None):
        """(k, natm, 3): `column` of every (v (natm, 3), `FieldTangent`), over
        the ranks (`shared_columns`)."""
        def block(part):
            held = None if densities is None else []
            out = block_columns(part, held)
            return (out,) if held is None else (out, np.array(held))
        out = shared(block, along)
        if densities is not None:
            densities.extend(out[1])
        return out[0]

    def block_columns(along, densities):
        """One rank's `columns`, with what the operators hand over after the
        last one."""
        directions = np.array([v for v, _ in along])
        for part in (correlation, p):
            part.expect(directions)
        out = np.array([column(v, f, densities) for v, f in along])
        for part in (correlation, p):
            rest = part.rest()
            if rest is not None:
                out += rest
        return out

    return fixed, columns, gam_ao
