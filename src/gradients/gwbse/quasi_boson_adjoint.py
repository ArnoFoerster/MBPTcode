"""Reverse mode of the dense quasi-boson dRPA, G0W0 and BSE route.

The forward half is `SingleReference.GW.quasi_boson` and
`SingleReference.LinearResponse.quasi_boson_bse`; nothing here re-evaluates the
physics. Each adjoint class is the forward one plus its reverse half, so an
object built through this module IS the forward object as far as every energy
is concerned and carries the maps a gradient needs on top:

  RPAAdjoint     the boson density matrices dE_c/dA, dE_c/dB at fixed t, and
                 every Frechet/adjoint map of the amplitude equation J(t) and
                 of Abar(t). All of them go through ONE Daleckii-Krein divided
                 difference in the eigenbasis of t, which `RPA` already holds,
                 so no matrix function is re-diagonalized here
  QPqbAdjoint    the same quasiparticle solver, with `boson` pointing at the
                 class above so the chain rule finds those maps
  BSEqbAdjoint   the exact (F, ERI, t) partials of Omega_nu by
                 Hellmann-Feynman on (X, Y), with the per-quasiparticle-state
                 chain weight-folded -- everything downstream of the two
                 per-state carriers is LINEAR in them, so the weights fold
                 inside and the (n_ov)^3 maps run once instead of norb times

The composition seam is the two class attributes `QPqb.boson` and
`BSEqb.quasiparticle`: a forward-only object would carry no adjoint at all, and
a gradient caller has to reach the objects below rather than their bases.
"""
import numpy as np

from src.Base.numerics.constants import XC_SHIFT_GRADIENT_TOL
from src.Base.utils.linear_algebra.matrix_functions import eigh_sym
from src.SingleReference.GW.quasi_boson import QPqb
from src.SingleReference.LinearResponse.quasi_boson_rpa import RPA
from src.SingleReference.BSE.quasi_boson_bse import BSEqb
from src.gradients.gwbse.targets import chain_AB
from src.gradients.ov_gamma import OVGamma4


class RPAAdjoint(RPA):
    """The closed-form dRPA ground state with its reverse half."""

    # -- boson density matrices (partials of E_c at fixed t) --------------
    def gamma_A(self):
        """dE_c/dA_IJ = [sinh^2 t]_IJ."""
        return self.sinh_t @ self.sinh_t

    def gamma_B(self):
        """dE_c/dB_IJ = [sinh t cosh t]_IJ."""
        return self.sinh_t @ self.cosh_t

    def dJ_dAB_adjoint(self, Z):
        """Adjoint: d(sum_IJ Z_IJ J_IJ)/dA and /dB at fixed t (Z symmetric)."""
        Zs = 0.5 * (Z + Z.T)
        ep = self.exp_t @ Zs @ self.exp_t
        em = self.exp_mt @ Zs @ self.exp_mt
        return 0.5 * (ep - em), 0.5 * (ep + em)

    # -- Frechet helpers in the t eigenbasis ------------------------------
    def _L_exp(self, S, sign=+1):
        """Self-adjoint Frechet map L_{e^{sign t}}(S), symmetric S."""
        return frechet_funm_sym(self.t, lambda w: np.exp(sign * w),
                                lambda w: sign * np.exp(sign * w),
                                S, eig=(self.wt, self.Vt))

    def abar_t_gradient(self, T):
        """t-gradient of Tr[T Abar(t)], Abar = [e^t P e^t + e^-t M e^-t]/2."""
        Ts = 0.5 * (T + T.T)
        P = self.A + self.B
        Mm = self.A - self.B
        Q1 = P @ self.exp_t @ Ts
        Q2 = Mm @ self.exp_mt @ Ts
        return (self._L_exp(0.5 * (Q1 + Q1.T), +1)
                + self._L_exp(0.5 * (Q2 + Q2.T), -1))

    def abar_AB_adjoint(self, T):
        """(dA, dB)-adjoints of Tr[T Abar(t)] at fixed t."""
        Ts = 0.5 * (T + T.T)
        ep = self.exp_t @ Ts @ self.exp_t
        em = self.exp_mt @ Ts @ self.exp_mt
        return 0.5 * (ep + em), 0.5 * (ep - em)

    def linear_expt_t_gradient(self, K):
        """t-gradient of Tr[e^t K^T] = sum_IJ [e^t]_IJ K_IJ."""
        return self._L_exp(0.5 * (K + K.T), +1)

    # -- tangent of the boson density matrices (the Hessian's kernel) ------
    def plasmon_frame(self):
        """(L, L^-1, Omega, U) with L = (A-B)^{1/2} and L(A+B)L = U Omega^2 U^T.

        In this frame (A+B)(A-B) = V Omega^2 V^-1 with V = L^-1 U and
        V^-1 = U^T L, so E_c = (Tr[((A+B)(A-B))^{1/2}] - Tr A)/2 and every
        derivative of it is a divided difference of sqrt on Omega^2, which
        has a closed form without a degenerate-pair fallback."""
        if getattr(self, '_frame', None) is None:
            wM, VM = eigh_sym(0.5 * ((self.A - self.B) + (self.A - self.B).T))
            L = (VM * np.sqrt(wM)[None, :]) @ VM.T
            Linv = (VM * (1.0 / np.sqrt(wM))[None, :]) @ VM.T
            S = L @ (self.A + self.B) @ L
            lam, U = eigh_sym(0.5 * (S + S.T))
            self._frame = (L, Linv, np.sqrt(lam), U)
        return self._frame

    def boson_densities_plasmon(self):
        """(dE_c/dA, dE_c/dB) from the plasmon frame: the same matrices as
        (`gamma_A`, `gamma_B`) by another route, which is what makes them the
        base point of `boson_density_tangent`.

        With f(x) = sqrt(x) on X = (A+B)(A-B): G_P = (A-B) f'(X) and
        G_M = f'(X)(A+B), dE_c/dA = (G_P + G_M)/2 - 1/2, dE_c/dB = (G_P - G_M)/2.
        """
        L, Linv, om, U = self.plasmon_frame()
        g_p = (L @ U) @ np.diag(0.5 / om) @ (L @ U).T
        g_m = (Linv @ U) @ np.diag(0.5 * om) @ (Linv @ U).T
        eye = np.eye(len(om))
        return 0.5 * (g_p + g_m) - 0.5 * eye, 0.5 * (g_p - g_m)

    def boson_density_tangent(self, dA, dB):
        """(d gamma_A, d gamma_B) along (dA, dB): the second derivative of
        E_c with respect to (A, B) applied to one direction, exact.

        d f'(X)[dX] = V (Phi o V^-1 dX V) V^-1 with
        Phi_ij = (f'(w_i) - f'(w_j)) / (w_i - w_j) = -1 / (2 W_i W_j (W_i + W_j))
        on w = Omega^2, W = Omega (the diagonal is f''(w) = -1/(4 Omega^3)).
        In the frame V^-1 dX V = U^T L dP L U + Omega^2 U^T L^-1 dM L^-1 U
        for dX = dP (A-B) + (A+B) dM, dP = dA + dB, dM = dA - dB.
        """
        L, Linv, om, U = self.plasmon_frame()
        dP = 0.5 * ((dA + dB) + (dA + dB).T)
        dM = 0.5 * ((dA - dB) + (dA - dB).T)
        LU, LinvU = L @ U, Linv @ U
        k = LU.T @ dP @ LU + (om ** 2)[:, None] * (LinvU.T @ dM @ LinvU)
        phi = -1.0 / (2.0 * om[:, None] * om[None, :]
                      * (om[:, None] + om[None, :]))
        pk = phi * k
        # dG_P = dM f'(X) + (A-B) df',  dG_M = df' (A+B) + f'(X) dP
        dg_p = (dM @ LinvU) @ np.diag(0.5 / om) @ LU.T + LU @ pk @ LU.T
        dg_m = (LinvU @ (pk * (om ** 2)[None, :]) @ LinvU.T
                + LinvU @ np.diag(0.5 / om) @ (LU.T @ dP))
        dg_p = 0.5 * (dg_p + dg_p.T)
        dg_m = 0.5 * (dg_m + dg_m.T)
        return 0.5 * (dg_p + dg_m), 0.5 * (dg_p - dg_m)


class QPqbAdjoint(QPqb):
    """The diagonal quasi-boson EOM solve carrying differentiable bosons."""

    boson = RPAAdjoint


class BSEqbAdjoint(BSEqb):
    """BSE@G0W0 with the exact (F, ERI, t) partials of one excitation energy."""

    quasiparticle = QPqbAdjoint

    #: The frozen orbitals' blended shifts (`qp_frozen_blend.FrozenShiftBlend`)
    #: this solve was built with, None for the reference's shifts as they are.
    qp_frozen_blend = None

    def partials(self, n, thin=False):
        """(gammaF, Gamma4, t_grad) of Omega_n. t_grad None for TDA screening.
        thin: Gamma4 held as its blocks (`partials_with_shift`).

        A Kohn-Sham shift <p|Sigma_x - v_xc|p> is REFUSED here: it is no
        function of (F, ERI), so a force built from these three alone would
        miss d(shift)/dR. `partials_with_shift` returns its weights.
        """
        shift = float(np.abs(self.qp.delta).max())
        # By MAGNITUDE, not by nonzeroness: Sigma_x - v_xc is zero on a
        # Hartree-Fock reference analytically and round-off numerically, so
        # `delta.any()` refuses the one reference these three describe whole.
        if shift > XC_SHIFT_GRADIENT_TOL:
            raise NotImplementedError(
                f'the static <p|Sigma_x - v_xc|p> shift reaches {shift:.3e} '
                f'Ha here, and its nuclear derivative is a term of its own: '
                f'`qp_xc_correction_Y` and `qp_xc_correction_skeleton` at the '
                f'weights `partials_with_shift` returns. A force built from '
                f'these three alone would be missing it; DenseBSESurface '
                f'assembles it.')
        return self.partials_with_shift(n, thin=thin)[:3]

    def partials_with_shift(self, n, thin=False):
        """(gammaF, Gamma4, t_grad, shift_weights) of Omega_n.

        thin: Gamma4 an `OVGamma4`, the three blocks it has (the same
        numbers), in place of the (norb,)*4 array.

        shift_weights[p] = dOmega_n / d delta_p. The shift sits beside eps_p
        in the (p, p) element of the upfolded matrix, so it reaches the root
        with the root's quasiparticle weight rp^2, and Omega_n through the
        BSE diagonal's coefficient of eps^QP_p; an orbital outside the solved
        set keeps its mean-field eigenvalue and carries no shift. With a
        quasiparticle Hamiltonian (`qp_coupling`) the weights are a
        symmetric (norb, norb) matrix on <p|Sigma_x - v_xc|q>, the
        couplings' static blocks included.
        """
        nocc, nvirt, norb = self.nocc, self.nvirt, self.norb
        occ, virt = slice(0, nocc), slice(nocc, norb)
        X = self.X[:, n]
        Y = self.Y[:, n]
        CA = np.outer(X, X) + np.outer(Y, Y)                # (ia, jb)
        CB = np.outer(X, Y) + np.outer(Y, X)

        gammaF = np.zeros((norb, norb))
        Gamma4 = OVGamma4(norb, nocc) if thin else np.zeros((norb,) * 4)
        qb = self.qp.qb
        t_grad = None if self.screening == 'tda' else np.zeros_like(qb.t)

        # (i) QP-diagonal weights
        dCA = np.einsum('II->I', CA).reshape(nocc, nvirt)
        c = np.zeros(norb)
        c[nocc:] = dCA.sum(axis=0)
        c[:nocc] = -dCA.sum(axis=1)
        extra = None
        if self.qp_coupling is not None:
            # the one-body part A_ia,jb = delta_ij H_ab - delta_ab H_ij:
            # Omega's weight on every element of H
            CA4 = CA.reshape(nocc, nvirt, nocc, nvirt)
            h_bar = np.zeros((norb, norb))
            h_bar[virt, virt] = np.einsum('iaib->ab', CA4)
            h_bar[occ, occ] = -np.einsum('iaja->ij', CA4)
            c_h, g_f, static_w, eps_bar, wt_bar, t_eig = \
                self.qp_coupling.backward(h_bar)
            # the frozen orbitals' weight too: on eps alone (`_qp_chain`)
            members = sorted(set(self.qp_roots) | set(self.qp_frozen))
            c[members] = c_h[members]
            gammaF += g_f
            extra = (eps_bar, wt_bar, t_eig)
        shift_weights = self._qp_chain(c, gammaF, Gamma4, t_grad, extra)
        if self.qp_coupling is not None:
            shift_weights = np.diag(shift_weights) + static_w

        # (ii) bare exchange kappa (ia|jb) in A (CA) and B (CB); absent for a
        # triplet, where kappa = 0
        CAB4 = (CA + CB).reshape(nocc, nvirt, nocc, nvirt)
        Gamma4[occ, virt, occ, virt] += self.kappa * CAB4

        # (iii) -W_direct in A, coefficient -CA on W_direct[ia,jb] = Wd4[i,j,a,b]
        Cf4 = CA.reshape(nocc, nvirt, nocc, nvirt).transpose(0, 2, 1, 3)  # (i,j,a,b)
        Gamma4[occ, occ, virt, virt] -= Cf4
        # screening +4 sum V_oo Pinv V_vv
        T1 = 4.0 * np.einsum('ijab,abJ,JI->ijI', Cf4, self.Vvv, self.Pinv,
                             optimize=True)
        Gamma4[occ, occ, occ, virt] += T1.reshape(nocc, nocc, nocc, nvirt)
        T2 = 4.0 * np.einsum('ijab,ijI,IJ->abJ', Cf4, self.Voo, self.Pinv,
                             optimize=True)
        Gamma4[virt, virt, occ, virt] += T2.reshape(nvirt, nvirt, nocc, nvirt)
        SP = 4.0 * np.einsum('ijab,ijI,abJ->IJ', Cf4, self.Voo, self.Vvv,
                             optimize=True)
        XP = -self.Pinv @ (0.5 * (SP + SP.T)) @ self.Pinv
        self._chain_P(XP, gammaF, Gamma4)

        # (iv) -W_swap in B, coefficient -CB on W_swap[ia,jb] = Ws4[a,j,b,i]
        if not self.bse_tda:
            Cs4 = np.einsum('iajb->ajbi',
                            CB.reshape(nocc, nvirt, nocc, nvirt))  # (a,j,b,i)
            Gamma4[virt, occ, virt, occ] -= Cs4
            T3 = 8.0 * np.einsum('ajbi,biJ,JI->ajI', Cs4, self.Vvo, self.Pinv,
                                 optimize=True)
            Gamma4[virt, occ, occ, virt] += T3.reshape(nvirt, nocc, nocc, nvirt)
            SP2 = 4.0 * np.einsum('ajbi,ajI,biJ->IJ', Cs4, self.Vvo, self.Vvo,
                                  optimize=True)
            XP2 = -self.Pinv @ (0.5 * (SP2 + SP2.T)) @ self.Pinv
            self._chain_P(XP2, gammaF, Gamma4)

        return gammaF, Gamma4, t_grad, shift_weights

    def _qp_chain(self, c, gammaF, Gamma4, t_grad, extra=None):
        """Accumulate sum_p c_p d eps^QP_p / d(F, ERI, t) in ONE pass; return
        c_p d eps^QP_p / d delta_p per orbital.

        Everything downstream of the two per-state carriers is LINEAR in them:
        T_p (the Abar adjoint) enters through abar_AB_adjoint/abar_t_gradient
        and K_p (the coupling adjoint) through linear_expt_t_gradient. So the
        weights fold inside -- sum T and K over p first and run the (n_ov)^3
        maps once, instead of norb times as a loop over per-orbital partials
        does. Same numbers, one power of N cheaper.

        T is accumulated in the boson EIGENmode basis, where T_p = U Tnu_p U^T
        with U orthogonal, so only the accumulated matrix is rotated.

        extra: None, or (eps_bar, wt_bar, t_eig) a quasiparticle Hamiltonian's
        adjoints (`QBHamiltonian.backward`) on the pole positions' eps, on
        the couplings in the eigenmode basis and on Abar there, folded into
        the same pass.
        """
        nocc, nvirt, norb = self.nocc, self.nvirt, self.norb
        qp = self.qp
        qb = qp.qb
        U = qp.U
        nb = U.shape[1]
        Tnu = np.zeros((nb, nb))
        Knu = np.zeros((nb, nb))
        UtE = U.T @ qb.exp_t                          # (nu, I), for the couplings
        Vb = qp.Vbare
        shift_weights = np.zeros(norb)
        for p in range(norb):
            if abs(c[p]) < 1e-15:
                continue
            if p not in self.qp_roots:
                gammaF[p, p] += c[p]                  # unrelaxed HF eigenvalue
                continue
            rp, Rh, Rp = qp.eigvec_diag(p, self.qp_roots[p])   # (j,nu), (b,nu)
            gammaF[p, p] += c[p] * rp ** 2
            # delta_p enters the upfolded matrix beside eps_p
            shift_weights[p] = c[p] * rp ** 2
            gammaF[:nocc, :nocc] += c[p] * (Rh @ Rh.T)
            gammaF[nocc:, nocc:] += c[p] * (Rp @ Rp.T)
            Tnu += c[p] * (Rp.T @ Rp - Rh.T @ Rh)
            # d eps/dW^J_pq = 2 rp R_qJ, and W = sqrt(2) V e^t
            cf = c[p] * 2.0 * rp * np.sqrt(2.0)
            Gamma4[p, :nocc, :nocc, nocc:] += (cf * (Rh @ UtE)).reshape(
                nocc, nocc, nvirt)
            Gamma4[p, nocc:, :nocc, nocc:] += (cf * (Rp @ UtE)).reshape(
                nvirt, nocc, nvirt)
            if t_grad is not None:
                Knu += cf * (Vb[p, :nocc, :].T @ Rh + Vb[p, nocc:, :].T @ Rp)

        if self.qp_frozen_blend is not None:
            # the blended shifts move with the mean-field energies
            gammaF[np.diag_indices(norb)] += self.qp_frozen_blend.eps_adjoint(
                c, norb)
        if extra is not None:
            eps_bar, wt_bar, t_eig = extra
            gammaF[np.diag_indices(norb)] += eps_bar
            Tnu += t_eig
            wf = np.sqrt(2.0) * wt_bar.reshape(norb * norb, nb)
            Gamma4[:, :, :nocc, nocc:] += (wf @ UtE).reshape(
                norb, norb, nocc, nvirt)
            if t_grad is not None:
                Knu += Vb.reshape(norb * norb, -1).T @ wf
        T = U @ Tnu @ U.T
        XA, XB = qb.abar_AB_adjoint(T)
        chain_AB(XA, XB, nocc, norb, gammaF, Gamma4)
        if t_grad is not None:
            t_grad += qb.abar_t_gradient(T)
            t_grad += qb.linear_expt_t_gradient(Knu @ U.T)
        return shift_weights

    def _chain_P(self, XP, gammaF, Gamma4):
        """Chain an adjoint on P (= A+B or A at mean-field) into (F, ERI)."""
        if self.screening == 'rpa':
            chain_AB(XP, XP, self.nocc, self.norb, gammaF, Gamma4)
        else:
            chain_AB(XP, np.zeros_like(XP), self.nocc, self.norb, gammaF, Gamma4)


def frechet_funm_sym(M, f, df, D, eig=None):
    """Frechet derivative L_f(M; D) for symmetric M and direction D.

    Daleckii-Krein: L = V (Phi o (V^T D V)) V^T with
    Phi_ij = (f(w_i)-f(w_j))/(w_i-w_j), Phi_ii = df(w_i); near-degenerate
    pairs fall back to df at the midpoint (relative threshold).
    """
    w, V = eigh_sym(M) if eig is None else eig
    dw = w[:, None] - w[None, :]
    fw = f(w)
    num = fw[:, None] - fw[None, :]
    scale = np.maximum(np.abs(w[:, None]), np.abs(w[None, :])) + 1.0
    small = np.abs(dw) < 1e-12 * scale
    Phi = np.where(small, df(0.5 * (w[:, None] + w[None, :])),
                   num / np.where(small, 1.0, dw))
    Dm = V.T @ (0.5 * (D + D.T)) @ V
    return V @ (Phi * Dm) @ V.T
