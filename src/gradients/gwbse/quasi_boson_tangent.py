"""Forward tangent of the (F, ERI) partials of one BSE@G0W0 excitation energy on
the dense quasi-boson route: the target tangent the analytic Hessian
(`hessian_engine`) reads, with every quasiparticle on its own root (the
diagonal mode). On a Kohn-Sham reference each root also carries the static
shift delta_p = <p|Sigma_x - v_xc|p> beside eps_p; its weight dOmega/d delta_p
and that weight's tangent along a change of the shifts are returned with the
partials (`partials_with_shift`, `tangent_with_shift`).

The partials are written in the plasmon frame of the screening,

    L = (A - B)^1/2,   S = L (A + B) L = U Omega^2 U^T,

where the dressed couplings of the quasi-boson EOM are W^nu_pq = sqrt(2)
(pq|I) [L U Omega^-1/2]_I,nu (the RPA X + Y), so every boson sum is a matrix
function of S between two vectors u_pq = L (pq|.):

    Sigma_pp(w) = 2 sum_q u_pq^T g_q(S) u_pq,
    g_q(x) = 1 / (sqrt(x) (w - eps_q + s_q sqrt(x))),   s_q = +1 occupied, -1 virtual.

The root's partials are Hellmann-Feynman on its upfolded eigenvector, which in
this frame read Z (the root's pole strength) times d Sigma at fixed w; the
general-Fock partial between two orbitals q, r of one side is the
eigenvector's overlap of their satellite blocks, 2 u_pq^T phi_qr(S) u_pr with
phi_qr = 1 / (sqrt(x) (w - eps_q + s sqrt x) (w - eps_r + s sqrt x)). The
amplitudes t never appear, so no Z-vector equation either: the same gradient
as `BSEqbAdjoint.partials` with its amplitude multiplier
(`targets.solve_Z`), by another route, which is what makes it the base point
of the tangent.

Every matrix function here is a product of three closed-form atoms of y =
sqrt(x) (1/y, 1/(c + s y) and y itself), whose first and second divided
differences have closed forms with no difference quotient in them. The
Daleckii-Krein maps of first and second order therefore need no
near-degenerate fallback: a degenerate plasmon pair is exact.

The tangent of the BSE root's vectors is the sum over the other roots, all of
which the dense solve holds; a root degenerate with another is refused
(`BSE_HESSIAN_DEGENERATE_ROOT_TOL`), since its excitation energy has no second
derivative there, and a near-degenerate one is flagged
('hessian_near_degenerate_state').
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BSE_HESSIAN_DEGENERATE_ROOT_TOL,
                                         BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL)
from src.Base.utils.linear_algebra.matrix_functions import eigh_sym
from src.gradients.gwbse.targets import chain_AB


class HessianNearDegenerateState(RuntimeWarning):
    """The followed BSE root lies within BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL
    of another: its Hessian is exact but carries the inverse of their gap."""


# ---------------------------------------------------------------------------
# divided differences of products of closed-form atoms
# ---------------------------------------------------------------------------

def _atom(kind, y, c=0.0, s=1.0, order=2):
    """(f[a], f[a,b], f[a,b,c]) of one atom on the eigenvalues x = y^2.

    'inv': 1/y; 'pole': 1/(c + s y); 'sqrt': y. The second and third entries
    are the first and second divided differences in x, in closed form."""
    ya, yb = y[:, None], y[None, :]
    pab = ya + yb
    if kind == 'inv':
        f1 = 1.0 / y
        f2 = -1.0 / (ya * yb * pab)
        f3 = None
        if order >= 2:
            a, b, cc = y[:, None, None], y[None, :, None], y[None, None, :]
            f3 = (a + b + cc) / (a * b * cc * (a + b) * (a + cc) * (b + cc))
        return f1, f2, f3
    if kind == 'pole':
        d = c + s * y
        f1 = 1.0 / d
        f2 = -s / (d[:, None] * d[None, :] * pab)
        f3 = None
        if order >= 2:
            a, b, cc = y[:, None, None], y[None, :, None], y[None, None, :]
            da, db, dc = d[:, None, None], d[None, :, None], d[None, None, :]
            f3 = (s * (c + s * (a + b + cc))
                  / (da * db * dc * (a + b) * (a + cc) * (b + cc)))
        return f1, f2, f3
    if kind == 'sqrt':
        f1 = y.copy()
        f2 = 1.0 / pab
        f3 = None
        if order >= 2:
            a, b, cc = y[:, None, None], y[None, :, None], y[None, None, :]
            f3 = -1.0 / ((a + b) * (a + cc) * (b + cc))
        return f1, f2, f3
    raise ValueError(kind)


def _leibniz(u, v, order):
    """Divided differences of the product of two functions (Leibniz rule)."""
    u1, u2, u3 = u
    v1, v2, v3 = v
    p1 = u1 * v1
    p2 = u2 * v1[None, :] + u1[:, None] * v2
    p3 = None
    if order >= 2:
        p3 = (u1[:, None, None] * v3 + u2[:, :, None] * v2[None, :, :]
              + u3 * v1[None, None, :])
    return p1, p2, p3


def divided_differences(atoms, y, order=2):
    """(f, f[a,b], f[a,b,c]) of the product of `atoms`, each (kind, c, s)."""
    out = None
    for kind, c, s in atoms:
        a = _atom(kind, y, c, s, order)
        out = a if out is None else _leibniz(out, a, order)
    return out


def pole_atoms(c, s, power=1):
    """1/y times power factors 1/(c + s y): g (power 1) and its c-derivatives."""
    return [('inv', 0.0, 1.0)] + [('pole', c, s)] * power


def frechet2_rank_one(f3, ut, D):
    """Second-order Daleckii-Krein term for E = u u^T in the eigenbasis:
    T_ij = sum_k f[i,k,j] (u_i u_k D_kj + D_ik u_k u_j)."""
    left = np.einsum('ikj,k,kj->ij', f3, ut, D, optimize=True)
    right = np.einsum('ikj,ik,k->ij', f3, D, ut, optimize=True)
    return ut[:, None] * left + right * ut[None, :]


def frechet2(f3, E, D):
    """Second-order Daleckii-Krein term in the eigenbasis:
    T_ij = sum_k f[i,k,j] (E_ik D_kj + D_ik E_kj)."""
    return (np.einsum('ikj,ik,kj->ij', f3, E, D, optimize=True)
            + np.einsum('ikj,ik,kj->ij', f3, D, E, optimize=True))


class SymmetricFrame:
    """A symmetric positive matrix with its eigenbasis, for matrix functions
    of products of atoms and their first- and second-order Frechet maps."""

    def __init__(self, M):
        lam, V = eigh_sym(0.5 * (M + M.T))
        if not np.all(lam > 0.0):
            raise FloatingPointError(f'matrix function of a matrix that is not '
                                     f'positive: smallest eigenvalue '
                                     f'{lam.min():.3e}')
        self.lam, self.V, self.y = lam, V, np.sqrt(lam)

    def to(self, X):
        return self.V.T @ X @ self.V

    def back(self, X):
        return self.V @ X @ self.V.T

    def dd(self, atoms, order=2):
        return divided_differences(atoms, self.y, order)


# ---------------------------------------------------------------------------
# the partials of Omega_n and their tangent
# ---------------------------------------------------------------------------

class _Direction:
    """The tangent's inputs as `_run` holds them: the Fock diagonal's and the
    integrals' changes, the shifts', and the plasmon frame's (dL, the
    couplings' dV, the screening's Dt in S's eigenbasis)."""

    def __init__(self, **parts):
        self.__dict__.update(parts)


class OmegaTangent:
    """The (F, ERI) partials of Omega_n of one `BSEqbAdjoint` solve, in the
    plasmon frame, and their forward tangent along (dF, dERI).

    b: the solve (diagonal quasiparticle mode); n: the root; eri: the full
    (pq|rs) the solve read, exact or fitted."""

    def __init__(self, b, n, eri):
        if b.qp_coupling is not None:
            raise NotImplementedError(
                'OmegaTangent: the quasiparticle Hamiltonian (A_sw / full) has '
                'no Hessian on this route yet; the diagonal mode only')
        if getattr(b, 'qp_frozen_blend', None) is not None:
            raise NotImplementedError(
                'OmegaTangent: frozen orbitals near-degenerate in the mean '
                'field carry blended shifts (qp_frozen_blend), whose second '
                'derivative this route does not take yet')
        if not isinstance(eri, np.ndarray):
            raise NotImplementedError('OmegaTangent: needs the full (pq|rs)')
        self.b, self.n = b, n
        self.nocc, self.norb = b.nocc, b.norb
        self.nvirt = self.norb - self.nocc
        self.eps = np.asarray(b.eps, float)
        self.eri = eri
        self.rpa = b.screening == 'rpa'
        self.roots = dict(b.qp_roots)
        self._check_root()
        qb = b.qp.qb
        self.A, self.B = qb.A, qb.B
        self.P = self.A + self.B
        self.M = self.A - self.B
        self.Lf = SymmetricFrame(self.M)
        self.L = self.Lf.back(np.diag(self.Lf.y))
        self.Sf = SymmetricFrame(self.L @ self.P @ self.L)
        self.Pinv = np.linalg.inv(self.P)
        self._bse_frame()

    # -- the followed BSE root --------------------------------------------
    def _check_root(self):
        om = np.asarray(self.b.Omega, float)
        others = np.delete(om, self.n)
        gap = float(np.min(np.abs(others - om[self.n]))) if others.size \
            else np.inf
        self.root_gap = gap
        if gap < BSE_HESSIAN_DEGENERATE_ROOT_TOL:
            raise ValueError(
                f'BSE root {self.n} lies {gap:.3e} Ha from another root: a '
                f'degenerate excitation energy has no second derivative (it is '
                f'a cusp where a displacement splits the pair), so no Hessian '
                f'is defined for it alone')
        if gap < BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL:
            flag('hessian_near_degenerate_state',
                 f'BSE root {self.n} lies {gap:.3e} Ha from another root: its '
                 f'Hessian carries the inverse of that gap',
                 HessianNearDegenerateState, stacklevel=3)

    def _bse_frame(self):
        """The BSE matrices and the root's vectors in the symmetric form:
        Q = (A - B)^1/2, Q (A + B) Q z = Omega^2 z, X + Y = Q z Omega^-1/2,
        X - Y = Q^-1 z Omega^1/2 (TDA: X = z of A)."""
        b, n = self.b, self.n
        self.Abse = b.A_bse
        self.Bbse = None if b.bse_tda else b.B_bse
        if b.bse_tda:
            om, Z = np.linalg.eigh(0.5 * (self.Abse + self.Abse.T))
            self.bse = {'om': om, 'Z': Z}
            x = Z[:, n]
            self.CA, self.CB = np.outer(x, x), None
            return
        self.Qf = SymmetricFrame(self.Abse - self.Bbse)
        Q = self.Qf.back(np.diag(self.Qf.y))
        Qinv = self.Qf.back(np.diag(1.0 / self.Qf.y))
        T = Q @ (self.Abse + self.Bbse) @ Q
        om2, Z = np.linalg.eigh(0.5 * (T + T.T))
        om = np.sqrt(om2)
        self.bse = {'om': om, 'om2': om2, 'Z': Z, 'Q': Q, 'Qinv': Qinv}
        z = Z[:, n]
        xp = Q @ z / np.sqrt(om[n])
        xm = Qinv @ z * np.sqrt(om[n])
        self.bse.update(xp=xp, xm=xm)
        self.CA = 0.5 * (np.outer(xp, xp) + np.outer(xm, xm))
        self.CB = 0.5 * (np.outer(xp, xp) - np.outer(xm, xm))

    def _bse_tangent(self, dA, dB):
        """(dCA, dCB) of the root along (dA_bse, dB_bse)."""
        n, f = self.n, self.bse
        Z = f['Z']
        if self.b.bse_tda:
            om = f['om']
            x = Z[:, n]
            h = Z.T @ dA @ x
            den = om[n] - om
            den[n] = 1.0
            coef = h / den
            coef[n] = 0.0
            dx = Z @ coef
            return np.outer(dx, x) + np.outer(x, dx), None
        om, om2, Q, Qinv = f['om'], f['om2'], f['Q'], f['Qinv']
        Apb = self.Abse + self.Bbse
        dAmb, dApb = dA - dB, dA + dB
        dQ = self.Qf.back(self.Qf.dd([('sqrt', 0.0, 1.0)], order=1)[1]
                          * self.Qf.to(dAmb))
        dT = dQ @ Apb @ Q + Q @ dApb @ Q + Q @ Apb @ dQ
        dT = 0.5 * (dT + dT.T)
        z = Z[:, n]
        h = Z.T @ dT @ z
        dom2 = h[n]
        den = om2[n] - om2
        den[n] = 1.0
        coef = h / den
        coef[n] = 0.0
        dz = Z @ coef
        dom = 0.5 * dom2 / om[n]
        dQinv = -Qinv @ dQ @ Qinv
        r = np.sqrt(om[n])
        xp, xm = f['xp'], f['xm']
        dxp = (dQ @ z + Q @ dz) / r - 0.5 * xp * dom / om[n]
        dxm = (dQinv @ z + Qinv @ dz) * r + 0.5 * xm * dom / om[n]
        dpp = np.outer(dxp, xp) + np.outer(xp, dxp)
        dmm = np.outer(dxm, xm) + np.outer(xm, dxm)
        return 0.5 * (dpp + dmm), 0.5 * (dpp - dmm)

    # -- the quasiparticle energies the BSE reads (hooks) --------------------
    def _one_body(self, roots, dw, direction):
        """Prepare the BSE's one-body block at this solve; direction: the
        tangent's inputs (`_Direction`), or False for the partials alone.
        Every root on its own diagonal: nothing to prepare."""

    def _one_body_tangent(self, deps, dw, roots):
        """The tangent of the BSE's one-body block, (nov, nov): each root's
        own tangent on the diagonal, the mean field's off the set."""
        o = self.nocc
        deqp = deps.copy()
        for p in roots:
            deqp[p] = dw[p]
        ddqp = (deqp[None, o:] - deqp[:o, None]).ravel()
        return np.diag(ddqp)

    def _orbital_weights(self, CA, dCA):
        """(c, dc): Omega's weight on each orbital's quasiparticle energy,
        and its tangent (None without one)."""
        return (self._qp_weights(CA),
                None if dCA is None else self._qp_weights(dCA))

    def _more_adjoints(self, acc, dacc, shift_w, dshift_w):
        """Add the adjoints the one-body block leaves beyond the roots into
        acc = (gammaF, Gamma4, St, Lbar) and their tangents into dacc (None
        without a direction); return the static shift's weights and their
        tangent. Every root on its own diagonal: none."""
        return shift_w, dshift_w

    # -- pieces shared by value and tangent --------------------------------
    def _side(self, q):
        return 1.0 if q < self.nocc else -1.0

    def _qp_weights(self, CA):
        """c_p = dOmega / d eps^QP_p from the root's A-block density."""
        o, v = self.nocc, self.nvirt
        dCA = np.einsum('II->I', CA).reshape(o, v)
        c = np.zeros(self.norb)
        c[o:] = dCA.sum(axis=0)
        c[:o] = -dCA.sum(axis=1)
        return c

    def _bse_kernel_partials(self, CA, CB, gammaF, Gamma4, Pbar,
                             Voo, Vvv, Vvo, Pinv, kappa):
        """Accumulate the kernel's (ERI, P^-1) partials; return P^-1's adjoint
        added to Pbar (the same arithmetic as `BSEqbAdjoint.partials`)."""
        o, v, norb = self.nocc, self.nvirt, self.norb
        occ, virt = slice(0, o), slice(o, norb)
        CA4 = CA.reshape(o, v, o, v)
        Gamma4[occ, virt, occ, virt] += kappa * CA4
        Cf4 = CA4.transpose(0, 2, 1, 3)
        Gamma4[occ, occ, virt, virt] -= Cf4
        Gamma4[occ, occ, occ, virt] += (4.0 * np.einsum(
            'ijab,abJ,JI->ijI', Cf4, Vvv, Pinv, optimize=True)).reshape(
                o, o, o, v)
        Gamma4[virt, virt, occ, virt] += (4.0 * np.einsum(
            'ijab,ijI,IJ->abJ', Cf4, Voo, Pinv, optimize=True)).reshape(
                v, v, o, v)
        SP = 4.0 * np.einsum('ijab,ijI,abJ->IJ', Cf4, Voo, Vvv, optimize=True)
        Pbar += 0.5 * (SP + SP.T)
        if CB is None:
            return
        CB4 = CB.reshape(o, v, o, v)
        Gamma4[occ, virt, occ, virt] += kappa * CB4
        Cs4 = np.einsum('iajb->ajbi', CB4)
        Gamma4[virt, occ, virt, occ] -= Cs4
        Gamma4[virt, occ, occ, virt] += (8.0 * np.einsum(
            'ajbi,biJ,JI->ajI', Cs4, Vvo, Pinv, optimize=True)).reshape(
                v, o, o, v)
        SP2 = 4.0 * np.einsum('ajbi,ajI,biJ->IJ', Cs4, Vvo, Vvo,
                              optimize=True)
        Pbar += 0.5 * (SP2 + SP2.T)

    def _bse_kernel_factor_tangent(self, CA, CB, dGamma4, dPbar, base, tang):
        """The kernel partials' tangent from their moving factors (V, P^-1)
        at a fixed root density."""
        o, v, norb = self.nocc, self.nvirt, self.norb
        occ, virt = slice(0, o), slice(o, norb)
        Voo, Vvv, Vvo, Pinv = base
        dVoo, dVvv, dVvo, dPinv = tang
        Cf4 = CA.reshape(o, v, o, v).transpose(0, 2, 1, 3)
        dGamma4[occ, occ, occ, virt] += (4.0 * (
            np.einsum('ijab,abJ,JI->ijI', Cf4, dVvv, Pinv, optimize=True)
            + np.einsum('ijab,abJ,JI->ijI', Cf4, Vvv, dPinv, optimize=True))
        ).reshape(o, o, o, v)
        dGamma4[virt, virt, occ, virt] += (4.0 * (
            np.einsum('ijab,ijI,IJ->abJ', Cf4, dVoo, Pinv, optimize=True)
            + np.einsum('ijab,ijI,IJ->abJ', Cf4, Voo, dPinv, optimize=True))
        ).reshape(v, v, o, v)
        dSP = 4.0 * (np.einsum('ijab,ijI,abJ->IJ', Cf4, dVoo, Vvv,
                               optimize=True)
                     + np.einsum('ijab,ijI,abJ->IJ', Cf4, Voo, dVvv,
                                 optimize=True))
        dPbar += 0.5 * (dSP + dSP.T)
        if CB is None:
            return
        Cs4 = np.einsum('iajb->ajbi', CB.reshape(o, v, o, v))
        dGamma4[virt, occ, occ, virt] += (8.0 * (
            np.einsum('ajbi,biJ,JI->ajI', Cs4, dVvo, Pinv, optimize=True)
            + np.einsum('ajbi,biJ,JI->ajI', Cs4, Vvo, dPinv, optimize=True))
        ).reshape(v, o, o, v)
        X = 4.0 * np.einsum('ajbi,ajI,biJ->IJ', Cs4, dVvo, Vvo, optimize=True)
        dSP2 = X + X.T
        dPbar += 0.5 * (dSP2 + dSP2.T)

    def _blocks(self, eri):
        o, norb = self.nocc, self.norb
        occ, virt = slice(0, o), slice(o, norb)
        V = eri[:, :, occ, virt].reshape(norb, norb, o * self.nvirt)
        return V, V[occ, occ], V[virt, virt], V[virt, occ]

    def _chain_screening(self, Pbar_total, Mbar, gammaF, Gamma4):
        """(A, B) adjoints of P = A + B and M = A - B into (F, ERI)."""
        XA = Pbar_total + Mbar
        XB = Pbar_total - Mbar if self.rpa else np.zeros_like(XA)
        chain_AB(XA, XB, self.nocc, self.norb, gammaF, Gamma4)

    # -- value: the partials -----------------------------------------------
    def partials(self):
        """(gammaF, Gamma4) of Omega_n: dOmega = sum gammaF dF + Gamma4 dERI."""
        return self._run(None, None)[:2]

    def partials_with_shift(self):
        """(gammaF, Gamma4, w): the partials and w_p = dOmega / d delta_p,
        the weight of each orbital's static shift (zero off the solved set,
        whose orbitals keep their mean-field eigenvalue)."""
        out = self._run(None, None)
        return out[0], out[1], out[4]

    def tangent(self, dF, deri):
        """(d gammaF, d Gamma4) along a change (dF, dERI) of the MO Fock
        matrix and integrals. dF must be diagonal (canonical orbital
        tangents): the partials are taken at a diagonal Fock matrix."""
        return self._run(self._diagonal(dF), deri)[2:4]

    def tangent_with_shift(self, dF, deri, ddelta):
        """(d gammaF, d Gamma4, d w) along (dF, dERI) and a change ddelta of
        the static shifts (per orbital, or the MO matrix of Sigma_x - v_xc,
        whose diagonal they are); dF diagonal as in `tangent`."""
        ddelta = np.asarray(ddelta, float)
        if ddelta.ndim == 2:
            ddelta = np.diag(ddelta).copy()
        out = self._run(self._diagonal(dF), deri, ddelta)
        return out[2], out[3], out[5]

    @staticmethod
    def _diagonal(dF):
        """diag(dF), refusing a Fock tangent with off-diagonal elements."""
        off = dF - np.diag(np.diag(dF))
        scale = max(1.0, float(np.abs(dF).max()))
        if np.abs(off).max() > 1e-10 * scale:
            raise ValueError(
                f'OmegaTangent.tangent: the Fock tangent has off-diagonal '
                f'elements up to {np.abs(off).max():.3e}; the quasiparticle '
                f'roots are defined on canonical orbitals, so the orbital '
                f'tangents must be canonical (MOTangents.canonical)')
        return np.diag(dF).copy()

    def _run(self, deps, deri, ddelta=None):
        """(gammaF, Gamma4, d gammaF, d Gamma4, w, d w); the tangents are None
        without a direction. ddelta: the shifts' change, None for none."""
        b = self.b
        o, v, norb = self.nocc, self.nvirt, self.norb
        nov = o * v
        want = deps is not None
        eps, eri = self.eps, self.eri
        kappa = b.kappa
        V, Voo, Vvv, Vvo = self._blocks(eri)
        L, P, Pinv = self.L, self.P, self.Pinv
        Sf, Lf = self.Sf, self.Lf

        gammaF = np.zeros((norb, norb))
        Gamma4 = np.zeros((norb,) * 4)
        Pbar = np.zeros((nov, nov))          # adjoint on P^-1
        if want:
            dgammaF = np.zeros((norb, norb))
            dGamma4 = np.zeros((norb,) * 4)
            dPbar = np.zeros((nov, nov))
            dV, dVoo, dVvv, dVvo = self._blocks(deri)
            dK = deri[:o, o:, :o, o:].reshape(nov, nov)
            dDelta = (deps[None, o:] - deps[:o, None]).ravel()
            dA = np.diag(dDelta) + 2.0 * dK
            dB = 2.0 * dK if self.rpa else np.zeros_like(dK)
            dP, dM = dA + dB, dA - dB
            dL = Lf.back(Lf.dd([('sqrt', 0.0, 1.0)], order=1)[1] * Lf.to(dM))
            dS = dL @ P @ L + L @ dP @ L + L @ P @ dL
            Dt = Sf.to(0.5 * (dS + dS.T))
            dPinv = -Pinv @ dP @ Pinv

        # quasiparticle roots: Z and the tangent of each root
        roots = sorted(self.roots)
        Zp, dw = {}, {}
        for p in roots:
            w = self.roots[p]
            sig_c = 0.0
            dsig = 0.0
            for q in range(norb):
                s = self._side(q)
                c = w - eps[q]
                ut = Sf.V.T @ (L @ V[p, q])
                g1, g2, _ = Sf.dd(pole_atoms(c, s), order=1)
                gc1 = -Sf.dd(pole_atoms(c, s, 2), order=1)[0]
                sig_c += 2.0 * ut @ (gc1 * ut)
                if want:
                    dut = Sf.V.T @ (dL @ V[p, q] + L @ dV[p, q])
                    dsig += (4.0 * ut @ (g1 * dut)
                             + 2.0 * ut @ ((g2 * Dt) @ ut)
                             - 2.0 * ut @ (gc1 * ut) * deps[q])
            Zp[p] = 1.0 / (1.0 - sig_c)
            if want:
                force = deps[p] if ddelta is None else deps[p] + ddelta[p]
                dw[p] = Zp[p] * (force + dsig)

        # the quasiparticle energies the BSE reads, and their tangent
        self._one_body(roots, dw, want and _Direction(
            deps=deps, deri=deri, ddelta=ddelta, dL=dL, dV=dV, Dt=Dt))

        # BSE root and its weights
        CA, CB = self.CA, self.CB
        dCA = None
        if want:
            one_body = self._one_body_tangent(deps, dw, roots)
            dSd = 4.0 * (np.einsum('ijI,IJ,abJ->ijab', dVoo, Pinv, Vvv,
                                   optimize=True)
                         + np.einsum('ijI,IJ,abJ->ijab', Voo, dPinv, Vvv,
                                     optimize=True)
                         + np.einsum('ijI,IJ,abJ->ijab', Voo, Pinv, dVvv,
                                     optimize=True))
            dWd = (deri[:o, :o, o:, o:] - dSd).transpose(0, 2, 1, 3).reshape(
                nov, nov)
            dAbse = one_body + kappa * dK - dWd
            dBbse = None
            if not b.bse_tda:
                dSs = 4.0 * (np.einsum('ajI,IJ,biJ->ajbi', dVvo, Pinv, Vvo,
                                       optimize=True)
                             + np.einsum('ajI,IJ,biJ->ajbi', Vvo, dPinv, Vvo,
                                         optimize=True)
                             + np.einsum('ajI,IJ,biJ->ajbi', Vvo, Pinv, dVvo,
                                         optimize=True))
                dWs = np.einsum('ajbi->iajb', deri[o:, :o, o:, :o] - dSs
                                ).reshape(nov, nov)
                dBbse = kappa * dK - dWs
            dCA, dCB = self._bse_tangent(dAbse, dBbse)
        c, dc = self._orbital_weights(CA, dCA)

        # mean-field and frozen orbitals: the weight on eps_p alone
        for p in range(norb):
            if p not in self.roots:
                gammaF[p, p] += c[p]
                if want:
                    dgammaF[p, p] += dc[p]

        # the kernel's partials
        self._bse_kernel_partials(CA, CB, gammaF, Gamma4, Pbar, Voo, Vvv, Vvo,
                                  Pinv, kappa)
        if want:
            # product rule: the density's tangent, then each factor's
            self._bse_kernel_partials(dCA, dCB, dgammaF, dGamma4, dPbar, Voo,
                                      Vvv, Vvo, Pinv, kappa)
            self._bse_kernel_factor_tangent(CA, CB, dGamma4, dPbar,
                                            (Voo, Vvv, Vvo, Pinv),
                                            (dVoo, dVvv, dVvo, dPinv))

        # quasiparticle chain in the plasmon frame
        St = np.zeros((nov, nov))            # adjoint on S, eigenbasis
        Lbar = np.zeros((nov, nov))
        if want:
            dSt = np.zeros((nov, nov))
            dLbar = np.zeros((nov, nov))
            dshift_w = np.zeros(norb)
        for p in roots:
            w = self.roots[p]
            a = c[p] * Zp[p]
            gammaF[p, p] += a
            if want:
                # dZ = Z^2 dSigma'
                dsigc = 0.0
                cache = []
                for q in range(norb):
                    s = self._side(q)
                    cq = w - eps[q]
                    dcq = dw[p] - deps[q]
                    ut = Sf.V.T @ (L @ V[p, q])
                    dut = Sf.V.T @ (dL @ V[p, q] + L @ dV[p, q])
                    gc1, gc2, _ = Sf.dd(pole_atoms(cq, s, 2), order=1)
                    gcc1 = 2.0 * Sf.dd(pole_atoms(cq, s, 3), order=1)[0]
                    dsigc += 2.0 * (-2.0 * ut @ (gc1 * dut)
                                    - ut @ ((gc2 * Dt) @ ut)
                                    + ut @ (gcc1 * ut) * dcq)
                    cache.append((ut, dut, dcq))
                dZ = Zp[p] ** 2 * dsigc
                da = dc[p] * Zp[p] + c[p] * dZ
                dshift_w[p] = da
                dgammaF[p, p] += da
            uts = []
            for q in range(norb):
                s = self._side(q)
                cq = w - eps[q]
                ut = Sf.V.T @ (L @ V[p, q])
                g1, g2, g3 = Sf.dd(pole_atoms(cq, s), order=2 if want else 1)
                gu = Sf.V @ (g1 * ut)                       # g(S) u
                # adjoint on the couplings (pq|ia)
                Gamma4[p, q, :o, o:] += (4.0 * a * (L @ gu)).reshape(o, v)
                St += 2.0 * a * g2 * np.outer(ut, ut)
                Lbar += 4.0 * a * np.outer(gu, V[p, q])
                uts.append(ut)
                if want:
                    _, dut, dcq = cache[q]
                    gc1, gc2, _ = Sf.dd(pole_atoms(cq, s, 2), order=1)
                    gc1, gc2 = -gc1, -gc2
                    dgu_t = (g2 * Dt) @ ut + gc1 * ut * dcq + g1 * dut
                    dgu = Sf.V @ dgu_t
                    dGamma4[p, q, :o, o:] += (
                        4.0 * da * (L @ gu)
                        + 4.0 * a * (dL @ gu + L @ dgu)).reshape(o, v)
                    E = np.outer(ut, ut)
                    dE = np.outer(dut, ut) + np.outer(ut, dut)
                    dSt += (2.0 * da * g2 * E
                            + 2.0 * a * (g2 * dE
                                         + frechet2_rank_one(g3, ut, Dt)
                                         + gc2 * E * dcq))
                    dLbar += (4.0 * da * np.outer(gu, V[p, q])
                              + 4.0 * a * (np.outer(dgu, V[p, q])
                                           + np.outer(gu, dV[p, q])))
            # general-Fock partials between two orbitals of one side
            for side in (range(o), range(o, norb)):
                side = list(side)
                s = self._side(side[0])
                for q in side:
                    for r in side:
                        if r < q:
                            continue
                        cq, cr = w - eps[q], w - eps[r]
                        atoms = [('inv', 0.0, 1.0), ('pole', cq, s),
                                 ('pole', cr, s)]
                        f1, f2, _ = Sf.dd(atoms, order=1)
                        val = 2.0 * a * uts[q] @ (f1 * uts[r])
                        if q == r:
                            # the diagonal's own Fock weight: dSigma/deps_q
                            gammaF[q, q] += val
                        else:
                            gammaF[q, r] += val
                            gammaF[r, q] += val
                        if want:
                            utq, dutq, dcq = cache[q]
                            utr, dutr, dcr = cache[r]
                            fq = -Sf.dd(atoms + [('pole', cq, s)],
                                        order=1)[0]
                            fr = -Sf.dd(atoms + [('pole', cr, s)],
                                        order=1)[0]
                            dval = 2.0 * (
                                da * utq @ (f1 * utr)
                                + a * (dutq @ (f1 * utr) + utq @ (f1 * dutr)
                                       + utq @ ((f2 * Dt) @ utr)
                                       + utq @ ((fq * dcq + fr * dcr)
                                                * utr)))
                            if q == r:
                                dgammaF[q, q] += dval
                            else:
                                dgammaF[q, r] += dval
                                dgammaF[r, q] += dval

        # the static shift sits beside eps_p in each root's own equation
        shift_w = np.zeros(norb)
        for p in roots:
            shift_w[p] = c[p] * Zp[p]
        if want:
            shift_w, dshift_w = self._more_adjoints(
                (gammaF, Gamma4, St, Lbar), (dgammaF, dGamma4, dSt, dLbar),
                shift_w, dshift_w)
        else:
            shift_w, _ = self._more_adjoints((gammaF, Gamma4, St, Lbar), None,
                                             shift_w, None)

        # S = L P L and L = M^1/2 into (P, M)
        Sbar = Sf.back(St)
        Lbar = Lbar + Sbar @ L @ P + P @ L @ Sbar
        Lsym = 0.5 * (Lbar + Lbar.T)
        h2 = Lf.dd([('sqrt', 0.0, 1.0)], order=2 if want else 1)
        Mbar = Lf.back(h2[1] * Lf.to(Lsym))
        PbarS = L @ Sbar @ L
        Ptot = PbarS - Pinv @ Pbar @ Pinv
        self._chain_screening(Ptot, Mbar, gammaF, Gamma4)
        if not want:
            return gammaF, Gamma4, None, None, shift_w, None

        # every term of St is a Daleckii-Krein map of S, whose full tangent
        # (second-order map included) is written in S's own eigenbasis
        dSbar = Sf.back(dSt)
        dLbar = (dLbar + dSbar @ L @ P + Sbar @ dL @ P + Sbar @ L @ dP
                 + dP @ L @ Sbar + P @ dL @ Sbar + P @ L @ dSbar)
        dLsym = 0.5 * (dLbar + dLbar.T)
        dMbar = Lf.back(h2[1] * Lf.to(dLsym)
                        + frechet2(h2[2], Lf.to(Lsym), Lf.to(dM)))
        dPbarS = dL @ Sbar @ L + L @ dSbar @ L + L @ Sbar @ dL
        dPtot = dPbarS - (dPinv @ Pbar @ Pinv + Pinv @ dPbar @ Pinv
                          + Pinv @ Pbar @ dPinv)
        self._chain_screening(dPtot, dMbar, dgammaF, dGamma4)
        return gammaF, Gamma4, dgammaF, dGamma4, shift_w, dshift_w
