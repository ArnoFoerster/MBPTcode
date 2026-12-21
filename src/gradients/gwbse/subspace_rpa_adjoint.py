"""Reverse mode of the grid-subspace RPA bosons: the derivative of a quantity
that reads the boson energies Omega and coupling factors rho on (eps, B, the
orbitals and the grid), and on to the nuclei.

The forward is `LinearResponse.space_time_subspace` (RPA screening): the
space-time vectors u_P(ia) = Xo_Pi Xv_Pa on the grid points of
`subspace_points`, Xo = phi_i(r_P) e^{eo tau}, Xv = phi_a(r_P) e^{-ev tau} with
tau = tau_k / (ev_LUMO - eo_HOMO), the metric S = (Xo Xo^T) o (Xv Xv^T), its
orthonormal basis V = Q s^-1/2 on the kept eigenvectors, the projected blocks
a = V^T A_u V, b = V^T B_u V of

    A_u = Delta_u + 2 R^T R,   B_u = 2 R^T R,   R_KP = sum_ia B^K_ia u_P(ia),

and their RPA bosons. Here the RPA of (a, b) is solved in the quasi-boson form
(`quasi_boson_rpa.RPA`: Omega and U the eigenpairs of Abar, t the amplitudes),
so that W^S_pq = sqrt(2) sum_K B^K_pq rho^S_K with

    rho = (R V) e^t U,

which is R (xi + eta) of `subspace_solution` up to the sign of each column
(every consumer reads a boson's couplings in pairs).

FROZEN SELECTION. Which grid points carry vectors (the sketch pivots), which
of their rows the pivoted Cholesky keeps, and how many eigenvectors of the
kept metric span the subspace are discrete choices. They are decided once, at
the reference geometry (`freeze_subspace`), and held: at every other geometry
the same points of the same covariant grid (each atom's shells translated
with it and turned with its local frame) carry the vectors, the same rows are
kept, and the subspace is the span of that many leading eigenvectors of the
kept metric. The grid itself is frozen the way every ISDF chain's is
(`isdf_jk.FrozenFrames`): each atom's shells sit on the reference's atomic
frames F0_i turned by the body frame Q of the whole molecule, F_i = F0_i Q
(`body_frame.BodyFrame`: Kabsch, or the axial frame of a nearly linear
reference, where the covariant frames are degenerate), so the points turn
with a rigid motion and at the reference they are the covariant grid's, bit
for bit. A walk freezes them at its start and refreezes with its other
discrete choices. (A `points_file` of `subspace_points` is not this: it holds
the vectors' values and is refused at another geometry.) At the reference the
frozen forward is `subspace_solution`'s subspace.

Reverse, from (rho-bar, Omega-bar):

  bosons   Omega and the couplings are those of the quasi-boson RPA of
           (a, b): the dense chain's maps (`RPAAdjoint`, `solve_Z`) on the
           projected problem, with the eigenvector response T_mn =
           (C_mn - C_nm) / (2 (Omega_n - Omega_m)), C = rho^T rho-bar, as in
           `steom_adjoint`; out come the adjoints on a, b and on R V;
  basis    a, b and rho read V only through V V^T, the pseudo-inverse of the
           kept metric on its leading eigenvectors; its adjoint goes to S by
           the divided differences of 1/s (kept) and 0 (dropped),
           -1/(s_i s_j) between kept eigenvalues, so a degenerate kept pair
           needs nothing special;
  blocks   Delta_u, S and R to (Xo, Xv, eps, B), N^4;
  times    the space-time factors to (Xo, Xv) on the points and eps, the
           gap in tau included;
  grid     Xv, Xo on the points are X_ao C: the orbital-rotation gradient
           X^T X-bar and the collocation adjoint with the points moving
           with their atoms and turned by the body frame
           (`isdf_derivatives.collocation_adjoint`, with_frames False).

COMPLETE SPAN. Where the frozen subspace is the whole particle-hole space
(dim = nocc nvir) the bosons are the dense RPA's and depend on neither the
grid values nor the times: their adjoint is zero there, and set so, since the
kept metric's conditioning (its condition number squares that of the vectors)
would otherwise leave round-off of that size in it.

No (ov, ov) array is formed; the largest objects are the (M, M) blocks of the
forward, M the kept rows, and one (M, nocc, nvir) contraction of the Hartree
rows' adjoint.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.factorization.isdf_jk import FrozenFrames
from src.Base.factorization.separable_ri import ao_values, resolve_grid
from src.Base.factorization.subspace_points import (grid_points, independent_vectors,
                                                    sketch_pivots, space_time_orbitals)
from src.gradients.gwbse.quasi_boson_adjoint import RPAAdjoint
from src.gradients.gwbse.targets import solve_Z
from src.gradients.isdf_adjoint_pieces import point_layout
from src.gradients.isdf_derivatives import collocation_adjoint
from src.SingleReference.LinearResponse.space_time_subspace import (hartree_rows,
                                                                    subspace_casida_matrices)

#: boson energies closer than this (Ha) count as degenerate in the
#: eigenvector response (`eigenvector_response`)
DEGENERATE_BOSONS = 1e-10


@dataclass(frozen=True)
class FrozenSubspace:
    """The discrete choices of a grid subspace (module docstring): sel, the
    grid points that carry vectors (None: every point); keep, the kept rows
    of the stacked (tau, point) vectors; dim, the number of leading
    eigenvectors of the kept metric; record, the counts; frames, the
    reference's `isdf_jk.FrozenFrames` the grid is placed on."""
    sel: object
    keep: np.ndarray
    dim: int
    record: dict
    frames: FrozenFrames


def freeze_subspace(mol, mo_coeff, mo_energy, nocc, isdf):
    """`FrozenSubspace` of the vectors `subspace_points.draw_vectors` draws at
    this geometry (the same steps, their choices kept), on the frames frozen
    here."""
    settings = isdf.subspace
    e = np.asarray(mo_energy, float)
    eo, ev = e[:nocc], e[nocc:]
    frames = FrozenFrames(mol)
    coords = grid_points(mol, isdf, frames=frames.at(mol.atom_coords()))
    x = ao_values(mol, coords) @ mo_coeff
    xo, xv = x[:, :nocc], x[:, nocc:]
    taus = np.asarray(settings.taus) / (ev[0] - eo[-1])
    count = (len(coords) if settings.ratio is None
             else max(1, int(round(settings.ratio * len(e) / len(taus)))))
    sel = None
    if count < len(coords):
        sel = sketch_pivots(xo, xv, eo, ev, count)
        xo, xv = xo[sel], xv[sel]
    xo, xv = space_time_orbitals(xo, xv, eo, ev, taus)
    keep, basis = independent_vectors(xo, xv, settings)
    return FrozenSubspace(sel, keep, int(basis.shape[1]),
                          dict(grid_points=len(coords), points=min(count, len(coords)),
                               vectors=xo.shape[0], kept=len(keep), dim=int(basis.shape[1])),
                          frames)


def eigenvector_response(C, omega, omega_bar):
    """T (n_S, n_S): the adjoint of the bosons' matrix in its eigenbasis U,
    U^T Abar-bar U, from C = U-coupling^T coupling-bar (C_mn = the adjoint on
    boson n's couplings contracted with boson m's) and omega_bar: omega_bar on
    the diagonal and T_mn = (C_mn - C_nm) / (2 (omega_n - omega_m)) off it,
    zero within a group closer than DEGENERATE_BOSONS, where a quantity of the
    bosons that is symmetric under rotations of the group leaves C symmetric."""
    dO = omega[None, :] - omega[:, None]
    safe = np.abs(dO) > DEGENERATE_BOSONS
    T = np.where(safe, (C - C.T) / (2.0 * np.where(safe, dO, 1.0)), 0.0)
    T[np.diag_indices(omega.size)] = omega_bar
    return T


class SubspaceRPA:
    """The grid-subspace RPA bosons of a closed-shell mean field on a frozen
    selection, with the forward's intermediates for `backward`.

    mo_coeff, eps, nocc: the reference; coeff_df (n_aux, n, n): the factors B;
    isdf: the `IsdfNumerics` naming the grid and the subspace settings;
    frozen: a `FrozenSubspace`; numerics: the `Numerics` of the block builds.
    omega (n_S,), rho (n_aux, n_S): the bosons."""

    def __init__(self, mol, mo_coeff, eps, nocc, coeff_df, isdf, frozen, numerics):
        self.mol, self.C, self.nocc = mol, np.asarray(mo_coeff), nocc
        self.frozen, self.numerics = frozen, numerics
        coords = grid_points(mol, isdf, frames=frozen.frames.at(mol.atom_coords()))
        self.sel = np.arange(len(coords)) if frozen.sel is None else np.asarray(frozen.sel)
        self.coords = coords[self.sel]
        self.unit_taus = np.asarray(isdf.subspace.taus, float)
        self.keep = np.asarray(frozen.keep)
        #: the subspace is the whole particle-hole space
        self.complete = frozen.dim == nocc * (self.C.shape[1] - nocc)
        self.solve(eps, coeff_df, ao_values(mol, self.coords) @ self.C)

    def solve(self, eps, coeff_df, x):
        """The bosons of energies eps, factors coeff_df and orbital values x
        (npts, n) at the selected points, on the frozen choices."""
        nocc = self.nocc
        self.eps, self.B, self.x = np.asarray(eps, float), coeff_df, x
        e = self.eps
        eo, ev = e[:nocc], e[nocc:]
        self.gap = ev[0] - eo[-1]
        self.taus = self.unit_taus / self.gap
        xo, xv = space_time_orbitals(x[:, :nocc], x[:, nocc:], eo, ev, self.taus)
        self.xo, self.xv = xo[self.keep], xv[self.keep]
        self.So, self.Sv = self.xo @ self.xo.T, self.xv @ self.xv.T
        s, Q = np.linalg.eigh(self.So * self.Sv)
        order = np.argsort(s)[::-1]
        self.s, self.Q = s[order], Q[:, order]
        k = self.frozen.dim
        self.V = self.Q[:, :k] / np.sqrt(self.s[:k])
        self.Au, self.Bu = subspace_casida_matrices(e, nocc, coeff_df, self.xo, self.xv, None,
                                                    self.numerics)
        self.R = hartree_rows(coeff_df, nocc, self.xo, self.xv, self.numerics)
        a, b = self.V.T @ self.Au @ self.V, self.V.T @ self.Bu @ self.V
        self.rpa = RPAAdjoint(0.5 * (a + a.T), 0.5 * (b + b.T))
        self.omega, self.U = self.rpa.eigAbar
        self.RV = self.R @ self.V
        self.EU = self.rpa.exp_t @ self.U
        self.rho = self.RV @ self.EU
        return self

    def backward(self, rho_bar, omega_bar):
        """dict of the adjoints a quantity with adjoints (rho_bar, omega_bar)
        on the bosons has on eps (n,), on B (n_aux, n, n; array elements) and
        on the orbitals' values at the selected points, x_bar (npts, n)."""
        nocc, e = self.nocc, self.eps
        eo, ev = e[:nocc], e[nocc:]
        rpa, U, Om = self.rpa, self.U, self.omega
        T = eigenvector_response(self.rho.T @ rho_bar, Om, omega_bar)
        Tf = U @ T @ U.T
        K = self.RV.T @ rho_bar                                            # adjoint on e^t U
        XA, XB = rpa.abar_AB_adjoint(Tf)
        tg = rpa.abar_t_gradient(Tf) + rpa.linear_expt_t_gradient(K @ U.T)
        ZA, ZB = rpa.dJ_dAB_adjoint(solve_Z(rpa, tg))
        a_bar, b_bar = XA + ZA, XB + ZB
        a_bar, b_bar = 0.5 * (a_bar + a_bar.T), 0.5 * (b_bar + b_bar.T)
        RV_bar = rho_bar @ self.EU.T
        # a = V^T A_u V, b = V^T B_u V, RV = R V
        V = self.V
        Au_bar, Bu_bar = V @ a_bar @ V.T, V @ b_bar @ V.T
        V_bar = 2.0 * (self.Au @ V @ a_bar + self.Bu @ V @ b_bar) + self.R.T @ RV_bar
        R_bar = RV_bar @ V.T
        # V V^T = pseudo-inverse of S on the kept eigenvectors
        k = self.frozen.dim
        s, Q = self.s, self.Q
        G = np.zeros((s.size, s.size))
        G[:, :k] = Q.T @ V_bar * np.sqrt(s[:k])[None, :]
        G[:k, :k] = 0.5 * (G[:k, :k] + G[:k, :k].T)
        G[:k, k:] = G[k:, :k].T
        # divided differences of f(s) = 1/s (kept), 0 (dropped)
        phi = np.zeros_like(G)
        phi[:k, :k] = -1.0 / np.outer(s[:k], s[:k])
        phi[:k, k:] = (1.0 / s[:k])[:, None] / (s[:k, None] - s[None, k:])
        phi[k:, :k] = phi[:k, k:].T
        S_bar = Q @ (0.5 * phi * G) @ Q.T
        S_bar = 0.5 * (S_bar + S_bar.T)
        # blocks: A_u = Delta_u + 2 R^T R, B_u = 2 R^T R; S = So o Sv
        RR_bar = 2.0 * (Au_bar + Bu_bar)
        R_bar = R_bar + self.R @ (RR_bar + RR_bar.T)
        xo, xv = self.xo, self.xv
        eo_bar, ev_bar = np.zeros(nocc), np.zeros(e.size - nocc)
        Po = (xo * (-eo)) @ xo.T
        Pv = (xv * ev) @ xv.T
        H = 0.5 * (Au_bar + Au_bar.T)
        Po_bar, Sv_bar = H * self.Sv, H * Po
        So_bar, Pv_bar = H * Pv, H * self.So
        Sv_bar = Sv_bar + S_bar * self.So
        So_bar = So_bar + S_bar * self.Sv
        xo_bar = 2.0 * (Po_bar @ xo) * (-eo) + 2.0 * So_bar @ xo
        xv_bar = 2.0 * Sv_bar @ xv + 2.0 * (Pv_bar @ xv) * ev
        eo_bar -= np.einsum('PQ,Pi,Qi->i', Po_bar, xo, xo, optimize=True)
        ev_bar += np.einsum('PQ,Pa,Qa->a', Pv_bar, xv, xv, optimize=True)
        # R_KP = sum_ia B^K_ia xo_Pi xv_Pa
        Bov = self.B[:, :nocc, nocc:]
        B_bar = np.zeros_like(self.B)
        B_bar[:, :nocc, nocc:] = np.einsum('KP,Pi,Pa->Kia', R_bar, xo, xv, optimize=True)
        RB = np.einsum('KP,Kia->Pia', R_bar, Bov, optimize=True)
        xo_bar += np.einsum('Pia,Pa->Pi', RB, xv, optimize=True)
        xv_bar += np.einsum('Pia,Pi->Pa', RB, xo, optimize=True)
        if self.complete:
            # the span is the whole particle-hole space: the bosons read
            # neither the grid values nor the times, and what reaches them
            # through xo, xv is round-off of the metric's conditioning
            return dict(eps_bar=np.concatenate([eo_bar, ev_bar]), B_bar=B_bar,
                        x_bar=np.zeros_like(self.x))
        # space-time factors on the kept rows of the stacked (tau, point) vectors
        npts = self.x.shape[0]
        ntau = self.taus.size
        xo_full = np.zeros((ntau * npts, nocc))
        xv_full = np.zeros((ntau * npts, e.size - nocc))
        xo_full[self.keep], xv_full[self.keep] = xo_bar, xv_bar
        x_bar = np.zeros_like(self.x)
        tau_bar = np.zeros(ntau)
        for t, tau in enumerate(self.taus):
            rows = slice(t * npts, (t + 1) * npts)
            fo, fv = np.exp(eo * tau), np.exp(-ev * tau)
            go = xo_full[rows] * self.x[:, :nocc]                           # xbar_t x (no factor)
            gv = xv_full[rows] * self.x[:, nocc:]
            x_bar[:, :nocc] += xo_full[rows] * fo
            x_bar[:, nocc:] += xv_full[rows] * fv
            eo_bar += tau * np.sum(go, axis=0) * fo
            ev_bar -= tau * np.sum(gv, axis=0) * fv
            tau_bar[t] = np.sum(go * fo * eo) - np.sum(gv * fv * ev)
        gap_bar = -np.sum(tau_bar * self.unit_taus) / self.gap ** 2
        ev_bar[0] += gap_bar
        eo_bar[-1] -= gap_bar
        eps_bar = np.concatenate([eo_bar, ev_bar])
        return dict(eps_bar=eps_bar, B_bar=B_bar, x_bar=x_bar)

    def grid_gradient(self, x_bar, isdf):
        """(y, g): the orbital-rotation gradient y = X^T x_bar (n, n) of the
        values X = X_ao C at the selected points, and the collocation force
        (natm, 3) with the points moving with their atoms and turned by the
        frozen frames' body frame (F_i = F0_i Q, dE/dQ = sum_i F0_i^T dE/dF_i)."""
        mol = self.mol
        y = self.x.T @ x_bar
        radii, origins, _, _ = resolve_grid(mol, isdf, where='the grid subspace')
        pts_local, owner = point_layout(mol, radii, origins)
        stacked = np.vstack(pts_local)[self.sel]
        own = owner[self.sel]
        local = [stacked[own == ia] for ia in range(mol.natm)]
        held = self.frozen.frames
        g = collocation_adjoint(mol, self.coords, x_bar @ self.C.T, local, own,
                                frames=held.frames, with_frames=False, body=held.body)
        return y, g
