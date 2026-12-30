"""Reverse mode of STEOM-type G0W0 in the Tamm-Dancoff form: the derivative of
one singles root omega on the quantities the forward reads, and the nuclear
force through the dense quasi-boson chain.

The forward half is `SingleReference.GW.steom_window` (the line Hamiltonian
Fbar and the kernel amplitudes S) and `SingleReference.GW.steom_singles` (the
singles matrix A). With l, r the left and right vectors of omega (l . r = 1),
`steom_backward` returns d omega / d of

    F_oo, F_vv        the static one-body matrix (its ov block is not read),
    W^S_pq            the boson couplings (symmetric in p, q; the adjoint is on
                      the independent element, p <= q),
    Omega_S, eps_p    boson energies and reference energies (in the satellite
                      energies d, in the denominators of h^T, of the gap
                      amplitudes and of the zero-energy-transfer amplitudes),
    (ia|jb), (ij|ab)  the Coulomb blocks of A.

Its steps, in reverse order of the forward:

  Gamma        omega's weight on Fbar: l^T r on the virtual block, -l r^T on
               the occupied one;
  theta        the weight on each line's columns: W^T Gamma from Fbar = f +
               W S, plus the kernel's l W r (the screened terms); on the
               columns S = w S_B + (1 - w) s^mu (Fbar) and w S_B + (1 - w)
               s^0 (kernel) it splits into the Bloch amplitudes' share
               w theta, the weights' share and the gap amplitudes' share;
  mu-bar       mu enters every s^mu = W / (mu - d); mu is the mean of the
               two lines' softmax energies, so its adjoint reaches each Bloch
               block X as mu-bar/2 sum_k (d e / d lam_k) (left_k right_k^T);
  MULTIPLIERS  per line, Lambda on S_B X - D S_B = W_P^T and Delta on
               X = M o (f_PP + W_P S_B) (`bloch_multipliers`):
                   theta + Lambda X^T - D Lambda - W_P^T (M o Delta) = 0,
                   xbar + S_B^T Lambda + Delta = 0;
  f-bar        Gamma on the line blocks, minus M o Delta on the Bloch block;
  w-bar        the columns' mixing and the mask M (-Delta o (f + W_P S_B)
               off the diagonal), to eps through dw/dx (x = eps_H - eps_i,
               eps_a - eps_L);
  h^T          f = F + h^T: the opposite-ordering sum's adjoints on W (ov),
               eps and Omega;
  d, s^0       the satellite energies and the zero-energy-transfer
               denominators, to eps and Omega;
  W            every place W enters: the line couplings (both index orders),
               the kernel's screened terms (at (a, b) and at (b, a), since A
               reads W^S_ab in A_ia,jb and in A_ib,ja), the zero-energy-transfer
               amplitudes, and h^T.

`STEOMForce` hands these to `BSEqbAdjoint._qp_chain`, which maps the adjoints
on (eps, W in the boson eigenmode basis, Abar there) to (F, ERI, t) through
the dRPA response. That map holds the eigenvectors U of Abar fixed, so the
eigenvector response enters as the off-diagonal adjoint on U^T Abar U: omega
does not change under a common rotation of the boson basis, which gives

    T_mn = (C_mn - C_nm) / (2 (Omega_n - Omega_m)),  C_mn = sum_pq W^m_pq Wbar^n_pq,

zero within a degenerate pair, and Omega-bar on the diagonal. `STEOMSurface`
is the dense BSE surface with this object in place of the BSE one: the
amplitude Z-vector, the orbital response and, on a Kohn-Sham reference, the
static shift <p|Sigma_x - v_xc|q> come from there unchanged.

Every array here is dense in the bosons (n^2 n_S couplings): the validation
route and the reference for a projected-boson force.
"""
import warnings

import numpy as np

from src.Base.environment_seam import environment_of
from src.gradients.gwbse.dense_surfaces import DenseBSESurface, orbital_count
from src.gradients.gwbse.quasi_boson_adjoint import BSEqbAdjoint, QPqbAdjoint
from src.gradients.gwbse.subspace_rpa_adjoint import eigenvector_response
from src.SingleReference.GW import steom_singles as ss
from src.SingleReference.GW import steom_window as sw

#: |Im| above which a root, or a window eigenvalue, is complex (refused)
STEOM_ADJOINT_IMAG_TOL = 1e-10


def singles_root(A, root):
    """(omega, l (n,), r (n,)) of the root-th lowest eigenvalue of a real
    non-symmetric A, l . r = 1; a complex root is refused."""
    w, R = np.linalg.eig(A)
    m = np.argsort(w.real)[root]
    if abs(w[m].imag) > STEOM_ADJOINT_IMAG_TOL:
        raise ValueError(f'singles root {root} is complex ({w[m]}); its gradient is not defined')
    r = R[:, m].real
    wl, Lv = np.linalg.eig(A.T)
    l = Lv[:, int(np.argmin(np.abs(wl - w[m])))].real
    return float(w[m].real), l / (l @ r), r


#: n_P^2 up to which the multipliers' coupled system is built and solved
#: dense; above it, GMRES on its action
STEOM_MULTIPLIER_DENSE = 256
#: GMRES relative tolerance of the multipliers' coupled system
STEOM_MULTIPLIER_RTOL = 1e-14


def bloch_multipliers(theta, xbar, WP, SB, X, d, M):
    """(Lambda, Delta, residual): the multipliers of one line's weighted Bloch
    equations (module docstring, MULTIPLIERS),

        theta + Lambda X^T - D Lambda - W_P^T (M o Delta) = 0,
        xbar + S_B^T Lambda + Delta = 0,

    theta (n_Q, n_P) the weight on S_B, xbar (n_P, n_P) the weight on X, WP
    (n_P, n_Q), SB (n_Q, n_P), X (n_P, n_P) the block, d (n_Q,), M (n_P, n_P).
    Eliminating Delta leaves (I + K(M o .)) Y = S_B^T G(-theta) - K(M o xbar)
    on Y = S_B^T Lambda, with G(R) the solution of Lambda X^T - D Lambda = R
    row by row (`steom_window.row_solve`) and K(Z) = S_B^T G(W_P^T Z)."""
    if np.max(np.abs(np.linalg.eigvals(X).imag)) > STEOM_ADJOINT_IMAG_TOL:
        raise ValueError('a window block has complex eigenvalues; its gradient is not defined')

    def G(R):
        return sw.row_solve(X.T, d, R)

    def K(Z):
        return SB.T @ G(WP.T @ Z)

    nP = X.shape[0]
    b = (SB.T @ G(-theta) - K(M * xbar)).ravel()

    def op(y):
        Y = y.reshape(nP, nP)
        return (Y + K(M * Y)).ravel()

    if nP * nP <= STEOM_MULTIPLIER_DENSE:
        y = np.linalg.solve(np.column_stack([op(e) for e in np.eye(nP * nP)]), b)
    else:
        from scipy.sparse.linalg import LinearOperator, gmres
        y, info = gmres(LinearOperator((nP * nP,) * 2, matvec=op), b,
                        rtol=STEOM_MULTIPLIER_RTOL, atol=0.0, restart=min(nP * nP, 200))
        if info != 0:
            raise ValueError(f'the Bloch multipliers did not converge (GMRES info {info})')
    Lam = G(-theta - WP.T @ (M * (xbar + y.reshape(nP, nP))))
    Delta = -(xbar + SB.T @ Lam)
    res = float(np.max(np.abs(theta + Lam @ X.T - d[:, None] * Lam - WP.T @ (M * Delta))))
    return Lam, Delta, res


def soft_mu_weight(X, sign, tau):
    """d e / d X of the softmax energy e (`steom_window.soft_extreme`) of the
    block X: sum_k (de/dlam_k) Ut_ka U_bk, U the right eigenvectors."""
    E, U = np.linalg.eig(X)
    E, U = E.real, U.real
    g = sw.soft_extreme(E, sign, tau)[1]
    return np.einsum('k,ka,bk->ab', g, np.linalg.inv(U), U, optimize=True)


def _lines(line):
    """Per line: its orbitals, couplings W_(p,(k S)), satellites d, weights w,
    the Bloch block X on the orbitals of nonzero weight (local `act`), its mask
    M and amplitudes S_B, and the column amplitudes: S_B (zero off act), s^mu
    = W^T / (mu - d), s^0 = +-W^T / Omega, S = w S_B + (1 - w) s^mu (Fbar),
    SK = w S_B + (1 - w) s^0 (the kernel)."""
    bos = line.bosons
    nb = bos.nbos
    out = {}
    for sector, sign in (('hole', -1.0), ('particle', 1.0)):
        rows = sw.sector_orbitals(bos, sector)
        n = rows.size
        bl = line.bloch[sector]
        act = np.searchsorted(rows, np.asarray(bl.P))
        w = line.weights[rows]
        wa = w[act]
        M = np.where(np.eye(act.size, dtype=bool), 1.0, wa[:, None] * np.ones(act.size))
        W = bos.couplings(rows, rows).reshape(n, n * nb)
        d = bos.satellites(rows).ravel()
        SB = np.asarray(bl.S, complex).real.reshape(n * nb, act.size)
        SBf = np.zeros((n * nb, n))
        SBf[:, act] = SB
        den = line.mu - d
        Omq = np.tile(bos.omega, n)
        Smu = W.T / den[:, None]
        S0 = -sign * W.T / Omq[:, None]
        out[sector] = dict(rows=rows, n=n, sign=sign, act=act, w=w, M=M, W=W, d=d, SB=SB,
                           SBf=SBf, X=np.asarray(bl.H, complex).real, den=den, Omq=Omq,
                           Smu=Smu, S0=S0, S=w * SBf + (1 - w) * Smu,
                           SK=w * SBf + (1 - w) * S0)
    return out


def steom_backward(line, l, r, spin='singlet'):
    """d omega / d (F, W, Omega, eps, (ia|jb), (ij|ab)) of the singles root with
    left and right vectors l, r (o, v), l . r = 1 (module docstring). Dense
    couplings. Returns a dict: 'Fbar' (n, n; oo and vv blocks), 'epsbar' (n,;
    including the window weights' slope), 'Ombar' (n_S,), 'Wbar' (n, n, n_S;
    on the independent element p <= q, mirrored), 'Vovov_bar', 'Voovv_bar',
    'mubar', 'wbar' (n,), 'adj_residual'."""
    bos = line.bosons
    no, norb, nb = bos.nocc, bos.norb, bos.nbos
    nv = norb - no
    o, v = slice(0, no), slice(no, norb)
    kappa = ss.SPIN_KAPPA[spin]
    l, r = np.asarray(l, float).reshape(no, nv), np.asarray(r, float).reshape(no, nv)
    Om, eps = bos.omega, bos.eps
    Wnu = bos.couplings(np.arange(norb))
    L = _lines(line)
    h, p = L['hole'], L['particle']
    out = {}
    Gam = {'particle': l.T @ r, 'hole': -(l @ r.T)}
    th_h = np.einsum('ia,abn,jb->inj', l, Wnu[v, v], r, optimize=True)
    th_p = -np.einsum('ia,ijn,jb->anb', l, Wnu[o, o], r, optimize=True)
    h['thX'], p['thX'] = th_h.reshape(no * nb, no), th_p.reshape(nv * nb, nv)
    wbar, epsbar, Ombar = np.zeros(norb), np.zeros(norb), np.zeros(nb)
    # the columns: S = w S_B + (1 - w) s^mu in Fbar, SK = w S_B + (1 - w) s^0
    mubar = 0.0
    for name, X in L.items():
        thF, thX, w = X['W'].T @ Gam[name], X['thX'], X['w']
        X['theta'] = (w * (thF + thX))[:, X['act']]
        Smubar, S0bar = thF * (1 - w), thX * (1 - w)
        wbar[X['rows']] += np.sum((thF + thX) * X['SBf'] - thF * X['Smu'] - thX * X['S0'], axis=0)
        mubar -= np.sum(Smubar * X['Smu'] / X['den'][:, None])
        X['dbar'] = np.sum(Smubar * X['Smu'], axis=1) / X['den']
        X['Wb'] = (Gam[name] @ X['S'].T + (Smubar / X['den'][:, None]).T
                   - X['sign'] * (S0bar / X['Omq'][:, None]).T)
        Ombar += (-np.sum(S0bar * X['S0'], axis=1) / X['Omq']).reshape(X['n'], nb).sum(axis=0)
    out['mubar'] = mubar
    # the Bloch multipliers; mu = (e_hole + e_particle) / 2 reads both blocks
    res = 0.0
    for name, X in L.items():
        act, M, SB = X['act'], X['M'], X['SB']
        WP = X['W'][act]
        xbar = 0.5 * mubar * soft_mu_weight(X['X'], -X['sign'], line.tau)
        Lam, Delta, rr = bloch_multipliers(X['theta'], xbar, WP, SB, X['X'], X['d'], M)
        res = max(res, rr)
        X['Wb'][act] += -Lam.T - (M * Delta) @ SB.T
        X['dbar'] += -np.sum(Lam * SB, axis=1)
        fb = Gam[name].copy()
        fb[np.ix_(act, act)] -= M * Delta
        X['fbar'] = fb
        X['Delta'] = Delta
    out['adj_residual'] = res
    # the weights' row terms: d omega / d M_ut = -Delta_ut (f + W_P S_B)_ut, u != t
    f = np.asarray(bos.F, float) + line.hT
    for X in L.values():
        act, rows = X['act'], X['rows']
        Mbar = -X['Delta'] * (f[np.ix_(rows[act], rows[act])] + X['W'][act] @ X['SB'])
        np.fill_diagonal(Mbar, 0.0)
        wbar[rows[act]] += Mbar.sum(axis=1)
    for X in L.values():
        db = X['dbar'].reshape(X['n'], nb)
        epsbar[X['rows']] += db.sum(axis=1)
        Ombar += X['sign'] * db.sum(axis=0)
    # the weights' slope: x = eps_H - eps_i (holes), eps_a - eps_L (particles)
    xb = wbar * line.slopes
    epsbar[o] -= xb[o]
    epsbar[no - 1] += xb[o].sum()
    epsbar[v] += xb[v]
    epsbar[no] -= xb[v].sum()
    out['wbar'] = wbar
    Fbar = np.zeros((norb, norb))
    Fbar[o, o], Fbar[v, v] = h['fbar'], p['fbar']
    out['Fbar'] = Fbar
    # h^T
    fv, fo = p['fbar'], h['fbar']
    Wvo, Wov = Wnu[v, o], Wnu[o, v]
    Dak = eps[v][:, None, None] - eps[o][None, :, None] + Om[None, None, :]   # (a, k, S)
    Dic = Dak.transpose(1, 0, 2)                                              # (i, c, S)
    g_ak = np.einsum('ab,kbn->akn', fv, Wov, optimize=True) / Dak
    g_ic = -np.einsum('ij,cjn->icn', fo, Wvo, optimize=True) / Dic
    WT_ak = g_ak + np.einsum('ba,bkn->akn', fv, Wvo / Dak, optimize=True)
    WT_ic = g_ic - np.einsum('ji,jcn->icn', fo, Wov / Dic, optimize=True)
    x_ak, x_ic = g_ak * Wvo / Dak, g_ic * Wov / Dic
    epsbar[v] += -x_ak.sum(axis=(1, 2)) - x_ic.sum(axis=(0, 2))
    epsbar[o] += x_ic.sum(axis=(1, 2)) + x_ak.sum(axis=(0, 2))
    Ombar += -x_ak.sum(axis=(0, 1)) - x_ic.sum(axis=(0, 1))
    out['epsbar'], out['Ombar'] = epsbar, Ombar
    # W: the line couplings, the kernel's screened terms, h^T
    Wown = np.zeros((norb, norb, nb))
    Wown[o, o] = h['Wb'].reshape(no, no, nb)
    Wown[v, v] = p['Wb'].reshape(nv, nv, nb)
    WXi = np.zeros((norb, norb, nb))
    WXi[v, v] = np.einsum('ia,jb,inj->abn', l, r, h['SK'].reshape(no, nb, no), optimize=True)
    WXi[o, o] = -np.einsum('ia,jb,anb->ijn', l, r, p['SK'].reshape(nv, nb, nv), optimize=True)
    WT = np.zeros((norb, norb, nb))
    WT[v, o], WT[o, v] = WT_ak, WT_ic
    # on the independent element: both index orders of the line couplings and
    # the screened terms; h^T already sums both of its factors
    Wbar = (Wown + Wown.transpose(1, 0, 2) + WXi + WXi.transpose(1, 0, 2)
            + WT + WT.transpose(1, 0, 2))
    dg = np.arange(norb)
    Wbar[dg, dg] = Wown[dg, dg] + WXi[dg, dg]
    out['Wbar'] = Wbar
    out['Vovov_bar'] = kappa * np.einsum('ia,jb->iajb', l, r)
    out['Voovv_bar'] = -np.einsum('ia,jb->ijab', l, r)
    return out


def refuse_dressed_interaction(mf, surface):
    """Refuse a mean field with an attached environment that screens: no STEOM
    route dresses the interaction, so the environment would be left out without
    a word. A mean field relaxed inside a continuum and fixed point charges
    dress nothing and pass."""
    environment = environment_of(mf)
    if getattr(environment, 'screens', True):
        raise ValueError(
            f'{surface} reads the bare interaction, but {environment!r} is '
            f'attached to the mean field and dresses it: the STEOM bosons, lines '
            f'and singles kernel have no environment. Detach it.')


class STEOMForce(BSEqbAdjoint):
    """One STEOM singles root on a mean field, with the interface
    `DenseBSESurface._omega_force` reads (.qp, .Omega, .X, .Y, .partials,
    .partials_with_shift): dense quasi-boson G0W0 bosons, the line Hamiltonian
    on `window` (`steom_window.line_hamiltonian`), the singles matrix and its
    root-th lowest root.

    eri: the full (pq|rs) in the MO basis. static: <p|Sigma_x - v_xc|q>
    (n, n)."""

    def __init__(self, mf, eri, nocc, window, spin, static, root=0):
        eps = np.asarray(mf.mo_energy, float)
        self.eps, self.nocc, self.norb = eps, nocc, eps.size
        self.nvirt = self.norb - nocc
        self.screening, self.bse_tda, self.spin = 'rpa', True, spin
        self.kappa = ss.SPIN_KAPPA[spin]
        self.qp_roots, self.qp_frozen, self.qp_coupling = {}, {}, None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.qp = QPqbAdjoint(eps, eri, nocc, screening='rpa', delta=np.diag(static).copy())
        o, v = slice(0, nocc), slice(nocc, self.norb)
        F = np.diag(eps) + static
        self.line = sw.line_hamiltonian(sw.ProjectedBosons.from_dense(self.qp, F), window)
        self.A = ss.singles_matrix(self.line, eri[o, v, o, v], eri[o, o, v, v], spin)
        self.omega, self.l, self.r = singles_root(self.A, root)
        self.Omega = np.array([self.omega])
        self.X = self.r.reshape(-1, 1)
        self.Y = np.zeros_like(self.X)

    def backward(self):
        return steom_backward(self.line, self.l, self.r, self.spin)

    def partials_with_shift(self, n, thin=False):
        """(gammaF, Gamma4, t_grad, static weights) of the root (n = 0 only)."""
        if n != 0 or thin:
            raise ValueError('STEOMForce holds one root (n = 0) on the full integrals (thin=False)')
        nocc, norb = self.nocc, self.norb
        o, v = slice(0, nocc), slice(nocc, norb)
        adj = self.backward()
        gammaF = adj['Fbar'].copy()
        gammaF[np.diag_indices(norb)] += adj['epsbar']
        Gamma4 = np.zeros((norb,) * 4)
        Gamma4[o, v, o, v] += adj['Vovov_bar']
        Gamma4[o, o, v, v] += adj['Voovv_bar']
        t_grad = np.zeros_like(self.qp.qb.t)
        # per array element: half on (p, q), half on (q, p)
        wt_bar = 0.5 * adj['Wbar']
        dg = np.arange(norb)
        wt_bar[dg, dg] = adj['Wbar'][dg, dg]
        C = np.einsum('pqm,pqn->mn', self.qp.Wnu, wt_bar, optimize=True)
        T = eigenvector_response(C, self.qp.omega, adj['Ombar'])
        self._qp_chain(np.zeros(norb), gammaF, Gamma4, t_grad, (np.zeros(norb), wt_bar, T))
        return gammaF, Gamma4, t_grad, 0.5 * (adj['Fbar'] + adj['Fbar'].T)

    def partials(self, n, thin=False):
        return self.partials_with_shift(n, thin)[:3]


class STEOMSurface(DenseBSESurface):
    """The excitation energy of one STEOM singles root (TDA, RPA screening,
    dense bosons, full integrals) with its nuclear force through the dense
    quasi-boson chain (`excitation_gradient`). spin: 'singlet' or 'triplet';
    root: by index, lowest first; window: a `steom_window.SmoothWindow`
    (default: the method's) or an index window (a check of the reverse)."""

    #: The BSE surface's, less its analytic Hessian.
    INGREDIENTS = DenseBSESurface.INGREDIENTS - {'hessian'}
    #: `root` selects the root; the inherited `state` selects nothing here.
    ROOT_ATTR = 'root'

    def __init__(self, mol, spin='singlet', root=0, scf=None, numerics=None, window=None):
        from src.Base.numerics.numerics import (Numerics,
                                                refuse_surface_self_energy)
        refuse_surface_self_energy(
            numerics, 'STEOMSurface',
            'the STEOM lines come from every pole of the RPA.')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            super().__init__(mol, 'BSEtda@GW', 0, qp_orbs=[mol.nelectron // 2 - 1], scf=scf,
                             spin=spin, numerics=Numerics() if numerics is None else numerics)
        self.window = sw.SmoothWindow() if window is None else window
        self.root = root

    def _solve(self, mol, mf):
        from src.SingleReference.GW.qp_solve import static_exchange_mean_field_matrix
        refuse_dressed_interaction(mf, 'STEOMSurface')
        nocc = mol.nelectron // 2
        eri = self._eri(mol, mf)
        static = static_exchange_mean_field_matrix(mf, mol)
        b = STEOMForce(mf, eri, nocc, self.window, self.spin, static, self.root)
        return b, eri, nocc, orbital_count(mf), 0.0

    def refreeze(self, mol, mf=None):
        """The same root on the same window with its reference at `mol` (mf: not
        read; the surface converges its own SCF at `mol`), the state it
        follows handed over."""
        rebuilt = STEOMSurface(mol, self.spin, self.root, scf=self._scf,
                               numerics=self.response_numerics, window=self.window)
        if self.following() is not None:
            rebuilt.follower.hand_over(self.following())
        return rebuilt

    def identity(self):
        """The BSE surface's, with the root and the window: two roots, or one
        root on two windows, are two surfaces."""
        return dict(super().identity(), root=int(self.root),
                    window=sw.window_identity(self.window))

    def label(self):
        return f'STEOM[{self.spin[0].upper()}{self.root + 1}]'

    def hessian(self, mol=None, mf=None):
        """Refused: the inherited one is a BSE root's."""
        raise NotImplementedError('a STEOM root has no analytic Hessian')

    def hessian_vectors(self, vectors, mol=None, mf=None):
        """Refused, as `hessian`."""
        return self.hessian(mol, mf)
