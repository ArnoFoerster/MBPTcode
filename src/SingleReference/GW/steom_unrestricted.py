"""STEOM-type G0W0 on an unrestricted (UHF/UKS) reference: the bosons of the
spin-summed RPA, one line Hamiltonian per spin, and the Tamm-Dancoff singles
kernel for spin-conserving and spin-flip excitations.

BOSONS. The RPA of an unrestricted reference runs on the stacked pair space
(i a alpha) + (j b beta), A = diag(d) + V and B = V with V the Coulomb
matrix of the stacked pairs (no spin factor). Its modes S couple to the
orbitals of spin s through

    W^S_pq,s = B^s_pq . rho^S,   rho^S = sum_t C^t_ov (X + Y)^S_t,

C^t_ov the occupied-virtual factor of spin t. `steom_window.ProjectedBosons`
writes the restricted couplings as sqrt(2) B . rho, so the bosons of spin s
are a `ProjectedBosons` on (eps_s, nocc_s, F_s, B^s) with rho / sqrt(2). In
the closed-shell limit rho = sqrt(2) rho_restricted and the triplet modes
carry no coupling, so each spin's bosons are the restricted ones.

LINES. G_s W couples the orbitals of spin s only to the satellites (k_s, S)
of the same spin: each spin is the restricted line problem
(`steom_window.line_hamiltonian`) on its own orbitals, window and mu.

SINGLES. With K^s the restricted kernel at kappa = 0 on the spin-s line
(`steom_singles.SinglesKernel(line_s, 'triplet')`: one-body Fbar, the
screened exchange -(ij|W0|ab) and the window terms),

  'conserving'  A^{st} = delta_st K^s + (ia|jb)^{st}     (pairs alpha, then beta)
  'flip_up'     K with occupied quantities (Fbar_oo, B_oo, hole window) of
                beta and virtual ones (Fbar_vv, B_vv, particle window) of alpha
  'flip_down'   the mirror (alpha occupied, beta virtual).

The bosons couple both spins, so the screened exchange of a flip block reads
the same metric -1 + 4 rho Omega^-1 rho^T; there is no Hartree term.

Boson sources: `auxiliary_bosons_unrestricted` (AB-G0W0 in the auxiliary
basis of the stacked factors) and `dense_bosons_unrestricted` (every RPA mode,
the validation reference). The grid-subspace bosons of the restricted route
(`space_time_subspace`) are not built for two spins.
"""
import numpy as np

from src.Base.numerics.numerics import refuse_surface_self_energy
from src.SingleReference.GW.auxiliary_bosons import AB_RCOND, ab_basis, drpa_bosons
from src.SingleReference.GW.steom_singles import (SinglesKernel, SinglesRoots,
                                                  nonsymmetric_roots)
from src.SingleReference.GW.steom_window import ProjectedBosons, line_hamiltonian

SPIN_CHANNELS = ('conserving', 'flip_up', 'flip_down')


def _stacked_ov(eps, nocc, coeff_df):
    """(C_ov stacked (n_aux, ov_a + ov_b), d stacked)."""
    cs, ds = [], []
    for e, o, b in zip(eps, nocc, coeff_df):
        e = np.asarray(e, float)
        naux = b.shape[0]
        cs.append(np.ascontiguousarray(b[:, :o, o:]).reshape(naux, -1))
        ds.append((e[o:][None, :] - e[:o][:, None]).ravel())
    return np.concatenate(cs, axis=1), np.concatenate(ds)


def auxiliary_bosons_unrestricted(eps, nocc, coeff_df, n_bosons=None, rcond=AB_RCOND):
    """(omega, rho): AB-G0W0 bosons of the spin-summed RPA, the dRPA solved
    exactly in the orthonormal auxiliary boson basis of the stacked factors;
    rho (n_aux, n_S) as in the module docstring."""
    c_ov, d = _stacked_ov(eps, nocc, coeff_df)
    c_ab = ab_basis(c_ov, rcond=rcond, n_bosons=n_bosons)
    cc = c_ov @ c_ab
    v = cc.T @ cc
    a = (c_ab * d[:, None]).T @ c_ab + v
    om, xy = drpa_bosons(a, v)
    return np.asarray(om, float), cc @ xy


def dense_bosons_unrestricted(eps, nocc, coeff_df):
    """(omega, rho) from every mode of the spin-summed RPA (O(n_ov^3); small
    systems, the reference of the AB bosons)."""
    c_ov, d = _stacked_ov(eps, nocc, coeff_df)
    v = c_ov.T @ c_ov
    om, xy = drpa_bosons(np.diag(d) + v, v)
    return np.asarray(om, float), c_ov @ xy


def spin_bosons(eps, nocc, F, omega, rho, coeff_df, record=None):
    """[ProjectedBosons of alpha, of beta]: the restricted object of each spin
    (couplings B^s . rho, i.e. rho / sqrt(2) in its convention)."""
    rho_r = np.asarray(rho, float) / np.sqrt(2.0)
    return [ProjectedBosons(np.asarray(eps[s], float), int(nocc[s]),
                            np.asarray(F[s], float), np.asarray(omega, float),
                            rho=rho_r, coeff_df=coeff_df[s],
                            record=dict(record or {}, spin=('alpha', 'beta')[s]))
            for s in range(2)]


def unrestricted_lines(bosons, window, **kwargs):
    """The line Hamiltonian of each spin (`line_hamiltonian`)."""
    return [line_hamiltonian(b, window, **kwargs) for b in bosons]


class _MixedKernel(SinglesKernel):
    """The kappa = 0 kernel with the occupied side of one spin's kernel and
    the virtual side of another's (a spin-flip block)."""

    def __init__(self, k_occ, k_vir, label):
        self.line, self.spin, self.kappa = k_occ.line, label, 0.0
        self.nocc, self.nvir = k_occ.nocc, k_vir.nvir
        self.Foo, self.Boo = k_occ.Foo, k_occ.Boo
        self.Fvv, self.Bvv = k_vir.Fvv, k_vir.Bvv
        # kappa = 0: the Hartree factor is never read beyond its shape
        self.Bov = np.zeros((k_occ.Boo.shape[0], self.nocc, self.nvir))
        self.factored = k_occ.factored
        if self.factored:
            if not np.array_equal(k_occ.rho, k_vir.rho):
                raise ValueError('a spin-flip block needs the bosons of both spins to be one set')
            self.rho, self.metric = k_occ.rho, k_occ.metric
        else:
            self.Woo, self.Wvv, self.omega = k_occ.Woo, k_vir.Wvv, k_occ.omega
        self.windows = {}
        if 'hole' in k_occ.windows:
            self.windows['hole'] = k_occ.windows['hole']
        if 'particle' in k_vir.windows:
            self.windows['particle'] = k_vir.windows['particle']


class UnrestrictedSinglesKernel:
    """The STEOM singles matrix of an unrestricted reference on the two line
    Hamiltonians `lines` (alpha, beta) (module docstring, SINGLES).

    coeff_df: the (alpha, beta) factors, default the bosons' own."""

    def __init__(self, lines, spin='conserving', coeff_df=None):
        if spin not in SPIN_CHANNELS:
            raise ValueError(f'spin={spin!r}; choose one of {SPIN_CHANNELS}')
        coeff_df = (None, None) if coeff_df is None else coeff_df
        self.spin = spin
        self.kernels = [SinglesKernel(line, 'triplet', c) for line, c in zip(lines, coeff_df)]
        if spin == 'conserving':
            self.blocks = self.kernels
        elif spin == 'flip_up':
            self.blocks = [_MixedKernel(self.kernels[1], self.kernels[0], spin)]
        else:
            self.blocks = [_MixedKernel(self.kernels[0], self.kernels[1], spin)]
        self.sizes = [k.size for k in self.blocks]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.factored = self.kernels[0].factored

    @property
    def size(self):
        return int(self.offsets[-1])

    def _split(self, x):
        x = np.asarray(x, float).ravel()
        return [x[a:b].reshape(k.nocc, k.nvir) for k, a, b in
                zip(self.blocks, self.offsets[:-1], self.offsets[1:])]

    def _hartree(self, xs):
        """(ia|jb)^{st} x^t summed over t, per block (conserving only)."""
        rho = sum(np.einsum('Kjb,jb->K', k.Bov, x) for k, x in zip(self.blocks, xs))
        return [np.einsum('Kia,K->ia', k.Bov, rho) for k in self.blocks]

    def _apply(self, x, transpose):
        xs = self._split(x)
        out = [(k.rmatvec(xi) if transpose else k.matvec(xi)) for k, xi in zip(self.blocks, xs)]
        if self.spin == 'conserving':
            out = [o + h for o, h in zip(out, self._hartree(xs))]
        return np.concatenate([o.ravel() for o in out])

    def matvec(self, x):
        return self._apply(x, False)

    def rmatvec(self, x):
        return self._apply(x, True)

    def diagonal(self):
        d = [k.diagonal() for k in self.blocks]
        if self.spin == 'conserving':
            d = [di + np.einsum('Kia,Kia->ia', k.Bov, k.Bov).ravel()
                 for di, k in zip(d, self.blocks)]
        return np.concatenate(d)

    def dense(self):
        """A as a matrix by applying the action to unit vectors (small systems)."""
        eye = np.eye(self.size)
        return np.array([self.matvec(e) for e in eye]).T

    def roots(self, numerics=None, x0=None, left=False):
        """The lowest roots (`steom_singles.nonsymmetric_roots`); vectors
        (n_roots, n_pair) on the channel's pair space (both conserving
        blocks alpha then beta; one flip block)."""
        e, vs, res, ok, record = nonsymmetric_roots(
            self.rmatvec if left else self.matvec, self.diagonal(), numerics,
            x0=x0, label=self.spin)
        record.update(spin=self.spin, side='left' if left else 'right',
                      nbos=self.kernels[0].line.bosons.nbos, factored=self.factored,
                      pair_blocks=[(int(k.nocc), int(k.nvir)) for k in self.blocks])
        return SinglesRoots(e, vs, res, ok, record)


def steom_unrestricted(mf, mol, window, spin='conserving', numerics=None,
                       coeff_df=None, bosons='auxiliary', n_bosons=None, F=None):
    """(roots, lines): STEOM-type G0W0 TDA roots of an unrestricted mean field.

    coeff_df: (B_alpha, B_beta) three-index factors (default the mean field's
    own density fitting); bosons 'auxiliary' (AB-G0W0) or 'dense'; F: the
    (2, n, n) static one-body matrices, default diag(eps) + <Sigma_x - v_xc>."""
    from src.Base.pyscf.pyscf_interface import (get_density_fitting_coefficients,
                                                noccs_of)
    from src.SingleReference.GW.qp_solve import static_exchange_mean_field_matrix
    refuse_surface_self_energy(
        numerics, 'steom_unrestricted',
        "the quasiparticles come from the poles that `bosons` names.")
    eps = [np.asarray(e, float) for e in mf.mo_energy]
    nocc = noccs_of(mf)
    if coeff_df is None:
        coeff_df = tuple(np.asarray(b) for b in
                         get_density_fitting_coefficients(mol, mf, representation='spatial'))
    if F is None:
        static = static_exchange_mean_field_matrix(mf, mol)
        F = [np.diag(eps[s]) + static[s] for s in range(2)]
    if bosons == 'auxiliary':
        om, rho = auxiliary_bosons_unrestricted(eps, nocc, coeff_df, n_bosons=n_bosons)
    elif bosons == 'dense':
        om, rho = dense_bosons_unrestricted(eps, nocc, coeff_df)
    else:
        raise ValueError(f"bosons={bosons!r}; 'auxiliary' or 'dense'")
    bos = spin_bosons(eps, nocc, F, om, rho, coeff_df,
                      record=dict(source=bosons, nbos=int(om.size)))
    lines = unrestricted_lines(bos, window)
    return UnrestrictedSinglesKernel(lines, spin).roots(numerics), lines
