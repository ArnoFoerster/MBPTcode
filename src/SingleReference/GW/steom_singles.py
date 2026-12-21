"""The neutral excitations of STEOM-type G0W0 in the Tamm-Dancoff form: the
singles matrix on the line Hamiltonian and kernel amplitudes of
`steom_window.LineHamiltonian`, applied at N^4 per trial vector.

With Fbar the line Hamiltonian (`LineHamiltonian.H`, its occupied and virtual
blocks), S the kernel amplitudes (`LineHamiltonian.amplitudes`: the Bloch
amplitudes of each line on its window columns, W^S_kq / (+-Omega_S)
elsewhere) and kappa = 2 (singlets) or 0 (triplets),

    A_ia,jb = delta_ij Fbar_ab - delta_ab Fbar_ij + kappa (ia|jb) - (ij|ab)
              + sum_S W^S_ab S_(iS),j - sum_S W^S_ij S_(aS),b.

A is not symmetric (Fbar is not); its lowest roots come from a non-symmetric
Davidson (pyscf `davidson_nosym1`, as for EOM-CC) on the action below.

The action. With the zero-energy-transfer amplitudes on every column the two
amplitude terms add to 2 sum_S W^S_ab W^S_ij / Omega_S, so with
W^S_pq = sqrt(2) B_pq . rho^S they and -(ij|ab) are one screened exchange
with the metric

    M = -1 + 4 rho Omega^-1 rho^T        (n_aux x n_aux),

    sigma_ia <- sum_Kb B^K_ab [M Y]^K_ib,   Y^K_ib = sum_j B^K_ij x_jb,

i.e. -(ij|W0|ab) of the static BSE. The window columns add the difference
D = S - S^W0 of each line, nonzero only on its window columns P:

    hole:      C^S_ib = sum_(j in P) D_(iS),j x_jb,
               sigma_ia += sum_Sb W^S_ab C^S_ib
    particle:  C'^S_aj = sum_(b in P) D_(aS),b x_jb,
               sigma_ia -= sum_Sj W^S_ij C'^S_aj,

the W contractions taken through rho and B (n_aux n_S o v, then n_aux o v^2).
Cost per trial vector: n_aux o v (o + v) for Y and the last contractions,
n_aux^2 o v for M Y, n_S n_P o v for the window terms; nothing larger than
B is held. Bosons with explicit couplings (`ProjectedBosons.from_dense`)
take the W0 and window terms through W itself (o v n_S (o + v)); that path is
the validation reference.

`SinglesKernel.dense` builds A as a matrix from the amplitudes directly, the
check of the action on small systems.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerical_flags import flag

#: binding residual norm of a converged root (Ha)
STEOM_SINGLES_TOL_RESIDUAL = 1e-6
#: pyscf's eigenvalue-change tolerance, kept below the residual one so that the
#: residual decides
STEOM_SINGLES_TOL_EIG = 1e-12
#: Davidson cycles and subspace size
STEOM_SINGLES_MAX_CYCLE = 200
STEOM_SINGLES_MAX_SPACE = 40
#: |Im| of a root above this counts as complex in the record
STEOM_SINGLES_IMAG_TOL = 1e-8
#: floor of |e - diag| in the diagonal preconditioner
STEOM_SINGLES_PRECOND_FLOOR = 1e-8

SPIN_KAPPA = {'singlet': 2.0, 'triplet': 0.0}


@dataclass
class SinglesRoots:
    """Lowest roots of the singles matrix: energies (Ha, real parts, ascending),
    right vectors (n_roots, o, v), residual norms, converged, and a record."""
    energies: np.ndarray
    vectors: np.ndarray
    residuals: np.ndarray
    converged: np.ndarray
    record: dict


class SinglesKernel:
    """The singles matrix of one spin on a `LineHamiltonian` (module docstring).

    coeff_df (n_aux, n, n): the three-index factors of the Coulomb integrals;
    default the bosons' own (bosons with explicit couplings need them given)."""

    def __init__(self, line, spin='singlet', coeff_df=None):
        if spin not in SPIN_KAPPA:
            raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
        bos = line.bosons
        coeff_df = bos.coeff_df if coeff_df is None else coeff_df
        if coeff_df is None:
            raise ValueError('bosons with explicit couplings need coeff_df for the Coulomb integrals')
        self.line, self.spin, self.kappa = line, spin, SPIN_KAPPA[spin]
        no, n = bos.nocc, bos.norb
        self.nocc, self.nvir = no, n - no
        o, v = np.arange(no), np.arange(no, n)
        self.Foo = np.ascontiguousarray(line.H[:no, :no])
        self.Fvv = np.ascontiguousarray(line.H[no:, no:])
        B = np.asarray(coeff_df)
        self.Boo = np.ascontiguousarray(B[:, :no, :no])
        self.Bov = np.ascontiguousarray(B[:, :no, no:])
        self.Bvv = np.ascontiguousarray(B[:, no:, no:])
        self.factored = bos.wnu is None
        if self.factored:
            if bos.coeff_df is not coeff_df and not np.array_equal(bos.coeff_df, coeff_df):
                raise ValueError('coeff_df must be the factors of the bosons\' couplings')
            rho = bos.rho
            self.rho = rho
            self.metric = 4.0 * (rho / bos.omega[None, :]) @ rho.T - np.eye(B.shape[0])
        else:
            self.Woo = np.ascontiguousarray(bos.wnu[:no, :no])
            self.Wvv = np.ascontiguousarray(bos.wnu[no:, no:])
            self.omega = bos.omega
        # window differences D = S - S^W0 on each line's window columns
        self.windows = {}
        for sector, bl in line.bloch.items():
            if bl is None or len(bl.P) == 0:
                continue
            P = np.asarray(bl.P)
            ks = o if sector == 'hole' else v
            sign = 1.0 if sector == 'hole' else -1.0
            w0 = (bos.couplings(ks, P) / (sign * bos.omega)[None, None, :]).transpose(0, 2, 1)
            D = line.amplitudes(ks, P) - w0                        # (k, n_S, n_P)
            local = P - (0 if sector == 'hole' else no)
            self.windows[sector] = (local, np.ascontiguousarray(D))

    @property
    def size(self):
        return self.nocc * self.nvir

    # -- the W contractions ------------------------------------------------
    def _w_vv(self, C):
        """sum_(S,b) W^S_ab C^S_ib -> (o, v); C (n_S, o, v)."""
        if self.factored:
            E = np.sqrt(2.0) * (self.rho @ C.reshape(C.shape[0], -1))
            E = E.reshape(-1, self.nocc, self.nvir)
            return np.einsum('Kab,Kib->ia', self.Bvv, E, optimize=True)
        return np.einsum('abn,nib->ia', self.Wvv, C, optimize=True)

    def _w_oo(self, C):
        """sum_(S,j) W^S_ij C^S_aj -> (o, v); C (n_S, v, o)."""
        if self.factored:
            E = np.sqrt(2.0) * (self.rho @ C.reshape(C.shape[0], -1))
            E = E.reshape(-1, self.nvir, self.nocc)
            return np.einsum('Kij,Kaj->ia', self.Boo, E, optimize=True)
        return np.einsum('ijn,naj->ia', self.Woo, C, optimize=True)

    # -- action ------------------------------------------------------------
    def _symmetric_part(self, x):
        """kappa (ia|jb) - (ij|W0|ab) applied to x (o, v): the symmetric part of A."""
        out = np.zeros_like(x)
        if self.kappa:
            out += self.kappa * np.einsum('Kia,K->ia', self.Bov,
                                          np.einsum('Kjb,jb->K', self.Bov, x))
        Y = np.einsum('Kij,jb->Kib', self.Boo, x, optimize=True)
        if self.factored:
            Z = (self.metric @ Y.reshape(Y.shape[0], -1)).reshape(Y.shape)
            out += np.einsum('Kab,Kib->ia', self.Bvv, Z, optimize=True)
        else:
            out -= np.einsum('Kab,Kib->ia', self.Bvv, Y, optimize=True)
            Yw = np.einsum('ijn,jb->nib', self.Woo, x, optimize=True) / self.omega[:, None, None]
            out += 2.0 * self._w_vv(Yw)
        return out

    def matvec(self, x):
        """A x for one trial vector x (o v,) or (o, v)."""
        shape = np.shape(x)
        x = np.asarray(x, float).reshape(self.nocc, self.nvir)
        out = self._symmetric_part(x) + x @ self.Fvv.T - self.Foo @ x
        if 'hole' in self.windows:
            local, D = self.windows['hole']
            out += self._w_vv(np.einsum('inp,pb->nib', D, x[local], optimize=True))
        if 'particle' in self.windows:
            local, D = self.windows['particle']
            out -= self._w_oo(np.einsum('anp,jp->naj', D, x[:, local], optimize=True))
        return out.reshape(shape)

    def _w_vv_left(self, x):
        """sum_a x_ia W^S_ab -> (n_S, o, v)."""
        if self.factored:
            XB = np.einsum('ia,Kab->Kib', x, self.Bvv, optimize=True)
            return (np.sqrt(2.0) * (self.rho.T @ XB.reshape(XB.shape[0], -1))).reshape(-1, self.nocc, self.nvir)
        return np.einsum('ia,abn->nib', x, self.Wvv, optimize=True)

    def _w_oo_left(self, x):
        """sum_i x_ia W^S_ij -> (n_S, v, o)."""
        if self.factored:
            XB = np.einsum('ia,Kij->Kaj', x, self.Boo, optimize=True)
            return (np.sqrt(2.0) * (self.rho.T @ XB.reshape(XB.shape[0], -1))).reshape(-1, self.nvir, self.nocc)
        return np.einsum('ia,ijn->naj', x, self.Woo, optimize=True)

    def rmatvec(self, x):
        """A^T x for one trial vector: the one-body and window terms
        transposed, the Coulomb and screened-exchange parts as in `matvec`
        (they are symmetric)."""
        shape = np.shape(x)
        x = np.asarray(x, float).reshape(self.nocc, self.nvir)
        out = self._symmetric_part(x) + x @ self.Fvv - self.Foo.T @ x
        if 'hole' in self.windows:
            local, D = self.windows['hole']
            out[local] += np.einsum('inp,nib->pb', D, self._w_vv_left(x), optimize=True)
        if 'particle' in self.windows:
            local, D = self.windows['particle']
            out[:, local] -= np.einsum('anp,naj->jp', D, self._w_oo_left(x), optimize=True)
        return out.reshape(shape)

    def diagonal(self):
        """A_ia,ia without the window differences (the preconditioner's)."""
        d = np.diag(self.Fvv)[None, :] - np.diag(self.Foo)[:, None]
        d = d + self.kappa * np.einsum('Kia,Kia->ia', self.Bov, self.Bov)
        Bii = np.einsum('Kii->Ki', self.Boo)
        Baa = np.einsum('Kaa->Ka', self.Bvv)
        if self.factored:
            d = d + np.einsum('Ki,KL,La->ia', Bii, self.metric, Baa, optimize=True)
        else:
            Wii = np.einsum('iin->in', self.Woo)
            Waa = np.einsum('aan->an', self.Wvv)
            d = d - Bii.T @ Baa + 2.0 * (Wii / self.omega) @ Waa.T
        return d.ravel()

    def dense(self):
        """A as an (o v, o v) matrix from the amplitudes themselves (small
        systems only: o^2 v^2 n_S), its Coulomb integrals from the factors."""
        Vovov = np.einsum('Kia,Kjb->iajb', self.Bov, self.Bov, optimize=True)
        Voovv = np.einsum('Kij,Kab->ijab', self.Boo, self.Bvv, optimize=True)
        return singles_matrix(self.line, Vovov, Voovv, self.spin)

    # -- roots ---------------------------------------------------------------
    def roots(self, numerics=None, x0=None, left=False):
        """The lowest roots by the non-symmetric Davidson, as many as
        numerics.bse.nroots (None: every root), right vectors, or with
        left=True those of A^T (the left vectors); a root above
        STEOM_SINGLES_TOL_RESIDUAL warns and is flagged 'davidson_not_converged'."""
        e, vs, res, ok, record = nonsymmetric_roots(
            self.rmatvec if left else self.matvec, self.diagonal(), numerics,
            x0=x0, label=self.spin)
        record.update(spin=self.spin, side='left' if left else 'right',
                      nbos=self.line.bosons.nbos, factored=self.factored)
        return SinglesRoots(e, vs.reshape(-1, self.nocc, self.nvir), res, ok, record)


def nonsymmetric_roots(op, diag, numerics=None, x0=None, label=''):
    """(energies, vectors (n_roots, n), residuals, converged, record): the
    lowest roots of the operator `op` (one vector in, one out) with diagonal
    `diag` by pyscf's non-symmetric Davidson, numerics.bse.nroots of them
    (None: every root), unit-vector guesses on the lowest diagonal elements
    unless x0 is given."""
    from pyscf import lib
    from src.Base.numerics.numerics import Numerics
    numerics = Numerics() if numerics is None else numerics
    n = diag.size
    nroots = n if numerics.bse.nroots is None else min(int(numerics.bse.nroots), n)
    if x0 is None:
        x0 = []
        for p in np.argsort(diag)[:nroots]:
            e = np.zeros(n)
            e[p] = 1.0
            x0.append(e)

    def precond(r, e0, x):
        d = e0 - diag
        d = np.where(np.abs(d) < STEOM_SINGLES_PRECOND_FLOOR,
                     np.copysign(STEOM_SINGLES_PRECOND_FLOOR, d), d)
        return r / d

    conv, e, vs = lib.davidson_nosym1(lambda xs: [op(x) for x in xs], x0, precond,
                                      tol=STEOM_SINGLES_TOL_EIG,
                                      tol_residual=STEOM_SINGLES_TOL_RESIDUAL,
                                      max_cycle=STEOM_SINGLES_MAX_CYCLE,
                                      max_space=STEOM_SINGLES_MAX_SPACE,
                                      nroots=nroots, verbose=0)
    e = np.atleast_1d(np.asarray(e))
    vs = np.asarray(vs).reshape(len(e), n)
    order = np.argsort(e.real)
    e, vs = e[order], vs[order]
    max_imag = float(np.max(np.abs(e.imag))) if np.iscomplexobj(e) else 0.0
    vs = vs.real
    res = np.array([np.linalg.norm(op(x) - ei * x) / np.linalg.norm(x)
                    for x, ei in zip(vs, e.real)])
    ok = res <= STEOM_SINGLES_TOL_RESIDUAL
    if not ok.all():
        flag('davidson_not_converged',
             f'STEOM singles ({label}): {int((~ok).sum())} of {ok.size} roots above '
             f'|r| {STEOM_SINGLES_TOL_RESIDUAL:g} after {STEOM_SINGLES_MAX_CYCLE} cycles '
             f'(largest {res.max():.1e}); their energies are the last subspace\'s.',
             RuntimeWarning)
    record = dict(nroots=nroots, max_imag=max_imag,
                  complex=bool(max_imag > STEOM_SINGLES_IMAG_TOL),
                  residual_max=float(res.max()))
    return e.real, vs, res, ok, record


def singles_matrix(line, Vovov, Voovv, spin='singlet'):
    """A (o v, o v) from the line Hamiltonian, the kernel amplitudes and the
    integral blocks Vovov[i,a,j,b] = (ia|jb), Voovv[i,j,a,b] = (ij|ab) (small
    systems only: o^2 v^2 n_S)."""
    if spin not in SPIN_KAPPA:
        raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
    bos = line.bosons
    no, n = bos.nocc, bos.norb
    nv = n - no
    o, v = np.arange(no), np.arange(no, n)
    A = (np.einsum('ij,ab->iajb', np.eye(no), line.H[no:, no:])
         - np.einsum('ab,ij->iajb', np.eye(nv), line.H[:no, :no])
         + SPIN_KAPPA[spin] * Vovov - Voovv.transpose(0, 2, 1, 3))
    A += np.einsum('abn,inj->iajb', bos.couplings(v, v), line.amplitudes(o, o), optimize=True)
    A -= np.einsum('ijn,anb->iajb', bos.couplings(o, o), line.amplitudes(v, v), optimize=True)
    return A.reshape(no * nv, no * nv)


def left_right(kernel, numerics=None):
    """(right roots, left vectors (n_roots, o, v)): the left vectors of the same
    roots from the Davidson on A^T, each matched to its right root by energy
    and scaled to l . r = 1."""
    right = kernel.roots(numerics)
    left = kernel.roots(numerics, left=True)
    ls = []
    for e, x in zip(right.energies, right.vectors):
        m = int(np.argmin(np.abs(left.energies - e)))
        y = left.vectors[m]
        ls.append(y / np.sum(y * x))
    return right, np.array(ls)


def steom_singles(line, spin='singlet', numerics=None, coeff_df=None):
    """The lowest TDA roots of one spin, numerics.bse.nroots of them
    (`SinglesKernel.roots`)."""
    return SinglesKernel(line, spin, coeff_df).roots(numerics)
