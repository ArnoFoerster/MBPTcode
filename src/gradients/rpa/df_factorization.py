"""The density-fitted factorization of a cubic gradient chain's interaction,
and the branch that carries an adjoint on its factor to the nuclei.

The ISDF chain (`factor_chain`) writes the Coulomb interaction of orbital
pairs as B[P,p,q] = sum_k D[k,P] X[k,p] X[k,q], with D = M^T V^(1/2) the fit
in the gauge of the auxiliary metric's square root
(`separable_ri.aux_metric_sqrt`). Its limit on a complete grid is the
density-fitted factor in the same auxiliary basis and the same gauge,

    B[P,p,q] = sum_Q [V^(-1/2)]_PQ (Q|pq),     (pq|rs) ~= sum_P B[P,p,q] B[P,r,s]

with V^(-1/2) taken over the spectrum the root keeps (`metric_spectrum`). This
module is that limit: every target the space-time chain differentiates is a
function of (eps, B) here, and its reverse pass ends with (eps_bar, B_bar).
Nothing here holds a grid, a pivot, a point chain or a carried floor: the
auxiliary functions sit on the atoms and move with them.

From (eps_bar, B_bar) the force has three branches, as on the ISDF chain:

    eps_bar and B_bar through C   -> the orbital-response Lagrangian
                                     (`mean_field_response.eps_chain_gradient`)
    B_bar through (P|mu nu)        -> the three-centre derivative integrals
    B_bar through V^(-1/2)         -> the two-centre derivative integrals

With C -> C (1 + kappa), dB[P] = kappa^T B[P] + B[P] kappa, so the
orbital-rotation gradient of sum B_bar . B is

    Y = sum_P B[P] (B_bar[P] + B_bar[P]^T)          (Y_rp = dE/dkappa_rp)

the same Y the ISDF chain forms as X_mo^T X_bar. Writing J[P] = C^T (P|mu nu) C
and R = V^(-1/2), B = R J, the integral branches are

    J_bar = R B_bar_s,   G3[m,n,P] = (C J_bar[P] C^T)[m,n]
    R_bar = B_bar_s . J  (contracted over pq),   V_bar from R = (V^(1/2))^-1

with B_bar_s the (p, q)-symmetric part of B_bar.

The factors are held whole (naux x nmo x nmo): the molecules this route is
built for (a few tens of atoms in a triple-zeta basis) hold B in about a
gigabyte.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import df as pyscf_df

from src.Base.basis.ri_fallback import paired_auxbasis
from src.Base.factorization.separable_ri import (metric_eigensystem,
                                                 metric_spectrum)
from src.gradients.isdf_adjoint_pieces import sqrtm_adjoint, two_centre_adjoint
from src.gradients.isdf_derivatives import one_fit_adjoint, three_centre_adjoint
from src.gradients.mean_field_response import (eps_chain_gradient,
                                               held_skeletons)


def df_auxbasis(mol, numerics):
    """The auxiliary basis the interaction is fitted in: the one the numerics
    name (`isdf.auxbasis`), else the basis's paired RI set -- the auxiliary
    basis the ISDF chain fits in, so that this factorization is that chain's
    limit on a complete grid."""
    isdf = numerics.isdf
    return isdf.auxbasis or paired_auxbasis(isdf.basis or mol.basis)


def inverse_metric_root(V):
    """V^(-1/2) over the spectrum `aux_metric_sqrt` keeps for V^(1/2)
    (`metric_spectrum`, the bare metric), so B = V^(-1/2) J is the gauge the
    ISDF fit's D carries."""
    entry = metric_eigensystem(V)
    w, U = entry['w'], entry['v']
    keep = metric_spectrum(w, False)
    Uk = U[:, keep]
    return (Uk / np.sqrt(w[keep])[None, :]) @ Uk.T


@dataclass(eq=False)
class DFFactors:
    """The density-fitted factors at one mean field.

    B: (naux, nmo, nmo), B[P] = sum_Q R[P,Q] J[Q], R = V^(-1/2).
    J: (naux, nmo, nmo), J[P] = C^T (P|mu nu) C.
    R, V: (naux, naux), the inverse root and the bare metric (P|Q).
    eps: the orbital energies; C: the orbitals; auxmol: the auxiliary molecule.
    """

    B: np.ndarray
    J: np.ndarray
    R: np.ndarray
    V: np.ndarray
    eps: np.ndarray
    C: np.ndarray
    auxmol: object

    @property
    def naux(self):
        return self.B.shape[0]


def df_factors(mol, mf, auxbasis):
    """`DFFactors` of the converged mean field `mf` at `mol`, fitted in
    `auxbasis`."""
    auxmol = pyscf_df.addons.make_auxmol(mol, auxbasis)
    C = np.asarray(mf.mo_coeff)
    ints = pyscf_df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1')
    nao, naux = mol.nao_nr(), auxmol.nao_nr()
    ints = ints.reshape(nao, nao, naux)
    # J[P] = C^T (P|mu nu) C, auxiliary-major
    half = np.einsum('mnP,nq->Pmq', ints, C, optimize=True)
    del ints
    J = np.einsum('mp,Pmq->Ppq', C, half, optimize=True)
    del half
    V = auxmol.intor('int2c2e', aosym='s1')
    R = inverse_metric_root(V)
    B = np.einsum('PQ,Qpq->Ppq', R, J, optimize=True)
    return DFFactors(B=B, J=J, R=R, V=V, eps=np.asarray(mf.mo_energy, float),
                     C=C, auxmol=auxmol)


def symmetric_part(B_bar):
    """The (p, q)-symmetric part of an adjoint on B, the only part B moves
    along (B[P] is symmetric)."""
    return 0.5 * (B_bar + np.swapaxes(B_bar, 1, 2))


def orbital_rotation_gradient(factors, B_bar):
    """Y_rp = dE/dkappa_rp of sum B_bar . B under C -> C (1 + kappa):
    sum_P B[P] (B_bar[P] + B_bar[P]^T)."""
    s = symmetric_part(B_bar)
    return 2.0 * np.einsum('Prq,Ppq->rp', factors.B, s, optimize=True)


def integral_gradient(mol, factors, B_bar):
    """(natm, 3) of sum B_bar . B through the three-centre integrals (P|mu nu)
    and the two-centre metric (P|Q) at fixed orbitals."""
    s = symmetric_part(B_bar)
    C, R = factors.C, factors.R
    # through J: J_bar = R^T B_bar_s, onto the AO pairs
    J_bar = np.einsum('QP,Qpq->Ppq', R, s, optimize=True)
    half = np.einsum('mp,Ppq->Pmq', C, J_bar, optimize=True)
    del J_bar
    G3 = np.einsum('Pmq,nq->mnP', half, C, optimize=True)
    del half
    g3 = three_centre_adjoint(mol, factors.auxmol, G3)
    del G3
    # through R = (V^(1/2))^-1: dR = -R d(V^(1/2)) R
    R_bar = np.einsum('Ppq,Qpq->PQ', s, factors.J, optimize=True)
    Vh_bar = -R.T @ R_bar @ R.T
    V_bar = sqrtm_adjoint(factors.V, Vh_bar)
    g2 = two_centre_adjoint(factors.auxmol, V_bar)
    return g3 + g2


def df_nuclear_gradient(mol, mf, factors, eps_bar, B_bar, *, numerics,
                        y_extra=None, g_extra=None, multiplier=None,
                        free=None):
    """(natm, 3) gradient from adjoints on (eps, B), with diagnostics: the
    orbital branch through the one Lagrangian every chain closes
    (`eps_chain_gradient`), the three- and two-centre branches here.

    eps_bar: the adjoint on the orbital energies (or a symmetric MO Fock
    partial). y_extra, g_extra: as `FactorChain.nuclear_gradient`'s -- an
    orbital-rotation gradient of a term that is no function of the factors,
    joining Y before the multiplier solve, and that term's own skeleton.
    multiplier: a `SolvedMultiplier` of a relaxed density of the same
    target. free: the pairs the multiplier solve solves (`eps_chain_gradient`).
    The assembly is one `one_fit_adjoint` window on `mf`, as the
    separable chain's: every skeleton channel a term held in it (the static
    Sigma_x - v_xc's grid term among them) is evaluated here.
    """
    y = orbital_rotation_gradient(factors, B_bar)
    if y_extra is not None:
        y = y + y_extra
    nocc = mol.nelectron // 2
    with one_fit_adjoint(mf) as pending:
        g_orb, diags = eps_chain_gradient(mf, eps_bar, nocc, Y_extra=y,
                                          numerics=numerics, pending=pending,
                                          multiplier=multiplier, free=free)
        g_orb = g_orb + held_skeletons(mf, pending)
        if g_extra is not None:
            g_orb = g_orb + g_extra
        g_orb = g_orb + pending.settle()
    g_int = integral_gradient(mol, factors, B_bar)
    grad = g_orb + g_int
    diags = dict(diags, numerics_identity=numerics.identity(),
                 translation_residual=float(np.abs(grad.sum(axis=0)).max()),
                 branch_orbital=float(np.abs(g_orb).max()),
                 branch_integrals=float(np.abs(g_int).max()))
    return grad, diags


#: The ways a density-fitted chain takes chi0: summed directly in imaginary
#: frequency (the route's own mode), or on the separable chain's time grid
#: (the mode an ISDF benchmark compares against, `df_space_time`).
CHI0_MODES = ('frequency', 'time_grid')


class DFFactorization:
    """The density-fitted factorization a chain is frozen on: the orbital
    and auxiliary basis and the way chi0 is taken, nothing placed. The
    auxiliary functions sit on the atoms, so a refreeze returns it as it is
    (`rebuilt_at`), and the factors at any geometry are `df_factors` of its
    mean field.

    It answers the fields a factor chain reads off its factorization
    (`factor_chain.factorization_field`): what a separable grid would hold
    (counts, radii, points, frames, layout) is None here.

    It holds the factors of the last mean field it was asked for
    (`factors_at`), so the two halves of a composed surface on one
    factorization read one B per geometry, as they read one ISDF fit."""

    sliced = False
    fit = None
    fit_block = None
    test_set = None
    counts = n_start = radii = pts_local = owner = frames = body = None
    M = layout = None
    pivots_grown = None
    runtime_radii = None

    def __init__(self, basis, auxbasis, chi0='frequency'):
        if chi0 not in CHI0_MODES:
            raise ValueError(f'chi0={chi0!r}: one of {CHI0_MODES}')
        self.basis, self.auxbasis, self.chi0 = basis, auxbasis, chi0
        # (mean field, its DFFactors), the last one asked for
        self._held = None

    def release_displaced(self, mol0, mf0):
        """Drop the factors held of a mean field other than the reference's
        (`FrozenFactorization.release_displaced` is the separable one's)."""
        if self._held is not None and self._held[0] is not mf0:
            self._held = None

    def release_rows(self, mf):
        """Drop the factors held of the mean field `mf`
        (`FrozenFactorization.release_rows` is the separable one's)."""
        if self._held is not None and self._held[0] is mf:
            self._held = None

    @classmethod
    def of(cls, mol, numerics, chi0='frequency'):
        isdf = numerics.isdf
        return cls(isdf.basis or mol.basis, df_auxbasis(mol, numerics), chi0)

    @property
    def direct(self):
        """chi0 summed directly in frequency (no time grid)."""
        return self.chi0 == 'frequency'

    @property
    def naux(self):
        return None

    def require_match(self, numerics):
        """Refuse numerics that name another auxiliary basis than this
        factorization fits in."""
        isdf = numerics.isdf
        if isdf.auxbasis is not None and isdf.auxbasis != self.auxbasis:
            raise ValueError(
                f'the density-fitted factorization fits in {self.auxbasis!r}; '
                f'the numerics name {isdf.auxbasis!r}')

    def rebuilt_at(self, mol):
        """Nothing is frozen at a geometry: the same factorization."""
        return self

    def held_at(self, mol):
        """Nothing is fitted at a geometry: the same factorization."""
        return self

    def can_grow(self):
        return False

    def settings(self):
        return (self.basis, self.auxbasis, self.chi0)

    def to_record(self):
        return {'kind': 'density_fitted', 'basis': self.basis,
                'auxbasis': self.auxbasis, 'chi0': self.chi0}

    @classmethod
    def from_record(cls, record):
        return cls(record['basis'], record['auxbasis'], record['chi0'])

    def auxmol(self, mol):
        return pyscf_df.addons.make_auxmol(mol, self.auxbasis)

    def factors(self, mol, mf):
        """`df_factors` of the converged mean field `mf` at `mol`."""
        return df_factors(mol, mf, self.auxbasis)

    def factors_at(self, mol, mf):
        """`factors` of `mf` at `mol`, held for the last mean field asked
        for: every chain on this factorization reads the same B."""
        if self._held is None or self._held[0] is not mf:
            self._held = (mf, self.factors(mol, mf))
        return self._held[1]
