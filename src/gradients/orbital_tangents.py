"""First-order changes of the orbitals and the MO integrals along every nuclear
coordinate: the forward half the analytic Hessian needs beside each reverse
stage of the gradient.

Along a coordinate y the orbitals move as dC/dy = C U^y. The occupied-virtual
block of U^y solves the coupled-perturbed equations of the mean field: the
occupied-virtual Fock element stays zero,

    dF_ai = F^y_ai - S^y_ai eps_i + U_ai (eps_a - eps_i) + [C^T G(dD) C]_ai = 0,

with F^y the skeleton Fock derivative (pyscf's `make_h1` on the mean field's
own Hessian object: its exchange, exchange-correlation and fit) and G the
mean field's own response (`gen_response`). The solve is the code's one
orbital-response solve (`Base.pyscf.cphf.solve`) at the run's tolerances:
pyscf's `solve_mo1` stops at a residual of order 1e-7 whatever its tolerance,
which a second derivative cannot carry.

The occupied-occupied and virtual-virtual blocks are a gauge: here
U_ij = -S^y_ij / 2 and U_ab = -S^y_ab / 2, and U_ia = -S^y_ia - U_ai keeps the
orbitals orthonormal. Every energy the Hessian differentiates is invariant
under rotations inside the occupied and inside the virtual space, so any
gauge gives the same second derivative; the price is that the Fock matrix's
tangent is not diagonal, and every tangent below works with a general F.

    dh_pq    = (C^T h^y C)_pq + (U^T h + h U)_pq
    d(pq|rs) = (pq|rs)^y + sum_t U_tp (tq|rs) + U_tq (pt|rs) + U_tr (pq|ts)
                                             + U_ts (pq|rt)
    dF_pq    = (C^T F^y C)_pq + (U^T F + F U)_pq + [C^T G(dD) C]_pq

with (pq|rs)^y the skeleton derivative: the AO integrals differentiated at
fixed orbital coefficients, and dD = 2 (C U_o Co^T + Co U_o^T C^T) the density's
tangent. This is the four-index route: every two-electron tensor is norb^4
per coordinate, which is what decides how far it goes.
"""
import copy

import numpy as np
from pyscf import hessian as _pyscf_hessian  # registers mf.Hessian()
from pyscf.qmmm import itrf as qmmm_itrf
from pyscf.scf import hf as pyscf_hf

from src.Base.numerics.constants import (BYTES_PER_GB, DENSE_HESSIAN_MAX_GB,
                                         HESSIAN_DEGENERATE_ORBITAL_TOL)
from src.Base.numerics.numerics import required_numerics
from src.Base.pyscf import cphf
from src.gradients.exchange_derivatives import (
    pyscf_reference, separate_exchange_derivatives)
from src.gradients.one_electron import one_electron_gradient
from src.gradients.xc_grid_derivatives import potential_matrix_derivative


def overlap_derivative(mol, iatm):
    """(3, nao, nao): dS/dR_A for the atom's three Cartesian directions."""
    s1 = -mol.intor('int1e_ipovlp', comp=3)
    p0, p1 = mol.aoslice_by_atom()[iatm, 2:]
    ds = np.zeros((3, mol.nao, mol.nao))
    ds[:, p0:p1, :] += s1[:, p0:p1, :]
    ds[:, :, p0:p1] += s1[:, p0:p1, :].transpose(0, 2, 1)
    return ds


def eri_derivative(mol, iatm):
    """(3, nao, nao, nao, nao): d(ab|cd)/dR_A at fixed coefficients.

    pyscf's int2e_ip1 is (grad a b|cd) with the gradient on the electron,
    minus the nuclear one; the four index positions an AO of the atom can
    sit in are its four permutations."""
    nbas, nao = mol.nbas, mol.nao
    sh0, sh1, p0, p1 = mol.aoslice_by_atom()[iatm]
    blk = -mol.intor('int2e_ip1', comp=3,
                     shls_slice=(sh0, sh1, 0, nbas, 0, nbas, 0, nbas))
    j = np.zeros((3, nao, nao, nao, nao))
    j[:, p0:p1] = blk.reshape(3, p1 - p0, nao, nao, nao)
    return (j + j.transpose(0, 2, 1, 3, 4) + j.transpose(0, 3, 4, 1, 2)
            + j.transpose(0, 3, 4, 2, 1))


def mo_transform(t_ao, C):
    """(pq|rs) in the MO basis of C from an AO four-index tensor."""
    t = np.tensordot(t_ao, C, axes=(0, 0))          # b c d p
    t = np.tensordot(t, C, axes=(0, 0))             # c d p q
    t = np.tensordot(t, C, axes=(0, 0))             # d p q r
    return np.tensordot(t, C, axes=(0, 0))          # p q r s


def rotate_four(t, U):
    """sum_t U_tp t_tqrs + ... over the four positions: the change of an MO
    four-index tensor when every orbital moves by C U."""
    return (np.einsum('tp,tqrs->pqrs', U, t, optimize=True)
            + np.einsum('tq,ptrs->pqrs', U, t, optimize=True)
            + np.einsum('tr,pqts->pqrs', U, t, optimize=True)
            + np.einsum('ts,pqrt->pqrs', U, t, optimize=True))


def density_tangent(C, U, nocc):
    """dD = 2 (C U_o Co^T + Co U_o^T C^T): the closed-shell density's change
    when the orbitals move by C U (U_o its occupied columns)."""
    Co = C[:, :nocc]
    P = C @ U[:, :nocc]
    return 2.0 * (P @ Co.T + Co @ P.T)


def fock_tangent(mf, U, f1_ao, response):
    """dF in the MO basis (module docstring): the skeleton Fock derivative
    f1_ao, the rotation of the canonical Fock and the density's response."""
    C, eps = mf.mo_coeff, mf.mo_energy
    nocc = mf.mol.nelectron // 2
    F = np.diag(eps)
    dD = density_tangent(C, U, nocc)
    return C.T @ f1_ao @ C + U.T @ F + F @ U + C.T @ response(dD) @ C


def full_response_hessian(mf):
    """mf's own pyscf Hessian object; on a density-fitted mean field with the
    auxiliary basis's full response (pyscf's default keeps part of it), so
    its derivatives are those of the fitted energy the mean field reports."""
    hobj = mf.Hessian()
    if hasattr(hobj, 'auxbasis_response'):
        hobj.auxbasis_response = 2
    return hobj


def is_kohn_sham(mf):
    """Whether mf carries an exchange-correlation functional on a grid."""
    return hasattr(mf, 'xc') and mf._numint._xc_type(mf.xc) != 'HF'


def refuse_unsupported_mean_field(mf, what):
    """Refuse a mean field the Hessian would differentiate only in part.

    Covered: a restricted closed-shell Hartree-Fock or Kohn-Sham reference
    (LDA, GGA, global and range-separated hybrids, the original Becke grid),
    exact, density fitted or ISDF-K, every AO kept as an orbital. Refused,
    each by name:
      * point charges or any other core Hamiltonian of the mean field's own:
        pyscf's Hessian knows only the bare one, so its second derivative
        would miss what the first derivative sees;
      * an open shell, fractional occupations, or fewer orbitals than AOs
        (a linear-dependence cut): the orbital rotations would not span the
        coefficients' change;
      * a mean field in a continuum, whose reaction field moves with the
        cavity;
      * a meta-GGA or a VV10 kernel.
    """
    mol = mf.mol
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError(f'{what}: a mean field in a continuum is '
                                  'not differentiated twice')
    if isinstance(mf, qmmm_itrf.QMMM):
        raise NotImplementedError(f'{what}: point charges (QM/MM) are not '
                                  'differentiated twice')
    if ('get_hcore' in vars(mf)
            or type(mf).get_hcore is not pyscf_hf.SCF.get_hcore):
        raise NotImplementedError(f'{what}: the mean field carries its own '
                                  'core Hamiltonian, which the second '
                                  'derivative does not see')
    C, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    if C.ndim != 2 or occ.ndim != 1:
        raise NotImplementedError(f'{what}: restricted references only')
    if C.shape[1] != mol.nao:
        raise NotImplementedError(
            f'{what}: {C.shape[1]} orbitals for {mol.nao} AOs (a linear '
            'dependence was removed); the orbital rotations would not span '
            'the coefficients\' change')
    if not np.all((occ == 0.0) | (occ == 2.0)):
        raise NotImplementedError(f'{what}: closed-shell occupations only')
    if not hasattr(mf, 'xc'):
        return
    if is_kohn_sham(mf) and mf._numint._xc_type(mf.xc) not in ('LDA', 'GGA'):
        raise NotImplementedError(f'{what}: {mf.xc!r} is not LDA or GGA')
    if mf.do_nlc():
        raise NotImplementedError(f'{what}: {mf.xc!r} carries VV10')


def refuse_oversized(mol, what, budget_gb=DENSE_HESSIAN_MAX_GB):
    """Refuse a dense Hessian whose four-index first derivatives of every
    atom (3 natm nao^4 doubles) and a few four-index temporaries would pass
    `budget_gb`."""
    need = (3 * mol.natm + 8) * mol.nao ** 4 * 8 / BYTES_PER_GB
    if need > budget_gb:
        raise MemoryError(
            f'{what}: about {need:.1f} GB of four-index tensors for {mol.natm} '
            f'atoms and {mol.nao} AOs, above the {budget_gb:g} GB this dense '
            'route allows (DENSE_HESSIAN_MAX_GB)')


def skeleton_fock_derivatives(mf):
    """[F^A (3, nao, nao) per atom]: dF/dR_A at fixed orbital coefficients.

    pyscf's `make_h1` (its own exchange, fit and full auxiliary response),
    with its exchange-correlation term taken on a grid held in place; on a
    Kohn-Sham mean field that term is replaced by the moving grid's
    (`xc_grid_derivatives.potential_matrix_derivative`), the grid the energy and its
    force (`mean_field_skeleton_force`) are evaluated on. The exchange pyscf
    does not differentiate, an ISDF-K mean field's and the long-range channel
    of a density-fitted one, is added from `exchange_derivatives`."""
    f1 = full_response_hessian(pyscf_reference(mf)).make_h1(mf.mo_coeff,
                                                            mf.mo_occ)
    separate = separate_exchange_derivatives(mf)
    if separate is not None:
        f1 = [np.asarray(f) - 0.5 * k for f, k in zip(f1, separate[0])]
    if not is_kohn_sham(mf):
        return f1
    D = mf.make_rdm1()
    args = (mf.mol, mf.grids, mf._numint, mf.xc, D)
    shift = (potential_matrix_derivative(*args, moving=True)
             - potential_matrix_derivative(*args, moving=False))
    return [f + d for f, d in zip(f1, shift)]


def orbital_rotations(mf, numerics):
    """([U (3, norb, norb) per atom], [F^y_ao (3, nao, nao) per atom]):
    dC/dR_A = C U, gauge and equation in the module docstring; numerics the
    run's `Numerics`, whose multiplier tolerances set the solves."""
    required_numerics(numerics, 'orbital_rotations')
    mol = mf.mol
    C, eps = mf.mo_coeff, mf.mo_energy
    nocc = mol.nelectron // 2
    Co, Cv = C[:, :nocc], C[:, nocc:]
    refuse_unsupported_mean_field(mf, 'orbital_rotations')
    response = mf.gen_response(hermi=1)
    f1 = skeleton_fock_derivatives(mf)
    diag = eps[nocc:, None] - eps[None, :nocc]

    def coupling(u_vo):
        P = Cv @ u_vo
        dD = 2.0 * (P @ Co.T + Co @ P.T)
        return Cv.T @ response(dD) @ Co

    rotations = []
    for iatm in range(mol.natm):
        s1 = np.einsum('up,xuv,vq->xpq', C, overlap_derivative(mol, iatm), C)
        U = -0.5 * s1
        for x in range(3):
            # the right-hand side: everything in dF_ai but U_ai's own terms
            u0 = U[x].copy()
            u0[nocc:, :nocc] = 0.0
            u0[:nocc, nocc:] = -s1[x, :nocc, nocc:]
            rhs = -fock_tangent(mf, u0, f1[iatm][x], response)[nocc:, :nocc]
            u_vo = cphf.solve(coupling, diag, rhs, numerics)
            U[x, nocc:, :nocc] = u_vo
            U[x, :nocc, nocc:] = -s1[x, :nocc, nocc:] - u_vo.T
        rotations.append(U)
    return rotations, f1


class MOTangents:
    """The MO one-electron, Fock and two-electron tangents of one mean field,
    coordinate by coordinate (`along`), with the orbital rotations they use.

    eri_mo: the (pq|rs) the correlated energy reads; fit: None for exact
    integrals (tangent `eri_derivative`), or the `FittedIntegrals` they were
    fitted with (tangent `FittedIntegrals.eri_derivative`)."""

    def __init__(self, mf, eri_mo, numerics, fit=None):
        self.fit = fit
        self.mf, self.mol = mf, mf.mol
        self.C = mf.mo_coeff
        self.nocc = self.mol.nelectron // 2
        self.eri_mo = eri_mo
        self.h_mo = self.C.T @ mf.get_hcore() @ self.C
        self.rotations, self.f1 = orbital_rotations(mf, numerics)
        self.response = mf.gen_response(hermi=1)
        self._hgen = one_electron_gradient(mf).hcore_generator(self.mol)

    def along_fock(self, iatm):
        """[(U, None, None, dF_mo) for x, y, z]: the Fock tangent alone, no
        four-index work (the mean field's Hessian reads only this)."""
        return [(U, None, None,
                 fock_tangent(self.mf, U, self.f1[iatm][x], self.response))
                for x, U in enumerate(self.rotations[iatm])]

    def along(self, iatm):
        """[(U, dh_mo, deri_mo, dF_mo) for x, y, z] of atom iatm."""
        C = self.C
        dh_ao = self._hgen(iatm)
        deri_ao = (eri_derivative(self.mol, iatm) if self.fit is None
                   else self.fit.eri_derivative(iatm))
        out = []
        for x in range(3):
            U = self.rotations[iatm][x]
            dh = C.T @ dh_ao[x] @ C + U.T @ self.h_mo + self.h_mo @ U
            de = mo_transform(deri_ao[x], C) + rotate_four(self.eri_mo, U)
            dF = fock_tangent(self.mf, U, self.f1[iatm][x], self.response)
            out.append((U, dh, de, dF))
        return out

    def along_vector(self, v):
        """(U, dh_mo, deri_mo, dF_mo) along one nuclear direction v (3 natm,
        Cartesian, atom-major): the coordinates' tangents combined, every
        one linear in the direction."""
        v = np.asarray(v, float).reshape(self.mol.natm, 3)
        if not np.any(v):
            raise ValueError('along_vector: a zero direction')
        C = self.C
        nmo = C.shape[1]
        U = np.zeros((nmo, nmo))
        dh_ao = 0.0
        deri_ao = 0.0
        f1 = 0.0
        for iatm in range(self.mol.natm):
            if not np.any(v[iatm]):
                continue
            h = self._hgen(iatm)
            d = (eri_derivative(self.mol, iatm) if self.fit is None
                 else self.fit.eri_derivative(iatm))
            for x in range(3):
                if v[iatm, x] == 0.0:
                    continue
                U = U + v[iatm, x] * self.rotations[iatm][x]
                dh_ao = dh_ao + v[iatm, x] * h[x]
                deri_ao = deri_ao + v[iatm, x] * d[x]
                f1 = f1 + v[iatm, x] * self.f1[iatm][x]
        dh = C.T @ dh_ao @ C + U.T @ self.h_mo + self.h_mo @ U
        de = mo_transform(deri_ao, C) + rotate_four(self.eri_mo, U)
        dF = fock_tangent(self.mf, U, f1, self.response)
        return U, dh, de, dF

    def canonical(self, what):
        """The same tangents in the canonical gauge: the occupied-occupied
        and virtual-virtual blocks of every U chosen so that the Fock
        matrix stays diagonal along each coordinate,

            U_pq = (eps_q S^y_pq - f_pq) / (eps_p - eps_q),   U_pp = -S^y_pp / 2,

        f_pq the Fock tangent's part without U's own terms (module
        docstring). A target defined on the canonical orbitals (diagonal
        quasiparticle roots) is not invariant under those rotations, so its
        tangent needs this gauge; the occupied-virtual blocks are
        unchanged. A pair of one side closer than
        HESSIAN_DEGENERATE_ORBITAL_TOL has no canonical rotation and is
        refused (what: the caller, for the message)."""
        eps = self.mf.mo_energy
        nocc = self.nocc
        norb = len(eps)
        side = np.arange(norb) < nocc
        same = (side[:, None] == side[None, :]) & ~np.eye(norb, dtype=bool)
        gap = eps[:, None] - eps[None, :]
        close = same & (np.abs(gap) < HESSIAN_DEGENERATE_ORBITAL_TOL)
        if close.any():
            p, q = (int(k) for k in np.argwhere(np.triu(close))[0])
            raise ValueError(
                f'{what}: orbitals {p} and {q} are degenerate within '
                f'{abs(gap[p, q]):.3e} Ha; a target defined on the canonical '
                f'orbitals (the quasiparticle roots) has no canonical '
                f'rotation between them, so its Hessian is not defined '
                f'without a rule invariant under that rotation')
        den = np.where(same, gap, 1.0)
        out = copy.copy(self)
        out.rotations = []
        for iatm, Us in enumerate(self.rotations):
            new = Us.copy()
            for x, U in enumerate(Us):
                s1 = -(U + U.T)
                dF = fock_tangent(self.mf, U, self.f1[iatm][x], self.response)
                f = dF + 0.5 * (eps[:, None] + eps[None, :]) * s1
                Uc = (eps[None, :] * s1 - f) / den
                new[x] = np.where(same, Uc, U)
            out.rotations.append(new)
        return out
