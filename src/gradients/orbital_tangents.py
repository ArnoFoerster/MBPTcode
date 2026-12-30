"""First-order changes of the orbitals and the MO integrals along every nuclear
coordinate: the forward half the analytic Hessian needs beside each reverse
stage of the gradient.

Along a coordinate y the orbitals move as dC/dy = C U^y. The occupied-virtual
block of U^y solves the coupled-perturbed equations of the mean field: the
occupied-virtual Fock element stays zero,

    dF_ai = F^y_ai - S^y_ai eps_i + U_ai (eps_a - eps_i) + [C^T G(dD) C]_ai = 0,

with F^y the skeleton Fock derivative (pyscf's `make_h1` on the mean field's
own Hessian object: its exchange, exchange-correlation and fit) and G the
mean field's own response (`gen_response`). Every coordinate is solved
together (`Base.pyscf.cphf.solve_many`) at the run's tolerances, G taken on
all their densities in one build:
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
from typing import NamedTuple

import numpy as np
from pyscf import hessian as _pyscf_hessian  # registers mf.Hessian()
from pyscf.qmmm import itrf as qmmm_itrf
from pyscf.scf import hf as pyscf_hf
from pyscf.scf import uhf as pyscf_uhf

from src.Base.numerics.constants import (BYTES_PER_GB, DENSE_HESSIAN_MAX_GB,
                                         HESSIAN_DEGENERATE_ORBITAL_TOL)
from src.Base.numerics.numerics import required_numerics
from src.Base.pyscf import cphf
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.utils.parallel.shared_columns import in_step, shared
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


def rotated_fock(eps, U):
    """U^T F + F U of the canonical F = diag(eps)."""
    t = eps[:, None] * U
    return t + t.T


def density_responses(mf, U, response):
    """(k, norb, norb): C^T G(dD) C for the rotations U (k, norb, norb), the
    densities' responses taken in one build."""
    C, nocc = mf.mo_coeff, mf.mol.nelectron // 2
    dD = np.array([density_tangent(C, u, nocc) for u in U])
    return C.T @ np.asarray(response(dD)).reshape(dD.shape) @ C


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


def refuse_unsupported_mean_field(mf, what, held_operator=False,
                                  unrestricted=False):
    """Refuse a mean field the Hessian would differentiate only in part.

    Covered: a restricted closed-shell Hartree-Fock or Kohn-Sham reference
    (LDA, GGA, global and range-separated hybrids, the original Becke grid),
    exact, density fitted or ISDF-K, every AO kept as an orbital. Refused,
    each by name:
      * point charges or any other core Hamiltonian of the mean field's own:
        pyscf's Hessian knows only the bare one, so its second derivative
        would miss what the first derivative sees. held_operator: the caller
        differentiates the operator added to the bare core Hamiltonian
        itself (`solvated_hessian`), and the derivatives here are those at
        its fixed matrix over the atomic orbitals;
      * an open shell, fractional occupations, or fewer orbitals than AOs
        (a linear-dependence cut): the orbital rotations would not span the
        coefficients' change;
      * a mean field in a continuum, whose reaction field moves with the
        cavity;
      * a meta-GGA or a VV10 kernel.
    unrestricted: the caller differentiates a UHF or UKS reference in place
    of the restricted one (`properties.vcd`), under the same rules.
    """
    mol = mf.mol
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError(f'{what}: a mean field in a continuum is '
                                  'not differentiated twice')
    if isinstance(mf, qmmm_itrf.QMMM):
        raise NotImplementedError(f'{what}: point charges (QM/MM) are not '
                                  'differentiated twice')
    if (not held_operator and 'get_hcore' in vars(mf)
            or type(mf).get_hcore is not pyscf_hf.SCF.get_hcore):
        raise NotImplementedError(f'{what}: the mean field carries its own '
                                  'core Hamiltonian, which the second '
                                  'derivative does not see')
    C, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    if unrestricted:
        if not isinstance(mf, pyscf_uhf.UHF):
            raise NotImplementedError(f'{what}: {type(mf).__name__} is not a '
                                      'UHF or UKS object')
    elif C.ndim != 2 or occ.ndim != 1:
        raise NotImplementedError(f'{what}: restricted references only')
    if C.shape[-1] != mol.nao:
        raise NotImplementedError(
            f'{what}: {C.shape[-1]} orbitals for {mol.nao} AOs (a linear '
            'dependence was removed); the orbital rotations would not span '
            'the coefficients\' change')
    if not np.isin(occ, (0.0, 1.0 if unrestricted else 2.0)).all():
        raise NotImplementedError(
            f'{what}: ' + ('fractional occupations' if unrestricted
                           else 'closed-shell occupations only'))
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


class _NoSemilocal:
    """A pyscf `NumInt` whose functional has no semilocal part and keeps its
    exact-exchange fractions: pyscf's Hessian code then forms every term but
    the grid's."""

    def __init__(self, ni):
        self._ni = ni

    def __getattr__(self, name):
        return getattr(self._ni, name)

    def _xc_type(self, xc_code):
        return 'HF'


def grid_free_hessian(mf):
    """`full_response_hessian` of `pyscf_reference(mf)`, without the
    exchange-correlation grid terms: pyscf holds the grid in place, and the
    energy's moves with the atoms (`xc_grid_derivatives`)."""
    ref = pyscf_reference(mf)
    if is_kohn_sham(mf):
        ref = copy.copy(ref)
        ref._numint = _NoSemilocal(ref._numint)
    return full_response_hessian(ref)


def skeleton_fock_derivatives(mf):
    """([F^A (3, nao, nao) per atom], v^A (natm, 3, nao, nao) or None): dF/dR_A
    at fixed orbital coefficients and its exchange-correlation part, None on
    Hartree-Fock.

    pyscf's `make_h1` (its own exchange, fit and full auxiliary response)
    without its grid term, plus the moving grid's
    (`xc_grid_derivatives.potential_matrix_derivative`), the grid the energy
    and its force (`mean_field_skeleton_force`) stand on. The exchange pyscf
    does not differentiate, an ISDF-K mean field's and the long-range channel
    of a density-fitted one, is added from `exchange_derivatives`."""
    f1 = grid_free_hessian(mf).make_h1(mf.mo_coeff, mf.mo_occ)
    separate = separate_exchange_derivatives(mf)
    if separate is not None:
        f1 = [np.asarray(f) - 0.5 * k for f, k in zip(f1, separate[0])]
    if not is_kohn_sham(mf):
        return f1, None
    v1 = potential_matrix_derivative(mf.mol, mf.grids, mf._numint, mf.xc,
                                     mf.make_rdm1())
    return [f + v for f, v in zip(f1, v1)], v1


def orbital_rotations(mf, f1, numerics):
    """(U, R): the orbital rotations dC/dR_A = C U (natm, 3, norb, norb) and
    the densities' responses R = C^T G(dD) C, shaped alike; gauge and
    equation in the module docstring. f1: the skeleton Fock derivatives
    [(3, nao, nao) per atom]; numerics: the run's `Numerics`, whose
    multiplier tolerances set the solve."""
    required_numerics(numerics, 'orbital_rotations')
    mol = mf.mol
    C, eps = mf.mo_coeff, mf.mo_energy
    nocc = mol.nelectron // 2
    Co, Cv = C[:, :nocc], C[:, nocc:]
    response = mf.gen_response(hermi=1)
    diag = eps[nocc:, None] - eps[None, :nocc]

    def coupling(u_vo):
        P = Cv @ u_vo
        half = P @ Co.T
        dD = 2.0 * (half + half.transpose(0, 2, 1))
        return Cv.T @ np.asarray(response(dD)).reshape(dD.shape) @ Co

    def over_ranks(u_vo):
        return shared(lambda part: (coupling(part),), u_vo)[0]

    s1 = np.array([C.T @ overlap_derivative(mol, a) @ C
                   for a in range(mol.natm)]).reshape(-1, len(eps), len(eps))
    # the right-hand side: everything in dF_ai but U_ai's own terms
    U = -0.5 * s1
    U[:, nocc:, :nocc] = 0.0
    U[:, :nocc, nocc:] = -s1[:, :nocc, nocc:]
    rhs = -(C.T @ np.concatenate(f1) @ C + density_responses(mf, U, response)
            + np.array([rotated_fock(eps, u) for u in U]))[:, nocc:, :nocc]
    with in_step():
        rhs = lockstep(np.ascontiguousarray(rhs))
        u_vo = cphf.solve_many(over_ranks, diag, rhs, numerics)
    U[:, nocc:, :nocc] = u_vo
    U[:, :nocc, nocc:] -= u_vo.transpose(0, 2, 1)
    R = density_responses(mf, U, response)
    shape = (mol.natm, 3) + U.shape[1:]
    return U.reshape(shape), R.reshape(shape)


class FieldTangent(NamedTuple):
    """The orbitals' rotation U, the Fock matrix's tangent (diagonal) and its
    share C^T G(dD) C along a one-electron operator, (norb, norb) each."""

    rotation: np.ndarray
    fock: np.ndarray
    density_response: np.ndarray


class MOTangents:
    """The MO one-electron, Fock and two-electron tangents of one mean field,
    coordinate by coordinate (`along`), with the orbital rotations they use.

    eri_mo: the (pq|rs) the correlated energy reads; fit: None for exact
    integrals (tangent `eri_derivative`), or the `FittedIntegrals` they were
    fitted with (tangent `FittedIntegrals.eri_derivative`).

    rotations, fock, density_response: (natm, 3, norb, norb), U, dF and
    C^T G(dD) C along every coordinate; each is linear in the direction, so
    along any other one they are combinations. f1, v1:
    `skeleton_fock_derivatives`. is_canonical: whether the
    gauge is `canonical`'s, dF diagonal."""

    is_canonical = False

    def __init__(self, mf, eri_mo, numerics, fit=None, held_operator=False):
        self.fit, self.numerics = fit, numerics
        self.mf, self.mol = mf, mf.mol
        self.C = mf.mo_coeff
        self.nocc = self.mol.nelectron // 2
        self.eri_mo = eri_mo
        self.h_mo = self.C.T @ mf.get_hcore() @ self.C
        refuse_unsupported_mean_field(mf, 'MOTangents', held_operator)
        self.f1, self.v1 = skeleton_fock_derivatives(mf)
        self.rotations, self.density_response = orbital_rotations(
            mf, self.f1, numerics)
        self.fock = self._fock()
        self.response = mf.gen_response(hermi=1)
        self._hgen = one_electron_gradient(mf).hcore_generator(self.mol)

    def _fock(self):
        """dF (module docstring) in this gauge."""
        eps = self.mf.mo_energy
        return self.density_response + np.array([
            [self.C.T @ f @ self.C + rotated_fock(eps, U)
             for f, U in zip(f1, Us)]
            for f1, Us in zip(self.f1, self.rotations)])

    def along_fock(self, iatm):
        """[(U, None, None, dF_mo) for x, y, z]: the Fock tangent alone, no
        four-index work (the mean field's Hessian reads only this)."""
        return [(U, None, None, dF) for U, dF in zip(self.rotations[iatm],
                                                     self.fock[iatm])]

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
            out.append((U, dh, de, self.fock[iatm][x]))
        return out

    def along_vector(self, v):
        """(U, dh_mo, deri_mo, dF_mo) along one nuclear direction v (3 natm,
        Cartesian, atom-major): the coordinates' tangents combined, every
        one linear in the direction."""
        v = np.asarray(v, float).reshape(self.mol.natm, 3)
        if not np.any(v):
            raise ValueError('along_vector: a zero direction')
        C = self.C
        U = np.tensordot(v, self.rotations, axes=2)
        dh_ao = 0.0
        deri_ao = 0.0
        for iatm in range(self.mol.natm):
            if not np.any(v[iatm]):
                continue
            h = self._hgen(iatm)
            d = (eri_derivative(self.mol, iatm) if self.fit is None
                 else self.fit.eri_derivative(iatm))
            for x in range(3):
                if v[iatm, x] == 0.0:
                    continue
                dh_ao = dh_ao + v[iatm, x] * h[x]
                deri_ao = deri_ao + v[iatm, x] * d[x]
        dh = C.T @ dh_ao @ C + U.T @ self.h_mo + self.h_mo @ U
        de = mo_transform(deri_ao, C) + rotate_four(self.eri_mo, U)
        return U, dh, de, np.tensordot(v, self.fock, axes=2)

    def nuclear(self, v):
        """`FieldTangent` along the nuclear direction v (natm, 3)."""
        v = np.asarray(v, float)
        return FieldTangent(*(np.tensordot(v, t, axes=2) for t in (
            self.rotations, self.fock, self.density_response)))

    def field(self, q, what, canonical=True):
        """`FieldTangent` of a real symmetric one-electron operator q (nao,
        nao) in the core Hamiltonian, the nuclei at rest, in the canonical
        gauge; a degenerate pair of one side is refused as `canonical` does.
        canonical=False: no rotation inside either side, for a quantity of the
        density alone; `fock` is then not diagonal."""
        eps, nocc = self.mf.mo_energy, self.nocc
        same = (self._canonical_pairs(what) if canonical
                else np.zeros((len(eps), len(eps)), dtype=bool))
        Co, Cv = self.C[:, :nocc], self.C[:, nocc:]

        def coupling(u_vo):
            half = Cv @ u_vo @ Co.T
            dD = 2.0 * (half + half.transpose(0, 2, 1))
            return Cv.T @ np.asarray(self.response(dD)).reshape(dD.shape) @ Co

        h = self.C.T @ q @ self.C
        u = cphf.solve_many(coupling, eps[nocc:, None] - eps[None, :nocc],
                            -h[None, nocc:, :nocc], self.numerics)[0]
        U = np.zeros_like(h)
        U[nocc:, :nocc], U[:nocc, nocc:] = u, -u.T
        R = density_responses(self.mf, U[None], self.response)[0]
        gap = np.where(same, eps[:, None] - eps[None, :], 1.0)
        U = np.where(same, -(h + R) / gap, U)
        return FieldTangent(U, h + R + rotated_fock(eps, U), R)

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
        same = self._canonical_pairs(what)
        den = np.where(same, eps[:, None] - eps[None, :], 1.0)
        out = copy.copy(self)
        U = self.rotations
        s1 = -(U + U.transpose(0, 1, 3, 2))
        f = self.fock + 0.5 * (eps[:, None] + eps[None, :]) * s1
        out.rotations = np.where(same, (eps[None, :] * s1 - f) / den, U)
        # the rotation inside a side leaves the density, so its response
        out.fock = out._fock()
        out.is_canonical = True
        return out

    def _canonical_pairs(self, what):
        """(norb, norb) bool: the pairs of one side, whose rotation the
        canonical gauge sets; a degenerate one is refused."""
        eps = self.mf.mo_energy
        side = np.arange(len(eps)) < self.nocc
        same = ((side[:, None] == side[None, :])
                & ~np.eye(len(eps), dtype=bool))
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
        return same
