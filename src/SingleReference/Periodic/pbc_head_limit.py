"""The q -> 0 head of the screened interaction from its values at the small transfers of a mesh.

At small q the inverse dielectric function of a three-dimensional insulator is eps^-1_00(q) -> 1 / (n.eps.n), n = q / |q|, with
the dielectric tensor eps. What a sum over the mesh misses at q = 0 is the integral minus the sum, over all q + G, of the
singular kernel: the Madelung constant chi of the supercell for 4 pi / q^2, and for 4 pi / (q.eps.q), with q' = eps^(1/2) q,

    chi_eps = det(eps)^(-1/2) chi(supercell vectors times eps^(-1/2)).

chi_eps = chi / eps for an isotropic eps. Otherwise it depends on the shape of the supercell, and no average of 1 / (n.eps.n) over
directions times chi gives it. Here eps^-1_00 is written as

    eps^-1_00(q) - 1 = a_0 + sum_m a_m n.E_m.n + b |q|^2

with E_m the traceless symmetric tensors that the point group of the crystal leaves unchanged: none in a cubic crystal, one with a
single axis of order three or more, up to five without symmetry. Then

    chi_eps - chi = chi a_0 + sum_m T_m a_m,    T_m = -d chi_(1 + s E_m) / ds at s = 0,

linear in the data, so each transfer has one weight (Ha) at every frequency. What is left out is the part of 1 / (n.eps.n)
beyond the second order in n, small unless eps differs strongly between the directions, as in layered crystals.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.pbc.df.ft_ao import ft_aopair_kpts
from pyscf.pbc.symm.space_group import SPGElement
from pyscf.pbc.tools import madelung

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, PBC_HEAD_AMPLIFICATION_MAX, PBC_HEAD_IMAGE_TOL,
                                         PBC_HEAD_SHELL_TOL, PBC_HEAD_STRAIN_STEP, PBC_HEAD_VACUUM_MAX)
from src.SingleReference.Periodic.pbc_rpa_damping import empty_height
from src.SingleReference.Periodic.pbc_symmetry import crystal_operations


class PeriodicHeadMissing(RuntimeWarning):
    """The exchange carries the Madelung constant and the screened interaction has no q -> 0 head."""


class HeadOfAStack(RuntimeWarning):
    """The q -> 0 head of a slab or wire in a three-dimensional cell is that of the periodic stack."""


def warn_of_vacuum(cell):
    """Flags a slab or a wire in a three-dimensional cell: along one or two of the lattice directions, not all three, a stretch
    beyond PBC_HEAD_VACUUM_MAX is empty. The head is then right for the stack of all images, whose dielectric tensor
    depends on the vacuum, and not for one layer. A molecule in a box, empty along all three, tends to its own limit, eps = 1."""
    empty = np.array([empty_height(cell, axis) for axis in range(3)])
    wide = np.flatnonzero(empty > PBC_HEAD_VACUUM_MAX)
    if 0 < len(wide) < 3:
        flag('pbc_head_vacuum',
             f'the q -> 0 head for a cell with {BOHR_TO_ANGSTROM * empty[wide].max():.1f} A of vacuum along lattice direction(s) '
             f'{", ".join(str(axis) for axis in wide)}: it is that of the periodic stack, whose dielectric constant depends on '
             'the vacuum, and not that of one slab or wire. Use a cell of lower dimension with a kernel of its own.', HeadOfAStack)


def minimal_transfers(cell, kpts, rotations):
    """The transfers kpts - kpts[0], each at a shortest periodic image, the images of a star being those of its first transfer.

    At the zone boundary several images are equally short, and unless an operation of the crystal joins them eps^-1_00 differs
    between them. So the first transfer q of a star takes one of them, and S q the image S applied to it, for S of
    `rotations` (`crystal_rotations`) that map the k-points onto themselves, and for -1, under which eps^-1_00 never changes.
    Then a value may stand for its star, whichever part of this group a route uses."""
    kpts, b = np.asarray(kpts), cell.reciprocal_vectors()
    scaled = np.linalg.inv(b)

    def lattice_shift(vectors, points):
        """(index of the point each vector equals up to a reciprocal lattice vector, that vector (integers), found)"""
        shift = (vectors[:, None] - points[None]) @ scaled
        whole = np.round(shift)
        off = np.abs(shift - whole).max(axis=2)
        at = np.argmin(off, axis=1)
        rows = np.arange(len(vectors))
        return at, whole[rows, at], off[rows, at] < PBC_HEAD_IMAGE_TOL

    on_mesh = [R for R in rotations if any(lattice_shift(sign * kpts @ R.T, kpts)[2].all() for sign in (1.0, -1.0))]
    group = np.array([np.eye(3)] + on_mesh)
    group = np.concatenate([group, -group])
    shifts = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)]) @ b
    q = kpts - kpts[0]
    images = q[:, None, :] + shifts[None]
    length = np.linalg.norm(images, axis=2)
    out = images[np.arange(len(q)), np.argmax(length <= (1.0 + PBC_HEAD_SHELL_TOL) * length.min(axis=1, keepdims=True), axis=1)]
    chosen = np.zeros(len(q), dtype=bool)
    for i in range(len(q)):
        if chosen[i]:
            continue
        for k, shift, found in zip(*lattice_shift(group @ out[i], q)):         # the identity comes first
            if found and not chosen[k]:
                out[k], chosen[k] = q[k] + shift @ b, True
    return out


def anisotropic_madelung(cell, kpts, eps):
    """The Madelung constant (Ha) of the mesh for the kernel 4 pi / (q.eps.q), eps a positive symmetric 3 x 3 tensor."""
    value, axes = np.linalg.eigh(eps)
    other = cell.copy(deep=False)
    other.a, other.unit = cell.lattice_vectors() @ (axes / np.sqrt(value)) @ axes.T, 'B'
    return float(madelung(other, other.get_abs_kpts(cell.get_scaled_kpts(kpts)))) / np.sqrt(np.prod(value))


def invariant_tensors(rotations):
    """(m, 3, 3) orthonormal basis of the traceless symmetric tensors E = R E R^T for all of the Cartesian rotations."""
    E = np.zeros((5, 3, 3))
    for m, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        E[m, i, j] = E[m, j, i] = np.sqrt(0.5)
    E[3] = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    E[4] = np.diag([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
    # the group average is a projector: its eigenvalues are 0 and 1
    average = np.einsum('aij,sik,bkl,sjl->ab', E, rotations, E, rotations, optimize=True) / len(rotations)
    value, vec = np.linalg.eigh(0.5 * (average + average.T))
    return np.einsum('am,aij->mij', vec[:, value > 0.5], E)


def crystal_rotations(cell):
    """(n, 3, 3) the different Cartesian rotations in the operations of the space group, those with a translation included."""
    return np.array([SPGElement(r).a2r(cell).rot for r in crystal_operations(cell, translations=True)], dtype=float)


def shell_index(length):
    """0, 1, ... for each length, by increasing length: one shell holds lengths that differ from the next by less than
    PBC_HEAD_SHELL_TOL of it, as in the star of a crystal that has its symmetry only to a few decimals."""
    order = np.argsort(length, kind='stable')
    steps = np.diff(length[order]) > PBC_HEAD_SHELL_TOL * length[order][1:]
    out = np.zeros(len(length), dtype=int)
    out[order[1:]] = np.cumsum(steps)
    return out


def fit_weights(qvec, shells, tensors):
    """(a_0, a_m), (1 + m, nk): the weights of the transfers in the least-squares coefficients of the fit of the module docstring.

    Over the `shells` smallest |q| shells (`shell_index`; one shell without `tensors`: its mean), and as many more as it takes
    until the transfers determine every coefficient and the weights of none add up to more than PBC_HEAD_AMPLIFICATION_MAX in
    absolute value, by which they multiply what is not of the form of the fit; ValueError if all shells together do not."""
    qnorm = np.linalg.norm(qvec, axis=1)
    nonzero = np.flatnonzero(qnorm > 1e-10)
    shell = shell_index(qnorm[nonzero])
    available, shortest = shell.max() + 1, np.round(qnorm[nonzero].min(), 8)
    out = np.zeros((1 + len(tensors), len(qvec)))
    for count in range(min(shells, available), available + 1):
        use = nonzero[shell < count]
        if not len(tensors):
            if count == 1:
                out[0, use] = 1.0 / len(use)
                return out
            A = np.stack([np.ones(len(use)), qnorm[use] ** 2], axis=1)
            weights = np.linalg.lstsq(A, np.eye(len(use)), rcond=None)[0][0]
            if np.abs(weights).sum() <= PBC_HEAD_AMPLIFICATION_MAX:
                out[0, use] = weights
                return out
            continue
        n = qvec[use] / qnorm[use, None]
        A = np.column_stack([np.ones(len(use)), np.einsum('qi,mij,qj->qm', n, tensors, n), (qnorm[use] / shortest) ** 2])
        weights, _, rank, _ = np.linalg.lstsq(A, np.eye(len(use)), rcond=1e-8)
        size = max(np.abs(weights[0]).sum(), np.linalg.norm(weights[1:-1], axis=0).sum())
        if rank == A.shape[1] and size <= PBC_HEAD_AMPLIFICATION_MAX:
            out[:, use] = weights[:-1]
            return out
    if not len(tensors):
        raise ValueError('the q -> 0 head: the lengths of the transfers of this k-mesh are too close to one another for a fit in '
                         '|q|^2. Use a k-mesh with more even divisions')
    raise ValueError(
        'the q -> 0 head: this k-mesh does not determine the dielectric function along every direction of a crystal that is '
        'not cubic. It needs more than one k-point along each reciprocal lattice vector, and more divisions where they are '
        'few, above all in the plane of a layered crystal')


def plane_wave_pairs(cell, kpts_to, qv):
    """(nk, nao, nao): int e^{-iqr} phi_k^* phi_{k+q} over one cell for the k-points `kpts_to` = k + q, q at its image qv.
    k + q - qv equals k up to a reciprocal lattice vector, which leaves a Bloch orbital as it is."""
    return ft_aopair_kpts(cell, np.zeros((1, 3)), q=qv, kptjs=kpts_to)[:, 0]


def inverse_dielectric(coulomb, Pi, screened):
    """eps^-1_00(q) - 1 = v_q [Pi_00 + Pi_0P W_PQ Pi_Q0] at every frequency, from the polarizabilities Pi (nw, n + 1, n + 1) of
    a transfer with the G = 0 plane wave as their last factor. coulomb: v_q = 4 pi / (V q^2). screened(m, x): the
    screened interaction W of the other factors at frequency m times the vector x."""
    out = np.empty(len(Pi), dtype=complex)
    for m, p in enumerate(Pi):
        out[m] = p[-1, -1] + p[-1, :-1] @ screened(m, p[:-1, -1])
    return coulomb * out


def in_range(eps_inverse):
    """The static eps^-1_00(q -> 0) of an insulator, its mean over the directions as the fit gives it (`HeadLimit.average`), or a
    refusal: outside (0, 1) the transfers of the mesh are too long for the fit, and the head with it is no correction."""
    if not 0.0 < eps_inverse < 1.0:
        raise RuntimeError(f'extrapolated eps^-1_00(q -> 0) = {eps_inverse:.4f} is outside (0, 1); the mesh is too coarse')
    return eps_inverse


@dataclass
class HeadLimit:
    """How eps^-1_00(q) - 1 at the transfers of a mesh gives the q -> 0 head.

    madelung: chi of the exchange (Ha), negative for a very long supercell.
    average: (nk,) weights of a_0, the mean of eps^-1_00(q -> 0) - 1 over the directions.
    shift: (nk,) weights (Ha) of chi_eps - chi, the head of the screened minus that of the bare interaction.
    qvec, qnorm: the image of each transfer its value has to be taken at (`minimal_transfers`), and its length."""
    qvec: np.ndarray
    qnorm: np.ndarray
    madelung: float
    average: np.ndarray
    shift: np.ndarray


def head_limit(cell, kpts, shells):
    """The `HeadLimit` of a three-dimensional cell; `shells` as in `fit_weights`. In a cubic one shift = madelung * average."""
    if cell.dimension != 3:
        raise NotImplementedError('the q -> 0 head is that of a three-dimensional cell')
    if len(kpts) < 2:
        raise ValueError('the q -> 0 head is extrapolated from nonzero transfers; one k-point has none')
    warn_of_vacuum(cell)
    rotations = crystal_rotations(cell)
    qvec = minimal_transfers(cell, kpts, rotations)
    tensors = invariant_tensors(rotations)
    weights = fit_weights(qvec, shells, tensors)
    chi = float(madelung(cell, np.asarray(kpts)))
    shift, h = chi * weights[0], PBC_HEAD_STRAIN_STEP
    for E, a in zip(tensors, weights[1:]):
        # the four-point derivative: the error of the step is of fourth order
        far, near = (anisotropic_madelung(cell, kpts, np.eye(3) + s * E) - anisotropic_madelung(cell, kpts, np.eye(3) - s * E)
                     for s in (2.0 * h, h))
        shift = shift - (8.0 * near - far) / (12.0 * h) * a
    return HeadLimit(qvec, np.linalg.norm(qvec, axis=1), chi, weights[0], shift)
