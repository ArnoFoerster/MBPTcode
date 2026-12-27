"""
Point-group and time-reversal symmetry of a Gamma-centred k-mesh, for every
k-point route that sums over momentum transfers (`pbc_scgw`, `pbc_dlin`).

An operation S = {R|t} of the crystal (or R followed by time reversal) maps
the Bloch AOs at k onto those at Sk by a unitary U(S, k), so a one-body
quantity of a symmetric state obeys

    A^{Sk} = U(S, k) A^k U(S, k)^dagger           (conjugated for time reversal)

and the same holds for the share X_q^k of any transfer q in a sum over q of
products of covariant factors (Sigma^k = sum_q X_q^k, K^k = sum_q K_q^k):
X_{Sq}^{Sk} = U X_q^k U^dagger. Summing only the irreducible transfers qbar,
each weighted by its star, and averaging the result over the group gives the
full sum exactly,

    sum_q X_q = (1/|G|) sum_S R_S [ sum_qbar |star(qbar)| X_qbar ],

because each q of a star is reached |G|/|star| times. A scalar of q (an RPA
energy, the dielectric head) needs only the weighted sum over qbar.

The operations are those of the space group without a translation
(`operations_to_tolerance`; those of the cell's own `lattice_symmetry` where it
was built with one), plus time reversal when they have no inversion, restricted
to those mapping the mesh onto itself; U(S, k) is pyscf's Wigner-D rotation of
each atom's shells times the Bloch phase of the lattice vector the atom lands
on. Every operation is checked on the overlap, S^{Sk} = U S^k U^dagger. One that
a crystal has only nearly, as a relaxed structure printed to a few decimals,
fails it and is left out with a flag, and the others are used as far as they
make a group. One that fails on a crystal that has it is an error.

The transfers are the k-points relative to the first one
(`get_momentum_transfer_map`). On a Gamma-centred mesh they are the k-points,
and the group acts on both alike. Time reversal alone (`time_reversal_only`)
also serves a mesh without Gamma, where the index of -q among the transfers is
not that of -k among the k-points. The trivial group (identity only) makes
every symmetric route its plain form.
"""
from itertools import product

import numpy as np

from pyscf.pbc.lib.kpts import map_k_points_fast
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.pbc.symm.space_group import SYMPREC, SPGElement
from pyscf.pbc.symm.symmetry import _get_phase, _get_rotation_mat, make_Dmats

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import KMESH_OVERLAP_SLOPE, KMESH_ROTATION_TOL, KMESH_SYMMETRY_TOL
from src.Base.utils.parallel.mpi_grid import allgather_rows, contiguous_block, current_comm


class KMeshSymmetryReduced(RuntimeWarning):
    """A crystal has some symmetry operations only nearly, and the k-mesh group does without them."""


def minus_transfer(cell, kpts):
    """The index of -q for every transfer q = kpts[i] - kpts[0]."""
    kpts = np.asarray(kpts)
    return conj_mapping(cell, kpts - kpts[0])


def closed_group(R):
    """The rotations of R, (n, 3, 3) integers with the identity among them, that make a group, in their order: all of them where
    they do. Of a crystal that has a symmetry only to about the tolerance of the search, R can hold an operation without its
    square. A rotation then joins those before it if R holds every product that it brings."""
    held = {tuple(r) for r in R.reshape(-1, 9)}

    def generated(G):
        while True:
            products = np.unique((G[:, None] @ G[None]).reshape(-1, 9), axis=0)
            if not {tuple(p) for p in products} <= held:
                return None
            if len(products) == len(G):
                return G
            G = products.reshape(-1, 3, 3)

    group = np.eye(3, dtype=int)[None]
    for r in R:
        larger = generated(np.concatenate([group, r[None]]))
        group = group if larger is None else larger
    kept = {tuple(r) for r in group.reshape(-1, 9)}
    return R[[tuple(r) in kept for r in R.reshape(-1, 9)]]


def operations_to_tolerance(cell, translations=False):
    """(n, 3, 3) the rotations R of the crystal as integer matrices on fractional coordinates, in the order of pyscf's
    `SPGElement`: those that are operations by themselves, or with `translations` also those that need a translation.

    R leaves the metric of the lattice as it is, takes every atom to one of its kind and leaves an axis without periodicity
    alone. An operation that reverses all magnetic moments of the cell counts. Lengths agree to SYMPREC (bohr), and so do angles
    times the geometric mean of the two lengths, as in pyscf. The sine of the change of an angle is taken from the cosines: the
    angle itself is undefined for two equal vectors as soon as their cosine is rounded to above 1. A matrix without an inverse
    maps two vectors onto one line and cannot pass. Near the tolerance the operations need not make a group."""
    a, x = cell.lattice_vectors(), cell.get_scaled_atom_coords()
    periodic, one = np.arange(3) < cell.dimension, np.eye(3)
    metric, length = a @ a.T, np.linalg.norm(a, axis=1)
    R = np.array(list(product((1, 0, -1), repeat=9))).reshape(-1, 3, 3)
    R = R[(R[:, ~periodic] == one[~periodic]).all(axis=(1, 2)) & (R[:, :, ~periodic] == one[:, ~periodic]).all(axis=(1, 2))]
    image = np.einsum('ski,kl,slj->sij', R, metric, R, optimize=True)
    size = np.sqrt(np.einsum('sii->si', image))
    same = (np.abs(size - length) <= SYMPREC).all(axis=1)
    R, image, size = R[same], image[same], size[same]
    before, after = metric / np.outer(length, length), image / (size[:, :, None] * size[:, None, :])       # cosines
    turned = (np.sqrt(np.maximum(1.0 - before ** 2, 0.0)) * after - before * np.sqrt(np.maximum(1.0 - after ** 2, 0.0)))
    turned[:, np.arange(3), np.arange(3)] = 0.0
    R = R[(np.abs(turned) * np.sqrt(np.outer(length, length)) <= SYMPREC).all(axis=(1, 2))]

    symbol, moment = np.array([cell.atom_symbol(i) for i in range(cell.natm)]), np.asarray(cell.magmom)
    alike = symbol[:, None] == symbol
    kinds = [alike & (moment[:, None] == sign * moment) for sign in (1, -1)]
    first = np.argmin(alike.sum(axis=1))                                       # of the rarest kind: the fewest translations

    def keeps_the_atoms(r):
        image = x @ r.T
        for shift in (x[alike[first]] - image[first] if translations else np.zeros((1, 3))):
            off = (image + shift)[:, None] - x
            off[..., periodic] -= np.round(off[..., periodic])
            on = np.abs(off @ a).max(axis=2) <= SYMPREC
            if any((on & kind).any(axis=1).all() for kind in kinds):
                return True
        return False

    return np.array([op.rot for op in sorted(SPGElement(r) for r in R if keeps_the_atoms(r))])


def crystal_operations(cell, translations=False):
    """The operations of `operations_to_tolerance` that make a group (`closed_group`)."""
    return closed_group(operations_to_tolerance(cell, translations))


def carried_by_pyscf(cell, op):
    """Whether pyscf's routines for the image of a k-point and of an orbital take the operation. They compare fractional
    coordinates, partly rounded to six decimals, and stop at some that `crystal_operations` finds in order."""
    try:
        _get_phase(cell, op, np.zeros(3))
    except (RuntimeError, AssertionError):
        return False
    return True


def nearest_rotation(C):
    """The orthogonal matrix nearest to C (its polar factor), without the noise in the last digits, as pyscf rounds its own."""
    u, _, v = np.linalg.svd(C)
    return (u @ v).round(15)


# a rotation far from every axis, with rational elements
_OBLIQUE = np.array([[-10.0, 2.0, 11.0], [10.0, -5.0, 10.0], [5.0, 14.0, 2.0]]) / 15.0


def shell_rotations(cell, op):
    """pyscf's rotation matrices of the shells of angular momentum 0, 1, ... under an operation.

    pyscf takes its angles from the arccos of elements of the Cartesian matrix C. Where a crystal has the symmetry only nearly, C
    is not orthogonal and an element can exceed 1: the nearest orthogonal matrix takes its place. Where the crystal is turned by
    a little out of the axes, an element within 1e-12 of 1 counts as 1, an angle off by up to 1.4e-6. The matrix of a p shell is
    C itself, which shows it: then C is made of two rotations, G^T and G C, whose angles are far from 0."""
    C = op.a2r(cell).rot
    if not np.abs(C @ C.T - np.eye(3)).max() <= KMESH_ROTATION_TOL:
        C = nearest_rotation(C)

    def right(D):
        return np.abs(D[1] - C).max() <= KMESH_ROTATION_TOL             # False for nan

    whole = make_Dmats(cell, [C], 1)[0][0]
    if right(whole):
        return whole
    for G in (_OBLIQUE, _OBLIQUE @ _OBLIQUE):
        back, there = make_Dmats(cell, [G.T, G @ C], 1)[0]
        composed = [b @ t for b, t in zip(back, there)]
        if right(composed):
            return composed
    return whole                                                        # judged on the overlap


def misfit(cell, op):
    """How far (bohr) an operation misses the crystal: the largest distance of the image of an atom from the nearest atom, plus
    that by which it changes the lattice vectors beyond a rotation."""
    a, x, C = cell.lattice_vectors(), cell.get_scaled_atom_coords(), op.a2r(cell).rot
    off = (x @ op.rot.T + op.trans)[:, None] - x
    periodic = np.arange(3) < cell.dimension
    off[..., periodic] -= np.round(off[..., periodic])
    return np.abs(a @ (C - nearest_rotation(C)).T).max() + np.abs(off @ a).max(axis=2).min(axis=1).max()


class KMeshSymmetry:
    """
    The operations of a crystal that map its Gamma-centred k-mesh onto itself.

    image[s, k]: index of S_s k. time_reversal[s]: S_s includes time reversal.
    irreducible: one k-point per star, the lowest index; rep[k]: the
    irreducible k-point of k's star; star_size[k]: size of k's star.
    transfer_image, transfer_rep, transfer_irreducible: the same for the
    transfers, equal to those of the k-points on a Gamma-centred mesh.
    """

    def __init__(self, cell, kpts):
        kpts = np.asarray(kpts)
        if not np.abs(cell.get_scaled_kpts(kpts[:1])).max() <= 1e-12:
            raise ValueError('KMeshSymmetry: the mesh must be Gamma-centred '
                             '(kpts[0] = 0), so that transfers are k-points')
        self.cell, self.kpts, self.nk = cell, kpts, len(kpts)
        own = getattr(cell, 'lattice_symmetry', None)
        ops = [SPGElement(r) for r in operations_to_tolerance(cell)] if own is None else own.ops
        scaled = cell.get_scaled_kpts(kpts)
        # an operation R on fractional coordinates takes a k-point in units of the reciprocal vectors by the transpose of R^-1
        in_b = np.array([np.linalg.inv(op.rot).T.round().astype(int) for op in ops])
        # images[t][i, k]: the image of k under operation i, followed by time reversal for t = 1; -1 where the mesh has none
        images = [map_k_points_fast(scaled, sign * in_b).T for sign in (1, -1)]
        on_mesh = np.array([(image >= 0).all(axis=1) for image in images])
        of_mesh = np.flatnonzero(on_mesh.any(axis=0))
        # U(S, k) = M_S diag(phase of the atom each AO column sits on)
        nao = cell.nao_nr()
        self._atom_of_ao = np.repeat(np.arange(cell.natm),
                                     np.diff(cell.aoslice_by_atom()[:, 2:4]).ravel())
        block, phase = {}, {}
        for i in of_mesh:
            if not carried_by_pyscf(cell, ops[i]):
                continue
            block[i] = _get_rotation_mat(cell, scaled[0], np.empty((nao, nao)), ops[i], shell_rotations(cell, ops[i]),
                                         ignore_phase=True).real
            phase[i] = [_get_phase(cell, ops[i], scaled[k])[1] for k in range(self.nk)]

        def take(chosen):
            """The group of the (operation, with time reversal or not) in chosen."""
            self._ops = [ops[i] for i, _ in chosen]
            self.time_reversal = np.array([bool(t) for _, t in chosen])
            self.image = np.ascontiguousarray([images[t][i] for i, t in chosen])
            self._block, self._phase = [block[i] for i, _ in chosen], np.array([phase[i] for i, _ in chosen])

        # every operation once: time reversal is exact on the overlap
        single = [(i, 0 if on_mesh[0, i] else 1) for i in block]
        take(single)
        carries = self._carry_the_overlap()
        group = {tuple(r) for r in closed_group(np.array([op.rot for op, c in zip(self._ops, carries) if c])).reshape(-1, 9)}
        used = [i for (i, _), c in zip(single, carries) if c and tuple(ops[i].rot.ravel()) in group]
        with_time = () if any(ops[i].rot_is_inversion for i in used) else (1,)
        take([(i, t) for t in (0,) + with_time for i in used if on_mesh[t, i]])
        self._index_stars()
        if len(used) < len(of_mesh):
            flag('pbc_kmesh_symmetry_reduced',
                 f'k-mesh symmetry: {len(of_mesh) - len(used)} of the {len(of_mesh)} symmetry operations of this crystal on '
                 'its k-mesh are left out, since the positions or the lattice vectors have them only to about 1e-6 bohr. The '
                 'results keep their accuracy and the run takes longer; symmetrize the structure to use them all.',
                 KMeshSymmetryReduced)

    @classmethod
    def trivial(cls, nk):
        """The identity alone: every k-point its own star."""
        self = cls.__new__(cls)
        self.cell, self.kpts, self.nk = None, None, int(nk)
        self.time_reversal = np.zeros(1, dtype=bool)
        self.image = np.arange(nk)[None, :]
        self._index_stars()
        return self

    @classmethod
    def time_reversal_only(cls, cell, kpts):
        """The identity and time reversal, k -> -k, for orbitals of any symmetry, on every mesh that holds -k with k."""
        self = cls.__new__(cls)
        self.cell, self.kpts, self.nk = cell, np.asarray(kpts), len(kpts)
        self.time_reversal = np.array([False, True])
        self.image = np.stack([np.arange(self.nk), conj_mapping(cell, self.kpts)])
        self._block = [np.eye(cell.nao_nr())] * 2
        self._atom_of_ao = np.zeros(cell.nao_nr(), dtype=int)
        self._phase = np.ones((2, self.nk, 1))
        self._index_stars(np.stack([np.arange(self.nk), minus_transfer(cell, self.kpts)]))
        return self

    @property
    def nop(self):
        return len(self.image)

    def _index_stars(self, transfer_image=None):
        def stars(image):
            rep = -np.ones(self.nk, dtype=int)
            for k in range(self.nk):
                if rep[k] < 0:
                    rep[image[:, k]] = k
            return rep, np.flatnonzero(rep == np.arange(self.nk))

        self.rep, self.irreducible = stars(self.image)
        self.star_size = np.bincount(self.rep, minlength=self.nk)[self.rep]
        self.transfer_image = self.image if transfer_image is None else transfer_image
        self.transfer_rep, self.transfer_irreducible = stars(self.transfer_image)

    def rotation(self, s, k):
        """U(S_s, k): Bloch AOs at k onto those at S_s k, (nao, nao)."""
        if self.cell is None:
            raise ValueError('the trivial group has no AO rotation')
        return self._block[s] * self._phase[s, k][self._atom_of_ao][None, :]

    def rotate(self, s, k, A):
        """A^k (..., nao, nao) carried to S_s k."""
        if self.cell is None:
            return A
        U = self.rotation(s, k)
        out = U @ A @ U.conj().T
        return out.conj() if self.time_reversal[s] else out

    def symmetrize(self, field):
        """(1/|G|) sum_S R_S[field] of a k-field (nk, ..., nao, nao): the full
        transfer sum from its star-weighted irreducible part, on every rank of
        `current_comm()`. A field with an axis after k (tau of Sigma and G)
        is averaged by `contiguous_block`s of that axis, one per rank, and the
        blocks are gathered verbatim (`allgather_rows`), so every rank holds
        the serial average bit for bit after one gather of the field; a field
        (nk, nao, nao) is averaged whole on each rank, which costs less than
        that gather."""
        if self.nop == 1:
            return field
        comm = current_comm()
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        if field.ndim == 3 or size == 1:
            out = np.zeros(field.shape, dtype=complex)
            for s in range(self.nop):
                for k in range(self.nk):
                    out[self.image[s, k]] += self.rotate(s, k, field[k])
            return out / self.nop
        # rows of the gather: the split axis first, (n1, nk, ...)
        start, stop = contiguous_block(field.shape[1], rank, size)
        out = np.zeros((field.shape[1], self.nk) + field.shape[2:], dtype=complex)
        if stop > start:
            mine = out[start:stop].swapaxes(0, 1)
            for s in range(self.nop):
                for k in range(self.nk):
                    mine[self.image[s, k]] += self.rotate(s, k, field[k, start:stop])
            mine /= self.nop
        allgather_rows(out.view(np.float64), comm)
        return np.ascontiguousarray(out.swapaxes(0, 1))

    def unfold(self, field):
        """A k-field known at the irreducible k-points (others ignored) on the
        whole mesh, each k from its star's representative."""
        out = np.array(field, dtype=complex)
        for s in range(self.nop):
            for k in self.irreducible:
                out[self.image[s, k]] = self.rotate(s, k, field[k])
        return out

    def _carry_the_overlap(self):
        """Whether each operation carries every S^k onto S^{Sk} to KMESH_SYMMETRY_TOL. One that the crystal has only nearly
        may miss it, by no more than its misfit accounts for. Beyond that, or without a number, the rotation of the AOs itself is
        wrong: refused."""
        S = np.asarray(self.cell.pbc_intor('int1e_ovlp', hermi=1, kpts=self.kpts))
        out = []
        for s, op in enumerate(self._ops):
            miss = np.max([np.abs(self.rotate(s, k, S[k]) - S[self.image[s, k]]).max() for k in range(self.nk)])
            out.append(bool(miss <= KMESH_SYMMETRY_TOL))                    # False for nan
            if out[-1]:
                continue
            allowed = max(KMESH_SYMMETRY_TOL, KMESH_OVERLAP_SLOPE * misfit(self.cell, op))
            if not miss <= allowed:
                raise RuntimeError(f'KMeshSymmetry: an operation misses the overlap by {miss:.2e} > '
                                   f'{allowed:.0e}, more than the crystal misses the operation; the AO '
                                   'rotation convention does not match this pyscf')
        return out


def kmesh_symmetry(cell, kpts, use_symmetry):
    """KMeshSymmetry of the mesh, or the trivial group."""
    return KMeshSymmetry(cell, kpts) if use_symmetry else KMeshSymmetry.trivial(len(kpts))


class OrbitalStars:
    """A mesh group acting on the orbitals C (nk, nao, nmo) of a symmetric determinant with energies e.

    The image of the orbitals at k under S is C(Sk) R(S, k) with R unitary (C(k) conjugated under time reversal), so a
    one-body matrix over the orbitals obeys A^{Sk} = R A^k R^dagger, and a pole amplitude a_p of the self-energy at k with
    transfer q, up to a unitary among the states the poles sum over, a^{Sk,Sq} = R a^{k,q} (a and A conjugated for time
    reversal). One pair (k, q) per orbit of the group therefore gives every pair.

    leak: the largest element of an R between occupied and virtual orbitals; split: the largest difference between the
    energies of a level and of its image. Both vanish for a symmetric determinant; the integration grid of a functional and
    the fitted integrals leave a few 1e-5, which the results carry over at first order. Above `allowed` they are refused.
    """

    def __init__(self, symmetry, C, e, nocc, overlap, allowed):
        self.symmetry = symmetry
        self._half = [c.conj().T @ s for c, s in zip(C, overlap)]        # C(k)^dagger S(k)
        self._C = C
        self._source = np.argsort(symmetry.image, axis=1)                # S^-1 k
        leak, split = [0.0], [0.0]
        for s in range(symmetry.nop):
            for k in symmetry.irreducible:
                R, n, sk = self.rotation(s, k), nocc[k], symmetry.image[s, k]
                if nocc[sk] != n:
                    raise ValueError('the occupations differ between k-points of one star')
                leak += [np.abs(R[:n, n:]).max(), np.abs(R[n:, :n]).max()]
                split.append(np.abs(R.conj().T @ (e[sk][:, None] * R) - np.diag(e[k])).max())
        self.leak, self.split = float(np.max(leak)), float(np.max(split))           # nan if one of them is
        if not (self.leak <= allowed and self.split <= allowed):
            raise ValueError(f'the determinant breaks the symmetry of the k-mesh: occupied-virtual mixing {self.leak:.1e}, '
                             f'energies {self.split:.1e} Ha (bar {allowed:.0e})')

    def rotation(self, s, k):
        """R(S_s, k), (nmo, nmo)."""
        sym = self.symmetry
        image = sym.rotation(s, k) @ self._C[k]
        return self._half[sym.image[s, k]] @ (image.conj() if sym.time_reversal[s] else image)

    def matrix(self, s, k, A):
        """The one-body matrix A over the orbitals at k carried to S_s k."""
        R = self.rotation(s, k)
        return R @ (A.conj() if self.symmetry.time_reversal[s] else A) @ R.conj().T

    def amplitudes(self, s, k, a, T):
        """sum_p a^{Sk}_Kp T_pj of the pole amplitudes a (K, p) at k."""
        T = self.rotation(s, k).T @ T
        return (a.conj() if self.symmetry.time_reversal[s] else a) @ T

    def source(self, k, q):
        """(s, k0, q0) with S_s (k0, q0) = (k, q) and (k0, q0) the first pair of the orbit: q0 irreducible, k0 lowest."""
        q0 = self.symmetry.transfer_rep[q]
        ops = np.flatnonzero(self.symmetry.transfer_image[:, q0] == q)
        s = ops[np.argmin(self._source[ops, k])]
        return int(s), int(self._source[s, k]), int(q0)

    def pairs(self):
        """The first pair (k0, q0) of every orbit."""
        nk = self.symmetry.nk
        return sorted({self.source(k, q)[1:] for k in self.symmetry.irreducible for q in range(nk)},
                      key=lambda kq: kq[::-1])

    def unfold(self, field):
        """{k: A^k} at the irreducible k-points as the list of A at every k-point."""
        out = [None] * self.symmetry.nk
        for s in range(self.symmetry.nop):
            for k in self.symmetry.irreducible:
                if out[self.symmetry.image[s, k]] is None:
                    out[self.symmetry.image[s, k]] = self.matrix(s, k, field[k])
        return out
