"""The electron-hole pairs of a crystal or slab at total momentum q = 0, in
orbitals localized on two fragments at every k-point, as a REAL vector space.

A pair is a hole i and an electron a at the same k-point. In the orbitals of
`src.fragments.kpoint_localization` it belongs to one of four blocks (hole
fragment, electron fragment), at every k-point the same four. The pairs are a
sum over k-points of products, and `src.fragments.partition` takes them
through `pair_count`, `diabat_phase` and `working_basis`, registered here.

HOW AMPLITUDES ROTATE. An excitation is sum_k sum_ia x_ia(k) a_k^+ i_k |0>.
With localized orbitals C(k) U(k) (occupied) and C(k) V(k) (virtual) the hole
index rotates with the conjugate:

    x(k) = U(k)^* z(k) V(k)^T ,     x canonical, z localized.

THE REAL BASIS. Without a magnetic field the Hamiltonian commutes with complex
conjugation, which takes k to -k. In the gauge

    C(-k) U(-k) = [C(k) U(k)]^* ,   the same for V,

the q = 0 matrix obeys K(-k, -k') = K(k, k')^*, and in the combinations

    z(k) = (c1 + i c2) / sqrt 2 ,   z(-k) = (c1 - i c2) / sqrt 2

it is real and symmetric. At a point with k = -k up to a reciprocal lattice
vector the localized orbitals are chosen real and z(k) = c. Every vector of
this module holds the real numbers c, k-point by k-point, c1 in the block of
the lower-numbered of the two points and c2 in the other's.

The mean field's own orbitals need no gauge: `KPointPairs.from_localized` fixes
the localized ones, which are free up to a unitary inside each fragment. It
refuses orbitals whose fragment spaces at k and -k are not conjugates.

At q != 0 conjugation relates two different matrices and no real form exists;
that case is not covered.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.pbc.lib.kpts_helper import conj_mapping
from scipy.linalg import block_diag

from src.Base.numerics.constants import (FRAGMENT_PHASE_SEED,
                                         KPOINT_TIME_REVERSAL_TOL)
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.linear_algebra.orthogonalization import real_span
from src.Base.utils.parallel.mpi_grid import lockstep

from .kpoint_localization import KPointFragmentOrbitals
from .partition import diabat_phase, pair_count, split_xy, working_basis


@dataclass(frozen=True)
class KPointPairs:
    """The pairs of q = 0, and the localized orbitals they are made of.

    mo_coeff[k]: (nao, nmo) mean-field orbitals. minus[k]: the index of -k.
    u_occ[k], u_vir[k]: unitary, mean-field to localized orbitals, in the
    gauge of the module docstring. occ_fragments[k], vir_fragments[k]: the
    fragment (0 or 1) of each localized orbital.
    """
    mo_coeff: tuple
    minus: np.ndarray
    u_occ: tuple
    u_vir: tuple
    occ_fragments: tuple
    vir_fragments: tuple

    @property
    def nkpts(self):
        return len(self.minus)

    @property
    def nocc(self):
        """Occupied Bloch orbitals, all k-points together."""
        return sum(len(u) for u in self.u_occ)

    @property
    def nvir(self):
        """Virtual Bloch orbitals, all k-points together."""
        return sum(len(u) for u in self.u_vir)

    @property
    def shapes(self):
        """(occupied, virtual) counts of every k-point."""
        return [(len(u), len(v)) for u, v in zip(self.u_occ, self.u_vir)]

    @property
    def slices(self):
        """The rows of every k-point's pairs (i, a), a fastest."""
        ends = np.concatenate([[0], np.cumsum([o * v for o, v in self.shapes])])
        return [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]

    @property
    def n_ov(self):
        return sum(o * v for o, v in self.shapes)

    @property
    def occ_labels(self):
        return np.concatenate(self.occ_fragments)

    @property
    def vir_labels(self):
        return np.concatenate(self.vir_fragments)

    def pair_labels(self):
        """(hole fragment, electron fragment) of every row."""
        both = [(np.repeat(o, len(v)), np.tile(v, len(o)))
                for o, v in zip(self.occ_fragments, self.vir_fragments)]
        return tuple(np.concatenate(side) for side in zip(*both))

    def orbitals(self, k):
        """((nao, nocc), (nao, nvir)) localized Bloch orbitals at k-point k."""
        c, no = self.mo_coeff[k], len(self.u_occ[k])
        return c[:, :no] @ self.u_occ[k], c[:, no:] @ self.u_vir[k]

    # the operators of these pairs are given in the localized real basis, so
    # the partition's canonical basis is that one
    def to_local(self, x):
        return x

    def to_canonical(self, x):
        return x

    def half_mesh(self):
        """The k-points with k <= -k in the mesh's numbering: one of each
        conjugate pair, and every point that is its own."""
        return [k for k, m in enumerate(self.minus) if k <= m]

    def complex_blocks(self, x):
        """{k: z(k)}, (nocc, nvir, m), over `half_mesh`, of real vectors x."""
        x, rows, out = np.asarray(x, float), self.slices, {}
        x = x.reshape(len(x), -1)
        for k in self.half_mesh():
            z, m = x[rows[k]], self.minus[k]
            if m != k:
                z = (z + 1j * x[rows[m]]) / np.sqrt(2.0)
            out[k] = z.reshape(*self.shapes[k], -1)
        return out

    def real_vectors(self, blocks):
        """(n_ov, m) real vectors; the inverse of `complex_blocks`."""
        rows, m = self.slices, next(iter(blocks.values())).shape[-1]
        x = np.zeros((self.n_ov, m))
        for k, z in blocks.items():
            z, partner = z.reshape(-1, m), self.minus[k]
            if partner == k:
                x[rows[k]] = z.real
            else:
                x[rows[k]] = np.sqrt(2.0) * z.real
                x[rows[partner]] = np.sqrt(2.0) * z.imag
        return x

    def amplitudes(self, x):
        """(n_ov, m) complex amplitudes over the MEAN FIELD's orbitals, rows
        (k, i, a), of the real vectors x; x = unit matrix gives the unitary
        between the two bases."""
        out = np.zeros((self.n_ov, np.asarray(x).reshape(len(x), -1).shape[1]),
                       complex)
        rows = self.slices
        for k, z in self.complex_blocks(x).items():
            for at, block in {k: z, self.minus[k]: z if self.minus[k] == k
                              else z.conj()}.items():
                y = np.einsum('ij,jbm,ab->iam', self.u_occ[at].conj(), block,
                              self.u_vir[at], optimize=True)
                out[rows[at]] = y.reshape(-1, y.shape[-1])
        return out

    def from_amplitudes(self, y):
        """(n_ov, m) t^+ y for the unitary matrix t of `amplitudes`: its inverse, real for amplitudes that time reversal leaves
        unchanged. An imaginary part is what has no place in the real vectors."""
        y, rows = np.asarray(y), self.slices
        out = np.zeros(y.shape, complex)

        def rotated(k):
            block = y[rows[k]].reshape(*self.shapes[k], -1)
            return np.einsum('ij,iam,ab->jbm', self.u_occ[k], block, self.u_vir[k].conj(),
                             optimize=True).reshape(-1, y.shape[1])

        for k in self.half_mesh():
            z, partner = rotated(k), self.minus[k]
            if partner == k:
                out[rows[k]] = z
            else:
                back = rotated(partner)
                out[rows[k]] = (z + back) / np.sqrt(2.0)
                out[rows[partner]] = -1j * (z - back) / np.sqrt(2.0)
        return out

    def against_time_reversal(self, levels):
        """(nk, nmo, nmo) E(k) - E(-k)^* of energies (nk, nmo) of the mean field's orbitals, between those at k. The localized
        orbitals L(-k) = L(k)^* give the unitary matrix between C(k) and C(-k)^*. Places behind the orbitals of a k-point that
        keeps fewer than another are zero."""
        out = np.zeros((*np.shape(levels), np.shape(levels)[1]), complex)
        for k, m in enumerate(self.minus):
            turn = block_diag(self.u_occ[k] @ self.u_occ[m].T, self.u_vir[k] @ self.u_vir[m].T)
            n = len(turn)
            out[k, :n, :n] = np.diag(levels[k][:n]) - (turn * levels[m][:n]) @ turn.conj().T
        return out

    def real_matrix(self, a):
        """The real symmetric form of a Hermitian matrix `a` over the mean
        field's pairs (k, i, a). Refuses one that does not commute with time
        reversal: its imaginary part here would be lost."""
        t = self.amplitudes(np.eye(self.n_ov))
        k = t.conj().T @ a @ t
        off = float(np.abs(k - k.conj().T).max(initial=0.0))
        if off > KPOINT_TIME_REVERSAL_TOL:
            raise ValueError(f'the matrix over the pairs is not Hermitian (by up to {off:.1e} Ha)')
        lost = float(np.abs(k.imag).max(initial=0.0))
        if lost > KPOINT_TIME_REVERSAL_TOL:
            raise ValueError(
                f'the matrix is not real in the time-reversal basis (imaginary '
                f'part up to {lost:.1e} Ha): it belongs to other orbitals, or '
                f'to a mean field without time-reversal symmetry')
        return 0.5 * (k.real + k.real.T)

    @classmethod
    def from_localized(cls, localized, s, minus):
        """From a `KPointFragmentOrbitals` with the occupied and the virtual
        space localized separately, the overlaps s[k] and the index minus[k]
        of -k.

        Every rank gets rank 0's pairs: the real orbitals at k = -k are any
        orthonormal set of a degenerate eigenspace, and the last bits of the
        input choose it."""
        return root_driven_solve(
            lambda _: cls._from_localized(localized, s, minus))

    @classmethod
    def _from_localized(cls, localized, s, minus):
        if any(len(at_k) != 2 for at_k in localized.spaces):
            raise ValueError("electron-hole pairs need the occupied and the "
                             "virtual orbitals localized separately "
                             "(spaces='separate')")
        minus = np.asarray(minus, int)
        nk = localized.nkpts
        rotations = [[None] * nk, [None] * nk]
        fragments = [[None] * nk, [None] * nk]
        for space in (0, 1):
            for k in range(nk):
                m = int(minus[k])
                if m < k:
                    continue
                sp, partner = localized.spaces[k][space], localized.spaces[m][space]
                if (sp.n_a, len(sp.populations)) != (partner.n_a,
                                                     len(partner.populations)):
                    raise ValueError(f'k-points {k} and {m} = -k have different '
                                     f'numbers of orbitals')
                if m == k:
                    u = np.hstack([
                        _real_rotation(_columns(localized, k, space),
                                       sp.columns(f), s[k]) for f in (0, 1)])
                else:
                    u = sp.rotation
                    at_minus = (_columns(localized, k, space) @ u).conj()
                    rotations[space][m] = _unitary_part(
                        _columns(localized, m, space).conj().T @ s[m] @ at_minus, m)
                rotations[space][k] = _unitary_part(u, k)
                labels = np.repeat([0, 1], [sp.n_a, len(sp.populations) - sp.n_a])
                fragments[space][k] = fragments[space][m] = labels
        return cls(localized.mo_coeff, minus, tuple(rotations[0]),
                   tuple(rotations[1]), tuple(fragments[0]), tuple(fragments[1]))

    @classmethod
    def from_mf(cls, mf, fragments, **options):
        """From a restricted k-point mean field with a gap; `options` go to
        `KPointFragmentOrbitals.from_mf`."""
        localized = KPointFragmentOrbitals.from_mf(mf, fragments, **options)
        return cls.from_localized(localized, mf.get_ovlp(),
                                  conj_mapping(mf.cell, mf.kpts))


def _columns(localized, k, space):
    """(nao, n) mean-field orbitals of one space at k-point k."""
    sp = localized.spaces[k][space]
    return localized.mo_coeff[k][:, sp.first:sp.first + len(sp.populations)]


def _real_rotation(c, u, s):
    """The rotation c -> real orbitals that span c @ u, at a point k = -k."""
    return c.conj().T @ s @ real_span(c @ u, s)


def _unitary_part(u, k):
    """The unitary matrix closest to u; refuses a u that is not unitary."""
    off = float(np.abs(u.conj().T @ u - np.eye(u.shape[1])).max(initial=0.0))
    if off > KPOINT_TIME_REVERSAL_TOL:
        raise ValueError(
            f'k-point {k}: the localized orbitals are not the complex '
            f'conjugates of those at -k (deviation {off:.1e}); the mean field '
            f'breaks time reversal, or is not converged')
    left, _, right = np.linalg.svd(u)
    return left @ right


class KPointCanonical:
    """The partition's working basis at k-points, with the members of
    `partition.FragmentCanonical`: at every k-point each fragment's occupied
    and virtual orbitals rotated among themselves to diagonalize the
    zeroth-order energies eps[k] of the operator, conjugate at -k and real at
    k = -k. Each orbital's phase makes its largest coefficient over the mean
    field's orbitals positive; at k = -k only its sign is free, and the
    largest real or imaginary part decides it. Over ranks the rotations are
    rank 0's: degenerate levels leave them to the rounding.
    """

    def __init__(self, pairs, eps):
        self.pairs = pairs
        self.occ, self.vir = {}, {}          # k -> (rotation, energies)
        for k in pairs.half_mesh():
            (no, nv), own = pairs.shapes[k], pairs.minus[k] == k
            e = np.asarray(eps[k], float)
            self.occ[k] = _fragment_canonical(pairs.u_occ[k], e[:no],
                                              pairs.occ_fragments[k], own)
            self.vir[k] = _fragment_canonical(pairs.u_vir[k], e[no:no + nv],
                                              pairs.vir_fragments[k], own)
        self.occ, self.vir = lockstep((self.occ, self.vir), check=True)

    def _rotate(self, x, inverse):
        n = self.pairs.n_ov
        if len(x) == 2 * n:                    # (X, Y) of the full problem: both carry the pair index alike
            return np.vstack([self._rotate(x[:n], inverse), self._rotate(x[n:], inverse)])
        blocks = self.pairs.complex_blocks(x)
        for k, z in blocks.items():
            left, right = self.occ[k][0].conj(), self.vir[k][0]
            if inverse:
                left, right = left.conj().T, right.conj().T
            blocks[k] = np.einsum('ij,jbm,ab->iam', left, z, right, optimize=True)
        return self.pairs.real_vectors(blocks)

    def to_local(self, x):
        """(n_ov or 2 n_ov, m) working -> local."""
        return self._rotate(x, inverse=False)

    def from_local(self, x):
        """The same local -> working; the transpose of `to_local`."""
        return self._rotate(x, inverse=True)

    def diagonal(self):
        """(n_ov,) e_a - e_i: the zeroth-order part of K, exactly."""
        first = np.minimum(np.arange(self.pairs.nkpts), self.pairs.minus)
        return np.concatenate([(self.vir[k][1][None, :]
                                - self.occ[k][1][:, None]).ravel() for k in first])

    def mo_vectors(self):
        """(occupied, virtual) working orbitals over the mean field's orbitals:
        the real parts on top of the imaginary ones, a block per k-point of
        `half_mesh`."""
        out = []
        for u, r in ((self.pairs.u_occ, self.occ), (self.pairs.u_vir, self.vir)):
            v = block_diag(*[u[k] @ r[k][0] for k in r])
            out.append(np.vstack([v.real, v.imag]))
        return tuple(out)


def _fragment_canonical(u, eps, labels, real):
    """(rotation, energies): u^H diag(eps) u diagonalized inside each fragment."""
    f = u.conj().T @ (eps[:, None] * u)
    f = f.real if real else f
    r, e = np.zeros_like(f), np.zeros(len(f))
    for fragment in np.unique(labels):
        idx = np.flatnonzero(labels == fragment)
        e[idx], r[np.ix_(idx, idx)] = np.linalg.eigh(f[np.ix_(idx, idx)])
    m, columns = u @ r, np.arange(len(f))
    if real:
        parts = np.vstack([m.real, m.imag])
        top = parts[np.abs(parts).argmax(axis=0), columns]
        return r * np.where(top < 0.0, -1.0, 1.0), e
    top = m[np.abs(m).argmax(axis=0), columns]
    return r * (top.conj() / np.abs(top)), e


@pair_count.register(KPointPairs)
def _pair_count(pairs):
    return pairs.n_ov


@working_basis.register(KPointPairs)
def _working_basis(pairs, eps):
    return KPointCanonical(pairs, eps)


@diabat_phase.register(KPointPairs)
def _diabat_phase(pairs, v):
    """The molecular rule on the cell-periodic transition density
    sum_k C_occ(k)^* z(k) C_vir(k)^T, which is real."""
    x, y = split_xy(v, pairs.n_ov)
    a, b = np.random.default_rng(FRAGMENT_PHASE_SEED).standard_normal(
        (2, pairs.mo_coeff[0].shape[0]))
    overlap = 0.0
    for k, z in pairs.complex_blocks(x + y).items():
        c_occ, c_vir = pairs.orbitals(k)
        part = ((c_occ.conj().T @ a) @ z[:, :, 0] @ (c_vir.T @ b)).real
        # z(k) is the amplitude itself, and -k adds the complex conjugate
        overlap += part if pairs.minus[k] == k else 2.0 * part
    return 1.0 if overlap >= 0.0 else -1.0
