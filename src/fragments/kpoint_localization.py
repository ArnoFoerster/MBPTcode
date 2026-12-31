"""Orbitals of a crystal or slab localized on one of two fragments at every
k-point: an adsorbate (fragment A) and the surface it sits on (fragment S).

THE POPULATION MATRIX. At each k-point the Bloch orbitals C(k) have the
Hermitian matrix

    M_ij(k) = <i| P_A(k) |j>,     0 <= M <= 1,

with P_A(k) the projector on the space given to the atomic orbitals of A,
the same atoms in every cell, so that P_A is diagonal in k. A diagonal
element is the population of an orbital on A; its population on S is one
minus that. Three choices of P_A (`ORDERS`) differ in who keeps the overlap
between the two sets of atomic orbitals:

* 'symmetric' (default): the Loewdin-orthogonalized atomic orbitals of A, the
  populations of the molecular `src.fragments.localization`.
* 'adsorbate_first': the span of A's own atomic orbitals; S gets the rest.
* 'surface_first': S gets the span of its own atomic orbitals; A the rest.

Diabatic couplings depend on this choice, most in diffuse basis sets, so it
is an input and its effect is to be reported.

THE LOCALIZED ORBITALS ARE THE EIGENVECTORS OF M. With m = U^H M U the
Pipek-Mezey functional of two fragments is

    sum_i [ m_ii^2 + (1 - m_ii)^2 ],

convex in the diagonal of m. The diagonal of a Hermitian matrix lies in the
convex hull of the permutations of its eigenvalues (Schur and Horn), and a
convex function on that hull is largest at a corner. So the eigenvectors of M
give the global maximum over all unitary U, one diagonalization per k-point
and no iteration. Orbitals with n > 1/2 belong to A. This holds for two
fragments only; a third is refused.

WHICH ORBITALS ARE ROTATED (`spaces`).

* 'separate': the occupied and the virtual orbitals on their own, for
  electron-hole states. It needs integer occupations and the same number of
  A orbitals at every k-point. In a complete orbital space an occupied
  eigenvector of population n, 0 < n < 1, has a virtual partner of
  population 1 - n.
* 'all': every band together, for the levels of a charged adsorbate and
  their coupling to the surface, also in a metal. In a complete orbital
  space M is then a projector, all its eigenvalues are 0 or 1, and the A
  space holds as many orbitals as A has linearly independent atomic
  orbitals.

Everything downstream may depend on the two SUBSPACES only: the vectors
inside one fragment are arbitrary up to a unitary, and so is the phase of
each, k-point by k-point.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import (INTEGER_OCCUPATION_TOL,
                                         LOCALIZED_ASSIGNMENT_FLOOR,
                                         OVERLAP_NULL_CUT)
from src.Base.orbital_spaces import closed_shell_nocc
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.Base.utils.linear_algebra.krylov import root_driven_solve

from .localization import check_partition, fragment_ao_indices

ORDERS = ('symmetric', 'adsorbate_first', 'surface_first')
SPACES = ('separate', 'all')


def _overlap_power(s, power):
    """s^power on the span of the atomic orbitals, power = 1/2 or -1/2.

    An eigenvalue of an overlap is the squared norm of a combination of atomic
    orbitals, so it is never negative, and one that is zero belongs to a
    combination that is no function at all. Dropping it leaves the span as it
    is: with power = -1/2 the projector S_:r S_rr^-1 S_r: of a fragment stays
    the projector on that fragment's functions.

    Zero is what the matrix cannot tell from zero: an eigenvalue below the
    rounding of the diagonalization, len(s) * eps * (largest eigenvalue), or
    below the size of the most negative one, which shows the error `s` came
    with (truncated lattice sums). The cut is kept this low because a
    combination of small but resolved norm is a function the orbitals may
    contain; without it their population would move to the other fragment.

    Refuses an eigenvalue below -OVERLAP_NULL_CUT. Rounding stays orders of
    magnitude above that, and so do converged lattice sums; an error of that
    size is as large as the squared norms at which the mean fields call a
    combination linearly dependent, and what is dropped can then no longer be
    told from a function the orbitals contain.
    """
    w, v = np.linalg.eigh(s)
    if w[0] < -OVERLAP_NULL_CUT:
        raise ValueError(f'the overlap of the atomic orbitals has a negative '
                         f'squared norm (lowest eigenvalue {w[0]:.1e}); '
                         f'converge its lattice sums')
    keep = w > max(len(s) * np.finfo(float).eps * w[-1], -w[0])
    return (v[:, keep] * w[keep]**power) @ v[:, keep].conj().T


def population_matrix(s, c, ao_a, order='symmetric'):
    """M = C^H P_A C, (n, n) Hermitian, at one k-point.

    s: (nao, nao) overlap; c: (nao, n) orbitals, orthonormal under s; ao_a:
    the indices of A's atomic orbitals; order: how P_A treats the overlap
    between the fragments (module docstring). The atomic orbitals may be
    linearly dependent, with n < nao.
    """
    if order not in ORDERS:
        raise ValueError(f'order must be one of {ORDERS}, got {order!r}')
    if order == 'symmetric':
        x = (_overlap_power(s, 0.5) @ c)[ao_a]
        m = x.conj().T @ x
    else:
        rows = (ao_a if order == 'adsorbate_first'
                else np.setdiff1d(np.arange(len(s)), ao_a))
        x = _overlap_power(s[np.ix_(rows, rows)], -0.5) @ s[rows] @ c
        m = x.conj().T @ x
        if order == 'surface_first':
            m = c.conj().T @ s @ c - m
    return 0.5 * (m + m.conj().T)


@dataclass(frozen=True)
class FragmentSpace:
    """One orbital space at one k-point, split between the two fragments.

    first: index of the space's first canonical orbital.
    rotation: (n, n) unitary, canonical to localized; the first `n_a` columns
        are A's, by descending population.
    populations: (n,) population of each localized orbital on A.
    """
    first: int
    rotation: np.ndarray
    populations: np.ndarray
    n_a: int

    @property
    def gap(self):
        """Smallest population given to A minus the largest given to S; inf
        when one of them has no orbital. The derivative of the split
        divides by it."""
        if self.n_a in (0, len(self.populations)):
            return np.inf
        return float(self.populations[self.n_a - 1] - self.populations[self.n_a])

    def columns(self, fragment):
        """(n, n_fragment) rotation columns of fragment 0 (A) or 1 (S)."""
        return (self.rotation[:, :self.n_a] if fragment == 0
                else self.rotation[:, self.n_a:])


def split_space(m, first=0):
    """The `FragmentSpace` of a population matrix `m`: its eigenvectors, those
    of eigenvalue above 1/2 on A."""
    n, u = np.linalg.eigh(m)
    n, u = n[::-1], u[:, ::-1]
    return FragmentSpace(first, u, n, int(np.count_nonzero(n > 0.5)))


@dataclass(frozen=True)
class KPointFragmentOrbitals:
    """The localized orbitals of every k-point.

    spaces[k]: the `FragmentSpace`s of k-point k, (occupied, virtual) with
    'separate' and (all bands,) with 'all'. mo_coeff[k]: (nao, nmo).
    """
    mo_coeff: tuple
    spaces: tuple
    order: str

    @property
    def nkpts(self):
        return len(self.spaces)

    @property
    def gap(self):
        """The smallest population gap over k-points and spaces."""
        return min(space.gap for at_k in self.spaces for space in at_k)

    def counts(self):
        """(nkpts, nspaces, 2) numbers of orbitals on A and on S."""
        return np.array([[(sp.n_a, len(sp.populations) - sp.n_a)
                          for sp in at_k] for at_k in self.spaces])

    def orbitals(self, k, space, fragment):
        """(nao, n) localized Bloch orbitals of one space and fragment."""
        sp = self.spaces[k][space]
        stop = sp.first + len(sp.populations)
        return self.mo_coeff[k][:, sp.first:stop] @ sp.columns(fragment)

    def block(self, k, matrix, bra, ket):
        """The block of a one-body operator between two localized sets.

        matrix: (nmo, nmo) in the canonical orbitals of k-point k, e.g. a
        quasiparticle Hamiltonian; bra, ket: (space, fragment).
        """
        (i, f), (j, g) = bra, ket
        left, right = self.spaces[k][i], self.spaces[k][j]
        part = matrix[left.first:left.first + len(left.populations),
                      right.first:right.first + len(right.populations)]
        return left.columns(f).conj().T @ part @ right.columns(g)

    @classmethod
    def from_orbitals(cls, s, c, ao_a, nocc=None, order='symmetric',
                      floor=LOCALIZED_ASSIGNMENT_FLOOR):
        """From the overlap s[k], the orbitals c[k] and A's atomic orbitals.

        nocc: the occupied count, one for all k-points, which localizes
        occupied and virtual orbitals separately; None takes all bands.

        Refuses an orbital with less than `floor` of its population on one
        fragment, and with `nocc` a number of A orbitals that changes with k:
        an orbital then changes sides, and no set of electron-hole states
        exists that is smooth in k.
        """
        spaces = []
        for s_k, c_k in zip(s, c, strict=True):
            m = population_matrix(s_k, c_k, ao_a, order)
            cuts = ((slice(None),) if nocc is None
                    else (slice(None, nocc), slice(nocc, None)))
            spaces.append(tuple(split_space(m[cut, cut], cut.start or 0)
                                for cut in cuts))
        for k, at_k in enumerate(spaces):
            for sp in at_k:
                _require_assigned(k, sp, floor)
        out = cls(tuple(c), tuple(spaces), order)
        # A's counts only: S loses virtual orbitals at k-points where the mean
        # field dropped linear combinations of its basis
        on_a = out.counts()[:, :, 0]
        if nocc is not None and np.any(on_a != on_a[0]):
            k = int(np.argmax(np.any(on_a != on_a[0], axis=1)))
            raise ValueError(
                f'the adsorbate has {on_a[0, 0]} occupied and '
                f'{on_a[0, 1]} virtual orbitals at k-point 0 but '
                f'{on_a[k, 0]} and {on_a[k, 1]} at k-point {k}; '
                f"localize all bands together (spaces='all').")
        return out

    @classmethod
    def from_mf(cls, mf, fragments, spaces='separate', order='symmetric',
                floor=LOCALIZED_ASSIGNMENT_FLOOR):
        """From a restricted k-point mean field `mf` of pyscf.

        fragments: two lists of atom indices of the cell, the adsorbate
        first. Every rank gets rank 0's orbitals and rotations.
        """
        if spaces not in SPACES:
            raise ValueError(f'spaces must be one of {SPACES}, got {spaces!r}')
        fragments = check_partition(mf.cell, fragments)
        if len(fragments) != 2:
            raise ValueError(f'the k-point localization takes two fragments, '
                             f'got {len(fragments)}')
        # one spatial (nao, nmo) block per k-point: neither the spin pair of an
        # unrestricted nor the 2 nao rows of a generalized mean field
        if (np.ndim(mf.mo_coeff[0]) != 2
                or len(mf.mo_coeff[0]) != mf.cell.nao_nr()):
            raise ValueError('the k-point localization takes a restricted '
                             'k-point mean field')
        mf = without_placeholders(mf, unequal='lists')
        ao_a = fragment_ao_indices(mf.cell, fragments)[0]
        nocc = _gapped_nocc(mf.mo_occ) if spaces == 'separate' else None
        s = mf.get_ovlp()
        return root_driven_solve(lambda _: cls.from_orbitals(
            s, mf.mo_coeff, ao_a, nocc, order, floor))


def _gapped_nocc(mo_occ):
    """The occupied count shared by all k-points; refuses a metal."""
    counts = set()
    for occ in mo_occ:
        occ = np.asarray(occ)
        if np.abs(occ - 2.0 * (occ > 1.0)).max() > INTEGER_OCCUPATION_TOL:
            raise ValueError("fractional occupations have no occupied and "
                             "virtual space; use spaces='all'")
        counts.add(closed_shell_nocc(np.where(occ > 1.0, 2.0, 0.0)))
    if len(counts) != 1:
        raise ValueError(f'the number of occupied bands changes with k '
                         f"({min(counts)} to {max(counts)}); use spaces='all'")
    return counts.pop()


def _require_assigned(k, space, floor):
    """Refuse a localized orbital that belongs to neither fragment."""
    n = space.populations
    weight = np.maximum(n, 1.0 - n)
    if weight.size and weight.min() < floor:
        worst = int(weight.argmin())
        raise ValueError(
            f'k-point {k}: the localized orbital {space.first + worst} has '
            f'{n[worst]:.3f} of its population on the adsorbate (at least '
            f'{floor} on one fragment is needed); the coupling is too strong '
            f'or the basis too diffuse for this split.')
