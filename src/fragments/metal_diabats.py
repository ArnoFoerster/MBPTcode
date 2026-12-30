"""Molecular excitations as diabats where no gap separates filled from empty
orbitals: a molecule on a metal.

`src.fragments.kpoint_pairs` takes a diabat from a block of pairs in orbitals
that are localized separately in the occupied and in the virtual space. With
bands that cross the Fermi level these spaces change from k to k, and a
molecular level that the metal broadens across it belongs partly to both. Here
all bands are localized together (`KPointFragmentOrbitals`, spaces='all'), and
a molecular excitation h -> e is a vector over the pairs of the bands
themselves, m -> n with f_m > f_n:

    x_(mk -> nk) = s_mn(k) <h_k|mk> <nk|e_k> / sqrt(N) ,
    s_mn = sqrt((f_m - f_n) / 2) ,

N the number of k-points. These are the vectors of the operator of the pairs
(k, m, n), complex, in its order.

THE COMBINATION THAT |h> AND |e> ARE. The sum over k means something only if
the phase of |h_k> and |e_k> is fixed across the mesh, and with it the
combination inside equal levels. An eigenvector at each k would leave both to
the diagonalization. So at each k the molecule's space gets the orthonormal
basis closest to its atomic orbitals,

    w_mu(k) = sum_i |b_i> [T (T^+ T)^-1/2]_i,mu ,     T_i,mu = <b_i|chi_mu(k)> ,

b_i any orthonormal basis of that space. It does not depend on which one, nor
on the phases of the bands, and w(-k) = w(k)^*. With populations of the
'symmetric' order these are the Loewdin orbitals of the molecule. Then

    |h_k> = sum_mu c_mu,h w_mu(k)

with the real eigenvectors c of the mean over k of <w_mu(k)|H(k)|w_nu(k)>: the
levels of the molecule in its cell, without the hopping to its images. The
same c at every k serves equal levels too (the pi* pair of CO): whatever
combination of them c holds, it is the same at every k, and the diabats below
depend on their span alone. The pair h -> e of these orbitals has its hole and
its electron in one cell.

ONE IMAGE OF THE MOLECULE. The coordinates of a cell may put the atoms of one
molecule into different images of it. The Bloch orbital of an atom written at
R + L is exp(-ik.L) times that of the atom at R, so the mean over k would keep
the bonds between the atoms as they are written and lose those across the
boundary. `whole_molecule` therefore finds the lattice vector L of every atom
that puts the molecule together, and chi_mu(k) above is the Bloch orbital of the
atom there. A molecule bonded to its own image has no such L and is refused.

THE NORM of x is what the Pauli principle leaves of the excitation. For filled
and empty levels

    |x|^2 = mean over k of n_h (1 - n_e) ,

n the filling (0 to 1) of the orbital. Partly filled levels lower it further,
since s_mn^2 counts m -> n less the excitation n -> m. A norm far from 1 says
that this is no excitation of the molecule any more (`MOLECULAR_PAIR_NORM_BAR`).

THE DIABATS are the lowest eigenvectors of the operator among these vectors
(for the full problem, of the pencil among (x, 0) and (0, x)). Charge-transfer
pairs are no diabats here: they are a continuum, and stay among the pairs that
`src.fragments.spectral_fold` folds in.

This module sees the `SinglesOperator` protocol of `src.fragments.partition`
and, handed in, the pairs of the operator: `transitions`, for every k-point
(m, n, f_m - f_n).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np
from pyscf import gto
from pyscf.data.radii import COVALENT

from src.Base.numerics.constants import (BOHR_TO_ANGSTROM,
                                         CONFORMER_BOND_SCALE,
                                         FRAGMENT_PHASE_SEED,
                                         KPOINT_TIME_REVERSAL_TOL,
                                         OVERLAP_NULL_CUT)
from src.Base.pyscf.kpoint_mean_field import without_placeholders
from src.Base.utils.linear_algebra.krylov import root_driven_solve
from src.Base.utils.parallel.mpi_grid import lockstep
from src.fragments.localization import fragment_ao_indices
from src.fragments.kpoint_localization import KPointFragmentOrbitals
from src.fragments.partition import flag_numerics
from src.SingleReference.LinearResponse.casida import casida_solve

# A molecular pair whose vector has a smaller norm is flagged: a tenth of the excitation, 1 - norm^2, is then blocked. In a
# tight-binding model of one filled and one empty level beside a metal the energy of the diabat moves by 0.73 Ha times the blocked
# weight as long as the norm is above 0.97, and by more than in proportion below. H2 beside a ladder of hydrogen atoms has norm
# 0.98 at 1.5 A, 0.97 at 1.25 A and 0.94 at 1.0 A, closer than the atoms in the ladder are to each other. A temperature
# alone takes it to 0.98 at 0.1 Ha.
MOLECULAR_PAIR_NORM_BAR = 0.95

# Bohr. Two images of an atom whose distances from the rest of the molecule differ by less are equally near: coordinates
# in files have three digits or more behind the point, in Angstrom.
EQUAL_DISTANCES = 2e-3


def whole_molecule(cell, atoms):
    """(n, 3) integers: the lattice vectors that move the `atoms` of `cell` into one image of the molecule, zero for the first.

    From the first atom on, the atom nearest to those already placed joins them, in its nearest image. Refused, since the
    choice would be arbitrary, is a molecule with a bond (a distance below CONFORMER_BOND_SCALE times the sum of the covalent
    radii) to its own image, and one with a part that is equally near in two images."""
    atoms = list(atoms)                                      # a tuple would be an index of its own for every axis
    lattice, x = cell.lattice_vectors(), cell.atom_coords()[atoms]
    inverse = np.linalg.inv(lattice)
    planes = np.linalg.norm(inverse, axis=0)                 # 1 / distance of the lattice planes
    charge = [gto.charge(cell.atom_symbol(a)) for a in atoms]
    if max(charge) >= len(COVALENT):
        raise ValueError(f'no covalent radius tabulated for Z = {max(charge)}')
    radius, n, near = COVALENT[charge], len(atoms), {}

    def named(i):
        return f'{cell.atom_symbol(atoms[i])} (atom {atoms[i]})'

    for i, j in itertools.combinations_with_replacement(range(n), 2):
        apart = (x[j] - x[i]) @ inverse
        first = -np.round(apart)
        bond = CONFORMER_BOND_SCALE * (radius[i] + radius[j])
        reach = max(bond, np.linalg.norm((apart + first) @ lattice)) + EQUAL_DISTANCES
        steps = [np.arange(-m, m + 1) for m in np.floor(reach * planes + 0.5).astype(int)]
        images = first + np.stack(np.meshgrid(*steps, indexing='ij'), axis=-1).reshape(-1, 3)
        distance = np.linalg.norm((apart + images) @ lattice, axis=1)
        near[i, j] = [(d, bond, t) for d, t in zip(distance, images.astype(int)) if d < reach]
    placed = {0: np.zeros(3, int)}
    while len(placed) < n:
        steps = [(d, j, placed[i] + t) if i in placed else (d, i, placed[j] - t)
                 for (i, j), images in near.items() if (i in placed) != (j in placed) for d, _, t in images]
        shortest, atom, at = min(steps, key=lambda step: step[0])
        if any(j == atom and d < shortest + EQUAL_DISTANCES and np.any(t != at) for d, j, t in steps):
            raise ValueError(f'{named(atom)} is equally near to the rest of the molecule in two images, {shortest * BOHR_TO_ANGSTROM:.2f} A '
                             'away: the molecule cannot be told from its images')
        placed[atom] = at
    for (i, j), images in near.items():
        for d, bond, t in images:
            if d < bond and np.any(t != placed[j] - placed[i]):
                raise ValueError(f'{named(i)} has a bond of {d * BOHR_TO_ANGSTROM:.2f} A to {named(j)} in another image of the molecule: a '
                                 'chain or layer has bands, and no orbitals of one molecule')
    return np.array([placed[i] for i in range(n)])


@dataclass(frozen=True)
class MolecularOrbitals:
    """The orbitals of the molecule at every k-point, conjugate at -k."""
    coefficients: np.ndarray       # (nk, nmo, n) <mk|j_k> over the bands, 0 in a place without one
    combinations: np.ndarray       # (nao of the molecule, n) c, the same at every k
    levels: np.ndarray             # (n,) of the mean of H over k, Hartree
    dispersion: np.ndarray         # (n,) largest |<j|H(k)|j> - level|, Hartree
    filling: np.ndarray            # (nk, n) 0 to 1

    @classmethod
    def from_localized(cls, localized, overlaps, ao_a, levels, occupations, phases=None):
        """localized: a `KPointFragmentOrbitals` with spaces='all'; overlaps[k]
        of the atomic orbitals, ao_a the molecule's; levels, occupations:
        (nk, nmo) of the bands `localized` is made of, occupations 0 to 2; at a
        k-point with fewer bands than another what stands behind them is not read.
        phases: (nk, len(ao_a)) that take the Bloch orbitals ao_a to those of
        the atoms in one image; None where they are written in one."""
        if any(len(at_k) != 1 for at_k in localized.spaces):
            raise ValueError("the molecule's orbitals need all bands localized "
                             "together (spaces='all')")
        ao_a, coefficients = np.asarray(ao_a), []
        e, f = np.array(levels, float), np.array(occupations, float)
        phases = np.ones((len(overlaps), len(ao_a))) if phases is None else phases
        for k, ((space,), c, s) in enumerate(zip(localized.spaces, localized.mo_coeff, overlaps)):
            if space.n_a != len(ao_a):
                raise ValueError(f'k-point {k}: {space.n_a} orbitals on the molecule, which has {len(ao_a)} atomic orbitals: '
                                 f'no basis of its own at every k-point')
            b = space.columns(0)
            u, size, v = np.linalg.svd(b.conj().T @ (c.conj().T @ (s[:, ao_a] * phases[k])), full_matrices=False)
            if size[-1] ** 2 < OVERLAP_NULL_CUT:
                raise ValueError(f'k-point {k}: the space on the molecule misses a combination of its atomic orbitals')
            coefficients.append(b @ u @ v)
            if np.isnan(e[k, :len(b)]).any():
                raise ValueError(f'k-point {k}: a level that has an orbital is no number (NaN)')
            if len(b) < e.shape[1]:
                coefficients[k] = np.pad(coefficients[k], ((0, e.shape[1] - len(b)), (0, 0)))
                e[k, len(b):] = f[k, len(b):] = 0.0
        w = np.array(coefficients)
        h = np.einsum('kmi,km,kmj->kij', w.conj(), e, w, optimize=True)
        mean = h.mean(axis=0)
        off = float(np.abs(mean.imag).max())
        if off > KPOINT_TIME_REVERSAL_TOL:
            raise ValueError(f'the mean over k of H on the molecule is not real (by {off:.1e} Ha): the k-points or the levels are '
                             'without time reversal')
        own, c = np.linalg.eigh(0.5 * (mean.real + mean.real.T))
        w = w @ c
        at_k = np.einsum('kmi,km,kmi->ki', w.conj(), e, w, optimize=True).real
        filling = np.einsum('kmi,km->ki', np.abs(w) ** 2, 0.5 * f)
        return cls(w, c, own, np.abs(at_k - own).max(axis=0), filling)

    @classmethod
    def from_mf(cls, mf, fragments, **options):
        """From a restricted k-point mean field, or a copy of it with quasiparticle
        orbitals; fragments: two lists of atoms, the molecule first; `options` go to
        `KPointFragmentOrbitals.from_mf`. The atoms of the molecule may be written in
        different images (`whole_molecule`). Every rank gets rank 0's."""
        mf = without_placeholders(mf)
        localized = KPointFragmentOrbitals.from_mf(mf, fragments, spaces='all', **options)
        ao_a = fragment_ao_indices(mf.cell, fragments)[0]
        overlaps = mf.get_ovlp()

        def solve(_):
            moved = whole_molecule(mf.cell, fragments[0]) @ mf.cell.lattice_vectors()
            sizes = [last - first for first, last in mf.cell.aoslice_by_atom()[fragments[0], 2:]]
            phases = np.repeat(np.exp(-1j * np.asarray(mf.kpts) @ moved.T), sizes, axis=1)
            return cls.from_localized(localized, overlaps, ao_a, mf.mo_energy, mf.mo_occ, phases)
        return root_driven_solve(solve)


@dataclass
class MolecularPairs:
    """The vectors x of the molecule's excitations, as they are: not of norm 1."""
    vectors: np.ndarray            # (n_ov, n)
    norms: np.ndarray              # (n,) |x|
    pairs: list                    # (h, e) of every vector
    blocking: np.ndarray           # (n,) mean over k of n_h (1 - n_e)
    flags: dict = field(default_factory=dict)


def molecular_pairs(orbitals, transitions, holes=None, electrons=None, progress=print):
    """The `MolecularPairs` h -> e of `orbitals` (`MolecularOrbitals`).

    transitions: the operator's pairs, for every k-point (m, n, f_m - f_n).
    holes, electrons: indices of the orbitals, by default those more and those
    less than half filled in the mean over k. The norm of every vector is told
    to `progress`; one below MOLECULAR_PAIR_NORM_BAR is flagged
    'molecular_pair_blocked'."""
    mean = orbitals.filling.mean(axis=0)
    holes = np.flatnonzero(mean > 0.5) if holes is None else np.asarray(holes, int)
    electrons = np.flatnonzero(mean <= 0.5) if electrons is None else np.asarray(electrons, int)
    if not (len(holes) and len(electrons)):
        raise ValueError(f'fillings {np.round(mean, 3)} of the molecule\'s orbitals: no excitation without a hole and an electron')
    if len(transitions) != len(orbitals.coefficients):
        raise ValueError(f'pairs of {len(transitions)} k-points for orbitals of {len(orbitals.coefficients)}')
    rows = []
    for w, (m, n, weight) in zip(orbitals.coefficients, transitions):
        s = np.sqrt(0.5 * np.asarray(weight, float) / len(transitions))
        x = s[:, None, None] * w[np.ix_(m, holes)].conj()[:, :, None] * w[np.ix_(n, electrons)][:, None, :]
        rows.append(x.reshape(len(s), -1))
    x = lockstep(np.ascontiguousarray(np.concatenate(rows)), check=True)
    pairs = [(int(h), int(e)) for h in holes for e in electrons]
    norms = np.linalg.norm(x, axis=0)
    f = orbitals.filling
    blocking = np.array([np.mean(f[:, h] * (1.0 - f[:, e])) for h, e in pairs])
    if progress is not None:
        for (h, e), size, free in zip(pairs, norms, blocking):
            progress(f'molecular pair {h} -> {e}: norm {size:.4f}; square {size ** 2:.4f}, mean of n_h (1 - n_e) {free:.4f}')
    flags, low = {}, norms < MOLECULAR_PAIR_NORM_BAR
    if low.any():
        named = [pair for pair, x_low in zip(pairs, low) if x_low]
        flag_numerics(flags, 'molecular_pair_blocked',
                      f'molecular pairs {named} have norms {np.round(norms[low], 3)}, below {MOLECULAR_PAIR_NORM_BAR}: the Pauli '
                      f'principle blocks a part of them, and what is left is mixed with the metal', pairs=named, norms=norms[low])
    return MolecularPairs(x, norms, pairs, blocking, flags)


@dataclass
class MetalDiabats:
    """Diabats for `src.fragments.spectral_fold`."""
    p: np.ndarray                  # (dim, n) P^+ S P = 1, in the operator's own basis
    energies: np.ndarray           # (n,) of K among the molecular pairs, Hartree
    weights: np.ndarray            # (pairs, n) coefficients on the orthonormalized pairs (X + Y in the full problem)
    molecular: MolecularPairs


def _real(m, what):
    """The symmetric real part of a matrix among the molecular pairs, which has to be all of it."""
    off = float(np.abs(m - m.real.T).max())
    if off > KPOINT_TIME_REVERSAL_TOL:
        raise ValueError(f'the {what} among the molecular pairs is not real and symmetric (by {off:.1e}): the vectors and the '
                         'operator belong to other orbitals, or time reversal is broken')
    return 0.5 * (m.real + m.real.T)


def metal_diabats(operator, orbitals, molecular, n):
    """The `MetalDiabats` of the n lowest eigenvectors of `operator` among the
    vectors of `molecular`, orthonormalized symmetrically (Loewdin), which keeps
    each closest to the pair it comes from.

    orbitals: the `MolecularOrbitals`; the sign of a diabat is that of its
    transition density between two fixed vectors (`partition.diabat_phase`)."""
    x = molecular.vectors
    if len(x) != operator.n_ov:
        raise ValueError(f'vectors over {len(x)} pairs for an operator of {operator.n_ov}')
    if not 1 <= n <= x.shape[1]:
        raise ValueError(f'{n} diabats from {x.shape[1]} molecular pairs')
    blocked = [pair for pair, size in zip(molecular.pairs, molecular.norms) if size ** 2 < OVERLAP_NULL_CUT]
    if blocked:
        raise ValueError(f'the molecular pairs {blocked} are blocked altogether (norms {np.round(molecular.norms, 4)}), and what is left '
                         'is rounding: leave their orbitals out of `holes` or `electrons`')
    if getattr(operator, 'time_reversal', None) is False:
        raise ValueError('the levels of the operator at k and -k differ by more than the error of their continuation: the diabats need '
                         'time reversal')
    # real, as K is below: c is real, and x at -k the complex conjugate of x at k
    overlap = _real(x.conj().T @ x, 'overlap')
    scale = molecular.norms
    size, turn = np.linalg.eigh(overlap / np.outer(scale, scale))
    if size[0] < OVERLAP_NULL_CUT:
        raise ValueError(f'the {len(size)} molecular pairs are linearly dependent')
    to_unit = (turn / np.sqrt(size)) @ turn.T / scale[:, None]
    q = x @ to_unit
    k = operator.apply(q if operator.tda else np.vstack([q, np.zeros_like(q)]))

    def solve(_):
        parts = [_real(q.conj().T @ k[at:at + len(q)], 'operator') for at in range(0, len(k), len(q))]
        if operator.tda:
            energies, c = np.linalg.eigh(parts[0])
            halves = [c[:, :n]]
        else:
            energies, *halves = casida_solve(*parts)
            halves = [half[:, :n] for half in halves]
        a, b = np.random.default_rng(FRAGMENT_PHASE_SEED).standard_normal((2, len(orbitals.combinations)))
        left, right = a @ orbitals.combinations, b @ orbitals.combinations
        density = np.array([left[h] * right[e] for h, e in molecular.pairs])
        weights = sum(halves)
        sign = np.where(density @ to_unit @ weights < 0.0, -1.0, 1.0)
        return energies[:n], weights * sign, np.vstack([q @ (half * sign) for half in halves])
    energies, weights, p = root_driven_solve(solve)
    return MetalDiabats(p, energies, weights, molecular)
