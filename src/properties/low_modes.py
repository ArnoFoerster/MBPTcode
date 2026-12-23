"""The softest normal modes of a surface from products of its analytic Hessian
with a few directions, beside a cheap Hessian of the same molecule.

An analytic Hessian costs one response solve a direction (`hessian_vectors` of
the BSE@GW and dRPA surfaces), 3N of them for the whole matrix. Huang-Rhys
factors and thermal populations put their weight on the soft modes, and a cheap
Hessian (the ground state's for an excited state, a density functional's for
the dRPA one) already points along them. Two uses of that:

    low_modes       the n softest modes of the exact Hessian, converged: a
                    Davidson iteration started on the cheap Hessian's softest
                    modes and preconditioned with its eigenvalues
    hybrid_hessian  a whole Hessian from one batch of m products: exact on the
                    cheap Hessian's m softest modes and on their coupling to
                    every other direction, the cheap one between the rest

Both take `products`, a function from directions (3N, k) in Bohr to H v in
Ha/Bohr, atom-major: `lambda v: surface.hessian_vectors(v, mol)[0]`. Each call
repeats what a Hessian needs once whatever its number of directions (the mean
field's own Hessian among it), so directions are handed over in blocks.
"""
import numpy as np
from scipy.sparse.csgraph import connected_components

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (HARTREE_TO_CM, LOW_MODE_COUPLING_TOL,
                                         LOW_MODE_DEGENERACY_REL,
                                         LOW_MODE_LEAD_TOL_CM,
                                         LOW_MODE_MAXITER, LOW_MODE_MIXING_REL,
                                         LOW_MODE_TOL_CM)
from src.properties.optimize import cartesian_hessian
from src.properties.vibronic import normal_modes


class LowModesNotConverged(RuntimeWarning):
    """A soft mode of `low_modes` whose residual allows a frequency error
    above the tolerance: kept and flagged 'low_modes_not_converged'."""


def signed_root(curvature):
    """Frequencies of mass-weighted curvatures, imaginary ones negative."""
    return np.sign(curvature) * np.sqrt(np.abs(curvature))


def pair_field(mol):
    """(3N, 3N): springs along and across every pair of atoms, their constants
    a function of the pair's elements and distance: a force field with every
    symmetry the molecule has."""
    x = np.asarray(mol.atom_coords())
    z = np.sqrt(np.asarray(mol.atom_charges(), float))
    n = len(x)
    field = np.zeros((n, 3, n, 3))
    for a in range(n):
        for b in range(a):
            d = x[a] - x[b]
            r = np.linalg.norm(d)
            k = z[a] * z[b] / r ** 2 * (np.outer(d, d) / r ** 2
                                        + np.eye(3) / r)
            field[a, :, a] += k
            field[b, :, b] += k
            field[a, :, b] -= k
            field[b, :, a] -= k
    return field.reshape(3 * n, 3 * n)


def species_leads(mol, basis, masses, curvature):
    """(modes, k): the softest mode of every symmetry species, and those
    degenerate with it, as columns over `basis` (mass-weighted modes,
    ascending in `curvature`).

    Two modes `pair_field` couples, directly or through others, are of one
    species; modes of different species it leaves uncoupled to
    LOW_MODE_COUPLING_TOL. A molecule without symmetry is one species, or a
    few where modes are far apart. Noise in a Hessian mixes modes it has at
    almost one frequency whatever their species, so modes within
    LOW_MODE_MIXING_REL of each other are first turned into those the field
    leaves uncoupled."""
    size = len(curvature)
    weighted = basis / np.repeat(masses, 3)[:, None] ** 0.5
    coupling = weighted.T @ pair_field(mol) @ weighted
    turn = np.eye(size)
    steps = np.diff(curvature) > LOW_MODE_MIXING_REL * np.abs(curvature[1:])
    for block in np.split(np.arange(size), np.flatnonzero(steps) + 1):
        turn[np.ix_(block, block)] = np.linalg.eigh(
            coupling[np.ix_(block, block)])[1]
    coupling = turn.T @ coupling @ turn
    own = np.sqrt(np.diag(coupling))
    species = connected_components(
        np.abs(coupling) > LOW_MODE_COUPLING_TOL * np.outer(own, own),
        directed=False)[1]
    leads = []
    for s in np.unique(species):
        of = np.flatnonzero(species == s)
        off = np.abs(curvature[of] - curvature[of[0]])
        leads += of[off <= LOW_MODE_DEGENERACY_REL
                    * np.abs(curvature[of[0]])].tolist()
    return turn[:, sorted(leads)]


def low_modes(products, mol, cheap, n, tol_cm=LOW_MODE_TOL_CM,
              maxiter=LOW_MODE_MAXITER, info=None):
    """(omega (n,) in Hartree, modes (3N, n) mass-weighted, masses): the n
    softest vibrational modes of the Hessian behind `products`, rigid motions
    projected out, in the conventions of `vibronic.normal_modes`.

    Both Hessians conserve the molecule's symmetry, so the residuals never
    lead into a species the starting space lacks: it holds the cheap
    Hessian's n + 2 softest modes and the softest of every species
    (`species_leads`). A species' softest mode of the exact Hessian may be
    one the cheap Hessian ranks higher, reached through the residual of the
    mode started on: as many modes as were started are converged, those above
    the n softest to LOW_MODE_LEAD_TOL_CM.

    cheap: a Hessian of the same molecule, (natm, natm, 3, 3) or (3N, 3N).
    tol_cm: the bound the residual r of each mode sets on its frequency's
    error, min(|r| / omega, sqrt |r|), in cm^-1. `info` takes the bounds, the
    directions multiplied and the iterations."""
    omega0, basis, masses, _ = normal_modes(None, mol, hess=cheap)
    size = basis.shape[1]
    if not 1 <= n <= size:
        raise ValueError(f'n={n}: between 1 and the {size} vibrational modes')
    w = np.repeat(masses, 3)[:, None] ** -0.5
    # the exact Hessian in the cheap one's vibrational modes, whose own
    # curvatures are then the preconditioner
    cheap_curvature = omega0 * np.abs(omega0)
    V = extended(np.eye(size)[:, :min(n + 2, size)],
                 species_leads(mol, basis, masses, cheap_curvature))
    followed = V.shape[1]
    tol = np.full(followed, max(tol_cm, LOW_MODE_LEAD_TOL_CM))
    tol[:n] = tol_cm
    AV = np.zeros((size, 0))
    for step in range(1, maxiter + 1):
        fresh = V[:, AV.shape[1]:]
        AV = np.hstack([AV, basis.T @ (w * products(w * (basis @ fresh)))])
        block = V.T @ AV
        curvature, c = np.linalg.eigh(0.5 * (block + block.T))
        curvature, c = curvature[:followed], c[:, :followed]
        vectors = V @ c
        residual = AV @ c - vectors * curvature
        size_r = np.linalg.norm(residual, axis=0)
        omega = signed_root(curvature)
        bound = HARTREE_TO_CM * np.minimum(
            size_r / np.maximum(np.abs(omega), 1e-12), np.sqrt(size_r))
        open_ = bound > tol
        if not open_.any() or V.shape[1] == size:
            break
        gap = cheap_curvature[:, None] - curvature[None, open_]
        floor = 0.1 * np.abs(cheap_curvature).max() / size
        gap = np.where(np.abs(gap) < floor, np.copysign(floor, gap), gap)
        V = extended(V, residual[:, open_] / gap)
    if info is not None:
        info.update(bound_cm=bound[:n], directions=AV.shape[1], iterations=step)
    if open_.any() and AV.shape[1] < size:
        flag('low_modes_not_converged',
             f'the {n} softest modes are converged to {bound[:n].max():.2g} '
             f'cm^-1 only after {step} iterations and {AV.shape[1]} '
             f'directions (tolerance {tol_cm:g}), {int(open_[n:].sum())} '
             'of the modes followed beside them are still moving; kept',
             LowModesNotConverged)
    return omega[:n], basis @ vectors[:, :n], masses


def extended(V, new):
    """V with the parts of `new` outside its span, orthonormal."""
    for t in new.T:
        size = np.linalg.norm(t)
        for _ in range(2):
            t = t - V @ (V.T @ t)
        left = np.linalg.norm(t)
        if V.shape[1] < V.shape[0] and left > 1e-10 * size:
            V = np.hstack([V, (t / left)[:, None]])
    return V


def hybrid_hessian(products, mol, cheap, m):
    """(natm, natm, 3, 3): `cheap` with its m softest vibrational modes'
    columns replaced by the exact Hessian's. With V those modes
    (mass-weighted) and D = (H - H_cheap) V,

        H_cheap + D V^T + V D^T - V (V^T D) V^T,

    whose product with V is H V. The block between the other directions stays
    the cheap Hessian's, so a stiff frequency is as good as the cheap one."""
    _, modes, masses, h0 = normal_modes(None, mol, hess=cheap)
    if not 1 <= m <= modes.shape[1]:
        raise ValueError(f'm={m}: between 1 and the {modes.shape[1]} '
                         f'vibrational modes')
    V = modes[:, :m]
    root = np.repeat(masses, 3)[:, None] ** 0.5
    D = (products(V / root) - h0 @ (V / root)) / root
    block = V.T @ D
    change = D @ V.T
    change = change + change.T - V @ (0.5 * (block + block.T)) @ V.T
    h = cartesian_hessian(h0, mol.natm) + root * change * root.T
    return h.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
