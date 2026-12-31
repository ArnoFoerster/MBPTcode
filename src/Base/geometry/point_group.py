"""A walk held in the point group of its start.

A walk that starts at a symmetric geometry and is nudged off it (`start_nudge`)
can reach a symmetry-broken minimum, which is what an excited state with a
Jahn-Teller or pseudo-Jahn-Teller distortion needs. Where the minimum keeps
the point group, the nudge only does harm: two states of different irreps,
which cross without mixing in the group, mix once the walk leaves it. Where
they are close, the state followed then passes between two roots within a
fraction of a step (an avoided crossing the symmetry would forbid).

`HeldPointGroup` holds a walk in the group: its start is the geometry
symmetrized onto the group, its nudge and its force are projected onto the
totally symmetric displacements, so every geometry it visits keeps the group
up to rounding, and the excited state keeps its irrep.

The group is pyscf's largest abelian point group of the start (its
`detect_symm` at HOLD_POINT_GROUP_TOL_BOHR), in its standard frame; the
operations act on the coordinates relative to the frame's origin. Linear
molecules and atoms are not held: their walks have a frame of their own.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
from pyscf.symm import geom, param

from src.Base.numerics.constants import (CHARACTER_SAMPLE_SEED,
                                         CHARACTER_SAMPLE_SPREAD_BOHR,
                                         CHARACTER_SAMPLES_PER_ATOM,
                                         HOLD_POINT_GROUP_TOL_BOHR)


#: the group the walk being run is held in (`holding`), None outside one
_HELD = ContextVar('held_point_group', default=None)


def held():
    """The `HeldPointGroup` the walk being run is held in, or None."""
    return _HELD.get()


@contextmanager
def holding(hold):
    """Run a walk held in `hold` (a `HeldPointGroup`, or None for a walk held
    in none): `optimize.walk_evaluate`, which every evaluation of either
    optimizer and of its refreeze passes goes through, projects the force onto
    the group's totally symmetric displacements while it runs."""
    token = _HELD.set(hold)
    try:
        yield hold
    finally:
        _HELD.reset(token)


class PointGroupNotHeld(ValueError):
    """The start has no point group to hold, or is not close to the one
    detected."""


@contextmanager
def _detection_tolerance():
    """pyscf's symmetry detection at HOLD_POINT_GROUP_TOL_BOHR (its
    module-level TOLERANCE)."""
    held, geom.TOLERANCE = geom.TOLERANCE, HOLD_POINT_GROUP_TOL_BOHR
    try:
        yield
    finally:
        geom.TOLERANCE = held


@dataclass(frozen=True)
class HeldPointGroup:
    """An abelian point group a walk is held in.

    group: the group's name (pyscf's, e.g. 'C2v').
    origin: (3,) Bohr, the frame's origin in the molecule's coordinates.
    axes: (3, 3), the frame's axes as rows in the molecule's coordinates.
    rotations: (n_op, 3, 3), each operation in the frame.
    images: (n_op, natm), the atom each atom is carried to by each operation.
    """

    group: str
    origin: np.ndarray
    axes: np.ndarray
    rotations: np.ndarray
    images: np.ndarray

    def _average(self, field):
        """(natm, 3) in the frame: the group average of `field`, a vector per
        atom given in the frame, sum_g R_g^T field[image_g(i)] / |G|."""
        out = np.zeros_like(field)
        for r, image in zip(self.rotations, self.images):
            out += field[image] @ r
        return out / len(self.rotations)

    def symmetrize(self, coords):
        """(natm, 3) Bohr: `coords` averaged onto the group."""
        c = (np.asarray(coords, float).reshape(-1, 3) - self.origin) @ self.axes.T
        return self._average(c) @ self.axes + self.origin

    def project(self, field):
        """(natm, 3): the totally symmetric part of `field`, a vector per atom
        (a displacement or a force) in the molecule's coordinates."""
        f = np.asarray(field, float).reshape(-1, 3) @ self.axes.T
        return self._average(f) @ self.axes

    def asymmetry(self, coords):
        """Bohr: the largest atomic distance of `coords` from its symmetrized
        geometry."""
        c = np.asarray(coords, float).reshape(-1, 3)
        return float(np.linalg.norm(c - self.symmetrize(c), axis=1).max())

    def images_of(self, points):
        """(n_op, n_points, 3) Bohr: each operation applied to `points`
        (n_points, 3), given in the molecule's coordinates."""
        p = (np.asarray(points, float) - self.origin) @ self.axes.T
        return np.array([(p @ r.T) @ self.axes + self.origin
                         for r in self.rotations])

    def irrep_name(self, characters):
        """The group's irrep with the characters `characters` (one per
        operation, in the group's operation order, rounded to +-1), or None
        where no irrep has them."""
        signs = tuple(int(np.sign(c)) for c in characters)
        for row in param.CHARACTER_TABLE[self.group]:
            if tuple(row[1:]) == signs:
                return row[0]
        return None

    def record(self):
        """What a walk record keeps of the group."""
        return {'group': self.group, 'n_operations': int(len(self.rotations)),
                'tol_bohr': HOLD_POINT_GROUP_TOL_BOHR}


def held_point_group(mol):
    """The `HeldPointGroup` of `mol`'s geometry, detected at
    HOLD_POINT_GROUP_TOL_BOHR.

    Refused (`PointGroupNotHeld`) where the geometry has no symmetry element
    (C1), where it is linear or an atom, where pyscf's abelian subgroup of the
    group has no operations of order two to hold (S6 gives C3, S8 gives C4),
    and where the group's images of the atoms are not unique (a geometry
    within the tolerance of two arrangements)."""
    tol = HOLD_POINT_GROUP_TOL_BOHR
    atoms = [(mol.atom_symbol(i), np.asarray(mol.atom_coord(i), float))
             for i in range(mol.natm)]
    with _detection_tolerance():
        group, origin, axes = geom.detect_symm(atoms)
    if group in ('Dooh', 'Coov', 'SO3'):
        raise PointGroupNotHeld(
            f'the start is {"linear" if group != "SO3" else "an atom"} '
            f'({group}): a linear walk keeps its axis frame, not a held group')
    # the largest abelian subgroup, the group the roots are labelled in
    full = group
    group, axes = geom.get_subgroup(full, axes)
    if group == 'C1':
        raise PointGroupNotHeld(
            f'the start has no point-group symmetry within {tol} Bohr: there '
            'is no group to hold')
    if group not in geom.OPERATOR_TABLE:
        raise PointGroupNotHeld(
            f'the start is {full}, which pyscf labels in its subgroup {group}: '
            'only D2h and its subgroups can be held. Start from a geometry of '
            'lower symmetry, or walk without holding the point group')
    table = geom.symm_ops(group)
    # pyscf gives the inversion 'i' as the scalar -1, every other operation
    # as a 3x3 matrix
    rotations = np.array([np.asarray(table[name], float) * np.eye(3)
                          if np.ndim(table[name]) == 0 else table[name]
                          for name in geom.OPERATOR_TABLE[group]], float)
    origin = np.asarray(origin, float)
    axes = np.asarray(axes, float)
    coords = (np.array([c for _, c in atoms]) - origin) @ axes.T
    symbols = [s for s, _ in atoms]
    images = []
    for r in rotations:
        moved = coords @ r.T
        image = []
        for i, s in enumerate(symbols):
            d = np.linalg.norm(coords - moved[i], axis=1)
            d[[k for k, t in enumerate(symbols) if t != s]] = np.inf
            j = int(np.argmin(d))
            if d[j] > 10 * tol or np.sum(d <= 10 * tol) != 1:
                raise PointGroupNotHeld(
                    f'{group}: atom {i} ({s}) has no unique image under an '
                    'operation of the group')
            image.append(j)
        images.append(image)
    images = np.array(images, int)
    # image_g(i) = j with R_g x_i = x_j; the average reads field[j] for atom i
    # through R_g^T, so `images` is used as the gather index per operation
    return HeldPointGroup(group, origin, axes, rotations, images)


def transition_characters(hold, mol, mo_coeff, nocc, x, y=None):
    """(characters, purity) of one excited state in `hold`'s group, at the
    geometry `mol` as it is evaluated (not a symmetrized copy).

    The transition density rho(r) = sum_ia (X + Y)_ia phi_i(r) phi_a(r) of an
    abelian group's irrep is carried into chi_g rho(r) by every operation g,
    so chi_g = <rho(g r), rho(r)> / <rho(r), rho(r)> over seeded points
    around the atoms, in the frame and operation order the walk is held in:
    the group is never detected again, so the B1/B2 axes of C2v cannot
    swap between geometries. purity is the smallest |chi_g|, 1 for a state
    of one irrep at a symmetric geometry."""
    t = np.asarray(x, float).ravel()
    if y is not None:
        t = t + np.asarray(y, float).ravel()
    c = np.asarray(mo_coeff, float)
    nvir = c.shape[1] - int(nocc)
    if t.size != int(nocc) * nvir:
        raise ValueError(f'an excitation vector of {t.size} pairs against '
                         f'{nocc} occupied and {nvir} virtual orbitals')
    t = t.reshape(int(nocc), nvir)
    rng = np.random.default_rng(CHARACTER_SAMPLE_SEED)
    coords = np.asarray(mol.atom_coords(), float)
    points = (np.repeat(coords, CHARACTER_SAMPLES_PER_ATOM, axis=0)
              + CHARACTER_SAMPLE_SPREAD_BOHR * rng.standard_normal(
                  (len(coords) * CHARACTER_SAMPLES_PER_ATOM, 3)))

    def density(p):
        mo = mol.eval_gto('GTOval_sph' if not mol.cart else 'GTOval_cart',
                          p) @ c
        return np.einsum('pi,ia,pa->p', mo[:, :nocc], t, mo[:, nocc:])
    rho = density(points)
    norm = float(rho @ rho)
    chars = np.array([float(density(q) @ rho) / norm
                      for q in hold.images_of(points)])
    return chars, float(np.abs(chars).min())
