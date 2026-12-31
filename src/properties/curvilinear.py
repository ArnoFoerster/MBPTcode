"""Displacements between two geometries in curvilinear (valence internal)
coordinates, for Huang-Rhys factors on the ground-state normal modes.

The straight Cartesian line between two minima is the wrong path whenever a
group rotates. A methyl or amino group turned by 45 degrees moves its hydrogens
along a chord of the circle they sweep, so the Cartesian difference shortens
every C-H bond by ~(1 - cos 22.5) of its length and projects onto the C-H
stretches at 3000 cm^-1; the harmonic sum rule sum_k S_k omega_k then counts
that artefact as reorganization. Bond lengths, valence angles and dihedrals
change by exactly what the two geometries differ by, so the displacement
measured in them and mapped linearly to Cartesians at the reference puts a
rotation on the torsions and nothing on the stretches.

The map follows Reimers, J. Chem. Phys. 115, 9103 (2001): the normal
coordinates are linear in the internal ones at the geometry where the Hessian
was taken,

    dq = (B M^-1/2)^+ ds,

with B = ds/dx the Wilson B matrix there (Wilson, Decius and Cross, Molecular
Vibrations, 1955) and ds = s(R_b) - s(R_a) the change of the primitive
internals, dihedrals taken modulo 2 pi. Linearizing anywhere else expands the
displacement in another frame than the one the modes live in. Directions the
primitives do not span (the rigid-body ones, a bend through a linear angle) keep
their Cartesian displacement, so a small displacement reproduces the Cartesian
projection exactly.

The same linear map gives the Duschinsky matrix in curvilinear coordinates
(Reimers 2001; Cerezo, Zuniga, Requena, Avila Ferrer and Santoro, J. Chem.
Theory Comput. 9, 4947 (2013)): a normal coordinate of the ground state moves
the internals by A_g l_g, A = B M^-1/2 at each state's own minimum, and the
excited normal coordinates that move them alike are

    J = L_e^T [ A_e^+ A_g + (1 - A_g^+ A_g) ] L_g,

which is the Wilson GF route's L_e^-1 L_g (with each state's own G matrix)
where the primitives span every vibration; what they do not span at the
ground minimum (a bend through a linear angle) keeps its Cartesian
displacement. A torsion stays a torsion in both states instead of turning into
the stretches its chord shortens. J is not orthogonal: the two G matrices
differ, and the deviation measures how far the two linearizations disagree. At
one geometry J is the Cartesian overlap L_e^T L_g.

The internals are those every geometry of a comparison defines (`primitives`),
so displacements between three minima add up exactly only where no angle is
linear, and no atom planar, at some of them alone.
"""
import itertools
from collections import Counter
from typing import NamedTuple, Sequence

import numpy as np

from src.Base.numerics.constants import (CURVILINEAR_LINEAR_ANGLE_DEG,
                                         CURVILINEAR_PINV_RCOND,
                                         CURVILINEAR_PLANAR_CENTRE)
from src.properties.conformers import dihedral_frame, dihedral_radians, molecular_graph
from src.properties.vibronic import huang_rhys_of


class Primitives(NamedTuple):
    """Valence internals as tuples of atom indices.

    umbrellas: (c, i, j, k, ...), an atom c and all its neighbours in their
    order around it. The axis is the normal of the polygon (its vector area)
    that the ends of the unit bond vectors span. The values are the signed
    elevation of every bond over the plane normal to the axis, and the angle
    about the axis from every bond to the next, whose sum is 2 pi. Three bonds
    have one common elevation and four have two, each shared by two opposite
    bonds, so these values never contradict each other. They take the place of
    the valence angles at c, which change only to second order when c leaves
    the plane of its neighbours and are the same for a pyramid and its inverse.
    """
    bonds: Sequence = ()
    angles: Sequence = ()
    dihedrals: Sequence = ()
    umbrellas: Sequence = ()


def primitives(mol, *others):
    """The redundant `Primitives` on the bonds of `mol`, fit to measure the
    differences of the geometries `mol` and `others`.

    Angles above CURVILINEAR_LINEAR_ANGLE_DEG at `mol` are left out, and so are
    dihedrals through an angle that is linear at any of the geometries, where
    they have no value. An umbrella takes the place of the valence angles at
      - an atom with three bonds, unless two dihedrals i-c-k-l and j-c-k-l hold
        its out-of-plane motion (they do in most molecules; not in
        formaldehyde, ammonia or the CH2 of ketene);
      - an atom with four or more bonds that is planar
        (CURVILINEAR_PLANAR_CENTRE) at any of the geometries.
    """
    adj = molecular_graph(mol)
    xs = [np.asarray(g.atom_coords()) for g in (mol, *others)]
    bonds = sorted((i, j) for i in range(len(adj)) for j in adj[i] if i < j)

    def bent(*atoms):
        return not any(_is_linear(x, *atoms) for x in xs)

    dihedrals = [(i, j, k, l) for j, k in bonds
                 for i in sorted(adj[j] - {k}) for l in sorted(adj[k] - {j})
                 if i != l and bent(i, j, k) and bent(j, k, l)]
    ends = Counter(end for i, j, k, l in dihedrals
                   for end in ((j, k, l), (k, j, i)))
    held = {c for (c, _, _), n in ends.items() if n > 1}
    umbrellas = []
    for c, near in enumerate(adj):
        if len(near) < 3 or (len(near) == 3 and c in held):
            continue
        flattest = min(xs, key=lambda x: _out_of_plane(x, c, near))
        if len(near) == 3 or (_out_of_plane(flattest, c, near)
                              < CURVILINEAR_PLANAR_CENTRE):
            umbrellas.append((c, *_around(flattest, c, near)))
    without = {u[0] for u in umbrellas}
    angles = [(i, j, k) for j in range(len(adj)) if j not in without
              for i, k in itertools.combinations(sorted(adj[j]), 2)
              if not _is_linear(xs[0], i, j, k)]
    return Primitives(bonds, angles, dihedrals, umbrellas)


def common_primitives(mol_a, mol_b):
    """`primitives` of `mol_a` without the angles that are linear at `mol_b`:
    one list with a derivative at both geometries."""
    prims = primitives(mol_a, mol_b)
    x = np.asarray(mol_b.atom_coords())
    return prims._replace(
        angles=[a for a in prims.angles if not _is_linear(x, *a)])


def _is_linear(x, i, j, k):
    return (_angle(x[i], x[j], x[k])
            >= np.radians(CURVILINEAR_LINEAR_ANGLE_DEG))


def _unit_bonds(x, c, neighbours):
    d = x[list(neighbours)] - x[c]
    r = np.linalg.norm(d, axis=1)
    return d / r[:, None], r


def _out_of_plane(x, c, neighbours):
    """The largest component of a unit bond vector along the direction the
    bonds have least of: 0 for a planar atom, 0.58 or more for a tetrahedral
    one."""
    u, _ = _unit_bonds(x, c, neighbours)
    _, _, axes = np.linalg.svd(u)
    return np.abs(u @ axes[2]).max()


def _around(x, c, neighbours):
    """The neighbours of c in their order around it, from the first in the
    direction of the lower of the two next to it."""
    near = sorted(neighbours)
    u, _ = _unit_bonds(x, c, near)
    _, _, (e, f, _) = np.linalg.svd(u)
    turn = np.arctan2(u @ f, u @ e)
    ring = [near[p] for p in np.argsort((turn - turn[0]) % (2.0 * np.pi))]
    return ring if ring[1] < ring[-1] else ring[:1] + ring[:0:-1]


def _umbrella(x, c, *ring):
    """The values of an umbrella of n bonds (`Primitives`), n elevations and n
    angles about the axis, and their derivatives with respect to c and the
    ring: (2 n,), (2 n, n + 1, 3)."""
    u, r = _unit_bonds(x, c, ring)
    n = len(u)
    following = np.roll(np.arange(n), -1)
    v = u[following]
    area = np.cross(u, v).sum(axis=0)
    size = np.linalg.norm(area)
    axis = area / size
    sine = u @ axis
    ys = np.cross(u, v) @ axis
    xs = (u * v).sum(axis=1) - sine * sine[following]
    out = np.concatenate([np.arcsin(sine),
                          np.arctan2(ys, xs) % (2.0 * np.pi)])
    grad = np.zeros((2 * n, n + 1, 3))
    for p, e in itertools.product(range(n), range(3)):
        du = np.zeros((n, 3))
        du[p] = (np.eye(3)[e] - u[p] * u[p, e]) / r[p]
        dv = du[following]
        d_cross = np.cross(du, v) + np.cross(u, dv)
        d_area = d_cross.sum(axis=0)
        d_axis = (d_area - axis * (axis @ d_area)) / size
        d_sine = du @ axis + u @ d_axis
        dy = d_cross @ axis + np.cross(u, v) @ d_axis
        dx = ((du * v + u * dv).sum(axis=1) - d_sine * sine[following]
              - sine * d_sine[following])
        grad[:n, p + 1, e] = d_sine / np.sqrt(1.0 - sine ** 2)
        grad[n:, p + 1, e] = (xs * dy - ys * dx) / (xs ** 2 + ys ** 2)
    grad[:, 0] = -grad[:, 1:].sum(axis=1)
    return out, grad


def _angle(a, b, c):
    """The valence angle a-b-c in radians."""
    u, v = a - b, c - b
    cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def values(coords, prims):
    """Every one of the `Primitives` at `coords` (natm, 3) Bohr: lengths in
    Bohr, everything else in radians, two values for each bond of an
    umbrella."""
    x = np.asarray(coords, float)
    bonds, angles, dihedrals, umbrellas = prims
    out = [np.linalg.norm(x[i] - x[j]) for i, j in bonds]
    out += [_angle(x[i], x[j], x[k]) for i, j, k in angles]
    out += [dihedral_radians(x, *q) for q in dihedrals]
    out += [v for q in umbrellas for v in _umbrella(x, *q)[0]]
    return np.array(out)


def difference(s_b, s_a, prims):
    """s_b - s_a with every change of a dihedral and of an umbrella's values
    wrapped into [-pi, pi): two bonds one above the other (the carbons of an
    ethene bound side-on) pass each other about the axis when they turn."""
    d = np.asarray(s_b, float) - np.asarray(s_a, float)
    first = len(prims.bonds) + len(prims.angles)
    d[first:] = (d[first:] + np.pi) % (2.0 * np.pi) - np.pi
    return d


def wilson_b(coords, prims):
    """B = ds/dx at `coords`, (n_primitives, 3 natm), analytic."""
    x = np.asarray(coords, float)
    bonds, angles, dihedrals, umbrellas = prims
    rows = []

    def row(parts):
        r = np.zeros_like(x)
        for atom, vec in parts:
            r[atom] += vec
        rows.append(r.ravel())

    for i, j in bonds:
        u = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
        row([(i, u), (j, -u)])
    for i, j, k in angles:
        u, v = x[i] - x[j], x[k] - x[j]
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        cos = u @ v
        sin = np.sqrt(max(1.0 - cos * cos, 0.0))
        di, dk = (cos * u - v) / (lu * sin), (cos * v - u) / (lv * sin)
        row([(i, di), (k, dk), (j, -di - dk)])
    for i, j, k, l in dihedrals:
        f, g, h, a, b = dihedral_frame(x, i, j, k, l)
        lg, a2, b2 = np.linalg.norm(g), a @ a, b @ b
        di, dl = -lg / a2 * a, lg / b2 * b
        cross = (f @ g) / (a2 * lg) * a - (h @ g) / (b2 * lg) * b
        row([(i, di), (l, dl), (j, -di + cross), (k, -dl - cross)])
    for q in umbrellas:
        for g in _umbrella(x, *q)[1]:
            row(zip(q, g))
    return np.array(rows)


def curvilinear_displacement(mol_ref, mol_a, mol_b, masses):
    """The mass-weighted displacement a -> b, (3 natm,), measured in the
    primitive internals of `mol_ref` and mapped to Cartesians linearly at
    `mol_ref`; the three geometries share one orientation (`align_to`).

    Returns (dq, record): record gives the primitive counts and the largest
    dihedral change in degrees.
    """
    prims = primitives(mol_ref, mol_a, mol_b)
    w = np.repeat(np.asarray(masses, float), 3) ** -0.5
    bm = wilson_b(mol_ref.atom_coords(), prims) * w[None, :]
    bm_pinv = np.linalg.pinv(bm, rcond=CURVILINEAR_PINV_RCOND)
    ds = difference(values(mol_b.atom_coords(), prims),
                    values(mol_a.atom_coords(), prims), prims)
    dq_cart = ((np.asarray(mol_b.atom_coords())
                - np.asarray(mol_a.atom_coords())).ravel() / w)
    # what the primitives span comes from them, the rest stays Cartesian
    dq = bm_pinv @ ds + dq_cart - bm_pinv @ (bm @ dq_cart)
    first = len(prims.bonds) + len(prims.angles)
    turns = ds[first:first + len(prims.dihedrals)]
    record = {'n_bonds': len(prims.bonds), 'n_angles': len(prims.angles),
              'n_dihedrals': len(prims.dihedrals),
              'n_umbrellas': len(prims.umbrellas),
              'max_dihedral_change_deg': float(np.degrees(
                  np.abs(turns).max(initial=0.0)))}
    return dq, record


def huang_rhys_curvilinear(mol_ref, mol_a, mol_b, omega, modes, masses):
    """S_k = omega_k dq_k^2 / 2 of the a -> b displacement on the modes of
    `mol_ref` (the geometry of the Hessian), measured in curvilinear
    coordinates; the same return as `vibronic.huang_rhys_from_displacement`.
    """
    dq, _ = curvilinear_displacement(mol_ref, mol_a, mol_b, masses)
    return huang_rhys_of(np.asarray(modes).T @ dq, omega,
                         'huang_rhys_curvilinear')


def curvilinear_duschinsky(mol_g, modes_g, mol_e, modes_e, masses):
    """The Duschinsky matrix J (N, N) of two mode sets in curvilinear
    coordinates, q_e = J q_g to first order (rows excited, columns ground).

    mol_g, mol_e: the two minima, in one frame (`align_to`); modes_g,
    modes_e: (3 natm, N) mass-weighted modes at them; masses: (natm,) the
    masses of both. The internals are `common_primitives`, each Wilson B
    matrix taken at its own minimum; directions the primitives do not span
    at the ground minimum keep their Cartesian component. J is NOT
    orthogonalized.
    """
    prims = common_primitives(mol_g, mol_e)
    w = np.repeat(np.asarray(masses, float), 3) ** -0.5
    a_g = wilson_b(mol_g.atom_coords(), prims) * w[None, :]
    a_e = wilson_b(mol_e.atom_coords(), prims) * w[None, :]
    a_g_pinv = np.linalg.pinv(a_g, rcond=CURVILINEAR_PINV_RCOND)
    a_e_pinv = np.linalg.pinv(a_e, rcond=CURVILINEAR_PINV_RCOND)
    lg = np.asarray(modes_g, float)
    ds = a_g @ lg
    moved = a_e_pinv @ ds + lg - a_g_pinv @ ds
    return np.asarray(modes_e, float).T @ moved
