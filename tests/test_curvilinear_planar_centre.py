"""Out-of-plane motion of an atom that no torsion holds.

The three valence angles at a planar atom change only to second order when it
leaves the plane of its neighbours. Formaldehyde, boron trifluoride and ketene
have no torsion to describe that motion, so the pseudo-inverse of their Wilson
B matrix divided the change of the angles by the distance of the reference
from planarity, and the Huang-Rhys factors depended on the last digits of the
geometry. The umbrella of its bonds (`curvilinear.Primitives`) describes it to
first order and with its sign, at a planar atom and at a pyramidal one.

No SCF: the geometries are built here.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import AMU_TO_ME, DUSCHINSKY_CURVILINEAR_SV_MIN
from src.properties import curvilinear as cv
from src.properties.vibronic import align_to


def molecule(atoms, noise=None):
    """`noise`: seed of random shifts of 1e-5 Angstrom on every coordinate, a
    minimum as an optimizer leaves it."""
    x = np.array([v for _, v in atoms], float)
    if noise is not None:
        x += 1e-5 * np.random.default_rng(noise).standard_normal(x.shape)
    return gto.M(atom=[(e, v) for (e, _), v in zip(atoms, x)],
                 basis={'default': [[0, [1.0, 1.0]]]}, spin=None, verbose=0)


def star(centre, ligands, height=0.0, further=()):
    """`centre` at `height` Angstrom over its `ligands`, each (element,
    distance in the plane, azimuth in degrees); `further`: other atoms."""
    return ([(centre, (0.0, 0.0, height))]
            + [(e, (r * np.cos(np.radians(t)), r * np.sin(np.radians(t)), 0.0))
               for e, r, t in ligands] + list(further))


def formaldehyde(h=0.0):
    return star('C', [('O', 1.21, 0), ('H', 1.10, 121), ('H', 1.10, 239)], h)


def boron_trifluoride(h=0.0):
    return star('B', [('F', 1.31, 0), ('F', 1.31, 120), ('F', 1.31, 240)], h)


def ketene(h=0.0, bend=0.0):
    """`bend`: degrees the oxygen is turned away from the C=C line."""
    t = np.radians(bend)
    return star('C', [('C', 1.31, 0), ('H', 1.08, 121), ('H', 1.08, 239)], h,
                [('O', (1.31 + 1.16 * np.cos(t), 1.16 * np.sin(t), 0.0))])


def pyramid(centre, ligand, length, angle, side=1):
    """An XY3 of one bond length and one Y-X-Y angle (degrees)."""
    r = length * np.sin(np.radians(angle) / 2) / np.sin(np.pi / 3)
    return star(centre, [(ligand, r, t) for t in (0, 120, 240)],
                side * np.sqrt(max(length ** 2 - r ** 2, 0.0)))


def chlorine_trifluoride(angle):
    return star('Cl', [('F', 1.60, 0), ('F', 1.70, angle), ('F', 1.70, -angle)])


def square_planar(centre, ligands, h=0.0, twist=0.0):
    """Four ligands (element, distance) at 0, 90, 180 and 270 degrees, two
    opposite ones `twist` degrees up and the others down (35.3: tetrahedral);
    an 'N' is an ammonia, whose hydrogens bring torsions about its bond."""
    t = np.radians(twist)
    atoms = star(centre, [(e, r * np.cos(t), 90 * q)
                          for q, (e, r) in enumerate(ligands)], h)
    atoms[1:] = [(e, (x, y, (-1) ** q * r * np.sin(t))) for q, ((e, (x, y, _)),
                 (_, r)) in enumerate(zip(atoms[1:], ligands))]
    for q, (e, r) in enumerate(ligands):
        if e == 'N':
            out = np.array([np.cos(np.pi * q / 2), np.sin(np.pi * q / 2), 0.0])
            side = np.array([-out[1], out[0], 0.0])
            atoms += [('H', tuple((r + 0.36) * out + 0.95 * (
                np.cos(t) * side + np.sin(t) * np.array([0, 0, 1.0]))))
                for t in np.radians([20.0, 140.0, 260.0])]
            atoms[-3:] = [(a, (x, y, z + atoms[q + 1][1][2]))
                          for a, (x, y, z) in atoms[-3:]]
    return atoms


PLANAR = [formaldehyde, boron_trifluoride, ketene]


def masses_of(mol):
    return np.asarray(mol.atom_mass_list(isotope_avg=True)) * AMU_TO_ME


def displacements(ref, a, b):
    """The a -> b displacement in the internals and on the straight line, both
    superposed on `ref`: without translation and rotation, which are Cartesian
    in either and would hide what the internals miss."""
    a, b, m = align_to(ref, a), align_to(ref, b), masses_of(a)
    line = (b.atom_coords() - a.atom_coords()).ravel() * np.repeat(m, 3) ** 0.5
    return cv.curvilinear_displacement(ref, a, b, m)[0], line


def miss(ref, a, b):
    dq, line = displacements(ref, a, b)
    return np.linalg.norm(dq - line) / np.linalg.norm(line)


def vibrations(mol):
    """An orthonormal basis (3 natm, N) of the mass-weighted displacements
    that are neither translations nor rotations of a bent molecule."""
    x, m = mol.atom_coords(), masses_of(mol)
    x = x - m @ x / m.sum()
    rigid = np.array([np.tile(e, len(m)) for e in np.eye(3)]
                     + [np.cross(e, x).ravel() for e in np.eye(3)])
    return np.linalg.qr((rigid * np.repeat(m, 3) ** 0.5).T,
                        mode='complete')[0][:, 6:]


@pytest.mark.parametrize('shape', PLANAR)
@pytest.mark.parametrize('out', [1e-5, 0.005, 0.02])
def test_leaving_the_plane_is_measured_from_any_reference(shape, out):
    """Planar to pyramidal, from a reference `out` Angstrom off the plane: the
    straight line but for the curvature of the path, which is of second order
    in the height."""
    ref, a = molecule(shape(out), 3), molecule(shape(), 1)
    # the curvature of the stiffest case, boron trifluoride, is 0.9 per Angstrom
    for height in (0.05, 0.10):
        assert miss(ref, a, molecule(shape(height), 2)) < height + out


@pytest.mark.parametrize('ref', [
    formaldehyde(1e-5), pyramid('N', 'H', 1.01, 107.0),
    pyramid('N', 'H', 1.01, 119.9), pyramid('N', 'H', 1.01, 107.0, -1)])
def test_an_inverted_pyramid_is_displaced(ref):
    """The pyramids above and below the plane share every length and angle and
    are two geometries, displaced along the line between them."""
    if ref[0][0] == 'C':
        up, down = formaldehyde(0.15), formaldehyde(-0.15)
    else:
        up, down = (pyramid('N', 'H', 1.01, 107.0, s) for s in (1, -1))
    dq, line = displacements(molecule(ref, 1), molecule(up), molecule(down))
    norms = np.linalg.norm(dq), np.linalg.norm(line)
    assert dq @ line > 0.9 * norms[0] * norms[1]
    assert norms[0] == pytest.approx(norms[1], rel=0.2)


@pytest.mark.parametrize('centre, ligand, length, angles', [
    ('N', 'H', 1.01, (106.7, 115.0)), ('N', 'H', 1.01, (106.7, 120.0)),
    ('N', 'F', 1.37, (102.2, 112.0)), ('P', 'H', 1.42, (93.5, 100.0))])
def test_a_pyramid_that_opens_moves_its_bonds_by_the_elevation(
        centre, ligand, length, angles):
    """Bonds of one length whose angle opens: the displacement solves
    B dx = ds exactly, and every bond turns by the change of the elevation."""
    a, b = (molecule(pyramid(centre, ligand, length, t)) for t in angles)
    dq, _ = displacements(a, a, b)
    prims = cv.primitives(a, b)
    dx = dq / np.repeat(masses_of(a), 3) ** 0.5
    ds = cv.difference(cv.values(b.atom_coords(), prims),
                       cv.values(a.atom_coords(), prims), prims)
    assert np.abs(cv.wilson_b(a.atom_coords(), prims) @ dx - ds).max() < 1e-10
    turn = [np.arccos(np.sin(np.radians(t) / 2) / np.sin(np.pi / 3))
            for t in angles]
    moved = dx.reshape(-1, 3)
    bond = np.linalg.norm(a.atom_coords()[1] - a.atom_coords()[0])
    assert np.linalg.norm(moved[1] - moved[0]) == pytest.approx(
        bond * (turn[0] - turn[1]), rel=1e-6)


@pytest.mark.parametrize('a, b', [
    (formaldehyde(), formaldehyde(0.15)),
    (boron_trifluoride(), boron_trifluoride(0.15)),
    (pyramid('N', 'H', 1.01, 106.7), pyramid('N', 'H', 1.01, 115.0)),
    (pyramid('N', 'H', 1.01, 106.7), pyramid('N', 'H', 1.01, 120.0)),
    (square_planar('Pt', [('Cl', 2.30)] * 4),
     square_planar('Pt', [('Cl', 2.30)] * 4, 0.3)),
    (square_planar('Pt', [('Cl', 2.30)] * 4),
     square_planar('Pt', [('Cl', 2.30)] * 4, twist=20.0))])
def test_the_duschinsky_matrix_keeps_every_mode(a, b):
    """Planar or pyramidal, either as the ground state: every mode has its
    partner, and the way back undoes the way there."""
    a, b = molecule(a, 1), molecule(b, 2)
    b = align_to(a, b)
    la, lb, m = vibrations(a), vibrations(b), masses_of(a)
    there = cv.curvilinear_duschinsky(a, la, b, lb, m)
    back = cv.curvilinear_duschinsky(b, lb, a, la, m)
    s = np.linalg.svd(there, compute_uv=False)
    assert s.min() > DUSCHINSKY_CURVILINEAR_SV_MIN
    assert s.max() < 1.0 / DUSCHINSKY_CURVILINEAR_SV_MIN
    assert np.abs(back @ there - np.eye(len(there))).max() < 1e-9


def test_an_angle_of_a_planar_atom_may_pass_180_degrees():
    """The axial F-Cl-F angle of ClF3 from 172 to 186 degrees."""
    a, b = (molecule(chlorine_trifluoride(t), i)
            for i, t in enumerate((86.0, 93.0)))
    assert miss(a, a, b) < 0.1
    assert miss(b, a, b) < 0.1


@pytest.mark.parametrize('seed', range(3))
def test_a_torsion_undefined_at_one_minimum_is_not_used(seed):
    """Ketene, linear in one state and bent by 50 degrees in the other, the
    bent one as the reference: the molecule stays in its plane."""
    a, b = molecule(ketene(), seed), molecule(ketene(bend=50.0), 9)
    dq, line = displacements(b, a, b)
    out = dq.reshape(-1, 3)[:, 2]
    assert np.abs(out).max() < 1e-2 * np.linalg.norm(line)
    assert np.linalg.norm(dq) == pytest.approx(np.linalg.norm(line), rel=0.25)


CL, NH3 = ('Cl', 2.30), ('N', 2.05)


@pytest.mark.parametrize('ligands', [
    (CL, CL, CL, CL), (NH3, CL, CL, CL), (NH3, CL, NH3, CL), (NH3, NH3, CL, CL)])
@pytest.mark.parametrize('low, high', [(0.0, 0.15), (0.2, 0.4)])
def test_a_square_planar_atom_leaves_its_plane(ligands, low, high):
    """Planar and slightly domed platinum, with and without torsions."""
    a = molecule(square_planar('Pt', ligands, low), 1)
    b = molecule(square_planar('Pt', ligands, high), 2)
    for ref in (a, b):
        assert miss(ref, a, b) < 0.15


@pytest.mark.parametrize('ligands', [(CL, CL, CL, CL), (NH3, CL, NH3, CL)])
@pytest.mark.parametrize('twist', [10.0, 20.0])
def test_a_square_planar_atom_twists_towards_a_tetrahedron(ligands, twist):
    a = molecule(square_planar('Pt', ligands), 1)
    b = molecule(square_planar('Pt', ligands, twist=twist), 2)
    for ref in (a, b):
        dq, line = displacements(ref, a, b)
        assert np.linalg.norm(dq) == pytest.approx(np.linalg.norm(line),
                                                   rel=0.1)


@pytest.mark.parametrize('atoms', [
    formaldehyde(), formaldehyde(0.1), boron_trifluoride(-0.2), ketene(0.05),
    pyramid('P', 'H', 1.42, 93.5), pyramid('Bi', 'H', 1.78, 88.0),
    chlorine_trifluoride(87.0), chlorine_trifluoride(90.0),
    square_planar('Pt', [('Cl', 2.30)] * 4, 0.1),
    square_planar('Pt', [('Cl', 2.30)] * 4, twist=10.0),
    star('Xe', [('F', 2.0, 72 * q) for q in range(5)], 0.1)])
def test_the_umbrella_has_its_derivative(atoms):
    mol = molecule(atoms, 4)
    prims = cv.primitives(mol)
    (umbrella,) = prims.umbrellas
    n = len(umbrella) - 1
    x = np.asarray(mol.atom_coords())
    s = cv.values(x, prims)
    assert s[-n:].sum() == pytest.approx(2 * np.pi, abs=1e-12)
    # three bonds share one elevation, of four the opposite ones do
    elevation = s[-2 * n:-n]
    if n < 5:
        assert np.abs(elevation - np.roll(elevation, n - 2)).max() < 1e-12
    fd = np.zeros((len(s), x.size))
    h = 1e-5
    for c in range(x.size):
        d = np.zeros(x.size)
        d[c] = h
        d = d.reshape(x.shape)
        fd[:, c] = cv.difference(cv.values(x + d, prims),
                                 cv.values(x - d, prims), prims) / (2 * h)
    assert np.abs(cv.wilson_b(x, prims) - fd).max() < 1e-8


def side_on_ethene(turn):
    """PtCl3(C2), the carbons above and below the plane of the others and
    turned by `turn` degrees about the line from platinum to their middle."""
    t = np.radians(turn)
    return star('Pt', [('Cl', 2.30, 90), ('Cl', 2.30, 180), ('Cl', 2.30, 270)],
                further=[('C', (2.02, y, z)) for y, z in (
                    s * 0.70 * np.array([np.sin(t), np.cos(t)])
                    for s in (1, -1))])


@pytest.mark.parametrize('turns', [(-10.0, 10.0), (90.0, 70.0), (80.0, 100.0)])
def test_a_side_on_ligand_turns(turns):
    a, b = (molecule(side_on_ethene(t), i) for i, t in enumerate(turns, 1))
    for ref in (a, b):
        dq, line = displacements(ref, a, b)
        assert np.linalg.norm(dq) == pytest.approx(np.linalg.norm(line),
                                                   rel=0.1)


def test_the_angles_about_the_axis_are_wrapped():
    """The two carbons turned in steps of 2 degrees pass each other about the
    axis of the platinum's five bonds: the angle between them jumps by 2 pi,
    its change does not."""
    bonds = cv.Primitives(umbrellas=[(0, 1, 2, 3, 4, 5)])
    s = [cv.values(molecule(side_on_ethene(t)).atom_coords(), bonds)
         for t in range(-60, 61, 2)]
    steps = list(zip(s[1:], s))
    assert max(np.abs(b - a).max() for b, a in steps) > 6.0
    assert max(np.abs(cv.difference(b, a, bonds)).max()
               for b, a in steps) < 0.2


def test_the_order_of_the_atoms_does_not_matter():
    """The bonds are taken in their order around the atom, whatever their
    order in the list and at the reference."""
    flat = square_planar('Pt', [('Cl', 2.30)] * 4)
    bent = square_planar('Pt', [('Cl', 2.30)] * 4, 0.2, 10.0)
    lengths = []
    for order in ((0, 1, 2, 3, 4), (0, 1, 3, 2, 4), (0, 4, 1, 3, 2)):
        a, b = (molecule([atoms[i] for i in order]) for atoms in (flat, bent))
        (umbrella,) = cv.primitives(b, a).umbrellas
        assert umbrella[1] == 1 and umbrella[2] < umbrella[4]
        # neighbours in the ring are at right angles in the plane
        x = a.atom_coords()[list(umbrella[1:])]
        assert np.abs((x * np.roll(x, 1, axis=0)).sum(axis=1)).max() < 1e-10
        lengths.append(np.linalg.norm(displacements(b, a, b)[0]))
    assert lengths == pytest.approx([lengths[0]] * 3, rel=1e-9)


def test_five_bonds_in_a_plane():
    def shape(h):
        return star('Xe', [('F', 2.0, 72 * q) for q in range(5)], h)
    a, b = molecule(shape(0.0), 1), molecule(shape(0.15), 2)
    for ref in (a, b):
        assert miss(ref, a, b) < 0.1


def test_a_t_shaped_atom_with_one_torsion_left():
    """ClF2(OH), its axial angle from 174 to 184 degrees: the torsion through
    the linear angle has no value, and the other one alone does not hold the
    chlorine in its plane."""
    def shape(t):
        return chlorine_trifluoride(t)[:3] + [
            ('O', (1.70 * np.cos(np.radians(t)), -1.70 * np.sin(np.radians(t)), 0.0)),
            ('H', (1.70 * np.cos(np.radians(t)) - 0.3,
                   -1.70 * np.sin(np.radians(t)) - 0.5, 0.75))]
    a, b = molecule(shape(87.0), 1), molecule(shape(92.0), 2)
    for ref in (a, b):
        assert miss(ref, a, b) < 0.15


def test_which_atoms_have_an_umbrella():
    """None where torsions hold the wag (ethylene) or where four bonds are not
    in one plane at any of the geometries (methane, flattened methane)."""
    ethylene = [('C', (0.665, 0, 0)), ('C', (-0.665, 0, 0))] + [
        ('H', (s * 1.23, t * 0.92, 0)) for s in (1, -1) for t in (1, -1)]

    def methane(z):
        return [('C', (0, 0, 0))] + [('H', v) for v in (
            (.63, .63, z), (-.63, -.63, z), (-.63, .63, -z), (.63, -.63, -z))]

    def counts(*atoms):
        return [len(p) for p in cv.primitives(*map(molecule, atoms))]

    assert counts(ethylene) == [5, 6, 4, 0]
    assert counts(formaldehyde()) == [3, 0, 0, 1]
    assert counts(methane(0.63)) == [4, 6, 0, 0]
    assert counts(methane(0.40)) == [4, 6, 0, 0]
    assert counts(methane(0.0)) == [4, 0, 0, 1]
    assert counts(methane(0.63), methane(0.0)) == [4, 0, 0, 1]


def test_the_duschinsky_matrix_uses_no_angle_that_is_linear_at_either_minimum():
    linear, bent = molecule(ketene()), molecule(ketene(bend=50.0))
    assert len(cv.primitives(bent, linear).angles) == 1
    for pair in ((linear, bent), (bent, linear)):
        assert len(cv.common_primitives(*pair).angles) == 0
