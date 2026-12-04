"""The QM/MM boundary of an electrostatic embedding: link atoms and the charge set.

A QM region cut out of a covalent system ends at bonds Q1-M1 (Q1 a QM atom, M1
an MM atom). Each cut bond is capped by a hydrogen link atom on the bond axis,

    H = Q1 + g (M1 - Q1),

at a fixed ratio g of the bond (ORCA's additive QM/MM places its link atoms
this way; for a C-C single bond capped by C-H, g = 1.090 / 1.526 with the
AMBER CT-HC and CT-CT bond lengths). The QM calculation sees the QM atoms and
the link atoms; the MM atoms enter as fixed point charges, the MM charges of
the QM atoms dropped (the QM charge replaces them) and the charges near the
cut altered by whatever scheme the reference used (ORCA's charge shifting
moves the M1 charge onto its M2 neighbours and adds dipole-preserving pairs),
so the charge set is either taken as given (the point-charge file ORCA writes
for a run, `read_orca_pc`) or built by `charge_shifting`, which reproduces
ORCA's charge shifting from the force field's charges (`read_prms_charges`).

A link atom is not a degree of freedom. Its position follows Q1 and M1, so the
gradient on it goes back to them by the lever rule,

    dE/dQ1 += (1 - g) dE/dH,    dE/dM1 += g dE/dH,

the chain rule of the position above (`QMMMBoundary.project`). With the MM
atoms fixed only the Q1 share is kept.

This module is geometry and charges only: the charges become a `PointCharges`
environment, which every route already differentiates.
"""
import numpy as np

from src.environments.environment import PointCharges

LINK_ELEMENT = 'H'


class QMMMBoundary:
    """The QM region of a full system: its atoms (indices into the full list),
    the link atoms capping the cut bonds, and the fixed point charges.

    qm_atoms: the full system's indices of the QM atoms, in the order the QM
    molecule lists them. links: (q1, m1, g) per cut bond, full-system indices
    (q1 in qm_atoms, m1 not), in the order the link atoms follow the QM atoms.
    charge_coords (Angstrom), charges (e): the point charges the QM region
    sees, as given (`read_orca_pc`)."""

    def __init__(self, qm_atoms, links, charge_coords, charges):
        self.qm_atoms = [int(i) for i in qm_atoms]
        if len(set(self.qm_atoms)) != len(self.qm_atoms):
            raise ValueError('a QM atom is listed twice')
        qm = set(self.qm_atoms)
        self.links = []
        for q1, m1, g in links:
            q1, m1, g = int(q1), int(m1), float(g)
            if q1 not in qm or m1 in qm:
                raise ValueError(f'link {q1}-{m1}: Q1 must be a QM atom and '
                                 f'M1 an MM atom')
            if not 0.0 < g < 1.0:
                raise ValueError(f'link {q1}-{m1}: the ratio g = {g} is not '
                                 f'between 0 and 1')
            self.links.append((q1, m1, g))
        self.position = {a: k for k, a in enumerate(self.qm_atoms)}
        self.environment = PointCharges(charge_coords, charges,
                                        unit='Angstrom')

    @property
    def natm(self):
        """Atoms of the QM molecule: the QM atoms, then the link atoms."""
        return len(self.qm_atoms) + len(self.links)

    def link_positions(self, coords):
        """(nlink, 3) link-atom positions from the full system's coordinates."""
        coords = np.asarray(coords, float)
        return np.array([coords[q1] + g * (coords[m1] - coords[q1])
                         for q1, m1, g in self.links]).reshape(-1, 3)

    def qm_molecule(self, symbols, coords):
        """[(element, (x, y, z))] of the QM molecule (the full system's units):
        the QM atoms in order, then one hydrogen per link."""
        coords = np.asarray(coords, float)
        atoms = [(symbols[a], tuple(coords[a])) for a in self.qm_atoms]
        atoms += [(LINK_ELEMENT, tuple(h)) for h in self.link_positions(coords)]
        return atoms

    def project(self, gradient):
        """The gradient on the QM molecule's atoms, (natm, 3), folded onto the
        QM atoms, (len(qm_atoms), 3): each link atom's row goes to its Q1 with
        weight 1 - g (lever rule; the M1 share is dropped, M1 being fixed)."""
        gradient = np.asarray(gradient, float)
        if gradient.shape != (self.natm, 3):
            raise ValueError(f'a gradient of shape {gradient.shape} for a QM '
                             f'molecule of {self.natm} atoms')
        n = len(self.qm_atoms)
        out = gradient[:n].copy()
        for k, (q1, _, g) in enumerate(self.links):
            out[self.position[q1]] += (1.0 - g) * gradient[n + k]
        return out

    def displace(self, displacement):
        """The QM molecule's displacement, (natm, 3), of a displacement of the
        QM atoms, (len(qm_atoms), 3), the MM atoms fixed: each link atom moves
        by 1 - g of its Q1's (the transpose of `project`)."""
        displacement = np.asarray(displacement, float)
        n = len(self.qm_atoms)
        if displacement.shape != (n, 3):
            raise ValueError(f'a displacement of shape {displacement.shape} '
                             f'for {n} QM atoms')
        links = np.array([(1.0 - g) * displacement[self.position[q1]]
                          for q1, _, g in self.links]).reshape(-1, 3)
        return np.concatenate([displacement, links])

    def fragment_atoms(self, fragment):
        """The QM molecule's atom indices of a fragment given as full-system QM
        atom indices: its QM atoms and the link atoms of its Q1 atoms."""
        members = set(int(a) for a in fragment)
        if not members <= set(self.qm_atoms):
            raise ValueError('a fragment atom is not in the QM region')
        n = len(self.qm_atoms)
        out = [self.position[a] for a in self.qm_atoms if a in members]
        out += [n + k for k, (q1, _, _) in enumerate(self.links)
                if q1 in members]
        return out


#: ORCA's charge-shifting offset: the dipole pair at each M2 sits this
#: fraction of the M1-M2 bond either side of M2
CHARGE_SHIFT_SCALE = 0.06


def charge_shifting(charges, coords, qm_atoms, links, bonds,
                    scale=CHARGE_SHIFT_SCALE):
    """(coords (n, 3), charges (n,)) of the point charges an additive
    electrostatic embedding with charge shifting puts around `qm_atoms`, as
    ORCA builds them: the MM atoms in index order with their charges (`charges`,
    one per atom of the full system; `coords` its positions), the M1 atom of
    every link with its charge removed; then, link by link in the order given
    (`links`, (q1, m1) pairs) and for each M2 atom bonded to M1 (other than Q1)
    in index order, three charges of q0 = q_M1 / (number of M2):

        +q0 at M1 + (1 - scale) (M2 - M1),  -q0 at M1 + (1 + scale) (M2 - M1),
        +q0 at M2,

    the M1 charge moved onto the M2 atoms and a pair of opposite charges along
    each M1-M2 bond. A cut that is not in `links` is no boundary of this
    embedding: both its atoms are MM (or both QM) and keep their charges.
    bonds: the full system's bonds, 0-based pairs."""
    coords = np.asarray(coords, float)
    charges = np.asarray(charges, float)
    qm = set(int(a) for a in qm_atoms)
    neighbours = {}
    for i, j in bonds:
        neighbours.setdefault(int(i), set()).add(int(j))
        neighbours.setdefault(int(j), set()).add(int(i))
    m1s = set()
    extra_xyz, extra_q = [], []
    for q1, m1 in links:
        q1, m1 = int(q1), int(m1)
        if q1 not in qm or m1 in qm:
            raise ValueError(f'link {q1}-{m1}: Q1 must be a QM atom and M1 an '
                             f'MM atom')
        m2s = sorted(neighbours.get(m1, set()) - {q1})
        if not m2s:
            raise ValueError(f'link {q1}-{m1}: M1 has no other neighbour to '
                             f'shift its charge onto')
        if qm & set(m2s):
            raise ValueError(f'link {q1}-{m1}: an M2 atom is in the QM region')
        m1s.add(m1)
        q0 = charges[m1] / len(m2s)
        for m2 in m2s:
            bond = coords[m2] - coords[m1]
            extra_xyz += [coords[m1] + (1.0 - scale) * bond,
                          coords[m1] + (1.0 + scale) * bond, coords[m2]]
            extra_q += [q0, -q0, q0]
    mm = [a for a in range(len(charges)) if a not in qm]
    mm_q = np.array([0.0 if a in m1s else charges[a] for a in mm])
    return (np.vstack([coords[mm], np.array(extra_xyz).reshape(-1, 3)]),
            np.concatenate([mm_q, np.array(extra_q)]))


def read_orca_pc(path):
    """(coords (n, 3) Angstrom, charges (n,) e) of an ORCA point-charge file:
    the count on the first line, then `q x y z` per charge."""
    with open(path) as fh:
        n = int(fh.readline().split()[0])
        rows = [fh.readline().split() for _ in range(n)]
    data = np.array([[float(x) for x in row[:4]] for row in rows])
    if data.shape != (n, 4):
        raise ValueError(f'{path}: {n} charges announced, {len(data)} read')
    return data[:, 1:4], data[:, 0]


def read_xyz(path):
    """(symbols, coords (n, 3) Angstrom) of a plain xyz file."""
    with open(path) as fh:
        n = int(fh.readline().split()[0])
        fh.readline()
        rows = [fh.readline().split() for _ in range(n)]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]]
                                           for r in rows])


def read_prms_charges(path):
    """The atomic charges (e), 0-based, and the bonds (0-based pairs) of an
    ORCA force-field file (`orca_mm -convff`): its `$atoms` rows `index element
    charge ...` (1-based) and `$bonds` rows `i j ...`."""
    charges, bonds, section = {}, [], None
    with open(path) as fh:
        for line in fh:
            words = line.split()
            if not words:
                continue
            if words[0].startswith('$'):
                section, header = words[0], True
                continue
            if section == '$atoms':
                if header:
                    header = False
                    continue
                charges[int(words[0]) - 1] = float(words[2])
            elif section == '$bonds':
                if header:
                    header = False
                    continue
                bonds.append((int(words[0]) - 1, int(words[1]) - 1))
    n = len(charges)
    if sorted(charges) != list(range(n)):
        raise ValueError(f'{path}: the $atoms indices are not 1..{n}')
    return np.array([charges[i] for i in range(n)]), bonds


def cut_bonds(qm_atoms, bonds):
    """The (Q1, M1) pairs of the bonds the QM region cuts, Q1 in qm_atoms."""
    qm = set(int(a) for a in qm_atoms)
    out = []
    for i, j in bonds:
        if (i in qm) != (j in qm):
            out.append((i, j) if i in qm else (j, i))
    return sorted(out)
