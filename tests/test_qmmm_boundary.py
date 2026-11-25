"""The QM/MM boundary: link atoms at a ratio of the cut bond, the lever rule,
the fragments with their links, and the readers of ORCA's files.

  * a link atom sits at Q1 + g (M1 - Q1); a Q1 outside the QM region, an M1
    inside it or a ratio outside (0, 1) is refused
  * the lever rule is the chain rule: the projected gradient of an energy of
    the QM molecule (pair potentials and fixed charges) is its central finite
    difference in the QM atoms' positions, the link atoms following, MM fixed
  * a fragment's atoms carry the link atoms of its Q1 atoms
  * `read_orca_pc`, `read_xyz`, `read_prms_charges` and `cut_bonds` read a
    small system written in ORCA's formats
  * charge shifting: the MM atoms in order with M1's charge removed, then per
    M2 of each link +q0, -q0 at M2 -/+ 0.06 of the M1-M2 bond and +q0 at M2
    (q0 = q_M1 / number of M2), the total charge kept; a cut not listed as a
    link keeps both charges; a link with a QM M2 is refused
"""

import numpy as np
import pytest

from src.environments.qmmm_boundary import (CHARGE_SHIFT_SCALE, QMMMBoundary,
                                            charge_shifting, cut_bonds,
                                            read_orca_pc, read_prms_charges,
                                            read_xyz)

#: propane, C1-C2-C3, cut at C2-C3: QM = C1, C2 and their hydrogens
SYMBOLS = ['C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H']
COORDS = np.array([[0.000, 0.000, 0.000], [1.526, 0.000, 0.000],
                   [2.035, 1.439, 0.000], [-0.363, -1.028, 0.000],
                   [-0.363, 0.514, 0.890], [-0.363, 0.514, -0.890],
                   [1.889, -0.514, 0.890], [1.889, -0.514, -0.890],
                   [3.125, 1.439, 0.000], [1.672, 1.953, 0.890],
                   [1.672, 1.953, -0.890]])
QM = [0, 1, 3, 4, 5, 6, 7]
G = 1.090 / 1.526
CHARGES = (np.array([[4.0, 2.0, 1.0], [-2.0, 3.0, -1.0]]), np.array([0.3, -0.2]))


def boundary():
    return QMMMBoundary(QM, [(1, 2, G)], *CHARGES)


def test_the_link_atom_sits_at_the_ratio_of_the_cut_bond():
    b = boundary()
    h = b.link_positions(COORDS)[0]
    assert np.allclose(h, COORDS[1] + G * (COORDS[2] - COORDS[1]))
    assert np.isclose(np.linalg.norm(h - COORDS[1]),
                      G * np.linalg.norm(COORDS[2] - COORDS[1]))
    mol = b.qm_molecule(SYMBOLS, COORDS)
    assert len(mol) == b.natm == 8 and mol[-1][0] == 'H'
    assert np.allclose(mol[-1][1], h)


@pytest.mark.parametrize('link', [(2, 1, G), (1, 0, G), (1, 2, 1.2)])
def test_a_misplaced_link_is_refused(link):
    with pytest.raises(ValueError):
        QMMMBoundary(QM, [link], *CHARGES)


def _energy(atoms, charges):
    """Pair potentials of the QM molecule and its charges: smooth, all atoms."""
    r = np.array([a[1] for a in atoms])
    e = 0.0
    for i in range(len(r)):
        for j in range(i):
            e += 1.0 / np.linalg.norm(r[i] - r[j])
        for x, q in zip(*charges):
            e += q * (i + 1) / np.linalg.norm(r[i] - x)
    return e


def _gradient(atoms, charges):
    r = np.array([a[1] for a in atoms])
    g = np.zeros_like(r)
    for i in range(len(r)):
        for j in range(len(r)):
            if i != j:
                d = r[i] - r[j]
                g[i] -= d / np.linalg.norm(d) ** 3
        for x, q in zip(*charges):
            d = r[i] - x
            g[i] -= q * (i + 1) * d / np.linalg.norm(d) ** 3
    return g


def test_the_lever_rule_is_the_chain_rule():
    b = boundary()
    projected = b.project(_gradient(b.qm_molecule(SYMBOLS, COORDS), CHARGES))
    h = 1e-5
    for k, a in enumerate(QM):
        for x in range(3):
            plus, minus = COORDS.copy(), COORDS.copy()
            plus[a, x] += h
            minus[a, x] -= h
            fd = (_energy(b.qm_molecule(SYMBOLS, plus), CHARGES)
                  - _energy(b.qm_molecule(SYMBOLS, minus), CHARGES)) / (2 * h)
            assert abs(fd - projected[k, x]) < 1e-7
    assert abs(projected[QM.index(1)]).max() > 1e-2   # Q1 carries a share


def test_a_gradient_of_another_shape_is_refused():
    with pytest.raises(ValueError):
        boundary().project(np.zeros((7, 3)))


def test_a_fragment_carries_the_links_of_its_q1_atoms():
    b = boundary()
    assert b.fragment_atoms([1, 6, 7]) == [1, 5, 6, 7]
    assert b.fragment_atoms([0, 3, 4, 5]) == [0, 2, 3, 4]
    with pytest.raises(ValueError):
        b.fragment_atoms([2])


def test_the_environment_holds_the_charges_as_given():
    env = boundary().environment
    assert np.array_equal(env.charges, CHARGES[1])
    assert np.array_equal(env.coords, CHARGES[0])


def test_orcas_files_are_read(tmp_path):
    pc = tmp_path / 'x.pc'
    pc.write_text('2\n  0.30  4.0 2.0 1.0\n -0.20 -2.0 3.0 -1.0\n')
    xyz, q = read_orca_pc(pc)
    assert np.allclose(xyz, CHARGES[0]) and np.allclose(q, CHARGES[1])
    geo = tmp_path / 'x.xyz'
    geo.write_text('3\nE -1.0\nC 0 0 0\nC 1.526 0 0\nH 2 1 0\n')
    sym, c = read_xyz(geo)
    assert sym == ['C', 'C', 'H'] and c.shape == (3, 3)
    prms = tmp_path / 'x.ORCAFF.prms'
    prms.write_text('$fftype\nAMBER\n$atoms\n3 1 4\n1 C -0.1 0.1 1.9 0.05 1.9\n'
                    '2 C 0.2 0.1 1.9 0.05 1.9\n3 H 0.05 0.01 1.4 0.01 1.4\n'
                    '$bonds\n2\n1 2 300.0 1.526\n2 3 340.0 1.090\n$angles\n0\n')
    q, bonds = read_prms_charges(prms)
    assert np.allclose(q, [-0.1, 0.2, 0.05]) and bonds == [(0, 1), (1, 2)]
    assert cut_bonds([0], bonds) == [(0, 1)]
    assert cut_bonds([1, 2], bonds) == [(1, 0)]


#: propane's bonds (0-based): C1-C2, C2-C3, C1-H, C2-H, C3-H
BONDS = ([(0, 1), (1, 2)] + [(0, h) for h in (3, 4, 5)]
         + [(1, h) for h in (6, 7)] + [(2, h) for h in (8, 9, 10)])
ATOM_Q = np.array([-0.09, 0.03, -0.12, 0.03, 0.03, 0.03, 0.02, 0.02,
                   0.04, 0.04, 0.04])


def test_charge_shifting_moves_m1_onto_its_neighbours():
    xyz, q = charge_shifting(ATOM_Q, COORDS, QM, [(1, 2)], BONDS)
    mm = [2, 8, 9, 10]
    assert len(q) == len(mm) + 9
    assert np.allclose(xyz[:4], COORDS[mm])
    assert np.array_equal(q[:4], [0.0, 0.04, 0.04, 0.04])
    q0 = ATOM_Q[2] / 3
    m1 = COORDS[2]
    for k, m2 in enumerate((8, 9, 10)):
        bond = COORDS[m2] - m1
        p, c = xyz[4 + 3 * k:7 + 3 * k], q[4 + 3 * k:7 + 3 * k]
        assert np.allclose(p[0], m1 + (1 - CHARGE_SHIFT_SCALE) * bond)
        assert np.allclose(p[1], m1 + (1 + CHARGE_SHIFT_SCALE) * bond)
        assert np.allclose(p[2], COORDS[m2])
        assert np.allclose(c, [q0, -q0, q0])
    assert np.isclose(q.sum(), ATOM_Q[mm].sum())


def test_a_cut_without_a_link_keeps_both_charges():
    # the QM region C1 alone: C1-C2 is the only cut, and with no link the MM
    # side keeps every charge
    xyz, q = charge_shifting(ATOM_Q, COORDS, [0, 3, 4, 5], [], BONDS)
    assert len(q) == 7 and np.array_equal(q, ATOM_Q[[1, 2, 6, 7, 8, 9, 10]])


def test_a_link_with_a_qm_neighbour_is_refused():
    with pytest.raises(ValueError):
        charge_shifting(ATOM_Q, COORDS, QM + [8], [(1, 2)], BONDS)
