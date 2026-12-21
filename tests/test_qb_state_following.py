"""The dense quasi-boson BSE surface follows its state through a crossing
(`DenseBSESurface`, `bse.track`, `StateFollower.tracked_root`).

On water, cc-pVDZ, Hartree-Fock, TDA triplets, A_sw, the HOH bend from 100
to 108 degrees takes a flat triplet (Omega about 0.369 Ha) through a steep one
near 103 degrees: root 1 below the crossing, root 2 above it.
  - followed by index, root 1 changes state at the crossing;
  - followed by overlap or by anchor, along a walk that commits each
    geometry, the surface stays on the flat state, which becomes root 2, and
    keeps its irrep where the walk holds its point group;
  - the followed state's force is the derivative of its energy on each side
    of the crossing;
  - a surface rebuilt at a geometry past the crossing (`refreeze`) goes on
    with the followed state, not with its index.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.geometry.point_group import held_point_group, holding
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface

BASIS = 'cc-pvdz'
BOND = 1.81
#: degrees: the walk's bends, the crossing between the second and third
BENDS = (100.0, 102.0, 104.0, 106.0, 108.0)
STEP = 1e-4
FD_TOL = 1e-5
#: Ha: the flat state's spread over the walk
FLAT = 2e-3


def rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def water(theta):
    t = np.radians(theta / 2)
    z, y = BOND * np.cos(t), BOND * np.sin(t)
    return gto.M(atom=[('O', (0, 0, 0)), ('H', (0, y, z)), ('H', (0, -y, z))],
                 unit='Bohr', basis=BASIS, verbose=0)


def surface(track, mol=None):
    return DenseBSESurface(mol or water(BENDS[0]), 'BSEtda@GW', 1,
                           qp_orbs=range(24), scf=rhf, spin='triplet',
                           numerics=Numerics(bse={'track': track}),
                           qp_mode='A_sw')


def walk(s, bends=BENDS):
    """(root, Omega) at each bend, each geometry committed as a walk
    accepts it."""
    out = []
    for theta in bends:
        mol = water(theta)
        omega = s.excitation(mol)
        out.append((s.follow_log[-1]['index'] if s.track else s.state, omega))
        s.commit(mol)
    return out


def test_by_index_the_root_changes_state_at_the_crossing():
    warnings.simplefilter('ignore')
    omegas = [om for _, om in walk(surface(None))]
    assert max(omegas[:2]) - min(omegas[:2]) < FLAT
    assert omegas[0] - omegas[-1] > 3 * FLAT


@pytest.mark.parametrize('track', ['overlap', 'anchor'])
def test_followed_the_surface_stays_on_its_state(track):
    warnings.simplefilter('ignore')
    s = surface(track)
    with holding(held_point_group(water(BENDS[0]))):
        steps = walk(s)
    roots = [root for root, _ in steps]
    omegas = [om for _, om in steps]
    assert roots[:2] == [1, 1] and roots[-2:] == [2, 2]
    assert max(omegas) - min(omegas) < FLAT
    irreps = {entry['irrep'] for entry in s.follow_log}
    assert len(irreps) == 1


def test_the_followed_force_is_the_derivative_on_each_side():
    warnings.simplefilter('ignore')
    s = surface('overlap')
    walk(s, BENDS[:1])
    for theta in (BENDS[0], BENDS[-1]):
        mol = water(theta)
        if theta != BENDS[0]:
            walk(s, BENDS[1:])
        grad, _, diag = s.total_gradient(mol)
        assert diag['root'] == (1 if theta == BENDS[0] else 2)
        # one in-plane bend, one stretch, one out of the plane
        for atom, axis in ((1, 1), (2, 2), (1, 0)):
            e = []
            for sign in (1, -1):
                c = mol.atom_coords().copy()
                c[atom, axis] += sign * STEP
                e.append(s.total_energy(mol.set_geom_(c, unit='Bohr',
                                                      inplace=False)))
            fd = (e[0] - e[1]) / (2 * STEP)
            assert abs(grad[atom, axis] - fd) < FD_TOL, (theta, atom, axis,
                                                         grad[atom, axis], fd)


def test_a_refrozen_surface_goes_on_with_the_followed_state():
    warnings.simplefilter('ignore')
    s = surface('overlap')
    walk(s)
    past = water(BENDS[-1])
    rebuilt = s.refreeze(past)
    rebuilt.excitation(past)
    assert rebuilt.follow_log[-1]['index'] == 2
    assert rebuilt.follow_log[-1]['weight'] > 0.9
