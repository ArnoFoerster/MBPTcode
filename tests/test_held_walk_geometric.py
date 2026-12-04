"""A walk held in a point group stays in it on geomeTRIC too, and a held walk
that ends off its group is flagged.

geomeTRIC steps in its own internal coordinates, and their back-transformation
does not keep a point group: handed only the totally symmetric force, a held
walk still drifted off the group. The walk now evaluates each step at its
symmetrized point (`optimize.held_coordinates`), so it minimizes E(P x), whose
gradient is the projected force it is handed.

Formaldehyde, STO-3G, Hartree-Fock (`MeanFieldSurface`), held in C2v:
  1. the walks from the C2v input geometry and from a stretched C2v start
     (CO 1.28 A, HCH opened), on geomeTRIC, and from the input on the
     Cartesian engine, all end in C2v (asymmetry below 1e-10 Bohr) at one
     minimum: every atom within WALK_GEOMETRY_TOL Bohr, the energies within
     WALK_ENERGY_TOL Ha. Before the fix the geomeTRIC walk from the stretched
     start ended 0.044 Bohr off C2v, 5.3e-4 Ha above the Cartesian minimum.
  2. a held walk whose last geometry lies off its group by more than
     HOLD_POINT_GROUP_TOL_BOHR is warned about (`HeldWalkLeftGroup`) and
     flagged 'held_walk_left_group' in its walk_flags and, in a stage, in the
     stage's flags (`excitations.relaxation_flags`); one in its group is not.
  3. a walk held in no group is handed geomeTRIC's coordinates as they are.

WALK_GEOMETRY_TOL: two walks converged to GEOM_OPT_CONV stop within a few
of its steps of the minimum, 3 step_max. WALK_ENERGY_TOL: the force bar
across that distance.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.geometry.point_group import held_point_group, holding
from src.Base.numerics.constants import GEOM_OPT_CONV, HOLD_POINT_GROUP_TOL_BOHR
from src.Base.numerics.numerics import Numerics
from src.gradients.mean_field_surface import MeanFieldSurface
from src.properties.excitations import WalkNotRelaxed, relaxation_flags
from src.properties.optimize import (HeldWalkLeftGroup, held_coordinates,
                                     held_record, optimize, optimize_geometric)

INPUT = 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123'
STRETCHED = ('C 0 0 -0.5296; O 0 0 0.7504; H 0 1.0029 -1.0723; '
             'H 0 -1.0029 -1.0723')
WALK_GEOMETRY_TOL = 3 * GEOM_OPT_CONV['step_max']
WALK_ENERGY_TOL = GEOM_OPT_CONV['opt_grad_max'] * WALK_GEOMETRY_TOL


def factory(mol):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


def molecule(atom):
    return gto.M(atom=atom, basis='sto-3g', verbose=0)


def held_walk(atom, engine):
    mol = molecule(atom)
    surface = MeanFieldSurface(mol, factory, numerics=Numerics())
    hold = held_point_group(mol)
    assert hold.group == 'C2v'
    walk = optimize_geometric if engine == 'geometric' else optimize
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out, info = walk(surface, mol, hold=hold, nudge=0.02, verbose=False)
    assert info['converged'], (atom, engine)
    return out, info


def placed(x, y):
    """The largest atom deviation (Bohr) of x placed on y by the rotation,
    or rotation and mirror image, that fits it best."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ yc)
    return float(np.max(np.linalg.norm(xc @ (vt.T @ u.T).T - yc, axis=1)))


def test_held_walks_on_either_engine_end_at_one_c2v_minimum():
    walks = {'geometric, input': held_walk(INPUT, 'geometric'),
             'geometric, stretched': held_walk(STRETCHED, 'geometric'),
             'cartesian, input': held_walk(INPUT, 'cartesian')}
    for name, (_, info) in walks.items():
        assert info['held_point_group']['asymmetry_bohr'] < 1e-10, name
        assert 'held_walk_left_group' not in [
            f['flag'] for f in info.get('walk_flags') or []], name
    ref_mol, ref = walks['cartesian, input']
    for name, (mol, info) in walks.items():
        dr = placed(mol.atom_coords(), ref_mol.atom_coords())
        de = abs(info['energy'] - ref['energy'])
        assert dr < WALK_GEOMETRY_TOL, (name, dr)
        assert de < WALK_ENERGY_TOL, (name, de)


def test_a_held_walk_off_its_group_is_flagged():
    mol = molecule(INPUT)
    hold = held_point_group(mol)
    off = mol.copy()
    coords = mol.atom_coords().copy()
    coords[2, 1] += 10 * HOLD_POINT_GROUP_TOL_BOHR
    off.set_geom_(coords, unit='Bohr')
    info = {'converged': True, 'status': 'ok'}
    with pytest.warns(HeldWalkLeftGroup, match='C2v'):
        held_record(info, hold, off)
    assert [f['flag'] for f in info['walk_flags']] == ['held_walk_left_group']
    asymmetry = info['held_point_group']['asymmetry_bohr']
    assert asymmetry > HOLD_POINT_GROUP_TOL_BOHR
    with pytest.warns(WalkNotRelaxed, match='off the group'):
        flags = relaxation_flags('s1', info)
    assert flags == {'held_walk_left_group': asymmetry}
    # a walk in its group: no flag
    kept = {'converged': True, 'status': 'ok'}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        held_record(kept, hold, mol)
        assert relaxation_flags('s1', kept) == {}
    assert 'walk_flags' not in kept


def test_a_walk_held_in_no_group_keeps_its_coordinates():
    x = molecule(STRETCHED).atom_coords().ravel()
    assert held_coordinates(x) is x
    hold = held_point_group(molecule(INPUT))
    with holding(hold):
        bent = x + 1e-3 * np.arange(x.size)
        assert hold.asymmetry(held_coordinates(bent)) < 1e-14
