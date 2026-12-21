"""The ISDF force on linear molecules, whose atomic frames are degenerate.

Every atom of a linear molecule has the neighbour tensor (W, 0, 0): its two
axes across the line are fixed by a lab reference, and a bend picks them
discontinuously, so the covariant frames have no derivative there. A surface
places its clouds on frames frozen at its reference instead, turned with the
molecule (`isdf_jk.FrozenFrames`), and for a linear reference that turn is the
smallest rotation of its axis onto the geometry's (`body_frame.BodyFrame`).

Gated on HCN and acetylene, PBE0/cc-pVDZ:
  - S0, the mean-field surface, on the AO-product fit and on the tabulated
    one: the force is the seven-point difference of the surface's energy, at
    the linear reference (every Cartesian component) and at a geometry bent
    and stretched off it (a generic, a bending and a stretching direction),
    within the ISDF gradient bar;
  - S1 (BSE-TDA singlet) of the excited-state chain on HCN, the same
    directions at both geometries;
  - at a linear geometry a rigid motion leaves the energy unchanged, the force
    carries no net force or torque, and it turns with the clouds: by the
    smallest rotation of the axis, which places the nuclei as the motion does
    (a twist about the axis leaves them in place) but not the fit's bending
    artifact, which turns with the clouds (Hartree-Fock: no lab-fixed
    exchange-correlation grid);
  - a mean field outside a surface with a degenerate frame is flagged and
    takes the force of its frames frozen at its geometry: the surface's;
  - a surface frozen on acetylene bent 2e-3 of its length (a walk's minimum,
    linear only to its convergence) takes the axis frame, flagged; at a
    geometry bent 1e-4 with the bend plane turned 90 degrees, where the
    Kabsch rotation has no derivative, the force is the seven-point
    difference of the energy.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import dft, gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.factorization.ao_product_fit import c4_orbits
from src.Base.geometry.body_frame import BodyFrame, principal_spreads
from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.isdf_mean_field import (isdf_jk_with_force,
                                           isdf_mean_field_gradient)
from src.gradients.mean_field_surface import MeanFieldSurface
from tests.pins import isdf_gradient_bar
from tests.test_body_fixed_frames import (ENERGY_TOL, RIGID_TOL, SHIFT,
                                          rigid_part, rotation)

BASIS = 'cc-pvdz'
LINEAR = {'hcn': 'H 0 0 -1.0655; C 0 0 0; N 0 0 1.1532',
          'acetylene': 'H 0 0 -1.6630; C 0 0 -0.6015; C 0 0 0.6015; '
                       'H 0 0 1.6630'}
#: The mean field's fit: pivoted AO products, or the level's tabulated one.
FITS = {'ao_products': {'test_set': 'ao_products', 'pivot_points': 250},
        'tabulated': {}}
#: Step of the seven-point differences, Bohr. Five points at this step miss
#: the H-C stretch of HCN by 3e-8 (the h^4 term of a stiff bond).
FD_STEP = 1e-3
#: How far the bent geometry is off the line, Bohr (a seeded displacement).
BEND = 0.08


def numerics_of_fit(fit):
    return Numerics(isdf=dict(level='G1', **FITS[fit]),
                    scf={'grid_level': 'G1'})


def pbe0(numerics):
    def factory(m):
        mf = isdf_jk_with_force(dft.RKS(m, xc='pbe0'),
                                auxbasis=BASIS + '-ri', numerics=numerics)
        mf.grids.level = 4
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-12, 400
        mf.kernel()
        return mf
    return factory


def at(mol, x):
    m = mol.copy()
    m.set_geom_(x, unit='Bohr')
    m.build(False, False)
    return m


def linear(name):
    return gto.M(atom=LINEAR[name], basis=BASIS, verbose=0)


def bent(mol):
    rng = np.random.default_rng(7)
    return at(mol, mol.atom_coords() + BEND * rng.normal(size=(mol.natm, 3)))


def directions(mol):
    """A generic, a bending and a stretching direction, normalized."""
    n = mol.natm
    generic = np.random.default_rng(0).normal(size=(n, 3))
    bend = np.zeros((n, 3))
    bend[1] = [1.0, 0.5, 0.0]
    bend[[0, 2]] = [-0.5, -0.25, 0.0]
    stretch = np.zeros((n, 3))
    stretch[0, 2], stretch[-1, 2] = -1.0, 1.0
    return [d / np.linalg.norm(d) for d in (generic, bend, stretch)]


def cartesian(mol):
    out = []
    for i in range(mol.natm):
        for a in range(3):
            d = np.zeros((mol.natm, 3))
            d[i, a] = 1.0
            out.append(d)
    return out


def seven_point(energy, mol, d, h=FD_STEP):
    x0 = mol.atom_coords()
    v = [energy(at(mol, x0 + k * h * d)) for k in (-3, -2, -1, 1, 2, 3)]
    return (-v[0] + 9 * v[1] - 45 * v[2] + 45 * v[3] - 9 * v[4] + v[5]) \
        / (60 * h)


def worst_miss(energy, g, mol, dirs):
    return max(abs(seven_point(energy, mol, d) - float((g * d).sum()))
               for d in dirs)


@pytest.mark.parametrize('fit', sorted(FITS))
@pytest.mark.parametrize('name', sorted(LINEAR))
def test_the_ground_state_force_is_its_derivative(name, fit):
    warnings.simplefilter('ignore')
    mol = linear(name)
    surface = MeanFieldSurface(mol, pbe0(numerics_of_fit(fit)),
                               numerics=numerics_of_fit(fit))
    g0 = surface.total_gradient(mol)[0]
    held = surface.mean_field(mol)[1].with_df
    assert (held.test_set == 'ao_products') == (fit == 'ao_products')
    assert held.frozen_frames is not None
    assert worst_miss(surface.total_energy, g0, mol, cartesian(mol)) \
        < isdf_gradient_bar()
    off = bent(mol)
    g1 = surface.total_gradient(off)[0]
    assert worst_miss(surface.total_energy, g1, off, directions(off)) \
        < isdf_gradient_bar()


def test_the_excited_state_force_is_its_derivative():
    warnings.simplefilter('ignore')
    mol = linear('hcn')
    numerics = numerics_of_fit('ao_products')
    chain = ExcitedStateChain(mol, pbe0(numerics), spin='singlet',
                              bse_tda=True, numerics=numerics)

    def energy(m):
        return chain.energy(m)[0]
    for where in (mol, bent(mol)):
        g = chain.total_gradient(where)[0]
        assert worst_miss(energy, g, where, directions(where)) \
            < isdf_gradient_bar()


def test_a_rigid_motion_of_a_linear_geometry():
    warnings.simplefilter('ignore')
    numerics = numerics_of_fit('ao_products')

    def factory(m):
        mf = isdf_jk_with_force(scf.RHF(m), auxbasis=BASIS + '-ri',
                                numerics=numerics)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-12, 400
        mf.kernel()
        return mf
    mol = linear('hcn')
    surface = MeanFieldSurface(mol, factory, numerics=numerics)
    g0, e0 = surface.total_gradient(mol)[:2]
    x = mol.atom_coords()
    c = x.mean(axis=0)
    moved = at(mol, (x - c) @ rotation().T + c + SHIFT)
    q = BodyFrame(x).rotation(moved.atom_coords())
    assert np.abs((x - c) @ q + c + SHIFT - moved.atom_coords()).max() < 1e-12
    g1, e1 = surface.total_gradient(moved)[:2]
    assert abs(e1 - e0) < ENERGY_TOL
    assert np.abs(g1 - g0 @ q).max() < isdf_gradient_bar()
    for where, g in ((mol, g0), (moved, g1)):
        force, torque = rigid_part(where, g)
        assert force < RIGID_TOL and torque < RIGID_TOL, (force, torque)


def test_a_mean_field_outside_a_surface_freezes_its_frames():
    warnings.simplefilter('ignore')
    numerics = numerics_of_fit('tabulated')
    mol = linear('hcn')
    mf = pbe0(numerics)(mol)
    flags = []
    with collecting(flags):
        g = np.asarray(isdf_mean_field_gradient(mf))
    assert 'isdf_frames_frozen_here' in [f['flag'] for f in flags]
    surface = MeanFieldSurface(mol, pbe0(numerics), numerics=numerics)
    assert np.abs(g - surface.total_gradient(mol)[0]).max() \
        < isdf_gradient_bar()



def bent_by(mol, ratio, plane=0.0):
    """`mol` (linear along z) with its end atoms moved across the line so
    that its second principal spread is `ratio` of its first, bent in the
    plane turned by `plane` degrees about z from xz."""
    x = mol.atom_coords()
    a = np.radians(plane)
    x[[0, -1], :2] = 1e-3 * np.array([np.cos(a), np.sin(a)])
    s = principal_spreads(x)
    x[[0, -1], :2] *= ratio * s[0] / s[1]
    return at(mol, x)


def test_a_nearly_linear_reference_keeps_its_force_the_slope():
    warnings.simplefilter('ignore')
    numerics = numerics_of_fit('ao_products')
    ref = bent_by(linear('acetylene'), 2e-3)
    surface = MeanFieldSurface(ref, pbe0(numerics), numerics=numerics)
    surface.total_energy(ref)
    assert surface.mean_field(ref)[1].with_df.frozen_frames.body.mode == 'axial'
    here = bent_by(ref, 1e-4, plane=90.0)
    g = surface.total_gradient(here)[0]
    assert worst_miss(surface.total_energy, g, here, directions(here)) \
        < isdf_gradient_bar()


def hf_surface(mol, numerics):
    def factory(m):
        mf = isdf_jk_with_force(scf.RHF(m), auxbasis=BASIS + '-ri',
                                numerics=numerics)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-14, 1e-12, 400
        mf.kernel()
        return mf
    return MeanFieldSurface(mol, factory, numerics=numerics)


@pytest.mark.parametrize('pivot', [{'pivot_points': 250},
                                   {'pivot_threshold': 1e-4}])
def test_a_linear_molecules_pivots_are_closed_under_c4(pivot):
    """A linear molecule's clouds sit on its axis frame, and its pivots,
    counted or thresholded, bring every point's images under the rotations by
    90 degrees about the axis: the kept clouds are closed, and the record
    names the group and the count."""
    warnings.simplefilter('ignore')
    numerics = Numerics(isdf=dict(level='G1', test_set='ao_products', **pivot),
                        scf={'grid_level': 'G1'})
    mol = linear('hcn')
    surface = hf_surface(mol, numerics)
    surface.total_energy(mol)
    frozen = surface.mean_field(mol)[1].with_df.frozen_frames
    record = frozen.to_record()
    assert record['pivot_orbits'] == 'C4' and record['body_frame'] == 'axial'
    clouds = frozen.selection[0]
    assert record['pivot_count'] == sum(len(c) for c in clouds)
    if 'pivot_points' in pivot:
        assert 250 <= record['pivot_count'] <= 253
    images = c4_orbits(clouds)
    assert (images >= 0).all()
    assert np.allclose(frozen.frames, frozen.frames[0])


def test_a_linear_geometry_has_no_bending_force():
    """On the line the force has no component across it: the C4-closed
    clouds leave the energy even in a bend to the order the fit holds."""
    warnings.simplefilter('ignore')
    numerics = numerics_of_fit('ao_products')
    mol = linear('acetylene')
    g = hf_surface(mol, numerics).total_gradient(mol)[0]
    assert np.abs(g[:, :2]).max() < 1e-8


@pytest.mark.parametrize('ratio', [3e-3, 3e-2])
def test_a_bent_geometry_on_a_linear_reference_is_invariant(ratio):
    """Off the line the axial frame follows the twist, so a rigid motion of a
    bent geometry moves its energy by no more than the C4 clouds' exposure
    to the twist left untracked (BODY_FRAME_TWIST_GAMMA0: 2e-12 Ha at a bend
    of 1e-3, growing as the bend to the fourth power, 1.6e-10 at 3e-3; 3e-10
    Ha)."""
    warnings.simplefilter('ignore')
    numerics = numerics_of_fit('ao_products')
    mol = linear('acetylene')
    surface = hf_surface(mol, numerics)
    here = bent_by(mol, ratio, plane=35.0)
    x = here.atom_coords()
    c = x.mean(axis=0)
    e0 = surface.total_energy(here)
    e1 = surface.total_energy(at(mol, (x - c) @ rotation().T + c + SHIFT))
    assert abs(e1 - e0) < 3e-10


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
