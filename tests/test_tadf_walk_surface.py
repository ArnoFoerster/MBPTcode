"""The walks run on a mean-field surface smooth at their step.

The stages relax S0, S1 and T1 on E_KS + Omega with an ISDF-K mean field.
The ISDF-K energy depends on the orientation of each atom's interpolation
cloud. On each geometry's own covariant frames a cloud turns at the inverse
gap of the atom's neighbour tensor where two of its eigenvalues are close
(formaldehyde's carbon, 19 rad/Bohr), and the energy is then rough on the
scale of a walk's last steps although its force is exact: the force
differences and the energy differences disagree on the curvature, the
quasi-Newton model built from the forces mispredicts the energy, and the walk
stalls with steps along the force raising the energy (DMABN S1 at G1:
|g|max ~7e-4 Ha/Bohr for 70 steps). Every walk surface therefore places the
clouds of every geometry on the frames of its reference turned with the whole
molecule (`isdf_jk.FrozenFrames`): the ground state's `MeanFieldSurface`
(`mean_field_surface.surface_frames`) as the excited chains do.

The check: along formaldehyde's in-plane C_y at NUCLEAR_FD_STEP, on the s0
walk's own surface (`Run.ground_surface`) on the command line's default
mean-field grid, the curvature from the forces (F(+h) - F(-h)) / 2h and from
the energies (E(+h) + E(-h) - 2 E(0)) / h^2 agree to HESSIAN_FD_ASYMMETRY_TOL
relative. Measured, LRC-wPBEh/cc-pVDZ on GH: 3.7e-2 on each geometry's own
frames, below 1e-6 on the reference's; the reference's energy is the same
either way.
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import (HESSIAN_FD_ASYMMETRY_TOL,
                                         ISDF_HESSIAN_MIN_GRID, NUCLEAR_FD_STEP)
from src.photophysics.stages import ground_minimum
from src.photophysics.store import StoreRefused
from src.properties.hessian import require_hessian_grid
from src.gradients.mean_field_surface import mean_field_force
from tests.photophysics_cases import run_of

#: formaldehyde off its minimum, C2v: C_y breaks the symmetry
CH2O = ('C 0.0 0.0 -0.6035; O 0.0 0.0 0.7349; H 0.0 0.9753 -1.1057; '
        'H 0.0 -0.9753 -1.1057')


def displaced(mol, ia, x, h):
    """`mol` with atom ia moved by h Bohr along x."""
    coords = mol.atom_coords().copy()
    coords[ia, x] += h
    m = mol.copy()
    m.set_geom_(coords, unit='Bohr')
    m.build(False, False)
    return m


def curvatures(factory, mol, ia, x, h):
    """(force-difference, energy-difference) curvature along (ia, x) of the
    mean fields `factory` converges at each geometry on its own frames."""
    out = {}
    for sign in (-1, 0, 1):
        mf = factory(displaced(mol, ia, x, sign * h))
        out[sign] = (mf.e_tot, np.asarray(mean_field_force(mf))[ia, x])
    k_force = (out[1][1] - out[-1][1]) / (2 * h)
    k_energy = (out[1][0] + out[-1][0] - 2 * out[0][0]) / h ** 2
    return k_force, k_energy, mf


def surface_curvatures(surface, mol, ia, x, h):
    """(force-difference, energy-difference) curvature along (ia, x) on
    `surface`, whose reference is `mol`."""
    out = {}
    for sign in (0, -1, 1):
        m = displaced(mol, ia, x, sign * h)
        grad, energy, _ = surface.total_gradient(m)
        out[sign] = (energy, np.asarray(grad)[ia, x])
    k_force = (out[1][1] - out[-1][1]) / (2 * h)
    k_energy = (out[1][0] + out[-1][0] - 2 * out[0][0]) / h ** 2
    return k_force, k_energy


def relative_mismatch(k_force, k_energy):
    """|k_force - k_energy| relative to k_force."""
    return abs(k_force - k_energy) / abs(k_force)


def test_walk_mean_field_is_smooth_at_the_step(tmp_path):
    run = run_of(tmp_path)
    assert run.declaration.numerics.scf.grid_level == ISDF_HESSIAN_MIN_GRID
    mol = gto.M(atom=CH2O, basis='cc-pvdz', verbose=0)
    surface = run.ground_surface(mol)
    k_force, k_energy = surface_curvatures(surface, mol, 0, 1, NUCLEAR_FD_STEP)
    rel = relative_mismatch(k_force, k_energy)
    assert rel < HESSIAN_FD_ASYMMETRY_TOL, (
        f'the walks\' mean field is rough at h = {NUCLEAR_FD_STEP}: curvature '
        f'{k_force:.5f} from the forces, {k_energy:.5f} from the energies '
        f'(relative {rel:.2e})')
    require_hessian_grid(surface._mean_field(mol))


def test_the_coarse_grid_is_still_asked_for_by_name(tmp_path):
    """--scf-grid G1 asks for the coarse grid by name, and on each
    geometry's own frames (the factory's mean fields alone) the curvature
    check fails on it."""
    run = run_of(tmp_path, '--scf-grid', 'G1')
    mol = gto.M(atom=CH2O, basis='cc-pvdz', verbose=0)
    k_force, k_energy, _ = curvatures(run.factory, mol, 0, 1,
                                      NUCLEAR_FD_STEP)
    assert relative_mismatch(k_force, k_energy) > HESSIAN_FD_ASYMMETRY_TOL


def test_a_record_on_another_mean_field_is_refused(tmp_path):
    """R0, the Hessian and the walks stand on the mean field s0 relaxed on,
    so a run declaring another one refuses the store rather than walking a
    GH surface from a G1 minimum."""
    coarse = run_of(tmp_path, '--scf-grid', 'G1')
    assert coarse.declaration.mean_field_name == 'ISDF-K G1'
    coarse.write('s0', {'coords_bohr': coarse.mol_in.atom_coords()})
    run = run_of(tmp_path)
    assert run.declaration.mean_field_name == f'ISDF-K {ISDF_HESSIAN_MIN_GRID}'
    with pytest.raises(StoreRefused, match='mean_field'):
        ground_minimum(run)
