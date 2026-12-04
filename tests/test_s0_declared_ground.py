"""The s0 stage relaxes the declared ground state, not the mean field.

An adiabatic gap is E_n(R_n) - E_0(R0), with E_0 the declared ground state:
E_KS ('dft') or E_HF + E_c^dRPA ('rpa'). The excited stages add Omega to that
E_0 (`StateEvaluation.e0`), so R0 must be ITS minimum; an s0 walk on the mean
field's E_KS under --ground rpa leaves R0 at the DFT minimum and the gap
undefined. Pinned here on the tests' formaldehyde run (cc-pVDZ, LRC-wPBEh,
ISDF-K GH mean field, gas):
  - under --ground rpa the s0 surface's energy is E_HF + E_c^dRPA, bitwise
    the E_0 the excited surface's ground half takes at the same geometry, and
    not E_KS; its force is the derivative of that energy (five-point FD);
  - the s0 stage hands that surface to the walk;
  - under the default --ground dft the surface is the mean field's, as
    before, and the s0 stamp is unchanged;
  - a stored s0 relaxed on one ground state is not read back by a run
    declaring the other.
And the hess stage stands on the same E_0 (water cc-pVDZ under --ground rpa):
  - the numerical route differences E_HF + E_c^dRPA's force at R0, the s0
    walk's minimum: its Hessian is symmetric within HESSIAN_FD_ASYMMETRY_TOL,
    has no imaginary mode, and the dRPA gradient along every mode is within
    the walk's tolerance there, where the mean field's is not; a column of it
    is the central difference of that force;
  - the analytic route (pyscf's Hessian of E_KS) is refused for it;
  - an external file is taken as given, warned about and flagged
    'hess_ground_mismatch'; under --ground dft it is not flagged.
"""
import warnings

import numpy as np
import pytest

from src.Base.numerics.constants import (HESSIAN_FD_ASYMMETRY_TOL,
                                         NUCLEAR_FD_STEP)
from src.gradients.mean_field_surface import (MeanFieldSurface,
                                              mean_field_force)
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.gwbse.surface_factory import reference_mean_field
from src.photophysics import stages
from src.photophysics.declaration import DeclarationRefused
from src.photophysics.stages import flag_scfs, ground_minimum, ground_modes
from src.photophysics.store import StoreRefused
from src.properties.duschinsky import CartesianHessian
from src.properties.optimize import resolved_conv
from tests.photophysics_cases import declaration, run_at_r0, run_of
from tests.test_duschinsky import write_orca_hessian
from tests.test_photophysics_scheme_b import spring_hessian

#: Bohr; the five-point stencil and the agreement asked of it, relative to
#: the largest force component (the dRPA ground state's own FD test). Below
#: 2e-4 the stencil sits in the rounding floor of the ISDF-K dRPA energy:
#: analytic minus FD at 5e-5 / 1e-4 / 2e-4 / 4e-4 is +8.1e-9 / +6.9e-9 /
#: -1.8e-9 / -3.6e-11 for (0, 1) and +5.0e-9 / -2.2e-8 / -2.1e-9 / -4.8e-10
#: for (2, 1) on the CI-pinned stack, +1.5e-8 / +2.4e-9 / +3.3e-9 / +3.2e-9
#: and -2.3e-8 / -2.5e-9 / +4.9e-10 / +1.1e-9 on a second one, against a
#: bar of 7.0e-9; 4e-4 is out of the floor on both.
FD_STEP = 4e-4
FD_TOL = 1e-6
#: ulp of E_0 within which two solves of it agree: a BLAS reduction summed in
#: another order reproduces only to a few ulp (one ulp at -114 Ha is 1.4e-14
#: Ha; a run with 24 processes on one node missed exact equality by one)
E0_ROUNDING_ULP = 4
#: (atom, axis): C in plane and an H across it
COORDINATES = ((0, 1), (2, 1))
#: E_HF + E_c^dRPA has no analytic Hessian: its runs take the numerical one
RPA = ('--ground', 'rpa', '--hessian', 'numerical', '--hessian-grid', 'GH')
WATER = ('--system', 'water', '--atom',
         'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692')


def displaced(mol, atom, axis, h):
    m = mol.copy()
    coords = mol.atom_coords().copy()
    coords[atom, axis] += h
    m.set_geom_(coords, unit='Bohr')
    m.build(False, False)
    return m


class Walked(Exception):
    """The s0 stage reached the walk."""


def surface_walked(run, monkeypatch):
    """The surface the s0 stage hands its walk."""
    def relax(surface, mol, **kwargs):
        raise Walked(surface)
    monkeypatch.setattr(stages, 'relax', relax)
    with pytest.raises(Walked) as caught:
        ground_minimum(run)
    return caught.value.args[0]


def same_to_rounding(a, b):
    """Whether two energies (Ha) agree within E0_ROUNDING_ULP ulp."""
    return abs(a - b) <= E0_ROUNDING_ULP * np.spacing(max(abs(a), abs(b)))


def test_rpa_s0_is_e_hf_plus_e_c_drpa_and_its_force(tmp_path, monkeypatch):
    warnings.simplefilter('ignore')
    run = run_of(tmp_path, *RPA)
    surface = surface_walked(run, monkeypatch)
    assert isinstance(surface, RPAGroundStateChain)
    mol = run.mol_in
    e0, e_hf, e_c = surface.energy(mol)
    assert e0 == e_hf + e_c and e_c < 0.0
    # the E_0 the excited stages take: the composed surface's ground half
    mf0 = reference_mean_field(mol, run.factory, run.spec.environment,
                               run.declaration.numerics)
    excited = run.excited_at(run.spec, mol, mf0)
    # two solves of one E_0, not a copy of it: they agree to rounding
    e_excited = excited.ground.energy(mol, mf0)[0]
    e_surface = surface.energy(mol, mf0)[0]
    assert same_to_rounding(e_excited, e_surface), (e_excited, e_surface)
    # and the bar still sees a real difference
    assert not same_to_rounding(e_excited, e_surface + 1e-12)
    assert abs(e0 - mf0.e_tot) > 1e-2
    grad, e, _ = surface.total_gradient(mol)
    assert e == pytest.approx(e0, abs=1e-12)
    for atom, axis in COORDINATES:
        v = [surface.energy(displaced(mol, atom, axis, k * FD_STEP))[0]
             for k in (-2, -1, 1, 2)]
        fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * FD_STEP)
        assert abs(fd - grad[atom, axis]) < FD_TOL * np.abs(grad).max(), (
            atom, axis, fd, grad[atom, axis])


def test_dft_s0_is_the_mean_field_as_before(tmp_path, monkeypatch):
    warnings.simplefilter('ignore')
    run = run_of(tmp_path)
    assert run.declaration.ground == 'dft'
    surface = surface_walked(run, monkeypatch)
    assert type(surface) is MeanFieldSurface
    assert surface.scf_numerics is run.declaration.numerics
    assert 'ground_state' not in run.stamp('s0')
    mf = run.factory(run.mol_in)
    assert surface.total_energy(run.mol_in) == pytest.approx(mf.e_tot,
                                                             abs=1e-10)


GROUND = {'dft': ('--hessian', 'numerical', '--hessian-grid', 'GH'),
          'rpa': RPA}


@pytest.mark.parametrize('stored, declared', [('dft', 'rpa'), ('rpa', 'dft')])
def test_a_stored_s0_of_the_other_ground_is_refused(tmp_path, stored,
                                                    declared):
    other = run_of(tmp_path, *GROUND[stored])
    other.write('s0', {'coords_bohr': other.mol_in.atom_coords()})
    run = run_of(tmp_path, *GROUND[declared])
    with pytest.raises(StoreRefused):
        ground_minimum(run)


def cartesian_directions(modes, masses):
    """The modes (mass-weighted columns) as unit Cartesian directions."""
    d = np.asarray(modes) / np.sqrt(np.repeat(np.asarray(masses), 3))[:, None]
    return d / np.linalg.norm(d, axis=0)


def test_the_numerical_hessian_is_the_drpa_surface_s(tmp_path):
    warnings.simplefilter('ignore')
    run = run_of(tmp_path, *RPA, *WATER)
    s0 = ground_minimum(run)
    assert s0['converged']
    record = flag_scfs(run, 'hess', ground_modes)
    assert record['route'] == 'numerical'
    assert record['info']['asymmetry_rel'] < HESSIAN_FD_ASYMMETRY_TOL
    assert (record['omega'] > 0).all()
    mol0 = run.mol0
    surface = run.ground_surface(mol0)   # the walk's: the run's mean field
    tol = resolved_conv(None)['opt_grad_max']
    directions = cartesian_directions(record['modes'], record['masses'])
    g_rpa = np.asarray(surface.total_gradient(mol0)[0]).ravel()
    g_dft = np.asarray(mean_field_force(run.factory(mol0))).ravel()
    assert np.abs(g_rpa @ directions).max() < tol
    # water: 4.3e-3 Ha/Bohr, ten times the walk tolerance
    assert np.abs(g_dft @ directions).max() > 5 * tol
    # one column: the central difference of E_0's force along O z
    h = NUCLEAR_FD_STEP
    column = (np.asarray(surface.total_gradient(displaced(mol0, 0, 2, h))[0])
              - np.asarray(surface.total_gradient(
                  displaced(mol0, 0, 2, -h))[0])).ravel() / (2 * h)
    hess = np.asarray(record['hess'])
    if hess.ndim == 4:
        hess = hess.transpose(0, 2, 1, 3)
    hess = hess.reshape(3 * mol0.natm, 3 * mol0.natm)
    assert np.abs(hess[:, 2] - column).max() < 1e-4 * np.abs(column).max()


def test_the_analytic_hessian_is_refused_under_rpa():
    declaration('--ground', 'dft', '--hessian', 'analytic-df')
    with pytest.raises(DeclarationRefused, match='no analytic Hessian'):
        declaration('--ground', 'rpa', '--hessian', 'analytic-df')


@pytest.mark.parametrize('ground', ['rpa', 'dft'])
def test_an_external_hessian_under_rpa_is_flagged(tmp_path, ground):
    warnings.simplefilter('ignore')
    mol = run_of(tmp_path / 'probe').mol_in
    path = tmp_path / 's0.hess'
    write_orca_hessian(path, CartesianHessian(mol, spring_hessian(mol)))
    d = declaration('--ground', ground, '--hessian', 'external',
                    '--hessian-file', str(path))
    run = run_at_r0(tmp_path / 'store', d)
    flag_scfs(run, 'hess', ground_modes)
    flags = run.read('hess').get('numerical_flags') or {}
    assert ('hess_ground_mismatch' in flags) == (ground == 'rpa')
