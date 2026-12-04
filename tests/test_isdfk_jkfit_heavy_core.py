"""The ISDF-K mean field fits, and takes J, on the -jkfit set; its grid is the
factors' -ri row (`chain.mean_field_factory`, `ISDFJK(grid_auxbasis=)`).

An RI-C set does not fit a heavy atom's core Coulomb density: on
selenoformaldehyde/def2-TZVPP at the density of a -jkfit PBE0 SCF,
def2-tzvpp-ri puts J 9.0 Ha low and the full exchange 7.1 Ha high, the PBE0
energy 7.2 Ha low, while the ISDF fit reproduces density fitting on its own
set to 1 mHa. On the -jkfit metric over the same grid the gap is 0.2 mHa.

Gated, on the production factory (PBE0, def2-TZVPP, grid 40,25,15,5):
  - selenoformaldehyde's ISDF-K energy is within ENERGY_BAR of the
    density-fitted (-jkfit) mean field's, and the handle fits on -jkfit over
    the -ri row;
  - the ISDF-K force on the chalcogen along the C=X bond matches a central
    finite difference of the same route's energy, so the force carries the
    set the energy is fitted on. Selenoformaldehyde: Richardson-extrapolated
    from STEPS, residual 6e-7 Ha/Bohr (on the -ri metric the force differs
    from this one by 2.7e-2). Thioformaldehyde: one step, whose residual,
    2e-5, is the step-to-step noise of the ISDF-K energy there (about 1e-7
    Ha), which grows as the step shrinks.
"""
import pytest
from pyscf import gto

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerics.numerics import Numerics
from src.photophysics import chain

#: R0 geometries (Angstrom), the chalcogen second.
SELENO = ('C 0 0 -1.386422; Se 0 0 0.359512; H 0 0.919714 -1.952431; '
          'H 0 -0.919714 -1.952431')
THIO = ('C 0 0 -1.022305; S 0 0 0.582884; H 0 0.918395 -1.596159; '
        'H 0 -0.918395 -1.596159')
GRID = '40,25,15,5'
#: |E(ISDF-K) - E(DF, -jkfit)| on selenoformaldehyde, Ha (measured 2.3e-4).
ENERGY_BAR = 1e-3
#: Angstrom; Richardson over (h, h/2) on selenoformaldehyde.
STEPS = (5e-4, 2.5e-4)
#: Angstrom; one central difference on thioformaldehyde.
STEP = 1e-3
#: Ha/Bohr: Richardson on Se (measured 6e-7); one step on S (measured 2e-5).
FORCE_BAR = {'Se': 1e-5, 'S': 5e-5}


def converged(atom, route):
    """The production factory's PBE0 mean field of `atom` on `route`."""
    mol = gto.M(atom=atom, basis='def2-tzvpp', verbose=0)
    numerics = Numerics(scf={
        'route': route, 'conv_tol': 1e-12, 'conv_tol_grad': 1e-10,
        **({'grid_level': GRID} if route == 'isdf' else {})})
    return chain.mean_field_factory('pbe0', numerics, 8000, [],
                                    finish='diis', warm_start=None,
                                    span=(None, None))(mol)


def moved(atom, d):
    """`atom` with its second atom moved by `d` Angstrom along z."""
    parts = [p.split() for p in atom.split(';')]
    parts[1][3] = repr(float(parts[1][3]) + d)
    return '; '.join(' '.join(p) for p in parts)


def central(atom, h):
    """dE/dz of the second atom, Ha/Bohr, by a central difference of h."""
    return ((converged(moved(atom, h), 'isdf').e_tot
             - converged(moved(atom, -h), 'isdf').e_tot)
            / (2 * h / BOHR_TO_ANGSTROM))


def test_selenium_core_matches_density_fitting():
    isdf, dfit = converged(SELENO, 'isdf'), converged(SELENO, 'df')
    mol = isdf.mol
    assert str(isdf.with_df.auxbasis) == chain.scf_auxbasis(mol) \
        == str(dfit.with_df.auxbasis)
    assert isdf.with_df.grid_auxbasis == chain.factor_auxbasis(mol)
    assert abs(isdf.e_tot - dfit.e_tot) < ENERGY_BAR


@pytest.mark.parametrize('element, atom', [('Se', SELENO), ('S', THIO)])
def test_the_force_carries_the_jkfit_fit(element, atom):
    force = converged(atom, 'isdf').nuc_grad_method().kernel()[1, 2]
    if element == 'Se':
        h, h2 = STEPS
        fd = (4 * central(atom, h2) - central(atom, h)) / 3
    else:
        fd = central(atom, STEP)
    assert abs(force - fd) < FORCE_BAR[element]
