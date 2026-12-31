"""The excited-state surface on the density-fitted factor
(`gradients.gwbse.df_excited_state.DFExcitedStateChain`), through the
surface table's two density-fitted rows.

The surface is E_KS + Omega of BSE@G0W0@PBE0 on a density-fitted mean field
(cc-pVDZ, cc-pVDZ-JKFIT for J and K, cc-pVDZ-RI for the factor, XC grid 4)
with the walk's quasiparticle choices: the pole model, the quasiparticle
Hamiltonian with its switched pairs, the outside curve on the admitted set.

Gates:
  * the total gradient against the central difference of the same
    surface's total energy (its conventions frozen at the reference;
    1e-3 Angstrom, SCF at 1e-12) within 2e-6 Ha/Bohr: water S1 and T1
    (Tamm-Dancoff) with chi0 summed in frequency, water S1 and formaldehyde
    S1 with chi0 on the separable chain's time grid;
  * the table: chi0='space-time' and 'imagfrequency' with factorization='df'
    build `DFExcitedStateChain` with chi0 on the time grid and summed in
    frequency; 'imagfrequency' on the separable factors is still refused;
  * the identity names the density-fitted factorization and its chi0 mode,
    so the two modes and the separable chain are three surfaces; a surface
    written and read back (`to_record`, `from_record`) has the same chi0
    mode and, its SCF solved again, the same total energy to SAME_SURFACE_BAR
    (two solves agree to rounding, not bitwise), while the other chi0 mode,
    a real difference, lies beyond that bar;
  * a continuum is refused with the choice that works, on the excited and
    the ground surface, with chi0 on the time grid or summed in frequency;
  * the separable chain on the same mean field (G1) is within 2e-5 Ha of the
    time-grid surface's Omega, the ISDF fit's error on this state.
"""
import re

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import BOHR_TO_ANGSTROM, QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.df_excited_state import DFExcitedStateChain
from src.gradients.gwbse.surface_factory import potential_energy_surface
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.test_df_factorization import FORMALDEHYDE, STEP, molecule

BAR = 2e-6
#: A surface read back from its record solves its SCF again (conv_tol 1e-12,
#: conv_tol_grad 1e-10): two solves agree to rounding (4e-12 Ha seen at 16
#: threads), not bitwise, and to far less than any change of the surface.
SAME_SURFACE_BAR = 1e-10
QP = {'hamiltonian': True, 'switch': tuple(QP_SWITCH),
      'outside_scissor': 'curve'}


def factory(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel()
    assert mf.converged
    return mf


def surface(atom, chi0, spin='singlet', factorization='df', numerics=None):
    mol = molecule(atom)
    mf = factory(mol)
    s = potential_energy_surface(
        mol, factory, mf=mf, ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation(spin, kernel='bse-tda'), chi0=chi0,
        factorization=factorization, residues='sop',
        numerics=numerics or Numerics(qp=QP))
    return mol, mf, s


CASES = [(WATER, 'imagfrequency', 'singlet'), (WATER, 'imagfrequency', 'triplet'),
         (WATER, 'space-time', 'singlet'), (FORMALDEHYDE, 'space-time', 'singlet')]


@pytest.mark.parametrize('atom,chi0,spin', CASES,
                         ids=['water-S1-frequency', 'water-T1-frequency',
                              'water-S1-time-grid', 'formaldehyde-S1-time-grid'])
def test_total_gradient_is_its_central_difference(atom, chi0, spin):
    mol, mf, s = surface(atom, chi0, spin)
    assert isinstance(s, DFExcitedStateChain)
    grad, energy, _ = s.total_gradient(mol)
    worst = 0.0
    for ia in range(mol.natm):
        for x in range(3):
            plus = s.total_energy(molecule(atom, (ia, x, STEP)))
            minus = s.total_energy(molecule(atom, (ia, x, -STEP)))
            fd = (plus - minus) / (2.0 * STEP / BOHR_TO_ANGSTROM)
            worst = max(worst, abs(grad[ia, x] - fd))
    print(f'\n{chi0} {spin}: E {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-8


def test_the_table_builds_both_modes_and_refuses_the_separable_frequency_row():
    _, _, tau = surface(WATER, 'space-time')
    _, _, freq = surface(WATER, 'imagfrequency')
    assert tau.factorization.chi0 == 'time_grid'
    assert freq.factorization.chi0 == 'frequency'
    with pytest.raises(NotImplementedError, match='imagfrequency'):
        surface(WATER, 'imagfrequency', factorization='isdf')


def test_identity_names_the_realization_and_a_record_reads_back():
    mol, mf, tau = surface(WATER, 'space-time')
    _, _, freq = surface(WATER, 'imagfrequency')
    _, _, isdf = surface(WATER, 'space-time', factorization='isdf',
                         numerics=Numerics(qp=QP, isdf={'counts': g1(mol)}))
    ids = [tau.identity(), freq.identity(), isdf.identity()]
    assert ids[0]['grid'] == {'kind': 'density_fitted', 'basis': 'cc-pvdz',
                              'auxbasis': 'cc-pvdz-ri', 'chi0': 'time_grid'}
    assert ids[1]['grid']['chi0'] == 'frequency'
    assert ids[0] != ids[1] and ids[0] != ids[2]
    e0 = tau.total_energy(mol)
    back = DFExcitedStateChain.from_record(tau.to_record(), mol, factory)
    assert back.factorization.chi0 == 'time_grid'
    # the read-back SCF is a second solve: the same surface to rounding, and
    # the other chi0 mode, a real difference of the surface, beyond the bar
    e_back, e_freq = back.total_energy(mol), freq.total_energy(mol)
    print(f'\nread back {e_back - e0:+.2e} Ha, frequency chi0 '
          f'{e_freq - e0:+.2e} Ha')
    assert abs(e_back - e0) < SAME_SURFACE_BAR
    assert abs(e_freq - e0) > SAME_SURFACE_BAR
    om_df, om_isdf = tau.excitation(mol), isdf.excitation(mol)
    print(f'\nOmega DF (time grid) {om_df:.8f}, ISDF G1 {om_isdf:.8f}: '
          f'{om_isdf - om_df:+.2e} Ha')
    assert abs(om_isdf - om_df) <= 2e-5


@pytest.mark.parametrize('chi0', ['space-time', 'imagfrequency'])
@pytest.mark.parametrize('ground, excitation', (
    ('rpa', None), ('dft', Excitation('singlet'))))
def test_a_continuum_is_refused_by_name(ground, excitation, chi0):
    mol = molecule(WATER)

    def build(numerics, **choice):
        return potential_energy_surface(
            mol, factory, ground_state=GroundState(ground, 'pbe0'),
            excitation=excitation, numerics=numerics,
            environment=SolventScreening(mol, solvent='water'), **choice)
    with pytest.raises(ValueError, match='is the gas phase') as refused:
        build(Numerics(), chi0=chi0, factorization='df')
    # the choice it names is one the table takes
    named = dict(re.findall(r"(\w+)='([\w-]+)'", str(refused.value)))
    assert set(named) == {'chi0', 'factorization'}
    assert np.isfinite(build(Numerics(isdf={'counts': g1(mol)}),
                             **named).total_energy(mol))
