"""The dRPA ground state on the density-fitted factor
(`gradients.rpa.df_ground_state.DFRPAGroundStateChain`) and the excited
surface on it (`RPABSESurface` on a `DFFactorization`), through the surface
table's density-fitted rows ('rpa', -, 'space-time' | 'imagfrequency', 'df').

E_0 = E_HF + E_c^dRPA on a density-fitted PBE0 mean field (cc-pVDZ,
cc-pVDZ-JKFIT for J and K, cc-pVDZ-RI for the factor, XC grid 4); the
excited state BSE@G0W0 (Tamm-Dancoff) with the walk's quasiparticle choices.

Gates:
  * the total gradient against the central difference of the same
    surface's total energy (1e-3 Angstrom, SCF at 1e-12): the five-point
    one within 1e-8 Ha/Bohr for water E_0 with chi0 on the time grid and
    summed in frequency and formaldehyde E_0 on the time grid, the
    three-point one within 2e-6 Ha/Bohr for water E_0 + Omega of S1 and T1
    on the time grid;
  * E_c against the dense quasi-boson route fitted in the same auxiliary
    basis (row ('rpa', NO_EXCITATION, 'dense-qb', 'df'), an independent
    realization: the Casida trace formula on the fitted (pq|rs), no
    quadrature): within DENSE_BAR, the space-time quadrature's error;
  * against the separable chain at a tight setting (G3, pivot threshold
    1e-6) on the same mean field: E_c within ISDF_ENERGY_BAR, the force
    within ISDF_FORCE_BAR, the ISDF fit's error there;
  * the composed surface's halves stand on one factorization and read one B
    per mean field; a record reads back to the same surface;
  * the continuum fold and a separable factorization are refused.
"""
import numpy as np
import pytest
from pyscf import dft

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import BOHR_TO_ANGSTROM, QP_SWITCH
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.factor_chain import FrozenFactorization
from tests.isdf_test_grid import counts_at
from tests.molecules import WATER
from tests.test_df_factorization import FORMALDEHYDE, STEP, molecule

BAR = 2e-6
#: The five-point difference of E_0: water 4.9e-10 (time grid) and 5.4e-10
#: (frequency), formaldehyde 2.3e-10 Ha/Bohr (workstation 12-16); the
#: three-point one's step error is 5e-7 to 2e-6 there.
GROUND_BAR = 1e-8
#: E_c on the time grid against the Casida trace formula on the same fitted
#: integrals: water +2.8e-7 Ha (space-time above dense, workstation 12-16).
DENSE_BAR = 1e-6
#: The separable chain at G3, pivot threshold 1e-6, against the density-
#: fitted factor on one mean field: water E_c -7.3e-7 Ha (ISDF below DF),
#: force at most 4.8e-6 Ha/Bohr (workstation 12-16).
ISDF_ENERGY_BAR = 5e-6
ISDF_FORCE_BAR = 2e-5
SAME_SURFACE_BAR = 1e-10
QP = {'hamiltonian': True, 'switch': tuple(QP_SWITCH),
      'outside_scissor': 'curve'}
PBE0 = GroundState('rpa', 'pbe0')


def factory(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel()
    assert mf.converged
    return mf


def surface(atom, chi0='space-time', factorization='df', excitation=None,
            numerics=None):
    mol = molecule(atom)
    mf = factory(mol)
    kw = {} if excitation is None else {'residues': 'sop'}
    s = potential_energy_surface(
        mol, factory, mf=mf, ground_state=PBE0, excitation=excitation,
        chi0=chi0, factorization=factorization,
        numerics=numerics or (Numerics() if excitation is None
                              else Numerics(qp=QP)), **kw)
    return mol, mf, s


def central_difference_gap(s, mol, atom, points=3):
    """(gradient, energy, max |analytic - FD|): the three-point central
    difference, or with points=5 the five-point one (step error h^4)."""
    grad, energy, diags = s.total_gradient(mol)
    h = STEP / BOHR_TO_ANGSTROM
    worst = 0.0
    for ia in range(mol.natm):
        for x in range(3):
            e = {k: s.total_energy(molecule(atom, (ia, x, k * STEP)))
                 for k in ((-2, -1, 1, 2) if points == 5 else (-1, 1))}
            fd = ((e[1] - e[-1]) / (2.0 * h) if points == 3 else
                  (8.0 * (e[1] - e[-1]) - (e[2] - e[-2])) / (12.0 * h))
            worst = max(worst, abs(grad[ia, x] - fd))
    return grad, energy, worst


GROUND_CASES = [(WATER, 'space-time'), (WATER, 'imagfrequency'),
                (FORMALDEHYDE, 'space-time')]


@pytest.mark.parametrize('atom,chi0', GROUND_CASES,
                         ids=['water-time-grid', 'water-frequency',
                              'formaldehyde-time-grid'])
def test_ground_gradient_is_its_central_difference(atom, chi0):
    mol, mf, s = surface(atom, chi0)
    assert isinstance(s, DFRPAGroundStateChain)
    grad, energy, worst = central_difference_gap(s, mol, atom, points=5)
    print(f'\nE_0 {chi0}: E {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= GROUND_BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-8


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_composed_gradient_is_its_central_difference(spin):
    mol, mf, s = surface(WATER, excitation=Excitation(spin, kernel='bse-tda'))
    assert isinstance(s, RPABSESurface)
    assert s.ground.factorization is s.excited.factorization
    grad, energy, worst = central_difference_gap(s, mol, WATER)
    print(f'\nE_0 + Omega {spin}: E {energy:.10f}; max |analytic - FD| '
          f'{worst:.2e}, max |force| {np.abs(grad).max():.2e}')
    assert worst <= BAR


def test_correlation_energy_against_the_dense_density_fitted_route():
    mol, mf, s = surface(WATER)
    numerics = Numerics(isdf={'auxbasis': s.factorization.auxbasis})
    dense = potential_energy_surface(mol, factory, mf=mf, ground_state=PBE0,
                                     chi0='dense-qb', factorization='df',
                                     numerics=numerics)
    e_dense = dense.correlation_energy(mol, mf)
    e_space_time = s.correlation_energy(mol, mf)
    print(f'\nE_c dense-qb df {e_dense:.10f}, space-time df '
          f'{e_space_time:.10f}: space-time - dense {e_space_time - e_dense:+.2e}')
    assert abs(e_space_time - e_dense) <= DENSE_BAR
    assert abs(s.total_energy(mol) - dense.total_energy(mol, mf)) <= DENSE_BAR


def test_against_the_separable_chain_at_a_tight_setting():
    mol, mf, s = surface(WATER)
    tight = Numerics(isdf={'counts': counts_at(mol, 'G3'),
                           'pivot_threshold': 1e-6})
    isdf = potential_energy_surface(mol, factory, mf=mf, ground_state=PBE0,
                                    chi0='space-time', factorization='isdf',
                                    numerics=tight)
    g_df, e_df, _ = s.total_gradient(mol)
    g_isdf, e_isdf, _ = isdf.total_gradient(mol)
    e_c = (s.correlation_energy(mol, mf), isdf.correlation_energy(mol, mf))
    print(f'\nE_c df {e_c[0]:.10f}, isdf {e_c[1]:.10f}: isdf - df '
          f'{e_c[1] - e_c[0]:+.2e}; E_0 isdf - df {e_isdf - e_df:+.2e}; '
          f'max |force isdf - df| {np.abs(g_isdf - g_df).max():.2e}')
    assert abs(e_c[1] - e_c[0]) <= ISDF_ENERGY_BAR
    assert abs(e_isdf - e_df) <= ISDF_ENERGY_BAR
    assert np.abs(g_isdf - g_df).max() <= ISDF_FORCE_BAR


def test_one_factor_per_mean_field_and_a_record_reads_back():
    mol, mf, s = surface(WATER, excitation=Excitation('singlet',
                                                      kernel='bse-tda'))
    b_ground = s.ground.df_factors_at(mol, mf)
    b_excited = s.excited.df_factors_at(mol, mf)
    assert b_ground is b_excited
    e0 = s.total_energy(mol)
    back = RPABSESurface.from_record(s.to_record(), mol, factory)
    assert isinstance(back.ground, DFRPAGroundStateChain)
    assert back.ground.factorization is back.excited.factorization
    assert back.ground.factorization.chi0 == 'time_grid'
    assert abs(back.total_energy(mol) - e0) <= SAME_SURFACE_BAR
    alone = DFRPAGroundStateChain.from_record(s.ground.to_record(), mol,
                                              factory)
    assert abs(alone.total_energy(mol) - s.ground.total_energy(mol)) \
        <= SAME_SURFACE_BAR


def test_the_fold_and_a_separable_factorization_are_refused():
    mol = molecule(WATER)
    mf = factory(mol)
    with pytest.raises(ValueError, match='solvent.fold'):
        DFRPAGroundStateChain(mol, factory, mf=mf,
                              numerics=Numerics(solvent={'fold': True}))
    numerics = Numerics(isdf={'counts': counts_at(mol, 'G1')})
    with pytest.raises(ValueError, match='density-fitted factorization'):
        DFRPAGroundStateChain(mol, factory, mf=mf, numerics=numerics,
                              factorization=FrozenFactorization(mol,
                                                                numerics))
