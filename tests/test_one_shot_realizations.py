"""The one-shot state-specific energies on two factorizations and over ranks:
water/cc-pVDZ, Hartree-Fock, toluene.

  * The separable factors (G1) against the density-fitted one, chi0 on the
    same time grid: S1 with its linear-response term and T1. Omega and the two
    terms agree to 5e-5 Ha (1.4 meV), below the few meV the scheme is judged
    by; the two chains' Omega are 2e-5 Ha apart in the gas phase
    (test_df_excited_state) and the term is a second-order energy of a
    density on the same fit.
  * One rank against three simulated ones, the replicated fit's factors
    sliced over them, S1: every rank returns the same numbers, and they are
    the serial ones to 1e-9 Ha: the ranks sum the SCF in other pieces, so S0's loop
    stops at charges up to its tolerance (1e-10 e) apart.
"""
import pytest

from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.one_shot_cases import continuum, density_fitted, evaluated, excited
from tests.test_gwbse_solvation_loop import fit_numerics, molecule

FIT_BAR = 5e-5
RANKS_BAR = 1e-9


def energies(r):
    return {'omega': r['omega'], 'equilibrium': r['equilibrium']['term'],
            'vertical': r['vertical']['term']}


def farthest(a, b):
    return max(abs(a[k] - b[k]) for k in a)


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_separable_and_the_fitted_factors(spin):
    mol = molecule()
    field = continuum(mol)
    isdf = energies(evaluated(excited(mol, field, spin), field))
    df = energies(evaluated(
        excited(mol, field, spin, density_fitted('time_grid')), field))
    print(f'\n{spin}: ISDF {isdf}\n{spin}: DF   {df}')
    assert farthest(isdf, df) < FIT_BAR
    if spin == 'singlet':
        # the linear-response term is in both
        bare = energies(evaluated(excited(
            mol, field, spin, density_fitted('time_grid'), lr=False), field))
        assert abs(bare['omega'] - df['omega']) > FIT_BAR


def on_this_rank(comm, fit='replicated'):
    mol = molecule()
    field = continuum(mol)
    return evaluated(excited(mol, field, 'singlet', num=fit_numerics(mol, fit)),
                     field)


def test_three_ranks_give_the_serial_energies():
    serial = on_this_rank(None)
    ranks = run_simulated(on_this_rank, 3)
    assert ranks[1] == ranks[0] and ranks[2] == ranks[0]
    assert farthest(energies(ranks[0]), energies(serial)) < RANKS_BAR
