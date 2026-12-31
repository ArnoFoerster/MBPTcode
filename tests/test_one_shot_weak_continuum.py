"""The one-shot state-specific energies against the converged loop in a weak
continuum: water/cc-pVDZ, Hartree-Fock, S1 and T1, eps_static 1.2 and 1.1 at
eps_inf = 1 (no linear-response term, so the loop and the one-shot energy
share Omega).

The converged loop is G_0 + Omega + 1/2 dV Q dV + O(Q^2) with dV of its own
orbital-relaxed density. Between the two dielectric constants Q changes by
about 1.9, so a remainder of first order shrinks 1.9 times and one of second
order 3.6 times.

  * c1, the bare response on the relaxed density, is that first order: its
    remainder shrinks at least 3 times.
  * The scheme's own term relaxes rho with the static RPA response of the fixed
    amplitudes, which is not dOmega/dh: against c1 it differs at FIRST order.
    The difference in units of c2 is therefore a constant of the molecule,
    the same at both dielectric constants up to the next order: within 0.1,
    twice the change of Q's strength (0.05) between them.
"""
import pytest

from src.environments import solvation_loop as sl
from tests.one_shot_cases import continuum, evaluated, excited
from tests.test_gwbse_solvation_loop import ground_of, molecule


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_remainders_against_the_loop(spin):
    mol = molecule()
    remainder, apart = {}, {}
    for eps in (1.2, 1.1):
        field = continuum(mol, eps_static=eps, eps_inf=1.0)
        state = excited(mol, field, spin)
        g0 = sl.equilibrate(ground_of(state), field, settle=True)
        r = evaluated(state, field, ground_loop=g0, relaxed_density=True)
        loop = sl.equilibrate(state, field, q0=g0.q, settle=True)
        assert loop.converged
        eq = r['equilibrium']
        first_order = r['G_0'] + r['omega'] + eq['c1']
        remainder[eps] = abs(loop.energy - first_order)
        apart[eps] = (eq['term'] - eq['c1']) / eq['c2']
        print(f'\n{spin} eps {eps}: loop {loop.energy - r["G_0"] - r["omega"]:.8f}, '
              f'term {eq["term"]:.8f}, c1 {eq["c1"]:.8f}, c2 {eq["c2"]:.8f}, '
              f'c3 {eq["c3"]:.8f}, c2_fit {eq["c2_fit"]:.8f} Ha')
        assert remainder[eps] < 0.1 * abs(eq['c1'])
    assert remainder[1.2] > 3.0 * remainder[1.1], remainder
    assert abs(apart[1.2] - apart[1.1]) < 0.1, apart
