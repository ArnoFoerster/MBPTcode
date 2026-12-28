"""The one-shot state-specific force over ranks (`gradients.gwbse.
one_shot_force`): S1 of water/cc-pVDZ in toluene with its linear-response term
and three held roots, on the row fit, whose factors three simulated ranks hold
in slices, and on the replicated fit; on the row fit on the dRPA ground state
too. Every rank returns the same bits, and
they are one rank's energy and force within the bars below: the ranks sum the
SCF in other pieces, so S0's loop stops at charges up to its tolerance apart.

Run: python -m pytest tests/test_one_shot_force_ranks.py
"""
import numpy as np
import pytest

from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.rpa.chain_settings import with_setting
from tests.test_gwbse_solvation_loop import fit_numerics, molecule
from tests.test_one_shot_force import surface

ENERGY_BAR, FORCE_BAR = 1e-9, 1e-7


def on_this_rank(comm, fit, tda, ground):
    mol = molecule()
    num = fit_numerics(mol, fit)
    for name, value in (('solver', 'davidson'), ('nroots', 3)):
        num = with_setting(num, f'bse.{name}', value)
    force, energy, diag = surface(mol, 'singlet', tda, num,
                                  ground=ground).total_gradient(mol)
    return energy, force, diag['state_mixing']


@pytest.mark.parametrize('fit, tda, ground', [
    ('rows', True, 'dft'), ('rows', False, 'dft'), ('replicated', True, 'dft'),
    ('rows', True, 'rpa')])
def test_three_ranks_give_the_serial_force(fit, tda, ground):
    serial = on_this_rank(None, fit, tda, ground)
    ranks = run_simulated(lambda comm: on_this_rank(comm, fit, tda, ground), 3)
    for got in ranks[1:]:
        assert got[0] == ranks[0][0] and got[2] == ranks[0][2]
        assert np.array_equal(got[1], ranks[0][1])
    energy = abs(ranks[0][0] - serial[0])
    force = np.abs(ranks[0][1] - serial[1]).max()
    print(f'\n{fit} tda={tda} {ground}: {energy:.1e} Ha, {force:.1e} Ha/Bohr')
    assert energy < ENERGY_BAR and force < FORCE_BAR
