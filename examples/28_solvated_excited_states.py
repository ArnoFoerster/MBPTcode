"""Absorption and emission of a molecule in a solvent, two ways

The loop solves the excited state until it is consistent with the solvent
charges it induces; the one-shot scheme solves it once and adds the solvent's
answer afterwards. The geometry is not relaxed.

    python examples/28_solvated_excited_states.py
"""
import os
import sys
import warnings

from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.environments.medium import parse
from src.environments.reaction_field import ContinuumField, NoMedium
from src.environments.solvation_loop import vertical_energies
from src.gradients.gwbse.one_shot_solvation import one_shot
from src.gradients.gwbse.state_model import GWBSEState

warnings.simplefilter('ignore')

mol = gto.M(atom='C 0 0 0; O 0 0 1.208; H 0 0.943 -0.588; H 0 -0.943 -0.588',
            basis='cc-pvdz', verbose=0)
numerics = Numerics(isdf={'level': 'G1'})


def make_scf(m):
    mf = scf.RHF(m).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    return mf


def ground():
    return GWBSEState(mol, make_scf, numerics=numerics)


def excited(field):
    """S1; its transition density sees the fast response of the medium."""
    return GWBSEState(mol, make_scf, 'singlet', bse_tda=True, numerics=numerics,
                      lr_environment=field.transition_environment())


print(f'{"medium":12s}{"scheme":12s}{"absorption":>12s}{"emission":>12s}   (eV)')
for name in ('gas', 'toluene', 'water'):
    field = (NoMedium(mol) if name == 'gas' else
             ContinuumField.from_environment(parse(name).screening(mol)))
    loop = vertical_energies(ground, lambda: excited(field), field,
                             numerics=numerics)
    print(f'{name:12s}{"loop":12s}{loop["absorption"] * HARTREE_TO_EV:12.3f}'
          f'{loop["emission"] * HARTREE_TO_EV:12.3f}')
    if name == 'gas':
        continue
    once = one_shot(ground(), excited(field), field)
    print(f'{"":12s}{"one-shot":12s}'
          f'{once["vertical"]["excitation"] * HARTREE_TO_EV:12.3f}'
          f'{once["emission"] * HARTREE_TO_EV:12.3f}')
