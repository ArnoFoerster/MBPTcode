"""An excited-state minimum in a solvent, and a walk resumed from a file

S1 of formaldehyde is relaxed in toluene with the one-shot scheme;
`one_shot=False` takes the self-consistent loop.

    python examples/29_solvated_excited_state_minimum.py
"""
import os
import pickle
import sys
import tempfile
import warnings

import numpy as np
from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.environments.medium import parse
from src.environments.reaction_field import ContinuumField
from src.gradients.gwbse.state_model import GWBSEState
from src.gradients.solvated_surface import SolvatedSurface
from src.properties.optimize import optimize

warnings.simplefilter('ignore')

mol = gto.M(atom='C 0 0 0; O 0 0 1.208; H 0 0.943 -0.588; H 0 -0.943 -0.588',
            basis='cc-pvdz', verbose=0)
numerics = Numerics(isdf={'level': 'G1'}, walk={'max_cycle': 30})
toluene = parse('toluene')
CO = (0, 1)


def make_scf(m):
    mf = scf.RHF(m).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    return mf


def make_field(m):
    return ContinuumField.from_environment(toluene.screening(m))


def make_ground(m, field):
    return GWBSEState(m, make_scf, numerics=numerics)


def new_surface():
    """The choices frozen at the first geometry are carried to every later one."""
    first = []

    def make_state(m, field):
        environment = field.transition_environment()
        if not first:
            first.append(GWBSEState(m, make_scf, 'singlet', bse_tda=True,
                                    numerics=numerics,
                                    lr_environment=environment))
            return first[0]
        return first[0].at(m, make_scf, environment)

    return SolvatedSurface(mol, make_field, make_state, label='S1, toluene',
                           make_ground=make_ground, one_shot=True,
                           numerics=numerics)


def bond(m):
    r = m.atom_coords(unit='Angstrom')
    return np.linalg.norm(r[CO[0]] - r[CO[1]])


with tempfile.TemporaryDirectory() as directory:
    steps = []

    def keep(state):
        steps.append(os.path.join(directory, f'step_{len(steps)}.pkl'))
        with open(steps[-1], 'wb') as f:
            pickle.dump(state, f)

    relaxed, info = optimize(new_surface(), mol, verbose=False, checkpoint=keep)
    energies = [entry['e'] for entry in info['history']]
    print(f'converged: {info["converged"]} after {info["cycles"]} cycles')
    print(f'C=O bond: {bond(mol):.4f} -> {bond(relaxed):.4f} Angstrom')
    print(f'energy: {(energies[-1] - energies[0]) * HARTREE_TO_EV:.4f} eV '
          'from the first to the last geometry')

    with open(steps[2], 'rb') as f:
        state = pickle.load(f)
    again, info_2 = optimize(new_surface(), mol, verbose=False, resume=state)
    print(f'resumed after step 2: converged {info_2["converged"]}, C=O bond '
          f'{bond(again):.4f} Angstrom, energy differs by '
          f'{abs(info_2["history"][-1]["e"] - energies[-1]):.0e} Ha')
