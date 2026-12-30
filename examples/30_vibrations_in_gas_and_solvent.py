"""Harmonic frequencies: analytic, numerical, of an excited state, in a solvent

The triplet is not relaxed here; a negative number is an imaginary frequency.

    python examples/30_vibrations_in_gas_and_solvent.py
"""
import os
import sys
import warnings

from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import HARTREE_TO_CM
from src.Base.numerics.numerics import Numerics
from src.environments.medium import parse
from src.environments.reaction_field import ContinuumField
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.solvated_surface import SolvatedSurface
from src.gradients.state_models import HFState
from src.properties.hessian import solvent_hessians, surface_hessian
from src.properties.vibronic import normal_modes

warnings.simplefilter('ignore')
mol = gto.M(atom='O 0 0 0.1138; H 0 0.7533 -0.4552; H 0 -0.7533 -0.4552',
            basis='cc-pvdz', verbose=0)
numerics = Numerics(isdf={'level': 'G1'})


def hartree_fock(m):
    mf = scf.RHF(m).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel()
    return mf


def unsolved(m):
    """The mean field before its SCF, which the solvent model runs itself."""
    mf = scf.RHF(m)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    return mf


def show(name, hessian):
    omega = normal_modes(None, mol, hess=hessian)[0]
    print(f'{name:36s}' + ''.join(f'{w * HARTREE_TO_CM:10.1f}' for w in omega))


print('water, cc-pVDZ, cm^-1')
ground = potential_energy_surface(mol, hartree_fock, numerics=numerics,
                                  ground_state=GroundState('rpa', 'hf'))
show('dRPA, analytic', surface_hessian(ground, mol, route='analytic'))
show('dRPA, central differences', surface_hessian(ground, mol))

triplet = potential_energy_surface(
    mol, hartree_fock, numerics=numerics, ground_state=GroundState('rpa', 'hf'),
    excitation=Excitation('triplet', kernel='bse-tda'))
show('T1 at the same geometry, analytic',
     surface_hessian(triplet, mol, route='analytic'))


def solvated():
    return SolvatedSurface(
        mol, lambda m: ContinuumField.from_environment(parse('water').screening(m)),
        lambda m, field: HFState(m, unsolved), label='Hartree-Fock in water',
        numerics=numerics)


gas = unsolved(mol)
gas.kernel()
show('Hartree-Fock, gas', gas.Hessian().kernel())
both = solvent_hessians(solvated, mol, route='analytic')
show('Hartree-Fock, water, all follows', both['equilibrium'][0])
show('Hartree-Fock, water, slow part held', both['fast'][0])
