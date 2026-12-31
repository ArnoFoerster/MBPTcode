"""Infrared and vibrational circular dichroism (VCD) spectra

Hydrogen peroxide and its mirror image: the frequencies and the dipole
strengths D agree, the rotational strengths R change their sign.

    python examples/31_vibrational_circular_dichroism.py
"""
import os
import sys

from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_CM
from src.Base.numerics.numerics import Numerics
from src.gradients.mean_field_surface import MeanFieldSurface
from src.properties.optimize import relax
from src.properties.vcd import (TensorResponse, infrared_intensities,
                                vibrational_bands)
from src.properties.vibronic import normal_modes

numerics = Numerics()
ATOMS = (('O', 0.00, 0.72, -0.05), ('O', 0.00, -0.72, -0.05),
         ('H', 0.79, 0.89, 0.44), ('H', -0.79, -0.89, 0.44))


def hartree_fock(m):
    mf = scf.RHF(m)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    return mf


for name, mirror in (('one hand', 1.0), ('its mirror image', -1.0)):
    mol = gto.M(atom=[(s, (mirror * x, y, z)) for s, x, y, z in ATOMS],
                basis='6-31g*', verbose=0)
    # the bands belong to a minimum: relax first
    mol, info = relax(MeanFieldSurface(mol, hartree_fock, numerics=numerics),
                      mol, engine='cartesian', verbose=False)
    mf = hartree_fock(mol)
    omega, modes, masses, _ = normal_modes(mf)
    tensors = TensorResponse(mf, numerics)
    bands = vibrational_bands(tensors.at, omega, modes, masses)
    infrared = infrared_intensities(tensors.at().polar, modes, masses)

    print(f'\n{name}')
    print(f'{"cm^-1":>10s}{"IR, km/mol":>12s}{"D":>10s}{"R":>10s}')
    for w, a, d, r in zip(bands.omega, infrared, bands.dipole_strength,
                          bands.rotational_strength):
        print(f'{w * HARTREE_TO_CM:10.1f}{a:12.2f}{d:10.2f}{r:10.2f}')
print('\nD in 1e-40 esu^2 cm^2, R in 1e-44 esu^2 cm^2')
