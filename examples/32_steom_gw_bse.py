"""Excited states and forces with STEOM-GW-BSE

Water with every RPA mode and with a subset that scales to larger molecules,
the force against a finite difference, and an open-shell molecule.

    python examples/32_steom_gw_bse.py
"""
import os
import sys
import warnings

import numpy as np
from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.geometry.geometry import displaced
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.steom_adjoint import STEOMSurface
from src.gradients.gwbse.steom_projected_adjoint import (STEOMProjectedSurface,
                                                         steom_numerics)
from src.SingleReference.GW.steom_unrestricted import steom_unrestricted
from src.SingleReference.GW.steom_window import SmoothWindow

warnings.simplefilter('ignore')
mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)


def hartree_fock(m):
    mf = scf.RHF(m)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    return mf.run()


print('water, cc-pVDZ, excitation energies in eV')
print(f'{"":10s}{"all modes":>12s}{"grid subspace":>15s}')
for spin in ('singlet', 'triplet'):
    full = STEOMSurface(mol, spin, 0, scf=hartree_fock)
    omega_full = full.excitation(mol)
    surface = STEOMProjectedSurface(
        mol, spin, 0, scf=hartree_fock,
        numerics=steom_numerics(isdf={'level': 'G2'}, bse={'nroots': 3}))
    omega = surface.excitation(mol)
    print(f'{spin:10s}{omega_full * HARTREE_TO_EV:12.4f}'
          f'{omega * HARTREE_TO_EV:15.4f}')

# the force of the total energy (here of the triplet), and a check of one element
gradient, energy, info = surface.total_gradient(mol)
step = np.zeros((3, 3))
step[0, 2] = 2e-3                                              # Bohr
numerical = (surface.total_energy(displaced(mol, step))
             - surface.total_energy(displaced(mol, -step))) / (2 * step[0, 2])
print(f'\ndE/dz of oxygen: analytic {gradient[0, 2]:.6f}, '
      f'finite difference {numerical:.6f} Ha/Bohr')

radical = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='cc-pvdz', spin=1, verbose=0)
mf = scf.UHF(radical).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-11)
roots, _ = steom_unrestricted(mf, radical, SmoothWindow(),
                              numerics=Numerics(bse={'nroots': 3}))
print('\nOH radical, spin-conserving, eV:',
      np.round(roots.energies * HARTREE_TO_EV, 3))
