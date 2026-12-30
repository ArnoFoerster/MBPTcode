"""One excited state on four quasiparticle schemes and three self-energy routes

The scheme says which elements of the GW self-energy enter, the route how it
reaches real energies. Every combination has an analytic force.

    python examples/27_quasiparticle_schemes.py
"""
import os
import sys
import warnings

import numpy as np
from pyscf import dft, gto

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import (QP_SCHEME_D, QP_SCHEME_LINEARIZED,
                                        Numerics)
from src.gradients.gwbse.surface_factory import potential_energy_surface

warnings.simplefilter('ignore')

mol = gto.M(atom='C 0 0 0; O 0 0 1.208; H 0 0.943 -0.588; H 0 -0.943 -0.588',
            basis='cc-pvdz', verbose=0)


def pbe0(m):
    mf = dft.RKS(m, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    mf.kernel()
    return mf


def s1(qp, **route):
    """(excitation energy in eV, largest force component in Ha/Bohr)."""
    # the density-fitted route has no interpolation grid
    grid = {} if route.get('factorization') == 'df' else {'level': 'G1'}
    surface = potential_energy_surface(
        mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation('singlet'),
        numerics=Numerics(isdf=grid, qp=qp), **route)
    gradient, _, info = surface.total_gradient(mol)
    return info['omega'] * HARTREE_TO_EV, np.abs(gradient).max()


CASES = (
    ('switched (default)', 'pole model', {}, {}),
    ('diagonal', 'pole model', QP_SCHEME_D, {}),
    ('full, 20 eV window', 'pole model', {'offdiagonal': True, 'switch': None}, {}),
    ('linearized', 'imaginary axis', QP_SCHEME_LINEARIZED,
     {'residues': 'linearized'}),
    ('switched', 'Pade, 16 points', {'continued_points': 16}, {}),
    ('switched', 'exact poles', {'exact_poles': True}, {'factorization': 'df'}),
)

print(f'{"scheme":20s}{"self-energy":18s}{"S1 / eV":>9s}{"max |dE/dR|":>13s}')
for scheme, route, qp, options in CASES:
    omega, force = s1(qp, **options)
    print(f'{scheme:20s}{route:18s}{omega:9.3f}{force:13.5f}')
