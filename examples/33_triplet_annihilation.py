"""Triplet-triplet annihilation: the coupling and the rate

Two stacked ethylene molecules on BSE@GW diabatic states. The vibrational data
of the rate are placeholders.

    python examples/33_triplet_annihilation.py
"""
import os
import sys
import warnings

from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_CM, HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.fragments.localization import FragmentOrbitals
from src.fragments.partition import FragmentPartition
from src.fragments.tta_coupling import tta_coupling
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.fragment_bse import BSEOperator
from src.photophysics.transfer_rates import (TTA_SPIN_WEIGHTS, Transition,
                                             transfer_rate)

warnings.simplefilter('ignore')
ETHYLENE = (('C', 0, 0, 0.667), ('C', 0, 0, -0.667),
            ('H', 0, 0.923, 1.238), ('H', 0, -0.923, 1.238),
            ('H', 0, 0.923, -1.238), ('H', 0, -0.923, -1.238))
atoms = [(s, (x, y, z)) for s, x, y, z in ETHYLENE]
atoms += [(s, (x + 5.0, y, z + 0.8)) for s, x, y, z in ETHYLENE]
mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
numerics = Numerics(isdf={'level': 'G1'})
FRAGMENTS = [list(range(6)), list(range(6, 12))]


def hartree_fock(m):
    mf = scf.RHF(m).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-9
    mf.kernel()
    return mf


partitions, orbitals = {}, None
for spin in ('singlet', 'triplet'):
    chain = ExcitedStateChain(mol, hartree_fock, spin=spin, bse_tda=True,
                              numerics=numerics)
    operator = BSEOperator.from_chain(chain)[0]
    if orbitals is None:
        mf = chain.mf0
        orbitals = FragmentOrbitals.from_mf(mf, FRAGMENTS)
    # no singlet close to the energies of interest may be left out
    partitions[spin] = FragmentPartition.build(
        operator, orbitals,
        sites={0: 3, 1: 3} if spin == 'singlet' else {0: 1, 1: 1},
        ct={(0, 1): 2, (1, 0): 2} if spin == 'singlet' else None)

found = tta_coupling(partitions['singlet'], partitions['triplet'], mf,
                     'cc-pvdz-jkfit')
of_a = {label: c for label, c in found.items() if label.startswith('site 0')}
for label, c in of_a.items():
    print(f'{label}: E(S1) = {c.e_s1 * HARTREE_TO_EV:.3f} eV, '
          f'E(T1) + E(T1) = {c.e_tt * HARTREE_TO_EV:.3f} eV')
    print(f'    coupling: direct {c.v_direct * HARTREE_TO_CM:.2f}, through charge '
          f'transfer {c.mediated * HARTREE_TO_CM:.2f}, total '
          f'{c.v_eff * HARTREE_TO_CM:.2f} cm^-1')

coupling = max((c.v_eff for c in of_a.values()), key=abs)
# placeholder vibrational data: one stretch of 1400 cm^-1 on each molecule
stretch = [1400.0 / HARTREE_TO_CM]
up = Transition('A', 'T1', 'S1', 1.2 / HARTREE_TO_EV, [0.8], stretch)
down = Transition('B', 'T1', 'S0', -1.4 / HARTREE_TO_EV, [1.0], stretch)
rate = transfer_rate(coupling, (up, down), 300.0,
                     lambda_env=0.1 / HARTREE_TO_EV,
                     spin_weight=TTA_SPIN_WEIGHTS['singlet'])
print(f'rate from an encounter pair at 300 K: {rate["k"]:.2e} s^-1 '
      f'({-rate["delta_e"] * HARTREE_TO_EV:.2f} eV released)')
