"""Self-consistent GW with k-points, with and without a vertex correction

A chain of hydrogen molecules; `vertex=True` adds the static GWGammaInf vertex.

    python examples/37_periodic_scgw.py
"""
import os
import sys
import warnings

import numpy as np
from pyscf.pbc import gto, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.Periodic.pbc_scgw import scgw_k

warnings.simplefilter('ignore')
cell = gto.M(a=np.diag([5.0, 5.0, 3.2]), atom='H 0 0 0; H 0 0 0.75',
             basis='gth-dzvp', pseudo='gth-pade', verbose=0)
mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3])).density_fit().run()
print(f'{"Hartree-Fock":26s}E = {mf.e_tot:.6f} Ha per cell')
for vertex in (False, True):
    res = scgw_k(mf, vertex=vertex)
    gap = res.band_gap()[0]
    name = 'scGW + GWGammaInf vertex' if vertex else 'scGW'
    print(f'{name:26s}E = {res.energy:.6f} Ha per cell   gap '
          f'{gap * HARTREE_TO_EV:.3f} eV   converged: {res.converged}')
