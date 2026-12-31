"""Band gap, excitons and RPA energy of a crystal with k-points

Diamond. `head=True` adds the term a finite k-mesh misses at zero momentum
transfer. The 2x2x2 mesh is far too coarse to compare with experiment.

    python examples/34_crystal_gw_bse.py
"""
import os
import sys
import warnings

import numpy as np
from pyscf.pbc import dft, gto

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.Periodic.pbc_bse_action import static_interaction
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_isdf_rpa import rpa_ecorr_thc
from src.SingleReference.Periodic.pbc_qp_hamiltonian import \
    quasiparticle_hamiltonian

warnings.simplefilter('ignore')
a = 1.7834                                                  # half of 3.5668 A
cell = gto.M(a=[[0, a, a], [a, 0, a], [a, a, 0]],
             atom=[('C', (0, 0, 0)), ('C', (a / 2, a / 2, a / 2))],
             basis='gth-szv', pseudo='gth-pade', verbose=0)
kpts = cell.make_kpts([2, 2, 2])
mf = dft.KRKS(cell, kpts, xc='pbe').density_fit().run()
nocc = cell.nelectron // 2


def gap(levels):
    levels = np.asarray(levels)
    return (levels[:, nocc:].min() - levels[:, :nocc].max()) * HARTREE_TO_EV


print(f'smallest gap on the mesh, PBE          {gap(mf.mo_energy):8.3f} eV')
levels = {}
for name, options in (('without', dict(exxdiv=None)),
                      ('with', dict(exxdiv='ewald', head=True))):
    h = quasiparticle_hamiltonian(mf, alpha=15, **options)
    levels[name] = np.array([np.diag(matrix).real for matrix in h.matrix])
    print(f'smallest gap, G0W0 {name:7s} the term    {gap(levels[name]):8.3f} eV')

w = static_interaction(mf, alpha=15, head=True)
for spin in ('singlet', 'triplet'):
    bse = KPointBSE.from_points(w, energies=levels['with'], spin=spin)
    matrix = bse.apply(np.eye(bse.dim, dtype=bse.dtype))
    print(f'lowest {spin} excitation, BSE@G0W0  '
          f'{np.linalg.eigvalsh(matrix)[0] * HARTREE_TO_EV:8.3f} eV')

print(f'RPA correlation energy                 '
      f'{rpa_ecorr_thc(cell, mf, alpha=15)[0]:8.5f} Ha per cell')
