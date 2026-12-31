"""Quasiparticle levels and the quasiparticle Hamiltonian of a metal

Aluminium, with levels relative to the Fermi level of the quasiparticles. The
mesh and the basis are not converged.

    python examples/35_metal_quasiparticles.py
"""
import os
import sys
import warnings

import numpy as np
from pyscf.pbc import dft, gto
from pyscf.pbc.scf.addons import smearing_

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.Periodic.pbc_isdf_rpa import rpa_ecorr_thc
from src.SingleReference.Periodic.pbc_qp_hamiltonian import \
    quasiparticle_hamiltonian
from src.SingleReference.Periodic.pbc_quasiparticle_mu import \
    quasiparticle_levels

warnings.simplefilter('ignore')
cell = gto.M(a=2.025 * (np.ones((3, 3)) - np.eye(3)), atom='Al 0 0 0',
             basis='gth-szv', pseudo='gth-pbe', verbose=0)
mf = dft.KRKS(cell, cell.make_kpts([3, 3, 3]), xc='pbe').density_fit()
mf = smearing_(mf, sigma=0.02, method='fermi').run()

got = quasiparticle_levels(mf, {0: [0, 1]}, alpha=12)
print('levels at the first k-point, relative to the Fermi level:')
for (k, n), e, z in zip(got.levels, got.energies, got.weights):
    before = (mf.mo_energy[k][n] - got.mu_mean_field) * HARTREE_TO_EV
    print(f'  band {n}: PBE {before:8.3f} eV   G0W0 {e * HARTREE_TO_EV:8.3f} eV'
          f'   pole strength {z:.3f}')
print(f'Fermi level of the quasiparticles moved by '
      f'{got.shift * HARTREE_TO_EV:.3f} eV, known to '
      f'{got.spread * HARTREE_TO_EV:.3f} eV')

h = quasiparticle_hamiltonian(mf, alpha=12)
print('eigenvalues of the quasiparticle Hamiltonian there / eV:',
      np.round(np.linalg.eigvalsh(h.matrix[0]) * HARTREE_TO_EV, 3))
print(f'RPA part of the grand potential at this temperature: '
      f'{rpa_ecorr_thc(cell, mf, alpha=12, route="time")[0]:.5f} Ha per cell')
print('flags raised:', sorted({f['flag'] for f in
                               got.numerical_flags + h.numerical_flags}))
