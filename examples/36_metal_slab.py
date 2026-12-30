"""Levels of a metal slab, with the screening of long waves

A square layer of hydrogen atoms. Without `head=True` no level of a metal slab
is usable. The 4x4 mesh is a demonstration: some levels are still uncertain by
more than 10 eV, as the last column shows.

    python examples/36_metal_slab.py
"""
import os
import sys
import warnings

import numpy as np
from pyscf.pbc import dft, gto
from pyscf.pbc.scf.addons import smearing_

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.Periodic.pbc_quasiparticle_mu import \
    quasiparticle_levels
from src.SingleReference.Periodic.pbc_slab_limit import make_coulG_slab

warnings.simplefilter('ignore')
MESH = [4, 4, 1]
cell = gto.M(a=np.diag([3.5, 3.5, 16.0]), atom='H 0 0 0', unit='B',
             basis='gth-szv', pseudo='gth-pade', dimension=2, spin=None,
             verbose=0)
mf = dft.KRKS(cell, cell.make_kpts(MESH), xc='lda,vwn').density_fit()
mf = smearing_(mf, sigma=0.02, method='fermi').run()

kernel = make_coulG_slab(cell, MESH)       # belongs to this cell and this mesh
band = {k: [0] for k in (0, 1, 2, 5)}
without, got = (quasiparticle_levels(mf, band, coulG_fn=kernel, head=head,
                                     alpha=12, ke_cutoff=30)
                for head in (False, True))
print('energies relative to the Fermi level / eV')
print(f'{"k-point":>8s}{"LDA":>9s}{"head=False":>12s}{"head=True":>11s}'
      f'{"uncertain by":>14s}')
for i, (k, n) in enumerate(got.levels):
    before = mf.mo_energy[k][n] - got.mu_mean_field
    row = np.array([before, without.energies[i], got.energies[i],
                    got.continuation[i]]) * HARTREE_TO_EV
    print(f'{k:8d}{row[0]:9.3f}{row[1]:12.3f}{row[2]:11.3f}{row[3]:14.3f}')
print(f'Drude weight of a long wave {got.screening.drude:.3f}, of the levels at '
      f'the Fermi surface of this mesh {got.screening.drude_levels:.3f}')
print('flags raised:', sorted({f['flag'] for f in got.numerical_flags}))
