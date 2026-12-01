"""The grid-subspace route of mode='space-time' at its default ratio against
the Casida route, on a molecule whose particle-hole space the subspace does
not span.

All-trans octane (C-C 1.53, C-H 1.09 Angstrom, tetrahedral, zigzag in xy),
cc-pVDZ / cc-pVDZ-RI, HF, grid G2, numerics.isdf.subspace at its defaults
(20 vectors per orbital before pruning, five imaginary times, double
precision): HOMO and LUMO of GWGammaInf with BSE screening within 0.05 meV of
the Casida route (the exact pole sum on the full Casida problem, stored below
with the vector count it is reached with).

Run: python tests/test_space_time_subspace_alkane.py (minutes)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_energy import calc_qp_energy

#: all-trans octane, Angstrom
OCTANE = ('C 0.000000 0.000000 0.000000; C 1.249230 0.883359 0.000000; '
          'C 2.498461 0.000000 0.000000; C 3.747691 0.883359 0.000000; '
          'C 4.996921 0.000000 0.000000; C 6.246152 0.883359 0.000000; '
          'C 7.495382 0.000000 0.000000; C 8.744613 0.883359 0.000000; '
          'H 0.000000 -0.629321 0.889975; H 0.000000 -0.629321 -0.889975; '
          'H -0.889975 0.629321 0.000000; H 1.249230 1.512680 0.889975; '
          'H 1.249230 1.512680 -0.889975; H 2.498461 -0.629321 0.889975; '
          'H 2.498461 -0.629321 -0.889975; H 3.747691 1.512680 0.889975; '
          'H 3.747691 1.512680 -0.889975; H 4.996921 -0.629321 0.889975; '
          'H 4.996921 -0.629321 -0.889975; H 6.246152 1.512680 0.889975; '
          'H 6.246152 1.512680 -0.889975; H 7.495382 -0.629321 0.889975; '
          'H 7.495382 -0.629321 -0.889975; H 8.744613 1.512680 0.889975; '
          'H 8.744613 1.512680 -0.889975; H 9.634587 0.254038 0.000000')
#: HOMO, LUMO (eV) of the Casida route, GWGammaInf with BSE screening at eta =
#: 1e-6 Ha (the exact pole sum to 1e-7 eV), on this geometry, basis and fit;
#: the route reaches -10.071041969, 4.050900939 with 2654 vectors (13.1 n)
CASIDA = (-10.071059620090885, 4.050866115792348)
#: the bar, eV
BAR = 5e-5


def test_octane_at_the_default_ratio():
    mol = gto.M(atom=OCTANE, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)
    nocc = mol.nelectron // 2
    out = {}
    got = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time',
                         state=[nocc - 1, nocc], numerics=Numerics(isdf={'level': 'G2'}),
                         out=out)
    assert np.abs(np.subtract(got, CASIDA)).max() < BAR
    record = out['space_time_subspace']
    assert record['kept'] < 0.6 * nocc * (len(mf.mo_energy) - nocc)


if __name__ == '__main__':
    test_octane_at_the_default_ratio()
    print('ALL PASSED')
