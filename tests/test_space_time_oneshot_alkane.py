"""The one-shot static self-energy on the grid-subspace route at its default
ratio, on a molecule whose particle-hole space the subspace does not span.

All-trans octane (as `test_space_time_subspace_alkane`), cc-pVDZ /
cc-pVDZ-RI, HF, grid G2, numerics.isdf.subspace at its defaults, GWGammaInf
with BSE screening, numerics.qp ('rotated', 'dlin') (at HF f_ov is zero):
- the first IP and EA within 0.05 meV of the Casida route's window problem
  (stored below; the subspace is the only difference, the exponential sums'
  error is below 1e-6 eV);
- and within 0.01 meV of an independent implementation of the same route on
  its own subspace (another draw of points at the same ratio: IP 9.84080,
  EA -3.98952 eV);
- D_lin keeps the electron count to 1e-8.

Run: python tests/test_space_time_oneshot_alkane.py (minutes)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_energy import calc_qp_energy
from tests.test_space_time_subspace_alkane import OCTANE

#: HOMO, LUMO (eV) of the Casida route's window problem, GWGammaInf with BSE
#: screening, ('rotated', 'dlin'), on this geometry, basis and fit
CASIDA = (-9.840834586075426, 3.989462091887931)
#: first IP and EA (eV) of the independent implementation
INDEPENDENT = (9.840805380, -3.989511515)


def test_octane_oneshot_at_the_default_ratio():
    mol = gto.M(atom=OCTANE, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)
    nocc = mol.nelectron // 2
    numerics = Numerics(isdf={'level': 'G2'},
                        qp={'f_ov': 'rotated', 'static_update': 'dlin'})
    out = {}
    homo, lumo = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time',
                                state=[nocc - 1, nocc], numerics=numerics, out=out)
    assert np.abs(np.subtract((homo, lumo), CASIDA)).max() < 5e-5
    assert np.abs(np.subtract((-homo, -lumo), INDEPENDENT)).max() < 1e-5
    assert abs(out['fov_mode']['nelec'] - 2 * nocc) < 1e-8
    assert out['space_time_subspace']['dlin']['cancellation'] <= 3.0


if __name__ == '__main__':
    import pytest
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
