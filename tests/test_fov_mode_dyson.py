"""The static update 'dyson' of the window problem: D1 = -G1(beta^-), G1 the
Dyson G of the reference's F and Sigma_c solved once on the fermionic IR grid.

Checked on water cc-pVDZ (cc-pVDZ-RI, oxygen at the origin), HF:
- D1 of GWGammaInf (BSE screening, Casida route) on the IR grid against
  I/2 + (1/pi) int_0^inf Re G1(mu + i w) dw on 800 Gauss-Legendre points of
  the same Sigma_c pole sum, to 1e-7;
- G1's electron count, recorded, is not 10 (a one-shot G does not conserve
  it) but within 1e-2 of it;
- the Casida, imaginary-frequency and space-time (G3) routes agree for GW@RPA,
  HOMO and LUMO, f_ov 'none' and 'rotated' on HF and 'rotated' on PBE, to
  5e-5 and 1e-3 eV.

Run: python tests/test_fov_mode_dyson.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.grids import gauss_legendre_grid
from src.SingleReference.GW import fov_mode
from src.SingleReference.GW.qp_energy import calc_qp_energy
from tests.molecules import WATER_AT_ORIGIN

BARS = {'imagfrequency': 5e-5, 'space-time': 1e-3}


def _mol():
    return gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)


@pytest.fixture(scope='module')
def mean_fields():
    hf = scf.RHF(_mol()).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)
    ks = dft.RKS(_mol(), xc='pbe').density_fit(auxbasis='cc-pvdz-ri')
    ks.grids.level = 4
    return {'hf': hf, 'pbe': ks.run(conv_tol=1e-10)}


def test_ir_density_is_the_imaginary_axis_integral(mean_fields):
    hf = mean_fields['hf']
    ref = fov_mode.Reference(hf, hf.mol, 'none')
    sigma = fov_mode.CasidaWindowSigma(ref.view, hf.mol, ref.nocc, 'GWGammaInf', 'BSE',
                                       True, False)
    D1, nelec = fov_mode.dyson_density(ref, sigma)
    points, weights = gauss_legendre_grid(800, 0.3)
    sig, mu = sigma.imaginary_axis(points)
    F = np.diag(ref.e) + ref.s0
    n = len(ref.e)
    Dq = 0.5 * np.eye(n)
    for k, w in enumerate(points):
        Dq += weights[k] * np.linalg.inv((1j * w + mu) * np.eye(n) - F - sig[k]).real / np.pi
    assert np.abs(D1 - 0.5 * (Dq + Dq.T)).max() < 1e-7
    assert 1e-6 < abs(nelec - 10.0) < 1e-2


@pytest.mark.parametrize('functional,f_ov', [('hf', 'none'), ('hf', 'rotated'),
                                             ('pbe', 'rotated')])
def test_routes_agree(mean_fields, functional, f_ov):
    mf = mean_fields[functional]
    numerics = Numerics(qp={'f_ov': f_ov, 'static_update': 'dyson'}, isdf={'level': 'G3'})
    got = {}
    for mode in ('casida', *BARS):
        e = calc_qp_energy(mf, mode=mode, state=[4, 5], numerics=numerics)
        got[mode] = np.array([e[p]['GW'] for p in (4, 5)] if isinstance(e, dict) else e)
    for mode, bar in BARS.items():
        assert np.abs(got[mode] - got['casida']).max() < bar, mode


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
