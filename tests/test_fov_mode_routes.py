"""The window problem (`numerics.qp` f_ov, static_update) on the three routes
of `calc_qp_energy`.

The same reference and the same static update through mode='casida' (exact
poles), 'imagfrequency' and 'space-time' (Sigma_c,pq(mu + i w) continued
element by element by Thiele-Pade, D_lin from each route's own density
blocks) agree within the routes' own quadrature: water cc-pVDZ (cc-pVDZ-RI),
GW@RPA, HOMO and LUMO, f_ov 'rotated' with 'none' and 'dlin' on HF and on PBE
(grid 4), and f_ov 'none' with 'dlin' on HF. (On PBE, f_ov 'none' puts the
window levels eV below the Kohn-Sham levels Sigma_c is sampled around, where
the continuation is meV off the Casida poles.) The imaginary-frequency route
agrees with the Casida route to 5e-5 eV; the space-time route on the G3 ISDF
grid to 1e-3 eV, its fit error. A vertex, a continuation other than the
route's default or a keyword the route does not read is refused by name.

Run: python tests/test_fov_mode_routes.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW import fov_mode
from src.SingleReference.GW.qp_energy import calc_qp_energy
from tests.molecules import WATER_AT_ORIGIN

#: route -> largest |route - casida| (eV) of the HOMO and LUMO
BARS = {'imagfrequency': 5e-5, 'space-time': 1e-3}
CASES = [('hf', 'rotated', 'none'), ('hf', 'rotated', 'dlin'), ('hf', 'none', 'dlin'),
         ('pbe', 'rotated', 'none'), ('pbe', 'rotated', 'dlin')]


def _mol():
    return gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)


@pytest.fixture(scope='module')
def mean_fields():
    hf = scf.RHF(_mol()).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)
    ks = dft.RKS(_mol(), xc='pbe').density_fit(auxbasis='cc-pvdz-ri')
    ks.grids.level = 4
    return {'hf': hf, 'pbe': ks.run(conv_tol=1e-10)}


def frontier(mf, f_ov, update, mode):
    numerics = Numerics(qp={'f_ov': f_ov, 'static_update': update},
                        isdf={'level': 'G3'})
    got = calc_qp_energy(mf, mode=mode, state=[4, 5], numerics=numerics)
    if isinstance(got, dict):
        got = [got[p]['GW'] for p in (4, 5)]
    return np.array(got)


@pytest.mark.parametrize('functional,f_ov,update', CASES)
def test_routes_agree(mean_fields, functional, f_ov, update):
    mf = mean_fields[functional]
    casida = frontier(mf, f_ov, update, 'casida')
    for mode, bar in BARS.items():
        assert np.abs(frontier(mf, f_ov, update, mode) - casida).max() < bar, mode


def _built(*args, **kwargs):
    raise AssertionError('the window problem was built before its refusal')


def test_refusals(mean_fields, monkeypatch):
    hf = mean_fields['hf']
    n = Numerics(qp={'f_ov': 'rotated', 'static_update': 'dlin'},
                 isdf={'level': 'G3'})
    with pytest.raises(NotImplementedError, match='GW@RPA'):
        calc_qp_energy(hf, selfenergy='GWGammaInf', mode='imagfrequency', numerics=n)
    with pytest.raises(NotImplementedError, match='default'):
        calc_qp_energy(hf, mode='space-time', continuation='cd', numerics=n)
    with pytest.raises(TypeError, match='does not read'):
        calc_qp_energy(hf, mode='imagfrequency', w0=0.5, numerics=n)
    with monkeypatch.context() as m:   # refused before the reference is built
        m.setattr(fov_mode, 'Reference', _built)
        with pytest.raises(ValueError, match='density fitting'):
            calc_qp_energy(hf, mode='imagfrequency', df=False, numerics=n)
        with pytest.raises(ValueError, match='tda'):
            calc_qp_energy(hf, mode='space-time', tda=True, numerics=n)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
