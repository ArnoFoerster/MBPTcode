"""The window problem of `calc_qp_energy` (`numerics.qp` f_ov, static_update)
on the Casida route.

The quasiparticle energies are the eigenvalues of F[D] + Sigma_c(w) on a
window of F[D]'s eigenvectors, F the mean field's h + J - K/2 relative to G0,
on the route's own orbitals (f_ov 'none') or on the semicanonical ones
('rotated', static operator f_ov), D updated by the linearized density
('dlin').

Checked on water cc-pVDZ (cc-pVDZ-RI fit, oxygen at the origin), first IP:
- GWGammaInf with BSE screening, ('rotated', 'dlin') on HF and on PBE (grid 4)
  against an independent dense pole-sum implementation of the same one-shot
  scheme, to 1e-6 eV: HF 12.019311036, PBE 12.086666569 eV;
- on HF, f_ov 'none' and 'rotated' agree under 'dlin' (f_ov vanishes there)
  to the SCF tolerance's 1e-5 eV;
- GW on PBE: 'rotated' and 'none' differ under both updates, and the
  static density keeps the electron count to 1e-10 under 'none';
- every combination the window problem does not run is refused by name.

Run: python tests/test_fov_mode_casida.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW import fov_mode
from src.SingleReference.GW.qp_energy import calc_qp_energy
from tests.molecules import WATER_AT_ORIGIN

#: functional -> first IP (eV) of ('rotated', 'dlin'), the dense reference
REFERENCE = {'hf': 12.019311036, 'pbe': 12.086666569}


def _mol():
    return gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)


@pytest.fixture(scope='module')
def hf():
    return scf.RHF(_mol()).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)


@pytest.fixture(scope='module')
def pbe():
    ks = dft.RKS(_mol(), xc='pbe').density_fit(auxbasis='cc-pvdz-ri')
    ks.grids.level = 4
    return ks.run(conv_tol=1e-10)


def ip(mf, f_ov, update, selfenergy='GWGammaInf', polarizability='BSE', out=None):
    numerics = Numerics(qp={'f_ov': f_ov, 'static_update': update})
    return -calc_qp_energy(mf, selfenergy=selfenergy, polarizability=polarizability,
                           numerics=numerics, out=out)


@pytest.mark.parametrize('functional', sorted(REFERENCE))
def test_one_shot_against_the_dense_reference(hf, pbe, functional):
    mf = hf if functional == 'hf' else pbe
    assert abs(ip(mf, 'rotated', 'dlin') - REFERENCE[functional]) < 1e-6


def test_hartree_fock_needs_no_rotation(hf):
    assert abs(ip(hf, 'rotated', 'dlin') - ip(hf, 'none', 'dlin')) < 1e-5


def test_kohn_sham_start(pbe):
    got = {}
    for f_ov in ('none', 'rotated'):
        for update in ('none', 'dlin'):
            out = {}
            got[f_ov, update] = ip(pbe, f_ov, update, 'GW', 'RPA', out=out)
            if (f_ov, update) == ('none', 'none'):
                # both 'none' is the plain route; no window record
                assert 'fov_mode' not in out
            elif f_ov == 'none' and update == 'dlin':
                assert abs(out['fov_mode']['nelec'] - 10.0) < 1e-10
    for update in ('none', 'dlin'):
        assert abs(got['rotated', update] - got['none', update]) > 1e-3


def _built(*args, **kwargs):
    raise AssertionError('the window problem was built before its refusal')


def test_refusals(hf, pbe, monkeypatch):
    n = Numerics(qp={'f_ov': 'rotated', 'static_update': 'dlin'})
    with monkeypatch.context() as m:   # each refusal comes before the reference is built
        m.setattr(fov_mode, 'Reference', _built)
        with pytest.raises(NotImplementedError, match='more than one pole sum'):
            calc_qp_energy(hf, selfenergy='PSD1', numerics=n)
    with pytest.raises(ValueError, match='eta = 0'):
        calc_qp_energy(hf, eta=1e-3, numerics=n)
    with pytest.raises(NotImplementedError, match='one-shot'):
        calc_qp_energy(hf, self_consistency='evGW', numerics=n)
    with pytest.raises(NotImplementedError, match='one self-energy'):
        calc_qp_energy(hf, selfenergy=['GW', 'GWGammaInf'], numerics=n)
    with pytest.raises(ValueError, match='outside the window'):
        calc_qp_energy(hf, state=0, numerics=n)
    uhf = scf.UHF(_mol()).density_fit(auxbasis='cc-pvdz-ri').run()
    with pytest.raises(NotImplementedError, match='restricted'):
        calc_qp_energy(uhf, numerics=n)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
