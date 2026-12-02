"""The window problem of numerics.qp (f_ov, static_update) on the grid-subspace
route of mode='space-time': the amplitudes in row form on the vectors'
coefficients and the linearized density by exponential sums.

Checked on water cc-pVDZ (cc-pVDZ-RI fit, oxygen at the origin, HF), grid G2,
every grid point (`numerics.isdf.subspace.ratio=None`, the complete span):
- ('rotated', 'dlin') for GWGammaInf with BSE and RPA screening and GW@BSE,
  and ('rotated', 'none'), equal the Casida route's window problem to 1e-7 eV
  (the exponential sums' fit error, 8e-7 relative, is the only difference);
  the first IP of GWGammaInf/BSE is the independent dense value 12.019311 eV;
- the row-form amplitudes on a window equal the Casida amplitudes of the
  expanded X, Y projected on it, and the density by exponential sums equals
  the explicit pole sum (`casida_density_blocks`) of the same amplitudes;
- what the route does not build is refused by name.

Run: python tests/test_space_time_oneshot.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import LAPLACE_CANCEL_MAX
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.density_matrix import casida_density_blocks
from src.SingleReference.GW.qp_energy import calc_qp_energy, subspace_spectrum_setup
from src.SingleReference.GW.space_time_vertex import (LaplaceDensity, VertexFactors,
                                                      window_amplitudes)
from src.SingleReference.LinearResponse.space_time_subspace import expand
from tests.molecules import WATER_AT_ORIGIN

#: (selfenergy, polarizability) of the grid-subspace route
PAIRS = (('GWGammaInf', 'BSE'), ('GWGammaInf', 'RPA'), ('GW@BSE', 'BSE'))
NOCC = 5
STATES = [NOCC - 2, NOCC - 1, NOCC]
GRID = {'level': 'G2', 'subspace': {'ratio': None}}
#: the first IP of GWGammaInf with BSE screening, ('rotated', 'dlin'), water
#: HF, from the dense Casida problem outside this code, eV
DENSE_IP = 12.019311028


@pytest.fixture(scope='module')
def mf():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)
    return scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)


def window(mf, selfenergy, polarizability, mode, f_ov, update):
    qp = {'f_ov': f_ov, 'static_update': update}
    numerics = Numerics(isdf=GRID, qp=qp) if mode == 'space-time' else Numerics(qp=qp)
    out = {}
    got = calc_qp_energy(mf, selfenergy, polarizability, mode=mode, state=STATES,
                         numerics=numerics, out=out)
    if mode == 'casida':
        got = [got[p][selfenergy] for p in STATES]
    return np.array(got), out


@pytest.mark.parametrize('selfenergy,polarizability', PAIRS)
def test_complete_span_is_the_casida_route(mf, selfenergy, polarizability):
    got, out = window(mf, selfenergy, polarizability, 'space-time', 'rotated', 'dlin')
    want, _ = window(mf, selfenergy, polarizability, 'casida', 'rotated', 'dlin')
    assert np.abs(got - want).max() < 1e-7
    assert out['space_time_route'] == 'subspace'
    record = out['space_time_subspace']
    assert record['dim'] == record['roots'] == NOCC * 19
    dlin = record['dlin']
    assert dlin['nodes'] == 12 and dlin['fit_error'] < 1e-6
    assert dlin['cancellation'] <= LAPLACE_CANCEL_MAX and dlin['resumed_at_block'] == 0
    assert abs(out['fov_mode']['nelec'] - 2 * NOCC) < 1e-6
    if (selfenergy, polarizability) == ('GWGammaInf', 'BSE'):
        assert abs(-got[1] - DENSE_IP) < 1e-6


def test_singles_only_is_the_casida_route(mf):
    got, out = window(mf, 'GWGammaInf', 'BSE', 'space-time', 'rotated', 'none')
    want, _ = window(mf, 'GWGammaInf', 'BSE', 'casida', 'rotated', 'none')
    assert np.abs(got - want).max() < 1e-8
    assert 'dlin' not in out['space_time_subspace']


@pytest.fixture(scope='module')
def solution(mf):
    numerics = Numerics(isdf=GRID, layout={'tile_gb': 1e-4})
    setup, spectrum, info = subspace_spectrum_setup(mf, mf.mol, 'GWGammaInf', 'BSE',
                                                    numerics)
    xo, xv = spectrum.vectors.xo, spectrum.vectors.xv
    X, Y = expand(xo, xv, spectrum.xi), expand(xo, xv, spectrum.eta)
    se = setup['se_solver']
    chi_a = se.get_chi_a(NOCC, X, Y)
    chi_b = se.get_chi_b_vertex(NOCC, X, Y, eri_w=setup['w_aux'])
    factors = VertexFactors(setup['df_coeff'], setup['w_aux'], NOCC, spectrum, numerics)
    return setup, spectrum, factors, chi_a, chi_b


def test_row_form_amplitudes_are_the_expanded_ones(solution):
    setup, spectrum, factors, chi_a, chi_b = solution
    U, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((chi_a.shape[1], 4)))
    got_a, got_b = window_amplitudes(factors, U, True)
    want_a, want_b = chi_a @ U, chi_b @ U
    assert np.abs(got_a - want_a).max() < 1e-11 * np.abs(want_a).max()
    assert np.abs(got_b - want_b).max() < 1e-11 * np.abs(want_b).max()
    assert window_amplitudes(factors, U, False)[1] is None


@pytest.mark.parametrize('vertex', (True, False))
def test_laplace_density_is_the_pole_sum(solution, vertex):
    setup, spectrum, factors, chi_a, chi_b = solution
    eps = np.asarray(setup['eps'], float)
    left = chi_a - 0.5 * chi_b if vertex else chi_a
    oo, ov, vv = casida_density_blocks(eps, NOCC, spectrum.omega, chi_a, left)
    density = LaplaceDensity(factors, eps, vertex)
    dD = density.density()
    assert density.record['row_blocks'] > 1            # the blocks are summed
    scale = max(np.abs(oo).max(), np.abs(ov).max(), np.abs(vv).max())
    for got, want in ((dD[:NOCC, :NOCC], oo), (dD[:NOCC, NOCC:], ov),
                      (dD[NOCC:, NOCC:], vv)):
        assert np.abs(got - want).max() < 1e-6 * scale


@pytest.mark.parametrize('qp,kwargs,error,match', [
    ({'static_update': 'dyson'}, {}, NotImplementedError, 'dyson'),
    ({'f_ov': 'rotated'}, {'dlin_checkpoint': 'ck'}, ValueError, 'dlin_checkpoint'),
    ({'static_update': 'dlin'}, {'grid_accuracy': 'G2'}, TypeError, 'grid_accuracy'),
    ({'static_update': 'dlin'}, {'return_z': True}, NotImplementedError, 'return_z'),
    ({'static_update': 'dlin'}, {'tda': True}, NotImplementedError, 'tda'),
])
def test_refusals(mf, qp, kwargs, error, match):
    numerics = Numerics(isdf=GRID, qp=qp)
    with pytest.raises(error, match=match):
        calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time', numerics=numerics,
                       **kwargs)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
