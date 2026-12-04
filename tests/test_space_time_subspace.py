"""The grid-subspace route of `calc_qp_energy(mode='space-time')`: the Casida
problem in the span of space-time vectors drawn from the ISDF grid, and the
Casida route's self-energy on its spectrum.

Checked on water cc-pVDZ (cc-pVDZ-RI fit, oxygen at the origin, HF), grid G2,
every grid point (`numerics.isdf.subspace.ratio=None`), HOMO and LUMO:
- for GWGammaInf with RPA and with BSE screening and GW@BSE, the energies
  equal the exact pole sum of the dense Casida amplitudes to 1e-9 eV, and the
  Casida route itself at eta = 1e-6 Ha to 1e-6 eV: the vectors span the
  particle-hole space, and the subspace is the only difference; plain GW with
  BSE screening (whose GW keeps RPA screening) is refused, naming GW@BSE;
- the record names the route and the screening, and return_z gives the
  weight of the pole sum; GW with RPA screening stays on the chi0(i.tau)
  route;
- the subspace blocks equal u^T A u and u^T B u of the dense Casida blocks;
- single precision of the dressed tensor moves the BSE energies by less than
  1e-4 eV;
- the subsection of IsdfNumerics: its defaults leave the identity as it was,
  it round-trips a record, and a bad value is refused;
- what the route does not build is refused by name.

Run: python tests/test_space_time_subspace.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.factorization.subspace_points import subspace_vectors
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import IsdfSubspaceNumerics, Numerics
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.GW.qp_energy import (calc_qp_energy, casida_amplitudes,
                                              space_time_route)
from src.SingleReference.GW.qp_solve import static_exchange_mean_field_matrix
from src.SingleReference.GW.self_energy import diagonal_poles, get_method_info
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.SingleReference.LinearResponse.space_time_subspace import (
    subspace_casida_matrices)
from src.Solvers.qp_equation import solve_qp_equation_poles
from tests.molecules import WATER_AT_ORIGIN

#: (selfenergy, polarizability) of the route
PAIRS = (('GWGammaInf', 'RPA'), ('GWGammaInf', 'BSE'), ('GW@BSE', 'BSE'))
NOCC = 5
STATES = [NOCC - 1, NOCC]
COMPLETE = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': None}})


@pytest.fixture(scope='module')
def mf():
    mol = gto.M(atom=WATER_AT_ORIGIN, basis='cc-pvdz', verbose=0)
    return scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-10)


def dense_pole_sum(mf, selfenergy, polarizability):
    """HOMO and LUMO (eV) of the exact pole sum on the dense Casida amplitudes.
    It shares `diagonal_poles` and the root finder with the route, so it
    isolates the subspace; the independent check is the comparison with the
    Casida route itself."""
    e, omega, chi_a, chi_b, _, _ = casida_amplitudes(mf, mf.mol, NOCC, selfenergy,
                                                     polarizability, True, False)
    xc = np.diag(static_exchange_mean_field_matrix(mf, mf.mol))
    mode = get_method_info(selfenergy)['vertex_mode']
    out = []
    for p in STATES:
        num, pol = diagonal_poles(mode, e, NOCC, chi_a[:, :, p],
                                  None if chi_b is None else chi_b[:, :, p], omega)
        out.append(solve_qp_equation_poles(num, pol, e[p] + xc[p])[0] * HARTREE_TO_EV)
    return np.array(out)


@pytest.mark.parametrize('selfenergy,polarizability', PAIRS)
def test_complete_span_is_the_casida_route(mf, selfenergy, polarizability):
    out = {}
    got = np.array(calc_qp_energy(mf, selfenergy, polarizability, mode='space-time',
                                  state=STATES, numerics=COMPLETE, out=out))
    assert np.abs(got - dense_pole_sum(mf, selfenergy, polarizability)).max() < 1e-9
    route = calc_qp_energy(mf, selfenergy, polarizability, mode='casida',
                           state=STATES, eta=1e-6)
    assert np.abs(got - [route[p][selfenergy] for p in STATES]).max() < 1e-6
    record = out['space_time_subspace']
    assert out['space_time_route'] == 'subspace'
    assert record['dim'] == record['roots'] == NOCC * 19
    assert record['screening'] == polarizability
    assert set(record['z']) == set(STATES)


def test_plain_gw_with_bse_screening_is_refused(mf):
    assert space_time_route('GW', 'BSE') == 'chi0'
    with pytest.raises(ValueError, match="GW@BSE"):
        calc_qp_energy(mf, 'GW', 'BSE', mode='space-time', numerics=COMPLETE)


def test_the_weight_of_the_pole_sum(mf):
    out = {}
    e, z = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time',
                          numerics=COMPLETE, return_z=True, out=out)
    again = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time',
                           numerics=COMPLETE)
    assert abs(e - again) < 1e-9
    assert 0.0 < z < 1.0
    assert abs(z - out['space_time_subspace']['z'][NOCC - 1]) < 1e-12


def test_gw_with_rpa_screening_stays_on_the_chi0_route(mf):
    assert space_time_route('GW', 'RPA') == 'chi0'
    assert space_time_route(['GWGammaInf'], 'BSE') == 'chi0'
    out = {}
    calc_qp_energy(mf, 'GW', 'RPA', mode='space-time', numerics=COMPLETE, out=out)
    assert out['space_time_route'] == 'chi0'


@pytest.mark.parametrize('screened', (False, True))
def test_blocks_are_the_projected_dense_blocks(mf, screened):
    mol, eps = mf.mol, mf.mo_energy
    coeff = get_density_fitting_coefficients(mol, mf)
    solver = LinearResponseSolver(eps, coeff_df=coeff)
    w_aux = solver.static_screening_aux(NOCC) if screened else None
    numerics = Numerics(isdf={'level': 'G2'}, layout={'tile_gb': 1e-4})
    vectors = subspace_vectors(mol, mf.mo_coeff, eps, NOCC, numerics.isdf)
    A, B = subspace_casida_matrices(eps, NOCC, coeff, vectors.xo, vectors.xv, w_aux,
                                    numerics)
    u = (vectors.xo[:, :, None] * vectors.xv[:, None, :]).reshape(len(A), -1)
    A0, B0 = solver.build_casida_matrices(NOCC, lBSE=screened, W_aux=w_aux)
    for got, dense in ((A, A0), (B, B0)):
        want = u @ dense @ u.T
        assert np.abs(got - want).max() < 1e-12 * np.abs(want).max()


def test_single_precision(mf):
    single = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': None,
                                                        'precision': 'single'}})
    a = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time', state=STATES,
                       numerics=COMPLETE)
    b = calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time', state=STATES,
                       numerics=single)
    assert 0.0 < np.abs(np.subtract(a, b)).max() < 1e-4


def test_the_settings():
    assert Numerics(isdf={'level': 'G2'}).identity() == Numerics(
        isdf={'level': 'G2', 'subspace': IsdfSubspaceNumerics()}).identity()
    other = Numerics(isdf={'level': 'G2', 'subspace': {'taus': [0, 1, 2]}})
    assert other.isdf.subspace.taus == (0.0, 1.0, 2.0)
    assert other.identity() != Numerics(isdf={'level': 'G2'}).identity()
    assert Numerics.from_record(other.to_record()) == other
    record = other.to_record()
    del record['isdf']['subspace']
    assert Numerics.from_record(record).isdf.subspace == IsdfSubspaceNumerics()
    for bad in ({'ratio': 0.0}, {'taus': ()}, {'taus': (0.0, 0.0)},
                {'taus': (-1.0,)}, {'prune_tol': 1.0}, {'metric_tol': 0.0},
                {'precision': 'half'}, {'laplace_nodes': 3}, {'laplace_nodes': 4.5}):
        with pytest.raises(ValueError):
            IsdfSubspaceNumerics(**bad)
    with pytest.raises(TypeError):
        Numerics(isdf={'subspace': 20.0})


@pytest.mark.parametrize('kwargs,error,match', [
    ({'continuation': 'pade'}, ValueError, 'nothing to continue'),
    ({'tda': True}, NotImplementedError, 'tda'),
    ({'df': False}, ValueError, 'density fitting'),
    ({'self_consistency': 'evGW'}, NotImplementedError, 'G0W0'),
    ({'dm_correction': np.zeros((24, 24))}, NotImplementedError, 'dm_correction'),
    ({'grid_accuracy': 'G2'}, TypeError, 'numerics.isdf'),
    ({'spin_channel': 'beta'}, TypeError, 'spin_channel'),
    ({'nroots': 3}, TypeError, 'nroots'),
    ({'n_workers': 2}, TypeError, 'n_workers'),
    ({'equilibrium': True}, NotImplementedError, 'equilibrium'),
    ({'numerics': Numerics(isdf={'level': 'G2'}, qp={'static_update': 'dyson'})},
     NotImplementedError, 'dyson'),
    ({'dlin_checkpoint': 'ck'}, ValueError, 'dlin_checkpoint'),
    ({'numerics': Numerics()}, ValueError, 'names none'),
])
def test_refusals(mf, kwargs, error, match):
    kwargs = dict({'numerics': COMPLETE}, **kwargs)
    with pytest.raises(error, match=match):
        calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time', **kwargs)


def test_unrestricted_is_refused():
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='cc-pvdz', spin=1, verbose=0)
    mf = scf.UHF(mol).density_fit(auxbasis='cc-pvdz-ri').run()
    with pytest.raises(NotImplementedError, match='restricted'):
        calc_qp_energy(mf, 'GWGammaInf', 'BSE', mode='space-time', numerics=COMPLETE)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
