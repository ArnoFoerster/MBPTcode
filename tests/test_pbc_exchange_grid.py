"""The screened exchange on interpolation points with FFTs over the k-mesh, against the k-pair blocks: exactly on the
fitted density-fitting factors, and converging with the points on the factors themselves. LiH chain on a 1x1x3 mesh, where
q and -q differ, and Si on a 2x2x1 mesh."""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.SingleReference.Periodic.pbc_amplitudes import get_chi_b_vertex
from src.SingleReference.Periodic.pbc_casida import screened_direct_blocks
from src.SingleReference.Periodic.pbc_dlin import KPointDlinGWGammaInf
from src.SingleReference.Periodic.pbc_exchange_grid import GridExchange, mesh_index
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_occupations import transition_layout
from src.SingleReference.Periodic.pbc_riccati import static_screening, uniform_points


def converged(cell, mesh):
    mf = scf.KRHF(cell, cell.make_kpts(mesh)).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


@pytest.fixture(scope='module', params=['LiH', 'Si'])
def solid(request):
    if request.param == 'LiH':
        cell = gto.M(a=np.diag([3.5, 3.5, 3.2]), atom='H 0 0 0; Li 0 0 1.6', basis={'H': 'gth-dzvp', 'Li': 'gth-szv'},
                     pseudo='gth-pade', verbose=0)
        mf = converged(cell, [1, 1, 3])
    else:
        cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                     basis='gth-szv', pseudo='gth-pade', verbose=0)
        mf = converged(cell, [2, 2, 1])
    return mf, KPointDlinGWGammaInf(mf, head=has_head(mf))


def has_head(mf):
    """The transfers of the LiH mesh lie along one axis, which is not enough for the head of a tetragonal crystal."""
    return mf.cell.atom_symbol(0) == 'Si'


def test_mesh_index_orders_a_mesh():
    k = np.array([[i / 2, 0.0, j / 3] for j in range(3) for i in range(2)])
    shape, position = mesh_index(k)
    assert shape == (2, 1, 3)
    assert list(position) == [0, 3, 1, 4, 2, 5]
    with pytest.raises(ValueError):
        mesh_index(k[:5])


@pytest.mark.parametrize('q', [0, 1, 2])
def test_convolutions_are_the_blocks_of_the_fitted_factors(solid, q):
    check_convolutions(*solid, q)


def test_convolutions_on_a_mesh_without_gamma():
    """There the index of -Q among the transfers is not that of -k among the k-points."""
    cell = gto.M(a=np.diag([3.5, 3.5, 3.2]), atom='H 0 0 0; Li 0 0 1.6', basis={'H': 'gth-dzvp', 'Li': 'gth-szv'},
                 pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 4], with_gamma_point=False)).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf)
    for q in range(4):
        check_convolutions(mf, calc, q)


def test_the_points_of_a_mesh_without_gamma_know_every_transfer():
    """Si at k = -1/4 and 1/4 with n = 8 orbitals: the products of zero transfer span n^2 = 64 functions, those of the
    transfer 1/2 span n^2 + n = 72. With all of them the fit is exact."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 1, 1], with_gamma_point=False)).density_fit()
    mf.kernel()
    d = PBCDFIntegrals.from_scf(cell, mf)
    W_all = static_screening(d)

    def fitted(points):
        flags = []
        with collecting(flags), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            grid = GridExchange(d, W_all, mf.mo_coeff, uniform_points(cell, 0.4),
                                Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': points}).pbc_dlin)
        print(f'{grid.npoints} points: fit errors {grid.fit_error}')
        return grid, [entry['flag'] for entry in flags]

    grid, flags = fitted(24)
    assert 72 <= grid.npoints < 192 and max(grid.fit_error) < 1e-6 and flags == []
    assert 'pbc_isdf_points_incomplete' in fitted(8)[1]
    assert fitted(4)[1] == ['pbc_dlin_exchange_fit']


def check_convolutions(mf, calc, q):
    d = calc.dfints
    grid = GridExchange(d, calc.W_all, calc.start.mo_coeff, uniform_points(mf.cell, 0.6),
                        Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': 4}).pbc_dlin)
    fitted = PBCDFIntegrals(grid.fitted_factors(), d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=d.cell)
    offsets, npair = transition_layout(d, d.kconserv_pair[q])[1:]
    rng = np.random.default_rng(5)
    X, Y = rng.normal(size=(2, npair, 3)) + 1j * rng.normal(size=(2, npair, 3))
    want = np.zeros((2, npair, 3), dtype=complex)
    for ki, kj, *blocks in screened_direct_blocks(fitted, q, calc.W_all):
        for i, block in enumerate(blocks):
            want[i, offsets[ki]:offsets[ki + 1]] += block @ X[offsets[kj]:offsets[kj + 1]]
    for got, ref in zip(grid.direct(q, X, offsets), want):
        assert np.abs(got - ref).max() < 1e-10 * np.abs(ref).max()
    for kp, got in grid.vertex(q, X, Y, offsets, range(d.nkpts)).items():
        ref = sum(get_chi_b_vertex(fitted, q, calc.W_all, X, Y, kp))
        assert np.abs(got - ref).max() < 1e-10 * np.abs(ref).max()


def test_quasiparticles_converge_with_the_points(solid):
    mf, _ = solid

    def frontier(points):
        c = KPointDlinGWGammaInf(mf, head=has_head(mf), symmetry=True,
                                 numerics=Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': points}))
        F = c.static_fock()
        fit = 0.0 if c.exchange is None else max(c.exchange.fit_error)
        return fit, np.array([c.qp_energies(k, F[k], 2, 2, n_solve=1)[1] for k in c.irreducible])

    _, want = frontier(None)
    error = []
    for points in (6, 12, 24):
        fit, got = frontier(points)
        error.append(1e3 * HARTREE_TO_EV * np.abs(got - want).max())
        print(f'{points} points per orbital: fit error {fit:.1e}, largest QP error {error[-1]:.3f} meV')
    assert error[-1] < 1.0 and error[-1] < error[0]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
