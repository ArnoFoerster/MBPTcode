"""The analytic dRPA Hessian on the density-fitted factor
(`DFRPAGroundStateChain.hessian`), and the three-index pieces it stands on.

Gates, on water / 6-31G with cc-pVDZ-JKFIT for the mean field and cc-pVDZ-RI
for the factor:
  * the fitted mean field's skeleton pieces (`FittedKohnShamPieces`) against
    the four-index ones on the same fit (`KohnShamPieces`), one contraction
    written twice;
  * the target's tangent (`DRPATarget`) against a Richardson central
    difference of its own adjoints in (eps, B), for chi0 summed in frequency
    and on the time grid;
  * the Hessian against the Richardson difference of the same chain's force;
  * its symmetry and translational invariance, and its product with vectors;
  * the dense route's Hessian (`DenseRPASurface`) on the same fit, which
    shares no correlation code and no quadrature.
"""
import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.gradients.df_second_derivative import FittedIntegrals
from src.gradients.fitted_mean_field import FittedKohnShamPieces
from src.gradients.gwbse.dense_surfaces import (DenseBSESurface,
                                                  DenseRPASurface)
from src.gradients.hessian_engine import KohnShamPieces
from src.gradients.orbital_tangents import MOTangents
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from tests.test_drpa_hessian import (AUX, STEP, central, df_rhf, kohn_sham,
                                     water)

RI = 'cc-pvdz-ri'
MO_STEP = 2e-4

RSH = kohn_sham('lrc-wpbeh', fitted=True)

CASES = {'hf-frequency': (df_rhf, 'frequency'),
         'pbe0-frequency': (kohn_sham('pbe0', fitted=True), 'frequency'),
         'lrcwpbeh-frequency': (RSH, 'frequency'),
         'pbe0-time-grid': (kohn_sham('pbe0', fitted=True), 'time_grid')}


def chain(mol, factory, chi0, aux=RI):
    return DFRPAGroundStateChain(
        mol, factory, numerics=Numerics(isdf={'auxbasis': aux}), chi0=chi0)


def richardson(f, h):
    """The derivative of f at 0, error h^4."""
    d = [(f(s) - f(-s)) / (2.0 * s) for s in (h, 0.5 * h)]
    return (4.0 * d[1] - d[0]) / 3.0


@pytest.fixture(scope='module', params=sorted(CASES))
def case(request):
    mol = water()
    factory, chi0 = CASES[request.param]
    c = chain(mol, factory, chi0)
    hess, e0, record = c.hessian()
    return mol, c, hess, e0


def test_fitted_pieces_are_the_four_index_ones():
    mol = water()
    mf = kohn_sham('pbe0', fitted=True)(mol)
    tangents = MOTangents(mf, None, Numerics())
    fitted = FittedKohnShamPieces(mf, tangents)
    dense = KohnShamPieces(mf, tangents,
                           FittedIntegrals(mol, mf.with_df.auxmol))
    rng = np.random.default_rng(7)
    A, B, X = (0.5 * (a + a.T) for a in rng.normal(size=(3, mol.nao, mol.nao)))
    v = rng.normal(size=(mol.natm, 3))
    for mine, ref in zip(fitted.jk1(v, X), dense.jk1(v, X)):
        assert np.abs(mine - ref).max() < 1e-10
    # the fixed-density second derivative: `second_jk` and the products of
    # first derivatives `columns` adds, against the four-index whole
    n = 3 * mol.natm
    whole = dense.second_jk(A, X, B).transpose(0, 2, 1, 3).reshape(n, n)
    part = fitted.second_jk(A, X, B).transpose(0, 2, 1, 3).reshape(n, n)
    got = part @ v.ravel() + fitted.columns(v, (A, X, B), []).ravel()
    assert np.abs(got - whole @ v.ravel()).max() < 1e-8
    terms = [(A, X, B), (None, A, X)]
    zero = np.zeros_like(A)
    assert np.abs(fitted.columns(v, (zero, zero, B), terms)
                  - dense.columns(v, None, terms)).max() < 1e-9


def test_target_tangent_is_its_finite_difference(case):
    mol, c, _, _ = case
    mf = c.mean_field(mol, None)[1]
    target = c.hessian_target(mol, mf)
    rng = np.random.default_rng(3)
    deps = rng.normal(size=target.eps.shape)
    dB = rng.normal(size=target.B.shape) * np.abs(target.B).max()
    dB = 0.5 * (dB + dB.transpose(0, 2, 1))
    d_eps, d_B, _ = target.tangent(deps, dB, None)

    def at(s):
        moved = type(target)(target.eps + s * deps, target.B + s * dB,
                             target.nocc, c.grid, c.factorization.direct)
        e, b, _ = moved.partials()
        return np.concatenate([e, b.ravel()])
    fd = richardson(at, MO_STEP)
    got = np.concatenate([d_eps, d_B.ravel()])
    assert np.abs(got - fd).max() < 1e-7 * np.abs(got).max()


def test_partials_are_the_forces_adjoints(case):
    mol, c, _, _ = case
    mf = c.mean_field(mol, None)[1]
    e, b, _ = c.hessian_target(mol, mf).partials()
    a = c.correlation_adjoints(mol, mf)
    sym = 0.5 * (b + b.transpose(0, 2, 1))
    ref = 0.5 * (a.x_bar + a.x_bar.transpose(0, 2, 1))
    assert np.abs(e - a.eps_bar).max() < 1e-11
    assert np.abs(sym - ref).max() < 1e-11


def test_hessian_is_the_derivative_of_the_gradient(case):
    mol, c, hess, _ = case
    worst = 0.0
    for iatm, x in ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2)):
        d1 = central(c, mol, iatm, x, STEP)
        d2 = central(c, mol, iatm, x, STEP / 2)
        fd = (4.0 * d2 - d1) / 3.0
        worst = max(worst, np.abs(hess[iatm, :, x, :] - fd).max())
    print(f'\nmax |H - FD| {worst:.2e} Ha/Bohr^2')
    assert worst < 1e-7


def test_identities_and_products_with_vectors(case):
    mol, c, hess, e0 = case
    n = 3 * mol.natm
    flat = hess.transpose(0, 2, 1, 3).reshape(n, n)
    assert np.abs(flat - flat.T).max() < 1e-9
    assert np.abs(hess.sum(axis=1)).max() < 1e-8
    v = np.random.default_rng(1).normal(size=(n, 2))
    hv, e, _ = c.hessian_vectors(v)
    assert abs(e - e0) < 1e-10
    assert np.abs(hv - flat @ v).max() < 1e-9


@pytest.mark.parametrize('xc', ['pbe0', 'lrc-wpbeh'])
def test_dense_route_on_the_same_fit(xc):
    mol = water()
    factory = kohn_sham(xc, fitted=True)
    cubic, e_cubic, _ = chain(mol, factory, 'frequency', aux=AUX).hessian()
    dense, e_dense, _ = DenseRPASurface(
        mol, scf_factory=factory, numerics=Numerics(), auxbasis=AUX).hessian()
    print(f'\nE cubic - dense {e_cubic - e_dense:+.2e}; max |H| difference '
          f'{np.abs(cubic - dense).max():.2e}')
    assert abs(e_cubic - e_dense) < 1e-6
    assert np.abs(cubic - dense).max() < 1e-6


def test_an_exact_mean_field_is_refused():
    mol = water()
    c = chain(mol, kohn_sham('pbe0'), 'frequency')
    with pytest.raises(NotImplementedError, match='density-fitted or ISDF-K'):
        c.hessian()


def test_a_zero_direction_gives_a_zero_product():
    """Beside another direction and alone, on the fitted and on the
    four-index route."""
    settings = Numerics(isdf={'auxbasis': RI})
    v = np.zeros((9, 2))
    v[2, 0] = 1.0
    c = DFRPAGroundStateChain(water(), df_rhf, numerics=settings)
    got = c.hessian_vectors(v)[0]
    assert not np.any(got[:, 1])
    assert np.abs(got[:, 0] - c.hessian_vectors(v[:, :1])[0][:, 0]).max() < 1e-9
    assert not np.any(c.hessian_vectors(v[:, 1:])[0])
    dense = DenseBSESurface(water(), 'BSEtda@GW', 0, qp_orbs=[3, 4, 5, 6],
                            scf=df_rhf, auxbasis=AUX, ground='rpa',
                            numerics=Numerics(bse={'solver': 'dense'}))
    got = dense.hessian_vectors(v)[0]
    assert not np.any(got[:, 1])
    assert np.any(got[:, 0])
