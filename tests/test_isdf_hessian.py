"""The analytic Hessian of the separable (ISDF) chains, on a density-fitted
and on an ISDF-K mean field: `MeanFieldSurface.hessian`,
`RPAGroundStateChain.hessian`, `ExcitedStateChain.hessian`,
`RPABSESurface.hessian`.

The targets are the density-fitted route's, gated in `test_df_drpa_hessian` and
`test_df_bse_hessian`; what is new here is the factorization
(`separable_correlation`, `isdf_second_derivative`). Gates on water / cc-pVDZ:
  * columns of the Hessian against the extrapolated difference of the same
    chain's force, on both test sets, on the replicated and on the row fit,
    with the diagonal and the switched-pair quasiparticle schemes;
  * its symmetry and translational invariance;
  * the pull-back of an adjoint on B against its difference;
  * the refusals.
"""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.gwbse.rpa_bse_surface import RPABSESurface
from src.Base.factorization.distributed_df import distributed_fock
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.rpa.df_ground_state import DFRPAGroundStateChain
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.rpa.separable_correlation import SeparableFactor
from tests.isdf_test_grid import g1
from tests.molecules import BENT_HCN
from tests.test_df_bse_hessian import A_SW, DIAGONAL
from tests.test_drpa_hessian import STEP, central, kohn_sham, water

RI = 'cc-pvdz-ri'
PIVOTS = 250
BAR = 3e-5


def molecule():
    return gto.M(atom=water().atom, unit='Bohr', basis='cc-pvdz', verbose=0)


def isdf_section(**more):
    return dict({'auxbasis': RI, 'level': 'G1'}, **more)


def isdf_k(xc, **more):
    """An ISDF-K mean field factory."""
    def make(mol):
        base = scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)
        if xc != 'hf':
            base.grids.level = 2
        mf = isdf_jk_with_force(base, auxbasis=RI, counts=g1(mol),
                                numerics=Numerics(isdf=isdf_section(**more)))
        mf.conv_tol, mf.max_cycle = SCF_TIGHT_CONV_TOL, 200
        mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
        mf.verbose = 0
        # over the ranks where there are any, as a run converges it
        with distributed_fock(mf):
            mf.kernel()
        return mf
    return make


AO = dict(test_set='ao_products', pivot_points=PIVOTS)


def drpa(factory, sliced=False, **isdf):
    return RPAGroundStateChain(molecule(), factory, numerics=Numerics(
        isdf=isdf_section(**isdf), layout={'sliced': sliced}))


def excited(cls, factory, qp, isdf=None, **physics):
    return cls(molecule(), factory, numerics=Numerics(
        isdf=isdf_section(**(isdf or {})), qp=dict(qp, residue_route='sop'),
        bse={'solver': 'dense'}), **physics)


CASES = {
    'ks-isdfk': lambda: MeanFieldSurface(
        molecule(), isdf_k('pbe0'),
        numerics=Numerics(isdf=isdf_section())),
    'ks-isdfk-rsh': lambda: MeanFieldSurface(
        molecule(), isdf_k('lrc-wpbeh'),
        numerics=Numerics(isdf=isdf_section())),
    'drpa-df': lambda: drpa(kohn_sham('pbe0', fitted=True)),
    'drpa-isdfk-rows': lambda: drpa(isdf_k('pbe0'), sliced=True,
                                    fit='rows'),
    'bse-isdfk-ao-products': lambda: excited(
        ExcitedStateChain, isdf_k('hf', **AO), DIAGONAL, AO, spin='triplet',
        bse_tda=True),
    'ks-isdfk-rsh-ao-products': lambda: MeanFieldSurface(
        molecule(), isdf_k('lrc-wpbeh', **AO),
        numerics=Numerics(isdf=isdf_section(**AO))),
    'drpa-isdfk-ao-products-rows': lambda: drpa(
        isdf_k('pbe0', **AO), sliced=True, fit='rows', **AO),
    'bse-isdfk-asw': lambda: excited(ExcitedStateChain, isdf_k('pbe0'), A_SW),
    'drpa-bse-isdfk-rsh': lambda: excited(
        RPABSESurface, isdf_k('lrc-wpbeh'), DIAGONAL),
    'drpa-bse-isdfk': lambda: excited(RPABSESurface, isdf_k('pbe0'),
                                      DIAGONAL),
}
COLUMNS = ((0, 0), (1, 1), (2, 2))


def difference(surface, name, iatm, x):
    """The column of d(force)/dR, extrapolated; a curve's knots sit on orbital
    energies, where the difference errs in h as well as in h^2
    (`test_df_bse_hessian`)."""
    d = [central(surface, molecule(), iatm, x, STEP / s)
         for s in ((1, 2, 4) if 'asw' in name else (1, 2))]
    return ((8.0 * d[2] - 6.0 * d[1] + d[0]) / 3.0 if len(d) == 3
            else (4.0 * d[1] - d[0]) / 3.0)


@pytest.mark.parametrize('name', list(CASES))
def test_hessian_is_the_derivative_of_the_gradient(name):
    s = CASES[name]()
    hess = s.hessian()[0]
    n = 3 * len(hess)
    flat = hess.transpose(0, 2, 1, 3).reshape(n, n)
    asym = np.abs(flat - flat.T).max()
    drift = np.abs(hess.sum(axis=1)).max()
    worst = max(np.abs(hess[a, :, x, :] - difference(s, name, a, x)).max()
                for a, x in COLUMNS)
    print(f'\n{name}: max |H - FD| {worst:.2e}, asymmetry {asym:.2e}, '
          f'translation {drift:.2e} Ha/Bohr^2')
    assert worst < BAR
    assert asym < BAR
    assert drift < BAR


def test_nearly_linear_molecule():
    """Its body frame is a blend whose derivative the analytic fit tangents
    do not hold: the fit is differenced."""
    mol = gto.M(atom=BENT_HCN, basis='cc-pvdz', verbose=0)
    s = RPAGroundStateChain(mol, kohn_sham('pbe0', fitted=True),
                            numerics=Numerics(isdf=isdf_section(**AO)))
    assert s.body.mode == 'blend'
    hess = s.hessian()[0]
    worst = 0.0
    for iatm, x in ((0, 0), (0, 1), (1, 0)):
        d = [central(s, mol, iatm, x, h) for h in (STEP, STEP / 2)]
        fd = (4.0 * d[1] - d[0]) / 3.0
        worst = max(worst, np.abs(hess[iatm, :, x, :] - fd).max())
    print(f'\nbent HCN: max |H - FD| {worst:.2e} Ha/Bohr^2')
    assert worst < BAR


def test_away_from_the_surface_reference():
    """At a geometry a walk would reach, turned and stretched against the
    one the surface froze its points, frames and pair columns at."""
    s = drpa(isdf_k('pbe0'))
    coords = np.array(molecule().atom_coords())
    c, sn = np.cos(0.15), np.sin(0.15)
    coords = coords @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
    coords[1] += (0.03, -0.05, 0.08)
    mol = molecule().set_geom_(coords, unit='Bohr', inplace=False)
    hess = s.hessian(mol)[0]
    for iatm, x in ((0, 0), (1, 1)):
        d = [central(s, mol, iatm, x, h) for h in (STEP, STEP / 2)]
        fd = (4.0 * d[1] - d[0]) / 3.0
        worst = np.abs(hess[iatm, :, x, :] - fd).max()
        print(f'\nmoved geometry: max |H - FD| {worst:.2e} Ha/Bohr^2')
        assert worst < BAR


def test_pull_back_is_the_adjoint_of_the_factor():
    rng = np.random.default_rng(2)
    X, D = rng.normal(size=(11, 5)), rng.normal(size=(11, 7))
    dX, dD = rng.normal(size=X.shape), rng.normal(size=D.shape)
    b, db = (rng.normal(size=(7, 5, 5)) for _ in range(2))
    b, db = (0.5 * (t + t.transpose(0, 2, 1)) for t in (b, db))
    f = SeparableFactor(X, D)
    x_bar, d_bar = f.pull_back(b)
    assert np.sum(b * f.tangent(dX, dD)) == pytest.approx(
        np.sum(x_bar * dX) + np.sum(d_bar * dD), rel=1e-12)
    h = 1e-4
    ends = [SeparableFactor(X + s * dX, D + s * dD).pull_back(b + s * db)
            for s in (h, -h)]
    for got, plus, minus in zip(f.pull_back_tangent(dX, dD, b, db), *ends):
        assert np.abs(got - (plus - minus) / (2 * h)).max() < 1e-6


def test_on_interpolated_exchange():
    """An ISDF-K mean field under the density-fitted correlation: the
    exchange's own second derivative, not a density-fitted one's."""
    mol = molecule()
    c = DFRPAGroundStateChain(mol, isdf_k('hf'),
                              numerics=Numerics(isdf={'auxbasis': RI}))
    hess, worst = c.hessian()[0], 0.0
    for iatm, x in ((0, 2), (1, 1)):
        fd = (4.0 * central(c, mol, iatm, x, STEP / 2)
              - central(c, mol, iatm, x, STEP)) / 3.0
        worst = max(worst, np.abs(hess[iatm, :, x, :] - fd).max())
    print(f'\nISDF-K under a density-fitted dRPA: max |H - FD| {worst:.2e}'
          ' Ha/Bohr^2')
    assert worst < 1e-5


def test_refusals():
    chain = drpa(lambda mol: scf.RHF(mol).run(conv_tol=1e-12))
    with pytest.raises(NotImplementedError, match='exact integrals'):
        chain.hessian()
    chain = ExcitedStateChain(molecule(), kohn_sham('pbe0', fitted=True),
                              numerics=Numerics(
                                  isdf=isdf_section(),
                                  qp=dict(DIAGONAL,
                                          residue_route='explicit')))
    with pytest.raises(NotImplementedError, match='residue route'):
        chain.hessian()
