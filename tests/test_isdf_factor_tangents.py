"""Derivatives of the AO-product interpolation fit along the nuclear
coordinates at fixed orbitals: `gradients.ao_fit_second` under a factor
chain's (X_ao, D) (`gradients.rpa.factor_tangents`) and under an ISDF-K mean
field's exchange (`gradients.ao_exchange_second`), on C1 water/cc-pVDZ with the
cc-pVDZ-RI fit:

  - the body frame's rotation: its two derivatives are central differences of
    `BodyFrame.rotation` (planar water: one Kabsch eigenvalue is zero);
  - dX_ao is the Richardson difference of the chain's collocation on G1
    (to its h^4 term, 1e-9 at 4e-3 Bohr);
  - on 60 pivoted points (cond G ~ 60) dD is the Richardson difference of the
    chain's D, and the force of random adjoints is the gradient code's
    collocation and fit branches (`FactorChain.whole_fit_branches`);
  - on G1 (1200 points, cond G ~ 3e8) the collocation branch is exact and the
    fit branch agrees to the conditioning: the two routes apply G^-1 in
    different orders;
  - with the canonical orbital tangents (`MOTangents.canonical`), the
    tangents of (eps, X_mo, D) contracted with E_c^dRPA's own adjoints are
    the chain's correlation gradient, orbital response included;
  - second order: the fixed part, the columns and their remainder add up to
    the Richardson difference of the force of adjoints that move, for random
    adjoints on 60 points and E_c^dRPA's on 150;
  - a batch of one direction gives what a batch of all of them gives;
  - the exchange of a range-separated hybrid, bare and long-range channel,
    against its difference over displaced fits;
  - the Duchemin-Blase fit, a nearly linear molecule and degenerate canonical
    orbitals (NH3, C3v) are refused.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.geometry.body_frame import BodyFrame
from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.orbital_tangents import MOTangents
from src.gradients.body_frame_derivatives import (has_derivatives,
                                                  rotation_second,
                                                  rotation_tangent)
from src.gradients.isdf_derivatives import isdf_exchange_skeleton
from src.gradients.isdf_second_derivative import InterpolatedExchange
from src.gradients.rpa.factor_tangents import FactorTangents, MetricRoot
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.rpa.separable_correlation import analytic_factors
from tests.test_isdf_hessian import AO, isdf_k
from tests.isdf_test_grid import g1
from tests.molecules import BENT_HCN, WATER_C1

#: Richardson steps, Bohr: central differences at H and H/2.
H = 4e-3
#: Few enough pivots that the balanced Gram matrix is well conditioned.
FEW_POINTS = 60


def water():
    return gto.M(atom=WATER_C1, basis='cc-pvdz', verbose=0)


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.kernel()
    return mf


def chain_on(mol, **isdf):
    return RPAGroundStateChain(
        mol, rhf, numerics=Numerics(isdf={'counts': g1(mol), **isdf}))


def displaced(mol, atom, x, s):
    c = mol.atom_coords().copy()
    c[atom, x] += s
    return mol.set_geom_(c, unit='Bohr', inplace=False)


def factors(chain, mol):
    return chain.factors(mol, chain.auxmol(mol), chain.coords(mol))


def unit(mol, atom, x):
    v = np.zeros((mol.natm, 3))
    v[atom, x] = 1.0
    return v


def richardson(f, mol, atom, x):
    """f(molecule, displacement) -> arrays."""
    def central(h):
        p = f(displaced(mol, atom, x, h), h)
        m = f(displaced(mol, atom, x, -h), -h)
        return [(a - b) / (2 * h) for a, b in zip(p, m)]
    c1, c2 = central(H), central(H / 2)
    return [(4 * b - a) / 3 for a, b in zip(c1, c2)]


@pytest.fixture(scope='module')
def setup():
    warnings.simplefilter('ignore')
    mol = water()
    return mol, rhf(mol)


def adjoint_gap(chain, mol, mf):
    """(collocation, fit) max |tangent contraction - force branch|, and the
    fit branch's size, for random adjoints."""
    ft = FactorTangents(chain, mol)
    aux, crd = chain.auxmol(mol), chain.coords(mol)
    rng = np.random.default_rng(3)
    xb = rng.standard_normal((len(crd), mol.nao))
    db = rng.standard_normal((len(crd), aux.nao))
    zx, zd = np.zeros_like(xb), np.zeros_like(db)
    gc, _ = chain.whole_fit_branches(mol, mf, aux, crd, xb, zd)
    _, gf = chain.whole_fit_branches(mol, mf, aux, crd, zx, db)
    C = mf.mo_coeff
    return (np.abs(ft.adjoints(xb @ C.T, zd).force() - gc).max(),
            np.abs(ft.adjoints(zx, db).force() - gf).max(), np.abs(gf).max())


def test_rotation_tangent(setup):
    mol, _ = setup
    chain = chain_on(mol)
    R0, h = mol.atom_coords(), 1e-4
    for atom in range(mol.natm):
        for x in range(3):
            dR = np.zeros_like(R0)
            dR[atom, x] = 1.0
            qp = chain.body.rotation(R0 + h * dR)
            qm = chain.body.rotation(R0 - h * dR)
            fd = (qp - qm) / (2 * h)
            assert np.abs(rotation_tangent(chain.body, R0, dR)
                          - fd).max() < 1e-8


def test_collocation_tangent(setup):
    mol, _ = setup
    chain = chain_on(mol)
    ft = FactorTangents(chain, mol)
    for atom in range(mol.natm):
        for x in range(3):
            fX, = richardson(lambda m, h: [factors(chain, m)[0]], mol, atom,
                             x)
            # the Richardson difference's own h^4 term, entries of order 1
            assert np.abs(ft.along(unit(mol, atom, x))[0] - fX).max() < 1e-8


def test_fit_tangent_well_conditioned(setup):
    mol, mf = setup
    chain = chain_on(mol, pivot_points=FEW_POINTS)
    ft = FactorTangents(chain, mol)
    for atom, x in ((0, 0), (1, 1), (2, 2), (1, 2)):
        _, dD = ft.along(unit(mol, atom, x))
        _, fD = richardson(lambda m, h: factors(chain, m), mol, atom, x)
        assert np.abs(dD - fD).max() < 1e-7 * np.abs(dD).max()
    coll, fit, size = adjoint_gap(chain, mol, mf)
    assert coll < 1e-12 and fit < 1e-11 * size


def test_fit_tangent_on_g1(setup):
    mol, mf = setup
    coll, fit, size = adjoint_gap(chain_on(mol), mol, mf)
    assert coll < 1e-12
    assert fit < 1e-4 * size


def test_where_the_analytic_derivatives_apply(setup):
    mol, _ = setup
    assert analytic_factors(chain_on(mol, pivot_points=60), mol) is not None
    chain = chain_on(mol, test_set='duchemin_blase')
    assert analytic_factors(chain, mol) is None
    with pytest.raises(ValueError, match='Duchemin-Blase'):
        FactorTangents(chain, mol)
    assert has_derivatives(BodyFrame(mol.atom_coords()))
    # HCN, straight and bent a little: neither frame superposes
    line = np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.2]])
    assert not has_derivatives(BodyFrame(line))
    modes = set()
    for bend in np.geomspace(1e-3, 2.0, 40):
        frame = BodyFrame(line + np.array([[0, 0, 0], [bend, 0, 0],
                                           [0, 0, 0]]))
        modes.add(frame.mode)
        assert has_derivatives(frame) == (frame.mode == 'kabsch')
    assert 'blend' in modes


def test_nearly_linear_reference_refused():
    """HCN bent to a second spread of 0.1 to 0.2 of the first: its body frame
    blends the axis frame into the superposing rotation, which these
    derivatives alone describe."""
    mol = gto.M(atom=BENT_HCN, basis='cc-pvdz', verbose=0)
    chain = chain_on(mol, pivot_points=150)
    assert chain.body.mode == 'blend'
    with pytest.raises(ValueError, match='nearly. linear'):
        FactorTangents(chain, mol)


@pytest.mark.parametrize('points', [150, None])
def test_tangents_give_the_correlation_gradient(setup, points):
    mol, _ = setup
    isdf = {} if points is None else {'pivot_points': points}
    chain = chain_on(mol, **isdf)
    mol, mf = chain.mean_field(mol, None)
    a = chain.correlation_adjoints(mol, mf)
    g_c, _ = chain.nuclear_gradient(mol, mf, a.auxmol, a.crd, a.x_mo,
                                    a.eps_bar, a.x_bar, a.d_bar,
                                    y_extra=a.y_extra)
    ft = FactorTangents(chain, mol)
    tangents = MOTangents(mf, None, chain.settings).canonical('test')
    ours = np.zeros_like(g_c)
    for atom in range(mol.natm):
        for x, (U, _, _, dF) in enumerate(tangents.along_fock(atom)):
            dX, dD = ft.along(unit(mol, atom, x))
            dX = dX @ mf.mo_coeff + ft.X @ mf.mo_coeff @ U
            ours[atom, x] = (a.eps_bar @ np.diag(dF)
                             + np.sum(a.x_bar * dX) + np.sum(a.d_bar * dD))
    assert np.abs(ours - g_c).max() < 1e-11


def test_degenerate_orbitals_refused():
    # exactly C3v: the e pair of occupied orbitals is degenerate
    hs = [('H', (0.94 * np.sin(t), 0.94 * np.cos(t), -0.27))
          for t in 2 * np.pi * np.arange(3) / 3]
    mol = gto.M(atom=[('N', (0.0, 0.0, 0.12))] + hs, basis='sto-3g',
                verbose=0)
    with pytest.raises(ValueError, match='degenerate'):
        MOTangents(rhf(mol), None, Numerics()).canonical('test')


#: pairs of coordinates (a, x, b, y): same atom, two atoms, same direction
PAIRS = ((0, 0, 0, 0), (0, 0, 1, 1), (1, 2, 2, 1), (2, 2, 2, 2), (1, 0, 1, 2))


def test_rotation_second(setup):
    mol, _ = setup
    body, R0, h = chain_on(mol).body, mol.atom_coords(), 1e-4
    for a, x, b, y in PAIRS:
        e1, e2 = np.zeros_like(R0), np.zeros_like(R0)
        e1[a, x], e2[b, y] = 1.0, 1.0
        fd = (rotation_tangent(body, R0 + h * e2, e1)
              - rotation_tangent(body, R0 - h * e2, e1)) / (2 * h)
        assert np.abs(rotation_second(body, R0, e1, e2) - fd).max() < 1e-7


def whole_columns(op, mol, directions, column):
    """The columns of every direction with their remainder, (n, natm, 3)."""
    op.expect(directions)
    out = np.array([column(v) for v in directions])
    return out + op.rest()


def coordinates(mol):
    return np.eye(3 * mol.natm).reshape(-1, mol.natm, 3)


def hessian_of_the_fit(ft, mol, moving=None):
    """(natm, natm, 3, 3): [a, b, x, y] the derivative of `ft.force`[a, x]
    along (b, y), its adjoints' own change moving = (dX_bar, dD_bar) the same
    along every coordinate (which makes it unsymmetric)."""
    zero = moving or (np.zeros_like(ft.X), np.zeros_like(ft.D))
    cols = whole_columns(ft, mol, coordinates(mol),
                         lambda v: ft.column(v, *zero))
    natm = mol.natm
    # a column per direction (b, y), the force's (a, x) inside
    return ft.second() + cols.reshape(natm, 3, natm, 3).transpose(2, 0, 3, 1)


def test_second_derivative_of_moving_adjoints(setup):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=FEW_POINTS)
    ft = FactorTangents(chain, mol)
    rng = np.random.default_rng(7)
    xb, dxb = rng.standard_normal((2,) + ft.X.shape)
    db, ddb = rng.standard_normal((2,) + ft.D.shape)
    H = hessian_of_the_fit(ft.adjoints(xb, db), mol, (dxb, ddb))
    for b, y in ((0, 0), (1, 2), (2, 1)):
        fd, = richardson(
            lambda m, h: [FactorTangents(chain, m).adjoints(
                xb + h * dxb, db + h * ddb).force()], mol, b, y)
        assert np.abs(H[:, b, :, y] - fd).max() < 1e-7 * np.abs(fd).max()
    # without the adjoints' motion it is a second derivative: symmetric
    H = hessian_of_the_fit(ft.adjoints(xb, db), mol)
    assert np.abs(H - H.transpose(1, 0, 3, 2)).max() < 1e-9 * np.abs(H).max()


def test_fixed_adjoint_hessian(setup):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=150)
    mol, mf = chain.mean_field(mol, None)
    a = chain.correlation_adjoints(mol, mf)
    xb, db = a.x_bar @ mf.mo_coeff.T, a.d_bar
    H = hessian_of_the_fit(FactorTangents(chain, mol).adjoints(xb, db), mol)
    for b in range(mol.natm):
        for y in range(3):
            fd, = richardson(
                lambda m, h: [FactorTangents(chain, m).adjoints(
                    xb, db).force()], mol, b, y)
            assert np.abs(H[:, b, :, y] - fd).max() < 1e-8


def test_batches_and_blocks_change_nothing(setup, monkeypatch):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=150)
    rng = np.random.default_rng(11)
    found = []
    for small in (False, True):
        ft = FactorTangents(chain, mol)
        if small:
            ft.fit.batch = 2
            monkeypatch.setattr('src.gradients.ao_fit_second.'
                                'THREE_CENTER_BLOCK_BYTES', 1 << 20)
            assert len(ft.fit._aux_blocks()) > 3
        else:
            adjoints = (rng.standard_normal(ft.X.shape),
                        rng.standard_normal(ft.D.shape))
        found.append(hessian_of_the_fit(ft.adjoints(*adjoints), mol))
    assert np.abs(found[0] - found[1]).max() < 1e-10 * np.abs(found[0]).max()


def test_metric_root(setup):
    mol, _ = setup
    rng = np.random.default_rng(5)
    q = rng.standard_normal((6, 12, 12))
    V = q[0] @ q[0].T + np.eye(12)
    dV, dS = q[1] + q[1].T, q[2] + q[2].T
    S, root, h = q[3], MetricRoot(V), 1e-4
    p, m = MetricRoot(V + h * dV), MetricRoot(V - h * dV)
    assert np.abs(root.R @ root.R - V).max() < 1e-11
    assert np.abs(root.tangent(dV) - (p.R - m.R) / (2 * h)).max() < 1e-6
    assert np.sum(root.adjoint(S) * dV) == pytest.approx(
        np.sum(S * root.tangent(dV)), rel=1e-11)
    fd = (p.adjoint(S + h * dS) - m.adjoint(S - h * dS)) / (2 * h)
    assert np.abs(root.adjoint_tangent(dV, S, dS) - fd).max() < 1e-6


def test_interpolated_exchange(setup):
    """Two channels, the densities neither equal nor the mean field's."""
    mol, _ = setup
    mf = isdf_k('lrc-wpbeh', **dict(AO, pivot_points=150))(mol)
    channels = [(0.0, 0.3), (0.2, 0.7)]
    ours = InterpolatedExchange(mf, channels)
    other = InterpolatedExchange(mf, channels)
    assert ours.analytic is not None
    other.analytic = None                   # differenced fits
    rng = np.random.default_rng(13)
    A, B, P, R = (0.5 * (q + q.T) * 0.1
                  for q in rng.standard_normal((4, mol.nao, mol.nao)))
    g = isdf_exchange_skeleton(mf, dm=A, dm_other=B, prefactor=-4.0,
                               channels=channels)
    size = np.abs(g).max()
    assert np.abs(ours.analytic.force(A, B) - g).max() < 1e-8 * size
    vs = np.array([unit(mol, 0, 1), unit(mol, 2, 2),
                   rng.standard_normal((mol.natm, 3))])
    for v in vs:
        k = other.matrix(v, P)
        assert np.abs(ours.matrix(v, P) - k).max() < 1e-6 * np.abs(k).max()
    fixed = ours.fixed_second(A, B)
    cols = whole_columns(ours, mol, vs,
                         lambda v: ours.columns(v, (A, B), [(P, R)]))
    for v, col in zip(vs, cols):
        fd = other.columns(v, (A, B), [(P, R)])
        got = np.einsum('abxy,by->ax', fixed, v) + col
        assert np.abs(got - fd).max() < 1e-6 * np.abs(fd).max()
