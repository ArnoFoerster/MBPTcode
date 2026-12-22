"""Tangents of the ISDF factors along the nuclear coordinates
(`gradients.rpa.factor_tangents`), at fixed orbitals, on C1 water/cc-pVDZ
with the cc-pVDZ-RI fit (AO-product test set, replicated fit, gas phase):

  - the body-frame rotation's tangent is the central difference of
    `BodyFrame.rotation` (planar water: one Kabsch eigenvalue is zero);
  - dX_ao is the Richardson difference of the chain's collocation on G1
    (to its h^4 term, 1e-9 at 4e-3 Bohr);
  - on 60 pivoted points (cond G ~ 60) dD is the Richardson difference of the
    chain's D, and every coordinate's tangents contracted with random
    adjoints are the gradient code's collocation and fit branches
    (`FactorChain.whole_fit_branches`) to rounding;
  - on G1 (600 points, cond G ~ 1e8) the collocation branch is exact and the
    fit branch agrees to the conditioning: the two routes apply G^-1 in
    different orders, and their difference grows with cond G (8e-12 at
    cond 3e3, 2e-8 at 5e7), not with the step of any difference;
  - with the canonical orbital tangents (`MOTangents.canonical`), the
    tangents of (eps, X_mo, D) contracted with E_c^dRPA's own adjoints are
    the chain's correlation gradient, orbital response included, to
    rounding (3e-13 on 0.02 Ha/Bohr, 150 points and G1 alike: the energy's
    adjoints do not reach the fit's ill-conditioned directions);
  - second order: d^2 Q is the central difference of the rotation's
    tangent; on 60 points d^2 X_ao and d^2 D are the Richardson differences
    of the first-order tangents at displaced geometries and symmetric in the
    two coordinates; on 150 points (cond G ~ 1e4) the fixed-adjoint
    contraction with E_c^dRPA's own adjoints is the Richardson difference
    of the first-order contraction to 2e-10 on entries to 1.3. On G1 the
    same difference is noise-limited at ~3e-6 (the fit's conditioning at
    displaced geometries), so it is not gated there;
  - the row fit, a nearly linear reference and degenerate canonical orbitals
    (NH3, C3v) are refused;
  - `factor_tangent_gb` bounds the arrays `FactorTangents` holds after a
    full second-order contraction (to 5%; exact to 1e-4 on 60, 150 and 600
    points); past it, for a
    few Hessian products and on the row fit the fit is differenced instead.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.numerics.constants import (BYTES_PER_GB,
                                         SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.gradients.orbital_tangents import MOTangents
from src.gradients.rpa import separable_correlation
from src.gradients.rpa.factor_tangents import (FactorTangents,
                                              factor_tangent_gb,
                                              rotation_second,
                                              rotation_tangent)
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.rpa.separable_correlation import analytic_factors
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


def richardson(f, mol, atom, x):
    def central(h):
        p, m = f(displaced(mol, atom, x, h)), f(displaced(mol, atom, x, -h))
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
    return (np.abs(ft.contract(xb @ C.T, zd) - gc).max(),
            np.abs(ft.contract(zx, db) - gf).max(), np.abs(gf).max())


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
            fX, = richardson(lambda m: [factors(chain, m)[0]], mol, atom, x)
            # the Richardson difference's own h^4 term, entries of order 1
            assert np.abs(ft.collocation_tangent(atom, x) - fX).max() < 1e-8


def test_fit_tangent_well_conditioned(setup):
    mol, mf = setup
    chain = chain_on(mol, pivot_points=FEW_POINTS)
    ft = FactorTangents(chain, mol)
    for atom, x in ((0, 0), (1, 1), (2, 2), (1, 2)):
        _, dD = ft.along(atom, x)
        _, fD = richardson(lambda m: factors(chain, m), mol, atom, x)
        assert np.abs(dD - fD).max() < 1e-7 * np.abs(dD).max()
    coll, fit, size = adjoint_gap(chain, mol, mf)
    assert coll < 1e-12 and fit < 1e-11 * size


def test_fit_tangent_on_g1(setup):
    mol, mf = setup
    coll, fit, size = adjoint_gap(chain_on(mol), mol, mf)
    assert coll < 1e-12
    assert fit < 1e-4 * size


def test_row_fit_refused(setup):
    mol, _ = setup
    chain = RPAGroundStateChain(mol, rhf, numerics=Numerics(
        isdf={'counts': g1(mol), 'fit': 'rows'}, layout={'sliced': True}))
    with pytest.raises(ValueError, match='replicated whole fit'):
        FactorTangents(chain, mol)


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
            dX, dD = ft.along(atom, x)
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


def test_second_tangents(setup):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=FEW_POINTS)
    ft = FactorTangents(chain, mol)
    for a, x, b, y in PAIRS:
        d2X, d2D = ft.second(a, x, b, y)
        fX, fD = richardson(lambda m: FactorTangents(chain, m).along(a, x),
                            mol, b, y)
        assert np.abs(d2X - fX).max() < 1e-8
        assert np.abs(d2D - fD).max() < 1e-7 * np.abs(d2D).max()
        sX, sD = ft.second(b, y, a, x)
        assert np.abs(d2X - sX).max() < 1e-14
        assert np.abs(d2D - sD).max() < 1e-10 * np.abs(d2D).max()


def test_fixed_adjoint_hessian(setup):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=150)
    mol, mf = chain.mean_field(mol, None)
    a = chain.correlation_adjoints(mol, mf)
    xb, db = a.x_bar @ mf.mo_coeff.T, a.d_bar
    H2 = FactorTangents(chain, mol).second_contract(xb, db)
    for b in range(mol.natm):
        for y in range(3):
            fd, = richardson(
                lambda m: [FactorTangents(chain, m).contract(xb, db)],
                mol, b, y)
            assert np.abs(H2[:, b, :, y] - fd).max() < 1e-8


def held_bytes(obj, seen=None):
    """Bytes of the distinct numpy buffers reachable from obj through
    containers and the attributes of the objects it holds (views counted
    once, through their base; molecules skipped)."""
    seen = set() if seen is None else seen
    if isinstance(obj, gto.Mole):
        return 0
    if isinstance(obj, np.ndarray):
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        if id(base) in seen:
            return 0
        seen.add(id(base))
        return base.nbytes
    if isinstance(obj, dict):
        return sum(held_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(held_bytes(v, seen) for v in obj)
    if hasattr(obj, '__dict__') and id(obj) not in seen:
        seen.add(id(obj))
        return held_bytes(vars(obj), seen)
    return 0


def test_memory_estimate_bounds_the_factor_arrays(setup):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=150)
    mol, mf = chain.mean_field(mol, None)
    aux, crd = chain.auxmol(mol), chain.coords(mol)
    ft = FactorTangents(chain, mol)
    rng = np.random.default_rng(5)
    ft.second_contract(rng.standard_normal((len(crd), mol.nao)),
                       rng.standard_normal((len(crd), aux.nao)))
    held = held_bytes(vars(ft)) / BYTES_PER_GB
    estimate = factor_tangent_gb(mol, aux, len(crd))
    assert held <= estimate < 1.05 * held


def test_where_the_analytic_derivatives_apply(setup, monkeypatch):
    mol, _ = setup
    chain = chain_on(mol, pivot_points=60)
    assert analytic_factors(chain, mol, True) is not None
    assert analytic_factors(chain, mol, False) is None
    monkeypatch.setattr(separable_correlation, 'factor_tangent_gb',
                        lambda *args: 1e6)
    assert analytic_factors(chain, mol, True) is None
