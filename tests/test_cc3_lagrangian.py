"""The dense CC3 Lagrangian in spin orbitals (SingleReference.CC.cc3.lagrangian_oracle), the oracle of the CC3 forces.

Checks:
  1. the equations are CCSDT's where CC3 keeps them: on random factors and amplitudes (3 occupied, 3 virtual spatial
     orbitals, all four triples blocks populated) the singles and doubles residuals equal the generated CCSDT ones
     (CC.ccsdt.ground.amplitudes) with the same T1, T2, T3, the triples residual equals [f, T3] plus the part of the
     CCSDT triples residual linear in T2 at T3 = 0, and E_c the CCSDT energy less the reference's, to 1e-13;
  2. the reverse pass of S = E_c + w . Omega is the complex-step derivative of S along random directions of t, f and
     B (one f and a spin pair), to 1e-13 relative;
  3. second derivatives: the complex step of the reverse pass along R is symmetric (u . H R = R . H u, the Hessian of
     S), for a singlet and a triplet direction, to 1e-12 relative;
  4. water 6-31G (one frozen core, cc-pvdz-ri): the oracle's residual vanishes at ee-cc3's CC3 ground state (to that
     solve's tolerance) and its E_c is ee-cc3's; ee-cc3's CC3 roots, polished on the oracle, satisfy A R = w R and
     P(L A) = w L (unfolded, triples explicit) to 1e-11 and keep ee-cc3's omega to its root tolerance, singlet and
     triplet.

Run: python -m pytest tests/test_cc3_lagrangian.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.cc3 import lagrangian_oracle as c3
from src.SingleReference.CC.ccsdt.ground import amplitudes as ccsdt
from src.gradients.cc3.cc3_gradient import CC3Reference
from tests.adc_common import ATOMS, AUX, NF, make_scf_tight, molecule

# tolerances of the checks (module docstring)
EQUATIONS_TOL = 1e-13
REVERSE_REL_TOL = 1e-13
HESSIAN_REL_TOL = 1e-12
EIGEN_TOL = 1e-11
# the oracle polishes ee-cc3's ground state (ground_conv_tol 1e-10) and roots (root_residual_tol 1e-8)
WATER_NUMERICS = Numerics(cc3={'ground_conv_tol': 1e-10, 'root_residual_tol': 1e-8, 'cc2_root_residual': 1e-12})
ENERGY_TOL = 1e-9
OMEGA_TOL = 1e-8
STEP = 1e-30


def random_problem(seed=4, no=3, nv=3, naux=6):
    rng = np.random.default_rng(seed)
    n = no + nv
    lay = c3.Layout(no, nv)
    B = 0.3 * rng.standard_normal((naux, n, n))
    B = B + B.transpose(0, 2, 1)
    f = 0.2 * rng.standard_normal((n, n))
    f = f + f.T + np.diag(np.r_[-np.ones(no), np.ones(nv)])

    def amplitudes(scale=0.1):
        return c3.zeros(no, nv).map(lambda a: scale * rng.standard_normal(a.shape)).project(lay)
    return rng, lay, f, B, no, amplitudes


def test_equations_are_ccsdt_where_cc3_keeps_them():
    _, lay, f, B, no, amplitudes = random_problem()
    t = amplitudes()
    fw = c3.Forward(t, f, B, no)
    fso, Bso = fw.f, fw.B
    g = np.einsum('Qpr,Qqs->pqrs', Bso, Bso) - np.einsum('Qps,Qqr->pqrs', Bso, Bso)
    o, v = lay.o, lay.v
    t3 = c3.dense_triples(t.t3, lay)
    assert all(np.abs(t.t3[k]).max() > 1e-3 for k in c3.TRIPLES)
    assert np.abs(fw.singles() - ccsdt.singles_residual(t.t1, t.t2, t3, fso, g, o, v)).max() < EQUATIONS_TOL
    assert np.abs(fw.doubles() - ccsdt.doubles_residual(t.t1, t.t2, t3, fso, g, o, v)).max() < EQUATIONS_TOL
    e = ccsdt.cc_energy(t.t1, t.t2, fso, g, o, v) - ccsdt.cc_energy(0 * t.t1, 0 * t.t2, fso, g, o, v)
    assert abs(fw.energy() - e) < EQUATIONS_TOL

    def r3(lam):
        return ccsdt.triples_residual(t.t1, lam * t.t2, 0 * t3, fso, g, o, v)
    # CCSDT's triples at T3 = 0 are a quadratic in T2: its linear part is 2 R(1) - R(2) / 2
    ref = 2.0 * r3(1.0) - 0.5 * r3(2.0) + ccsdt.triples_residual(0 * t.t1, 0 * t.t2, t3, fso, 0 * g, o, v)
    mine = fw.triples()
    for k in c3.TRIPLES:
        s = c3.BLOCK_SPINS[k]
        idx = tuple(lay.vs[q] for q in s) + tuple(lay.os[q] for q in s)
        assert np.abs(mine[k] - ref[idx]).max() < EQUATIONS_TOL, k


@pytest.mark.parametrize('pair', [False, True])
def test_reverse_pass_is_the_complex_step_derivative(pair):
    rng, lay, f, B, no, amplitudes = random_problem(seed=5)
    t, w, dt = amplitudes(), amplitudes(), amplitudes()
    df = rng.standard_normal(f.shape)
    dB = rng.standard_normal(B.shape)
    fin = (f, f + 0.01 * df) if pair else f
    gt, gf, gB = c3.reverse(t, w, fin, B, no)
    tc = t.map(lambda a: a.astype(complex)) + dt.scale(1j * STEP)
    if pair:
        fc = (fin[0] + 1j * STEP * df, fin[1] - 1j * STEP * df)
        an = gt.dot(dt) + np.sum(gf[0] * df) - np.sum(gf[1] * df) + np.sum(gB * dB)
    else:
        fc = f + 1j * STEP * df
        an = gt.dot(dt) + np.sum(gf * df) + np.sum(gB * dB)
    S = c3.lagrangian(tc, w, fc, B + 1j * STEP * dB, no)
    assert abs(S.imag / STEP - an) < REVERSE_REL_TOL * abs(an)


@pytest.mark.parametrize('parity', [1.0, -1.0])
def test_complex_step_hessian_is_symmetric(parity):
    """u . (H R) = R . (H u), R and u singlet (parity 1) or triplet (parity -1) directions."""
    rng, lay, f, B, no, amplitudes = random_problem(seed=6)
    t, w = amplitudes(), amplitudes()
    A, Bs = lay.vs
    I, J = lay.os

    def spin_vector():
        x = amplitudes()
        x.t1[Bs, J] = parity * x.t1[A, I]
        return x

    def hessian_product(x):
        tc = t.map(lambda a: a.astype(complex)) + x.scale(1j * STEP)
        return c3.reverse(tc, w, f, B, no)[0].imag.scale(1.0 / STEP)
    R, u = spin_vector(), spin_vector()
    a, b = u.dot(hessian_product(R)), R.dot(hessian_product(u))
    assert abs(a - b) < HESSIAN_REL_TOL * abs(a)


@pytest.fixture(scope='module')
def water():
    mol = molecule(ATOMS)
    mf = make_scf_tight(mol)
    mf.kernel()
    return CC3Reference(mol, mf, NF, AUX, WATER_NUMERICS)


def test_water_ground_state_is_ee_cc3s(water):
    ref = water
    e = ref.ground()
    d = ref._driver
    assert abs(e - d.energy()) < ENERGY_TOL
    # the oracle residual at ee-cc3's own amplitudes is that solve's
    t = ref._with_triples(c3.from_closed_shell(d.t1, d.t2ab, ref.lay))
    r = c3.residual(t, ref.f, ref.b, ref.no)
    assert max(np.abs(r.t1).max(), np.abs(r.t2).max()) < 10 * WATER_NUMERICS.cc3.ground_conv_tol
    assert ref.ground_residual < 1e-11


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_water_roots_are_eigenvectors_of_the_oracle(water, spin):
    ref = water
    ref.ground()
    roots = ref.roots(spin, 2)
    for r in roots:
        w = r['omega']
        ar, la = ref.jacobian(r['R']), ref.left(r['L'])
        assert np.abs((ar - r['R'].scale(w)).ravel()).max() < EIGEN_TOL
        assert np.abs((la - r['L'].scale(w)).ravel()).max() < EIGEN_TOL
        assert abs(r['L'].dot(r['R']) - 1.0) < EIGEN_TOL
        assert min(abs(w - x) for x in ref.ee_cc3_omegas[spin]) < OMEGA_TOL
