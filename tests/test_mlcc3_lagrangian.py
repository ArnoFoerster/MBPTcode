"""The dense multilevel CC3 Lagrangian in spin orbitals (SingleReference.CC.mlcc.lagrangian_oracle).

Checks:
  1. limits: with every orbital in both spaces the residuals and E_c are the CC3 oracle's (exactly); with empty
     spaces the triples vanish and the doubles are CC2's, <mu_2| H^ + [f, T2] |0> (random factors and amplitudes,
     2 occupied and 6 virtual spatial orbitals), to 1e-13;
  2. invariance: rotating the factors and the amplitudes inside the triples, the CCSD-only and the CC2-only virtual
     groups and inside the occupied block leaves E_c unchanged and rotates the residuals with them, to 1e-13;
  3. water 6-31G (one frozen core, cc-pvdz-ri), spaces from the CC2 natural virtuals (CCSD 4 occupied / 6 virtual,
     triples 4 / 4): at the rotated CC2 amplitudes (not a solution) the oracle's singles and doubles residuals are
     those of the production multilevel equations (mlcc.multilevel.MultilevelSpace.ground_residual), to 1e-13; the
     polished ground state keeps the production E_c and the polished roots are eigenvectors of the oracle (right and
     left, to 1e-11) at the production omega (to 1e-10), singlet and triplet.

Run: python -m pytest tests/test_mlcc3_lagrangian.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3 import lagrangian_oracle as c3
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.mlcc import lagrangian_oracle as ml
from src.SingleReference.CC.mlcc.multilevel import rotate_state
from src.gradients.cc3.cc3_gradient import CC3Reference
from src.gradients.cc3.mlcc3_gradient import MLCC3Reference, cc2_natural_rotation
from tests.adc_common import ATOMS, AUX, NF, make_scf_tight, molecule

EQUATIONS_TOL = 1e-13
EIGEN_TOL = 1e-11
ENERGY_TOL = 1e-10
OMEGA_TOL = 1e-10
NUMERICS = Numerics(cc3={'ground_conv_tol': 1e-11, 'root_residual_tol': 1e-11, 'cc2_root_residual': 1e-11})
# water: (occupied, virtual) of the CCSD and of the triples space
CCSD, T3 = (4, 6), (4, 4)
# random problem: 2 occupied, 6 virtual; CCSD virtuals 4, triples virtuals 2
NO, NV, NAUX = 2, 6, 7
GROUPS = ((0, 2), (2, 4), (4, 6))


def random_problem(seed=3):
    rng = np.random.default_rng(seed)
    n = NO + NV
    lay = c3.Layout(NO, NV)
    B = 0.3 * rng.standard_normal((NAUX, n, n))
    B = B + B.transpose(0, 2, 1)
    f = 0.2 * rng.standard_normal((n, n))
    f = f + f.T + np.diag(np.r_[-np.ones(NO), np.ones(NV)])
    t = c3.zeros(NO, NV).map(lambda a: 0.1 * rng.standard_normal(a.shape)).project(lay)
    return rng, lay, f, B, t


def worst(x):
    return np.abs(x.ravel()).max()


def test_limits_are_cc3_and_cc2():
    _, lay, f, B, t = random_problem()
    full = ml.Spaces(NO, NV, (NO, NV), (NO, NV))
    assert worst(c3.residual(t, f, B, NO) - ml.residual(t, f, B, NO, full)) < EQUATIONS_TOL
    assert abs(c3.energy(t, f, B, NO) - ml.energy(t, f, B, NO, full)) < EQUATIONS_TOL
    empty = ml.Spaces(NO, NV, (0, 0), (0, 0))
    r = ml.residual(t, f, B, NO, empty)
    assert all(np.abs(r.t3[k]).max() == 0.0 for k in c3.TRIPLES)
    fw = c3.Forward(t.sd(), f, B, NO)
    o, v = lay.o, lay.v
    fso, t2 = fw.f, t.t2
    pab = np.einsum('aeij,be->abij', t2, fso[v, v])
    pij = np.einsum('abim,mj->abij', t2, fso[o, o])
    cc2 = fw.g('vvoo') + pab - pab.transpose(1, 0, 2, 3) - pij + pij.transpose(0, 1, 3, 2)
    assert np.abs(r.t2 - cc2).max() < EQUATIONS_TOL
    assert np.abs(r.t1 - c3.Forward(t.sd(), f, B, NO).singles()).max() < EQUATIONS_TOL


def test_invariant_to_rotations_inside_each_group():
    rng, lay, f, B, t = random_problem(seed=4)
    sp = ml.Spaces(NO, NV, (NO, GROUPS[1][1]), (NO, GROUPS[0][1]))
    n = NO + NV

    def orthogonal(k):
        return np.linalg.qr(rng.standard_normal((k, k)))[0]
    Q = np.zeros((n, n))
    Q[:NO, :NO] = orthogonal(NO)
    for a, b in GROUPS:
        Q[NO + a:NO + b, NO + a:NO + b] = orthogonal(b - a)
    Qo, Qv = Q[:NO, :NO], Q[NO:, NO:]
    So, Sv = np.kron(np.eye(2), Qo), np.kron(np.eye(2), Qv)

    def rotate(x):
        t3 = {k: np.einsum('abcijk,aA,bB,cC,iI,jJ,kK->ABCIJK', y, Qv, Qv, Qv, Qo, Qo, Qo, optimize=True)
              for k, y in x.t3.items()}
        return c3.Amplitudes(Sv.T @ x.t1 @ So, np.einsum('abij,aA,bB,iI,jJ->ABIJ', x.t2, Sv, Sv, So, So, optimize=True),
                             t3)
    fq, Bq = Q.T @ f @ Q, np.einsum('Qpq,pr,qs->Qrs', B, Q, Q)
    assert worst(rotate(ml.residual(t, f, B, NO, sp)) - ml.residual(rotate(t), fq, Bq, NO, sp)) < EQUATIONS_TOL
    assert abs(ml.energy(t, f, B, NO, sp) - ml.energy(rotate(t), fq, Bq, NO, sp)) < EQUATIONS_TOL


@pytest.fixture(scope='module')
def water():
    mol = molecule(ATOMS)
    mf = make_scf_tight(mol)
    mf.kernel()
    u = cc2_natural_rotation(CC3Reference(mol, mf, NF, AUX, NUMERICS), CCSD[1], T3[1])
    return MLCC3Reference(mol, mf, NF, AUX, u, CCSD, T3, NUMERICS)


def test_water_residual_is_the_production_multilevel_residual(water):
    ref = water
    dc = EESpace(*ref.canonical, ref.no, 'singlet', numerics=NUMERICS)
    CC2(dc).ground()
    t1, (t2,) = rotate_state(ref.u, ref.no, dc.t1, [dc.t2ab])
    d = ref.space('singlet')
    d.set_amplitudes(t1, t2, True, 'mlcc3')
    p1, p2 = d.ground_residual()
    r = ref.residual(ref._with_triples(c3.from_closed_shell(t1, t2, ref.lay)))
    A, Bv = ref.lay.vs
    I, J = ref.lay.os
    assert np.abs(p2).max() > 1e-3
    assert np.abs(p1 - r.t1[A, I]).max() < EQUATIONS_TOL
    assert np.abs(p2 - r.t2[A, Bv, I, J]).max() < EQUATIONS_TOL


def test_water_ground_state_is_the_production_one(water):
    e = water.ground()
    assert abs(e - water._driver.energy()) < ENERGY_TOL
    assert water.ground_residual < NUMERICS.cc3.cc2_ground_tol


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_water_roots_are_eigenvectors_of_the_oracle(water, spin):
    ref = water
    for r in ref.roots(spin, 2):
        w = r['omega']
        assert worst(ref.jacobian(r['R']) - r['R'].scale(w)) < EIGEN_TOL
        assert worst(ref.left(r['L']) - r['L'].scale(w)) < EIGEN_TOL
        assert abs(r['L'].dot(r['R']) - 1.0) < EIGEN_TOL
        assert min(abs(w - x) for x in ref.ee_cc3_omegas[spin]) < OMEGA_TOL
