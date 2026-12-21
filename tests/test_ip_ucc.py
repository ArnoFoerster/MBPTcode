"""IP-UCC (src/SingleReference/CC/ucc) against an independent determinant-space oracle and full CI, Ne/6-31G.

The oracle (tests/ucc_oracle.py) applies H, sigma = T - T^dagger and Hbar_M to full-CI vectors and solves the same
projective ground state and cation matrix without any generated code. Checked here, Ne/6-31G with the 1s frozen:

  * the oracle's exact transform e^{-sigma} H e^{sigma} over every ion class is unitarily equivalent to H: E_0 + IP
    is the full-CI cation energy for the oracle's sigma;
  * the generated equations at M = 2 and 3 nested commutators reproduce the oracle's E_0 and the 2p and 2s IPs,
    cation spaces 1h + 2h1p and + 3h2p, and at M = 4 on 1h + 2h1p (M >= 4 with 3h2p is not built);
  * the series in M converges to the exact exponential (3h2p);
  * the cation matrix is symmetric; dense and Davidson roots agree and stay in the hole's M_s sector;
  * an unconverged ground state or root is kept and flagged; inputs outside the method are refused.

The same checks on water are in test_ip_ucc_water.py (heavy tier); the cache and the generator in test_ucc_cache.py.
Every module the tests use is generated here (pure Python, a few minutes, most of it M = 4).
"""
import os
import sys

import numpy as np
import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ucc_oracle import UCCOracle, full_ci_ips                 # noqa: E402
from src.Base.numerics.numerics import Numerics               # noqa: E402
from src.CodeGeneration.ucc.generate import GenerateUCC       # noqa: E402
from src.SingleReference.CC.ucc.cache import UCCSpec          # noqa: E402
from src.SingleReference.CC.ucc.ucc import (IPUCC, UCCGroundNotConverged,  # noqa: E402
                                            UCCRootNotConverged)

#: generated vs oracle: E_0 and IPs (Ha); both solve to 1e-10 in the projective residual
ORACLE_TOL = 1e-10
#: symmetry of the cation matrix (Ha)
HERMITIAN_TOL = 1e-12
#: the exact transform over every class against full CI (Ha)
FCI_TOL = 1e-9

#: (bch, kmax) of the generated variants
VARIANTS = ((2, 2), (2, 3), (3, 2), (3, 3), (4, 2))


def rhf(atom):
    mf = scf.RHF(gto.M(atom=atom, basis='6-31g', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


@pytest.fixture(scope='module', autouse=True)
def generated():
    GenerateUCC(*[UCCSpec(rank=2, bch=m, kmax=k) for m, k in VARIANTS], log=None)


@pytest.fixture(scope='module')
def neon():
    mf = rhf('Ne')
    return mf, UCCOracle(mf, frozen_core=1)


def generated_ips(mf, bch, kmax, holes):
    ucc = IPUCC(mf, rank=2, bch=bch, kmax=kmax, frozen_core=1)
    ucc.solve_ground()
    return ucc, [ucc.principal_ip(h)[0] for h in holes]


def test_exact_transform_over_every_class_is_full_ci(neon):
    """e^{-sigma} H e^{sigma} on the whole ion space has H's spectrum: E_0 + IP = E_FCI(cation)."""
    mf, oracle = neon
    e0_fci, fci = full_ci_ips(oracle, [oracle.nocc - 1, 0])
    e0 = oracle.solve_ground(None)
    for p, (ip_fci, _) in fci.items():
        ip, _ = oracle.ip(p, kmax=2 * oracle.nocc)              # every hole count: the whole ion space
        assert abs((e0 + ip) - (e0_fci + ip_fci)) < FCI_TOL


@pytest.mark.parametrize('bch', sorted({m for m, _ in VARIANTS}))
def test_generated_equations_reproduce_the_oracle_neon(neon, bch):
    mf, oracle = neon
    e0 = oracle.solve_ground(bch)
    holes = [oracle.nocc - 1, 0]                               # 2p, 2s (spin-orbital = spatial index, alpha)
    for kmax in [k for m, k in VARIANTS if m == bch]:
        ucc, ips = generated_ips(mf, bch, kmax, holes)
        assert abs(ucc.ground['e0'] - e0) < ORACLE_TOL
        for h, ip in zip(holes, ips):
            assert abs(ip - oracle.ip(h, kmax)[0]) < ORACLE_TOL
        assert ucc.hermiticity() < HERMITIAN_TOL


def test_commutator_series_converges_to_the_exact_exponential(neon):
    """2p IP, 1h + 2h1p + 3h2p: the error against the exact transform falls with every pair of commutators."""
    mf, oracle = neon
    hole = oracle.nocc - 1
    oracle.solve_ground(None)
    exact = oracle.ip(hole, 3)[0]
    err = {}
    for m in (2, 3, 4, 6):
        oracle.solve_ground(m)
        err[m] = abs(oracle.ip(hole, 3)[0] - exact)
    assert err[2] > err[3] > err[4] > err[6]
    assert err[6] < 1e-6


def test_inputs_outside_the_method_are_refused(neon):
    mf, _ = neon
    with pytest.raises(ValueError, match='manifold'):
        IPUCC(mf, rank=2, bch=2, kmax=2, manifold='ee', frozen_core=1)
    with pytest.raises(ValueError, match='frozen_core'):
        IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=5)
    with pytest.raises(ValueError, match='DysonUCC'):
        IPUCC(mf, rank=2, bch=2, kmax=2, spin='restricted', dyson=True, frozen_core=1)


def test_numerics_reach_the_solve(neon):
    mf, _ = neon
    loose = IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1, numerics=Numerics(ucc={'conv_tol': 1e-4}))
    loose.solve_ground()
    tight = IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
    tight.solve_ground()
    assert tight.ground['residual'] < 1e-10 < loose.ground['residual'] < 1e-4
    assert tight.ground['converged'] and loose.ground['converged'] and not tight.numerical_flags


def test_unconverged_ground_state_and_root_are_kept_and_flagged(neon):
    """Refuse inputs, warn numerics: a solve stopped short keeps its last iterate, warns and names the flag."""
    mf, _ = neon
    short = IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1,
                  numerics=Numerics(ucc={'max_cycle': 2, 'root_max_cycle': 2, 'dense_limit': 0}))
    with pytest.warns(UCCGroundNotConverged, match='not converged'):
        e0 = short.solve_ground()
    assert np.isfinite(e0) and short.ground['converged'] is False
    with pytest.warns(UCCRootNotConverged, match='not converged'):
        ip = short.principal_ip(short.homo())[0]
    assert np.isfinite(ip) and short.roots[short.homo()]['converged'] is False
    assert [f['flag'] for f in short.numerical_flags] == ['ucc_ground_unconverged', 'ucc_root_unconverged']


def test_cation_needs_the_ground_state(neon):
    mf, _ = neon
    ucc = IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
    with pytest.raises(RuntimeError, match='solve_ground'):
        ucc.matvec(np.zeros(ucc.dim))


def test_dense_and_davidson_give_the_same_root(neon):
    """The dense branch (an M_s sector of at most ucc.dense_limit determinants) and Davidson agree, 2p and 2s."""
    mf, _ = neon
    ips = {}
    for limit in (0, 400):
        ucc = IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1, numerics=Numerics(ucc={'dense_limit': limit}))
        ucc.solve_ground()
        ips[limit] = [ucc.principal_ip(h)[:3:2] for h in (ucc.homo(), 0)]
    for (ip_d, z_d), (ip_x, z_x) in zip(ips[0], ips[400]):
        assert abs(ip_d - ip_x) < ORACLE_TOL
        assert abs(z_d - z_x) < 1e-6


def test_root_stays_in_the_holes_spin_sector(neon):
    """The 2p alpha hole and its beta partner are degenerate. Davidson from either Koopmans vector stays on that
    hole's M_s (the matrix conserves it), and the dense branch diagonalizes that sector alone, so neither root mixes
    with the partner."""
    mf, _ = neon
    ucc = IPUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1, numerics=Numerics(ucc={'dense_limit': 0}))
    ucc.solve_ground()
    ms = ucc.ion_ms()
    alpha, beta = ucc.homo(), ucc.homo() + ucc.ham.no // 2
    assert ms[alpha] == -1 and ms[beta] == 1
    for hole in (alpha, beta):
        ip, x, z = ucc.principal_ip(hole)
        assert np.max(np.abs(x[ms != ms[hole]])) < 1e-12
        assert abs(ip - ucc.principal_ip(alpha)[0]) < ORACLE_TOL
