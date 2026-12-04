"""IP-UCC against the determinant-space oracle and full CI on H2O/6-31G (O 1s frozen; 1b1 and 3a1): the checks of
test_ip_ucc.py on a molecule with more than one irreducible representation.

  * the oracle's exact transform over every ion class gives the full-CI cation energy (1b1);
  * the generated equations at M = 2 and 3 reproduce the oracle's E_0 and the two lowest IPs, 1h + 2h1p and + 3h2p,
    and at M = 4 on 1h + 2h1p;
  * two more commutators lower the error against the exact transform (1b1, 3h2p).

About 51 minutes on one workstation (the oracle's Hbar_M on 245k determinants): heavy tier.
"""
import os
import sys

import pytest
from pyscf import gto, scf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from molecules import WATER                                   # noqa: E402
from ucc_oracle import UCCOracle, full_ci_ips                 # noqa: E402
from src.CodeGeneration.ucc.generate import GenerateUCC       # noqa: E402
from src.SingleReference.CC.ucc.cache import UCCSpec          # noqa: E402
from src.SingleReference.CC.ucc.ucc import IPUCC              # noqa: E402

#: generated vs oracle: E_0 and IPs (Ha); both solve to 1e-10 in the projective residual
ORACLE_TOL = 1e-10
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
def water():
    mf = rhf(WATER)
    return mf, UCCOracle(mf, frozen_core=1)


@pytest.fixture(scope='module')
def water_exact(water):
    """Exact transform of water: E_0, the 1b1 IP over every class and over 1h + 2h1p + 3h2p, and full CI."""
    mf, oracle = water
    hole = oracle.nocc - 1
    e0_fci, fci = full_ci_ips(oracle, [hole])
    e0 = oracle.solve_ground(None)
    return dict(hole=hole, e0=e0, ip_all=oracle.ip(hole, kmax=2 * oracle.nocc)[0], ip_k3=oracle.ip(hole, 3)[0],
                e0_fci=e0_fci, ip_fci=fci[hole][0])


def generated_ips(mf, bch, kmax, holes):
    ucc = IPUCC(mf, rank=2, bch=bch, kmax=kmax, frozen_core=1)
    ucc.solve_ground()
    return ucc, [ucc.principal_ip(h)[0] for h in holes]


def test_exact_transform_over_every_class_is_full_ci_water(water_exact):
    x = water_exact
    assert abs((x['e0'] + x['ip_all']) - (x['e0_fci'] + x['ip_fci'])) < FCI_TOL


@pytest.mark.parametrize('bch', sorted({m for m, _ in VARIANTS}))
def test_generated_equations_reproduce_the_oracle_water(water, bch):
    """The two lowest IPs of water (1b1, 3a1)."""
    mf, oracle = water
    e0 = oracle.solve_ground(bch)
    holes = [oracle.nocc - 1, oracle.nocc - 2]
    for kmax in [k for m, k in VARIANTS if m == bch]:
        ucc, ips = generated_ips(mf, bch, kmax, holes)
        assert abs(ucc.ground['e0'] - e0) < ORACLE_TOL
        for h, ip in zip(holes, ips):
            assert abs(ip - oracle.ip(h, kmax)[0]) < ORACLE_TOL


def test_commutator_series_converges_to_the_exact_exponential_water(water, water_exact):
    """1b1 IP, 1h + 2h1p + 3h2p: two more commutators lower the error against the exact transform. One more need
    not: the M = 3 error (about 0.8 meV) is below the M = 4 error (about 1.2 meV)."""
    mf, oracle = water
    hole, exact = water_exact['hole'], water_exact['ip_k3']
    err = {}
    for m in (2, 3, 4):
        oracle.solve_ground(m)
        err[m] = abs(oracle.ip(hole, 3)[0] - exact)
    assert err[4] < err[2]
    assert max(err[3], err[4]) < 0.1 * err[2]
