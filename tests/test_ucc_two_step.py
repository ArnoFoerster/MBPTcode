"""Two-step root search of the restricted IP-UCC with 3h2p (IPUCC.principal_ip(two_step=True)): the bare 3h2p-3h2p
block (UCCSpec truncation 'bare33') is the transformed block at zero amplitudes, and the two-step root is the full
root (water/6-31G, 1s frozen, two commutators, kmax 3)."""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.ucc import IPUCC

#: two Davidson roots (residual 1e-7 each) of one matrix, Ha
ROOT_TOL = 1e-9
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


@pytest.fixture(scope='module')
def water():
    GenerateUCC(UCCSpec(rank=2, bch=2, kmax=3, spin='restricted'),
                UCCSpec(rank=2, bch=2, kmax=3, spin='restricted', truncation='bare33'),
                UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'), log=None)
    mf = scf.RHF(gto.M(atom=WATER, basis='6-31g', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


def test_bare_block_is_the_transformed_block_at_zero_amplitudes(water):
    ucc = IPUCC(water, rank=2, bch=2, kmax=3, spin='restricted', frozen_core=1)
    ucc.solve_ground()
    zero = [np.zeros_like(t) for t in ucc.ground['t']]
    ucc.ground = dict(ucc.ground, t=zero, e0=float(ucc.eqs.energy(*ucc.amp_args(zero))))
    ucc._inter = None
    x = np.random.default_rng(1).standard_normal(ucc.dim)
    assert np.abs(ucc.matvec(x, bare33=True) - ucc.matvec(x)).max() < 1e-12


def test_two_step_root_is_the_full_root(water):
    num = Numerics(ucc={'dense_limit': 0})
    full = IPUCC(water, rank=2, bch=2, kmax=3, spin='restricted', frozen_core=1, numerics=num)
    full.solve_ground()
    ip, _, z = full.principal_ip(full.homo())
    ip2, _, z2 = full.principal_ip(full.homo(), two_step=True)
    stats = full.roots[full.homo()]['two_step']
    assert abs(ip - ip2) < ROOT_TOL and abs(z - z2) < 1e-6
    assert abs(stats['ip_bare'] - ip) > 1e-6 and stats['products_bare'] > 0 and stats['products_full'] > 0


def test_two_step_refused_without_3h2p(water):
    ucc = IPUCC(water, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=1,
                numerics=Numerics(ucc={'dense_limit': 0}))
    ucc.solve_ground()
    with pytest.raises(ValueError, match='kmax 3'):
        ucc.principal_ip(ucc.homo(), two_step=True)
    with pytest.raises(ValueError, match='bare33'):
        UCCSpec(rank=2, bch=3, kmax=3, spin='restricted', truncation='bare33')
