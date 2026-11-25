"""The fit cache is split at the gauge, and the gauge stays per chain.

`FactorChain.factors` is not a pure function of the factorization: its last
step dresses the auxiliary gauge with the chain's own environment. The cache
is therefore keyed before the gauge: `shareable_factors` returns (X_ao, Mfit,
V), nearly all of the per-geometry cost, and each chain applies its own
`aux_metric_sqrt`.

The cost and retention of that cache are gated in test_frozen_factorization.py.
Here: the split fit is the fit assembled in one piece to a few ulp, and two
environments on one factorization keep separate gauges.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.factorization.separable_ri import aux_metric_sqrt, fit_M_streaming
from src.environments.solvent_screening import SolventScreening
from src.gradients.rpa.factor_chain import FrozenFactorization
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.isdf_test_grid import DUCHEMIN_BLASE_FIT, g1
from tests.pins import assert_same
from tests.molecules import WATER_ROUNDED

BASIS = 'cc-pvdz'


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis=BASIS + '-ri')
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-11, 200
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def mol():
    return gto.M(atom=WATER_ROUNDED,
                 basis=BASIS, verbose=0)


def _fit_the_old_way(chain, mol, auxmol, crd, layout):
    """The fit assembled in one piece, to check the split against: the
    production fit on the frozen layout, then the chain's gauge."""
    V = auxmol.intor('int2c2e', aosym='s1')
    M = fit_M_streaming(mol, auxmol, crd, layout=layout)
    return (mol.eval_gto('GTOval_sph', crd),
            M.T @ aux_metric_sqrt(auxmol, chain.environment_at(mol), V=V))


def test_the_split_is_bitwise(mol):
    """Splitting the fit at the gauge must not move it past a few ulp (the
    two are separate computations)."""
    ch = RPAGroundStateChain(mol, rhf, numerics=Numerics(isdf={'test_set': DUCHEMIN_BLASE_FIT, 'counts': g1(mol)}))
    fac = ch.factorization
    auxmol, crd = fac.auxmol(mol), fac.coords(mol)
    ox, od = _fit_the_old_way(ch, mol, auxmol, crd, fac.layout)
    nx, nd = ch.factors(mol, auxmol, crd)
    assert_same(nx, ox, unit='1', quantity='root', label='X_ao')
    assert_same(nd, od, unit='1', quantity='root', label='D')


def test_two_environments_do_not_share_a_gauge(mol):
    """THE GATE THIS SPLIT EXISTS FOR. Two chains on ONE factorization with
    DIFFERENT environments must get different D, and each must equal what it
    would get standing alone. If this ever fails, a solvated calculation is
    silently using someone else's screening."""
    numerics = Numerics(isdf={'test_set': DUCHEMIN_BLASE_FIT, 'basis': BASIS, 'auxbasis': BASIS + '-ri', 'counts': g1(mol)})
    shared = FrozenFactorization(mol, numerics)
    auxmol, crd = shared.auxmol(mol), shared.coords(mol)
    gas = RPAGroundStateChain(mol, rhf, factorization=shared, numerics=numerics)
    sol = RPAGroundStateChain(mol, rhf, factorization=shared, numerics=numerics,
                              environment=SolventScreening(mol, solvent='toluene'))
    _, d_gas = gas.factors(mol, auxmol, crd)
    _, d_sol = sol.factors(mol, auxmol, crd)
    assert not np.allclose(d_gas, d_sol), 'the environment did not reach D'

    alone = RPAGroundStateChain(mol, rhf,
                                environment=SolventScreening(mol, solvent='toluene'), numerics=Numerics(isdf={'test_set': DUCHEMIN_BLASE_FIT, 'counts': g1(mol)}))
    _, d_alone = alone.factors(mol, alone.factorization.auxmol(mol),
                               alone.factorization.coords(mol))
    assert_same(d_sol, d_alone, unit='1', quantity='root',
                label='sharing changed the solvated gauge')


