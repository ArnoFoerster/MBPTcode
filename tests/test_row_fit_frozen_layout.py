"""The row-distributed fit keeps the reference geometry's pair layout at a
displaced geometry, as the replicated fit does and as its adjoint assumes.

The test-set pairs are screened once, at the reference (`FrozenFactorization.
layout`), and the force differentiates that frozen set (`row_fit_branches`).
A forward that screened again at each geometry would be a different estimator
wherever a pair crosses `pair_tol`, a step in the surface the force cannot see.
The screen keeps or drops whole shell pairs on their components' norms, and at
the default tolerance it keeps every pair of formaldehyde/cc-pVDZ within 1 Bohr
of this geometry, so the other screen here is the displaced geometry's at
pair_tol 1e-4 (OTHER_TOL), which drops pairs the reference keeps; the chain,
which differentiates the default fit only, stays at the default.
"""
import sys

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.factorization import separable_ri
from src.Base.numerics.numerics import Numerics
from src.gradients.rpa.factor_chain import FrozenFactorization
from src.gradients.rpa.ground_state import RPAGroundStateChain
from tests.isdf_test_grid import g1, DUCHEMIN_BLASE_FIT
from tests.pins import assert_same

ATOM = 'C 0 0 0; O 0 0 1.205; H 0 0.94 -0.58; H 0 -0.94 -0.58'
#: The tolerance of the other screen the frozen layout is told apart from.
OTHER_TOL = 1e-4


def _rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    return mf


def _displaced(mol, atom, axis, h):
    coords = mol.atom_coords().copy()
    coords[atom, axis] += h
    m = mol.copy()
    m.set_geom_(coords, unit='Bohr')
    m.build(False, False)
    return m


def test_the_row_fit_keeps_the_reference_pairs_at_a_displaced_geometry():
    mol = gto.M(atom=ATOM, basis='cc-pvdz', verbose=0)
    numerics = Numerics(isdf={'test_set': DUCHEMIN_BLASE_FIT, 'fit': 'rows', 'counts': g1(mol)},
                        layout={'sliced': True})
    fac = FrozenFactorization(mol, numerics)
    chain = RPAGroundStateChain(mol, _rhf, factorization=fac, numerics=numerics)
    m = _displaced(mol, 2, 1, 0.1)
    here = separable_ri.fit_test_set_layout(m, fac.coords(m),
                                            numerics=Numerics(isdf={'pair_tol': OTHER_TOL}))
    # the case is only a test if the other screen differs
    assert len(here[0]) != len(fac.layout[0])
    mf = chain.mean_field(m)[1]
    x_mo, d, _, auxmol, crd, _ = chain.factors_at(m, mf)
    frozen = separable_ri.fit_M_streaming(m, auxmol, crd, fit='rows',
                                          block=fac.fit_block, layout=fac.layout)
    rescreened = separable_ri.fit_M_streaming(m, auxmol, crd, fit='rows',
                                              block=fac.fit_block, layout=here)
    d_frozen = frozen.metric_root_rows(auxmol, chain.environment_at(m))
    d_here = rescreened.metric_root_rows(auxmol, chain.environment_at(m))
    assert np.abs(d_frozen - d_here).max() > 0.0
    assert_same(d, d_frozen, unit='1', quantity='root',
                label='the chain fits on the frozen layout')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
