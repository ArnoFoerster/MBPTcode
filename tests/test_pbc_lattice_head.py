"""The bare q = 0 constant of an insulating slab
(`pbc_smallq.lattice_head`, shape='lattice').

* It is the lattice sum of 1/r: 3.9003/sqrt(area) for a square mesh and
  3.9210/sqrt(area) for a hexagonal one, at any cell height; the average over
  the mini-Brillouin zone at the origin misses a tenth of it.
* Integrals built with it hold pyscf's exchange with exxdiv='ewald'.
* A constant in the exchange and in the electron-hole attraction leaves the
  excitations where they are; in one of the two it moves every one of them.
* The default levels of the k-point BSE hold what the integrals hold: the mean
  field's own with this head, less of the constant with the average. Every
  builder says what its integrals hold; those of a reaction field, integrals that
  say nothing and a fit with negative-metric functions are refused.
* Refused: a screened lattice head, a three-dimensional cell, a cell too tall
  for its mesh.

Run: python tests/test_pbc_lattice_head.py, or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf, tools

from src.SingleReference.Periodic.pbc_bse_operator import (mean_field_levels,
                                                           zero_transfer_constant)
from src.SingleReference.Periodic.pbc_casida import build_bse_matrices
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_smallq import (inplane_cell_area,
                                                     lattice_head,
                                                     make_coulG_2d_head,
                                                     slab_head_value)
from src.SingleReference.Periodic.pbc_solvent_screening import (
    SlabDielectricEnvironment, build_dfintegrals_screened)

ZETA_HALF = -1.4603545088095868          # Riemann zeta(1/2)
BETA_HALF = 0.6676914571896091           # Dirichlet L-series of -4 at 1/2
L3_HALF = 0.4808675576968286             # Dirichlet L-series of -3 at 1/2
SQUARE = -4.0 * ZETA_HALF * BETA_HALF
HEXAGONAL = -6.0 * ZETA_HALF * L3_HALF * np.sqrt(np.sqrt(3.0) / 2.0)
KMESH = [2, 2, 1]


def _slab(height, hexagonal=False, dimension=2):
    a = np.diag([7.5, 7.5, height])
    if hexagonal:
        a[1] = -3.75, 3.75 * np.sqrt(3.0), 0.0
    return gto.M(a=a, unit='B', atom='H 0 0 -0.7; H 0 0 0.7', basis='gth-dzvp',
                 pseudo='gth-pade', dimension=dimension, mesh=[21, 21, 81],
                 verbose=0)


@pytest.mark.parametrize('hexagonal', [False, True])
def test_the_constant_is_the_lattice_sum(hexagonal):
    want = HEXAGONAL if hexagonal else SQUARE
    for height in (30.0, 45.0, 60.0):
        cell = _slab(height, hexagonal)
        for n in (2, 3):
            root = np.sqrt(n * n * inplane_cell_area(cell))
            assert lattice_head(cell, [n, n, 1]) / root == pytest.approx(want, abs=1e-4)
            average = slab_head_value(cell, [n, n, 1]) / root
            assert 0.88 < average / want < 0.92


@pytest.fixture(scope='module')
def slab():
    cell = _slab(30.0)
    mf = scf.KRHF(cell, cell.make_kpts(KMESH), exxdiv='ewald')
    mf.conv_tol = 1e-9
    mf.kernel()
    assert mf.converged
    return mf


def _integrals(mf, shape):
    return build_dfintegrals_coulG(
        mf, make_coulG_2d_head(mf.cell, KMESH, shape=shape))


@pytest.fixture(scope='module')
def lattice(slab):
    return _integrals(slab, 'lattice')


def _exchange(dfints):
    """(nkpts, nmo) <p|Sigma_x|p> from the fitted integrals."""
    nk, out = dfints.nkpts, np.zeros((dfints.nkpts, dfints.nmo))
    for k in range(nk):
        for k2 in range(nk):
            occ = dfints.Lblock(k, k2)[:, :, :dfints.nocc[k2]]
            out[k] -= np.einsum('Ppi,Ppi->p', occ.conj(), occ).real / nk
    return out


def test_the_integrals_hold_the_exchange_of_the_mean_field(slab, lattice):
    vk = slab.get_k(dm_kpts=slab.make_rdm1())
    want = np.array([-0.5 * np.einsum('pi,pq,qi->i', c.conj(), v, c).real[0]
                     for c, v in zip(slab.mo_coeff, vk)])
    # the largest deviation is 0.23 mHa in this basis: 0.15 mHa from the plane-wave
    # sum against pyscf's exchange matrix, 0.07 mHa from the auxiliary functions
    np.testing.assert_allclose(_exchange(lattice)[:, 0], want, atol=5e-4)
    # the average over the central mini-Brillouin zone does not
    missed = _exchange(_integrals(slab, 'cell'))[:, 0] - want
    area = 4 * inplane_cell_area(slab.cell)
    short = (lattice_head(slab.cell, KMESH) - slab_head_value(slab.cell, KMESH)) / area
    assert short > 0.02
    np.testing.assert_allclose(missed, short, atol=5e-4)


def test_the_default_levels_hold_the_constant_of_the_integrals(slab, lattice):
    madelung = tools.madelung(slab.cell, slab.kpts)
    assert zero_transfer_constant(lattice) == pytest.approx(madelung, abs=1e-10)
    np.testing.assert_allclose(mean_field_levels(lattice), slab.mo_energy, atol=1e-4)
    area = 4 * inplane_cell_area(slab.cell)
    average = slab_head_value(slab.cell, KMESH) / area
    want = np.array(slab.mo_energy)
    want[:, 0] += madelung - average
    np.testing.assert_allclose(mean_field_levels(_integrals(slab, 'cell')), want,
                               atol=1e-4)
    # pyscf's own kernel, G = 0 as with exxdiv=None
    bare = PBCDFIntegrals(lattice.L, lattice.kconserv_pair, lattice.mo_energy,
                          lattice.mo_occ, lattice.kpts, cell=slab.cell, mf=slab)
    with pytest.raises(ValueError, match='do not say which Coulomb kernel'):
        mean_field_levels(bare)
    bare.coulG_fn = lambda cell, q, g: tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=g)
    want[:, 0] += average
    np.testing.assert_allclose(mean_field_levels(bare), want, atol=1e-4)


def test_integrals_with_an_environment_say_what_they_hold(slab, lattice):
    kernel = make_coulG_2d_head(slab.cell, KMESH, shape='lattice')

    def screened(eps):
        return build_dfintegrals_screened(slab, SlabDielectricEnvironment(
            slab.cell, eps=eps, z_center=0.0, z_half_width=12.0), coulG_fn=kernel)
    # an environment of vacuum changes nothing: same factors, same levels
    vacuum = screened(1.0)
    for a, b in zip(vacuum.L, lattice.L):
        np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_allclose(mean_field_levels(vacuum), mean_field_levels(lattice),
                               atol=1e-10)
    with pytest.raises(ValueError, match='reaction field'):
        mean_field_levels(screened(2.0))


def test_a_fit_with_negative_metric_functions_is_refused():
    """The integrals drop the sign of those functions, so they hold a constant
    that nothing states. The builder itself may refuse the cell as well."""
    cell = gto.M(a=np.diag([5.5, 5.5, 24.0]), unit='B',
                 atom='H 0 0 -0.7; H 0 0 0.7; He 0 0 6.0', basis='gth-dzvp',
                 pseudo='gth-pade', dimension=2, verbose=0)
    mf = scf.KRHF(cell, np.zeros((1, 3)), exxdiv='ewald').density_fit()
    mf.kernel()
    assert mf.converged
    signs = {sign for _, _, sign in mf.with_df.sr_loop(np.zeros((2, 3)),
                                                       compact=False)}
    assert signs == {1, -1}, 'the fit has no negative-metric function'
    with pytest.raises((ValueError, NotImplementedError), match='negative-metric'):
        mean_field_levels(PBCDFIntegrals.from_scf(cell, mf))


def _with_constant(dfints, constant):
    """The integrals with `constant` (Ha) added to the interaction of every
    orbital with every orbital at zero transfer."""
    factors = list(dfints.L)
    row = np.sqrt(dfints.nkpts * constant) * np.eye(dfints.nmo)
    factors[0] = np.stack([np.concatenate([block, row[None]])
                           for block in factors[0]])
    return PBCDFIntegrals(factors, dfints.kconserv_pair, dfints.mo_energy,
                          dfints.mo_occ, dfints.kpts, cell=dfints.cell)


def _hartree_fock_response(dfints, energies):
    bare = [np.eye(block.shape[1]) for block in dfints.L]
    return build_bse_matrices(dfints, 0, bare, mo_energy=energies)


def test_a_constant_in_both_places_moves_no_excitation(lattice):
    assert np.array_equal(lattice.kconserv_pair[0], np.arange(4))
    constant = 0.1
    shifted, eps = _with_constant(lattice, constant), lattice.mo_energy
    a, b = _hartree_fock_response(lattice, eps)
    moved = eps + _exchange(shifted) - _exchange(lattice)
    np.testing.assert_allclose(moved[:, 0], eps[:, 0] - constant, atol=1e-12)
    np.testing.assert_allclose(moved[:, 1:], eps[:, 1:], atol=1e-12)
    both = _hartree_fock_response(shifted, moved)
    np.testing.assert_allclose(both[0], a, atol=1e-11)
    np.testing.assert_allclose(both[1], b, atol=1e-11)
    # in the attraction alone: every level moves down by the constant
    alone = _hartree_fock_response(shifted, eps)[0]
    np.testing.assert_allclose(np.linalg.eigvalsh(alone),
                               np.linalg.eigvalsh(a) - constant, atol=1e-11)


def test_what_has_no_lattice_head_is_refused():
    cell = _slab(30.0)
    with pytest.raises(ValueError, match='bare head'):
        slab_head_value(cell, KMESH, kappa=2.0, shape='lattice')
    with pytest.raises(ValueError, match='dimension=2'):
        lattice_head(_slab(30.0, dimension=3), KMESH)
    with pytest.raises(ValueError, match='cell height'):
        make_coulG_2d_head(_slab(60.0), KMESH, shape='lattice')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
