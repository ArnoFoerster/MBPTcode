"""The bare q = 0 constant of an insulating slab
(`pbc_smallq.lattice_head`), and the integrals of a slab that hold it
(`pbc_slab_limit.make_coulG_slab`).

* It is the lattice sum of 1/r: 3.9003/sqrt(area) for a square mesh and
  3.9210/sqrt(area) for a hexagonal one, at any cell height; the average over
  the mini-Brillouin zone at the origin misses a tenth of it.
* Integrals of the slab kernel hold the exchange that one-shot G0W0 takes for that
  kernel: pyscf's with exxdiv='ewald' and what the kernel changes for z != z'.
* A constant in the exchange and in the electron-hole attraction leaves the
  excitations where they are; in one of the two it moves every one of them.
* The default levels of the k-point BSE hold what the integrals hold: the mean
  field's own with the slab kernel, without the constant for pyscf's. Every
  builder says what its integrals hold; those of a reaction field, integrals that
  say nothing and a fit with negative-metric functions are refused.
* Refused: a screened lattice head, a three-dimensional cell.

Run: python tests/test_pbc_lattice_head.py, or under pytest.
"""
import copy
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf, tools

from src.SingleReference.Periodic.pbc_bse_operator import (KPointBSE, mean_field_levels,
                                                           zero_transfer_constant)
from src.SingleReference.Periodic.pbc_casida import build_bse_matrices
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG, exchange_factors_at_zero
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_rpa import EVEN_TEMPERED, make_auxcell, ri_rpa_ecorr
from src.SingleReference.Periodic.pbc_self_energy import get_exchange_minus_vxc
from src.SingleReference.Periodic.pbc_slab_limit import make_coulG_slab
from src.SingleReference.Periodic.pbc_smallq import (inplane_cell_area,
                                                     lattice_head,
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


@pytest.fixture(scope='module')
def lattice(slab):
    return build_dfintegrals_coulG(slab, make_coulG_slab(slab.cell, KMESH))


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
    # Sigma_x of the slab kernel less that inside the mean field ('ewald'): the images
    # of the k-mesh for z != z', about 4.5 <(z - z')^2>/(N A)^(3/2)
    images = get_exchange_minus_vxc(slab, coulG_fn=make_coulG_slab(slab.cell, KMESH)).value[:, 0]
    assert np.all(images < -5e-4) and np.all(images > -1e-2)
    # the largest deviation of the fit is 0.23 mHa in this basis: 0.15 mHa from the
    # plane-wave sum against pyscf's exchange matrix, 0.07 mHa from the auxiliary functions
    np.testing.assert_allclose(_exchange(lattice)[:, 0], want + images, atol=5e-4)


def test_the_default_levels_hold_the_constant_of_the_integrals(slab, lattice):
    madelung = tools.madelung(slab.cell, slab.kpts)
    assert zero_transfer_constant(lattice) == pytest.approx(madelung, abs=1e-10)
    np.testing.assert_allclose(mean_field_levels(lattice), slab.mo_energy, atol=1e-4)
    want = np.array(slab.mo_energy)
    # pyscf's own kernel, G = 0 as with exxdiv=None
    bare = PBCDFIntegrals(lattice.L, lattice.kconserv_pair, lattice.mo_energy,
                          lattice.mo_occ, lattice.kpts, cell=slab.cell, mf=slab)
    with pytest.raises(ValueError, match='do not say which Coulomb kernel'):
        mean_field_levels(bare)
    bare.coulG_fn = lambda cell, q, g: tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=g)
    want[:, 0] += madelung
    np.testing.assert_allclose(mean_field_levels(bare), want, atol=1e-4)


def test_integrals_with_an_environment_say_what_they_hold(slab, lattice):
    kernel = make_coulG_slab(slab.cell, KMESH)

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
    out = PBCDFIntegrals(factors, dfints.kconserv_pair, dfints.mo_energy,
                         dfints.mo_occ, dfints.kpts, cell=dfints.cell)
    out.zero_exchange = dfints.zero_exchange
    return out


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


def _operator(dfints, mf, spin):
    """The matrix of `KPointBSE` over the pairs of bands, with the bare interaction as W."""
    pairs = SimpleNamespace(shapes=[(int(n), dfints.nmo - int(n)) for n in dfints.nocc], mo_coeff=mf.mo_coeff,
                            nocc=int(dfints.nocc.sum()), nvir=int((dfints.nmo - dfints.nocc).sum()),
                            n_ov=int((dfints.nocc * (dfints.nmo - dfints.nocc)).sum()), real_matrix=lambda a: a,
                            against_time_reversal=np.zeros_like)
    bare = [np.eye(block.shape[1]) for block in dfints.L]
    return KPointBSE.from_integrals(dfints, pairs, energies=dfints.mo_energy, screening=bare, spin=spin).dense


def _exchange_on_the_grid(mf):
    """(2/N) (a i|j b) of all pairs at zero total momentum: pyscf's own kernel at q = 0, on
    products of orbitals that have no charge, summed over the plane waves of the cell."""
    cell = mf.cell
    coords = cell.get_uniform_grids(cell.mesh)
    Gv, rho = cell.get_Gv(cell.mesh), []
    for k, c in zip(mf.kpts, mf.mo_coeff):
        phi = cell.pbc_eval_gto('GTOval', coords, kpt=k) @ c
        products = phi[:, :1].conj() * phi[:, 1:]
        rho += [cell.vol / len(coords) * tools.fft(p, cell.mesh) for p in products.T]
    rho = np.array(rho)
    assert np.abs(rho[:, 0]).max() < 1e-3                     # G = 0 comes first
    return 2.0 / len(mf.kpts) / cell.vol * (rho.conj() * tools.get_coulG(cell, k=np.zeros(3), mesh=cell.mesh, Gv=Gv)) @ rho.T


def _with_exchange(dfints, factors):
    out = copy.copy(dfints)
    out.zero_exchange = factors
    return out


def test_the_singlets_have_the_exchange_of_one_transfer(slab, lattice):
    """Excitation energies of the Bethe-Salpeter equation at zero total momentum. The factors
    for sums over the k-mesh would lower an exciton with a dipole along the normal by some
    tenths of an eV on this mesh, and by half as much on one twice as fine.

    The fit projects the products of orbitals in the metric of the interaction. So it can only
    make 2v too small, and with it every singlet too low. The default fitting basis, made from the
    orbital basis, has to give the singlets of the exchange on the grid. 'weigend' is made for the
    Coulomb energy, with one p and one d shell on hydrogen, and does not."""
    triplet = _operator(lattice, slab, 'triplet')
    want = np.linalg.eigvalsh(triplet + _exchange_on_the_grid(slab))

    def fitted(basis):
        return exchange_factors_at_zero(slab.cell, make_auxcell(slab.cell, basis), np.asarray(slab.mo_coeff),
                                        np.asarray(slab.kpts), lattice.coulG_fn)

    def singlets(factors):
        return np.linalg.eigvalsh(_operator(_with_exchange(lattice, factors), slab, 'singlet'))

    assert lattice.fit['auxbasis'] == EVEN_TEMPERED
    np.testing.assert_allclose(fitted(EVEN_TEMPERED), lattice.zero_exchange, atol=1e-10)
    default, smaller, summed = (singlets(x) for x in (lattice.zero_exchange, fitted('weigend'), None))
    np.testing.assert_allclose(_operator(_with_exchange(lattice, None), slab, 'triplet'), triplet, atol=1e-10)
    print(f'  largest deviation {np.abs(default - want).max():.2e} Ha, with weigend {(smaller - want).min():.2e} to '
          f'{(smaller - want).max():.2e}, by the kernel for sums {(summed - default).min():.2e} Ha')
    assert np.abs(default - want).max() < 1e-3
    assert (smaller - want).max() < 1e-4 and (smaller - want).min() < -5e-3
    assert (summed - default).min() < -5e-3


def test_the_surroundings_do_not_change_the_exchange_of_one_transfer(slab, lattice):
    """A uniform layer of dipoles has no field outside: beside a dielectric the exchange at zero
    total momentum is that of the slab alone, but for the plane waves along it, which end
    before they reach the dielectric."""
    beside = build_dfintegrals_screened(slab, SlabDielectricEnvironment(
        slab.cell, eps_top=4.0, eps_bot=1.0, z_center=0.0, z_half_width=8.0, allow_static_eps=True))
    alone, there = (_operator(d, slab, 'singlet') - _operator(d, slab, 'triplet') for d in (lattice, beside))
    for_sums = copy.copy(beside)
    for_sums.zero_exchange = None
    moved = _operator(for_sums, slab, 'singlet') - _operator(for_sums, slab, 'triplet') - alone
    print(f'  largest change {np.abs(there - alone).max():.1e} Ha, with the kernel for sums {np.abs(moved).max():.1e} Ha')
    assert np.abs(there - alone).max() < 1e-4 < 1e-3 < np.abs(moved).max()


def test_a_kernel_of_another_mesh_is_refused_by_every_builder(slab, lattice):
    other = make_coulG_slab(slab.cell, [3, 3, 1])
    calls = [lambda: build_dfintegrals_coulG(slab, other),
             lambda: build_dfintegrals_coulG(slab, other, check_support=False),
             lambda: ri_rpa_ecorr(slab, coulG_fn=other, nw=4),
             lambda: build_isdf_kpts(slab.cell, slab.mo_coeff, slab.kpts, 40, coulG_fn=other),
             lambda: get_exchange_minus_vxc(slab, coulG_fn=other)]
    held = copy.copy(lattice)
    held.coulG_fn = other
    taller = make_coulG_slab(_slab(36.0), KMESH)
    with pytest.raises(ValueError, match='its height included'):
        build_dfintegrals_coulG(slab, taller)
    for call in calls + [lambda: zero_transfer_constant(held)]:
        with pytest.raises(ValueError, match='made for a 3x3x1 k-mesh'):
            call()


def test_what_has_no_lattice_head_is_refused():
    cell = _slab(30.0)
    with pytest.raises(ValueError, match='bare head'):
        slab_head_value(cell, KMESH, kappa=2.0, shape='lattice')
    with pytest.raises(ValueError, match='dimension=2'):
        lattice_head(_slab(30.0, dimension=3), KMESH)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
