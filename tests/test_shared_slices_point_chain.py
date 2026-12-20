"""A mean field converged on another's distributed slices differentiates the
fit those slices hold.

Two mean fields at one geometry share one distributed ISDF-K SCF's slices
(`distributed_df.share_distributed`, as a scheme-B state model's at a
minimum). The second never places its own grid, so the exchange skeleton of
its force (`isdf_derivatives._exchange_rows_fit`) must take the pivoted
points of the AO-product fit, not the unpivoted parent cloud: otherwise a
coupling's fit adjoint contracts the fit's points through another point
chain and fails (or lands on the wrong atoms).

Water/cc-pVDZ PBE0 on the AO-product ISDF-K fit at its default pivot count,
two simulated ranks.
"""
import warnings

import numpy as np
from pyscf import dft, gto

from src.Base.factorization.distributed_df import (distributed_mean_field,
                                                   release_distributed,
                                                   share_distributed)
from src.Base.factorization.distributed_isdf_jk import distributed_isdf_jk
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.pyscf.pyscf_interface import exchange_channels
from src.gradients.ao_product_fit_adjoint import exchange_skeleton
from src.gradients.isdf_adjoint_pieces import point_layout
from src.gradients.isdf_derivatives import _exchange_rows_fit
from src.gradients.isdf_mean_field import isdf_jk_with_force
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.pins import assert_same

TILE = 64


def make():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = dft.RKS(mol, xc='pbe0')
    mf = isdf_jk_with_force(mf, auxbasis='cc-pvdz-ri', counts=g1(mf),
                            numerics=Numerics(isdf={'test_set': 'ao_products'}))
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-8
    return mf


def shared(forget_selection=False):
    """Per rank: (points of the first fit's key, of its chain; of the second
    mean field's key, of its chain; whether the chains are the same)."""
    firsts, seconds = [make() for _ in range(2)], [make() for _ in range(2)]

    def one(comm):
        first, second = firsts[comm.Get_rank()], seconds[comm.Get_rank()]
        distributed_isdf_jk(first, comm, tile=TILE)
        distributed_mean_field(first)
        share_distributed(first, second)
        if forget_selection:
            # a mean field handed the slices alone, its grid never placed
            second.with_df.selection = None
        key_a, chain_a = _exchange_rows_fit(first)[:2]
        key_b, chain_b = _exchange_rows_fit(second)[:2]
        # the replicated AO-product exchange skeleton at one density, on the
        # fit both stand on
        dm, channels = first.make_rdm1(), exchange_channels(first)
        skeletons = (exchange_skeleton(first, dm, None, 1.0, channels),
                     exchange_skeleton(second, dm, None, 1.0, channels))
        out = (len(key_a.coords), len(chain_a.owner), len(key_b.coords),
               len(chain_b.owner), key_a == key_b and chain_a.same(chain_b),
               skeletons)
        release_distributed(first)
        return out
    return run_simulated(one, 2)


def test_the_second_mean_field_takes_the_pivoted_points():
    for n_key_a, n_chain_a, n_key_b, n_chain_b, same, (g_a, g_b) in shared():
        assert n_key_a == n_chain_a == n_key_b == n_chain_b, (
            n_key_a, n_chain_a, n_key_b, n_chain_b)
        assert same
        assert_same(g_b, g_a, quantity='gradient', label='exchange skeleton')


def test_a_mean_field_that_places_its_grid_itself_lands_on_the_same_points():
    for n_key_a, n_chain_a, n_key_b, n_chain_b, same, (g_a, g_b) in shared(
            forget_selection=True):
        assert n_key_b == n_chain_b == n_key_a, (n_key_b, n_chain_b)
        assert same
        assert_same(g_b, g_a, quantity='gradient', label='exchange skeleton')


def test_the_unpivoted_cloud_differs_from_the_fit():
    """The case is one where the unpivoted tabulated cloud and the pivoted
    fit differ in size, so a chain on the cloud cannot pass for the fit's
    (at the default count the fit, pivoted from the denser parent, holds
    more points than the tabulated cloud)."""
    mf = make()
    pts, radii, origins = mf.with_df.place_grid()
    cloud = point_layout(mf.mol, radii, origins)[1]
    assert len(cloud) != len(pts) == len(mf.with_df.selection[1])
