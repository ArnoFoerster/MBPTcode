"""The distributed ISDF-K handle lets go of its interaction rows and builds
them again on the next exchange request (`DistributedISDFJK.release_kernels`,
`release_interaction_kernels`), as the excited-state force does before its
reverse pass, which asks the mean field for no exchange.

- after the release no interaction row is held, the fit is kept;
- the K and long-range K made after it are the ones made before it, bit for
  bit, on every rank (water/cc-pVDZ LRC-wPBEh, 2 and 3 simulated ranks);
- a mean field without a distributed handle is left as it is.

Run: python -m pytest tests/test_isdf_kernel_release.py
"""
import numpy as np
import pytest

from src.Base.factorization.distributed_isdf_jk import (
    distributed_isdf_jk, release_interaction_kernels)
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER
from tests.test_distributed_isdf_scf import OMEGA, TILE, fixed_density, fresh


@pytest.mark.parametrize('size', [2, 3])
def test_k_after_the_release_is_the_k_before(size):
    serial = fresh(WATER, 'lrc-wpbeh')
    serial.kernel()
    dm = fixed_density(serial)
    mfs = [fresh(WATER, 'lrc-wpbeh') for _ in range(size)]

    def one(comm):
        mine = mfs[comm.Get_rank()]
        handle = distributed_isdf_jk(mine, comm, tile=TILE)
        before = (handle.get_jk(dm, with_j=False)[1],
                  handle.get_jk(dm, with_j=False, omega=OMEGA)[1])
        held = sorted(k for k in handle.held_bytes() if 'interaction' in k)
        assert release_interaction_kernels(mine) is handle
        gone = [k for k in handle.held_bytes() if 'interaction' in k]
        kept = handle.MT is not None and handle.X is not None
        after = (handle.get_jk(dm, with_j=False)[1],
                 handle.get_jk(dm, with_j=False, omega=OMEGA)[1])
        handle.release()
        return before, after, held, gone, kept

    for before, after, held, gone, kept in run_simulated(one, size):
        assert len(held) == 2 and gone == [] and kept
        for b, a in zip(before, after):
            np.testing.assert_array_equal(a, b)


def test_a_mean_field_without_the_handle_is_left_alone():
    mf = fresh(WATER, 'lrc-wpbeh')
    with_df = mf.with_df
    assert release_interaction_kernels(mf) is with_df
