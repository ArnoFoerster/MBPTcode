"""The device layer (src.Base.utils.device): one Device from the run's Numerics.

  1. 'cpu' (the default) is NumPy and copies nothing: to_device and to_host
     hand the array back, pinned_empty is numpy.empty, release does nothing,
     the identity is 'cpu'.
  2. An unknown layout.device is refused; 'gpu' without CuPy or a GPU is
     refused (DeviceUnavailable), never run on the host instead.
  3. The 'gpu' branches on the NumPy stand-in: copies counted both ways, a
     copy into a given (pinned) buffer, pinned host memory allocated through
     the backend, a stage releasing both memory pools at its end and on an
     error, the rank's GPU picked by its local index modulo the GPUs seen,
     the identity naming the device.
  4. fixed_order_sum: within a few ulp of the correctly rounded sum, the
     same bits on every call, and independent of how the elements reach it
     (a copy, a view, another shape of the same elements in the same order);
     empty arrays, a remainder below one block, whole blocks.
  5. tests/pins.py on_device: inside it on a GPU a recorded pin is read
     under the cross-BLAS bars (the device joins the identity); on the host,
     and after the block, the identity is the host's.
  6. The helpers every device path shares: get_array_module / to_host /
     to_device / is_device_array tell a CuPy array by its type alone
     (collectives, cc3.triples_kernels and diagonalization read the same
     ones), and free_bytes reads the device's free memory plus the pool's
     unused blocks; ee_ri_fold_device hands the blocks back first, so its
     reading is the device's free memory.

With CuPy and a GPU the same sums run on the device: the bits of a
fixed-order sum are the same on every call, and agree with the host's to a
few ulp.
"""
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import DEVICE_SUM_BLOCK
from src.Base.numerics.numerics import Numerics
from src.Base.utils import device as dv
from tests import pins

ON_GPU = Numerics(layout={'device': 'gpu'})


def test_cpu_device_is_numpy_and_copies_nothing():
    dev = dv.device_of(None)
    assert dev.name == 'cpu' and dev.xp is np and not dev.on_gpu
    a = np.arange(6.0).reshape(2, 3)
    assert dev.to_device(a) is a and dev.to_host(a) is a
    out = dev.pinned_empty((2, 3))
    assert type(out) is np.ndarray and out.shape == (2, 3)
    assert dev.to_host(a, out=out) is out and np.array_equal(out, a)
    with dev.stage('nothing'):
        pass
    assert dev.identity() == 'cpu'
    assert dev.bytes_up == dev.bytes_down == 0
    assert dv.device_of(Numerics(layout={'device': 'cpu'})).name == 'cpu'


def test_unknown_or_missing_device_is_refused(monkeypatch):
    with pytest.raises(ValueError, match='layout.device'):
        dv.device_of(Numerics(layout={'device': 'tpu'}))
    monkeypatch.setattr(dv, 'cupy_module', lambda: None)
    with pytest.raises(dv.DeviceUnavailable, match='CuPy'):
        dv.device_of(ON_GPU)
    with pytest.raises(dv.DeviceUnavailable, match='no GPU'):
        dv.device_of(ON_GPU, backend=dv.NumPyStandIn(count=0))


def test_gpu_branches_on_the_stand_in(monkeypatch):
    monkeypatch.setenv('SLURM_LOCALID', '3')
    backend = dv.NumPyStandIn(count=2)
    dev = dv.device_of(ON_GPU, backend=backend)
    assert dev.on_gpu and dev.index == 1 and backend.cuda.current == 1
    a = np.arange(12.0).reshape(3, 4)
    d = dev.to_device(a)
    assert d is not a and np.array_equal(d, a) and dev.bytes_up == a.nbytes
    buf = dev.pinned_empty((3, 4))
    assert backend.cuda.pinned_bytes == a.nbytes and buf.shape == (3, 4)
    assert dev.to_host(d, out=buf) is buf and np.array_equal(buf, a)
    h = dev.to_host(d)
    assert h is not d and np.array_equal(h, a) and dev.bytes_down == 2 * a.nbytes
    with dev.stage('one'):
        pass
    with pytest.raises(RuntimeError, match='inside'):
        with dev.stage('two'):
            raise RuntimeError('inside')
    assert backend.get_default_memory_pool().freed == 2
    assert backend.get_default_pinned_memory_pool().freed == 2
    assert backend.cuda.synchronized == 2
    assert dev.identity().startswith('NumPy stand-in, 1 multiprocessors')
    assert 'CuPy stand-in' in dev.identity()


def test_local_rank_reads_the_first_variable_set(monkeypatch):
    for name in dv.LOCAL_RANK_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert dv.local_rank() == 0
    monkeypatch.setenv('OMPI_COMM_WORLD_LOCAL_RANK', '2')
    assert dv.local_rank() == 2
    monkeypatch.setenv('SLURM_LOCALID', '5')
    assert dv.local_rank() == 5


@pytest.mark.parametrize('n', [0, 1, 7, DEVICE_SUM_BLOCK - 1, DEVICE_SUM_BLOCK,
                               DEVICE_SUM_BLOCK + 1, 3 * DEVICE_SUM_BLOCK + 5])
def test_fixed_order_sum(n):
    rng = np.random.default_rng(n)
    a = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4, n)
    s = dv.fixed_order_sum(a)
    assert isinstance(s, float)
    exact = math.fsum(a.tolist())
    scale = max(np.abs(a).sum(), 1.0)
    assert abs(s - exact) <= 8 * np.finfo(float).eps * scale
    assert all(dv.fixed_order_sum(a) == s for _ in range(5))
    assert dv.fixed_order_sum(a.copy()) == s
    if n % 4 == 0 and n:
        assert dv.fixed_order_sum(a.reshape(-1, 4)) == s
    padded = np.zeros(2 * n)
    padded[::2] = a
    assert dv.fixed_order_sum(padded[::2]) == s
    assert dv.Device('cpu', np).fixed_order_sum(a) == s


def test_pins_read_a_gpu_run_under_the_cross_blas_bars():
    host = pins.blas_identity()
    assert 'device' not in host
    gpu = dv.device_of(ON_GPU, backend=dv.NumPyStandIn())
    with pins.on_device(gpu):
        inside = pins.blas_identity()
        assert inside['device'] == gpu.identity()
        assert pins.pin_bar(host) == pins.class_bar('energy')
        assert pins.pin_bar(host, quantity='gradient') == pins.class_bar('gradient')
    assert pins.blas_identity() == host and pins.pin_bar(host) == 0.0
    with pins.on_device(dv.device_of(None)):
        assert pins.blas_identity() == host


@pytest.mark.skipif(dv.cupy_module() is None, reason='CuPy or a GPU is missing')
def test_fixed_order_sum_on_the_gpu():
    dev = dv.device_of(ON_GPU)
    rng = np.random.default_rng(7)
    for n in (1, DEVICE_SUM_BLOCK + 3, 1 << 20):
        a = rng.standard_normal(n)
        d = dev.to_device(a)
        s = dev.fixed_order_sum(d)
        assert all(dev.fixed_order_sum(d) == s for _ in range(20))
        assert abs(s - math.fsum(a.tolist())) <= 8 * np.finfo(float).eps * np.abs(a).sum()
        buf = dev.pinned_empty(a.shape)
        assert np.array_equal(dev.to_host(d, out=buf), a)
    with dev.stage('release'):
        dev.to_device(np.ones(1 << 20))
    assert dev.identity() != 'cpu'


class _CupyLike:
    """An object whose type CuPy would own: `get` is the copy to the host."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def get(self):
        return self.a.copy()


_CupyLike.__module__ = 'cupy._core.core'


def test_the_shared_helpers_tell_a_device_array_by_its_type():
    from src.Base.utils.parallel import collectives
    from src.SingleReference.CC.cc3 import triples_kernels
    a = np.arange(3.0)
    assert dv.get_array_module(a) is np and not dv.is_device_array(a)
    assert dv.to_host(a) is a and dv.to_host([1, 2]) == [1, 2]
    assert dv.to_device(a) is a
    d = _CupyLike(a)
    assert dv.is_device_array(d) and triples_kernels.is_cupy(d)
    h = dv.to_host(d)
    assert isinstance(h, np.ndarray) and np.array_equal(h, a) and h is not d.a
    assert (collectives.get_array_module, collectives.to_host, collectives.to_device) == (
        dv.get_array_module, dv.to_host, dv.to_device)


def test_free_bytes_counts_the_pools_unused_blocks():
    xp = dv.NumPyStandIn()
    xp.cuda.runtime.memGetInfo = lambda: (5 * 2 ** 30, 8 * 2 ** 30)
    assert dv.free_bytes(xp) == 5 * 2 ** 30
    xp.get_default_memory_pool().free_bytes = lambda: 2 ** 20
    assert dv.free_bytes(xp) == 5 * 2 ** 30 + 2 ** 20


def test_the_folded_adc2_reads_free_memory_after_handing_the_blocks_back():
    from src.SingleReference.ADC.eeADC import ee_ri_fold_device
    xp = dv.NumPyStandIn()
    xp.cuda.runtime.memGetInfo = lambda: (3 * 2 ** 30, 8 * 2 ** 30)
    dev = dv.device_of(ON_GPU, backend=xp)
    assert ee_ri_fold_device.free_bytes(dev) == 3 * 2 ** 30
    assert xp.get_default_memory_pool().freed == 1


def test_the_eigensolver_looks_for_cupy_as_the_device_layer_does():
    from src.Base.utils.linear_algebra import diagonalization
    assert (diagonalization._cupy() is None) == (dv.cupy_module() is None)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
