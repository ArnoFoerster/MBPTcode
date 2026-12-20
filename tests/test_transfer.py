"""Host <-> device block movement (src/Base/utils/transfer.py): PinnedPool and Prefetcher, run with numpy and with a
stand-in device module that logs its streams and events, and on a GPU with CuPy streams (skipped without one).

Gates:
  * PinnedPool lends a buffer of the asked shape, reuses a given-back buffer that fits (the smallest), refuses a
    second give-back, counts held / in-use / peak bytes, pins on a GPU (Device.pinned_empty) and hands CuPy's pinned
    blocks back on release;
  * Prefetcher returns every block bit for bit in the read order, refuses a key out of order or after the last;
    on 'cpu' it is fetch itself;
  * on a device: at most `depth` blocks are fetched ahead of the one handed out; the compute stream waits for a
    block's copy event before the block is handed out; a device slot is overwritten only after the copy stream has
    waited for the compute work that read its previous block; close() gives every staging buffer back.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.Base.utils.device import Device, NumPyStandIn  # noqa: E402
from src.Base.utils.transfer import PinnedPool, Prefetcher  # noqa: E402


class _Event:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def synchronize(self):
        self.log.append(('sync', self.name))


class _Stream:
    def __init__(self, log, name):
        self.log, self.name, self.n = log, name, 0

    def record(self):
        self.n += 1
        ev = _Event(self.log, f'{self.name}{self.n}')
        self.log.append(('record', ev.name))
        return ev

    def wait_event(self, ev):
        self.log.append(('wait', self.name, ev.name))

    def synchronize(self):
        self.log.append(('stream_sync', self.name))


class StreamingStandIn(NumPyStandIn):
    """NumPyStandIn with streams and events that log what they are asked to do."""

    def __init__(self):
        super().__init__()
        self.log = []
        compute = _Stream(self.log, 'compute')
        self.cuda.Stream = lambda non_blocking=False: _Stream(self.log, 'copy')
        self.cuda.get_current_stream = lambda: compute

    @staticmethod
    def empty(shape, dtype=np.float64):
        return np.empty(shape, dtype)


def test_pinned_pool_reuses_and_counts():
    pool = PinnedPool(Device('cpu', np))
    a = pool.empty((4, 5))
    assert a.shape == (4, 5) and a.dtype == np.float64 and pool.nbytes_in_use == 160
    big = pool.empty((100,))
    pool.give_back(a)
    pool.give_back(big)
    with pytest.raises(ValueError, match='not lent'):
        pool.give_back(a)
    b = pool.empty((3, 3))                       # 72 bytes: the 160-byte buffer, the smallest that fits
    assert pool.nbytes_in_use == 160 and pool.nbytes_held == 960 and pool.peak == 960
    pool.give_back(b)
    pool.release()
    assert pool.nbytes_held == 0


def test_pinned_pool_pins_on_a_device_and_releases_cupys_blocks():
    xp = NumPyStandIn()
    pool = PinnedPool(Device('gpu', xp))
    a = pool.empty((10,))
    assert xp.cuda.pinned_bytes == 80
    pool.give_back(a)
    pool.release()
    assert xp.get_default_pinned_memory_pool().freed == 1


def _blocks(n, seed=1):
    g = np.random.default_rng(seed)
    # blocks of different sizes and a strided one: what the caller's fetch may hand back
    out = {k: g.standard_normal((3 + k % 2, 4, 5)) for k in range(n)}
    out[2] = out[2][:, ::2, :]
    return out


def test_prefetcher_on_cpu_is_fetch_in_order():
    blocks = _blocks(4)
    pre = Prefetcher(Device('cpu', np), blocks.__getitem__, range(4))
    for k in range(4):
        assert pre.get(k) is blocks[k]
    with pytest.raises(ValueError, match='after the last'):
        pre.get(0)
    pre = Prefetcher(Device('cpu', np), blocks.__getitem__, range(4))
    with pytest.raises(ValueError, match='out of order'):
        pre.get(1)


@pytest.mark.parametrize('depth', [1, 2])
def test_prefetcher_on_a_device_orders_copies_and_reuse(depth):
    xp = StreamingStandIn()
    blocks = _blocks(6)
    fetched = []

    def fetch(k):
        fetched.append(k)
        return blocks[k]

    pool = PinnedPool(Device('gpu', xp))
    pre = Prefetcher(Device('gpu', xp), fetch, range(6), depth=depth, pool=pool)
    assert fetched == list(range(depth))
    for k in range(6):
        x = pre.get(k)
        assert np.array_equal(x, blocks[k]) and x.shape == blocks[k].shape
        assert fetched == list(range(min(6, k + 1 + depth)))         # never more than depth ahead
        # the block handed out has its copy event waited for by the compute stream
        waits = [e for e in xp.log if e[0] == 'wait' and e[1] == 'compute']
        assert waits, 'compute stream never waited for a copy'
    log = xp.log
    # every copy into a reused slot is preceded by the copy stream waiting for the read of the slot's last block
    reads = [e[1] for e in log if e[0] == 'record' and e[1].startswith('compute')]
    copy_waits = [e[2] for e in log if e[0] == 'wait' and e[1] == 'copy']
    assert len(reads) == 5 and copy_waits == reads[:6 - depth - 1]
    with pytest.raises(ValueError, match='after the last'):
        pre.get(0)
    pre.close()
    assert pool.nbytes_in_use == 0


def test_prefetcher_on_gpu():
    """Real CuPy streams (GPU gate): every block arrives bit for bit while the compute stream works on the one
    before, and a sum over all blocks equals the host one."""
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no visible device
        pytest.skip('no CUDA device')
    dev = Device('gpu', cupy)
    g = np.random.default_rng(7)
    blocks = {k: g.standard_normal((40 + k % 3, 64, 64)) for k in range(12)}
    blocks[5] = blocks[5][:, ::2, :]
    for depth in (1, 3):
        pre = Prefetcher(dev, blocks.__getitem__, range(12), depth=depth)
        sums = []
        for k in range(12):
            x = pre.get(k)
            y = x @ x.transpose(0, 2, 1)             # compute-stream work on the block while the next ones copy
            sums.append(float(cupy.asnumpy(y).sum()))
            assert np.array_equal(cupy.asnumpy(x), blocks[k])
        pre.close()
        ref = [float((b @ b.transpose(0, 2, 1)).sum()) for b in (blocks[k] for k in range(12))]
        assert np.allclose(sums, ref, rtol=1e-12, atol=0)
