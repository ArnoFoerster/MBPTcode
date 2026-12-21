"""Host <-> device movement of large blocks for the device coupled-cluster codes, on a `Device`
(src/Base/utils/device.py):

    pool = PinnedPool(dev)                       # page-locked host buffers, reused by size
    h = pool.empty((o, v, v, v))                 # ... filled, used ...
    pool.give_back(h)
    pool.release()                               # unused page-locked memory back to the system

    pre = Prefetcher(dev, fetch, keys, depth=1)  # fetch(key): the host block of `key`; keys: the read order
    for key in keys:
        x = pre.get(key)                         # on the device; the next `depth` blocks are already on their way
        work(x)                                  # x is valid until the next get
    pre.close()

Prefetcher: each block is staged into a page-locked buffer of the pool (one host copy) and copied to the device on a
copy stream; the stream that calls `get` waits for that copy's event before it uses the block. A device buffer is
written again only after the work queued on the compute stream before the next `get` (the last reader of its block)
is done, and a page-locked buffer only after its copy has finished. The bytes arrive unchanged: anything computed from
them is bit for bit what the same work on a whole device array gives. On 'cpu' `get(key)` is `fetch(key)`.
"""
import numpy as np


def _module_has_streams(xp):
    return hasattr(xp, 'cuda') and hasattr(xp.cuda, 'Stream')


def _copy_to_device(dst, src, stream):
    """dst (device) = src (page-locked host) on `stream` (asynchronous on CuPy)."""
    if hasattr(dst, 'set'):
        dst.set(src, stream=stream)
    else:                                   # a stand-in module's numpy "device" array
        np.copyto(dst, src)


class PinnedPool:
    """Host buffers for one Device, reused by size: page-locked on a GPU (`Device.pinned_empty`), numpy.empty on
    'cpu'. `empty` lends a buffer of at least the asked bytes (the smallest free one that fits, else a new one) as an
    array of the asked shape; `give_back` returns it; `release` drops every buffer not lent and hands CuPy's cached
    page-locked blocks back to the system."""

    def __init__(self, device):
        self.device = device
        self._free = []                 # flat uint8 buffers
        self._lent = {}                 # id(view) -> (view, buffer)
        self.peak = 0

    @property
    def nbytes_in_use(self):
        return sum(b.nbytes for _, b in self._lent.values())

    @property
    def nbytes_held(self):
        return self.nbytes_in_use + sum(b.nbytes for b in self._free)

    def empty(self, shape, dtype=np.float64):
        dtype = np.dtype(dtype)
        n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        fit = [b for b in self._free if b.nbytes >= n]
        if fit:
            buf = min(fit, key=lambda b: b.nbytes)
            self._free.remove(buf)
        else:
            buf = self.device.pinned_empty((max(n, 1),), np.uint8)
        view = buf[:n].view(dtype).reshape(shape)
        self._lent[id(view)] = (view, buf)
        self.peak = max(self.peak, self.nbytes_held)
        return view

    def give_back(self, a):
        item = self._lent.pop(id(a), None)
        if item is None:
            raise ValueError('this array was not lent by this pool (or was given back already)')
        self._free.append(item[1])

    def release(self):
        self._free = []
        if self.device.on_gpu:
            self.device.xp.get_default_pinned_memory_pool().free_all_blocks()


class Prefetcher:
    """Device copies of the host blocks `fetch(key)` for the keys in the order `keys`, `depth` blocks ahead (module
    docstring). `get` must be called with the keys in that order (refused otherwise); its result is valid until the
    next `get`. `pool`: the PinnedPool to stage through (default a new one of `device`)."""

    def __init__(self, device, fetch, keys, depth=1, pool=None):
        if depth < 1:
            raise ValueError('depth must be at least 1')
        self.device, self.fetch, self.keys, self.depth = device, fetch, list(keys), int(depth)
        self.pos = 0
        self.gpu = device.on_gpu
        if not self.gpu:
            return
        xp = device.xp
        if not _module_has_streams(xp):
            raise ValueError('the device module has no streams')
        self.xp = xp
        self.pool = PinnedPool(device) if pool is None else pool
        self.stream = xp.cuda.Stream(non_blocking=True)
        nslot = self.depth + 1
        self.dev = [None] * nslot           # flat device buffers
        self.host = [None] * nslot          # page-locked staging views
        self.copied = [None] * nslot        # event: the slot's copy finished
        self.read = [None] * nslot          # event: the compute work that read the slot's last block finished
        self.view = {}                      # key index -> device view
        self.issued = 0
        for _ in range(min(self.depth, len(self.keys))):
            self._issue()

    def _issue(self):
        i = self.issued
        s = i % len(self.dev)
        src = np.asarray(self.fetch(self.keys[i]))
        if self.copied[s] is not None:
            self.copied[s].synchronize()            # the staging buffer's previous copy is done
        if self.host[s] is not None and self.host[s].nbytes < src.nbytes:
            self.pool.give_back(self.host[s])
            self.host[s] = None
        if self.host[s] is None:
            self.host[s] = self.pool.empty((src.nbytes,), np.uint8)
        stage = self.host[s][:src.nbytes].view(src.dtype).reshape(src.shape)
        np.copyto(stage, src)
        if self.read[s] is not None:
            self.stream.wait_event(self.read[s])    # the block it replaces has been read
        if self.dev[s] is None or self.dev[s].nbytes < src.nbytes:
            self.stream.synchronize()
            self.dev[s] = self.xp.empty((src.nbytes,), dtype=np.uint8)
        view = self.dev[s][:src.nbytes].view(src.dtype).reshape(src.shape)
        _copy_to_device(view, stage, self.stream)
        self.copied[s] = self.stream.record()
        self.view[i] = view
        self.issued += 1

    def get(self, key):
        if self.pos >= len(self.keys):
            raise ValueError(f'get({key!r}) after the last key of the read order')
        if key != self.keys[self.pos]:
            raise ValueError(f'get({key!r}) out of order: the read order has {self.keys[self.pos]!r} next')
        i = self.pos
        self.pos += 1
        if not self.gpu:
            return self.fetch(key)
        compute = self.xp.cuda.get_current_stream()
        if i > 0:                                   # the block handed out last is no longer read after this point
            self.read[(i - 1) % len(self.dev)] = compute.record()
        while self.issued < min(i + 1 + self.depth, len(self.keys)):
            self._issue()
        compute.wait_event(self.copied[i % len(self.dev)])
        return self.view.pop(i)

    def close(self):
        """Wait for every copy and give the staging buffers back to the pool."""
        if not self.gpu:
            return
        self.stream.synchronize()
        for k, h in enumerate(self.host):
            if h is not None:
                self.pool.give_back(h)
                self.host[k] = None
        self.dev = [None] * len(self.dev)
