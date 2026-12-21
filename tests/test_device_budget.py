"""One memory plan per run (src/Base/utils/device_budget.py), no device needed.

Gates:
  * minimums first; minimums that do not fit raise MemoryError with the table;
  * the rest of a pool goes to the requests that can grow in proportion to their weights, capped at max_units (a
    capped request's share goes to the others), with less than one unit of any growing request left over;
  * 'device' and 'pinned' are separate pools on a GPU and one host pool on 'cpu';
  * the plan depends only on the requests and the pools (request order does not matter); a request after plan() is
    refused; grow() stays within max_units and the pool's unplanned bytes;
  * fixed requests (unit_bytes 0) count with their base bytes and take no units; phases: requests of different
    phases are planned in the same bytes, requests of every phase once (the smallest of their phase plans), the peak
    is the largest phase; a too-small phase names itself;
  * from_device: a GPU's total memory and this rank's share of the job's host memory (host_free_gb / ranks on the
    node) times the fractions;
  * an EA-CC3 case whose intermediate Xo (o, v, v, v) is 152 GB on a 94 GB H100: planned with each peak inside its
    pool, in one phase and with the triples pass and the fold as two phases.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from src.Base.utils import device_budget as db  # noqa: E402
from src.Base.utils.device import Device, NumPyStandIn  # noqa: E402

GB = 10 ** 9


def test_minimums_first_and_refused_when_they_do_not_fit():
    b = db.DeviceBudget(10 * GB, 5 * GB)
    b.request('a', unit_bytes=3 * GB, min_units=2)
    b.request('b', unit_bytes=1 * GB, base_bytes=2 * GB, min_units=3)
    with pytest.raises(MemoryError, match=r'fixed 2.000 GB plus the minimum 9.000 GB \(1.000 GB short\)') as e:
        b.plan()
    assert 'fixed GB' in str(e.value) and 'unit GB' in str(e.value)


def test_weights_caps_and_leftover():
    b = db.DeviceBudget(100 * GB, 0)
    b.request('light', unit_bytes=GB, min_units=0, weight=1.0)
    b.request('heavy', unit_bytes=GB, min_units=0, weight=3.0)
    assert b.plan() == {'heavy': 75, 'light': 25}
    b = db.DeviceBudget(100 * GB, 0)
    b.request('capped', unit_bytes=GB, min_units=0, max_units=10, weight=3.0)
    b.request('rest', unit_bytes=GB, min_units=0, weight=1.0)
    b.request('coarse', unit_bytes=7 * GB, min_units=1, weight=1.0)
    plan = b.plan()
    assert plan['capped'] == 10
    left = 100 * GB - b.peak_bytes('device')
    assert 0 <= left < GB
    print(b.table())


def test_pools_separate_on_gpu_and_shared_on_cpu():
    b = db.DeviceBudget(10 * GB, 20 * GB)
    b.request('dev', unit_bytes=GB, min_units=0)
    b.request('host', unit_bytes=GB, min_units=0, where='pinned')
    assert b.plan() == {'dev': 10, 'host': 20}
    b = db.DeviceBudget(10 * GB, 0, shared=True)
    b.request('dev', unit_bytes=GB, min_units=0)
    b.request('host', unit_bytes=GB, min_units=0, where='pinned')
    assert b.plan() == {'dev': 5, 'host': 5} and b.peak_bytes('pinned') == b.peak_bytes('device') == 10 * GB
    with pytest.raises(ValueError, match='where='):
        b.peak_bytes('disk')


def test_plan_is_order_free_and_fixed_after_planning():
    reqs = [('x', dict(unit_bytes=3 * GB, min_units=1, weight=2.0)), ('y', dict(unit_bytes=5 * GB, min_units=0)),
            ('z', dict(unit_bytes=GB, base_bytes=GB, min_units=1, max_units=4))]
    plans = []
    for order in (reqs, reqs[::-1]):
        b = db.DeviceBudget(50 * GB, 0)
        for n, kw in order:
            b.request(n, **kw)
        plans.append(b.plan())
    assert plans[0] == plans[1]
    with pytest.raises(RuntimeError, match='after plan'):
        b.request('late', unit_bytes=GB)
    free = 50 * GB - b.peak_bytes('device')
    with pytest.raises(ValueError, match='beyond max_units'):
        b.grow('z', 1)
    assert free < 3 * GB and b.grow('x', 0) == plans[1]['x']
    with pytest.raises(MemoryError, match='unplanned'):
        b.grow('y', 100)
    bb = db.DeviceBudget(GB, 0)
    bb.request('a', unit_bytes=1)
    with pytest.raises(ValueError, match='twice'):
        bb.request('a', unit_bytes=1)


def test_from_device(monkeypatch):
    import src.Base.utils.parallel.memory as mem
    monkeypatch.setattr(mem, 'host_free_gb', lambda: 200.0)
    cpu = db.DeviceBudget.from_device(Device('cpu', None), device_fraction=0.5, pinned_fraction=0.9)
    assert cpu.shared and cpu.size['device'] == 100 * GB
    xp = NumPyStandIn()
    xp.cuda.runtime.memGetInfo = lambda: (60 * GB, 94 * GB)
    gpu = db.DeviceBudget.from_device(Device('gpu', xp), device_fraction=0.5, pinned_fraction=0.25)
    assert not gpu.shared and gpu.size == {'device': 47 * GB, 'pinned': 50 * GB}
    four = db.DeviceBudget.from_device(Device('gpu', xp), device_fraction=0.5, pinned_fraction=0.25, ranks_on_node=4)
    assert four.size == {'device': 47 * GB, 'pinned': 12.5 * GB}
    monkeypatch.setattr(mem, 'host_free_gb', lambda: None)
    with pytest.raises(ValueError, match='cannot be read'):
        db.DeviceBudget.from_device(Device('cpu', None), 0.5, 0.5)


def test_large_ea_cc3_case():
    """An EA-CC3 case at aug-cc-pVTZ size: Xo (o, v, v, v) with o 40, v 780 is 152 GB, kept in page-locked host memory with a
    device window of occupied rows; a T3 block cache and a doubles window share the H100 (94 GB, 85 % planned)."""
    o, v, n = 40, 780, 2
    row = v ** 3 * 8                                     # one occupied row of Xo, also one (v, v, v) T3 block
    b = db.DeviceBudget(0.85 * 94 * GB, 0.8 * 250 * GB)
    b.request('Xo host', unit_bytes=o * row, min_units=1, max_units=1, where='pinned')
    b.request('Xo window', unit_bytes=row, min_units=2, max_units=o, weight=2.0)
    b.request('T3 cache', unit_bytes=row, min_units=0, max_units=o * (o + 1) * (o + 2) // 6)
    b.request('doubles window', unit_bytes=n * o * v * v * 8, min_units=2, max_units=o)
    b.request('doubles host', unit_bytes=n * o * o * v * v * 8, min_units=1, max_units=1, where='pinned')
    b.request('GEMM work', unit_bytes=GB, base_bytes=4 * GB, min_units=0, max_units=4)
    plan = b.plan()
    print(b.table())
    assert plan['Xo window'] >= 2 and plan['doubles window'] >= 2
    assert b.peak_bytes('device') <= 0.85 * 94 * GB and b.peak_bytes('pinned') <= 0.8 * 250 * GB
    assert 0.85 * 94 * GB - b.peak_bytes('device') < row


def test_fixed_requests_and_phases():
    b = db.DeviceBudget(100 * GB, 0)
    b.request('integrals', base_bytes=20 * GB)                                  # fixed, every phase
    b.request('shared cache', unit_bytes=GB, min_units=1)                       # every phase, grows
    b.request('window', unit_bytes=GB, min_units=2, max_units=50, phase='triples')
    b.request('fold', unit_bytes=5 * GB, min_units=1, phase='fold')
    with pytest.raises(ValueError, match='has no units'):
        b.request('bad', base_bytes=GB, min_units=1)
    plan = b.plan()
    print(b.table())
    assert plan['integrals'] == 0
    # each phase fills its own bytes; the every-phase cache keeps its smaller phase plan
    for phase in ('triples', 'fold'):
        assert b._phase_bytes('device', phase) <= 100 * GB
    assert b.peak_bytes('device') == max(b._phase_bytes('device', p) for p in ('triples', 'fold'))
    assert 2 <= plan['window'] <= 50 and plan['fold'] >= 1 and plan['shared cache'] >= 1
    assert 100 * GB - b._phase_bytes('device', 'triples') < GB or plan['window'] == 50
    assert 100 * GB - b._phase_bytes('device', 'fold') < 5 * GB
    tight = db.DeviceBudget(30 * GB, 0)
    tight.request('integrals', base_bytes=20 * GB)
    tight.request('window', unit_bytes=GB, min_units=2, phase='triples')
    tight.request('fold', unit_bytes=6 * GB, min_units=2, phase='fold')
    with pytest.raises(MemoryError, match="in phase 'fold'"):
        tight.plan()


def test_large_ea_cc3_case_in_phases():
    """The same EA-CC3 case with the triples pass and the sector fold as phases: the fold's blocks reuse the window's bytes,
    and the fixed host Xo counts against the pinned pool."""
    o, v, n = 40, 780, 2
    row = v ** 3 * 8
    b = db.DeviceBudget(0.8 * 94 * GB, 0.8 * 250 * GB)
    b.request('Xo host', base_bytes=o * row, where='pinned')
    b.request('doubles host', base_bytes=n * o * o * v * v * 8, where='pinned')
    b.request('GEMM work', base_bytes=4 * GB)
    b.request('Xo window', unit_bytes=row, min_units=2, max_units=o, weight=2.0, phase='triples')
    b.request('T3 cache', unit_bytes=row, max_units=o * (o + 1) * (o + 2) // 6, phase='triples')
    b.request('T3 kept', unit_bytes=row, min_units=3, max_units=3, phase='triples')
    b.request('doubles window', unit_bytes=n * o * v * v * 8, min_units=2, max_units=o, phase='triples')
    b.request('fold blocks', unit_bytes=2 * GB, min_units=1, max_units=30, phase='fold')
    plan = b.plan()
    print(b.table())
    assert plan['T3 kept'] == 3 and plan['fold blocks'] == 30
    assert b.peak_bytes('device') <= 0.8 * 94 * GB and b.peak_bytes('pinned') <= 0.8 * 250 * GB
