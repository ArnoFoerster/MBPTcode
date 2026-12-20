"""One memory plan for every user of device memory and page-locked host memory in a run, so that the run's peak is
a plan made in advance, never each module's own reading of free memory:

    budget = DeviceBudget.from_device(dev, device_fraction=0.8, pinned_fraction=0.5, ranks_on_node=4)
    budget.request('Xo host', base_bytes=xo_bytes, where='pinned')                   # fixed size
    budget.request('Xo window', unit_bytes=row_bytes, min_units=2, max_units=o, phase='triples')
    budget.request('t3 cache', unit_bytes=v**3 * 8, min_units=0, max_units=n_triples, phase='triples')
    budget.request('fold blocks', unit_bytes=block_bytes, min_units=1, phase='fold')
    budget.request('integrals', base_bytes=eri_bytes)                                # every phase
    units = budget.plan()          # {'Xo host': 0, 'Xo window': 6, ...}
    print(budget.table())          # for the run record

Each request costs base_bytes + units x unit_bytes in its pool ('device', or 'pinned' host memory). A request with
unit_bytes 0 is fixed: base_bytes, no units. `phase`: the request lives only in that phase of the run (requests of
different phases never hold memory at the same time); None: in every phase. A pool's peak is the largest phase
total (`peak_bytes`).

`plan`, per pool and phase: every request gets its min_units first (MemoryError with the fixed and the minimum bytes
when they do not fit), then the rest goes to the requests that can still grow, in proportion to their weights (rounds
of integer shares, then one unit at a time in name order for what is left), up to max_units. A request of every phase
is planned once per phase and keeps the smallest of those plans; each phase's own requests are then planned again
around it. The plan depends only on the requests and the pool sizes: the same inputs give the same plan. After `plan`
a new request is refused until `plan` is called again; `grow(name, units)` adds units to a planned request within the
unplanned bytes of every phase it lives in.

The fractions leave room for what no request covers (cuBLAS and cuTENSOR workspaces, the CuPy pool's fragmentation,
library temporaries). On 'cpu' the device arrays are host arrays: both pools are one host pool (`shared`).
"""
import math

POOLS = ('device', 'pinned')


class _Request:
    __slots__ = ('name', 'unit_bytes', 'base_bytes', 'min_units', 'max_units', 'where', 'weight', 'phase', 'units')

    def __init__(self, name, unit_bytes, base_bytes, min_units, max_units, where, weight, phase):
        self.name, self.unit_bytes, self.base_bytes = name, int(unit_bytes), int(base_bytes)
        self.min_units, self.max_units, self.where, self.weight = int(min_units), max_units, where, float(weight)
        self.phase, self.units = phase, None

    def bytes(self, units=None):
        return self.base_bytes + (self.units if units is None else units) * self.unit_bytes

    def room(self, units=None):
        units = self.units if units is None else units
        return math.inf if self.max_units is None else self.max_units - units


def _fill(reqs, units, free, fixed):
    """Weighted integer water-filling of `free` bytes over `reqs` (name order), from `units` ({name: units}); the
    requests named in `fixed` do not grow. Returns the new units."""
    units = dict(units)
    while True:
        grow = [r for r in reqs if r.name not in fixed and r.unit_bytes > 0 and r.room(units[r.name]) > 0
                and r.unit_bytes <= free]
        if not grow:
            return units
        w = sum(r.weight for r in grow)
        give = {r.name: int(min(r.room(units[r.name]), (free * r.weight / w) // r.unit_bytes)) for r in grow}
        if not any(give.values()):
            for r in grow:                          # what is left: one unit at a time, in name order
                if r.unit_bytes <= free and r.room(units[r.name]) > 0:
                    units[r.name] += 1
                    free -= r.unit_bytes
            continue
        for r in grow:
            units[r.name] += give[r.name]
            free -= give[r.name] * r.unit_bytes


class DeviceBudget:
    """Device and page-locked host byte pools and the requests planned against them (module docstring)."""

    def __init__(self, device_bytes, pinned_bytes, shared=False):
        self.shared = bool(shared)
        self.size = {'device': int(device_bytes), 'pinned': int(device_bytes if shared else pinned_bytes)}
        self.requests = {}
        self.planned = False

    @classmethod
    def from_device(cls, device, device_fraction, pinned_fraction, ranks_on_node=1):
        """Pools from a Device (src/Base/utils/device.py): on a GPU, device_fraction of its total memory and
        pinned_fraction of this rank's share of the host memory the job may still take (`host_free_gb` divided by
        `ranks_on_node`, the ranks sharing the node: MPI COMM_TYPE_SHARED size); on 'cpu' one host pool of
        device_fraction of that share."""
        from src.Base.utils.parallel.memory import host_free_gb
        host = host_free_gb()
        if host is None:
            raise ValueError('the host memory of this job cannot be read here: give the pool sizes to DeviceBudget')
        host_bytes = host * 1e9 / max(int(ranks_on_node), 1)
        if not device.on_gpu:
            return cls(device_fraction * host_bytes, 0, shared=True)
        total = device.xp.cuda.runtime.memGetInfo()[1]
        return cls(device_fraction * total, pinned_fraction * host_bytes)

    def _pool(self, where):
        if where not in POOLS:
            raise ValueError(f'where={where!r}; expected one of {POOLS}')
        return 'device' if self.shared else where

    def request(self, name, unit_bytes=0, base_bytes=0, min_units=0, max_units=None, where='device', weight=1.0,
                phase=None):
        if self.planned:
            raise RuntimeError(f'request {name!r} after plan(): call plan() again with every request')
        if name in self.requests:
            raise ValueError(f'request {name!r} made twice')
        if unit_bytes < 0 or base_bytes < 0 or min_units < 0 or weight <= 0:
            raise ValueError(f'request {name!r}: unit_bytes >= 0, base_bytes >= 0, min_units >= 0, weight > 0')
        if unit_bytes == 0:
            if min_units or max_units:
                raise ValueError(f'request {name!r}: a fixed request (unit_bytes 0) has no units')
            max_units = 0
        if max_units is not None and max_units < min_units:
            raise ValueError(f'request {name!r}: max_units {max_units} < min_units {min_units}')
        self._pool(where)
        self.requests[name] = _Request(name, unit_bytes, base_bytes, min_units, max_units, where, weight, phase)

    def _phases(self, pool):
        mine = [r for r in self.requests.values() if self._pool(r.where) == pool]
        tags = sorted({r.phase for r in mine if r.phase is not None}, key=str)
        return mine, (tags or [None])

    def _live(self, mine, phase):
        return sorted((r for r in mine if r.phase is None or r.phase == phase), key=lambda r: r.name)

    def _phase_bytes(self, pool, phase, units=None):
        mine, _ = self._phases(pool)
        return sum(r.bytes(None if units is None else units[r.name]) for r in self._live(mine, phase))

    def peak_bytes(self, where='device'):
        """Bytes of the plan in the pool of `where`: its largest phase."""
        pool = self._pool(where)
        if not self.planned:
            return 0
        _, phases = self._phases(pool)
        return max(self._phase_bytes(pool, p) for p in phases)

    def plan(self):
        """{name: units} (module docstring)."""
        self.planned = False
        units = {n: r.min_units for n, r in self.requests.items()}
        for pool in ('device',) if self.shared else POOLS:
            mine, phases = self._phases(pool)
            for p in phases:
                live = self._live(mine, p)
                fixed = sum(r.base_bytes for r in live)
                minimum = sum(r.min_units * r.unit_bytes for r in live)
                if fixed + minimum > self.size[pool]:
                    for r in self.requests.values():
                        r.units = units[r.name]
                    where = '' if p is None else f' in phase {p!r}'
                    raise MemoryError(
                        f'the {pool} pool ({self.size[pool] / 1e9:.3f} GB) cannot hold the fixed '
                        f'{fixed / 1e9:.3f} GB plus the minimum {minimum / 1e9:.3f} GB{where} '
                        f'({(fixed + minimum - self.size[pool]) / 1e9:.3f} GB short):\n' + self.table())
            always = [r.name for r in mine if r.phase is None]
            # every-phase requests: planned in each phase, the smallest kept
            per_phase = []
            for p in phases:
                live = self._live(mine, p)
                free = self.size[pool] - sum(r.bytes(units[r.name]) for r in live)
                per_phase.append(_fill(live, units, free, fixed=set()))
            for n in always:
                units[n] = min(u[n] for u in per_phase)
            # each phase's own requests around them
            for p in phases:
                live = self._live(mine, p)
                free = self.size[pool] - sum(r.bytes(units[r.name]) for r in live)
                units = _fill(live, units, free, fixed=set(always))
        for n, r in self.requests.items():
            r.units = units[n]
        self.planned = True
        return {n: units[n] for n in sorted(units)}

    def grow(self, name, units):
        """Add `units` to planned request `name`, within its max_units and the unplanned bytes of every phase it
        lives in."""
        if not self.planned:
            raise RuntimeError('grow() before plan()')
        r = self.requests[name]
        if units < 0 or units > r.room():
            raise ValueError(f'grow({name!r}, {units}): beyond max_units {r.max_units}')
        pool = self._pool(r.where)
        _, phases = self._phases(pool)
        for p in ([r.phase] if r.phase is not None else phases):
            free = self.size[pool] - self._phase_bytes(pool, p)
            if units * r.unit_bytes > free:
                raise MemoryError(f'grow({name!r}, {units}) needs {units * r.unit_bytes / 1e9:.3f} GB; the {pool} '
                                  f'pool has {free / 1e9:.3f} GB unplanned' + ('' if p is None else f' in phase {p!r}'))
        r.units += units
        return r.units

    def table(self):
        """The requests and their plan as text: fixed (base) and unit bytes apart, units '-' before plan()."""
        rows = [f'{"request":24s} {"pool":7s} {"phase":10s} {"fixed GB":>9s} {"units":>7s} {"unit GB":>9s} '
                f'{"GB":>9s} {"share":>7s}']
        for r in sorted(self.requests.values(), key=lambda r: (r.where, str(r.phase), r.name)):
            pool = self._pool(r.where)
            ph = '(all)' if r.phase is None else str(r.phase)
            if r.units is None:
                rows.append(f'{r.name:24s} {pool:7s} {ph:10s} {r.base_bytes / 1e9:9.3f} {"-":>7s} '
                            f'{r.unit_bytes / 1e9:9.3f} {"-":>9s} {"-":>7s}')
                continue
            b = r.bytes()
            rows.append(f'{r.name:24s} {pool:7s} {ph:10s} {r.base_bytes / 1e9:9.3f} {r.units:7d} '
                        f'{r.unit_bytes / 1e9:9.3f} {b / 1e9:9.3f} {b / max(self.size[pool], 1):7.1%}')
        for pool in ('device',) if self.shared else POOLS:
            mine, phases = self._phases(pool)
            for p in phases:
                live = self._live(mine, p)
                if any(r.units is None for r in live):
                    continue
                used = sum(r.bytes() for r in live)
                label = f'total {pool}' + ('' if p is None else f' {p}')
                rows.append(f'{label:24s} {pool:7s} {"" if p is None else str(p):10s} {"":>9s} {"":>7s} {"":>9s} '
                            f'{used / 1e9:9.3f} {used / max(self.size[pool], 1):7.1%}  of '
                            f'{self.size[pool] / 1e9:.3f} GB')
        return '\n'.join(rows)
