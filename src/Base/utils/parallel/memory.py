"""What a cluster allocation actually holds, read from the job environment.

pyscf's `max_memory` defaults to 4000 MB regardless of what SLURM handed the
job. A DF tensor larger than that is streamed from a scratch file at every J/K
build instead of held in core, which costs an order of magnitude in the SCF and
the static exchange build long before the node's memory is used (anthracene
cc-pVTZ's 1.8 GB tensor fits under the default, pentacene cc-pVTZ's 6.4 GB does
not). `max_memory`
(`Mole.max_memory`, inherited by `mf.max_memory`) is the one knob both `DF.build`
(`pyscf/df/df.py`) and this repository's own ISDF block budget
(`SingleReference.GW.qp_solve.static_exchange_diagonal`'s `exchange='df-direct'`
path, which reads `0.25 * mf.max_memory` into `block_memory_gb` when the caller
leaves it unset) size themselves against, so raising it is the whole fix.
"""
import os
import re
import sys

import numpy as np
from pyscf import lib

from src.Base.numerics.constants import ALLOCATION_MEMORY_FRACTION, BYTES_PER_GB

try:                    # optional: the resident size off Linux
    import psutil
except ImportError:
    psutil = None


def current_memory_mb():
    """MB this process holds (resident), the amount a budget of the whole
    process (pyscf's `max_memory` convention) has already spent.

    On Linux this is pyscf's `lib.current_memory()` reading of
    /proc/<pid>/statm. pyscf reports 0 on every other platform, which would
    leave such a budget untouched there; psutil's resident size is used
    instead when it is installed, and without it the result is 0 as before."""
    if sys.platform.startswith('linux') or psutil is None:
        return lib.current_memory()[0]
    return psutil.Process().memory_info().rss / 1e6


def left_mb(max_memory):
    """MB of a whole-process budget `max_memory` (MB, pyscf's convention)
    this process has not spent yet; negative when it is over."""
    return max_memory - current_memory_mb()


def allocation_max_memory_mb(fraction=ALLOCATION_MEMORY_FRACTION, default=None):
    """The MB (1e6 bytes, pyscf's unit) pyscf's `max_memory` should target on this job, or `default` off one.

    The job's memory per node (`slurm_node_memory_bytes`), shared by the ranks SLURM places on the node
    (`tasks_per_node`), scaled by `fraction`: `max_memory` bounds only pyscf's own buffers (the DF tensor, the numint
    grid), not the mo_coeff/ISDF-factor arrays and python overhead the rest of the process holds beside them (at
    anthracene with `max_memory` capped at 4000 MB the process held 7.8 GB). A whole-node allocation (`--mem=0`) reads
    the node's own memory, so such a job does not fall back to pyscf's 4000 MB default and stream its DF tensor from
    disk on a node with hundreds of GB free. Off SLURM (no allocation in the environment) `default` comes back
    unchanged and unscaled, so a run outside SLURM keeps pyscf's own default or the caller's value.
    """
    granted = slurm_node_memory_bytes()
    if granted is None:
        return default
    return int(granted / tasks_per_node() / 1e6 * fraction)


#: bytes in one of SLURM's memory units: SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU are in MiB
SLURM_MEMORY_UNIT_BYTES = 2 ** 20
_SLURM_SUFFIX = {'': 1, 'K': 2 ** -10, 'M': 1, 'G': 2 ** 10, 'T': 2 ** 20}


def _slurm_mib(text):
    """A SLURM memory figure in MiB (a bare number, or one with a K/M/G/T suffix); None when unset or unreadable."""
    match = re.fullmatch(r'\s*([0-9]+(?:\.[0-9]*)?)\s*([KMGT]?)B?\s*', text or '', re.IGNORECASE)
    if match is None:
        return None
    return float(match.group(1)) * _SLURM_SUFFIX[match.group(2).upper()]


def node_memory_bytes(proc_cgroup='/proc/self/cgroup', root='/sys/fs/cgroup'):
    """The memory of this node a job may hold, bytes: the smallest cgroup limit of this process's cgroup and its
    parents (`_cgroup_levels`), else the node's physical memory (page size x physical pages, /proc/meminfo's
    MemTotal on Linux)."""
    limits = [lim for lim, _ in _cgroup_levels(proc_cgroup, root) if lim is not None]
    physical = float(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))
    return min(limits + [physical])


def slurm_node_memory_bytes(environ=None, proc_cgroup='/proc/self/cgroup', root='/sys/fs/cgroup'):
    """The memory SLURM granted this job on each node, bytes; None outside a SLURM job.

    The one reader of the job's memory, for `allocation_max_memory_mb` (pyscf's budget) and `host_free_gb` (what the
    job may still take). SLURM writes its figures in MiB:
      * `--mem`: SLURM_MEM_PER_NODE;
      * `--mem-per-cpu`: SLURM_MEM_PER_CPU x the job's CPUs on the node (SLURM_CPUS_ON_NODE, else
        SLURM_CPUS_PER_TASK (default 1) x `tasks_per_node`);
      * `--mem=0` / `--mem-per-cpu=0` (a figure of 0), or a job (SLURM_JOB_ID) that sets neither: the whole node,
        `node_memory_bytes`. A figure of 0 is never read as no memory.
    """
    environ = os.environ if environ is None else environ
    per_node = _slurm_mib(environ.get('SLURM_MEM_PER_NODE'))
    per_cpu = _slurm_mib(environ.get('SLURM_MEM_PER_CPU'))
    if per_node is not None and per_node > 0:
        return per_node * SLURM_MEMORY_UNIT_BYTES
    if per_node is None and per_cpu is not None and per_cpu > 0:
        cpus = _slurm_count(environ.get('SLURM_CPUS_ON_NODE'))
        if cpus is None:
            cpus = (_slurm_count(environ.get('SLURM_CPUS_PER_TASK')) or 1) * tasks_per_node(environ)
        return per_cpu * cpus * SLURM_MEMORY_UNIT_BYTES
    if per_node is not None or per_cpu is not None or 'SLURM_JOB_ID' in environ:
        return node_memory_bytes(proc_cgroup, root)
    return None


def _slurm_count(text):
    """A positive integer SLURM variable, None when unset or unreadable."""
    text = (text or '').strip()
    return int(text) if text.isdigit() and int(text) > 0 else None


def tasks_per_node(environ=None):
    """Ranks SLURM places on each node of this job, 1 when it does not say.

    `SLURM_NTASKS_PER_NODE` is set when the job asked for it
    (`--ntasks-per-node`); `SLURM_TASKS_PER_NODE` is set for every job and
    reads like `8(x2)` or `8,4`, whose leading integer is the count on the
    first node and, for the homogeneous layouts used here, on every node.
    """
    environ = os.environ if environ is None else environ
    explicit = environ.get('SLURM_NTASKS_PER_NODE', '').strip()
    if explicit.isdigit():
        return max(int(explicit), 1)
    match = re.match(r'\s*(\d+)', environ.get('SLURM_TASKS_PER_NODE', ''))
    return max(int(match.group(1)), 1) if match else 1


def describe_df_storage(mf):
    """Whether this mean field's DF tensor lives in RAM or streams from disk.

    `cderi_gb` is the Cholesky-fitted 3-index tensor's own size, nao_pair x
    naux x 8 bytes with nao_pair = nao*(nao+1)/2 -- the same product
    `pyscf.df.df.DF.build` compares against `max_memory` to choose
    `incore.cholesky_eri` (an ndarray) over `outcore.cholesky_eri` (a temp-file
    object streamed from disk), so `cderi_in_core` reads that decision back
    rather than re-deriving a threshold of its own. That switch is what turned
    pentacene's static exchange build 24x slower than anthracene's for 1.5x
    the basis.
    """
    with_df = getattr(mf, 'with_df', None)
    if with_df is None:
        return dict(cderi_gb=None, cderi_in_core=None,
                    max_memory_mb=mf.max_memory)
    auxmol = getattr(with_df, 'auxmol', None)
    naux = auxmol.nao_nr() if auxmol is not None else None
    nao = with_df.mol.nao_nr()
    nao_pair = nao * (nao + 1) // 2
    cderi_gb = None if naux is None else nao_pair * naux * 8 / BYTES_PER_GB
    cderi = getattr(with_df, '_cderi', None)
    cderi_in_core = None if cderi is None else isinstance(cderi, np.ndarray)
    return dict(cderi_gb=cderi_gb, cderi_in_core=cderi_in_core,
                max_memory_mb=mf.max_memory)


def fits(budget_gb, per_item_bytes, cap=None, least=1):
    """How many items of `per_item_bytes` each a working set of `budget_gb`
    holds: int(budget / per item), at least `least` and at most `cap` (None:
    no cap). The one rule every blocked loop sizes its blocks by."""
    n = int(budget_gb * BYTES_PER_GB / max(per_item_bytes, 1))
    return max(least, n if cap is None else min(cap, n))


def tile_width(per_index_bytes, cap, numerics):
    """Indices per tile: as many as numerics.layout.tile_gb (a
    `src.Base.numerics.numerics.Numerics`; the working-set cap of one tile, GB) holds at
    per_index_bytes each, at least one and at most cap (`fits`). A layout
    without a tile_gb is refused: the width is the caller's choice, not a
    default here."""
    tile_gb = numerics.layout.tile_gb
    if tile_gb is None:
        raise ValueError('tile_width needs numerics.layout.tile_gb')
    return fits(tile_gb, per_index_bytes, cap)


def _cgroup_levels(proc_cgroup='/proc/self/cgroup', root='/sys/fs/cgroup'):
    """(limit, use) in bytes of this process's cgroup and of every parent up to the root (cgroup v2, then v1); a level
    without a numeric limit has limit None. SLURM sets the job's limit on the job's cgroup, not on the step's."""
    levels = []
    try:
        with open(proc_cgroup) as f:
            lines = [x.strip().split(':', 2) for x in f]
    except OSError:
        return levels
    for base, rel, files in ((root, [x[2] for x in lines if x[1] == ''][:1], ('memory.max', 'memory.current')),
                             (f'{root}/memory', [x[2] for x in lines if 'memory' in x[1].split(',')][:1],
                              ('memory.limit_in_bytes', 'memory.usage_in_bytes'))):
        for path in rel:
            parts = path.strip('/').split('/') if path.strip('/') else []
            for depth in range(len(parts), 0, -1):
                folder = os.path.join(base, *parts[:depth])
                try:
                    with open(os.path.join(folder, files[1])) as use:
                        used = float(use.read())
                except OSError:
                    continue
                try:
                    with open(os.path.join(folder, files[0])) as lim:
                        text = lim.read().strip()
                except OSError:
                    text = ''
                limit = float(text) if text.isdigit() and float(text) < 2 ** 60 else None
                levels.append((limit, used))
            if levels:
                return levels
    return levels


def host_free_gb(proc_cgroup='/proc/self/cgroup', root='/sys/fs/cgroup', meminfo='/proc/meminfo', environ=None):
    """The host memory this job may still take, GB (1e9 bytes): the smallest of (limit - use) over the cgroup limits of
    this process's cgroup and its parents (cgroup v2, then v1: memory.max / memory.limit_in_bytes, with the use of the
    cgroup that carries the limit), the SLURM allocation (`slurm_node_memory_bytes`; a whole-node `--mem=0` job is the
    node's memory) less the job cgroup's use, and the node's MemAvailable. The node's free memory alone is never the
    budget of a job that has a limit; None where none of them can be read (Linux only)."""
    candidates = []
    levels = _cgroup_levels(proc_cgroup, root)
    for limit, used in levels:
        if limit is not None:
            candidates.append((limit - used) / 1e9)
    granted = slurm_node_memory_bytes(environ, proc_cgroup, root)
    if granted is not None:
        granted /= 1e9
        # the use of the job: the cgroup that carries the limit (its parents, e.g. slurmstepd.scope, hold every job of the node),
        # else this process's own cgroup
        used = next((u for lim, u in levels if lim is not None), levels[0][1] if levels else 0.0)
        candidates.append(granted - used / 1e9)
    try:
        with open(meminfo) as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    candidates.append(float(line.split()[1]) * 1024 / 1e9)
    except OSError:
        pass
    return min(candidates) if candidates else None
