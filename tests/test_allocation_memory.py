"""`Base.utils.memory`: what a SLURM allocation holds, and what pyscf did with it.

`allocation_max_memory_mb` reads the job's own memory: pyscf's `max_memory`
defaults to 4000 MB regardless of what the job was given, and on a 16-core node
that default keeps pentacene/cc-pVTZ's 6.4 GB DF tensor out of core while
anthracene's 1.8 GB one, at the same default, stays in. These tests
gate the environment parsing in isolation (monkeypatched, so they say nothing
about an actual SLURM allocation) and `describe_df_storage` against a real DF
mean field.

Run as a script, this file hands itself to pytest and exits with its verdict.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf import lib as pyscf_lib

from src.Base.numerics.constants import ALLOCATION_MEMORY_FRACTION
from src.Base.utils.parallel import memory
from src.Base.utils.parallel.memory import (allocation_max_memory_mb, current_memory_mb,
                                            describe_df_storage, tasks_per_node)
from tests.molecules import WATER

_real_cgroup_levels = memory._cgroup_levels

#: SLURM_* variables the parser reads; cleared before every case so a test
#: run under an actual allocation does not leak into these, and cleared after
#: it so the values a case sets do not leak into the rest of a pytest session.
SLURM_VARS = ('SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU', 'SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE',
              'SLURM_JOB_ID', 'SLURM_NTASKS_PER_NODE', 'SLURM_TASKS_PER_NODE')

#: SLURM's memory unit (MiB) in pyscf's MB (1e6 bytes)
MIB_IN_MB = 2 ** 20 / 1e6


@pytest.fixture(autouse=True)
def _clean_slurm_env(monkeypatch):
    for var in SLURM_VARS:
        monkeypatch.delenv(var, raising=False)
    yield
    for var in SLURM_VARS:
        os.environ.pop(var, None)


def test_per_node_wins_over_per_cpu():
    """SLURM_MEM_PER_NODE is read first, even with the per-cpu pair also set."""
    os.environ['SLURM_MEM_PER_NODE'] = '128000'
    os.environ['SLURM_MEM_PER_CPU'] = '99999'
    os.environ['SLURM_CPUS_PER_TASK'] = '99'
    assert allocation_max_memory_mb(fraction=0.6) == int(128000 * MIB_IN_MB * 0.6)


def test_per_cpu_times_cpus_per_task():
    os.environ['SLURM_MEM_PER_CPU'] = '4000'
    os.environ['SLURM_CPUS_PER_TASK'] = '16'
    assert allocation_max_memory_mb(fraction=0.6) == int(4000 * 16 * MIB_IN_MB * 0.6)


def test_per_cpu_without_cpus_per_task_assumes_one_cpu():
    os.environ['SLURM_MEM_PER_CPU'] = '4000'
    assert allocation_max_memory_mb(fraction=0.6) == int(4000 * 1 * MIB_IN_MB * 0.6)


def test_neither_variable_returns_the_default_unscaled():
    """No allocation in the environment (a single machine): `default` comes back
    exactly, never scaled by `fraction`."""
    assert allocation_max_memory_mb() is None
    assert allocation_max_memory_mb(default=8000) == 8000
    assert allocation_max_memory_mb(fraction=0.1, default=8000) == 8000


def test_fraction_is_applied_to_the_allocation():
    os.environ['SLURM_MEM_PER_NODE'] = '100000'
    assert allocation_max_memory_mb(fraction=0.5) == int(100000 * MIB_IN_MB * 0.5)
    assert allocation_max_memory_mb(fraction=0.25) == int(100000 * MIB_IN_MB * 0.25)


def test_result_is_an_integer_number_of_mb():
    os.environ['SLURM_MEM_PER_NODE'] = '100001'      # 62915.19 MB at 0.6
    result = allocation_max_memory_mb(fraction=0.6)
    assert isinstance(result, int)
    assert result == 62915                            # int() truncates, not rounds


def test_the_shipped_fraction_is_the_constants_module_value():
    """The argparse-style default `fraction=ALLOCATION_MEMORY_FRACTION` is
    read from `constants.py`, not re-spelled here."""
    os.environ['SLURM_MEM_PER_NODE'] = '100000'
    assert allocation_max_memory_mb() == int(100000 * MIB_IN_MB * ALLOCATION_MEMORY_FRACTION)


@pytest.fixture
def no_cgroup_limit(monkeypatch):
    """The node's memory is the monkeypatched sysconf of a case, never a cgroup limit of the machine running it."""
    monkeypatch.setattr(memory, '_cgroup_levels', lambda *a, **k: [])


def _sysconf(page_size, phys_pages):
    """A monkeypatched `os.sysconf` returning a known page size/count pair."""
    values = {'SC_PAGE_SIZE': page_size, 'SC_PHYS_PAGES': phys_pages}
    return lambda name: values[name]


def test_whole_node_allocation_inside_slurm_both_unset(monkeypatch, no_cgroup_limit):
    """A whole-node `--mem=0` allocation can leave both SLURM_MEM_PER_NODE and
    SLURM_MEM_PER_CPU unset; inside a SLURM job (`SLURM_JOB_ID` set) that
    reads the node's own physical memory rather than falling through to
    `default`, which is what let a whole-node job read pyscf's 4000 MB
    default and die building its DF tensor on a node with hundreds of GB
    free."""
    os.environ['SLURM_JOB_ID'] = '12345'
    monkeypatch.setattr(os, 'sysconf', _sysconf(4096, 2 ** 20))
    physical_mb = 4096 * 2 ** 20 / 1e6
    assert (allocation_max_memory_mb(fraction=0.6, default=8000)
            == int(physical_mb * 0.6))


def test_whole_node_allocation_inside_slurm_node_var_zero(monkeypatch, no_cgroup_limit):
    """SLURM can also report SLURM_MEM_PER_NODE=0 for a whole-node request:
    the same whole-node case, not literally zero memory."""
    os.environ['SLURM_JOB_ID'] = '12345'
    os.environ['SLURM_MEM_PER_NODE'] = '0'
    monkeypatch.setattr(os, 'sysconf', _sysconf(4096, 2 ** 20))
    physical_mb = 4096 * 2 ** 20 / 1e6
    assert (allocation_max_memory_mb(fraction=0.6, default=8000)
            == int(physical_mb * 0.6))


def test_per_node_memory_is_shared_by_the_ranks_on_the_node():
    """SLURM_MEM_PER_NODE is the node's memory; with --ntasks-per-node=8 eight
    processes share it, so each one's max_memory is an eighth. With one
    rank per node (the case every earlier job had) nothing changes."""
    os.environ['SLURM_MEM_PER_NODE'] = '122880'
    os.environ['SLURM_NTASKS_PER_NODE'] = '8'
    assert allocation_max_memory_mb(fraction=0.6) == int(122880 * MIB_IN_MB / 8 * 0.6)
    os.environ['SLURM_NTASKS_PER_NODE'] = '1'
    assert allocation_max_memory_mb(fraction=0.6) == int(122880 * MIB_IN_MB * 0.6)


def test_tasks_per_node_reads_the_slurm_layout_string():
    """Without SLURM_NTASKS_PER_NODE the count comes from the leading integer
    of SLURM_TASKS_PER_NODE, which SLURM writes as `8(x2)` for two nodes of
    eight; unset or unparsable means one."""
    assert tasks_per_node() == 1
    os.environ['SLURM_TASKS_PER_NODE'] = '8(x2)'
    assert tasks_per_node() == 8
    os.environ['SLURM_MEM_PER_NODE'] = '122880'
    assert allocation_max_memory_mb(fraction=0.6) == int(122880 * MIB_IN_MB / 8 * 0.6)
    os.environ['SLURM_TASKS_PER_NODE'] = 'nonsense'
    assert tasks_per_node() == 1


def test_whole_node_physical_memory_is_shared_by_the_ranks_on_the_node(monkeypatch, no_cgroup_limit):
    """The whole-node fallback is the node's physical memory, shared the same
    way: eight ranks on an exclusive --mem=0 node each get an eighth."""
    os.environ['SLURM_JOB_ID'] = '12345'
    os.environ['SLURM_NTASKS_PER_NODE'] = '8'
    monkeypatch.setattr(os, 'sysconf', _sysconf(4096, 2 ** 20))
    assert (allocation_max_memory_mb(fraction=0.6, default=8000)
            == int(4096 * 2 ** 20 / 1e6 / 8 * 0.6))


def test_per_cpu_form_is_already_per_task():
    """SLURM_MEM_PER_CPU times the task's CPUs is one process's share
    already; the ranks per node do not divide it again."""
    os.environ['SLURM_MEM_PER_CPU'] = '7680'
    os.environ['SLURM_CPUS_PER_TASK'] = '16'
    os.environ['SLURM_NTASKS_PER_NODE'] = '8'
    assert allocation_max_memory_mb(fraction=0.6) == int(7680 * 16 * MIB_IN_MB * 0.6)
    # with SLURM_CPUS_ON_NODE (the node's 128 CPUs of the job) the node's grant is shared by its 8 ranks: the same
    os.environ['SLURM_CPUS_ON_NODE'] = '128'
    assert allocation_max_memory_mb(fraction=0.6) == int(7680 * 16 * MIB_IN_MB * 0.6)


def test_outside_slurm_both_unset_still_returns_the_default():
    """No `SLURM_JOB_ID` at all (a single machine): the whole-node fallback must not
    fire, so `default` still comes back unscaled, same as
    `test_neither_variable_returns_the_default_unscaled`."""
    assert 'SLURM_JOB_ID' not in os.environ
    assert allocation_max_memory_mb(default=8000) == 8000


@pytest.fixture(scope='module')
def water_df():
    """Water/cc-pVDZ DF-RHF at max_memory 4000 MB, pyscf's default, set on
    the molecule so a PYSCF_MAX_MEMORY in the environment does not move it:
    far too small a system for the 900-MB-per-.9 threshold `DF.build` gates
    on, so this is the in-core branch."""
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0, max_memory=4000)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.kernel()
    return mf


def test_describe_df_storage_water_is_in_core(water_df):
    info = describe_df_storage(water_df)
    assert info['cderi_in_core'] is True
    assert info['max_memory_mb'] == water_df.max_memory == 4000


def test_describe_df_storage_cderi_gb_matches_the_formula(water_df):
    nao = water_df.mol.nao_nr()
    naux = water_df.with_df.auxmol.nao_nr()
    expected_gb = nao * (nao + 1) // 2 * naux * 8 / 1e9
    info = describe_df_storage(water_df)
    assert info['cderi_gb'] == pytest.approx(expected_gb, rel=0.01)


def test_describe_df_storage_without_with_df_is_none():
    """A conventional (non-density-fitted) mean field has no `with_df`: the
    tensor question does not apply, and the helper says so rather than
    guessing."""
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    info = describe_df_storage(mf)
    assert info['cderi_gb'] is None
    assert info['cderi_in_core'] is None
    assert info['max_memory_mb'] == mf.max_memory



def test_current_memory_sees_what_the_process_holds():
    """A budget of the whole process subtracts what it already holds: with a
    50 MB array resident, current_memory_mb reports at least that (pyscf's
    /proc reading on Linux, psutil elsewhere)."""
    if not (sys.platform.startswith('linux') or memory.psutil is not None):
        pytest.skip('no resident-size source here: neither /proc nor psutil')
    held = np.ones(50 * 10**6 // 8)
    held[:] = 2.0
    assert current_memory_mb() >= 50


def test_without_psutil_it_is_pyscfs_reading(monkeypatch):
    """Without psutil the helper is pyscf's lib.current_memory, so Linux and a
    plain install read pyscf's number."""
    monkeypatch.setattr(memory, 'psutil', None)
    assert current_memory_mb() == pyscf_lib.current_memory()[0]


def _fake_cgroup(tmp_path, job_limit, job_used, step_limit='max', step_used=None):
    """A cgroup v2 tree /<job>/<step> under tmp_path as SLURM sets it: the limit on the job's cgroup, 'max' on the step's."""
    root = tmp_path / 'cg'
    step = root / 'scope' / 'job_1' / 'step_0'
    step.mkdir(parents=True)
    (root / 'scope' / 'memory.max').write_text('max')              # the scope holds every job of the node: 209 GB in use
    (root / 'scope' / 'memory.current').write_text(str(209 * 10 ** 9))
    (root / 'scope' / 'job_1' / 'memory.max').write_text(str(int(job_limit)))
    (root / 'scope' / 'job_1' / 'memory.current').write_text(str(int(job_used)))
    (step / 'memory.max').write_text(step_limit)
    (step / 'memory.current').write_text(str(int(job_used if step_used is None else step_used)))
    proc = tmp_path / 'cgroup'
    proc.write_text('0::/scope/job_1/step_0\n')
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text('MemTotal: 800000000 kB\nMemAvailable: 700000000 kB\n')
    return dict(proc_cgroup=str(proc), root=str(root), meminfo=str(meminfo))


def test_host_free_is_the_job_limit_not_the_node_free_memory(tmp_path, monkeypatch):
    """The limit lives on the job's cgroup (the step says max): 180 GB limit, 60 GB used -> 120 GB, not the node's 700 GB."""
    got = memory.host_free_gb(**_fake_cgroup(tmp_path, 180e9, 60e9), environ={})
    assert abs(got - 120.0) < 1e-6
    # with the SLURM grant too (184320 MB): the job's own use counts, not the 209 GB of the scope that holds every job of the node
    both = memory.host_free_gb(**_fake_cgroup(tmp_path / 'b', 180e9, 60e9), environ={'SLURM_MEM_PER_NODE': '184320'})
    assert abs(both - 120.0) < 1e-6
    # a whole-node job (--mem=0) is the node's memory (the job's cgroup limit below the node's 800 GB), never 0 GB
    monkeypatch.setattr(os, 'sysconf', _sysconf(1024, 800000000))
    whole = memory.host_free_gb(**_fake_cgroup(tmp_path / 'c', 180e9, 60e9), environ={'SLURM_MEM_PER_NODE': '0'})
    assert abs(whole - 120.0) < 1e-6


def test_host_free_takes_the_smaller_of_the_cgroup_and_the_slurm_grant(tmp_path):
    """No cgroup limit at all: SLURM_MEM_PER_NODE (MiB) less the use; both given: the smaller; the node's free memory
    caps both."""
    paths = _fake_cgroup(tmp_path, 2 ** 62, 30e9)           # a limit of 'no limit' (>= 2**60)
    mib = 2 ** 20 / 1e9
    assert abs(memory.host_free_gb(**paths, environ={'SLURM_MEM_PER_NODE': '360000'}) - (360000 * mib - 30)) < 1e-6
    assert abs(memory.host_free_gb(**paths, environ={'SLURM_MEM_PER_CPU': '5000', 'SLURM_CPUS_ON_NODE': '32'})
               - (160000 * mib - 30)) < 1e-6
    paths = _fake_cgroup(tmp_path / 'b', 100e9, 10e9)
    assert abs(memory.host_free_gb(**paths, environ={'SLURM_MEM_PER_NODE': '360000'}) - 90.0) < 1e-6
    assert abs(memory.host_free_gb(**paths, environ={}) - 90.0) < 1e-6
    big = _fake_cgroup(tmp_path / 'c', 900e9, 0)            # a limit above the node's free memory: the node caps it
    assert abs(memory.host_free_gb(**big, environ={}) - 716.8) < 1e-6                         # MemAvailable 700000000 kB


def test_host_free_without_cgroup_or_slurm_is_the_node_free_memory_or_none(tmp_path):
    none = dict(proc_cgroup=str(tmp_path / 'absent'), root=str(tmp_path), meminfo=str(tmp_path / 'absent2'))
    assert memory.host_free_gb(**none, environ={}) is None
    info = tmp_path / 'mi'
    info.write_text('MemAvailable: 1000000 kB\n')
    assert abs(memory.host_free_gb(**{**none, 'meminfo': str(info)}, environ={}) - 1.024) < 1e-9


def test_one_reader_converts_mib_and_reads_zero_as_the_whole_node(tmp_path, monkeypatch, no_cgroup_limit):
    """`slurm_node_memory_bytes` is the one reader behind both budgets: SLURM's MiB (a bare number or with a suffix)
    in bytes; a figure of 0 (`--mem=0`, `--mem-per-cpu=0`) the node's memory, the smallest cgroup limit when one is
    set, else the physical memory; None outside a job."""
    read = memory.slurm_node_memory_bytes
    assert read({}) is None
    assert read({'SLURM_MEM_PER_NODE': '184320'}) == 184320 * 2 ** 20
    assert read({'SLURM_MEM_PER_NODE': '180G'}) == 180 * 2 ** 30
    assert read({'SLURM_MEM_PER_CPU': '2000', 'SLURM_CPUS_ON_NODE': '24'}) == 2000 * 24 * 2 ** 20
    assert read({'SLURM_MEM_PER_CPU': '2000', 'SLURM_CPUS_PER_TASK': '3', 'SLURM_NTASKS_PER_NODE': '4'}) \
        == 2000 * 12 * 2 ** 20
    monkeypatch.setattr(os, 'sysconf', _sysconf(4096, 2 ** 20))
    for whole in ({'SLURM_MEM_PER_NODE': '0'}, {'SLURM_MEM_PER_CPU': '0'}, {'SLURM_JOB_ID': '7'}):
        assert read(whole) == 4096 * 2 ** 20
    paths = _fake_cgroup(tmp_path, 3e9, 1e9)
    monkeypatch.setattr(memory, '_cgroup_levels', _real_cgroup_levels)     # no_cgroup_limit off: read the fake tree
    got = read({'SLURM_MEM_PER_NODE': '0'}, proc_cgroup=paths['proc_cgroup'], root=paths['root'])
    assert got == 3e9


def test_a_whole_node_job_keeps_its_memory_for_pyscf(monkeypatch, no_cgroup_limit):
    """`--mem=0` gives pyscf a share of the node, never 0 MB (which would send every buffer to disk)."""
    os.environ['SLURM_JOB_ID'] = '12345'
    os.environ['SLURM_MEM_PER_NODE'] = '0'
    os.environ['SLURM_NTASKS_PER_NODE'] = '2'
    monkeypatch.setattr(os, 'sysconf', _sysconf(4096, 2 ** 22))
    assert allocation_max_memory_mb(fraction=0.5) == int(4096 * 2 ** 22 / 1e6 / 2 * 0.5) > 0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
