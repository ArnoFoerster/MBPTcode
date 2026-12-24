"""Closed-shell CCSDT ground state with its T3 rows split over ranks (src/SingleReference/CC/ccsdt/ground/device.py,
RowSlabs and RankSplit), run with numpy on SimulatedComm rank threads.

Gates (method - reference, the same settings, one block size for every loop nest):
  * energy on 2, 3, 4 ranks = one rank <= GROUND_BAR Ha, the same on every rank <= SPREAD_BAR Ha, the packed T3 =
    one rank's (max abs) <= AMP_BAR;
  * EOMCC(ground_state=<split ground state>).kernel(sector, targets=...) = the same on the one-rank ground state
    <= ROOT_BAR Ha (IP: HOMO, EA: LUMO);
  * the device sector reading the split T3 (PackedT3 over the row slabs) = the CPU sector, relative to |M x|,
    <= MATVEC_BAR;
  * numpy ranks of separate processes are refused (their rows cannot be shared);
  * float32 T3/R3 storage (t3_dtype) on 2 and 3 ranks = one float32 rank <= FP32_SPLIT_BAR Ha, slabs hold float32;
    DIIS on T1/T2 only (diis_t3 False) on 2 ranks = one rank <= GROUND_BAR Ha;
  * rank threads interleaved by force (rank 1 builds its guarded loop functions while rank 0 is held inside pyscf's
    host setup routine dump_flags): 2 ranks = one rank <= GROUND_BAR Ha, T3 <= AMP_BAR, and pyscf.cc.rccsdt's
    module globals are pyscf's own throughout;
  * a rank that returns first reads the final T3 rows of a rank that is slow in its last DIIS step, bit for bit;
  * a rank whose own energy change never falls below the tolerance stops in the same cycle as the others.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.cc import rccsdt  # noqa: E402
from pyscf.lib import logger  # noqa: E402

from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.CC.ccsdt.eom import ip_ea_device as dev  # noqa: E402
from src.SingleReference.CC.ccsdt.ground import device as rd  # noqa: E402
from src.Base.numerics.numerics import CCSDTNumerics, Numerics  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedEOMSector  # noqa: E402

pytestmark = pytest.mark.skipif(bool(rd.MISSING_ROUTINES), reason='pyscf lacks rccsdt routines of the device route')

SYSTEMS = {
    'h2o_sto3g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g'),
    'h2o_631g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g'),
}
GROUND_BAR = 1e-12        # Ha
SPREAD_BAR = 1e-13        # Ha, a few units in the last place: above one BLAS thread the ranks' sums can differ
AMP_BAR = 1e-12           # max abs
ROOT_BAR = 1e-10          # Ha
MATVEC_BAR = 1e-12        # relative to |M x|
SETTINGS = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-12, normt_tol=1e-10, max_cycle=200, blksize=2))
# float32 storage: update-norm tolerance above its rounding floor (about 6e-8 |T3|)
FP32 = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-11, normt_tol=1e-8, max_cycle=200, blksize=2, t3_dtype='float32'))
NO_T3_DIIS = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-12, normt_tol=1e-10, max_cycle=200, blksize=2, diis_t3=False))
FP32_SPLIT_BAR = 1e-10    # Ha
_CACHE = {}


def one_rank(name):
    if name not in _CACHE:
        mf = scf.RHF(gto.M(verbose=0, **SYSTEMS[name])).run(conv_tol=1e-12)
        _CACHE[name] = (mf, rd.DeviceRCCSDTGroundState.from_mf(mf, SETTINGS))
    return _CACHE[name]


def split_run(name, size):
    key = (name, size)
    if key not in _CACHE:
        mf, _ = one_rank(name)
        _CACHE[key] = run_simulated(lambda comm: rd.DeviceRCCSDTGroundState.from_mf(mf, SETTINGS, comm=comm), size)
    return _CACHE[key]


@pytest.mark.parametrize('name, size', [('h2o_sto3g', 2), ('h2o_sto3g', 3), ('h2o_sto3g', 4), ('h2o_631g', 3)])
def test_split_ground_state_equals_one_rank(name, size):
    _, g1 = one_rank(name)
    res = split_run(name, size)
    es = [g.e_tot for g in res]
    d_e, spread = es[0] - g1.e_tot, max(es) - min(es)
    d_t3 = float(np.abs(res[0].t3_packed_host() - g1.t3p).max())
    print(f'{name} {size} ranks: E - one rank {d_e:.1e} Ha, rank spread {spread:.1e} Ha, T3 vs one rank '
          f'{d_t3:.1e}; R3 owner loads {res[0].record["r3_owner_loads"]}')
    assert all(g.converged and g.record['ranks'] == size for g in res)
    assert abs(d_e) < GROUND_BAR and spread < SPREAD_BAR and d_t3 < AMP_BAR
    assert sum(res[0].record['r3_owner_loads']) == g1.t3p.shape[0]


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_eomcc_on_split_ground_state(sector):
    mf, g1 = one_rank('h2o_sto3g')
    gs = split_run('h2o_sto3g', 3)[1]
    target = [g1.nocc - 1] if sector == 'ip' else [0]
    a = EOMCC(mf, ground_state=gs).kernel(sector, targets=target)
    b = EOMCC(mf, ground_state=g1).kernel(sector, targets=target)
    d = float(a.omega[0] - b.omega[0])
    print(f'H2O STO-3G {sector.upper()} root on the 3-rank ground state {a.omega[0]:.10f} Ha, - on one rank {d:.1e} Ha')
    assert abs(d) < ROOT_BAR


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_device_sector_reads_split_t3(sector):
    gs = split_run('h2o_sto3g', 4)[2]
    assert isinstance(gs.t3p, rd.RowSlabs)
    h = gs.ham
    t1, t2ab = gs.restricted_t1_t2ab()
    d_sec = dev.DeviceEOMSector(sector, h.f, h.g_abab, h.no, t1, t2ab, gs.t3_source(), gs.e_cc,
                                block_elems=h.nv ** 3 * 2)
    cpu = RestrictedEOMSector(sector, h, gs.amplitudes, gs.e_cc)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(cpu.dim)
    y, ref = d_sec.matvec(x), cpu.matvec(x)
    d = float(np.abs(y - ref).max() / np.abs(ref).max())
    print(f'H2O STO-3G {sector.upper()}: device matvec on the 4-rank T3 vs CPU {d:.1e} (relative)')
    assert d < MATVEC_BAR


@pytest.mark.parametrize('size', [2, 3])
def test_fp32_split_equals_one_rank(size):
    mf, _ = one_rank('h2o_631g')
    g1 = rd.DeviceRCCSDTGroundState.from_mf(mf, FP32)
    res = run_simulated(lambda comm: rd.DeviceRCCSDTGroundState.from_mf(mf, FP32, comm=comm), size)
    es = [g.e_tot for g in res]
    d_e, spread = es[0] - g1.e_tot, max(es) - min(es)
    print(f'H2O 6-31G float32 storage, {size} ranks: E - one rank {d_e:.1e} Ha, spread {spread:.1e} Ha; cycles '
          f'{res[0].record["cycles"]} vs {g1.record["cycles"]}')
    assert all(g.converged and g.t3p.store == np.float32 for g in res) and g1.converged
    assert abs(d_e) < FP32_SPLIT_BAR and spread < SPREAD_BAR


def test_no_t3_diis_split_equals_one_rank():
    mf, _ = one_rank('h2o_sto3g')
    g1 = rd.DeviceRCCSDTGroundState.from_mf(mf, NO_T3_DIIS)
    res = run_simulated(lambda comm: rd.DeviceRCCSDTGroundState.from_mf(mf, NO_T3_DIIS, comm=comm), 2)
    d_e = res[0].e_tot - g1.e_tot
    print(f'H2O STO-3G DIIS on T1/T2 only, 2 ranks: E - one rank {d_e:.1e} Ha; cycles {res[0].record["cycles"]} vs '
          f'{g1.record["cycles"]}')
    assert all(g.converged and g.record['diis_t3'] is False for g in res)
    assert abs(d_e) < GROUND_BAR and res[0].record['cycles'] == g1.record['cycles']


def test_rank_threads_interleaved_in_pyscf_setup(monkeypatch):
    """Rank 0 is held inside pyscf's dump_flags (a host setup routine of RCCSDT.ccsdt) until rank 1 has built its
    guarded loop functions (RankSplit.compile): the run still equals one rank, and pyscf's module is never changed
    (no rank sees another rank's globals)."""
    mf, g1 = one_rank('h2o_sto3g')
    own = {k: vars(rccsdt)[k] for k in ('np', 'lib', '_einsum', 'kernel', 'accumulate_t3_block2tri_')}
    held, compiled, ranks, seen = threading.Event(), threading.Event(), {}, []
    new_logger, compile_ = logger.new_logger, rd.RankSplit.compile

    def holding_logger(*args, **kw):
        seen.append(all(vars(rccsdt)[k] is v for k, v in own.items()))
        if sys._getframe(1).f_code.co_name == 'dump_flags' and ranks.get(threading.get_ident()) == 0:
            held.set()
            compiled.wait(60)
        return new_logger(*args, **kw)

    def waiting_compile(split):
        ranks[threading.get_ident()] = split.rank
        if split.rank == 1:
            assert held.wait(60), 'rank 0 never reached dump_flags'
        compile_(split)
        if split.rank == 1:
            compiled.set()

    monkeypatch.setattr(logger, 'new_logger', holding_logger)
    monkeypatch.setattr(rd.RankSplit, 'compile', waiting_compile)
    res = run_simulated(lambda comm: rd.DeviceRCCSDTGroundState.from_mf(mf, SETTINGS, comm=comm), 2)
    d_e = res[0].e_tot - g1.e_tot
    d_t3 = float(np.abs(res[0].t3_packed_host() - g1.t3p).max())
    print(f'H2O STO-3G, 2 ranks interleaved in dump_flags: E - one rank {d_e:.1e} Ha, T3 {d_t3:.1e}; pyscf globals '
          f'untouched at {sum(seen)} of {len(seen)} logger calls')
    assert held.is_set() and compiled.is_set()
    assert all(g.converged for g in res) and seen and all(seen)
    assert abs(d_e) < GROUND_BAR and d_t3 < AMP_BAR


def test_t3_is_final_on_every_rank_when_one_returns(monkeypatch):
    """Rank 1 waits in every DIIS step between the shared overlaps and the update of its rows; rank 0 reads the whole T3
    as soon as its own ground state is there."""
    mf, _ = one_rank('h2o_sto3g')
    make = rd.DIIS

    def slow_on_rank_1(*args, **kw):
        reduce = kw.get('reduce')
        if reduce is not None and not kw['count'][0]:

            def late(row):
                out = reduce(row)
                time.sleep(0.1)
                return out
            kw['reduce'] = late
        return make(*args, **kw)

    def read(comm):
        gs = rd.DeviceRCCSDTGroundState.from_mf(mf, SETTINGS, comm=comm)
        return gs, gs.t3_packed_host()
    monkeypatch.setattr(rd, 'DIIS', slow_on_rank_1)
    res = run_simulated(read, 2)
    final = res[0][0].t3_packed_host()
    d = [float(np.abs(t3 - final).max()) for _, t3 in res]
    print(f'H2O STO-3G, 2 ranks: T3 read on return - final T3, per rank {d[0]:.1e} {d[1]:.1e}')
    assert all(gs.converged for gs, _ in res) and all(np.array_equal(t3, final) for _, t3 in res)


def test_all_ranks_stop_in_the_same_cycle(monkeypatch):
    """The energy of rank 1 jumps by 1e-9 Ha in every cycle, so its own test never says converged."""
    mf, _ = one_rank('h2o_sto3g')
    energy = rd.RCCSDT.energy
    back = [threading.Event() for _ in range(2)]

    def jumping_on_rank_1(mycc, *args):
        e = energy(mycc, *args)
        return e + 1e-9 * ((mycc.cycles or 0) % 2) if mycc._split.rank == 1 else e

    def run(comm):
        gs = rd.DeviceRCCSDTGroundState.from_mf(mf, SETTINGS, comm=comm)
        back[comm.Get_rank()].set()
        if not all(b.wait(20) for b in back):       # the other rank waits in a collective call that nobody answers
            comm._world.barrier.abort()
        return gs
    monkeypatch.setattr(rd.RCCSDT, 'energy', jumping_on_rank_1)
    res = run_simulated(run, 2)
    cycles = [gs.record['cycles'] for gs in res]
    print(f'H2O STO-3G, 2 ranks, energy of rank 1 jumping: cycles {cycles}')
    assert all(gs.converged for gs in res) and cycles[0] == cycles[1]


def test_numpy_ranks_of_separate_processes_refused():
    class TwoProcesses:
        def Get_rank(self):
            return 0

        def Get_size(self):
            return 2

    with pytest.raises(ValueError, match='SimulatedComm'):
        rd.RankSplit(TwoProcesses(), np)


def test_split_on_gpu():
    """Two rank threads on one device (slabs reached directly, the pointer-table kernels) = one numpy rank (GPU
    gate; separate processes with CUDA IPC run under srun on the cluster)."""
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no visible device
        pytest.skip('no CUDA device')
    mf, g1 = one_rank('h2o_631g')
    res = run_simulated(lambda comm: rd.DeviceRCCSDTGroundState.from_mf(mf, SETTINGS, xp=cupy, comm=comm), 2)
    d_e = res[0].e_tot - g1.e_tot
    d_t3 = float(np.abs(res[0].t3_packed_host() - g1.t3p).max())
    print(f'H2O 6-31G, 2 device rank threads: E - numpy one rank {d_e:.1e} Ha, T3 {d_t3:.1e}')
    assert abs(d_e) < GROUND_BAR * 100 and d_t3 < AMP_BAR * 100
