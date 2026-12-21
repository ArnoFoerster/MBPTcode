"""Closed-shell CCSDT ground state on an array module (src/SingleReference/CC/ccsdt/ground/device.py), run with numpy.

Gates (method - reference):
  * energy = pyscf's CPU RCCSDT and = ground.restricted (RestrictedGroundState) <= GROUND_BAR Ha; T1, T2 and the
    packed T3 = pyscf's (max abs) <= AMP_BAR; the six restricted blocks = ground.restricted's <= AMP_BAR;
  * T3 DIIS history in float32 (opt-in): energy = the float64 run <= GROUND_BAR Ha, the run is flagged and recorded;
    off by default, unflagged;
  * packed T3/R3 stored in float32 (opt-in, t3_dtype): energy = the float64 run <= FP32_BAR Ha, packed T3 <=
    FP32_AMP_BAR, IP/EA roots on it = on the float64 ground state <= FP32_ROOT_BAR Ha, the device sector reads it as
    the CPU sector its unpacked blocks <= MATVEC_BAR; flagged and recorded; off by default; an unknown dtype refused;
  * DIIS on T1/T2 only (diis_t3 False): the same energy <= GROUND_BAR Ha, recorded, cycle counts printed;
  * EOMCC(ground_state=<device ground state>).kernel(sector, targets=...) = the same on ground.restricted's ground
    state <= ROOT_BAR Ha (IP: HOMO, EA: LUMO);
  * the device sector on the packed T3 of this ground state (PackedT3) = the CPU sector on its unpacked blocks,
    relative to |M x|, <= MATVEC_BAR;
  * pyscf's module globals are restored after a run.
The CUDA kernels against pyscf's routines (bitwise) and a cupy run against the numpy one run only with a device.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.cc import rccsdt  # noqa: E402

from src.SingleReference.CC.ccsdt.eom import ip_ea_device as dev  # noqa: E402
from src.SingleReference.CC.ccsdt.ground import device as rd  # noqa: E402
from src.Base.numerics.numerics import CCSDTNumerics, Numerics  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedEOMSector, RestrictedGroundState  # noqa: E402

pytestmark = pytest.mark.skipif(bool(rd.MISSING_ROUTINES), reason='pyscf lacks rccsdt routines of the device route')

TIGHT_GROUND = Numerics().derive('a tight ground state', ccsdt={'ref_tol': 1e-11})

SYSTEMS = {
    'h2o_sto3g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g'),
    'lih_sto3g': dict(atom='Li 0 0 0; H 0 0 1.5949', basis='sto-3g'),
    'h2o_631g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g'),
}
GROUND_BAR = 1e-10        # Ha
ROOT_BAR = 1e-10          # Ha
AMP_BAR = 1e-8            # max abs, amplitudes converged to the tolerances below
MATVEC_BAR = 1e-12        # relative to |M x|
TIGHT = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-12, normt_tol=1e-10, max_cycle=200))
# float32 storage: the update norm stalls at about 6e-8 |T3| (rounding of the stored T3), so its tolerance is 1e-8
EOM10 = Numerics().derive('an EOM eigenvalue to 1e-10', ccsdt={'eom_tol': 1e-10})
FP32 = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-11, normt_tol=1e-8, max_cycle=200, t3_dtype='float32'))
FP32_BAR = 1e-9           # Ha
FP32_AMP_BAR = 1e-6       # max abs
FP32_ROOT_BAR = 1e-8      # Ha
_CACHE = {}


def fp32_system(name):
    """(mf, float64 device ground state, float32-storage device ground state, warnings of the float32 run)."""
    key = ('fp32', name)
    if key not in _CACHE:
        mf, gs, _, _ = system(name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            g32 = rd.DeviceRCCSDTGroundState.from_mf(mf, FP32)
        _CACHE[key] = (mf, gs, g32, [w.category for w in caught])
    return _CACHE[key]


def system(name):
    """(mf, device ground state, pyscf RCCSDT, ground.restricted ground state), each built once."""
    if name not in _CACHE:
        mf = scf.RHF(gto.M(verbose=0, **SYSTEMS[name])).run(conv_tol=1e-12)
        gs = rd.DeviceRCCSDTGroundState.from_mf(mf, TIGHT)
        cc = rccsdt.RCCSDT(mf)
        cc.conv_tol, cc.conv_tol_normt, cc.max_cycle, cc.verbose = 1e-12, 1e-10, 200, 0
        cc.kernel()
        _CACHE[name] = (mf, gs, cc, RestrictedGroundState.from_mf(mf, TIGHT_GROUND))
    return _CACHE[name]


@pytest.mark.parametrize('name', list(SYSTEMS))
def test_ground_state_equals_pyscf_and_restricted_solver(name):
    mf, gs, cc, ref = system(name)
    assert gs.converged and gs.record['converged'] and not gs.record['fp32_t3_diis']
    d_pyscf, d_ref = gs.e_tot - cc.e_tot, gs.e_tot - ref.e_tot
    d_amp = max(float(np.abs(a - b).max()) for a, b in zip((gs.t1, gs.t2, gs.t3p), cc.tamps))
    d_blocks = max(float(np.abs(a - b).max()) for a, b in zip(gs.amplitudes, ref.amplitudes))
    print(f'{name}: E(device) - E(pyscf) {d_pyscf:.1e} Ha, - E(restricted solver) {d_ref:.1e} Ha; E_CC - '
          f'restricted solver E_CC {gs.e_cc - ref.e_cc:.1e} Ha; amplitudes vs pyscf {d_amp:.1e}, blocks vs '
          f'restricted solver {d_blocks:.1e}')
    assert abs(d_pyscf) < GROUND_BAR and abs(d_ref) < GROUND_BAR and abs(gs.e_cc - ref.e_cc) < GROUND_BAR
    assert d_amp < AMP_BAR and d_blocks < AMP_BAR


def test_fp32_t3_diis_is_opt_in_flagged_and_exact():
    mf, gs, _, _ = system('h2o_sto3g')
    s32 = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-12, normt_tol=1e-10, max_cycle=200, fp32_t3_diis=True))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        g32 = rd.DeviceRCCSDTGroundState.from_mf(mf, s32)
    print(f'fp32 T3 DIIS - fp64: {g32.e_tot - gs.e_tot:.1e} Ha ({g32.record["cycles"]} vs {gs.record["cycles"]} '
          f'cycles)')
    assert any(issubclass(w.category, rd.FP32T3DIIS) for w in caught)
    assert g32.record['fp32_t3_diis'] and g32.converged
    assert abs(g32.e_tot - gs.e_tot) < GROUND_BAR
    assert Numerics().ccsdt.fp32_t3_diis is False


@pytest.mark.parametrize('name', ['h2o_sto3g', 'h2o_631g'])
def test_fp32_t3_storage_is_opt_in_flagged_and_close(name):
    _, gs, g32, cats = fp32_system(name)
    d_e = g32.e_tot - gs.e_tot
    d_t3 = float(np.abs(g32.t3_packed_host() - gs.t3_packed_host()).max())
    print(f'{name}: float32 T3/R3 storage - float64: E {d_e:.1e} Ha, packed T3 {d_t3:.1e} ({g32.record["cycles"]} vs '
          f'{gs.record["cycles"]} cycles)')
    assert any(issubclass(c, rd.FP32T3Storage) for c in cats)
    assert isinstance(g32.t3p, rd.RowSlabs) and g32.t3p.store == np.float32 and g32.t3p.dtype == np.float64
    assert g32.record['t3_dtype'] == 'float32' and g32.converged
    assert abs(d_e) < FP32_BAR and d_t3 < FP32_AMP_BAR
    assert Numerics().ccsdt.t3_dtype == 'float64' and gs.record['t3_dtype'] == 'float64'
    with pytest.raises(ValueError, match='t3_dtype'):
        Numerics(ccsdt=CCSDTNumerics(t3_dtype='float16'))


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_eomcc_on_fp32_ground_state(sector):
    mf, gs, g32, _ = fp32_system('h2o_631g')
    a = EOMCC(mf, ground_state=g32, numerics=EOM10).kernel(sector, nroots=2)
    b = EOMCC(mf, ground_state=gs, numerics=EOM10).kernel(sector, nroots=2)
    d = float(np.abs(np.sort(a.omega) - np.sort(b.omega)).max())
    print(f'H2O 6-31G {sector.upper()} roots on the float32-storage ground state - on float64 {d:.1e} Ha')
    assert d < FP32_ROOT_BAR


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_device_sector_on_fp32_t3(sector):
    _, _, g32, _ = fp32_system('h2o_sto3g')
    h = g32.ham
    t1, t2ab = g32.restricted_t1_t2ab()
    d_sec = dev.DeviceEOMSector(sector, h.f, h.g_abab, h.no, t1, t2ab, g32.t3_source(), g32.e_cc,
                                block_elems=h.nv ** 3 * 2)
    cpu = RestrictedEOMSector(sector, h, g32.amplitudes, g32.e_cc)
    x = np.random.default_rng(9).standard_normal(cpu.dim)
    y, ref = d_sec.matvec(x), cpu.matvec(x)
    d = float(np.abs(y - ref).max() / np.abs(ref).max())
    print(f'H2O STO-3G {sector.upper()}: device matvec on the float32 PackedT3 vs CPU {d:.1e} (relative)')
    assert d < MATVEC_BAR


def test_diis_without_t3():
    mf, gs, _, _ = system('h2o_631g')
    s = Numerics(ccsdt=CCSDTNumerics(energy_tol=1e-12, normt_tol=1e-10, max_cycle=200, diis_t3=False))
    g = rd.DeviceRCCSDTGroundState.from_mf(mf, s)
    print(f'H2O 6-31G DIIS on T1/T2 only - full DIIS: E {g.e_tot - gs.e_tot:.1e} Ha; cycles {g.record["cycles"]} vs '
          f'{gs.record["cycles"]}')
    assert g.converged and g.record['diis_t3'] is False and gs.record['diis_t3'] is True
    assert abs(g.e_tot - gs.e_tot) < GROUND_BAR


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_eomcc_on_device_ground_state(sector):
    mf, gs, _, ref = system('lih_sto3g')
    target = [gs.nocc - 1] if sector == 'ip' else [0]
    a = EOMCC(mf, ground_state=gs).kernel(sector, targets=target)
    b = EOMCC(mf, ground_state=ref).kernel(sector, targets=target)
    d = float(a.omega[0] - b.omega[0])
    print(f'LiH STO-3G {sector.upper()} root on the device ground state {a.omega[0]:.10f} Ha, '
          f'- on the restricted solver {d:.1e} Ha')
    assert abs(d) < ROOT_BAR


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_device_sector_on_packed_t3(sector):
    _, gs, _, _ = system('h2o_sto3g')
    h = gs.ham
    t1, t2ab = gs.restricted_t1_t2ab()
    d_sec = dev.DeviceEOMSector(sector, h.f, h.g_abab, h.no, t1, t2ab, gs.t3_source(), gs.e_cc,
                                block_elems=h.nv ** 3 * 2)
    cpu = RestrictedEOMSector(sector, h, gs.amplitudes, gs.e_cc)
    rng = np.random.default_rng(5)
    d = 0.0
    for _ in range(2):
        x = rng.standard_normal(cpu.dim)
        y, ref = d_sec.matvec(x), cpu.matvec(x)
        d = max(d, float(np.abs(y - ref).max() / np.abs(ref).max()))
    print(f'H2O STO-3G {sector.upper()}: device matvec on PackedT3 vs CPU {d:.1e} (relative)')
    assert d < MATVEC_BAR


def test_pyscf_globals_restored():
    system('h2o_sto3g')
    assert rccsdt.np is np and rccsdt.kernel is not rd._cc_loop
    assert rccsdt.RCCSDT.update_amps_ is rccsdt.update_amps_rccsdt_tri_
    assert rccsdt.unpack_t3_tri2block_ is rd.ORIG['unpack_t3_tri2block_']


@pytest.mark.parametrize('nvir', [3, 18])
@pytest.mark.parametrize('pattern', ['P3_full', 'P3_422', 'P3_201'])
def test_spin_sum_reference_follows_pyscf(pattern, nvir):
    """The python source of the spin summation (`check_kernels`' bar for r_spin_sum) = pyscf's compiled routine
    within 4 ulp of max|A| on any build, so a change of pyscf's semantics fails here while compiler fusion (the x86
    build of pyscf 2.13.1 differs from its source on the degenerate index classes, <= 1 ulp of max|A| measured) is
    tolerated."""
    nocc = 4
    ntri = rd.comb(nocc + 2, 3)
    x = np.random.default_rng(11).standard_normal((ntri, nvir, nvir, nvir))
    for alpha, beta in ((-1.0 / 6.0, 1.0), (1.0, 0.0), (0.5, 0.7)):
        c = x.copy()
        rd.ORIG['t3_spin_summation_inplace_'](c, ntri, nvir, pattern, alpha, beta)
        ref = rd._spin_sum_reference(x, nvir, pattern, alpha, beta)
        err = float(np.abs(ref - c).max()) / float(np.spacing(max(np.abs(x).max(), np.abs(c).max())))
        print(f'{pattern} nvir {nvir} alpha {alpha:.4g} beta {beta:.4g}: max |reference - pyscf| = {err:.2f} ulp')
        assert err <= 4.0


def test_rccsdt_on_gpu():
    """The CUDA kernels = pyscf's routines (bitwise), and the cupy run = the numpy one (GPU gate)."""
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no visible device
        pytest.skip('no CUDA device')
    assert rd.check_kernels()
    mf, gs, _, _ = system('h2o_631g')
    gd = rd.DeviceRCCSDTGroundState.from_mf(mf, TIGHT, xp=cupy)
    d = gd.e_tot - gs.e_tot
    d_t3 = float(np.abs(cupy.asnumpy(gd.t3p) - gs.t3p).max())
    print(f'H2O 6-31G: E(cupy) - E(numpy) {d:.1e} Ha, T3 {d_t3:.1e}')
    assert abs(d) < GROUND_BAR and d_t3 < AMP_BAR


def test_fp32_storage_on_gpu():
    """Float32 T3/R3 storage on a device (float32 kernels, checked by check_kernels) = the numpy float32 run (GPU
    gate)."""
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no visible device
        pytest.skip('no CUDA device')
    assert rd.check_kernels()
    mf, _, g32, _ = fp32_system('h2o_631g')
    gd = rd.DeviceRCCSDTGroundState.from_mf(mf, FP32, xp=cupy)
    d = gd.e_tot - g32.e_tot
    d_t3 = float(np.abs(gd.t3_packed_host() - g32.t3_packed_host()).max())
    print(f'H2O 6-31G float32 storage: E(cupy) - E(numpy) {d:.1e} Ha, T3 {d_t3:.1e}')
    assert gd.t3p.store == np.float32 and abs(d) < GROUND_BAR and d_t3 < FP32_AMP_BAR


def test_ao2mo_is_pyscfs_own_under_a_device_mode():
    """The integrals of a rank thread are pyscf's host ao2mo whatever device_mode another rank thread of the process
    is in (a stand-in module whose array functions refuse numpy input, as cupy's do; no device needed)."""
    class Refusing:
        def __getattr__(self, name):
            if name == 'ascontiguousarray':
                def refuse(*a, **k):
                    raise TypeError('numpy input to a device array function')
                return refuse
            return getattr(np, name)

    mf = scf.RHF(gto.M(verbose=0, **SYSTEMS['h2o_sto3g'])).run(conv_tol=1e-12)
    mycc = rd.RCCSDT(mf)
    with rd.device_mode(Refusing()):
        eris = mycc.ao2mo(mycc.mo_coeff)
    assert isinstance(eris.pppp, np.ndarray) and eris.pppp.shape == (7,) * 4
