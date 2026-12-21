"""Device realization of the restricted IP/EA-EOM-CCSDT matvec (src/SingleReference/CC/ccsdt/eom/ip_ea_device.py), run
with numpy as the array module and simulated ranks.

Gates (method - reference):
  * matvec with T3 blocked two occupied indices at a time: = RestrictedEOMSector.matvec on the same amplitudes,
    relative to |M x|, <= MATVEC_BAR (H2O and Ne 6-31G on one rank; H2O and LiH STO-3G on 1 to 3 ranks with every
    contraction shared);
  * matvec from pyscf's packed RCCSDT T3 (PackedT3) = RestrictedEOMSector on the same amplitudes unpacked;
  * pyscf RCCSDT energy = ground.restricted CCSDT energy (both converged tightly) <= GROUND_BAR Ha;
  * the root following the HOMO (IP) / LUMO (EA) by Solvers.distributed_davidson on the device matvec = the dense
    root of the CPU realization <= ROOT_BAR Ha, on 1 and 2 ranks.
A cupy run of the same checks is skipped without cupy (the GPU gate of the device path).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from pyscf import gto, scf  # noqa: E402

from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.collectives import collectives, to_host  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.CC.ccsdt.eom import ip_ea_device as dev  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import (RestrictedEOMSector, RestrictedGroundState,  # noqa: E402
                                                         RestrictedHamiltonian)
from src.Solvers.distributed_davidson import DistributedDavidson  # noqa: E402

TIGHT_GROUND = Numerics().derive('a tight ground state', ccsdt={'ref_tol': 1e-11})

SYSTEMS = {
    'h2o_631g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g'),
    'ne_631g': dict(atom='Ne 0 0 0', basis='6-31g'),
    'h2o_sto3g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g'),
    'lih_sto3g': dict(atom='Li 0 0 0; H 0 0 1.5949', basis='sto-3g'),
}
# the matvec on the larger systems, on one rank; ranks, pyscf's packed T3 and the followed roots (against the dense
# spectrum) on the small ones
LARGE, SMALL = ('h2o_631g', 'ne_631g'), ('h2o_sto3g', 'lih_sto3g')
MATVEC_BAR = 1e-12        # relative to |M x|
GROUND_BAR = 1e-10        # Ha
ROOT_BAR = 1e-10          # Ha
_CACHE = {}


def system(name):
    if name not in _CACHE:
        mf = scf.RHF(gto.M(verbose=0, **SYSTEMS[name])).run(conv_tol=1e-12)
        _CACHE[name] = (mf, RestrictedGroundState.from_mf(mf, TIGHT_GROUND))
    return _CACHE[name]


def device_sector(sector, gs, t3=None, coll=None, block_elems=None):
    h = gs.ham
    t1, t2aa, t2ab, t3aaa, t3aab, t3abb = gs.amplitudes
    return dev.DeviceEOMSector(sector, h.f, h.g_abab, h.no, t1, t2ab, t3 if t3 is not None else dev.DenseT3(t3aab),
                               gs.e_cc, xp=np, coll=coll,
                               block_elems=block_elems if block_elems is not None else h.nv ** 3 * 2)


def trial_vectors(dim, n=3, seed=7):
    rng = np.random.default_rng(seed)
    return [x / np.linalg.norm(x) for x in rng.standard_normal((n, dim))]


def rel_diff(y, ref):
    return float(np.max(np.abs(to_host(y) - ref)) / np.linalg.norm(ref))


def check_matvec(name, sector, ranks, monkeypatch):
    """Device matvec (T3 blocked two occupied indices at a time) = CPU, every contraction shared over the ranks."""
    mf, gs = system(name)
    cpu = RestrictedEOMSector(sector, gs.ham, gs.amplitudes, gs.e_cc)
    xs = trial_vectors(cpu.dim)
    ref = [cpu.matvec(x) for x in xs]
    monkeypatch.setattr(dev, 'EOM_DEVICE_SPLIT_MIN_FLOPS', 0.0)

    def rank(comm):
        d = device_sector(sector, gs, coll=collectives(comm))
        return [to_host(d.matvec(x)) for x in xs]
    per_rank = run_simulated(rank, ranks)
    d = max(rel_diff(y, r) for ys in per_rank for y, r in zip(ys, ref))
    spread = max(float(np.max(np.abs(a - b))) for ys in per_rank for a, b in zip(ys, per_rank[0]))
    ok = d < MATVEC_BAR and spread == 0.0
    print(f'{name} {sector.upper()} {ranks} rank(s): device matvec vs CPU {d:.1e} (relative), rank spread '
          f'{spread:.1e}: {"OK" if ok else "FAIL"}')
    return ok


_PYSCF = {}


def pyscf_rccsdt(mf):
    key = mf.mol.atom, mf.mol.basis
    if key not in _PYSCF:
        _PYSCF[key] = _pyscf_rccsdt(mf)
    return _PYSCF[key]


def _pyscf_rccsdt(mf):
    from pyscf.cc import rccsdt
    cc = rccsdt.RCCSDT(mf)
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle, cc.verbose = 1e-13, 1e-11, 300, 0
    cc.kernel()
    tri_map, tri_mask, _ = cc.setup_tri2block()
    return cc, tri_map, tri_mask


def check_packed_t3(name, sector):
    """Device matvec from pyscf's packed T3 = CPU realization on the same amplitudes; pyscf = ground.restricted."""
    mf, gs = system(name)
    cc, tri_map, tri_mask = pyscf_rccsdt(mf)
    t1, t2, t3p = cc.tamps
    no, nv = t1.shape
    t3f = cc.tamps_tri2full(t3p)
    t1w = np.ascontiguousarray(t1.T)
    t2ab = np.ascontiguousarray(t2.transpose(2, 3, 0, 1))
    aab = np.ascontiguousarray((t3f - t3f.transpose(1, 0, 2, 3, 4, 5)).transpose(3, 4, 5, 0, 1, 2))
    amps = (t1w, t2ab - t2ab.transpose(1, 0, 2, 3), t2ab, dev.same_spin_t3(aab), aab,
            np.ascontiguousarray(np.einsum('bcajki->abcijk', aab)))
    h = gs.ham
    e_cc = gs.e_cc - gs.e_tot + cc.e_tot          # electronic energy of the pyscf amplitudes
    cpu = RestrictedEOMSector(sector, RestrictedHamiltonian(h.f, h.g_aaaa, h.g_abab, h.no), amps, e_cc)
    d_dev = dev.DeviceEOMSector(sector, h.f, h.g_abab, no, t1w, t2ab,
                                dev.PackedT3(t3p, tri_map, tri_mask, no, nv), e_cc, block_elems=nv ** 3 * 2)
    xs = trial_vectors(cpu.dim)
    d = max(rel_diff(d_dev.matvec(x), cpu.matvec(x)) for x in xs)
    d_e = abs(cc.e_tot - gs.e_tot)
    ok = d < MATVEC_BAR and d_e < GROUND_BAR
    print(f'{name} {sector.upper()}: packed-T3 device matvec vs CPU {d:.1e} (relative); pyscf RCCSDT - '
          f'restricted_solver energy {cc.e_tot - gs.e_tot:.1e} Ha: {"OK" if ok else "FAIL"}')
    return ok


def check_followed_root(name, sector, ranks):
    """HOMO (IP) or LUMO (EA) root by the distributed Davidson on the device matvec = CPU dense root."""
    mf, gs = system(name)
    cpu = RestrictedEOMSector(sector, gs.ham, gs.amplitudes, gs.e_cc)
    w = cpu.dense_roots()[0]
    target = gs.ham.no - 1 if sector == 'ip' else 0

    def rank(comm):
        coll = collectives(comm)
        d = device_sector(sector, gs, coll=coll)
        solver = DistributedDavidson(coll, d.dim, matvec=d.matvec, diag=d.diagonal(), max_space=24)
        root = solver.follow(target, tol_residual=1e-10, tol_eig=1e-13)
        return root.e, root.converged, solver.weights(root.x, target, d.n1)
    res = run_simulated(rank, ranks)
    e = res[0][0]
    d = float(np.min(np.abs(w - e)))
    spread = max(abs(r[0] - e) for r in res)
    ok = d < ROOT_BAR and all(r[1] for r in res) and res[0][2][1] > 0.5
    print(f'{name} {sector.upper()} {ranks} rank(s): followed root of orbital {target} omega {e:.10f} Ha vs dense '
          f'{d:.1e} Ha, rank spread {spread:.1e} (target weight {res[0][2][1]:.3f}): {"OK" if ok else "FAIL"}')
    return ok


SECTORS = ('ip', 'ea')
MATVEC_CASES = ([(n, s, 1) for n in LARGE for s in SECTORS]
                + [(n, s, r) for n in SMALL for s in SECTORS for r in (1, 2, 3)])
SMALL_CASES = [(n, s) for n in SMALL for s in SECTORS]


@pytest.mark.parametrize('name, sector, ranks', MATVEC_CASES)
def test_device_matvec(name, sector, ranks, monkeypatch):
    assert check_matvec(name, sector, ranks, monkeypatch)


@pytest.mark.parametrize('name, sector', SMALL_CASES)
def test_packed_t3_matvec(name, sector):
    assert check_packed_t3(name, sector)


@pytest.mark.parametrize('ranks', [1, 2])
@pytest.mark.parametrize('name, sector', SMALL_CASES)
def test_followed_root(name, sector, ranks):
    assert check_followed_root(name, sector, ranks)


def test_device_matvec_on_gpu():
    """The device matvec with cupy arrays = CPU (GPU gate of the device path)."""
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no visible device
        pytest.skip('no CUDA device')
    mf, gs = system('h2o_sto3g')
    h = gs.ham
    t1, t2aa, t2ab, t3aaa, t3aab, t3abb = gs.amplitudes
    for sector in ('ip', 'ea'):
        cpu = RestrictedEOMSector(sector, gs.ham, gs.amplitudes, gs.e_cc)
        d = dev.DeviceEOMSector(sector, h.f, h.g_abab, h.no, t1, t2ab, dev.DenseT3(t3aab, xp=cupy), gs.e_cc,
                                xp=cupy, block_elems=h.nv ** 3 * 2)
        for x in trial_vectors(cpu.dim):
            assert rel_diff(d.matvec(cupy.asarray(x)), cpu.matvec(x)) < MATVEC_BAR


if __name__ == '__main__':
    good = True
    with pytest.MonkeyPatch.context() as mp:
        good &= all(check_matvec(n, s, r, mp) for n, s, r in MATVEC_CASES)
    good &= all(check_packed_t3(n, s) for n, s in SMALL_CASES)
    good &= all(check_followed_root(n, s, r) for n, s in SMALL_CASES for r in (1, 2))
    print('\nALL PASSED' if good else '\nFAILURES DETECTED')
    sys.exit(0 if good else 1)
