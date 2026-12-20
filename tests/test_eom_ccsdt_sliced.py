"""Sliced EA-EOM-CCSDT (src/SingleReference/CC/ccsdt/eom/ea_sliced.py), run with numpy as the array module and simulated
ranks.

Gates (method - reference):
  * layout round trip: restricted packed vector -> rank-major padded layout -> back, exact;
  * sliced matvec, every rank's rows assembled (slab chunks of a few elements, so every contraction is chunked) =
    DeviceEOMSector EA matvec on the same amplitudes, relative to |M x|, <= MATVEC_BAR, on 1 to 3 ranks; the
    assembled image is the same for every rank count to rounding (<= MATVEC_BAR relative);
  * the root following the LUMO by Solvers.distributed_davidson on the sliced rows (LocalRows) = the dense root of
    the CPU realization <= ROOT_BAR Ha, on 1 and 2 ranks; the host and device stores give the same root bit for bit;
  * the matvec profile records the slab unpack and pack times.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from pyscf import gto, scf  # noqa: E402

from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.collectives import collectives  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.CC.ccsdt.eom import ip_ea_device as dev  # noqa: E402
from src.SingleReference.CC.ccsdt.eom import ea_sliced as sl  # noqa: E402
from src.SingleReference.CC.ccsdt.eom.ip_ea_restricted import RestrictedEOMSector, RestrictedGroundState  # noqa: E402
from src.Solvers.distributed_davidson import DistributedDavidson  # noqa: E402

TIGHT_GROUND = Numerics().derive('a tight ground state', ccsdt={'ref_tol': 1e-11})

SYSTEMS = {
    'h2o_631g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g'),
    'lih_sto3g': dict(atom='Li 0 0 0; H 0 0 1.5949', basis='sto-3g'),
    'h2o_sto3g': dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g'),
}
MATVEC_BAR = 1e-12        # relative to |M x|
ROOT_BAR = 1e-10          # Ha
CHUNK = 7                 # elements of one slab chunk: every slab read is cut
_CACHE = {}


def system(name):
    if name not in _CACHE:
        mf = scf.RHF(gto.M(verbose=0, **SYSTEMS[name])).run(conv_tol=1e-12)
        _CACHE[name] = RestrictedGroundState.from_mf(mf, TIGHT_GROUND)
    return _CACHE[name]


def _args(gs):
    h = gs.ham
    t1, t2aa, t2ab, t3aaa, t3aab, t3abb = gs.amplitudes
    return (h.f, h.g_abab, h.no, t1, t2ab, dev.DenseT3(t3aab), gs.e_cc), dict(block_elems=h.nv ** 3 * 2)


def sliced(gs, coll, chunk=CHUNK, xp=np):
    a, kw = _args(gs)
    return sl.SlicedEASector(*a, xp=xp, coll=coll, chunk_elems=chunk, **kw)


def trial_vectors(dim, n=2, seed=11):
    rng = np.random.default_rng(seed)
    return [x / np.linalg.norm(x) for x in rng.standard_normal((n, dim))]


def check_layout(name, ranks):
    gs = system(name)
    cpu = RestrictedEOMSector('ea', gs.ham, gs.amplitudes, gs.e_cc)
    lay = sl.EALayout(gs.ham.no, gs.ham.nv, ranks)
    x = trial_vectors(cpu.dim, 1)[0]
    back = lay.to_packed(lay.from_packed(x, cpu.blocks), cpu.blocks)
    ok = lay.dim == cpu.dim and np.array_equal(back, x)
    print(f'{name} {ranks} rank(s): layout dim {lay.dim} (restricted {cpu.dim}), round trip exact: '
          f'{"OK" if ok else "FAIL"}')
    return ok


def assembled(name, ranks, xs, chunk=CHUNK):
    """Every rank's rows of the sliced image of each x (restricted packed), assembled to the restricted layout."""
    gs = system(name)
    cpu = RestrictedEOMSector('ea', gs.ham, gs.amplitudes, gs.e_cc)

    def rank(comm):
        s = sliced(gs, collectives(comm), chunk)
        ys = [s.matvec_local(s.layout.from_packed(x, cpu.blocks)) for x in xs]
        return s.layout, ys, s.profile
    res = run_simulated(rank, ranks)
    lay = res[0][0]
    out = []
    for n in range(len(xs)):
        full = np.concatenate([r[1][n] for r in res])
        out.append(lay.to_packed(full, cpu.blocks))
    return out, res[0][2]


def check_matvec(name, rank_counts, chunk=CHUNK):
    gs = system(name)
    a, kw = _args(gs)
    full = dev.DeviceEOMSector('ea', *a, **kw)
    xs = trial_vectors(full.dim)
    ref = [full.matvec(x) for x in xs]
    images, ok = {}, True
    for ranks in rank_counts:
        ys, prof = assembled(name, ranks, xs, chunk)
        images[ranks] = ys
        d = max(float(np.max(np.abs(y - r)) / np.linalg.norm(r)) for y, r in zip(ys, ref))
        has = all(k in prof[0] for k in ('r3_unpack_s', 'pack_s')) and 'wall_s' in prof[0]
        good = d < MATVEC_BAR and has
        ok &= good
        print(f'{name} EA {ranks} rank(s): sliced matvec vs full device matvec {d:.1e} (relative), profile '
              f'{sorted(prof[0])}: {"OK" if good else "FAIL"}')
    r0 = images[rank_counts[0]]
    spread = max(float(np.max(np.abs(y - z)) / np.linalg.norm(z)) for r in rank_counts for y, z in zip(images[r], r0))
    ok &= spread < MATVEC_BAR
    print(f'{name} EA: spread over {rank_counts} ranks {spread:.1e} (relative): {"OK" if spread < MATVEC_BAR else "FAIL"}')
    return ok


def check_followed_root(name, ranks):
    gs = system(name)
    cpu = RestrictedEOMSector('ea', gs.ham, gs.amplitudes, gs.e_cc)
    w = cpu.dense_roots()[0]

    def rank(comm, store):
        coll = collectives(comm)
        s = sliced(gs, coll)
        solver = DistributedDavidson(coll, s.layout.dim, local=s.local_rows(), max_space=24, store=store)
        root = solver.follow(0, tol_residual=1e-10, tol_eig=1e-13)
        return root.e, root.converged, solver.weights(root.x, 0, s.n1)[1]
    res = {store: run_simulated(rank, ranks, store) for store in ('device', 'host')}
    e = res['device'][0][0]
    d = float(np.min(np.abs(w - e)))
    same = all(r[0] == e for st in res for r in res[st])
    ok = d < ROOT_BAR and same and all(r[1] for st in res for r in res[st]) and res['device'][0][2] > 0.5
    print(f'{name} EA {ranks} rank(s): followed LUMO root omega {e:.10f} Ha vs dense {d:.1e} Ha, host = device store '
          f'and ranks agree bitwise {same} (target weight {res["device"][0][2]:.3f}): {"OK" if ok else "FAIL"}')
    return ok


@pytest.mark.parametrize('name, ranks', [('lih_sto3g', 1), ('lih_sto3g', 3), ('h2o_631g', 2)])
def test_layout_round_trip(name, ranks):
    assert check_layout(name, ranks)


@pytest.mark.parametrize('name', ['lih_sto3g', 'h2o_sto3g'])
def test_sliced_matvec(name):
    assert check_matvec(name, (1, 2, 3))


def test_sliced_matvec_631g():
    """All three 3p2h blocks populated (H2O 6-31G, 8 virtuals), slab chunks of 4096 elements."""
    assert check_matvec('h2o_631g', (1, 2), chunk=4096)


@pytest.mark.parametrize('ranks', [1, 2])
@pytest.mark.parametrize('name', ['lih_sto3g', 'h2o_sto3g'])
def test_followed_root(name, ranks):
    assert check_followed_root(name, ranks)


def test_sliced_matvec_on_gpu():
    """The sliced matvec with cupy arrays (slab unpack kernel checked against the array version on first use) = the
    numpy one (GPU gate of the sliced layout)."""
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no visible device
        pytest.skip('no CUDA device')
    gs = system('h2o_631g')
    cpu = RestrictedEOMSector('ea', gs.ham, gs.amplitudes, gs.e_cc)
    h = gs.ham
    t1, t2aa, t2ab, t3aaa, t3aab, t3abb = gs.amplitudes
    ref = sliced(gs, collectives(), chunk=4096)
    s = sl.SlicedEASector(h.f, h.g_abab, h.no, t1, t2ab, dev.DenseT3(t3aab, xp=cupy), gs.e_cc, xp=cupy,
                          coll=collectives(xp=cupy), chunk_elems=4096, block_elems=h.nv ** 3 * 2)
    for x in trial_vectors(cpu.dim):
        xl = ref.layout.from_packed(x, cpu.blocks)
        y0 = ref.matvec_local(xl)
        y = cupy.asnumpy(s.matvec_local(cupy.asarray(xl)))
        assert float(np.max(np.abs(y - y0)) / np.linalg.norm(y0)) < MATVEC_BAR
    assert s.layout.kernel_checked


if __name__ == '__main__':
    good = all(check_layout(n, r) for n, r in [('lih_sto3g', 1), ('lih_sto3g', 3), ('h2o_631g', 2)])
    good &= all(check_matvec(n, (1, 2, 3)) for n in ('lih_sto3g', 'h2o_sto3g'))
    good &= check_matvec('h2o_631g', (1, 2), chunk=4096)
    good &= all(check_followed_root(n, r) for n in ('lih_sto3g', 'h2o_sto3g') for r in (1, 2))
    print('\nALL PASSED' if good else '\nFAILURES DETECTED')
    sys.exit(0 if good else 1)
