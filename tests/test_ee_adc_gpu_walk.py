"""ADC(2) walks on the device of the run's Numerics (numerics.layout.device):
the walk driver's --device, the force's own solves, rank counts on the device,
and a walk's progress across devices. Water 6-31G, frozen core, cc-pvdz-ri,
one occupied orbital per tile and 20 auxiliary functions per chunk.

  1. --device reaches layout.device (adc2_numerics; 'cpu' where not given);
     'gpu' without CuPy or a GPU is refused before any work, and --device
     with --method gwbse is refused.
  2. The force on 'gpu' builds every operator of its own on the device, the
     afresh re-solve of the tiled and of the dense route included, and gives
     the CPU force within the cross-BLAS bars (gradient, root); the same
     calls on 'cpu' give the CPU force bit for bit. Before the force took the
     run's Numerics its re-solve was built on the host.
  3. A polish on an operator held on another device than the run's is
     refused (no device switch between a call and its force); on the same
     device it holds.
  4. 1, 2 and 4 ranks (simulated) on the device: the fold's products (A_eff
     with |Y|^2, the fold images, the doubles overlap) and the force's roots
     are the same bits at every rank count and on every rank.
  5. A walk's progress names its device; resumed on the same device it is
     the walk state; on another device a state that holds no orbitals (an
     ADC(2) walk's) is resumed and says from which device, one that holds a
     surface's orbitals is refused; a progress record that names no device
     was written on the host.

Without CuPy (this workstation) the device runs on the CPU through the
stand-in of test_ee_ri_fold_device (NumPy arrays, each CUDA kernel's text
compiled as a C loop); with CuPy and a GPU it runs on the GPU.

As a script, under MPI with one GPU per rank (the GPU gate):

    srun -n K python tests/test_ee_adc_gpu_walk.py ranks OUT_K.npz
    python tests/test_ee_adc_gpu_walk.py compare OUT_1.npz OUT_2.npz OUT_4.npz

writes the products, roots and forces of item 4 at K ranks, then exits 0
where every file holds the same bits.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.Base.utils import device as dv
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm, is_root
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.adc import ee_gradient as eg
from src.photophysics import solvated
from src.photophysics.store import Store, StoreRefused
from src.photophysics.walks import progress_writer, walk_progress
from src.SingleReference.ADC.eeADC import ee_ri_fold, ee_ri_fold_device
from tests import pins
from tests import test_ee_ri_fold_device as stand_in
from tests.adc_common import ATOMS, AUX, df_rhf, molecule

ON_GPU = Numerics(layout={'device': 'gpu'})
ON_CPU = Numerics()
NF = 1
TILE_GB = 1e-9
AUX_CHUNK = 20
RANKS = (1, 2, 4)


def water():
    mol = molecule(ATOMS, basis='6-31g')
    mf = df_rhf(mol, 1e-12, 1e-10)
    mf.kernel()
    return mol, mf


@pytest.fixture(scope='module')
def system():
    return water()


@pytest.fixture
def on_device(monkeypatch):
    """The device: CuPy's where it runs, else the C stand-in."""
    if dv.cupy_module() is not None:
        yield dv.device_of(ON_GPU)
        return
    if stand_in.CC is None:
        pytest.skip('neither CuPy nor a C compiler for the kernel stand-in')
    with tempfile.TemporaryDirectory() as work:
        monkeypatch.setattr(ee_ri_fold_device, 'BACKEND', stand_in.StandIn(work))
        monkeypatch.setattr(dv, 'cupy_module', lambda: dv.NumPyStandIn())
        yield dv.device_of(ON_GPU, backend=dv.NumPyStandIn())


def _xyz(tmp_path):
    path = tmp_path / 'water.xyz'
    path.write_text(f'{len(ATOMS)}\nwater\n' + ''.join(
        f'{s} {x} {y} {z}\n' for s, (x, y, z) in ATOMS))
    return str(path)


# ---------------------------------------------------------------- 1. --device
def test_device_option_reaches_the_numerics(tmp_path, monkeypatch):
    base = ['--xyz', _xyz(tmp_path), '--basis', '6-31g', '--environment', 'gas',
            '--saddle-check', '0', '--out', str(tmp_path / 'rec.json')]
    args = solvated._parse_args(base)
    assert args.device is None
    solvated._check_args(args, molecule(ATOMS))
    assert args.device == 'cpu'
    assert solvated.adc2_numerics(args).layout.device == 'cpu'

    args = solvated._parse_args(base + ['--device', 'gpu'])
    monkeypatch.setattr(dv, 'cupy_module', lambda: None)
    with pytest.raises(SystemExit, match='--device gpu'):
        solvated.adc2_numerics(args)
    monkeypatch.setattr(dv, 'cupy_module', lambda: dv.NumPyStandIn())
    num = solvated.adc2_numerics(args)
    assert num.layout.device == 'gpu'
    # the walk's own numerics, derived from the run's, keep the device
    assert num.derive('a walk caps its cycles', scf={'max_cycle': 3}).layout.device == 'gpu'

    gw = solvated._parse_args(base + ['--method', 'gwbse', '--device', 'gpu'])
    with pytest.raises(SystemExit, match='--device'):
        solvated._check_args(gw, None)


# ------------------------------------------------------- 2. the force's solves
def _spy(monkeypatch):
    """The devices of every RIFoldADC2 built from here on."""
    built = []
    init = ee_ri_fold.RIFoldADC2.__init__

    def spied(self, *args, **kw):
        init(self, *args, **kw)
        built.append(self.device)
    monkeypatch.setattr(ee_ri_fold.RIFoldADC2, '__init__', spied)
    return built


def _forces(mol, mf, numerics):
    tiled = eg.adc2_force_tiled(mf, mol, 'triplet', frozen=NF, auxbasis=AUX,
                                tile_gb=TILE_GB, aux_chunk=AUX_CHUNK, numerics=numerics)
    with distributed(None):
        dense = eg.adc2_force(mf, mol, 'singlet', frozen=NF, auxbasis=AUX,
                              numerics=numerics)
    return tiled, dense


def test_force_solves_on_the_runs_device(system, on_device, monkeypatch):
    mol, mf = system
    cpu = _forces(mol, mf, ON_CPU)
    again = _forces(mol, mf, Numerics(layout={'device': 'cpu'}))
    for (F, info), (G, other) in zip(cpu, again):
        assert np.array_equal(F, G) and info['omega'] == other['omega']
    built = _spy(monkeypatch)
    gpu = _forces(mol, mf, ON_GPU)
    assert built and set(built) == {'gpu'}, built
    with pins.on_device(on_device):
        for (F, info), (G, other) in zip(cpu, gpu):
            pins.assert_within_class(G, F, quantity='gradient', label='force')
            pins.assert_within_class(other['omega'], info['omega'], quantity='root',
                                     label='omega')
            assert other['index'] == info['index'] and not other['flags']


# ---------------------------------------------------- 3. no device switch
def test_polish_refuses_another_device(system, on_device):
    mol, mf = system
    op, _, out = eg.solve_root(mol, mf, 'triplet', 3, NF, AUX, tile_gb=TILE_GB,
                               numerics=ON_GPU)
    assert op.device == 'gpu'
    y, omega = np.asarray(out['y'])[:, 0], float(out['omega'][0])
    with pytest.raises(ValueError, match='does not change device'):
        eg.polish_root(op, y, omega, ON_CPU)
    with pytest.raises(ValueError, match='does not change device'):
        eg.adc2_force_tiled(mf, mol, 'triplet', frozen=NF, auxbasis=AUX,
                            tile_gb=TILE_GB, numerics=ON_CPU, solved=(op, 0, y, omega))
    held = eg.polish_root(op, y, omega, ON_GPU)
    assert held['converged'] and held['overlap'] > 0.99


# ------------------------------------------------------- 4. rank counts
def device_run(comm, mol, mf):
    """The fold's products and the force's roots and forces on the device over
    comm's ranks (None: serial), as host arrays by name."""
    f = ee_ri_fold.bare_factors(mol, mf, frozen=NF, auxbasis=AUX, comm=comm,
                                aux_chunk=AUX_CHUNK)
    out = {}
    for spin in ee_ri_fold.SPINS:
        op = ee_ri_fold.RIFoldADC2(f, spin, tile_gb=TILE_GB, comm=comm,
                                   aux_chunk=AUX_CHUNK, numerics=ON_GPU)
        rng = np.random.default_rng(5)
        U = rng.standard_normal((op.n, 2))
        w1, w2 = 0.5 * op.d_min, 0.8 * op.d_min
        AU, nrm = op.apply(U, [w1, w2])
        MU, F = op.fold_images(U, [w1, w2], derivative=[False, True])
        dots = [op.doubles_dot(U[:, 0], w1, U[:, 0], w1),
                op.doubles_dot(U[:, 0], w1, U[:, 1], w2)]
        _, _, roots = eg.solve_root(mol, mf, spin, 3, NF, AUX, tile_gb=TILE_GB,
                                    comm=comm, aux_chunk=AUX_CHUNK, factors=f,
                                    numerics=ON_GPU)
        force, info = eg.adc2_force_tiled(mf, mol, spin, frozen=NF, auxbasis=AUX,
                                          tile_gb=TILE_GB, comm=comm,
                                          aux_chunk=AUX_CHUNK, numerics=ON_GPU)
        out.update({f'{spin}_apply': AU, f'{spin}_norm': np.asarray(nrm),
                    f'{spin}_M': MU, f'{spin}_images': F, f'{spin}_dots': np.array(dots),
                    f'{spin}_omega': np.asarray(roots['omega']),
                    f'{spin}_y': np.asarray(roots['y']), f'{spin}_force': force,
                    f'{spin}_force_omega': np.array([info['omega']])})
    return out


def _same_bits(a, b):
    return sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)


def _quantity(key):
    """The class bar of one output of `device_run`: the force a gradient, the
    Davidson vectors a vector, every other (products, images, dots, roots)
    roots and matrix elements in Ha."""
    if key.endswith('_force'):
        return 'gradient'
    return 'vector' if key.endswith('_y') else 'root'


def test_rank_counts_are_bitwise_on_the_device(system, on_device):
    """Bitwise on a real GPU and on the recording BLAS. On the stand-in under
    another host BLAS the ranks are threads of one process whose GEMMs run
    at another thread count and call shape than the serial run's, so each
    output is held to the cross-BLAS bar of its quantity class instead."""
    mol, mf = system
    exact = (pins.blas_identity() == pins.RECORDING_BLAS
             or not isinstance(dv.cupy_module(), dv.NumPyStandIn))
    serial = device_run(None, mol, mf)
    for size in RANKS[1:]:
        outs = run_simulated(device_run, size, mol, mf)
        if exact:
            differ = [r for r, o in enumerate(outs) if not _same_bits(o, serial)]
            assert not differ, (size, differ, [k for k in serial
                                               if not np.array_equal(outs[differ[0]][k],
                                                                     serial[k])])
            continue
        for r, out in enumerate(outs):
            assert sorted(out) == sorted(serial), (size, r, sorted(out))
            for key in serial:
                pins.assert_within_class(out[key], serial[key], quantity=_quantity(key),
                                         label=(size, r, key))


# ------------------------------------------------------- 5. progress
def _state(surface=None):
    return {'coords': np.zeros(9), 'hessian': None, 'history': [], 'pass': 0,
            'energy': -1.0, 'surface': surface}


def test_progress_names_its_device(tmp_path):
    store = Store.at(tmp_path / 'walks')
    start, stamp = molecule(ATOMS), {'kind': 'S1'}
    progress_writer(store, 'p', stamp, start, 'gpu')(_state())
    assert store.held('p')['record']['device'] == 'gpu'
    same = walk_progress(store, 'p', stamp, start, 'gpu')
    assert 'resumed_from_device' not in same and same['energy'] == -1.0
    moved = walk_progress(store, 'p', stamp, start, 'cpu')
    assert moved['resumed_from_device'] == 'gpu' and moved['energy'] == -1.0

    held = {'chain_mean_field': {'mo_coeff': np.eye(2)}}
    progress_writer(store, 'q', stamp, start, 'cpu')(_state(held))
    assert walk_progress(store, 'q', stamp, start, 'cpu')['surface'] is not None
    with pytest.raises(StoreRefused, match='cannot check'):
        walk_progress(store, 'q', stamp, start, 'gpu')

    # written before progress records named their device: on the host
    store.write('r', {'start_bohr': np.array(start.atom_coords(), float),
                      'state': _state()}, stamp)
    assert 'resumed_from_device' not in walk_progress(store, 'r', stamp, start)
    assert walk_progress(store, 'r', stamp, start, 'gpu')['resumed_from_device'] == 'cpu'


# ------------------------------------------------------- the GPU gate's script
def _ranks(path):
    comm, _, size = grid_comm()
    mol, mf = water()
    with distributed(None if size == 1 else comm):
        out = device_run(None if size == 1 else comm, mol, mf)
    if is_root() or comm is None or comm.Get_rank() == 0:
        np.savez(path, ranks=np.array(size), **out)
    return 0


def _compare(paths):
    held = [dict(np.load(p)) for p in paths]
    for h in held:
        h.pop('ranks')
    bad = [p for p, h in zip(paths[1:], held[1:]) if not _same_bits(h, held[0])]
    print('same bits' if not bad else f'other bits than {paths[0]}: {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'ranks':
        sys.exit(_ranks(sys.argv[2]))
    if len(sys.argv) > 2 and sys.argv[1] == 'compare':
        sys.exit(_compare(sys.argv[2:]))
    sys.exit(pytest.main([__file__, '-q']))
