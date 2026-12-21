"""The folded ADC(2) product on the device (eeADC.ee_ri_fold_device), against
the CPU path of ee_ri_fold. Water 6-31G (DF-RHF), cc-pvdz-ri.

  1. A_eff U with |Y|^2, M U alone, the fold images at three frequencies with
     a derivative image, and the doubles overlap of one column with itself and
     of two columns at two frequencies equal the CPU path's to 1e-12
     relative: singlet and triplet, ADC(2) and spin-component scaled, one
     tile and one tile per occupied index; with a reaction field too.
  2. 1, 2 and 4 ranks (simulated), the factors split into auxiliary chunks:
     every product the same bits at every rank count and on every rank, the
     rank counts folding one correlation fit (`one_correlation_fit`).
  3. Frequencies taken in groups where Gam of all of them does not fit:
     the same bits as all at once.
  4. One copy back per product batch: nothing of doubles size (Gam, the
     dressed factor) reaches the host on one rank. Before the whole column
     went to the device, Gam of every tile and frequency did.
  5. An operator whose factors or working set do not fit the device's free
     memory is refused at construction; the singlet and triplet operators of
     one factor share its device copies; no MP1 amplitudes are kept on the
     host for a device operator.
  6. The MP1 amplitude pass (e_mp2, x_oo, x_vv, the diagonal) and the fold
     diagonal's model (its Laplace sums) built on the device equal the CPU
     path's to 1e-12 relative.
  7. The relaxed density's tile pieces (ee_relaxed_density.tiled_pieces) of
     a device operator, computed on the device: every piece equals the CPU
     path's to 1e-12 relative, singlet and triplet, with and without the
     doubles, one tile and one tile per occupied index.

With CuPy and a GPU every check runs on the GPU. Without (this
workstation) the device is the stand-in `StandIn`: NumPy arrays, each
ElementwiseKernel's CUDA text compiled as the body of a C loop. That checks
the kernels' arithmetic and the module's bookkeeping, not the device. The
free device memory of items 3 and 5 is set by replacing
ee_ri_fold_device.free_bytes.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import ADC2_SPIN_SCALING, EE_RI_TILE_GB
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import DFIntegrals, get_orbital_energies
from src.Base.utils import device as dv
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.ADC.eeADC import ee_relaxed_density, ee_ri_fold, ee_ri_fold_device
from tests.adc_common import ATOMS, AUX, WATER_ORIGIN, df_rhf, molecule, rhf_df

ON_GPU = Numerics(layout={'device': 'gpu'})
CC = shutil.which('cc') or shutil.which('clang') or shutil.which('gcc')
# the interpreter's architecture: on macOS a process translated from another
# one loads only libraries built for its own
ARCH = ['-arch', platform.machine()] if sys.platform == 'darwin' else []
_C_TYPES = {'float64': ('double', ctypes.c_double),
            'int64': ('long long', ctypes.c_longlong),
            'bool': ('bool', ctypes.c_bool)}
NF = 1
TILE_GB = 1e-9
AUX_CHUNK = 20
RANKS = (1, 2, 4)
# what the stand-in device claims free, bytes
FREE = 1 << 40


def _params(text):
    """[(raw, dtype, name)] of an ElementwiseKernel parameter list."""
    out = []
    for p in text.split(','):
        words = p.split()
        out.append((words[0] == 'raw', words[-2], words[-1]))
    return out


class _Kernel:
    """One ElementwiseKernel compiled for the CPU: the body runs once per
    element i of the output, as on the device."""

    def __init__(self, workdir, in_params, out_params, body, name):
        self.ins, (self.out,) = _params(in_params), _params(out_params)
        args = ['long long n__']
        for raw, dtype, pname in self.ins:
            c = _C_TYPES[dtype][0]
            args.append(f'const {c}* {pname}' if raw else f'{c} {pname}')
        args.append(f'{_C_TYPES[self.out[1]][0]}* out__')
        oc, oname = _C_TYPES[self.out[1]][0], self.out[2]
        src = ('#include <stdbool.h>\n'
               f'void {name}({", ".join(args)}) {{\n'
               '  for (long long i = 0; i < n__; ++i) {\n'
               f'    {oc} {oname};\n{body}\n    out__[i] = {oname};\n  }}\n}}\n')
        c_file = os.path.join(workdir, name + '.c')
        so = os.path.join(workdir, name + '.so')
        with open(c_file, 'w') as fh:
            fh.write(src)
        subprocess.run([CC, '-O1', '-shared', '-fPIC', *ARCH, '-o', so, c_file], check=True,
                       capture_output=True)
        self.fn = getattr(ctypes.CDLL(so), name)
        self.fn.restype = None

    def __call__(self, *args):
        *ins, out = args
        assert len(ins) == len(self.ins) and out.flags.c_contiguous
        cargs = [ctypes.c_longlong(out.size)]
        for (raw, dtype, _), a in zip(self.ins, ins):
            if raw:
                a = np.ascontiguousarray(a, float)
                cargs.append(a.ctypes.data_as(ctypes.c_void_p))
            else:
                cargs.append(_C_TYPES[dtype][1](a))
        cargs.append(out.ctypes.data_as(ctypes.c_void_p))
        self.fn(*cargs)
        return out


class StandIn(dv.NumPyStandIn):
    """The CuPy calls of ee_ri_fold_device on NumPy arrays (module
    docstring), `free` bytes of device memory claimed free. Each kernel is
    compiled once into `workdir` and shared: operators built on several
    simulated ranks at once ask for the same kernels together."""

    ascontiguousarray = staticmethod(np.ascontiguousarray)
    empty = staticmethod(np.empty)
    zeros = staticmethod(np.zeros)
    empty_like = staticmethod(np.empty_like)
    zeros_like = staticmethod(np.zeros_like)
    concatenate = staticmethod(np.concatenate)
    matmul = staticmethod(np.matmul)
    einsum = staticmethod(np.einsum)

    def __init__(self, workdir, free=FREE):
        super().__init__()
        self.workdir, self.free = workdir, free
        self._built, self._lock = {}, threading.Lock()
        self.cuda.runtime.memGetInfo = lambda: (self.free, self.free)

    def ElementwiseKernel(self, in_params, out_params, body, name):
        with self._lock:
            if name not in self._built:
                self._built[name] = _Kernel(self.workdir, in_params, out_params, body, name)
            return self._built[name]


@pytest.fixture(scope='module')
def workdir():
    if dv.cupy_module() is None and CC is None:
        pytest.skip('neither CuPy nor a C compiler for the kernel stand-in')
    with tempfile.TemporaryDirectory() as work:
        yield work


@pytest.fixture
def on_device(workdir, monkeypatch):
    """The device of ee_ri_fold_device: CuPy's where it runs, else the
    stand-in."""
    if dv.cupy_module() is None:
        monkeypatch.setattr(ee_ri_fold_device, 'BACKEND', StandIn(workdir))


def _free(monkeypatch, nbytes):
    """The device claims nbytes free from here on."""
    monkeypatch.setattr(ee_ri_fold_device, 'free_bytes', lambda dev: int(nbytes))


@pytest.fixture(scope='module')
def factors():
    mf = rhf_df(WATER_ORIGIN, '6-31g')
    no = mf.mol.nelectron // 2
    eps = np.asarray(get_orbital_energies(mf), float)
    B = DFIntegrals.from_scf(mf.mol, mf).B_aa
    return ee_ri_fold.RIFactors.from_full(eps, B, no)


@pytest.fixture(scope='module')
def water():
    mol = molecule(ATOMS, basis='6-31g')
    mf = df_rhf(mol, 1e-12, 1e-10)
    mf.kernel()
    return mol, mf


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def _products(op, n):
    """Every product of item 1 by name, host arrays."""
    rng = np.random.default_rng(3)
    U = rng.standard_normal((n, 2))
    w1, w2 = 0.5 * op.d_min, 0.8 * op.d_min
    AU, nrm = op.apply(U, [w1, w2])
    MU = op.apply(U)[0]
    MU2, F = op.fold_images(U, [w1, w2, w1], derivative=[False, False, True])
    u, v = U[:, 0], U[:, 1]
    return {'apply': AU, 'norm': np.asarray(nrm), 'M': MU, 'M again': MU2,
            'images': F[:2], 'derivative image': F[2],
            'doubles_dot (u, u)': np.array([op.doubles_dot(u, w1, u, w1)]),
            'doubles_dot (u, v)': np.array([op.doubles_dot(u, w1, v, w2)])}


def _compare(F, spin, scaling, tile_gb, rf=None):
    cpu = ee_ri_fold.RIFoldADC2(F, spin, scaling=scaling, tile_gb=tile_gb,
                                reaction_field=rf)
    dev = ee_ri_fold.RIFoldADC2(F, spin, scaling=scaling, tile_gb=tile_gb,
                                reaction_field=rf, numerics=ON_GPU)
    assert isinstance(dev.gpu, ee_ri_fold_device.DeviceFold)
    a, b = _products(dev, dev.n), _products(cpu, cpu.n)
    return {k: _rel(a[k], b[k]) for k in a}


CASES = [(spin, scaling, tile_gb)
         for spin in ee_ri_fold.SPINS
         for scaling in (None, ADC2_SPIN_SCALING['scs'], (1.2, 0.33))
         for tile_gb in (EE_RI_TILE_GB, TILE_GB)]


# ------------------------------------------------- 1. the CPU path's products
@pytest.mark.parametrize('spin,scaling,tile_gb', CASES)
def test_device_products_equal_the_cpu_path(factors, on_device, spin, scaling, tile_gb):
    err = _compare(factors, spin, scaling, tile_gb)
    assert max(err.values()) < 1e-12, err


def test_reaction_field_on_the_device(factors, on_device):
    rng = np.random.default_rng(7)
    n, ng = factors.no * factors.nv, 11
    V = 0.1 * rng.standard_normal((n, ng))
    A = rng.standard_normal((ng, ng))
    rf = ee_ri_fold.TransitionReactionField(V, -0.05 * (A @ A.T))
    err = _compare(factors, 'singlet', None, TILE_GB, rf)
    assert max(err.values()) < 1e-12, err


# ------------------------------------------------------- 2. rank counts
@pytest.mark.parametrize('tile_gb', (EE_RI_TILE_GB, TILE_GB))
def test_fold_diagonal_model_on_the_device(factors, on_device, tile_gb):
    """The fold diagonal's Laplace sums (P, H) and the model at two
    frequencies are the CPU path's to 1e-12 relative, for one batch of
    virtuals and points and for one virtual and one point at a time."""
    cpu = ee_ri_fold.RIFoldADC2(factors, 'singlet', tile_gb=tile_gb)
    dev = ee_ri_fold.RIFoldADC2(factors, 'singlet', tile_gb=tile_gb, numerics=ON_GPU)
    assert np.array_equal(dev.lap_t, cpu.lap_t)
    assert _rel(dev.lap_p, cpu.lap_p) < 1e-12
    assert _rel(dev.lap_h, cpu.lap_h) < 1e-12
    for w in (0.3 * cpu.d_min, 0.9 * cpu.d_min):
        assert _rel(dev.fold_diagonal(w), cpu.fold_diagonal(w)) < 1e-12


@pytest.mark.parametrize('spin,scaling,tile_gb', [('singlet', None, EE_RI_TILE_GB),
                                                   ('triplet', None, TILE_GB),
                                                   ('singlet', ADC2_SPIN_SCALING['scs'], TILE_GB),
                                                   ('triplet', (1.2, 0.33), EE_RI_TILE_GB)])
def test_amplitude_pass_on_the_device(factors, on_device, spin, scaling, tile_gb):
    """e_mp2, x_oo, x_vv and the second-order diagonal from the MP1 amplitude
    pass on the device are the CPU path's to 1e-12 relative."""
    cpu = ee_ri_fold.RIFoldADC2(factors, spin, scaling=scaling, tile_gb=tile_gb)
    dev = ee_ri_fold.RIFoldADC2(factors, spin, scaling=scaling, tile_gb=tile_gb,
                                numerics=ON_GPU)
    assert abs(dev.e_mp2 - cpu.e_mp2) < 1e-12 * abs(cpu.e_mp2)
    for name in ('x_oo', 'x_vv', 'diag'):
        assert _rel(getattr(dev, name), getattr(cpu, name)) < 1e-12, name


@pytest.mark.parametrize('spin,doubles,tile_gb', [('singlet', True, EE_RI_TILE_GB),
                                                   ('singlet', False, TILE_GB),
                                                   ('triplet', True, TILE_GB),
                                                   ('triplet', False, EE_RI_TILE_GB)])
def test_density_tiles_on_the_device(factors, on_device, spin, doubles, tile_gb):
    """Every piece of the relaxed density's tile pass of a device operator is
    the CPU path's to 1e-12 relative."""
    cpu = ee_ri_fold.RIFoldADC2(factors, spin, tile_gb=tile_gb)
    dev = ee_ri_fold.RIFoldADC2(factors, spin, tile_gb=tile_gb, numerics=ON_GPU)
    y = np.random.default_rng(5).standard_normal(cpu.n)
    y /= np.linalg.norm(y)
    omega = 0.5 * cpu.d_min
    a = ee_relaxed_density.tiled_pieces(cpu, y, omega, tile_gb=tile_gb, doubles=doubles)
    b = ee_relaxed_density.tiled_pieces(dev, y, omega, tile_gb=tile_gb, doubles=doubles)
    for name in ('g_oo', 'g_vv', 'GL', 'Goo', 'Xvv'):
        assert _rel(getattr(b, name), getattr(a, name)) < 1e-12, name


@pytest.fixture
def one_correlation_fit(monkeypatch):
    """Every rank count of a rank test folds one correlation fit, the first one
    built (on the serial path). The fit is a construction of its own per rank
    count (distributed_df.build_by_spectrum: pyscf's incore.cholesky_eri, column
    blocks by free memory, on one process; fixed column blocks over the ranks),
    and the two differ in the last bits where the BLAS depends on the block
    width: on some BLAS and CPU combinations by up to 1.1e-14 in |B|, on others
    not at all. The fold's own rank split is what these tests check; on one fit
    it is bitwise on both kinds."""
    real, held, lock = ee_ri_fold.correlation_df, {}, threading.Lock()

    def one_fit(mol, auxbasis, max_memory, comm=None):
        with lock:
            if 'fit' not in held:
                held['fit'] = real(mol, auxbasis, max_memory, None)
            return held['fit']

    monkeypatch.setattr(ee_ri_fold, 'correlation_df', one_fit)


def _rank_run(comm, mol, mf):
    f = ee_ri_fold.bare_factors(mol, mf, frozen=NF, auxbasis=AUX, comm=comm,
                                aux_chunk=AUX_CHUNK)
    out = {}
    for spin in ee_ri_fold.SPINS:
        op = ee_ri_fold.RIFoldADC2(f, spin, tile_gb=TILE_GB, comm=comm,
                                   aux_chunk=AUX_CHUNK, numerics=ON_GPU)
        out.update({f'{spin} {k}': v for k, v in _products(op, op.n).items()})
    return out


def test_rank_counts_are_bitwise(water, on_device, one_correlation_fit):
    mol, mf = water
    serial = _rank_run(None, mol, mf)
    for size in RANKS[1:]:
        for r, got in enumerate(run_simulated(_rank_run, size, mol, mf)):
            differ = [k for k in serial if not np.array_equal(got[k], serial[k])]
            assert not differ, (size, r, differ)


# ------------------------------------------------- 3. frequencies in groups
def test_frequency_groups_keep_the_bits(factors, on_device, monkeypatch):
    whole = ee_ri_fold.RIFoldADC2(factors, 'triplet', tile_gb=TILE_GB, numerics=ON_GPU)
    need = whole.gpu.need
    _free(monkeypatch, (need['working'] + 1.5 * need['gam_node'])
                    / ee_ri_fold_device.EE_RI_DEVICE_FREE_FRACTION)
    grouped = ee_ri_fold.RIFoldADC2(factors, 'triplet', tile_gb=TILE_GB, numerics=ON_GPU)
    assert grouped.gpu.node_room == 1 and whole.gpu.node_room > 3
    a, b = _products(grouped, grouped.n), _products(whole, whole.n)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def _grouped_run(comm, mol, mf):
    f = ee_ri_fold.bare_factors(mol, mf, frozen=NF, auxbasis=AUX, comm=comm,
                                aux_chunk=AUX_CHUNK)
    op = ee_ri_fold.RIFoldADC2(f, 'triplet', tile_gb=TILE_GB, comm=comm,
                               aux_chunk=AUX_CHUNK, numerics=ON_GPU)
    U = np.random.default_rng(4).standard_normal((op.n, 2))
    w = op.d_min * np.array([0.4, 0.6, 0.8])
    return (op.gpu.node_room, op.gpu.need,
            op.fold_images(U, w, derivative=[False, True, False])[1])


def test_ranks_take_the_same_frequency_groups(water, on_device, monkeypatch, one_correlation_fit):
    """Ranks holding unequal tile counts (3 ranks, 4 tiles) and so room for
    unequal frequency counts take the fewest, together; on one correlation
    fit (`one_correlation_fit`)."""
    mol, mf = water
    room, serial, whole = _grouped_run(None, mol, mf)
    _free(monkeypatch, (serial['working'] + 1.2 * serial['gam_node'])
          / ee_ri_fold_device.EE_RI_DEVICE_FREE_FRACTION)
    got = run_simulated(_grouped_run, 3, mol, mf)
    rooms = {r for r, _, _ in got}
    assert room > 3 and len(rooms) == 1 and min(rooms) < 3, (room, rooms)
    assert all(np.array_equal(F, whole) for _, _, F in got)


# ------------------------------------------------- 4. one copy back
def test_one_copy_back_per_product_batch(factors, on_device):
    op = ee_ri_fold.RIFoldADC2(factors, 'singlet', tile_gb=TILE_GB, numerics=ON_GPU)
    dev = op.gpu.dev
    U = np.random.default_rng(1).standard_normal((op.n, 3))
    w = 0.5 * op.d_min
    gam = op.n * factors.naux * 8
    blocks = 8 * len(op.tiles) * U.shape[1]          # one block sum per tile and column
    before = dev.bytes_down
    op.apply(U, [w] * 3)
    assert dev.bytes_down - before <= U.nbytes + blocks < gam
    before = dev.bytes_down
    op.fold_images(U, [w, w], derivative=[False, True])
    assert dev.bytes_down - before == 3 * U.nbytes


# ------------------------------------------------- 5. memory, sharing, cache
def test_refused_where_it_does_not_fit(factors, on_device, monkeypatch):
    _free(monkeypatch, 1000)
    fresh = ee_ri_fold.RIFactors(factors.eo, factors.ev, None, None, Bvv=factors.Bvv,
                                 LT=factors.LT, BooP=factors.BooP)
    with pytest.raises(ee_ri_fold_device.DeviceMemoryShort, match='factors of this rank'):
        ee_ri_fold.RIFoldADC2(fresh, 'singlet', tile_gb=TILE_GB, numerics=ON_GPU)
    # the factors fit, one frequency's working set does not
    _free(monkeypatch, FREE)
    op = ee_ri_fold.RIFoldADC2(factors, 'singlet', tile_gb=TILE_GB, numerics=ON_GPU)
    _free(monkeypatch, op.gpu.need['working'] / ee_ri_fold_device.EE_RI_DEVICE_FREE_FRACTION)
    with pytest.raises(ee_ri_fold_device.DeviceMemoryShort, match='tile_gb'):
        ee_ri_fold.RIFoldADC2(factors, 'triplet', tile_gb=TILE_GB, numerics=ON_GPU)


def test_spins_share_the_device_factors(water, on_device):
    mol, mf = water
    f = ee_ri_fold.bare_factors(mol, mf, frozen=NF, auxbasis=AUX)
    s = ee_ri_fold.RIFoldADC2(f, 'singlet', tile_gb=TILE_GB, numerics=ON_GPU)
    t = ee_ri_fold.RIFoldADC2(f, 'triplet', tile_gb=TILE_GB, numerics=ON_GPU)
    assert s.gpu.res is t.gpu.res
    assert t.gpu.dev.bytes_up < s.gpu.res['bytes']


def test_no_host_amplitudes_on_the_device(factors, on_device):
    cpu = ee_ri_fold.RIFoldADC2(factors, 'singlet', tile_gb=TILE_GB)
    dev = ee_ri_fold.RIFoldADC2(factors, 'singlet', tile_gb=TILE_GB, numerics=ON_GPU)
    assert cpu._T and not dev._T
    # the device's amplitude pass sums in another order (round-off; its docstring)
    assert abs(dev.e_mp2 - cpu.e_mp2) <= 1e-12 * abs(cpu.e_mp2)
    assert _rel(dev.diag, cpu.diag) < 1e-12


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
