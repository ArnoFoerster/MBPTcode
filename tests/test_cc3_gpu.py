"""The EE-CC3 triples on a GPU (Numerics cc3.device='gpu', CuPy) equal the CPU path to rounding: the CC3 Jacobian
images (CCSD-form rows, T3 term, three Taylor orders of the fold; singlet and triplet; one and several blocks of
integral slices; with the T3 kept on the device and with every T3 rebuilt), the CC3 ground-state residual images,
and the CCSDR(3) moments and T3 doubles image, within EE_CC3_DEVICE_IMAGE_BAR relative, on H2O/6-31G and
CH2O/aug-cc-pVDZ; the runner's frequencies within EE_CC3_DEVICE_OMEGA_BAR, also when a GPU run resumes a CPU run's
checkpoint, and a finished GPU run resumes without solving again; the paired singlet + triplet correction too; the
singlet's virtual triples densities (TriplesCorrection.run and the runner's triples_densities, with FNO); multilevel
CC3 (mlcc.multilevel: its images, product and ground-state residual on partial spaces, and the runner's mlcc3 with a
checkpoint that keeps both spaces' gauge and resumes without solving). Each
device test runs on the GPU (skipped without CuPy) and on a strict stand-in array module that dispatches numpy
functions like CuPy but refuses any implicit conversion of a device array to the host (np.asarray, np.zeros on a
device array's data, a host array in a device ufunc), so a host conversion in the device path fails anywhere; the
device setting is refused without CuPy or a visible device, and a device copy keeps one object per shared
Hamiltonian and factor. A stand-in memory pool over the stand-in arrays (the bytes of the live arrays, the blocks held,
a device of a given size) checks the device budgets: no RI-CCSD kernel is held at the CCSDR(3) triples passes, one
kernel's arrays stay within its model (dfbase.device.ccsd_device_bytes) and its device fraction, term lists and the
multilevel stages hand their device arrays back without the cyclic collector, a spin's CC3 roots leave the device to
the other spin's (its arrays and its kind of T3 batches in the shared cache go), and the root solver's inner stacks
leave the kernel its model.

GPU bars (cuBLAS is another BLAS: class bars, not bit pins; the CPU path keeps its bitwise guarantees): GPU against
CPU within EE_CC3_DEVICE_IMAGE_BAR relative (images, moments) and EE_CC3_DEVICE_OMEGA_BAR (frequencies); several
ranks on the GPU against one GPU rank within EE_CC3_DEVICE_IMAGE_BAR relative and EE_CC3_DEVICE_OMEGA_BAR, with the
moments bit for bit equal between MPI layouts of any rank count (not against a run without MPI: the per-triple
addends follow the GEMM shapes of the batches); a resumed GPU run against the uninterrupted one within
EE_CC3_OMEGA_TOL for frequencies that are solved again (a GPU replay is not bit for bit, so the resumed solve settles
elsewhere inside its own tolerance). GPU runs are compared with GPU runs of the same layout."""
import gc
import weakref

import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerics.constants import (CC2_TILE_ELEMENTS, EE_CC3_CC2_DEVICE_FRACTION, EE_CC3_CCSD_DEVICE_FRACTION,
                                         EE_CC3_DEVICE_IMAGE_BAR,
                                         EE_CC3_DEVICE_OMEGA_BAR, EE_CC3_IMAGE_DOUBLES_COUNT, MM_INNER_DEVICE_GROW)
from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.dfbase import device as cc3_device, space as df_space
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.cc3 import triples as cc3_triples_batched
from src.SingleReference.CC.cc3.triples import TriplesCorrection
from src.SingleReference.CC.ccsd.kernel import CCSDKernel
from src.SingleReference.CC.dfbase.hamiltonian import (DFHamiltonian, _add, _fused, accumulate, assemble,
                                                       differentiated, dressed)
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.mlcc.multilevel import MLCC3, MultilevelSpace
from src.SingleReference.CC.cc3.model import CC3, InnerSpace
from src.SingleReference.CC.ccsd.model import CCSD, TERMS
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.drivers.ee import excitation_energies, shared_ground

MOLECULES = {'h2o_631g': ('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', '6-31g'),
             'ch2o_adz': ('C 0 0 -0.5296; O 0 0 0.6745; H 0 0.9343 -1.1177; H 0 -0.9343 -1.1177', 'aug-cc-pvdz')}
SPINS = ['singlet', 'triplet']
DEVICES = ['gpu', 'stand_in']


def _unwrap(x):
    if isinstance(x, _StandInArray):
        return x.a
    if isinstance(x, (list, tuple)):
        return type(x)(_unwrap(v) for v in x)
    if isinstance(x, dict):
        return {k: _unwrap(v) for k, v in x.items()}
    return x


def _wrap(x):
    if isinstance(x, (np.ndarray, np.generic)) and not isinstance(x, np.bool_):
        return _StandInArray(np.asarray(x))
    if isinstance(x, tuple):
        return tuple(_wrap(v) for v in x)
    return x


def _host_operand(x):
    return isinstance(x, np.ndarray) or (isinstance(x, (list, tuple)) and any(_host_operand(v) for v in x))


_LIKE = (np.zeros_like, np.empty_like, np.ones_like, np.full_like)


class _StandInArray:
    """A device array without a device: numpy underneath, numpy functions and ufuncs dispatched to it as CuPy's are
    (__array_function__, __array_ufunc__), and no implicit host conversion (__array__ refuses, a host array in a
    ufunc or an assignment refuses), as CuPy."""

    __array_priority__ = 100

    def __init__(self, a):
        self.a = a

    def __array__(self, *args, **kwargs):
        raise TypeError('Implicit conversion to a NumPy array is not allowed (stand-in device array)')

    def __array_function__(self, func, types, args, kwargs):
        if func in _LIKE and kwargs.get('shape') == ():
            # CuPy's *_like read shape=() as no shape (`shape if shape else a.shape`), so a 0-d result needs another
            # route; the stand-in does the same, so a test catches code that relies on numpy's reading
            kwargs = {k: v for k, v in kwargs.items() if k != 'shape'}
        return _wrap(func(*_unwrap(args), **_unwrap(kwargs)))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if any(_host_operand(x) for x in inputs + tuple(kwargs.get('out', ()))):
            raise TypeError(f'a host array in the device ufunc {ufunc.__name__}')
        out = getattr(ufunc, method)(*_unwrap(inputs), **_unwrap(kwargs))
        if 'out' in kwargs:
            return kwargs['out'][0] if len(kwargs['out']) == 1 else kwargs['out']
        return _wrap(out)

    def __getitem__(self, index):
        return _wrap(self.a[_unwrap(index)])

    def __setitem__(self, index, value):
        if _host_operand(value):
            raise TypeError('a host array assigned into a device array')
        self.a[_unwrap(index)] = _unwrap(value)

    def __getattr__(self, name):
        if name.startswith('__'):
            # no __array_interface__ / __array_struct__ / buffer: numpy must not read the data
            raise AttributeError(name)
        attr = getattr(self.a, name)
        if not callable(attr):
            return _wrap(attr)
        return lambda *args, **kwargs: _wrap(attr(*_unwrap(args), **_unwrap(kwargs)))

    def __len__(self):
        return len(self.a)

    def __bool__(self):
        return bool(self.a)

    def __float__(self):
        return float(self.a)

    def __neg__(self):
        return np.negative(self)

    def __abs__(self):
        return np.absolute(self)


for _name, _ufunc in (('add', np.add), ('sub', np.subtract), ('mul', np.multiply), ('truediv', np.true_divide),
                      ('pow', np.power), ('matmul', np.matmul)):
    setattr(_StandInArray, f'__{_name}__', lambda x, y, f=_ufunc: f(x, y))
    setattr(_StandInArray, f'__r{_name}__', lambda x, y, f=_ufunc: f(y, x))
    setattr(_StandInArray, f'__i{_name}__', lambda x, y, f=_ufunc: f(x, y, out=(x,)))
for _name, _ufunc in (('lt', np.less), ('le', np.less_equal), ('gt', np.greater), ('ge', np.greater_equal)):
    setattr(_StandInArray, f'__{_name}__', lambda x, y, f=_ufunc: f(x, y))


class _StandInModule:
    """The part of the cupy namespace the device path uses, on _StandInArray."""

    ndarray = _StandInArray

    @staticmethod
    def asarray(x):
        return x if isinstance(x, _StandInArray) else _StandInArray(np.array(x, copy=True))

    @staticmethod
    def asnumpy(x):
        return np.array(x.a, copy=True)

    @staticmethod
    def zeros(shape, dtype=float):
        return _StandInArray(np.zeros(shape, dtype))

    concatenate = staticmethod(np.concatenate)
    matmul = staticmethod(np.matmul)
    zeros_like = staticmethod(np.zeros_like)
    vdot = staticmethod(np.vdot)
    einsum = staticmethod(np.einsum)
    trace = staticmethod(np.trace)
    sum = staticmethod(np.sum)
    tensordot = staticmethod(np.tensordot)
    moveaxis = staticmethod(np.moveaxis)

    @staticmethod
    def empty(shape, dtype=float):
        return _StandInArray(np.empty(shape, dtype))

    @staticmethod
    def ascontiguousarray(x):
        return _StandInArray(np.ascontiguousarray(x.a))

    class cuda:
        class runtime:
            CUDARuntimeError = RuntimeError

            @staticmethod
            def getDeviceCount():
                return 1

        class Device:
            mem_info = (8e9, 16e9)


@pytest.fixture(params=DEVICES)
def device(request, monkeypatch):
    """The device of a test: the GPU (CuPy) or the strict stand-in in its place."""
    if request.param == 'gpu':
        if cc3_device.cp is None:
            pytest.skip('CuPy is not importable')
    else:
        monkeypatch.setattr(cc3_device, 'cp', _StandInModule)
    return request.param


class _CopyModule:
    """A stand-in array module whose arrays are copies (the device copy's bookkeeping without a device)."""

    ndarray = np.ndarray

    @staticmethod
    def asarray(x):
        return np.array(x, copy=True)


@pytest.fixture(scope='module', params=list(MOLECULES))
def system(request):
    atom, basis = MOLECULES[request.param]
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy, name=request.param)


@pytest.fixture(scope='module')
def water():
    atom, basis = MOLECULES['h2o_631g']
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c = mf.mo_coeff
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(b=b, no=mol.nelectron // 2, eps=mf.mo_energy)


def test_device_setting_is_checked_and_refused_without_cupy_or_device(monkeypatch):
    """cc3.device takes 'cpu' or 'gpu'; 'gpu' is refused without CuPy and without a visible CUDA device."""
    with pytest.raises(ValueError, match="'cpu' or 'gpu'"):
        Numerics().derive('no such device', cc3={'device': 'tpu'})
    monkeypatch.setattr(cc3_device, 'cp', None)
    with pytest.raises(ImportError, match='needs CuPy'):
        cc3_device.array_module('gpu')

    class NoDevice:
        class cuda:
            class runtime:
                CUDARuntimeError = RuntimeError

                @staticmethod
                def getDeviceCount():
                    return 0
    monkeypatch.setattr(cc3_device, 'cp', NoDevice)
    with pytest.raises(RuntimeError, match='needs a CUDA device'):
        cc3_device.array_module('gpu')
    assert cc3_device.array_module('cpu') is np



def test_device_identity_names_the_device():
    """The runner's per-rank device entry: the CuPy id, the device name and its PCI bus id (GPU only)."""
    if cc3_device.cp is None:
        pytest.skip('CuPy is not importable')
    ident = cc3_device.device_identity()
    assert ident['device'] == cc3_device.cp.cuda.Device().id and ident['name'] and ident['pci_bus_id']
    assert set(ident) == {'device', 'name', 'pci_bus_id', 'cuda_visible_devices'}


def test_fused_device_sums_equal_one_kernel_per_term():
    """assemble/accumulate on a CuPy array run as one fused kernel (_fused): bit for bit the per-term kernels, in term
    order, on strided (transposed) views and every coefficient kind; a term sharing memory with out, or a host array,
    is left to the per-term route."""
    cp = cc3_device.cp
    if cp is None or cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('needs CuPy and a CUDA device')
    rng = np.random.default_rng(11)
    xs = [cp.asarray(rng.standard_normal((7, 9, 5))) for _ in range(4)]
    perms = [(0, 1, 2), (2, 1, 0), (1, 0, 2), (0, 2, 1)]
    views = [cp.ascontiguousarray(x.transpose(p)).transpose(np.argsort(p)) for x, p in zip(xs, perms)]
    for coefs in ((1.0, -1.0, 0.5, 4.0), (-2.0, 1.0, 1.0, -1.0), (-1.0, -1.0, 1.0, 0.5), (-1.0,), (0.5,)):
        terms = list(zip(coefs, views))
        ref = cp.empty((7, 9, 5))
        cp.copyto(ref, terms[0][1]) if terms[0][0] == 1 else cp.multiply(terms[0][1], terms[0][0], out=ref)
        _add(ref, terms[1:], (slice(None),))
        got = assemble(cp.empty((7, 9, 5)), terms)
        assert cp.array_equal(got, ref)
        base = cp.asarray(rng.standard_normal((7, 9, 5)))
        ref2 = base.copy()
        _add(ref2, terms, (slice(None),))
        assert cp.array_equal(accumulate(base.copy(), terms), ref2)
    out = cp.asarray(rng.standard_normal((5, 5)))
    assert not _fused(out, [(1.0, out.T)], True) and not _fused(np.zeros(3), [(1.0, np.ones(3))], True)


def test_device_copy_keeps_one_object_per_shared_hamiltonian_and_factor():
    """A pass's inputs copied to a device: a Hamiltonian in several roles and a factor in several spin blocks become
    one device object each, the factor pairs are copied on first use, and the copies hold the host values."""
    rng = np.random.default_rng(5)
    no, nv, naux = 2, 3, 4
    n = no + nv
    b = rng.standard_normal((naux, n, n))
    h1 = rng.standard_normal((n, n))
    t1, r1 = rng.standard_normal((nv, no)), rng.standard_normal((nv, no))
    hd, hr = dressed(h1, b, t1), differentiated(h1, b, t1, r1, -1.0)
    t2 = {'r2_abab': rng.standard_normal((nv, nv, no, no))}
    t3 = (hd, t2, [('B2', hr, 't3')])
    fold = ([(hd, t2), (hr, t2)], 0.3, -1.0, [('B1', hd, 'fold'), ('B2', hd, 'fold')], 3)
    t3d, foldd = cc3_device.on_device((t3, fold), _CopyModule)
    hdd = t3d[0]
    assert isinstance(hdd, DFHamiltonian) and hdd is not hd
    assert foldd[0][0][0] is hdd and foldd[3][0][1] is hdd and foldd[3][1][1] is hdd
    assert foldd[0][1][0] is t3d[2][0][1]
    assert foldd[0][0][1]['r2_abab'] is t3d[1]['r2_abab'] and foldd[1:3] == (0.3, -1.0) and foldd[4] == 3
    assert not dict.__len__(hdd.pairs) and 'abab' in hdd.pairs
    left, right = hdd.pairs['abab'][0]
    assert left is right and left is hdd.pairs['aaaa'][0][0] and left is not hd.pairs['abab'][0][0]
    assert np.array_equal(left, hd.pairs['abab'][0][0])
    hrd = t3d[2][0][1]
    assert hrd.parity == hr.parity and np.array_equal(hrd.rank_one['r1'], hr.rank_one['r1'])
    assert np.array_equal(hrd.f['bb'], hr.f['bb'])
    assert cc3_device.on_device(t3, np) is t3


def _rel(a, b):
    """max |a - b| / max |b|."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


def _drivers(system, spin, gpu_layout=None):
    """(CPU driver, GPU driver) at the same CCSD amplitudes."""
    cpu = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    CCSD(cpu).ground(triples=True)
    gpu = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin,
                  numerics=Numerics().derive('triples on the GPU', cc3=dict(device='gpu', **(gpu_layout or {}))))
    gpu.set_amplitudes(cpu.t1, cpu.t2ab, True, 'ccsd')
    return cpu, gpu


def _images(d, x):
    """(S x, [F_n x], ground-state residual images); the second product reuses the cached T3 and the T3 term's
    rank-one intermediates."""
    CC3(d).images(x, 0.4)
    sx, fx = CC3(d).images(x, 0.4)[:2]
    res = d.triples_pass(t3=(d.hd, d.t2_operand(), [('B1', d.hd, 'res'), ('B2', d.hd, 'res')]))['res']
    return sx, fx, res


@pytest.mark.parametrize('spin, layout', [('singlet', None), ('singlet', {'occ_block': 2}), ('triplet', None),
                                          ('triplet', {'occ_block': 2})])
def test_gpu_images_equal_cpu(system, spin, layout, device):
    cpu, gpu = _drivers(system, spin, layout)
    x = np.random.default_rng(1).standard_normal(cpu.packed_diagonal().size)
    ref, dev = _images(cpu, x), _images(gpu, x)
    assert all(isinstance(v['u' if 'u' in v else 't'], cc3_device.cp.ndarray)
               for k, v in gpu.t3_cache.store.items() if k[1] != 'X')
    assert _rel(dev[0], ref[0]) < EE_CC3_DEVICE_IMAGE_BAR
    assert len(dev[1]) == len(ref[1]) == 3
    for a, b in zip(dev[1], ref[1]):
        assert _rel(a, b) < EE_CC3_DEVICE_IMAGE_BAR
    for key in ('aa', 'aaaa', 'abab'):
        assert isinstance(dev[2][key], np.ndarray)
        assert _rel(dev[2][key], ref[2][key]) < EE_CC3_DEVICE_IMAGE_BAR


@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('rebuilt', [False, True])
def test_batched_triples_equal_one_triple_at_a_time(system, spin, rebuilt, monkeypatch, device):
    """Several unique triples per launch (EE_CC3_TRIPLES_BATCH; the batched path of the singlet and triplet passes
    and of the triplet T3 term) = one triple at a time within 1e-12 relative: the same terms, the images added in batch
    order and, on a GPU, batched cuBLAS products; with the T3 kept and with every T3 rebuilt."""
    if rebuilt:
        monkeypatch.setattr(df_space, 't3_cache_budget_gb', lambda xp, sharing=1: 0.0)
    cpu, _ = _drivers(system, spin)
    x = np.random.default_rng(1).standard_normal(cpu.packed_diagonal().size)
    out = []
    for size in (1, 4):
        monkeypatch.setattr(cc3_triples_batched, 'EE_CC3_TRIPLES_BATCH', size)
        out.append(_images(_drivers(system, spin)[1], x))
    one, many = out
    assert _rel(many[0], one[0]) < 1e-12
    for a, b in zip(many[1], one[1]):
        assert _rel(a, b) < 1e-12
    for key in ('aa', 'aaaa', 'abab'):
        assert _rel(many[2][key], one[2][key]) < 1e-12


@pytest.mark.parametrize('batch', [1, 4])
def test_windowed_accumulators_equal_whole(system, batch, monkeypatch, device):
    """The triplet fold's doubles accumulators in host memory with a device window of three one-index occupied blocks
    (EE_CC3_TRIPLES_ACC_WINDOW True, no room: blocks written back and loaded again) = whole device accumulators, bit
    for bit."""
    monkeypatch.setattr(cc3_triples_batched, 'EE_CC3_TRIPLES_BATCH', batch)
    monkeypatch.setattr(cc3_triples_batched, 'EE_CC3_TRIPLES_ACC_FREE_FRACTION', 0.0)
    written = []
    back = cc3_triples_batched._RowWindow._write_back
    monkeypatch.setattr(cc3_triples_batched._RowWindow, '_write_back',
                        lambda self, b: written.append(b) or back(self, b))
    cpu, _ = _drivers(system, 'triplet')
    x = np.random.default_rng(1).standard_normal(cpu.packed_diagonal().size)
    out = []
    for window in (False, True):
        monkeypatch.setattr(cc3_triples_batched, 'EE_CC3_TRIPLES_ACC_WINDOW', window)
        out.append(_images(_drivers(system, 'triplet', {'occ_block': 1})[1], x))
    assert len(written) > system['no']
    whole, windowed = out
    assert np.array_equal(windowed[0], whole[0])
    for a, b in zip(windowed[1], whole[1]):
        assert np.array_equal(a, b)


@pytest.mark.parametrize('spin', SPINS)
def test_gpu_images_with_every_t3_rebuilt(system, spin, monkeypatch, device):
    """With no device room for T3 every pass rebuilds it; the T3 term's intermediates are still kept."""
    monkeypatch.setattr(df_space, 't3_cache_budget_gb', lambda xp, sharing=1: 0.0)
    cpu, gpu = _drivers(system, spin)
    x = np.random.default_rng(1).standard_normal(cpu.packed_diagonal().size)
    ref, dev = _images(cpu, x), _images(gpu, x)
    assert {k[1] for k in gpu.t3_cache.store} == {'X'}
    assert _rel(dev[0], ref[0]) < EE_CC3_DEVICE_IMAGE_BAR
    for a, b in zip(dev[1], ref[1]):
        assert _rel(a, b) < EE_CC3_DEVICE_IMAGE_BAR


@pytest.mark.parametrize('spin', SPINS)
def test_gpu_correction_equals_cpu(system, spin, device):
    """The CCSDR(3) moments and T3 doubles image on the GPU = the CPU path."""
    cpu, gpu = _drivers(system, spin)
    rng = np.random.default_rng(3)
    r1, l1 = rng.standard_normal(cpu.d1.shape), rng.standard_normal(cpu.d1.shape)
    r2 = cpu.unpack(cpu.pack(r1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    l2 = cpu.unpack(cpu.pack(l1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    hr = differentiated(cpu.h1, cpu.b, cpu.t1, r1, cpu.s)
    t2 = cpu.t2_operand()

    def run(device):
        return TriplesCorrection(cpu.no, cpu.nv, cpu.eps, device=device).run(
            [(cpu.hd, cpu.right_vectors(None, r2)), (hr, t2)], (cpu.hd, cpu.left_vectors(l1, l2)), 0.35, (cpu.hd, t2, hr),
            singlet=cpu.s > 0)
    ref, dev = run('cpu'), run('gpu')
    assert isinstance(dev[0], np.ndarray) and dev[0].shape == ref[0].shape
    assert _rel(dev[0], ref[0]) < EE_CC3_DEVICE_IMAGE_BAR
    for key in ('aaaa', 'abab'):
        assert _rel(dev[1][key], ref[1][key]) < EE_CC3_DEVICE_IMAGE_BAR


def test_gpu_runner_and_checkpoint_resume_equal_cpu(water, tmp_path, monkeypatch, device):
    """The runner on the GPU gives the CPU frequencies (CCSDR(3) and CC3, both spins); a GPU run resuming a CPU run's
    checkpoint (its CC2 and corrected CC2 stages) gives them too, and a rerun of the finished GPU run solves
    nothing."""
    args = (water['b'], water['eps'], water['no'], SPINS, 2)
    methods = ('t_cc2', 'ccsdr3', 'cc3')
    gpu = Numerics().derive('triples on the GPU', cc3={'device': 'gpu'})
    keys = ('omega', 'corrected_omega', 'ccsdr3_omega', 'cc3_omega')
    ref = excitation_energies(*args, methods)
    dev = excitation_energies(*args, methods, numerics=gpu)
    excitation_energies(*args, ('t_cc2',), checkpoint=str(tmp_path))
    resumed = excitation_energies(*args, methods, numerics=gpu, checkpoint=str(tmp_path))
    for spin in SPINS:
        for key in keys:
            for rows in (dev, resumed):
                got = [r[key] for r in rows[spin]]
                assert np.max(np.abs(np.subtract(got, [r[key] for r in ref[spin]]))) < EE_CC3_DEVICE_OMEGA_BAR

    def forbidden(*a, **k):
        raise AssertionError('a finished stage was computed again')
    for owner, name in ((CC2, 'ground'), (CC2, 'roots'), (CCSD, 'ground'), (CCSD, 'roots'), (CC3, 'ground'),
                        (CC3, 'roots'), (triples_correction, 'correct'), (triples_correction, 'paired_pass')):
        monkeypatch.setattr(owner, name, forbidden)
    again = excitation_energies(*args, methods, numerics=gpu, checkpoint=str(tmp_path))
    for spin in SPINS:
        for key in keys:
            assert [r[key] for r in again[spin]] == [r[key] for r in resumed[spin]]


def _correction_inputs(system, spin, seed=3):
    cpu, _ = _drivers(system, spin)
    rng = np.random.default_rng(seed)
    r1, l1 = rng.standard_normal(cpu.d1.shape), rng.standard_normal(cpu.d1.shape)
    r2 = cpu.unpack(cpu.pack(r1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    l2 = cpu.unpack(cpu.pack(l1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    hr = differentiated(cpu.h1, cpu.b, cpu.t1, r1, cpu.s)
    t2 = cpu.t2_operand()
    return cpu, ([(cpu.hd, cpu.right_vectors(None, r2)), (hr, t2)], (cpu.hd, cpu.left_vectors(l1, l2)), 0.35, (cpu.hd, t2, hr))


def _bitwise(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(_bitwise(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_bitwise(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    return np.array_equal(np.asarray(a), np.asarray(b))


#: How far the moments and the left triples density of the two layouts of the doubles may differ on the stand-in, as a
#: fraction of an array's largest element. The stand-in computes with the host's BLAS, whose sums depend on the strides
#: of its operands: up to 7.2e-16 with OpenBLAS (water 6-31G, formaldehyde aug-cc-pVDZ).
LAYOUT_ROUND_OFF = 2e-15


def _same_layouts(got, ref, device):
    """(moments, T3 doubles image[, triples densities]) of the two layouts of the doubles, or one such result a state:
    bit for bit, except the moments and the left density on the stand-in (LAYOUT_ROUND_OFF)."""
    if device == 'gpu':
        return _bitwise(got, ref)
    if isinstance(ref[0], tuple):
        return len(got) == len(ref) and all(_same_layouts(g, r, device) for g, r in zip(got, ref))
    (moments, *rest), (ref_moments, *ref_rest) = got, ref
    summed = [(moments, ref_moments)]
    if len(ref_rest) == 2 and len(rest) == 2:
        dens, ref_dens = dict(rest[1]), dict(ref_rest[1])
        summed.append((dens.pop('left'), ref_dens.pop('left')))
        rest, ref_rest = [rest[0], dens], [ref_rest[0], ref_dens]
    close = all(np.shape(a) == np.shape(b) and np.max(np.abs(a - b)) <= LAYOUT_ROUND_OFF * np.max(np.abs(b))
                for a, b in summed)
    return close and _bitwise(rest, ref_rest)


@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('budget', [None, 1e-9])
def test_doubles_in_host_memory_give_the_device_bits(system, spin, budget, device, monkeypatch):
    """cc3.device_doubles 'host' (the doubles' layouts in host memory, the slices each triple reads copied to the
    device through the pass's SliceCache) = 'device' (`_same_layouts`): moments, T3 doubles image and, for a singlet, the
    triples densities; also with a cache budget below one slice (every read copies again). No array with four axes
    reaches the device, and host memory holds one layout per doubles array (the [i, j] slices are cut out of the [i]
    layout): 4 for a singlet pass (R2, T2 as source and ground, L2), 8 for a triplet (R2 abab and aaaa, T2, L2 abab
    and aaaa, ground T2 shared with the source by the memo, and the two rank-one factors of [H^, R1])."""
    cpu, args = _correction_inputs(system, spin)
    if budget is not None:
        monkeypatch.setattr(cc3_device, 'EE_CC3_HOST_DOUBLES_CACHE_FRACTION', budget)
    extra = dict(singlet=True, densities=True) if spin == 'singlet' else dict(singlet=False)

    def run(doubles):
        return TriplesCorrection(cpu.no, cpu.nv, cpu.eps, block=2, device='gpu', doubles=doubles).run(*args, **extra)
    ref = run('device')
    copied = []
    original = cc3_device.SliceCache.get

    def get(self, owner, key):
        x = original(self, owner, key)
        copied.append(x.ndim)
        return x
    monkeypatch.setattr(cc3_device.SliceCache, 'get', get)
    if device == 'stand_in':
        seen = []
        asarray = _StandInModule.asarray
        monkeypatch.setattr(_StandInModule, 'asarray', staticmethod(lambda x: seen.append(np.ndim(x)) or asarray(x)))
    import src.SingleReference.CC.cc3.triples as batched
    made = []
    layout = batched.host_layout
    monkeypatch.setattr(batched, 'host_layout', lambda x, axes, cache: made.append(axes) or layout(x, axes, cache))
    got = run('host')
    assert copied and max(copied) <= 3
    assert len(made) == (4 if spin == 'singlet' else 8), made
    if device == 'stand_in':
        assert max(seen) <= 3
    assert _same_layouts(got, ref, device)


def test_paired_correction_with_doubles_in_host_memory_gives_the_device_bits(system, device):
    """run_pair (singlet and triplet in one pass, one SliceCache, each state with its own ground-state inputs) with
    the doubles in host memory = on the device (`_same_layouts`)."""
    cpu, s_args = _correction_inputs(system, 'singlet')
    _, t_args = _correction_inputs(system, 'triplet', seed=5)

    def run(doubles):
        c = TriplesCorrection(cpu.no, cpu.nv, cpu.eps, block=2, device='gpu', doubles=doubles)
        return c.run_pair(s_args, t_args, densities=True)
    assert _same_layouts(run('host'), run('device'), device)


def test_device_doubles_setting_is_checked_and_auto_follows_the_device_memory(monkeypatch, device):
    """cc3.device_doubles: 'auto', 'device' or 'host' (else refused, in Numerics and in host_doubles); 'auto' keeps
    the doubles on the device while EE_CC3_DEVICE_DOUBLES_COUNT of them fit in EE_CC3_DEVICE_DOUBLES_FRACTION of its
    memory, else in host memory; the host path never holds them elsewhere."""
    with pytest.raises(ValueError, match='device_doubles'):
        Numerics().derive('bad', cc3={'device_doubles': 'disk'})
    xp = cc3_device.array_module('gpu')
    with pytest.raises(ValueError, match='device_doubles'):
        cc3_device.host_doubles('disk', 4, 10, xp)
    assert not cc3_device.host_doubles('host', 4, 10, np)
    assert cc3_device.host_doubles('host', 4, 10, xp) and not cc3_device.host_doubles('device', 400, 4000, xp)
    total = cc3_device.device_bytes(xp)
    # o^2 nv^2 doubles of 8 bytes, EE_CC3_DEVICE_DOUBLES_COUNT of them, against the fraction of the device memory
    nv = int((cc3_device.EE_CC3_DEVICE_DOUBLES_FRACTION * total / (cc3_device.EE_CC3_DEVICE_DOUBLES_COUNT * 8.0))
             ** 0.5 / 10)
    assert not cc3_device.host_doubles('auto', 10, nv - 1, xp)
    assert cc3_device.host_doubles('auto', 10, nv + 2, xp)


@pytest.mark.parametrize('relax', [1])
def test_gpu_paired_correction_equals_cpu(system, relax, device):
    """cc3.corrections.paired (a singlet and a triplet CC2 state at CC2 + T3[CC2] in one pass over the triples)
    on the device = on the CPU: frequencies within EE_CC3_DEVICE_OMEGA_BAR, and the device pair = the device states
    one at a time."""

    def corrected(numerics):
        d = {spin: EESpace(system['h1'], system['b'], system['eps'], system['no'], spin, numerics=numerics)
             for spin in SPINS}
        shared_ground(d, 'cc2')
        roots = {spin: CC2(x).roots(1)[0] for spin, x in d.items()}
        for x in d.values():
            x.triples = True
        single = [triples_correction.correct(d[spin], roots[spin], relax) for spin in SPINS]
        return triples_correction.paired(d['singlet'], roots['singlet'], d['triplet'], roots['triplet'], relax), single
    ref, _ = corrected(None)
    dev, dev_single = corrected(Numerics().derive('triples on the GPU', cc3={'device': 'gpu'}))
    for got, alone, want in zip(dev, dev_single, ref):
        assert abs(got['omega'] - want['omega']) < EE_CC3_DEVICE_OMEGA_BAR
        assert abs(got['omega'] - alone['omega']) < EE_CC3_DEVICE_OMEGA_BAR


def test_gpu_triples_densities_equal_cpu(system, device):
    """The singlet triples correction with densities on the device = on the CPU: moments, T3 doubles image and the
    three virtual triples densities (ground, right, left; host arrays) within EE_CC3_DEVICE_IMAGE_BAR relative, with
    one block of slices and with several."""
    cpu, _ = _drivers(system, 'singlet')
    rng = np.random.default_rng(4)
    r1, l1 = rng.standard_normal(cpu.d1.shape), rng.standard_normal(cpu.d1.shape)
    r2 = cpu.unpack(cpu.pack(r1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    l2 = cpu.unpack(cpu.pack(l1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    hr = differentiated(cpu.h1, cpu.b, cpu.t1, r1, cpu.s)
    t2 = cpu.t2_operand()

    def run(device, block):
        return TriplesCorrection(cpu.no, cpu.nv, cpu.eps, block=block, device=device).run(
            [(cpu.hd, cpu.right_vectors(None, r2)), (hr, t2)], (cpu.hd, cpu.left_vectors(l1, l2)), 0.35, (cpu.hd, t2, hr),
            singlet=True, densities=True)
    for block in (None, 2):
        ref, dev = run('cpu', block), run('gpu', block)
        assert len(dev) == 3 and set(dev[2]) == {'ground', 'right', 'left'}
        assert _rel(dev[0], ref[0]) < EE_CC3_DEVICE_IMAGE_BAR
        for key in ('aaaa', 'abab'):
            assert _rel(dev[1][key], ref[1][key]) < EE_CC3_DEVICE_IMAGE_BAR
        for part in ('ground', 'right', 'left'):
            assert isinstance(dev[2][part], np.ndarray) and dev[2][part].shape == (cpu.nv, cpu.nv)
            assert _rel(dev[2][part], ref[2][part]) < EE_CC3_DEVICE_IMAGE_BAR


@pytest.mark.parametrize('fno', [False, True])
def test_gpu_runner_triples_densities_equal_cpu(water, fno, device):
    """excitation_energies(triples_densities=True), t_cc2 on S1 and T1 (the paired pass), on the device = on the
    CPU: frequencies within EE_CC3_DEVICE_OMEGA_BAR, the singlet's densities within EE_CC3_DEVICE_IMAGE_BAR relative
    (with FNO: on the canonical virtuals, within 1e-10 relative), and with FNO the same natural-virtual space."""
    base = Numerics().derive('fno keeping 80 %', cc3={'fno_fraction': 0.8}) if fno else Numerics()
    gpu = base.derive('triples on the GPU', cc3={'device': 'gpu'})
    args = (water['b'], water['eps'], water['no'], SPINS, 1, ('t_cc2',))
    ref = excitation_energies(*args, numerics=base, triples_densities=True)
    dev = excitation_energies(*args, numerics=gpu, triples_densities=True)
    for spin in SPINS:
        for a, b in zip(dev[spin], ref[spin]):
            assert abs(a['corrected_omega'] - b['corrected_omega']) < EE_CC3_DEVICE_OMEGA_BAR
    got, want = dev['singlet'][0]['corrected_triples_densities'], ref['singlet'][0]['corrected_triples_densities']
    for part in ('ground', 'right', 'left'):
        assert isinstance(got[part], np.ndarray)
        if not fno:
            assert _rel(got[part], want[part]) < EE_CC3_DEVICE_IMAGE_BAR
    if fno:
        # the CC2 amplitudes behind the natural virtuals come from the device products (matmul where the host einsums), so
        # the eigenvectors agree only up to rounding, their sign and the rotation inside a near-degenerate set (which
        # depends on the thread count): compare what the basis stands for, its projector C C^T on the canonical
        # virtuals, which no sign or rotation of the kept natural virtuals changes. A near-degenerate pair that straddles
        # the truncation boundary changes the projector itself: that is a real change of space and this test fails on it
        cd, cr = np.asarray(dev['triples_density_basis']), np.asarray(ref['triples_density_basis'])
        assert cd.shape == cr.shape
        assert np.max(np.abs(cd @ cd.T - cr @ cr.T)) < 1e-10
        # the densities live on those natural virtuals, so an entry changes sign with either of its vectors: compare
        # them on the canonical virtuals, C D C^T, which no sign or rotation of the kept natural virtuals changes. Bar:
        # the projector's 1e-10, scaled to max |C D C^T| of the CPU run (the densities are ~1e-4, the projector ~1)
        for part in ('ground', 'right', 'left'):
            assert _rel(cd @ got[part] @ cd.T, cr @ want[part] @ cr.T) < 1e-10
    else:
        assert dev['triples_density_basis'] is None


@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('budget', [None, 1e-9])
def test_image_doubles_in_host_memory_equal_cpu(system, spin, budget, device, monkeypatch):
    """cc3.device_doubles 'host' on a CC3 Jacobian image pass (the doubles' layouts and the rank-one factors in host
    memory, the T3 term through its intermediates kept in the T3 cache, Xo in host memory where the device has no room
    for it: the stand-in) = the CPU images within EE_CC3_DEVICE_IMAGE_BAR, also with a slice budget below one slice;
    no array with four axes reaches the device."""
    if budget is not None:
        monkeypatch.setattr(cc3_device, 'EE_CC3_HOST_DOUBLES_CACHE_FRACTION', budget)
    cpu, gpu = _drivers(system, spin, {'device_doubles': 'host'})
    x = np.random.default_rng(1).standard_normal(cpu.packed_diagonal().size)
    ref, dev = _images(cpu, x), _images(gpu, x)
    if device == 'stand_in':
        # one image pass alone (the CCSD-form rows beside it copy their doubles to the device by design)
        seen = []
        asarray = _StandInModule.asarray
        monkeypatch.setattr(_StandInModule, 'asarray', staticmethod(lambda x: seen.append(np.ndim(x)) or asarray(x)))
        r1, r2 = gpu.unpack(x)
        hr = differentiated(gpu.h1, gpu.b, gpu.t1, r1, gpu.s, bh=gpu.hd.pairs['abab'][0][0])
        t2 = gpu.t2_operand()
        gpu.triples_pass(t3=(gpu.hd, t2, [('B2', hr, 't3')]),
                  fold=([(gpu.hd, gpu.right_vectors(None, r2)), (hr, t2)], 0.4, gpu.s,
                        [('B1', gpu.hd, 'fold'), ('B2', gpu.hd, 'fold')], 3), cache=gpu.t3_cache)
        assert seen and max(seen) <= 3
    assert 'X' in {k[1] for k in gpu.t3_cache.store}
    assert _rel(dev[0], ref[0]) < EE_CC3_DEVICE_IMAGE_BAR
    for a, b in zip(dev[1], ref[1]):
        assert _rel(a, b) < EE_CC3_DEVICE_IMAGE_BAR
    for key in ('aa', 'aaaa', 'abab'):
        assert _rel(dev[2][key], ref[2][key]) < EE_CC3_DEVICE_IMAGE_BAR


def test_image_pass_auto_doubles_follow_the_image_count(device):
    """'auto' moves an image pass's doubles to host memory at EE_CC3_IMAGE_DOUBLES_COUNT doubles-sized arrays (more
    than a correction pass holds: a pass at that size keeps its doubles on the device for the correction, not for the
    images)."""
    from src.SingleReference.CC.cc3.triples import TriplesPass
    xp = cc3_device.array_module('gpu')
    total = cc3_device.device_bytes(xp)
    nv = int((cc3_device.EE_CC3_DEVICE_DOUBLES_FRACTION * total / (EE_CC3_IMAGE_DOUBLES_COUNT * 8.0))
             ** 0.5 / 10)
    eps = np.arange(10 + nv + 2, dtype=float)
    assert not TriplesPass(10, nv - 1, eps[:10 + nv - 1], device='gpu').host_doubles
    assert TriplesPass(10, nv + 2, eps, device='gpu').host_doubles
    assert not cc3_device.host_doubles('auto', 10, nv + 2, np, count=EE_CC3_IMAGE_DOUBLES_COUNT)


def test_t3_cache_budget_is_set_at_the_first_store_and_kept_arrays_displace_batches():
    """A T3Cache with a function for its limit calls it once, at the first store; arrays stored with keep drop plain
    batches (rebuilt per pass) to stay within the limit, and are stored even past it."""
    from src.SingleReference.CC.cc3.triples import T3Cache
    calls = []
    c = T3Cache(lambda: calls.append(1) or 3 * 8e-9)
    assert calls == []
    for i in range(4):
        c.put(i, {'u': np.zeros(1)})
    assert calls == [1] and sorted(c.store) == [0, 1, 2] and c.bytes == 24
    c.put('X', {'v': np.zeros(2)}, keep=True)
    assert sorted(c.store, key=str) == [2, 'X'] and c.bytes == 24
    c.put('Y', {'v': np.zeros(4)}, keep=True)
    assert set(c.store) == {'X', 'Y'} and c.bytes == 48 and calls == [1]


def test_t3_cache_drops_one_kind_and_keeps_the_other():
    """T3Cache.drop(kind) removes the arrays of that kind (the first element of a tuple index), the kept ones too,
    from the store, the bytes counted against the limit and host memory; the other kind and the limit stay."""
    from src.SingleReference.CC.cc3.triples import T3Cache
    c = T3Cache(10 * 8e-9)
    for kind in ('singlet', 'triplet'):
        c.put((kind, 0), {'u': np.zeros(2)})
        c.put((kind, 'X'), {'v': np.zeros(1)}, keep=True)
    c.host = {('singlet', 1): ('singlet', {'u': np.zeros(1)}), ('triplet', 1): ('triplet', {'t': np.zeros(1)})}
    c.host_bytes = {'singlet': 8, 'triplet': 8}
    c.drop('singlet')
    assert set(c.store) == {('triplet', 0), ('triplet', 'X')} and c.kept == {('triplet', 'X')} and c.bytes == 24
    assert set(c.host) == {('triplet', 1)} and c.host_bytes == {'triplet': 8} and c.limit == 80


def test_feedback_term_leaves_no_device_copies_held(system, device):
    """The CCSDR(3) feedback term evaluates the rows at shifted T2: their device copies are not kept with the
    amplitudes' (held) ones."""
    cpu, gpu = _drivers(system, 'singlet')
    rng = np.random.default_rng(4)
    r1, l1 = rng.standard_normal(cpu.d1.shape), rng.standard_normal(cpu.d1.shape)
    r2 = cpu.unpack(cpu.pack(r1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    l2 = cpu.unpack(cpu.pack(l1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    fb = (0.01 * rng.standard_normal(cpu.d1.shape), 0.01 * rng.standard_normal(cpu.d2.shape))
    triples_correction.expectation_sd(gpu, l1, l2, r1, r2)
    before = set(gpu._held)
    got = triples_correction.feedback_term(gpu, l1, l2, r1, r2, fb)
    assert set(gpu._held) == before
    assert abs(got - triples_correction.feedback_term(cpu, l1, l2, r1, r2, fb)) < 1e-10


def _multilevel_drivers(system, spin, gpu_layout=None):
    """(CPU, GPU) multilevel CC3 spaces (mlcc.multilevel.MultilevelSpace) in the canonical orbitals with partial CCSD
    and triples spaces, at the same CCSD amplitudes; gpu_layout: more cc3 settings of the GPU driver."""
    no, nv = system['no'], len(system['eps']) - system['no']
    ccsd, t3 = (no, (2 * nv) // 3), (no - 1, nv // 2)
    ref, _ = _drivers(system, spin)
    gpu = Numerics().derive('triples on the GPU', cc3=dict(device='gpu', **(gpu_layout or {})))
    out = []
    for numerics in (None, gpu):
        d = MultilevelSpace(system['h1'], system['b'], system['eps'], no, spin, ccsd, t3, numerics=numerics)
        d.set_amplitudes(ref.t1, ref.t2ab, True, 'mlcc3')
        out.append(d)
    return out


@pytest.mark.parametrize('spin', SPINS)
@pytest.mark.parametrize('layout', [None, {'device_doubles': 'host'}])
def test_gpu_multilevel_images_equal_cpu(system, spin, layout, device, monkeypatch):
    """Multilevel CC3 on the device (its triples on the triples space through the device kernels, its CCSD and CC2
    rows on the device term lists) = the CPU path within EE_CC3_DEVICE_IMAGE_BAR relative: the packed (S x, [F_n x])
    twice (the second with the cached T3 and rank-one intermediates), the product A_eff(w) and the ground-state
    residual; the T3 kept on the device holds the triples space's (vt, vt, vt) arrays. Also with the doubles in host
    memory (device_doubles 'host': two layouts per doubles array on the space). Every device pass first hands CuPy's
    unused pool blocks back (release_pool, so cuBLAS finds the free memory); the CPU passes release nothing."""
    cpu, gpu = _multilevel_drivers(system, spin, layout)
    released = []
    release = cc3_triples_batched.release_pool
    monkeypatch.setattr(cc3_triples_batched, 'release_pool', lambda xp: (released.append(xp), release(xp)))
    x = np.random.default_rng(5).standard_normal(cpu.packed_diagonal().size)
    for d in (cpu, gpu):
        CC3(d).images(x, 0.4)
    assert released and all(xp is cc3_device.cp for xp in released)
    passes = len(released)
    ref, dev = CC3(cpu).images(x, 0.4), CC3(gpu).images(x, 0.4)
    vt = gpu.t3_space[1]
    assert all(isinstance(v['u' if 'u' in v else 't'], cc3_device.cp.ndarray)
               and (v['u' if 'u' in v else 't']).shape[-3:] == (vt,) * 3
               for k, v in gpu.t3_cache.store.items() if k[1] != 'X')
    assert _rel(dev[0], ref[0]) < EE_CC3_DEVICE_IMAGE_BAR
    assert len(dev[1]) == len(ref[1]) == 3
    for a, b in zip(dev[1], ref[1]):
        assert _rel(a, b) < EE_CC3_DEVICE_IMAGE_BAR
    assert len(released) == 2 * passes
    r1, r2 = cpu.unpack(x)
    for a, b in zip(MLCC3(gpu).product(r1, r2, 0.37), MLCC3(cpu).product(r1, r2, 0.37)):
        a, b = (a, b) if isinstance(a, np.ndarray) else (np.concatenate([y.ravel() for y in a]),
                                                       np.concatenate([y.ravel() for y in b]))
        assert isinstance(a, np.ndarray) and _rel(a, b) < EE_CC3_DEVICE_IMAGE_BAR
    # the ground residual is the small difference of large terms (the amplitudes are near convergence): its bar is
    # 1e-13 of the terms that cancel, four times the largest |eps * t2| (an energy denominator times an amplitude) (the device dressing multiplies by matmul
    # where the host einsums, so the rounding noise sits at 1e-16 of the terms, 1e-11 of the residual's own size)
    eps = np.asarray(cpu.eps)
    scale = float(np.max(np.abs(cpu.t2ab))) * float(np.max(np.abs(eps))) * 4
    for a, b in zip(gpu.ground_residual(), cpu.ground_residual()):
        assert isinstance(a, np.ndarray) and float(np.max(np.abs(a - b))) <= 1e-13 * scale


def test_gpu_mlcc3_runner_equals_cpu(water, tmp_path, monkeypatch, device):
    """excitation_energies('mlcc3') with partial spaces on the device = on the CPU: the same spaces (made on the
    host) and mlcc3_omega of both spins within EE_CC3_DEVICE_OMEGA_BAR; the device run's checkpoint keeps the gauge
    of both multilevel spaces, and a rerun on it solves nothing again."""
    from src.SingleReference.CC.mlcc import multilevel as ml   # noqa: PLC0415 -- the solvers a resume must skip
    base = Numerics().derive('partial multilevel spaces', cc3={'mlcc3_cut_ccsd': 2e-2, 'mlcc3_cut_t3': 1e-1})
    gpu = base.derive('triples on the GPU', cc3={'device': 'gpu'})
    args = (water['b'], water['eps'], water['no'], SPINS, 1, ('mlcc3',))
    ref = excitation_energies(*args, numerics=base)
    dev = excitation_energies(*args, numerics=gpu, checkpoint=str(tmp_path))
    sizes = ('mlcc3_ccsd_occ', 'mlcc3_ccsd_vir', 'mlcc3_t3_occ', 'mlcc3_t3_vir')
    first = ref[SPINS[0]][0]
    assert first['mlcc3_t3_vir'] < first['mlcc3_n_vir']
    assert [dev[SPINS[0]][0][k] for k in sizes] == [first[k] for k in sizes]
    for spin in SPINS:
        assert abs(dev[spin][0]['mlcc3_omega'] - ref[spin][0]['mlcc3_omega']) < EE_CC3_DEVICE_OMEGA_BAR
    for space in ('mlcc3_ccsd', 'mlcc3_t3'):
        assert (tmp_path / f'gauge_{space}.npy').exists()

    def refuse(*a, **k):
        raise AssertionError('a multilevel stage was solved again on resume')
    for owner, name in ((MLCC3, 'ground'), (MLCC3, 'roots'), (ml, 'multilevel_spaces')):
        monkeypatch.setattr(owner, name, refuse)
    again = excitation_energies(*args, numerics=gpu, checkpoint=str(tmp_path))
    for spin in SPINS:
        assert again[spin][0]['mlcc3_omega'] == dev[spin][0]['mlcc3_omega']


def test_t3_cache_spills_to_host_within_its_bound_and_only_while_the_host_has_room(device, monkeypatch):
    """T3 batches past the device limit are kept in host memory (read back equal), at most host_gb of them shared by
    the kinds of batch, none while the job's free host memory is below the reserve or unknown."""
    from src.SingleReference.CC.cc3 import triples as batched
    xp = cc3_device.cp
    rng = np.random.default_rng(3)
    data = {(kind, i): rng.standard_normal(1000) for kind in ('singlet', 'triplet') for i in range(6)}
    nbytes = 8000

    def filled(free, host_gb):
        monkeypatch.setattr(batched, 'host_free_gb', lambda: free)
        cache = batched.T3Cache(2 * nbytes / 1e9, host_gb, xp)
        for key, x in data.items():
            cache.put(key, {'u': xp.asarray(x)})
        return cache
    cache = filled(1e3, 6 * nbytes / 1e9)
    # the device holds the first two batches; each kind may take 3 on the host
    assert len(cache.store) == 2 and cache.host_bytes == {'singlet': 3 * nbytes, 'triplet': 3 * nbytes}
    for key, x in data.items():
        got = cache.get(key)
        stored = key in cache.store or key in cache.host
        assert (got is not None) == stored
        if got is not None:
            assert np.array_equal(cc3_device.to_host(got['u']), x)
    assert sum(cache.get(key) is not None for key in data) == 2 + 6
    # no room on the host (free memory below the reserve), unknown free memory, or no host budget: no host copies
    for free, host_gb in ((1.0, 6 * nbytes / 1e9), (None, 6 * nbytes / 1e9), (1e3, 0.0)):
        assert not filled(free, host_gb).host


@pytest.mark.parametrize('spin', SPINS)
def test_cc2_products_and_dressing_on_the_device_equal_the_host(water, spin, device):
    """The device CC2 kernel (CC2Fold with a device xp: A_11, the folded doubles of every Taylor order, right and left) and the device
    T1 dressing (dressed, differentiated) equal the host ones to rounding (EE_CC3_DEVICE_IMAGE_BAR relative)."""
    from src.SingleReference.CC.cc2.kernel import CC2Fold
    from src.SingleReference.CC.dfbase.hamiltonian import differentiated, dressed
    xp = cc3_device.cp
    h1 = df_space.core_hamiltonian(water['eps'], water['b'], water['no'])
    d = EESpace(h1, water['b'], water['eps'], water['no'], spin)
    CC2(d).ground()
    host, dev = d.cc2_kernel(), CC2Fold(d.hd, d.eps, d.no, d.s, d.t2ab, xp=xp)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(d.d1.shape)
    dens = [(0.3, 1), (0.3, 2), (-0.1, 1)]

    def close(a, b):
        a, b = np.asarray(a), np.asarray(b)
        assert np.max(np.abs(a - b)) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, np.max(np.abs(a)))
    for side in ('right', 'left'):
        (ah, fh), (ad, fd) = host.images(x, dens, side), dev.images(x, dens, side)
        close(ah, ad)
        for a, b in zip(fh, fd):
            close(a, b)
    t1 = d.t1
    close(dressed(d.h1, d.b, t1).pairs['abab'][0][0], dressed(d.h1, d.b, t1, xp).pairs['abab'][0][0])
    bh = d.hd.pairs['abab'][0][0]
    ref, got = differentiated(d.h1, d.b, t1, x, d.s, bh=bh), differentiated(d.h1, d.b, t1, x, d.s, bh=bh, xp=xp)
    for key in ('vv', 'oo', 'ov'):
        close(ref.rank_one[key], got.rank_one[key])
    for spin_block in ('aaaa', 'abab'):
        close(ref.pairs[spin_block][0][0], got.pairs[spin_block][0][0])
    close(ref.f['aa'], got.f['aa'])


@pytest.mark.parametrize('space', [None, (3, 6)])
def test_host_doubles_rank_one_factors_are_made_in_host_memory(water, space, device, monkeypatch):
    """With the doubles in host memory (a SliceCache) the rank-one factors of a triplet derivative Hamiltonian
    (_held_factors) are made from host copies of its three-index factors, so no doubles-sized array and no GEMM of
    theirs land on the device (nah_102 30323183 died of CUBLAS_STATUS_ALLOC_FAILED in the device build); they equal
    the device build (EE_CC3_DEVICE_IMAGE_BAR relative), and without a SliceCache the factors stay on the device as
    before."""
    xp = cc3_device.cp
    h1 = df_space.core_hamiltonian(water['eps'], water['b'], water['no'])
    d = EESpace(h1, water['b'], water['eps'], water['no'], 'triplet')
    CC2(d).ground()
    x = np.random.default_rng(3).standard_normal(d.d1.shape)
    f = differentiated(d.h1, d.b, d.t1, x, d.s, bh=d.hd.pairs['abab'][0][0]).rank_one
    f = {k: xp.asarray(v) for k, v in f.items()}      # as a device pass holds it (on_device)
    seen = []
    made = cc3_triples_batched._rank_one_factors

    def spy(g, sp=None):
        seen.append(all(isinstance(g[k], np.ndarray) for k in ('vv', 'oo', 'ov')))
        return made(g, sp)
    monkeypatch.setattr(cc3_triples_batched, '_rank_one_factors', spy)
    held = cc3_triples_batched._held_factors(f, space, cc3_device.SliceCache(xp))
    on = cc3_triples_batched._held_factors(f, space)
    assert seen == [True, False]
    assert all(isinstance(h, cc3_device.HostDoubles) for h in held)
    assert all(not isinstance(a, np.ndarray) for a in on)
    for h, a in zip(held, on):
        a = cc3_device.to_host(a)
        assert h.host.shape == a.shape
        assert np.max(np.abs(h.host - a)) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, np.max(np.abs(a)))


@pytest.mark.parametrize('stored', [True, False])
@pytest.mark.parametrize('spin', SPINS)
def test_cc2_fold_device_equals_the_host_fold_with_and_without_stored_doubles(water, spin, stored, device):
    """CC2Fold on a device xp = CC2Fold on numpy (EE_CC3_DEVICE_IMAGE_BAR relative) with the ground-state doubles
    stored and with t2ab=None (T2 and M_s made per occupied tile on both): the ground state, A_11 and the folded doubles of every Taylor
    order on both sides, and the doubles' part of <L|R> (pair_overlap); the per-tile route gives the stored one's
    products too."""
    from src.SingleReference.CC.cc2.kernel import CC2Fold                  # noqa: PLC0415
    xp = cc3_device.cp
    h1 = df_space.core_hamiltonian(water['eps'], water['b'], water['no'])
    d = EESpace(h1, water['b'], water['eps'], water['no'], spin)
    CC2(d).ground()
    t2ab = d.t2ab if stored else None
    host, dev = CC2Fold(d.hd, d.eps, d.no, d.s, t2ab), CC2Fold(d.hd, d.eps, d.no, d.s, t2ab, xp=xp)
    full = CC2Fold(d.hd, d.eps, d.no, d.s, d.t2ab)
    assert dev.t2ab is t2ab
    rng = np.random.default_rng(7)
    x, y = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
    dens = [(0.3, 1), (0.3, 2), (-0.1, 1)]

    def close(a, b):
        a, b = np.asarray(a), np.asarray(b)
        assert np.max(np.abs(a - b)) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, np.max(np.abs(a)))
    (r1h, eh), (r1d, ed) = host.ground(), dev.ground()
    close(r1h, r1d)
    assert abs(eh - ed) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, abs(eh))
    # the ground state made on the device (ground_on_device) gives the same residual, energy and products
    devg = CC2Fold(d.hd, d.eps, d.no, d.s, t2ab, xp=xp, ground_on_device=True)
    (r1g, eg) = devg.ground()
    close(r1h, r1g)
    assert abs(eh - eg) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, abs(eh))
    for side in ('right', 'left'):
        (ah, fh), (ag, fg) = host.images(x, dens, side), devg.images(x, dens, side)
        for a, b in zip([ah] + fh, [ag] + fg):
            close(a, b)
    for side in ('right', 'left'):
        (ah, fh), (ad, fd), (af, ff) = host.images(x, dens, side), dev.images(x, dens, side), full.images(x, dens, side)
        for a, b, c in zip([ah] + fh, [ad] + fd, [af] + ff):
            close(a, b)
            close(c, b)
    for wl, wr in ((0.35, 0.35), (0.3, 0.4)):
        ph, pd = host.pair_overlap(y, wl, x, wr), dev.pair_overlap(y, wl, x, wr)
        assert isinstance(pd, float) and abs(ph - pd) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, abs(ph))
    # the doubles' <l2|r2> is the dot of the explicit doubles in the determinant metric
    l2, r2 = host.doubles(y, 0.3, 'left'), host.doubles(x, 0.4, 'right')
    dot = 0.5 * float(np.vdot(l2[0], r2[0])) + float(np.vdot(l2[1], r2[1]))
    assert abs(dev.pair_overlap(y, 0.3, x, 0.4) - dot) <= EE_CC3_DEVICE_IMAGE_BAR * max(1.0, abs(dot))


@pytest.mark.parametrize('budget', ['room', 'tight'])
def test_device_inner_space_keeps_the_products(device, budget, monkeypatch):
    """InnerSpace on the device (CuPy or the stand-in): its vectors, A0 images and kept matrices (h0 = U A0U^T and the
    projections on the outer rows) equal the full products of the vectors it holds, through adds, a compression,
    outer vectors added under the same key and a new key; with a budget of four vectors ('tight') the stacks move to
    host memory on the way and give the same space as the host InnerSpace."""
    from src.SingleReference.CC.cc3 import model as mm   # noqa: PLC0415
    xp = cc3_device.cp
    rng = np.random.default_rng(11)
    n = 60
    a0 = 0.1 * rng.standard_normal((n, n)) + np.diag(np.arange(1.0, n + 1))
    vm = np.linalg.qr(rng.standard_normal((n, 5)))[0].T.copy()
    sm, fm, am = vm @ a0.T + 0.01 * rng.standard_normal((5, n)), 0.01 * rng.standard_normal((5, 2, n)), vm @ a0.T
    if budget == 'tight':
        monkeypatch.setattr(mm, 'MM_INNER_DEVICE_FRACTION', 2 * 4 * 8.0 * n / cc3_device.device_bytes(xp))
        monkeypatch.setattr(mm, 'MM_INNER_DEVICE_GROW', 2)
    spaces = []
    for module in (np, xp):
        trials = np.random.default_rng(13).standard_normal((12, n))
        s = mm.InnerSpace(lambda v: a0 @ v, max_space=8, outer=5, xp=module)
        s.sync(1, vm[:3], sm[:3], fm[:3], am[:3])
        s.add_outer()
        for k, t in enumerate(trials):
            if k == 4:   # two more outer vectors, the same outer space
                s.sync(1, vm, sm, fm, am)
                s.add_outer()
            if k == 8:   # a restarted outer space: a new key
                s.sync(2, vm[::-1].copy(), sm[::-1].copy(), fm[::-1].copy(), am[::-1].copy())
                s.add_outer()
            if len(s.u) >= s.max_space:
                s.compress(s.combine(np.ones(len(s.u))))
            s.add(t)
        host = (lambda x: x) if s.xp is np else s.xp.asnumpy
        u, au = host(s.u.view()), host(s.au.view())
        vk, sk, fk, ak = s.outer
        assert np.max(np.abs(u @ u.T - np.eye(len(u)))) < 1e-12
        assert np.max(np.abs(au - u @ a0.T)) < 1e-12
        for kept, full in ((s.h0, u @ au.T), (s.pv, u @ vk.T), (s.ps, u @ sk.T), (s.pa, u @ ak.T),
                           (s.pf, np.einsum('in,jkn->ijk', u, fk))):
            assert np.max(np.abs(kept - full)) < 1e-12
        spaces.append((u, s.xp is np))
    (u_host, _), (u_dev, moved) = spaces
    assert moved == (budget == 'tight')
    assert u_host.shape == u_dev.shape
    # the QR of a compression gives a vector the sign of a coordinate that can be zero to rounding
    sign = np.where(np.sum(u_host * u_dev, axis=1) < 0, -1.0, 1.0)
    assert np.max(np.abs(u_host - sign[:, None] * u_dev)) < 1e-12


@pytest.mark.parametrize('spin', SPINS)
def test_given_host_hd_on_a_cc2_device_driver_gives_the_default_roots(system, spin, device):
    """set_amplitudes(t1, t2ab, ..., hd=H^) with a host H^ (dressed on the host, as a caller such as the CC2 force path
    passes it) on a driver whose CC2 products run on the device (cc3.cc2_on_device): the device CC2 kernel, and CC2
    roots equal to those of the driver that dresses its amplitudes itself (1e-10 Ha); an H^ holding device arrays is
    refused."""
    from src.SingleReference.CC.dfbase.hamiltonian import dressed   # noqa: PLC0415
    numerics = Numerics().derive('CC2 on the device', cc3=dict(device='gpu', cc2_on_device=True))
    args = (system['h1'], system['b'], system['eps'], system['no'], spin)
    ref = EESpace(*args, numerics=numerics)
    CC2(ref).ground()
    assert ref.cc2_xp is cc3_device.cp
    w_ref = [r['omega'] for r in CC2(ref).roots(2)]
    given = EESpace(*args, numerics=numerics)
    hd = dressed(system['h1'], system['b'], ref.t1)
    given.set_amplitudes(ref.t1, ref.t2ab, False, 'cc2', hd=hd)
    w = [r['omega'] for r in CC2(given).roots(2)]
    assert given.cc2_kernel().xp is cc3_device.cp
    assert np.max(np.abs(np.array(w) - w_ref)) < 1e-10
    xp = cc3_device.cp
    on = type(hd)({k: xp.asarray(v) for k, v in hd.f.items()},
                  {k: [tuple(xp.asarray(a) for a in pair) for pair in v] for k, v in hd.pairs.items()}, system['no'])
    with pytest.raises(ValueError, match='device arrays'):
        given.set_amplitudes(ref.t1, ref.t2ab, False, 'cc2', hd=on)


@pytest.mark.parametrize('on_device', [True, False])
@pytest.mark.parametrize('spin', SPINS)
def test_folded_route_roots_without_doubles_on_a_device_driver(system, spin, on_device, device):
    """The folded CC2 route (cc3.cc2_route 'folded': roots of omega, r1 and l1 only, l1 normalized with
    CC2Fold.pair_overlap) on a driver given T1, no t2ab and a host H^ (the CC2 force path's call), with the CC2 products
    on the device (cc2_on_device; the kernel on the device xp with t2ab=None) or on the host: the roots of the host driver on the
    same route (omega within 1e-10 Ha, r1 and l1 to 1e-8 up to the common sign), and no doubles kept."""
    from src.SingleReference.CC.dfbase.hamiltonian import dressed   # noqa: PLC0415
    args = (system['h1'], system['b'], system['eps'], system['no'], spin)
    folded = Numerics().derive('folded CC2 route', cc3=dict(cc2_route='folded'))
    gpu = folded.derive('CC2 on the device or not', cc3=dict(device='gpu', cc2_on_device=on_device))
    ground = EESpace(*args)
    CC2(ground).ground()
    hd = dressed(system['h1'], system['b'], ground.t1)
    roots = {}
    for key, numerics in (('host', folded), ('device', gpu)):
        d = EESpace(*args, numerics=numerics)
        d.set_amplitudes(ground.t1, None, False, 'cc2', hd=hd)
        roots[key] = CC2(d).roots(2)
        assert (d.cc2_kernel().xp is not np) == (key == 'device' and on_device)
        assert d.cc2_kernel().t2ab is None
    for a, b in zip(roots['host'], roots['device']):
        assert set(b) == {'omega', 'r1', 'l1'}
        assert abs(a['omega'] - b['omega']) < 1e-10
        for k in ('r1', 'l1'):
            sign = np.sign(float(np.vdot(a[k], b[k])))
            assert np.max(np.abs(a[k] - sign * b[k])) < 1e-8


def test_cc2_placement_follows_the_device_memory(device, monkeypatch):
    """cc2_placement: the host without a device or with cc2_on_device off; the device for a small model with the DF
    factors resident; the device with the factors copied at every product when the factors and the T3 cache do not
    fit the free memory; the host when the CC2 model itself does not fit the device."""
    xp = cc3_device.cp
    place = cc3_device.cc2_placement
    monkeypatch.setattr(cc3_device, 't3_cache_gb', lambda module: 0.1)     # a T3 cache of 0.1 GB
    # the device size is explicit (not the machine's): the memory at which the CC2 model of (2500, 110, 5) fits and its
    # factors plus the T3 cache do not (0.3 GB short of them), the same total and free memory
    nv = 110 - 5
    need = 8.0 * (2500 * nv ** 2 + (nv * 5) ** 2 + 6 * 2500 * 110 ** 2 + 6 * CC2_TILE_ELEMENTS)
    size = int((need + 0.3e9) / EE_CC3_CC2_DEVICE_FRACTION)
    monkeypatch.setattr(cc3_device, 'device_bytes', lambda module: size)
    monkeypatch.setattr(cc3_device, 'free_bytes', lambda module: size)
    assert place(np, 100, 50, 5)[:2] == (np, False)
    assert place(xp, 100, 50, 5, wanted=False)[:2] == (np, False)
    got, resident, text = place(xp, 100, 50, 5)
    assert got is xp and resident and 'resident' in text
    # the CC2 model, the factors and the T3 cache together pass the shared fraction of the free memory
    got, resident, text = place(xp, 2500, 110, 5)
    assert got is xp and not resident and 'copied at every product' in text
    assert place(xp, 100000, 400, 20)[:2] == (np, False)


@pytest.mark.parametrize('spin', SPINS)
def test_resident_factors_give_the_same_derivative_hamiltonian(water, spin, device):
    """differentiated with the DF factors already on the device (resident) equals the copy-in route."""
    from src.SingleReference.CC.dfbase.hamiltonian import differentiated   # noqa: PLC0415
    xp = cc3_device.cp
    h1 = df_space.core_hamiltonian(water['eps'], water['b'], water['no'])
    d = EESpace(h1, water['b'], water['eps'], water['no'], spin)
    CC2(d).ground()
    bh = d.hd.pairs['abab'][0][0]
    x = np.random.default_rng(9).standard_normal(d.d1.shape)
    ref = differentiated(d.h1, d.b, d.t1, x, d.s, bh=bh, xp=xp)
    got = differentiated(d.h1, d.b, d.t1, x, d.s, bh=bh, xp=xp, resident=(xp.asarray(d.b), xp.asarray(bh)))
    assert np.array_equal(ref.f['aa'], got.f['aa'])
    for key in ('vv', 'oo', 'ov'):
        assert np.array_equal(ref.rank_one[key], got.rank_one[key])
    for block in ('aaaa', 'abab', 'bbbb'):
        for (a, b), (c, e) in zip(ref.pairs[block], got.pairs[block]):
            assert np.array_equal(a, c) and np.array_equal(b, e)


@pytest.mark.parametrize('spin', SPINS)
def test_gemm_folded_v_builds_equal_the_reference_sequence(system, spin, monkeypatch, device):
    """The batched V builds with g taken from f within the second GEMM (beta = 1, alpha = -1; the device route,
    forced here on any array module) give the images of the reference sequence (both products, then the difference)
    within 1e-12 relative: the same sums, rounded differently."""
    cpu, _ = _drivers(system, spin)
    x = np.random.default_rng(1).standard_normal(cpu.packed_diagonal().size)
    out = []
    for folds in (False, True):
        monkeypatch.setattr(cc3_triples_batched, '_folds', lambda arr, folds=folds: folds)
        monkeypatch.setattr(cc3_triples_batched, 'EE_CC3_TRIPLES_BATCH', 4)
        out.append(_images(_drivers(system, spin)[1], x))
    plain, folded = out
    assert _rel(folded[0], plain[0]) < 1e-12
    for a, b in zip(folded[1], plain[1]):
        assert _rel(a, b) < 1e-12
    for key in ('aa', 'aaaa', 'abab'):
        assert _rel(folded[2][key], plain[2][key]) < 1e-12


def test_triple_batches_read_their_size_when_a_run_starts():
    """A constant size cuts the triples into the same runs as before; a size read per run (the device memory free at
    that moment) shrinks later runs, and every triple stays in its place."""
    import types
    from src.SingleReference.CC.cc3.triples import UniqueTriples
    owner = np.zeros(4, dtype=int)
    me = types.SimpleNamespace(_owner=lambda: owner)
    triples = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3)]
    fixed = list(UniqueTriples._triple_batches(me, range(7), triples, 3))
    assert fixed == [[0, 1, 2], [3, 4, 5], [6]]
    sizes = iter([3, 2, 1, 1])
    shrinking = list(UniqueTriples._triple_batches(me, range(7), triples, lambda: next(sizes)))
    assert shrinking == [[0, 1, 2], [3, 4], [5], [6]]


class _Pool:
    """CuPy's memory pool over the strict stand-in arrays: in use, the bytes of the live arrays' buffers (a view counts
    its base once); reserved, the most in use since the last free_all_blocks; on a device of `size` bytes whose free
    memory is what the pool does not reserve."""

    def __init__(self, size):
        self.size, self.used, self.reserved, self.peak, self._live = size, 0, 0, 0, set()

    def track(self, a):
        root = a
        while isinstance(root.base, np.ndarray):
            root = root.base
        key = id(root)
        if not root.flags.owndata or key in self._live:
            return
        self._live.add(key)
        self.used += root.nbytes
        self.peak = max(self.peak, self.used)
        self.reserved = max(self.reserved, self.used)
        weakref.finalize(root, self._gone, key, root.nbytes)

    def _gone(self, key, nbytes):
        self._live.discard(key)
        self.used -= nbytes

    def used_bytes(self):
        return self.used

    def total_bytes(self):
        return self.reserved

    def free_bytes(self):
        return self.reserved - self.used

    def free_all_blocks(self):
        self.reserved = self.used


@pytest.fixture
def pooled(monkeypatch):
    """The strict stand-in device with a memory pool (_Pool, 1 TB until a test sets its size)."""
    pool = _Pool(1e12)
    init = _StandInArray.__init__

    def tracked(self, a):
        init(self, a)
        if isinstance(a, np.ndarray):
            pool.track(a)

    class Device:
        id = 0

        @property
        def mem_info(self):
            return pool.size - pool.reserved, pool.size
    monkeypatch.setattr(_StandInArray, '__init__', tracked)
    monkeypatch.setattr(_StandInModule.cuda, 'Device', Device)
    monkeypatch.setattr(_StandInModule, 'get_default_memory_pool', staticmethod(lambda: pool), raising=False)
    monkeypatch.setattr(cc3_device, 'cp', _StandInModule)
    return pool


def test_no_ccsd_kernel_is_held_at_the_ccsdr3_triples_passes(water, pooled, monkeypatch):
    """CCSDR(3) of the runner on the (stand-in) device, doubles in host memory as in production: at the ground-state
    T3 feedback pass and at the paired correction pass no RI-CCSD kernel is alive (the EOM-CCSD roots' kernels, the
    expectation values' kernel and the feedback term's kernels at shifted amplitudes have handed their arrays back):
    the feedback pass starts on an empty device, the correction pass with its own inputs only (the resident dressed
    factors and the two spins' derivative Hamiltonians, about 4 factor-sized arrays); the frequencies are the
    CPU's."""
    live = weakref.WeakSet()
    init = CCSDKernel.__init__

    def counted(self, *args, **kwargs):
        live.add(self)
        init(self, *args, **kwargs)
    monkeypatch.setattr(CCSDKernel, '__init__', counted)
    seen = []
    for owner, name in ((df_space.DFSpace, 'triples_pass'), (TriplesCorrection, 'run'),
                        (TriplesCorrection, 'run_pair')):
        def spy(*args, run=getattr(owner, name), **kwargs):
            seen.append((len(live), pooled.used))
            return run(*args, **kwargs)
        monkeypatch.setattr(owner, name, spy)
    args = (water['b'], water['eps'], water['no'], SPINS, 1, ('ccsdr3',))
    ref = excitation_energies(*args)
    seen.clear()
    gpu = Numerics().derive('triples on the device', cc3={'device': 'gpu', 'device_doubles': 'host'})
    dev = excitation_energies(*args, numerics=gpu)
    factors = water['b'].nbytes
    assert len(seen) == 2
    assert all(kernels == 0 for kernels, _ in seen)
    assert seen[0][1] == 0 and seen[1][1] <= 5 * factors
    for spin in SPINS:
        assert abs(dev[spin][0]['ccsdr3_omega'] - ref[spin][0]['ccsdr3_omega']) < EE_CC3_DEVICE_OMEGA_BAR


@pytest.mark.parametrize('spin', SPINS)
def test_ccsd_kernel_stays_within_its_device_model(system, spin, pooled):
    """An RI-CCSD kernel on a (stand-in) device of three times its model: through two right products and a left one
    its arrays besides the kept intermediates stay within the model (dfbase.device.ccsd_device_bytes), the kept ones
    within the room set when it was made (dfbase.device.ccsd_keep_bytes), all of it within
    EE_CC3_CCSD_DEVICE_FRACTION of what the device could give then, and the products are the CPU's; release_kept
    hands the kept ones back and the next product has the same bits; on a device
    of 1.2 times the model (past that fraction) the kernel runs on the host."""
    no, nv, naux = system['no'], len(system['eps']) - system['no'], system['b'].shape[0]
    model = cc3_device.ccsd_device_bytes(no, nv, naux)
    cpu, gpu = _drivers(system, spin)
    rng = np.random.default_rng(7)
    r1, l1 = rng.standard_normal(cpu.d1.shape), rng.standard_normal(cpu.d1.shape)
    r2 = cpu.unpack(cpu.pack(r1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    l2 = cpu.unpack(cpu.pack(l1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    gpu.drop_device_copies()
    pooled.free_all_blocks()
    pooled.size = pooled.used + 3 * model
    base, free = pooled.used, cc3_device.free_bytes(_StandInModule)
    pooled.peak = base
    kernel = gpu.ccsd_kernel()
    assert kernel.xp is _StandInModule
    room = kernel._room
    assert room == max(0.0, min(EE_CC3_CC2_DEVICE_FRACTION * free, EE_CC3_CCSD_DEVICE_FRACTION * free - model))
    got = [kernel.right(r1, r2), kernel.right(r1, r2), kernel.left(l1, l2)]
    # the groups' intermediates (the combined H^ blocks and G caches in the same dict are part of the model)
    kept = sum(x.nbytes for key, x in kernel._c.items() if key[0] in kernel.plans)
    assert kept <= room
    assert pooled.peak - base - kept <= model
    assert pooled.peak - base <= EE_CC3_CCSD_DEVICE_FRACTION * free
    want = [cpu.ccsd_kernel().right(r1, r2), cpu.ccsd_kernel().left(l1, l2)]
    for a, b in zip(got[1:], want):
        assert _rel(a[0], b[0]) < EE_CC3_DEVICE_IMAGE_BAR
        assert all(_rel(x, y) < EE_CC3_DEVICE_IMAGE_BAR for x, y in zip(a[1], b[1]))
    assert all(np.array_equal(x, y) for x, y in zip(got[0][1], got[1][1]))
    # before a triples pass the kept intermediates go (and their room comes back); the next product makes them again
    used = pooled.used
    kernel.release_kept()
    assert pooled.used == used - kept and kernel._room == room
    again = kernel.right(r1, r2)
    assert np.array_equal(again[0], got[0][0]) and all(np.array_equal(x, y) for x, y in zip(again[1], got[0][1]))
    gpu.release_ccsd_kernel()
    del kernel
    gpu.set_amplitudes(cpu.t1, cpu.t2ab, True, 'ccsd')
    pooled.size = pooled.reserved + 1.2 * model
    assert gpu.ccsd_placement()[0] is np


@pytest.fixture
def no_collector():
    """The cyclic garbage collector off for the test: device arrays that only a reference cycle holds stay alive, as
    they do on a GPU until the collector happens to run (it counts objects, not device bytes)."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.mark.parametrize('spin', SPINS)
def test_device_term_lists_hold_nothing_past_their_evaluation(system, spin, pooled, no_collector):
    """With the cyclic collector off, a term list on the (stand-in) device hands back every device array when it
    returns: a Hamiltonian copied per call (dfbase.device.on_device: its pairs keep the memo, which holds the device
    Hamiltonian only weakly), the restricted-range rows of evaluate_in_spaces (its recursive closure is emptied) and
    the held operands once dropped; the results are the CPU's."""
    cpu, gpu = _drivers(system, spin)
    no, nv = cpu.no, cpu.nv
    rng = np.random.default_rng(3)
    r1 = rng.standard_normal(cpu.d1.shape)
    r2 = cpu.unpack(cpu.pack(r1, [rng.standard_normal(cpu.d2.shape)] * 2))[1]
    gpu.drop_device_copies()
    base = pooled.used
    # a Hamiltonian copied for one call goes with its last user
    copy = cc3_device.on_device(DFHamiltonian(cpu.hd.f, dict(cpu.hd.pairs), no), _StandInModule)
    assert copy.pairs['abab'][0][0].a.nbytes > 0 and pooled.used > base
    del copy
    assert pooled.used == base
    # rows on a range of the doubles (the multilevel rows), and a term list on a Hamiltonian of one call
    spec = TERMS['R'][(2, 1, 'abab')]
    ranges = {'t2': (slice(0, no), slice(0, nv - 1))}
    vectors = dict(cpu.t2, **cpu.right_vectors(r1, r2))
    ham, dev = gpu.operands(gpu.hd, vectors)
    got = cc3_device.to_host(gpu.ev.evaluate_in_spaces(spec, ham, dev, ranges))
    del ham, dev
    once = DFHamiltonian(cpu.hd.f, dict(cpu.hd.pairs), no)
    full = gpu.evaluate(spec, once, vectors)
    gpu.drop_device_copies()
    assert pooled.used == base
    assert _rel(got, cpu.ev.evaluate_in_spaces(spec, cpu.hd, vectors, ranges)) < EE_CC3_DEVICE_IMAGE_BAR
    assert _rel(full, cpu.evaluate(spec, cpu.hd, vectors)) < EE_CC3_DEVICE_IMAGE_BAR


def test_multilevel_stages_hand_back_the_device_between_stages(water, pooled, no_collector, monkeypatch):
    """The runner's mlcc3 on the (stand-in) device with the cyclic collector off: the multilevel stages start on an
    empty device (the earlier spaces' operands, kernels and CC2 factors handed back), and a spin's roots start with no
    other multilevel space holding device arrays (the singlet's kernels, CC2 factors and operands go when its roots
    are done); the frequencies are the CPU's."""
    spaces, seen = [], {}
    init = MultilevelSpace.__init__

    def made(self, *args, **kwargs):
        spaces.append(self)
        init(self, *args, **kwargs)
    monkeypatch.setattr(MultilevelSpace, '__init__', made)
    watch = cc3_device.DeviceWatch.__call__

    def census(self, label, log, force=False):
        if 'start of the multilevel' in label:
            seen['start'] = pooled.used
        return watch(self, label, log, force)
    monkeypatch.setattr(cc3_device.DeviceWatch, '__call__', census)
    roots = MLCC3.roots

    def holding(self, *args, **kwargs):
        seen[self.space.spin] = [x.spin for x in spaces if x is not self.space and
                                 (x._sd is not None or x._cc2_factors is not None or x._held)]
        return roots(self, *args, **kwargs)
    monkeypatch.setattr(MLCC3, 'roots', holding)
    base = Numerics().derive('partial multilevel spaces', cc3={'mlcc3_cut_ccsd': 2e-2, 'mlcc3_cut_t3': 1e-1})
    args = (water['b'], water['eps'], water['no'], SPINS, 1, ('mlcc3',))
    ref = excitation_energies(*args, numerics=base)
    spaces.clear()
    seen.clear()
    dev = excitation_energies(*args, numerics=base.derive('on the device', cc3={'device': 'gpu',
                                                                                 'device_doubles': 'host'}))
    assert seen == {'start': 0, 'singlet': [], 'triplet': []}
    for spin in SPINS:
        assert abs(dev[spin][0]['mlcc3_omega'] - ref[spin][0]['mlcc3_omega']) < EE_CC3_DEVICE_OMEGA_BAR


def test_cc3_roots_of_one_spin_leave_the_device_to_the_other(water, pooled, no_collector, monkeypatch):
    """The runner's cc3 on the (stand-in) device, doubles in host memory as in production, with the cyclic collector
    off: when the triplet's roots start, the singlet's space holds no device arrays (operands, kernels, CC2 factors)
    and the T3 cache the two spaces share holds no singlet arrays (the triplet passes read triplet ones only), so the
    device is as empty as at the singlet's start; the frequencies are the CPU's."""
    spaces, seen = [], {}
    init = df_space.DFSpace.__init__

    def made(self, *args, **kwargs):
        spaces.append(self)
        init(self, *args, **kwargs)
    monkeypatch.setattr(df_space.DFSpace, '__init__', made)
    roots = CC3.roots

    def holding(self, *args, **kwargs):
        d = self.space
        others = [x for x in spaces if x is not d and x.spin != d.spin and x.t3_cache is d.t3_cache]
        seen[d.spin] = (pooled.used, sorted({k[0] for k in d.t3_cache.store}),
                        [x.spin for x in others if x._sd is not None or x._cc2_factors is not None or x._held])
        return roots(self, *args, **kwargs)
    monkeypatch.setattr(CC3, 'roots', holding)
    args = (water['b'], water['eps'], water['no'], SPINS, 1, ('cc3',))
    ref = excitation_energies(*args)
    spaces.clear()
    seen.clear()
    dev = excitation_energies(*args, numerics=Numerics().derive('on the device', cc3={'device': 'gpu',
                                                                                      'device_doubles': 'host'}))
    assert seen['singlet'][2] == [] and seen['triplet'][1:] == ([], [])
    assert seen['triplet'][0] <= seen['singlet'][0]
    for spin in SPINS:
        assert abs(dev[spin][0]['cc3_omega'] - ref[spin][0]['cc3_omega']) < EE_CC3_DEVICE_OMEGA_BAR


def test_inner_space_leaves_the_ccsd_kernel_its_model(water, pooled):
    """The CC3 root solver's inner stacks grow on the device only within what the space leaves them
    (DFSpace.solver_free_bytes: the free memory less the RI-CCSD kernel's model): on a device with that model and a
    little more free they move to host memory at the first vector, with three times the model free they stay on the
    device; the same inner matrix either way to rounding."""
    # the space's sizes are what count here (its core Hamiltonian is the orbital energies')
    d = EESpace(np.diag(water['eps']), water['b'], water['eps'], water['no'], 'singlet',
                numerics=Numerics().derive('on the device', cc3={'device': 'gpu'}))
    model = cc3_device.ccsd_device_bytes(d.no, d.nv, d.b.shape[0])
    # vectors whose first growth (MM_INNER_DEVICE_GROW rows of one stack) takes a tenth of the model
    n = int(model / (80.0 * MM_INNER_DEVICE_GROW))
    rng = np.random.default_rng(5)
    w = 1.0 + rng.random(n)
    vectors = rng.standard_normal((6, n))
    pooled.free_all_blocks()
    out = {}
    for size in (1.05, 3.0):
        pooled.size = pooled.reserved + size * model
        assert d.solver_free_bytes(_StandInModule) == max(0.0, cc3_device.free_bytes(_StandInModule) - model)
        inner = InnerSpace(lambda v: w * v, 10, 4, xp=_StandInModule, free=d.solver_free_bytes)
        for v in vectors:
            inner.add(v)
        out[size] = (inner.xp, inner.h0)
    assert out[1.05][0] is np and out[3.0][0] is _StandInModule
    assert np.allclose(out[1.05][1], out[3.0][1], rtol=0.0, atol=1e-12 * np.abs(out[3.0][1]).max())
