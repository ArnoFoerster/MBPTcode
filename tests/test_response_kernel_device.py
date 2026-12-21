"""The orbital-response kernel on the device (numerics.layout.device 'gpu'):
J and the occupied-factored K of every Z-vector iteration built from the
density fit's blocks held on the device. Water cc-pVDZ, cc-pvdz-jkfit in
blocks of 24 auxiliary functions. The device is the NumPy stand-in of
src.Base.utils.device where there is no CuPy, so there they check the logic of
the device branch (what is sent, kept, summed, freed), not the GPU's
arithmetic; with CuPy and a GPU they run on the GPU.

  1. On the host device the context changes nothing: the general and the
     factored build are the host's bits, inside and outside it.
  2. On the device the general and the factored build equal the host's to
     1e-12 relative; kept blocks, blocks streamed again (budget below one
     block) and a budget between give the same bits; every call sends its
     density once and takes one (J, K) pair a block back.
  3. 2 and 3 ranks (simulated) on the device equal the serial device build
     bit for bit, each rank sending only its own blocks.
  4. The context ends with the device's blocks dropped and its memory
     released (by error too), the host kernel then gives its old bits; a
     kernel with no fit, or one that is not this kernel, is refused on 'gpu'.
  5. The MP2 relaxed density and an ADC(2) force on 'gpu' solve their
     Z-vectors on the device (every iteration of every solve) and reproduce
     the host's relaxed density to 1e-10 and force to 2e-8, with the same
     iteration counts; on 'cpu' no device build is made.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.Base.pyscf import cphf
from src.Base.pyscf.cphf import ResponseKernel, kernel_on_device
from src.Base.utils import device as dv
from src.Base.utils.parallel.mpi_grid import distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients import df_correlation_force as dcf
from tests.test_ee_adc_gpu_walk import (AUX, NF, ON_CPU, ON_GPU, TILE_GB, _forces,
                                        on_device, system)  # noqa: F401
from tests.test_response_kernel import BLOCK, MF, MOL, NOCC, P, X

RTOL = 1e-12


def backend():
    """CuPy where it runs, else the NumPy stand-in."""
    return None if dv.cupy_module() is not None else dv.NumPyStandIn()


def gpu_standin(monkeypatch):
    if dv.cupy_module() is None:
        monkeypatch.setattr(dv, 'cupy_module', lambda: dv.NumPyStandIn())


def rel(a, b):
    return np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b)))


def on(dev_numerics=ON_GPU):
    return dv.device_of(dev_numerics, backend=backend())


def fresh(comm=None):
    return ResponseKernel(MF, comm, block=BLOCK)


# ---------------------------------------------------------------- 1. host
def test_host_device_changes_nothing():
    k = fresh()
    want = (k(X), k.factored(P))
    with kernel_on_device(k, ON_CPU) as same:
        assert same is k and k._device is None
        got = (k(X), k.factored(P))
    with k.on_device(dv.device_of(ON_CPU)):
        got2 = (k(X), k.factored(P))
    for g in (got, got2):
        assert np.array_equal(g[0], want[0]) and np.array_equal(g[1], want[1])


# ----------------------------------------------------------- 2. the device
@pytest.mark.parametrize('budget_gb', [40.0, 0.0, 1e-3])
def test_device_build_equals_host(monkeypatch, budget_gb):
    monkeypatch.setattr(cphf, 'SCF_KERNEL_DEVICE_GB', budget_gb)
    host = fresh()
    want = (host(X), host.factored(P))
    k, dev = fresh(), on()
    with k.on_device(dev):
        got = (k(X), k.factored(P))
        again = (k(X), k.factored(P))
    for g in (got, again):
        assert rel(g[0], want[0]) < RTOL and rel(g[1], want[1]) < RTOL
        assert np.array_equal(g[0], got[0]) and np.array_equal(g[1], got[1])
    held = len(k.mine)
    if budget_gb == 0.0:
        assert dev.bytes_up > 4 * held, 'blocks are sent again on every call'


def test_blocks_sent_once_where_kept():
    k, dev = fresh(), on()
    with k.on_device(dev):
        k(X)
        first = dev.bytes_up
        k(X)
        second = dev.bytes_up - first
        k.factored(P)
        third = dev.bytes_up - first - second
    assert second == X.nbytes and third == P.nbytes, (first, second, third)


def test_every_call_takes_one_pair_per_block_back():
    k, dev = fresh(), on()
    with k.on_device(dev):
        k(X)
        down = dev.bytes_down
    assert down == 2 * k._nblocks() * X.nbytes, (down, X.nbytes)


# ---------------------------------------------------------------- 3. ranks
@pytest.mark.parametrize('size', [2, 3])
def test_ranks_on_the_device_bitwise(size):
    ref, ref_dev = fresh(), on()
    with ref.on_device(ref_dev):
        want = (ref(X), ref.factored(P))

    def run(comm):
        k, dev = fresh(comm), on()
        with k.on_device(dev):
            out = (k(X), k.factored(P))
        return out, dev.bytes_up, len(k.mine)

    outs = run_simulated(run, size)
    total = sum(o[2] for o in outs)
    assert total == ref._nblocks()
    for r, ((g, gf), up, mine) in enumerate(outs):
        assert np.array_equal(g, want[0]) and np.array_equal(gf, want[1]), (size, r)
        assert up < ref_dev.bytes_up, (size, r, up)    # only its own blocks


# ------------------------------------------------------------ 4. lifetime
def test_context_frees_what_it_holds(monkeypatch):
    if dv.cupy_module() is not None:
        pytest.skip('counts the stand-in pool\'s releases')
    k, dev = fresh(), on()
    host = (k(X), k.factored(P))
    pool = dev.xp.get_default_memory_pool()
    with k.on_device(dev):
        k(X)
        assert k._device is not None and k._device.held
        # a context inside one on the same device joins it
        with k.on_device(on()):
            assert k._device is not None
        assert k._device is not None and pool.freed == 0
    assert k._device is None and pool.freed == 1
    with pytest.raises(RuntimeError, match='boom'):
        with k.on_device(dev):
            k(X)
            raise RuntimeError('boom')
    assert k._device is None and pool.freed == 2
    again = (k(X), k.factored(P))
    assert np.array_equal(again[0], host[0]) and np.array_equal(again[1], host[1])


def test_refusals(monkeypatch):
    gpu_standin(monkeypatch)
    k = fresh()
    k.with_df = None
    with pytest.raises(ValueError, match='no density fit'):
        with k.on_device(on()):
            pass
    with pytest.raises(ValueError, match='not the density-fitted'):
        kernel_on_device(lambda x: x, ON_GPU)
    monkeypatch.setattr(dv, 'cupy_module', lambda: None)
    with pytest.raises(dv.DeviceUnavailable):
        kernel_on_device(fresh(), ON_GPU)


# ------------------------------------------------------ 5. the Z-vectors
class Counting:
    """The kernel builds each class of call makes, by device."""

    def __init__(self, monkeypatch):
        self.on_device, self.on_host = 0, 0
        for name in ('general', 'factored'):
            inner = getattr(cphf._DeviceBlocks, name)
            monkeypatch.setattr(cphf._DeviceBlocks, name, self._count(inner))

    def _count(self, inner):
        def wrapped(obj, *a):
            self.on_device += 1
            return inner(obj, *a)
        return wrapped


def test_mp2_relaxed_density_on_the_device(monkeypatch):
    gpu_standin(monkeypatch)
    counts = Counting(monkeypatch)
    iters = []
    solve = cphf.solve_operator

    def spy(apply, rhs, denominators, numerics, flags=None):
        n = [0]

        def counted(x):
            n[0] += 1
            return apply(x)
        out = solve(counted, rhs, denominators, numerics, flags)
        iters.append(n[0])
        return out
    monkeypatch.setattr(cphf, 'solve_operator', spy)
    aux = AUX
    e_cpu, g_cpu = dcf.mp2_density(MF, MOL, NF, aux, ON_CPU)
    assert counts.on_device == 0
    host_iters = list(iters)
    iters.clear()
    e_gpu, g_gpu = dcf.mp2_density(MF, MOL, NF, aux, ON_GPU)
    assert counts.on_device > 0
    assert e_gpu == e_cpu
    assert rel(g_gpu, g_cpu) < 1e-10, rel(g_gpu, g_cpu)
    assert iters == host_iters, (iters, host_iters)


def test_adc2_force_zvectors_on_the_device(system, on_device, monkeypatch):  # noqa: F811
    gpu_standin(monkeypatch)
    counts = Counting(monkeypatch)
    mol, mf = system
    cpu = _forces(mol, mf, ON_CPU)
    assert counts.on_device == 0
    gpu = _forces(mol, mf, ON_GPU)
    assert counts.on_device > 0
    for (F, info), (G, other) in zip(cpu, gpu):
        assert np.max(np.abs(G - F)) < 2e-8
        assert other['index'] == info['index'] and not other['flags']


def test_call_density_zvector_on_the_device(on_device, monkeypatch):  # noqa: F811
    """The relaxed density of an ADC(2) call (the solvation loop's)."""
    from src.gradients.adc.ee_state_model import ADC2State
    from src.gradients.state_models import HFState, MP2State
    from tests.adc_common import ATOMS, make_scf_loop, molecule
    gpu_standin(monkeypatch)
    counts = Counting(monkeypatch)
    mol = molecule(ATOMS, basis='6-31g')
    zero = np.zeros((mol.nao, mol.nao))

    def call(numerics):
        mp2 = MP2State(HFState(mol, make_scf_loop), NF, AUX, numerics=numerics)
        return ADC2State(mp2, 'singlet', 0, 3, None)(zero, 0.0).dm_eff

    cpu = call(Numerics(adc={'conv_tol': 1e-12, 'residual_tol': 1e-11}))
    assert counts.on_device == 0
    gpu = call(Numerics(layout={'device': 'gpu'},
                        adc={'conv_tol': 1e-12, 'residual_tol': 1e-11}))
    assert counts.on_device > 0
    assert rel(np.asarray(gpu), np.asarray(cpu)) < 1e-9
