"""The RI-CCSD kernel (ccsd/kernel.py) against the pdaggerq term lists (tests/ccsd_term_lists.py, the oracle), singlets
and triplets on H2O/6-31G (weigend fit) at a nonzero T1 and a pair-symmetric T2 (not converged, so every term counts),
in canonical and in non-canonical orbitals (rotated within the occupied and within the virtual block): the gate of any
change to the kernel or to the term lists.

1. the ground-state residual (singles, abab doubles) and the energy (GS, E);
2. the CCSD-form rows on the right (R) and on the left (L), spin-adapted vectors of each parity, and the other parity
   on the same kernel (the CC3 ground-state step asks for singlet rows on a triplet space);
3. the output range space = (o_S, v_S) of ground, right and left: that block of the whole rows;
4. the space's rows (DFSpace.ground_rows, right_sd, left_sd, sd_rows) and the expectation value routed to the kernel;
5. the same bits on 1, 2 and 3 (simulated) ranks, with one occupied row per tile and several virtual-row tiles, and
   with kept and with re-formed intermediates;
6. the device path (xp = CuPy, or the strict stand-in array module of test_cc3_gpu in its place): the same rows as the
   term lists, ranged and whole, and the space placing its kernel on the device.
"""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerics.constants import EE_CC3_DEVICE_IMAGE_BAR
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.CC.dfbase import device as cc3_device, space as df_space
from src.SingleReference.CC.ccsd import kernel as ccsd_kernel
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.ccsd.kernel import CCSDKernel
from src.SingleReference.CC.cc3.space import EESpace
from tests import ccsd_term_lists as oracle
from tests.test_cc3_gpu import _StandInModule

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
SPINS = ['singlet', 'triplet']
PARITY = {'singlet': 1.0, 'triplet': -1.0}
# the kernel and the term lists add the same products in other orders
TOL = 1e-12


def _vectors(rng, nv, no, s):
    """Two (x1, [x2 aaaa, x2 abab]) of parity s, a singlet's singlet-coupled (aaaa = abab - abab^(ab))."""
    out = []
    for _ in range(2):
        x = rng.standard_normal((nv, nv, no, no))
        ab = x + s * x.transpose(1, 0, 3, 2)
        if s > 0:
            aa = ab - ab.transpose(1, 0, 2, 3)
        else:
            y = rng.standard_normal((nv, nv, no, no))
            aa = y - y.transpose(1, 0, 2, 3) - y.transpose(0, 1, 3, 2) + y.transpose(1, 0, 3, 2)
        out.append((rng.standard_normal((nv, no)), [aa, ab]))
    return out


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    h1 = c.T @ mf.get_hcore() @ c
    nv = len(mf.mo_energy) - no
    rng = np.random.default_rng(5)
    t1 = 0.05 * rng.standard_normal((nv, no))
    t2 = 0.05 * rng.standard_normal((nv, nv, no, no))
    t2 = t2 + t2.transpose(1, 0, 3, 2)
    vecs = {spin: _vectors(rng, nv, no, s) for spin, s in PARITY.items()}
    return dict(h1=h1, b=b, no=no, nv=nv, eps=mf.mo_energy, t1=t1, t2=t2, vecs=vecs)


def _rotated(system, seed=11):
    """The system in orbitals rotated within the occupied and within the virtual block (a non-canonical Fock matrix,
    as the semicanonical-per-group spaces of a multilevel model give)."""
    no, nv = system['no'], system['nv']
    rng = np.random.default_rng(seed)
    u = np.zeros((no + nv,) * 2)
    u[:no, :no] = np.linalg.qr(rng.standard_normal((no, no)))[0]
    u[no:, no:] = np.linalg.qr(rng.standard_normal((nv, nv)))[0]
    b = np.einsum('Qpq,pr,qs->Qrs', system['b'], u, u, optimize=True)
    return dict(system, b=b, h1=u.T @ system['h1'] @ u)


@pytest.fixture(scope='module', params=['canonical', 'noncanonical'])
def orbitals(request, system):
    return system if request.param == 'canonical' else _rotated(system)


def _space(system, spin):
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    d.set_amplitudes(system['t1'], system['t2'], False, 'given')
    return d


def _kernel(d, comm=None):
    return CCSDKernel(d.hd, d.eps, d.no, d.s, d.t2ab, comm=comm)


def _err(a, b):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(1.0, np.max(np.abs(np.asarray(b))))


def _close(got, ref):
    assert _err(got[0], ref[0]) < TOL
    assert _err(got[1][0], ref[1][0]) < TOL
    assert _err(got[1][1], ref[1][1]) < TOL




@pytest.mark.parametrize('spin', SPINS)
def test_ground_state_equals_the_term_lists(orbitals, spin):
    d = _space(orbitals, spin)
    omega1, omega2, e = _kernel(d).ground()
    ref1, ref2 = oracle.ground_rows(d)
    assert _err(omega1, ref1) < TOL and _err(omega2, ref2) < TOL
    assert abs(e - oracle.energy(d)) < TOL * abs(e)


@pytest.mark.parametrize('spin', SPINS)
def test_right_and_left_rows_equal_the_term_lists(orbitals, spin):
    d = _space(orbitals, spin)
    k = _kernel(d)
    (r1, r2), (l1, l2) = orbitals['vecs'][spin]
    for _ in range(2):
        # the second product reads the kept intermediates
        _close(k.right(r1, r2), oracle.right_sd(d, r1, r2))
        _close(k.left(l1, l2), oracle.left_sd(d, l1, l2))
    # the left rows are the adjoint of the right ones in <L|X>
    ref = d.dot((l1, l2), oracle.right_sd(d, r1, r2))
    assert abs(d.dot(k.left(l1, l2), (r1, r2)) - ref) < TOL * abs(ref)


@pytest.mark.parametrize('spin', SPINS)
def test_other_parity_on_the_same_kernel(orbitals, spin):
    """A product at the other parity (s given) equals the term lists at that parity, before and after products at the
    kernel's own."""
    d = _space(orbitals, spin)
    k = _kernel(d)
    other = 'triplet' if spin == 'singlet' else 'singlet'
    (r1, r2), _ = orbitals['vecs'][other]
    (q1, q2), _ = orbitals['vecs'][spin]
    s = PARITY[other]
    _close(k.right(r1, r2, s), oracle.right_sd(d, r1, r2, s))
    _close(k.right(q1, q2), oracle.right_sd(d, q1, q2))
    _close(k.right(r1, r2, s), oracle.right_sd(d, r1, r2, s))


@pytest.mark.parametrize('spin', SPINS)
def test_output_range_equals_the_term_lists(orbitals, spin):
    """space = (o_S, v_S): the doubles of the leading o_S occupied and v_S virtual orbitals (inputs whole) equal that
    block of the term lists' rows; the singles whole; the whole space as a range is the full call bit for bit."""
    d = _space(orbitals, spin)
    k = _kernel(d)
    no, nv = orbitals['no'], orbitals['nv']
    (r1, r2), (l1, l2) = orbitals['vecs'][spin]
    for os_, vs in ((no - 1, nv - 3), (1, 2)):
        for got, ref in ((k.right(r1, r2, space=(os_, vs)), oracle.right_sd(d, r1, r2)),
                         (k.left(l1, l2, space=(os_, vs)), oracle.left_sd(d, l1, l2))):
            assert _err(got[0], ref[0]) < TOL
            for x, y in zip(got[1], ref[1]):
                assert x.shape == (vs, vs, os_, os_)
                assert _err(x, y[:vs, :vs, :os_, :os_]) < TOL
        o1, o2, e = k.ground(space=(os_, vs))
        ref1, ref2 = oracle.ground_rows(d)
        assert _err(o1, ref1) < TOL and abs(e - oracle.energy(d)) < TOL * abs(e)
        assert o2.shape == (vs, vs, os_, os_) and _err(o2, ref2[:vs, :vs, :os_, :os_]) < TOL
    whole, full = k.right(r1, r2, space=(no, nv)), k.right(r1, r2)
    assert np.array_equal(whole[0], full[0]) and all(np.array_equal(x, y) for x, y in zip(whole[1], full[1]))


@pytest.mark.parametrize('spin', SPINS)
def test_space_rows_route_to_the_kernel(system, spin):
    d = _space(system, spin)
    (r1, r2), (l1, l2) = system['vecs'][spin]
    ref1, ref2 = oracle.ground_rows(d)
    g1, g2 = d.ground_rows()
    assert _err(g1, ref1) < TOL and _err(g2, ref2) < TOL
    _close(d.right_sd(r1, r2), oracle.right_sd(d, r1, r2))
    _close(d.left_sd(l1, l2), oracle.left_sd(d, l1, l2))
    for s in (1.0, -1.0):
        (x1, x2), _ = system['vecs']['singlet' if s > 0 else 'triplet']
        y1, y2 = d.sd_rows(x1, x2, s)
        ref = oracle.right_sd(d, x1, x2, s)
        assert _err(y1, ref[0]) < TOL and _err(y2[1], ref[1][1]) < TOL
        assert (y2[0] is None) if s > 0 else _err(y2[0], ref[1][0]) < TOL
    ref = d.dot((l1, l2), oracle.right_sd(d, r1, r2))
    assert abs(triples_correction.expectation_sd(d, l1, l2, r1, r2) - ref) < TOL * abs(ref)
    # at a T1-dressed Hamiltonian and doubles other than the space's (the CCSDR(3) feedback term)
    t2 = 1.1 * system['t2']
    e = _space(dict(system, t2=t2), spin)
    got = triples_correction.expectation_sd(d, l1, l2, r1, r2, hd=e.hd, t2ab=t2)
    ref = e.dot((l1, l2), oracle.right_sd(e, r1, r2))
    assert abs(got - ref) < TOL * abs(ref)


def test_ranks_give_the_same_bits(orbitals, monkeypatch):
    """One occupied row per tile and one virtual row per ladder tile (CC2_MIN_TILES above both counts): 1, 2 and 3
    ranks, and one more than there are occupied orbitals, deal the tiles differently and give the same bits for the
    ground residual and both sides, both spins, with and without an output range."""
    monkeypatch.setattr(ccsd_kernel, 'CC2_MIN_TILES', 64)
    space = (orbitals['no'] - 1, orbitals['nv'] - 3)

    def rank(comm):
        out = []
        for spin in SPINS:
            d = _space(orbitals, spin)
            k = _kernel(d, comm)
            for sp in (None, space):
                if spin == 'singlet':
                    o1, o2, e = k.ground(space=sp)
                    out += [o1, o2, np.array([e])]
                (r1, r2), (l1, l2) = orbitals['vecs'][spin]
                for y1, y2 in (k.right(r1, r2, space=sp), k.left(l1, l2, space=sp)):
                    out += [y1] + y2
        return out
    # the last: one rank more than occupied orbitals, a rank that holds no occupied tile
    results = {size: run_simulated(rank, size) for size in (1, 2, 3, orbitals['no'] + 1)}
    serial = results[1][0]
    for per_rank in results.values():
        for got in per_rank:
            assert all(np.array_equal(a, b) for a, b in zip(got, serial))


@pytest.mark.parametrize('spin', SPINS)
def test_kept_and_reformed_intermediates_give_the_same_bits(system, spin, monkeypatch):
    """With no host memory free for kept intermediates every product forms them again: the same bits."""
    d = _space(system, spin)
    (r1, r2), (l1, l2) = system['vecs'][spin]
    k = _kernel(d)
    kept = [k.right(r1, r2), k.left(l1, l2)]
    assert k._room is not None and k._c
    monkeypatch.setattr(ccsd_kernel, 'host_budget_gb', lambda: 0.0)
    k = _kernel(d)
    for _ in range(2):
        again = [k.right(r1, r2), k.left(l1, l2)]
        for (a1, a2), (b1, b2) in zip(again, kept):
            assert np.array_equal(a1, b1) and all(np.array_equal(x, y) for x, y in zip(a2, b2))


@pytest.fixture(params=['gpu', 'stand_in'])
def device(request, monkeypatch):
    """The array module of a device kernel: CuPy on a GPU (skipped without it) or the strict stand-in."""
    if request.param == 'gpu':
        if cc3_device.cp is None:
            pytest.skip('CuPy is not importable')
        return cc3_device.cp
    monkeypatch.setattr(cc3_device, 'cp', _StandInModule)
    return _StandInModule



def _bar(device):
    """The device bar: TOL on the stand-in (numpy underneath), the class bar of the device code on a GPU (cuBLAS sums
    in another order than the host BLAS)."""
    return TOL if device is _StandInModule else EE_CC3_DEVICE_IMAGE_BAR


@pytest.mark.parametrize('spin', SPINS)
def test_device_kernel_equals_the_term_lists(system, spin, device):
    d = _space(system, spin)
    bar = _bar(device)
    k = CCSDKernel(d.hd, d.eps, d.no, d.s, d.t2ab, xp=device)
    no, nv = system['no'], system['nv']
    (r1, r2), (l1, l2) = system['vecs'][spin]
    for _ in range(2):
        for got, ref in ((k.right(r1, r2), oracle.right_sd(d, r1, r2)), (k.left(l1, l2), oracle.left_sd(d, l1, l2))):
            assert isinstance(got[0], np.ndarray) and all(isinstance(x, np.ndarray) for x in got[1])
            assert _err(got[0], ref[0]) < bar
            assert all(_err(x, y) < bar for x, y in zip(got[1], ref[1]))
    o1, o2, e = k.ground()
    ref1, ref2 = oracle.ground_rows(d)
    assert _err(o1, ref1) < bar and _err(o2, ref2) < bar and abs(e - oracle.energy(d)) < bar * abs(e)
    os_, vs = no - 1, nv - 3
    y1, y2 = k.right(r1, r2, space=(os_, vs))
    ref = oracle.right_sd(d, r1, r2)
    assert _err(y1, ref[0]) < bar
    assert all(_err(x, y[:vs, :vs, :os_, :os_]) < bar for x, y in zip(y2, ref[1]))
    other = -d.s
    (q1, q2), _ = system['vecs']['singlet' if other > 0 else 'triplet']
    got, ref = k.right(q1, q2, other), oracle.right_sd(d, q1, q2, other)
    assert _err(got[0], ref[0]) < bar and all(_err(x, y) < bar for x, y in zip(got[1], ref[1]))


def _close_device(got, ref, bar):
    return _err(got[0], ref[0]) < bar and all(_err(x, y) < bar for x, y in zip(got[1], ref[1]))


@pytest.mark.parametrize('spin', SPINS)
def test_space_places_its_kernel_on_the_device(system, spin, device, monkeypatch):
    """A device space puts its RI-CCSD kernel on the device while the modelled arrays fit, its rows and the
    expectation value as the term lists; with no device memory free the kernel runs on the host."""
    d = _space(system, spin)
    d.xp = device
    assert d.ccsd_kernel().xp is device
    (r1, r2), (l1, l2) = system['vecs'][spin]
    bar = _bar(device)
    assert _close_device(d.right_sd(r1, r2), oracle.right_sd(d, r1, r2), bar)
    assert _close_device(d.left_sd(l1, l2), oracle.left_sd(d, l1, l2), bar)
    ref = d.dot((l1, l2), oracle.right_sd(d, r1, r2))
    assert abs(triples_correction.expectation_sd(d, l1, l2, r1, r2) - ref) < bar * abs(ref)
    # the placement is decided once per amplitude set: forget it as a new amplitude set would
    d._sd, d._sd_xp = None, None
    monkeypatch.setattr(df_space, 'free_bytes', lambda xp: 0.0)
    assert d.ccsd_kernel().xp is np
