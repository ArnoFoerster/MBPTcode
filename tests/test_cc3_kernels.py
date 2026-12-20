"""The fast CC3 triples kernels equal the generated spin-block term lists (the reference passes of
tests/cc3_reference_triples, on occupied batches and on single triples): the spin-adapted singlet and triplet kernels
on unique occupied triples (the triplet pass's T3 term in spin blocks on single occupied triples), on the Jacobian
images (CCSD-form rows, T3 term through its rank-one intermediates, three Taylor orders of the fold) and on the CC3
ground-state residual images; with one and with several blocks of occupied integral slices, and the spin-block T3 term
with an integral cache that keeps one array only; and the triples-correction moments and T3 doubles image
(spin-adapted for both spins); the T3 term's intermediates kept by a T3 cache with no room for T3."""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.numerics.constants import EE_CC3_ORACLE_GATE_TOL
from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.cc3 import triples as cc3_triples_batched
from src.SingleReference.CC.dfbase import hamiltonian as df_cc_evaluator
from src.SingleReference.CC.cc3 import corrections as triples_correction
from src.SingleReference.CC.cc3.triples import TriplesCorrection
from src.SingleReference.CC.dfbase.hamiltonian import differentiated
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.model import CC3
from src.SingleReference.CC.ccsd.model import CCSD
from src.SingleReference.CC.cc3.space import EESpace
from tests.cc3_reference_triples import ReferenceCorrection, ReferencePass, SpinBlockPass

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.run()
    c, no = mf.mo_coeff, mol.nelectron // 2
    b = np.einsum('Qmn,mp,nq->Qpq', lib.unpack_tril(mf.with_df._cderi), c, c, optimize=True)
    return dict(h1=c.T @ mf.get_hcore() @ c, b=b, no=no, eps=mf.mo_energy)


def _images(d, x, reference, monkeypatch):
    """(S x, [F_n x], ground-state residual images) on the production kernels or, with reference a pass class of
    tests/cc3_reference_triples, on it."""
    if reference is not None:
        monkeypatch.setattr(d, 'TRIPLES_PASS', reference)
    d.set_amplitudes(d.t1, d.t2ab, True, 'ccsd')
    # the second product reuses the cached T3 and, on the fast path, the T3 term's rank-one intermediates
    CC3(d).images(x, 0.4)
    sx, fx = CC3(d).images(x, 0.4)[:2]
    res = d.triples_pass(t3=(d.hd, d.t2_operand(), [('B1', d.hd, 'res'), ('B2', d.hd, 'res')]))['res']
    monkeypatch.undo()
    return sx, fx, res


@pytest.mark.parametrize('spin, occ_block, evict', [('singlet', None, False), ('singlet', 2, False),
                                                    ('triplet', None, False), ('triplet', 2, False),
                                                    ('triplet', 2, True)])
def test_fast_kernels_equal_generated_terms(system, spin, occ_block, evict, monkeypatch):
    numerics = (Numerics() if occ_block is None else
                Numerics().derive('triples batches of 2', cc3={'occ_block': occ_block}))
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin, numerics=numerics)
    CCSD(d).ground(triples=True)
    x = np.random.default_rng(1).standard_normal(d.packed_diagonal().size)
    if evict:  # a zero budget: every new integral array evicts the previous one (undone before the reference path)
        monkeypatch.setattr(df_cc_evaluator.HeldIntegrals.__init__, '__defaults__', (None, 0.0))
    fast, ref = _images(d, x, None, monkeypatch), _images(d, x, ReferencePass, monkeypatch)
    assert np.max(np.abs(fast[0] - ref[0])) < EE_CC3_ORACLE_GATE_TOL
    assert len(fast[1]) == len(ref[1])
    for a, b in zip(fast[1], ref[1]):
        assert np.max(np.abs(a - b)) < EE_CC3_ORACLE_GATE_TOL
    for key in ('aa', 'aaaa', 'abab'):
        assert np.max(np.abs(fast[2][key] - ref[2][key])) < EE_CC3_ORACLE_GATE_TOL


@pytest.mark.parametrize('spin, occ_block', [('singlet', None), ('singlet', 2), ('triplet', None), ('triplet', 2)])
def test_fast_correction_equals_generated_terms(system, spin, occ_block, monkeypatch):
    """The triples-correction moments and T3 doubles image on single occupied triples = the batched term lists."""
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    CCSD(d).ground(triples=True)
    rng = np.random.default_rng(3)
    r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
    r2 = d.unpack(d.pack(r1, [rng.standard_normal(d.d2.shape)] * 2))[1]
    l2 = d.unpack(d.pack(l1, [rng.standard_normal(d.d2.shape)] * 2))[1]
    hr = differentiated(d.h1, d.b, d.t1, r1, d.s)
    t2 = d.t2_operand()

    def run(kernel=TriplesCorrection):
        return kernel(d.no, d.nv, d.eps, block=occ_block).run(
            [(d.hd, d.right_vectors(None, r2)), (hr, t2)], (d.hd, d.left_vectors(l1, l2)), 0.35, (d.hd, t2, hr), singlet=d.s > 0)
    fast = run()
    ref = run(ReferenceCorrection)
    assert np.max(np.abs(fast[0] - ref[0])) < EE_CC3_ORACLE_GATE_TOL
    for key in ('aaaa', 'abab'):
        assert np.max(np.abs(fast[1][key] - ref[1][key])) < EE_CC3_ORACLE_GATE_TOL


@pytest.mark.parametrize('spin, key', [('singlet', ('singlet', 'X')), ('triplet', ('triplet', 'X'))])
def test_t3_term_intermediates_kept_without_cache_room(system, spin, key, monkeypatch):
    """With a zero T3 cache budget no T3 batch is kept, the T3 term's intermediates still are, and the images equal
    the batched term lists."""
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    CCSD(d).ground(triples=True)
    x = np.random.default_rng(1).standard_normal(d.packed_diagonal().size)
    # a zero budget, the other defaults (host budget, array module) as they are
    defaults = cc3_triples_batched.T3Cache.__init__.__defaults__
    monkeypatch.setattr(cc3_triples_batched.T3Cache.__init__, '__defaults__', (0.0,) + defaults[1:])
    fast = _images(d, x, None, monkeypatch)  # undoes the budget patch at its end; d.t3_cache stays
    assert set(d.t3_cache.store) == {key}
    ref = _images(d, x, ReferencePass, monkeypatch)
    assert np.max(np.abs(fast[0] - ref[0])) < EE_CC3_ORACLE_GATE_TOL
    for a, b in zip(fast[1], ref[1]):
        assert np.max(np.abs(a - b)) < EE_CC3_ORACLE_GATE_TOL


def test_spin_block_route_equals_generated_terms(system, monkeypatch):
    """The spin-block kernel on single occupied triples (the route of passes outside the spin-adapted ones), forced
    on a triplet pass, equals the batched term lists."""
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'triplet',
                numerics=Numerics().derive('triples batches of 2', cc3={'occ_block': 2}))
    CCSD(d).ground(triples=True)
    x = np.random.default_rng(1).standard_normal(d.packed_diagonal().size)
    fast = _images(d, x, SpinBlockPass, monkeypatch)
    ref = _images(d, x, ReferencePass, monkeypatch)
    assert np.max(np.abs(fast[0] - ref[0])) < EE_CC3_ORACLE_GATE_TOL
    for a, b in zip(fast[1], ref[1]):
        assert np.max(np.abs(a - b)) < EE_CC3_ORACLE_GATE_TOL


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_threaded_element_wise_work_keeps_the_bits(system, spin, monkeypatch):
    """The element-wise triples work on arrays of any size (the threaded form) gives the same bits on three threads
    as on one (images, triples-correction moments and T3 image)."""
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    CCSD(d).ground(triples=True)
    x = np.random.default_rng(1).standard_normal(d.packed_diagonal().size)
    rng = np.random.default_rng(3)
    r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
    r2 = d.unpack(d.pack(r1, [rng.standard_normal(d.d2.shape)] * 2))[1]
    l2 = d.unpack(d.pack(l1, [rng.standard_normal(d.d2.shape)] * 2))[1]
    hr = differentiated(d.h1, d.b, d.t1, r1, d.s)
    t2 = d.t2_operand()

    def run(threads):
        monkeypatch.setattr(df_cc_evaluator, 'budget', lambda: threads)
        monkeypatch.setattr(df_cc_evaluator, 'DF_CC_THREADED_ELEMENTS', 1)
        monkeypatch.setattr(cc3_triples_batched, 'DF_CC_THREADED_ELEMENTS', 1)
        d.t3_cache = cc3_triples_batched.T3Cache()
        images = _images(d, x, None, monkeypatch)
        monkeypatch.setattr(df_cc_evaluator, 'budget', lambda: threads)
        monkeypatch.setattr(df_cc_evaluator, 'DF_CC_THREADED_ELEMENTS', 1)
        monkeypatch.setattr(cc3_triples_batched, 'DF_CC_THREADED_ELEMENTS', 1)
        moments, d2 = TriplesCorrection(d.no, d.nv, d.eps).run(
            [(d.hd, d.right_vectors(None, r2)), (hr, t2)], (d.hd, d.left_vectors(l1, l2)), 0.35, (d.hd, t2, hr), singlet=d.s > 0)
        return images, moments, d2
    one, three = run(1), run(3)
    assert np.array_equal(one[0][0], three[0][0])
    assert all(np.array_equal(a, b) for a, b in zip(one[0][1], three[0][1]))
    assert all(np.array_equal(one[0][2][key], three[0][2][key]) for key in ('aa', 'aaaa', 'abab'))
    assert np.array_equal(one[1], three[1])
    assert all(np.array_equal(one[2][key], three[2][key]) for key in ('aaaa', 'abab'))


@pytest.mark.parametrize('occ_block', [None, 2])
def test_paired_correction_equals_two_runs(system, occ_block):
    """A singlet and a triplet state in one pass (TriplesCorrection.run_pair: shared slices and ground-state V) give
    the same bits as two run calls."""
    ds = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet')
    CCSD(ds).ground(triples=True)
    dt = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'triplet')
    dt.set_amplitudes(ds.t1, ds.t2ab, True, 'ccsd')
    rng = np.random.default_rng(7)
    args, t2 = {}, ds.t2_operand()
    for d in (ds, dt):
        r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
        r2 = d.unpack(d.pack(r1, [rng.standard_normal(d.d2.shape)] * 2))[1]
        l2 = d.unpack(d.pack(l1, [rng.standard_normal(d.d2.shape)] * 2))[1]
        hr = differentiated(d.h1, d.b, d.t1, r1, d.s)
        # one H^ object for both states, as the driver passes it
        args[d.spin] = ([(ds.hd, d.right_vectors(None, r2)), (hr, t2)], (ds.hd, d.left_vectors(l1, l2)), 0.33 + 0.01 * d.s,
                        (ds.hd, t2, hr))
    tc = TriplesCorrection(ds.no, ds.nv, ds.eps, block=occ_block)
    paired = tc.run_pair(args['singlet'], args['triplet'])
    for got, spin in zip(paired, ('singlet', 'triplet')):
        ref = tc.run(*args[spin], singlet=spin == 'singlet')
        assert np.array_equal(got[0], ref[0])
        assert all(np.array_equal(got[1][k], ref[1][k]) for k in ('aaaa', 'abab'))


@pytest.mark.parametrize('relax', [0, 1])
def test_paired_driver_correction_equals_single(system, relax):
    """cc3.corrections.paired (one pass for a singlet and a triplet CC2 state at CC2 + T3[CC2]) gives the same
    bits as triples_correction.correct on each."""
    from src.SingleReference.CC.drivers.ee import shared_ground
    h1, b = system['h1'], system['b']
    d = {spin: EESpace(h1, b, system['eps'], system['no'], spin) for spin in ('singlet', 'triplet')}
    shared_ground(d, 'cc2')
    roots = {spin: CC2(x).roots(1)[0] for spin, x in d.items()}
    for x in d.values():
        x.triples = True
    single = {spin: triples_correction.correct(d[spin], roots[spin], relax) for spin in d}
    paired = triples_correction.paired(d['singlet'], roots['singlet'], d['triplet'], roots['triplet'], relax)
    for got, spin in zip(paired, ('singlet', 'triplet')):
        assert got == single[spin]


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_expectation_sd_split_over_ranks(system, spin):
    """<L|A_SD,SD|R> with its terms dealt over 1, 2 and 3 (simulated) ranks (the singlet without its same-spin
    doubles rows) = the dot with the full CCSD-form rows to round-off, the same bits at every rank count."""
    from src.Base.utils.parallel.simulated_comm import run_simulated
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    CC2(d).ground()
    rng = np.random.default_rng(5)
    r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
    r2, l2 = CC2(d).doubles(r1, 0.3), CC2(d).left(l1, 0.3)[1]
    ref = d.dot((l1, l2), d.right_sd(r1, r2))
    got = {size: run_simulated(lambda comm: triples_correction.expectation_sd(d, l1, l2, r1, r2), size) for size in (1, 2, 3)}
    assert abs(got[1][0] - ref) < 1e-12 * max(1.0, abs(ref))
    assert all(x == got[1][0] for per_rank in got.values() for x in per_rank)


@pytest.mark.parametrize('s', [1.0, -1.0])
def test_derivative_on_the_dressed_factors_keeps_the_bits(system, s):
    """differentiated on the dressed factors of H^ (bh=, as the triples correction calls it) = its own factors, to
    the bit: Fock blocks, every factor pair and the rank-one factors; s dB is made once (dB itself for s = +1)."""
    from src.SingleReference.CC.dfbase.hamiltonian import dressed
    h1, b, no = system['h1'], system['b'], system['no']
    rng = np.random.default_rng(7)
    nv = len(system['eps']) - no
    t1, r1 = 0.05 * rng.standard_normal((nv, no)), rng.standard_normal((nv, no))
    own = differentiated(h1, b, t1, r1, s)
    hd = dressed(h1, b, t1)
    shared = differentiated(h1, b, t1, r1, s, bh=hd.pairs['abab'][0][0])
    assert all(np.array_equal(own.f[k], shared.f[k]) for k in own.f)
    for spin in own.pairs:
        for (a, b2), (c, e) in zip(own.pairs[spin], shared.pairs[spin]):
            assert np.array_equal(a, c) and np.array_equal(b2, e)
    assert all(np.array_equal(own.rank_one[k], shared.rank_one[k]) for k in ('vv', 'oo', 'ov'))
    sdb = [x for pair in shared.pairs['abab'] + shared.pairs['bbbb'] for x in pair if x is not hd.pairs['abab'][0][0]]
    assert len({id(x) for x in sdb}) == (1 if s > 0 else 2)


@pytest.mark.parametrize('paired', [False, True])
def test_lean_cc2_roots_keep_the_bits(system, paired):
    """CC2 roots without r2 (CC2.roots(doubles=False), as excitation_energies keeps them for CC2 + T(CC2)) get their
    r2 made again at the CC2 amplitudes: the corrected results are those of the full roots to the bit, one state at
    a time and paired (the triplet then on the singlet's T2 spin blocks)."""
    from src.SingleReference.CC.drivers.ee import shared_ground
    h1, b = system['h1'], system['b']
    d = {spin: EESpace(h1, b, system['eps'], system['no'], spin) for spin in ('singlet', 'triplet')}
    shared_ground(d, 'cc2')
    full = {spin: CC2(x).roots(1)[0] for spin, x in d.items()}
    lean = {spin: {k: v for k, v in r.items() if k != 'r2'} for spin, r in full.items()}
    assert set(CC2(d['singlet']).roots(1, doubles=False)[0]) == {'omega', 'r1', 'l1', 'l2'}
    for x in d.values():
        x.triples = True
    if paired:
        ref = triples_correction.paired(d['singlet'], full['singlet'], d['triplet'], full['triplet'])
        got = triples_correction.paired(d['singlet'], lean['singlet'], d['triplet'], lean['triplet'])
    else:
        ref = [triples_correction.correct(d[spin], full[spin]) for spin in d]
        got = [triples_correction.correct(d[spin], lean[spin]) for spin in d]
    assert list(got) == list(ref)
    CCSD(d['singlet']).ground(triples=True)
    with pytest.raises(ValueError, match='CC2 root'):
        triples_correction.correct(d['singlet'], lean['singlet'])


def test_released_right_doubles_keep_the_bits(system):
    """run_pair and run with release=True (the kernels' setups hold their own layouts, the right lists' doubles are
    dropped) give the bits of release=False, and leave the right lists as (H', None)."""
    ds = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'singlet')
    CCSD(ds).ground(triples=True)
    dt = EESpace(system['h1'], system['b'], system['eps'], system['no'], 'triplet')
    dt.set_amplitudes(ds.t1, ds.t2ab, True, 'ccsd')
    rng = np.random.default_rng(11)
    t2, parts = ds.t2_operand(), {}
    for d in (ds, dt):
        r1, l1 = rng.standard_normal(d.d1.shape), rng.standard_normal(d.d1.shape)
        r2 = d.unpack(d.pack(r1, [rng.standard_normal(d.d2.shape)] * 2))[1]
        l2 = d.unpack(d.pack(l1, [rng.standard_normal(d.d2.shape)] * 2))[1]
        parts[d.spin] = (d, r2, (ds.hd, d.left_vectors(l1, l2)), 0.33 + 0.01 * d.s,
                         (ds.hd, t2, differentiated(d.h1, d.b, d.t1, r1, d.s)))

    def args(spin):
        d, r2, left, w, ground = parts[spin]
        return ([(ds.hd, d.right_vectors(None, r2)), (ground[2], t2)], left, w, ground)
    tc = TriplesCorrection(ds.no, ds.nv, ds.eps, block=2)
    ref = tc.run_pair(args('singlet'), args('triplet'))
    a, b = args('singlet'), args('triplet')
    got = tc.run_pair(a, b, release=True)
    single = args('triplet')
    one = tc.run(*single, singlet=False, release=True)
    for x, y in zip(got + (one,), ref + (ref[1],)):
        assert np.array_equal(x[0], y[0]) and all(np.array_equal(x[1][k], y[1][k]) for k in ('aaaa', 'abab'))
    assert all(vec is None for right in (a[0], b[0], single[0]) for _, vec in right)
