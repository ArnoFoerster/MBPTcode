"""The spin-adapted RI-CC2 kernel (cc2/kernel.py) against the pdaggerq term lists of dfbase.space, singlets and triplets
on H2O/6-31G (weigend fit) at a nonzero T1 and a pair-symmetric T2:

1. T2 = -(ai|bj)^ / D2, the singles residual and the energy;
2. A_11 on the right and on the left;
3. the folded images A_12 (w - D2)^-p A_21 and their left transposes at several (w, p), and the exact doubles;
4. the same bits on 1, 2 and 3 (simulated) ranks, with one occupied row per tile;
5. T2 and M_s made per tile (no stored t2ab) equal the kernel holding T2 whole;
6. pair_overlap (the doubles part of <L|R> per tile) equals the whole-array dot, the same bits on 1 and 2 ranks.
"""
import numpy as np
import pytest
from pyscf import gto, lib, scf

from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.CC.cc2 import kernel as cc2_fold
from src.SingleReference.CC.cc2.kernel import CC2Fold
from src.SingleReference.CC.dfbase.hamiltonian import dressed
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.space import EESpace
from src.SingleReference.CC.ccsd.model import TERMS

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
SPINS = ['singlet', 'triplet']
# the kernel and the term lists add the same products in other orders
TOL = 1e-12
DENS = [(0.31, 1), (0.27, 1), (0.4, 2), (0.35, 3)]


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
    rng = np.random.default_rng(3)
    t1 = 0.05 * rng.standard_normal((nv, no))
    t2 = 0.05 * rng.standard_normal((nv, nv, no, no))
    t2 = t2 + t2.transpose(1, 0, 3, 2)
    return dict(h1=h1, b=b, no=no, nv=nv, eps=mf.mo_energy, t1=t1, t2=t2,
                x=rng.standard_normal((nv, no)), y=rng.standard_normal((nv, no)))


def _driver(system, spin):
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    d.set_amplitudes(system['t1'], system['t2'], False, 'given')
    return d, CC2Fold(d.hd, system['eps'], system['no'], d.s, system['t2'])


def _a11(d, x):
    return d.evaluate(TERMS['R'][(1, 1, 'aa')], d.hd, dict(d.t2, **d.right_vectors(x)))


def _a12(d, r2):
    return d.evaluate(TERMS['R'][(1, 2, 'aa')], d.hd, dict(d.t2, **d.right_vectors(None, r2)))


def _err(a, b):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(1.0, np.max(np.abs(np.asarray(b))))


def test_ground_state_pieces_equal_the_term_lists(system):
    d, k = _driver(system, 'singlet')
    o, v = slice(0, d.no), slice(d.no, d.no + d.nv)
    ref_t2 = -d.hd.integral('abab', [v, v, o, o]) / d.d2
    assert _err(k.t2(), ref_t2) < TOL
    omega1, e = k.ground()
    assert _err(omega1, d.evaluate(TERMS['GS'][(1, 'aa')], d.hd, d.t2)) < TOL
    assert abs(e - d.evaluate(TERMS['E'], d.hd, d.t2)) < TOL


@pytest.mark.parametrize('spin', SPINS)
def test_singles_block_equals_the_term_lists(system, spin):
    d, k = _driver(system, spin)
    x = system['x']
    assert _err(k.a11(x), _a11(d, x)) < TOL
    v = dict(d.t2, **d.left_vectors(x))
    assert _err(k.a11_left(x), d.evaluate(TERMS['L'][(1, 1, 'aa')], d.hd, v)) < TOL


@pytest.mark.parametrize('spin', SPINS)
def test_folded_images_and_doubles_equal_the_term_lists(system, spin):
    d, k = _driver(system, spin)
    x = system['x']
    a11, fold = k.images(x, DENS, 'right')
    assert _err(a11, _a11(d, x)) < TOL
    rows = d.rows('CC2R21', ['aaaa', 'abab'], d.hd, d.right_vectors(x))
    for (w, p), f in zip(DENS, fold):
        assert _err(f, _a12(d, [y / (w - d.d2) ** p for y in rows])) < TOL
    lv = dict(d.t2, **d.left_vectors(x))
    lrows = d.rows('L', [(1, 2, 'aaaa'), (1, 2, 'abab')], d.hd, lv)
    a11l, foldl = k.images(x, DENS, 'left')
    assert _err(a11l, d.evaluate(TERMS['L'][(1, 1, 'aa')], d.hd, lv)) < TOL
    for (w, p), f in zip(DENS, foldl):
        ref = d.evaluate(TERMS['CC2L21']['aa'], d.hd, d.left_vectors(None, [y / (w - d.d2) ** p for y in lrows]))
        assert _err(f, ref) < TOL
    w = DENS[0][0]
    for got, ref in zip(k.doubles(x, w, 'right'), rows):
        assert _err(got, ref / (w - d.d2)) < TOL
    for got, ref in zip(k.doubles(x, w, 'left'), lrows):
        assert _err(got, ref / (w - d.d2)) < TOL


def test_ranks_give_the_same_bits(system, monkeypatch):
    """One occupied row per tile (CC2_MIN_TILES above the occupied count): 1, 2 and 3 ranks deal the tiles
    differently and give the same bits for the ground residual and the folded images, both sides and spins."""
    monkeypatch.setattr(cc2_fold, 'CC2_MIN_TILES', 64)

    def rank(comm):
        out = []
        for spin in SPINS:
            d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
            d.set_amplitudes(system['t1'], system['t2'], False, 'given')
            k = CC2Fold(d.hd, system['eps'], system['no'], d.s, system['t2'])
            out.append(k.ground()[0])
            for side in ('right', 'left'):
                a, f = k.images(system['x'], DENS, side)
                out += [a] + f
        return out
    results = {size: run_simulated(rank, size) for size in (1, 2, 3)}
    serial = results[1][0]
    for per_rank in results.values():
        for got in per_rank:
            assert all(np.array_equal(a, b) for a, b in zip(got, serial))


def test_threads_give_the_same_bits(system, monkeypatch):
    """The tile's element-wise work split over 1 and 3 threads (every array above the threshold) gives the same bits
    for the folded images, both sides and spins."""
    from src.SingleReference.CC.dfbase import hamiltonian as df_cc_evaluator
    monkeypatch.setattr(df_cc_evaluator, 'DF_CC_THREADED_ELEMENTS', 1)
    out = {}
    for n in (1, 3):
        monkeypatch.setattr(df_cc_evaluator, 'budget', lambda n=n: n)
        out[n] = []
        for spin in SPINS:
            _, k = _driver(system, spin)
            for side in ('right', 'left'):
                out[n] += k.images(system['x'], DENS, side)[1]
    assert all(np.array_equal(a, b) for a, b in zip(out[1], out[3]))


@pytest.mark.parametrize('spin', SPINS)
def test_right_roots_alone_and_one_state_at_a_time_fno_space(system, spin):
    """The memory-lean paths of excitation_energies with frozen natural virtuals: the reference energy without the
    T2 terms has the bits of the energy terms at T2 = 0; CC2.roots(left=False) gives CC2.roots's omega and r1 (two
    solves: to round-off) and no doubles, CC2.doubles(r1, w) the bits of CC2.roots's r2; fno_space over a generator
    that makes each state's doubles in turn has the bits of fno_space over the stored roots."""
    from src.Base.numerics.numerics import Numerics
    from src.SingleReference.CC.drivers.ee import fno_space
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    zero = d.t2_blocks(np.zeros((d.nv, d.nv, d.no, d.no)))
    assert d.e_ref == float(d.evaluate(TERMS['E'], d.bare, zero))
    CC2(d).ground()
    both, right = CC2(d).roots(2), CC2(d).roots(2, left=False)
    assert len(both) == len(right) == 2
    for x, y in zip(both, right):
        assert set(y) == {'omega', 'r1'}
        assert abs(x['omega'] - y['omega']) < TOL and _err(y['r1'], x['r1']) < TOL
        assert all(np.array_equal(p, q) for p, q in zip(x['r2'], CC2(d).doubles(x['r1'], x['omega'])))
    cut = Numerics(cc3={'fno_fraction': 0.5}).cc3
    stored = fno_space(system['b'], system['eps'], system['no'], both, cut)
    made = fno_space(system['b'], system['eps'], system['no'],
                     (dict(r1=x['r1'], r2=CC2(d).doubles(x['r1'], x['omega'])) for x in both), cut)
    assert all(np.array_equal(p, q) for p, q in zip(stored[:3], made[:3])) and stored[3] == made[3]


@pytest.mark.parametrize('spin', SPINS)
def test_tiles_equal_the_stored_doubles(system, spin, monkeypatch):
    """With no stored t2ab, T2 = -(ai|bj)^ / D2 and M_s made per tile (two occupied rows per tile) give the ground
    residual and energy, A_11 on both sides and the folded images of the kernel holding that T2 whole."""
    monkeypatch.setattr(cc2_fold, 'CC2_MIN_TILES', 3)
    d = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
    d.set_amplitudes(system['t1'], system['t2'], False, 'given')
    k0 = CC2Fold(d.hd, system['eps'], system['no'], d.s)
    t2 = k0.t2()
    whole, tiled = CC2Fold(d.hd, system['eps'], system['no'], d.s, t2), CC2Fold(d.hd, system['eps'], system['no'], d.s)
    tile = np.concatenate([tiled.t2_tile(a, b) for a, b in tiled.tiles])
    assert _err(tile, t2.transpose(2, 0, 3, 1)) < TOL
    for a, b in zip(whole.ground(), tiled.ground()):
        assert _err(b, a) < TOL
    x = system['x']
    assert _err(tiled.a11(x), whole.a11(x)) < TOL
    assert _err(tiled.a11_left(x), whole.a11_left(x)) < TOL
    for side in ('right', 'left'):
        (a, fa), (b, fb) = whole.images(x, DENS, side), tiled.images(x, DENS, side)
        assert _err(b, a) < TOL and all(_err(q, p) < TOL for p, q in zip(fa, fb))


@pytest.mark.parametrize('spin', SPINS)
def test_pair_overlap_is_the_whole_doubles_dot(system, spin, monkeypatch):
    """pair_overlap (the doubles' <l2|r2> made per tile, one occupied row per tile) equals the determinant-metric dot
    of the whole doubles to round-off, and gives the same bits on 1 and 2 (simulated) ranks."""
    monkeypatch.setattr(cc2_fold, 'CC2_MIN_TILES', 64)
    d, k = _driver(system, spin)
    x, y, wl, wr = system['x'], system['y'], 0.31, 0.27
    l2, r2 = k.doubles(y, wl, 'left'), k.doubles(x, wr, 'right')
    whole = d.dot((None, l2), (None, r2))
    assert abs(k.pair_overlap(y, wl, x, wr) - whole) < TOL * max(1.0, abs(whole))

    def rank(comm):
        dd = EESpace(system['h1'], system['b'], system['eps'], system['no'], spin)
        dd.set_amplitudes(system['t1'], system['t2'], False, 'given')
        return CC2Fold(dd.hd, system['eps'], system['no'], dd.s, system['t2']).pair_overlap(y, wl, x, wr)
    one, two = run_simulated(rank, 1), run_simulated(rank, 2)
    assert one[0] == two[0] == two[1]
