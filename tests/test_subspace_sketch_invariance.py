"""The grid subspace's points depend on the orbital spaces, not on the phases
the mean field returned: flipping orbital signs, rotating inside degenerate
levels, or changing the BLAS thread count picks the same sketch points and
keeps the same vectors (`subspace_points.sketch_pivots`, `orbital_draw`)."""
import numpy as np
import pytest
from pyscf import gto, scf
from threadpoolctl import threadpool_info, threadpool_limits

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.subspace_rpa_adjoint import freeze_subspace

ISDF = Numerics(isdf={'level': 'G2', 'fit': 'rows',
                      'subspace': {'ratio': 20.0, 'prune_tol': 1e-8}}).isdf


def _ring(element, r, z, start):
    return '; '.join(f'{element} {r * np.cos(t):.15f} {r * np.sin(t):.15f} {z}'
                     for t in start + 2 * np.pi / 3 * np.arange(3))

MOLECULES = {
    'water': 'O 0 0 0.1; H 0 0.76 -0.5; H 0 -0.76 -0.45',
    'bf3_d3h': 'B 0 0 0; ' + _ring('F', 1.31, 0.0, 0.0),
}

@pytest.fixture(scope='module', params=sorted(MOLECULES))
def reference(request):
    mol = gto.M(atom=MOLECULES[request.param], basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    return mol, mf.mo_coeff, mf.mo_energy, mol.nelectron // 2

def _same(a, b):
    assert np.array_equal(a.sel, b.sel)
    assert np.array_equal(a.keep, b.keep)
    assert a.dim == b.dim

def test_orbital_signs_and_degenerate_rotations_pick_the_same_points(reference):
    mol, C, e, nocc = reference
    rng = np.random.default_rng(3)
    D = C.copy()
    D[:, [1, nocc + 2]] *= -1
    rotated = 0
    i = 0
    while i < len(e) - 1:
        if abs(e[i + 1] - e[i]) < 1e-7 and (i + 1 < nocc or i >= nocc):
            t = rng.uniform(0, 2 * np.pi)
            D[:, [i, i + 1]] = D[:, [i, i + 1]] @ np.array([[np.cos(t), -np.sin(t)],
                                                          [np.sin(t), np.cos(t)]])
            rotated += 1
            i += 2
        else:
            i += 1
    if mol.natm == 4:
        assert rotated > 0          # the D3h molecule has degenerate levels to rotate
    _same(freeze_subspace(mol, C, e, nocc, ISDF), freeze_subspace(mol, D, e, nocc, ISDF))

def test_thread_count_picks_the_same_points(reference):
    # never above the count the process started with: OpenBLAS raised from one
    # thread to eight inside a process crashed in the pivoted QR (GitHub's runner)
    most = max([p['num_threads'] for p in threadpool_info()] + [1])
    if most == 1:
        pytest.skip('compares thread counts: needs a process started with two or more')
    mol, C, e, nocc = reference
    found = []
    for threads in sorted({t for t in (1, 2, 8) if t <= most} | {most}):
        with threadpool_limits(limits=threads):
            found.append(freeze_subspace(mol, C, e, nocc, ISDF))
    for other in found[1:]:
        _same(found[0], other)

def test_points_stop_at_the_sketch_rank():
    # water cc-pVDZ: 5 x 19 pairs bound the sketch's rank below the 96 points
    # ratio 20 asks for; the points stop at the rank instead of naming noise
    mol = gto.M(atom=MOLECULES['water'], basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    fr = freeze_subspace(mol, mf.mo_coeff, mf.mo_energy, 5, ISDF)
    assert len(fr.sel) <= 5 * 19 < 96


def test_equal_rows_are_told_apart_by_their_weights():
    # two grid points with the same orbital values (as a mirror maps one onto
    # the other): the sketch names the one of larger tie weight, not the one
    # rounding favours
    from src.Base.factorization.subspace_points import sketch_pivots
    from src.Base.numerics.constants import ST_SUBSPACE_SKETCH_SEED, ST_SUBSPACE_SKETCH_TIE_SPREAD
    rng = np.random.default_rng(11)
    xo, xv = rng.standard_normal((40, 3)), rng.standard_normal((40, 6))
    eo, ev = np.array([-1.0, -0.8, -0.5]), np.linspace(0.1, 1.5, 6)
    # q's tie weight is the larger, so the weights name q where an exact tie
    # alone would go to the first index, p
    p, q = 4, 22
    xo[p] *= 10.0                   # the largest rows: the first pivot is one of the pair
    xo[q], xv[q] = xo[p], xv[p]
    tie = 1.0 + ST_SUBSPACE_SKETCH_TIE_SPREAD * np.random.default_rng(ST_SUBSPACE_SKETCH_SEED).random(40)
    sel = sketch_pivots(xo, xv, eo, ev, 18)
    assert tie[q] > tie[p]
    assert q in sel and p not in sel
