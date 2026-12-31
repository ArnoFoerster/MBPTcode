"""A level without a quasiparticle keeps its strongest root whichever scan
window finds it.

`find_qp_root` widens its window while it holds no root of Z above 1/2. Every
window has the same number of points, so the widest has the coarsest grid: two
roots with a pole of Sigma between them, both in one of its cells, show as one
sign change, and one of them is lost. The roots of the narrower windows
therefore stay in the choice.

Three kinds of level: equations made from chosen roots and weights,
G(w) = sum_i Z_i/(w - r_i) with sum_i Z_i = 1 and f = 1/G, whose answer is known
(the bare level is sum_i Z_i r_i, and f rises between its poles, the zeros of
G); a virtual level of water; and one level of aluminium at two equivalent
k-points, whose stored self-energies differ in the last digits.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerics.constants import (HARTREE_TO_EV, QP_GRAPHICAL_N_OMEGA,
                                         QP_SCAN_SPLIT_DEPTH, QP_WINDOW_Z_MIN)
from src.Base.utils.grids.analytic_continuation import PadeFit
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.Solvers.qp_equation import (SampledEquation, _qp_search_windows,
                                     _weighed_roots, find_qp_root)

#: [(root, Z)] in Ha, the strongest last. LOST: the root of 0.42 and one of
#: 0.05 lie 4 mHa apart in one cell of the widest window (27 mHa), in two cells
#: of the narrowest (7 mHa). STOPPED: the walk outward through the
#: narrowest window ends at the roots of 0.29 and 0.25, which leave less than
#: 1/2 for the rest, before it reaches the root of 0.33; the widest window
#: misses that one, beside the root of 0.25.
LOST = [(-0.30, 0.33), (0.1881, 0.05), (0.60, 0.20), (0.1841, 0.42)]
STOPPED = [(-0.0372, 0.1313), (0.0326, 0.2890), (0.0716, 0.2464),
           (0.0849, 0.3333)]


#: A quasiparticle in the second window beside a pair only the narrowest shows.
BESIDE = [(-0.55, 0.30), (0.2065, 0.04), (0.2105, 0.02), (1.20, 0.09),
          (1.10, 0.55)]


def equation(roots, calls=None, **kw):
    """(source, bare level) of the equation with these roots and weights."""
    r, z = np.array(roots, float).T
    assert abs(z.sum() - 1.0) < 1e-12
    calls = [] if calls is None else calls

    def f(w):
        calls.append(w)
        with np.errstate(divide='ignore'):
            return float(1.0 / (z / (w - r)).sum())

    def fp(w):
        near = np.abs(w - r) < 1e-13
        if near.any():
            return float(1.0 / z[near][0])
        return float((z / (w - r) ** 2).sum() / (z / (w - r)).sum() ** 2)
    return SampledEquation(f, fp, tol=1e-12, **kw), float(z @ r)


def test_the_widest_grid_alone_loses_the_strongest_root():
    """The premise: scanned by itself the widest window does not hold it."""
    for roots in (LOST, STOPPED):
        _, a = equation(roots)
        windows = _qp_search_windows(a)
        assert len(windows) == 3
        for window, seen in ((windows[0], True), (windows[-1], False)):
            source, _ = equation(roots, windows=[window])
            got = find_qp_root(source, a)
            assert any(abs(w - roots[-1][0]) < 1e-9
                       for w, _ in got.found) == seen


@pytest.mark.parametrize('positive', [False, True],
                         ids=['every bracket', 'sum rule'])
@pytest.mark.parametrize('roots', [LOST, STOPPED], ids=['lost', 'stopped'])
def test_the_strongest_root_of_all_windows_is_kept(roots, positive):
    source, a = equation(roots, positive_weight=positive)
    got = find_qp_root(source, a)
    assert abs(got.w - roots[-1][0]) < 1e-9
    assert abs(got.z - roots[-1][1]) < 1e-6
    assert not got.quasiparticle


@pytest.mark.parametrize('roots', [LOST, STOPPED], ids=['lost', 'stopped'])
def test_a_root_met_in_several_windows_counts_once(roots):
    """All roots of all windows, each once, in increasing order."""
    source, a = equation(roots)
    got = find_qp_root(source, a)
    w, z = np.array(got.found).T
    assert np.abs(w - np.sort(np.array(roots)[:, 0])).max() < 1e-9
    assert abs(z.sum() - 1.0) < 1e-6


def test_a_narrow_walk_is_taken_up_where_it_stopped():
    """The sum rule ends the walk through the narrowest window before the
    strongest root: alone it finds the two roots nearest the bare level. Once
    the wide windows are done the search goes on from there, evaluates none of
    that window's grid points twice, and ends again long before the window."""
    source, a = equation(STOPPED, positive_weight=True)
    narrow = _qp_search_windows(a)[0]
    first = _weighed_roots(source, *narrow, a, QP_WINDOW_Z_MIN)
    assert [round(w, 4) for w, _, _ in first] == [0.0326, 0.0716]
    calls = []
    source, a = equation(STOPPED, calls, positive_weight=True)
    got = find_qp_root(source, a)
    assert abs(got.w - STOPPED[-1][0]) < 1e-9
    seen = [calls.count(w) for w in np.linspace(*narrow, QP_GRAPHICAL_N_OMEGA)]
    assert max(seen) == 1
    assert sum(seen) < QP_GRAPHICAL_N_OMEGA // 4


def test_a_refused_point_ends_the_walk_taken_up():
    """A point the self-energy refuses on the way may hide the strongest root:
    the refusal is raised, and after it only the halves of its own cell are
    evaluated."""
    calls = []
    source, a = equation(STOPPED, calls, positive_weight=True)
    find_qp_root(source, a)
    plain, grid = list(calls), set(
        np.linspace(*_qp_search_windows(a)[0], QP_GRAPHICAL_N_OMEGA))
    # the first grid point of the walk taken up again
    at = max(i for i, w in enumerate(plain[:-1]) if w not in grid
             and plain[i + 1] in grid) + 1
    calls.clear()

    class Refused(Exception):
        pass

    def func(w):
        if w == plain[at]:
            calls.append('refused')
            raise Refused
        return inner(w)
    inner = equation(STOPPED, calls)[0].func
    source = SampledEquation(func, source.fprime, tol=1e-12,
                             positive_weight=True, refusals=(Refused,))
    with pytest.raises(Refused):
        find_qp_root(source, a)
    assert len(calls) - calls.index('refused') - 1 <= QP_SCAN_SPLIT_DEPTH


def test_a_quasiparticle_ends_the_search_in_its_window():
    """Z above 1/2 in the second window: that root, and the roots of that
    window alone are reported, not one the narrow window saw beside them."""
    a = equation(BESIDE)[1]
    narrow, second = _qp_search_windows(a)[:2]
    assert narrow[1] < BESIDE[-1][0] < second[1]
    got = find_qp_root(equation(BESIDE)[0], a)
    alone, before = (find_qp_root(equation(BESIDE, windows=[w])[0], a)
                     for w in (second, narrow))
    assert got.quasiparticle
    assert (got.w, got.z, got.found) == (alone.w, alone.z, alone.found)
    assert any(min(abs(w - v) for v, _ in got.found) > 1e-6
               for w, _ in before.found)


def test_a_virtual_level_of_water_takes_its_strongest_root():
    """The virtual level of water at 24.8 eV (PBE/6-31G) has roots of Z 0.42
    at 30.70 eV and 0.37 at 30.85 eV with a pole between them; the two wider
    windows find the second one alone."""
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
                basis='6-31g', cart=False, verbose=0)
    mf = dft.RKS(mol, xc='pbe')
    mf.conv_tol = 1e-11
    mf.kernel()
    p = int(np.argmin(abs(mf.mo_energy * HARTREE_TO_EV - 24.81)))
    got = calc_qp_energy(mf, state=[p], mode='casida')[p]['GW']
    assert abs(got - 30.702) < 5e-3


def test_equivalent_k_points_of_aluminium_give_one_level():
    """Level 1 of fcc Al (5x1x1, PBE/gth-szv, smearing 0.01 Ha) at the
    equivalent k-points 1 and 4, at a fixed Fermi level: a root of Z 0.493 at
    one and 0.500 at the other, 0.22 eV above it, beside one of Z 0.35 at
    -0.13 eV. The two self-energies on the imaginary axis differ by 5e-14 Ha,
    which the continuation turns into 6 meV between the levels. The bars hold
    noise of 1e-15 of the self-energy (24 meV between the levels) and are far
    below the 0.35 eV between the two roots."""
    with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'data', 'aluminium_two_equivalent_levels.npz')) as d:
        d = {k: d[k] for k in d.files}
    up = d['w'] > 0
    level = []
    for i in range(2):
        fit = PadeFit(d['mu'] + 1j * d['w'][up], d['sigma'][i][up])
        e = float(d['level'][i])
        got = find_qp_root(SampledEquation(
            lambda x: x - e - d['static'][i]
            - fit(np.asarray(x, dtype=complex)).real,
            vectorized=True, z_max=float(d['z_max'])), e)
        level.append((got.w + d['to_fermi'][i]) * HARTREE_TO_EV)
    assert max(abs(x - 0.22) for x in level) < 0.05
    assert abs(level[0] - level[1]) < 0.05


@pytest.mark.parametrize('pole', [0.5, 1.0, 2.0])
def test_a_pole_on_the_edge_of_a_window_is_no_root(pole):
    """f(w) = w + 0.1/(w - pole): infinite at the grid's last point, where the
    sign of f says nothing about the side the window is on. The only root of
    valid weight, where there is one, has Z just above 1."""
    got = find_qp_root(SampledEquation(lambda w: w + 0.1 / (w - pole)), 0.0)
    assert all(abs(w - pole) > 1e-6 for w, _ in got.found)
    if pole == 0.5:
        assert np.isnan(got.w)
    else:
        assert abs(got.w - 0.5 * (pole - np.sqrt(pole ** 2 - 0.4))) < 1e-8
