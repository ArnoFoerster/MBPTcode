"""The Fermi level of the quasiparticles of a metal.

  * model bands with a self-energy linear in the energy, where the shift of the Fermi surface is known or can be counted;
  * the self-energies at many levels, and at complex frequencies, against those of one level and of the pole sum;
  * aluminium on 5x1x1: a constant drops out, the electrons are kept, both routes agree, the levels that hang on the
    continuation are named;
  * a second solution that nearly was the one taken: equations with known roots, one in a crystal with a gap, and a level of aluminium;
  * a quasiparticle of a metal with a pole strength above 1 is taken before a satellite, and with a gap the bound stays 1;
  * a crystal with a gap, and what is refused.
"""
import copy
import functools
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import dft, gto, scf
from pyscf.pbc.scf import addons
from scipy.optimize import brentq

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV, PBC_QP_CONTINUATION_SPREAD, PBC_QP_MU_SPREAD, PBC_QP_MU_WINDOW, PBC_QP_Z_MAX
from src.Base.utils.grids.analytic_continuation import PadeFit
from src.SingleReference.Periodic import pbc_isdf_gw as gw
from src.SingleReference.Periodic import pbc_occupations
from src.SingleReference.Periodic import pbc_quasiparticle_mu as quasiparticle_mu
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_isdf_rpa import chemical_potential_from_mf
from src.SingleReference.Periodic.pbc_quasiparticle_mu import (ROUTES, Alignment, FermiLevelInGap, FermiLevelUncertain,
                                                               _over_the_surface, _what_leaves_it_open, align, fermi_surface_shift,
                                                               is_metal, quasiparticle_levels)
from src.SingleReference.Periodic.pbc_self_energy import get_exchange_minus_vxc, sigma_c_diag, solve_rpa_all_q
from src.Solvers.qp_equation import SampledEquation, find_qp_root

from tests.test_pbc_isdf_gw import _sigma_from_poles, _sigma_of_equal_pairs

pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')
ALPHA = 20


def fermi(x):
    return 2.0 / (1.0 + np.exp(x))


# --- models -----------------------------------------------------------------

def linear(constant, slope, mu):
    """Sigma(w) = constant + slope (w - mu), of pole strength 1 / (1 - slope)."""
    return lambda w: constant + slope * (np.asarray(w) - mu)


def test_a_symmetric_band_moves_by_the_constant():
    """At half filling the shift is the self-energy at mu, whatever its slope."""
    mu, width, constant = 0.3, 0.01, 0.15
    e = mu + np.linspace(-0.08, 0.08, 40)
    for slope in (-0.1, -0.4):
        shift, D, off = fermi_surface_shift(e, fermi((e - mu) / width), width, mu, np.zeros(40), [linear(constant, slope, mu)] * 40)
        assert abs(shift - constant) < 1e-6 and abs(off) < 1e-4
        assert np.abs(D - constant - slope * (e - mu)).max() < 1e-12


def test_the_electrons_of_an_uneven_band_are_kept():
    """Another constant and slope for each level, and more levels above mu than below. The roots are known in closed form,
    and the electrons of ALL levels are counted; the function sees those of its window alone."""
    rng, mu, width = np.random.default_rng(1), 0.0, 0.01
    e = np.sort(np.concatenate([rng.uniform(-0.4, 0.0, 40), rng.uniform(0.0, 0.4, 120)]))
    f, constant, slope = fermi((e - mu) / width), 0.1 + 0.005 * rng.normal(size=160), -rng.uniform(0.1, 0.4, 160)

    def excess(shift):
        x = mu + (e - mu + constant - shift) / (1.0 - slope)
        return (fermi((x - mu) / width) - f).sum()

    want = brentq(excess, constant.min() - 0.2, constant.max() + 0.2, xtol=1e-13)
    near = np.abs(e - mu) < PBC_QP_MU_WINDOW * width
    assert 20 < near.sum() < 120
    got, _, off = fermi_surface_shift(e[near], f[near], width, mu, np.zeros(near.sum()),
                                      [linear(c, s, mu) for c, s in zip(constant[near], slope[near])])
    print(f'shift {got:.8f}, counted {want:.8f}')
    assert abs(got - want) < 2e-5 and abs(off) < 1e-4


def test_equivalent_k_points_are_one_sample():
    levels = np.array([0.1, 0.2, 0.1 + 1e-9, 0.1, 0.2])
    weight = np.array([1.0, 1.0, 1.0, 1.0, 2.0])
    spread, stars = _over_the_surface(np.array([0.0, 0.3, 0.0, 0.0, 0.3]), levels, weight)
    assert abs(stars - 2.0) < 1e-12 and abs(spread - 0.15) < 1e-12
    assert _over_the_surface(np.zeros(3), np.zeros(3), np.ones(3)) == (0.0, 1.0)


def closed_count(e, f, width, mu, constant, slope):
    """The shift that keeps the electrons of all levels, whose roots for Sigma = constant + slope (w - mu) are known."""
    def excess(shift):
        return (fermi((e - mu + constant - shift) / (1.0 - slope) / width) - f).sum()
    return brentq(excess, constant.min() - 0.1, constant.max() + 0.1, xtol=1e-13)


def test_levels_that_cross_from_outside_the_window_are_counted():
    """A band, and filled levels 20 widths below mu that the self-energy lifts above it, as well as empty ones 20 widths
    above that it lowers. Their electrons go to, or come from, the band."""
    mu, width = 0.0, 0.01
    band = np.linspace(-0.4, 0.4, 101)
    for place, change in ((-0.2, 0.4), (0.2, -0.4)):
        e = np.concatenate([band, np.full(4, place)])
        f, slope = fermi((e - mu) / width), np.full(105, -0.2)
        constant = 0.1 + np.concatenate([np.zeros(101), np.full(4, change)])
        want = closed_count(e, f, width, mu, constant, slope)
        got = align(e, f, width, mu, np.zeros(105), [linear(c, s, mu) for c, s in zip(constant, slope)])
        print(f'levels at {place}: shift {got.shift:.6f}, counted {want:.6f}, without them {constant[0]:.6f}')
        assert abs(got.shift - want) < 2e-5 and abs(want - 0.1) > 0.01
        assert got.counted[-4:].all() and got.sampled and not got.unresolved.any()
        assert np.abs(got.filling[-4:] - (0.0 if place < 0.0 else 2.0)).max() < 1e-3
        assert abs(got.filling.sum() - f.sum()) < 0.02


def test_a_crossing_without_a_quasiparticle_is_said():
    """The same lifted level with less than half the spectral weight in its root keeps its filling and is reported."""
    mu, width = 0.0, 0.01
    e = np.append(np.linspace(-0.4, 0.4, 101), -0.2)
    f = fermi((e - mu) / width)
    sigma = [linear(0.1, -0.2, mu)] * 101 + [linear(0.9, -2.0, mu)]
    got = align(e, f, width, mu, np.zeros(102), sigma)
    assert got.unresolved[-1] and got.unresolved.sum() == 1 and not got.counted[-1] and abs(got.filling[-1] - 2.0) < 1e-6
    assert abs(got.shift - 0.1) < 1e-5
    assert any('no quasiparticle' in words for words in reasons(got))


def test_without_a_level_at_mu_the_neighbours_give_the_shift():
    """Levels 15 and 25 widths away: D is read at mu on the line between them, whatever the widths."""
    mu, e = 0.0, np.array([-0.5, -0.03, -0.03, 0.05, 0.4])
    D = np.array([0.3, 0.10, 0.12, 0.19, 0.5])
    want = 0.11 + 0.08 * 0.03 / 0.08
    for width in (0.002, 0.0005):
        got = align(e, fermi((e - mu) / width), width, mu, D, [linear(0.0, -0.2, x) for x in e])
        assert abs(got.shift - want) < 1e-12 and not got.sampled and not got.counted.any()
        assert any('no level at the Fermi surface' in words for words in reasons(got))


def test_a_metal_is_one_at_any_smearing():
    metal, insulator = np.array([[-0.3, -0.03, 0.2], [-0.2, 0.05, 0.3]]), np.array([[-0.3, 0.05, 0.2], [-0.2, 0.06, 0.3]])
    for width in (0.01, 0.002, 0.0002):
        assert is_metal(metal, fermi(metal / width), 0.0, width)
        assert is_metal(insulator, fermi(insulator / width), 0.0, width) == (12.0 * width > 0.05)


def reasons(got, mf=None, spread=0.0, stars=4.0, mixed=0.0, missed=0.0):
    mf = SimpleNamespace(xc='pbe', _numint=dft.numint.KNumInt(), exxdiv='ewald') if mf is None else mf
    return _what_leaves_it_open(mf, got, spread, stars, mixed, missed)


def test_what_leaves_the_fermi_level_open_is_said():
    bar, clear = PBC_QP_MU_SPREAD, Alignment(0.1, None, None, None, 0.0, True, np.zeros(3, dtype=bool))
    assert reasons(clear) == [] == reasons(clear, spread=1.5 * bar, mixed=0.5 * bar, missed=0.5 * bar)
    for case, words in ((dict(stars=1.0), 'single energy'), (dict(spread=3.0 * bar), 'standard deviation'),
                        (dict(mixed=2.0 * bar), 'exchange moves'), (dict(missed=2.0 * bar), 'electron number')):
        said = reasons(clear, **case)
        assert len(said) == 1 and words in said[0]


def test_the_exchange_constant_in_the_levels_is_read_from_the_mean_field():
    """It sits in the levels of a start with exxdiv='ewald' also where Sigma_x has the same convention and moves nothing."""
    clear = Alignment(0.1, None, None, None, 0.0, True, np.zeros(3, dtype=bool))
    cell = gto.M(atom='H 0 0 0; H 0 0 0.8', a=np.diag([3.0, 3.0, 2.4]), basis='gth-szv', pseudo='gth-pade', verbose=0)
    kpts = cell.make_kpts([1, 1, 3])
    for mf, said in ((scf.KRHF(cell, kpts), True), (scf.KRHF(cell, kpts, exxdiv=None), False),
                     (dft.KRKS(cell, kpts, xc='pbe0'), True), (dft.KRKS(cell, kpts, xc='pbe'), False)):
        words = reasons(clear, mf=mf, mixed=0.0)
        assert len(words) == int(said) and all("exxdiv='ewald'" in x for x in words)


# --- the continuation -------------------------------------------------------

@pytest.mark.parametrize('even, odd, want', [(1.3, 1.3, 0.3), (0.9, 1.2, 0.3), (1.0, 1.1, 0.1), (1.0, np.nan, np.inf)])
def test_the_spread_compares_the_halves_with_each_other_and_the_whole(even, odd, want):
    """Halves that agree with each other but not with the fit on all points count. The even points are those of the smallest
    frequency on, in any order they come, and what a half warns of is not said."""
    z = 0.2 + 1j * np.array([-3.0, -1.0, -4.0, -2.0, -5.0])

    def level(points, values):
        warnings.warn('of a half', RuntimeWarning)
        gw.flag('of_a_half', 'of a half', RuntimeWarning)
        assert np.array_equal(values, 2.0 * points)
        return even if len(points) == 3 and set(points.imag) == {-1.0, -3.0, -5.0} else odd

    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('error')
        assert gw.continuation_spread(z, 2.0 * z, level, 1.0) == pytest.approx(want)
    assert flags == []


def continued(z, values):
    return float(PadeFit(z, values)(np.array([0.1 + 0j]))[0].real)


def spread(w, values):
    return gw.continuation_spread(1j * w, values, continued, continued(1j * w, values))


def test_a_single_frequency_leaves_the_spread_open():
    """The energy is there, so the empty half may not stop the run."""
    assert spread(np.array([1.0]), np.array([0.3 - 0.1j])) == np.inf
    with pytest.warns(gw.ContinuationUncertain, match='level 3 at k-point 0: no root from a fit on half of the frequencies'):
        assert gw.warn_of_continuation([(0, 3), (0, 4)], [np.inf, 0.0]) == {(0, 3): np.inf}


def test_a_half_that_a_few_nodes_reproduce_leaves_the_spread_open():
    """No further node can be added to a fit that is exact already, where the fit on all points succeeds."""
    w = np.arange(1.0, 12.0)
    values = 0.5 / (1j * w - 1.7) + 0.2 / (1j * w + 0.9)
    values[1::2] = 0.25                                   # the odd half is a constant
    with pytest.raises(FloatingPointError):
        continued(1j * w[1::2], values[1::2])
    assert spread(w, values) == np.inf
    pole = spread(w, 1.0 / (1j * w - 3.0))                # whether a half is exact here is a matter of rounding
    print('one pole:', pole)
    assert pole == np.inf or pole < 1e-6


# --- a second solution ------------------------------------------------------

def with_roots(z, e, *roots):
    """Sigma_c for which z = e + Sigma_c(z) has the solutions e + x of pole strength Z, roots = (x, Z), ...; the Z add up to 1."""
    return z - e - 1.0 / sum(Z / (z - e - x) for x, Z in roots)


@pytest.mark.parametrize('roots, halves, z_max, taken, others', [
    # one clear quasiparticle, with satellites
    (((-0.05, 0.8), (-0.45, 0.15), (0.3, 0.05)), [], 1.0, 0, []),
    (((-0.05, 0.8), (-0.45, 0.15), (0.3, 0.05)), [-0.05, -0.05], 1.0, 0, []),
    # two as strong as each other, none of them a quasiparticle, and both of them one, which a continuation can have
    (((-0.05, 0.42), (-0.35, 0.47), (0.3, 0.11)), [], 1.0, 1, [0]),
    (((-0.05, 0.609), (-0.35, 0.593), (0.3, -0.202)), [], 1.0, 0, [1]),
    # the quasiparticle is refused for a pole strength above 1, and a satellite outside the narrowest window is taken
    (((-0.05, 1.05), (-0.8, 0.35), (0.3, -0.4)), [], 1.0, 1, [0]),
    (((-0.05, 1.3), (-0.8, 0.35), (0.3, -0.65)), [], 1.0, 1, [0]),
    # it is accepted, in the narrowest window, and a fit on half of the frequencies takes the satellite
    (((-0.05, 0.87), (-0.8, 0.35), (0.3, -0.22)), [], 1.0, 0, []),
    (((-0.05, 0.87), (-0.8, 0.35), (0.3, -0.22)), [-0.06, np.nan], 1.0, 0, []),
    (((-0.05, 0.87), (-0.8, 0.35), (0.3, -0.22)), [-0.06, -0.79], 1.0, 0, [1]),
    # a fit on half of the frequencies takes a root that the equation does not have, far from the satellite nearest to it
    (((-0.05, 0.85), (0.3, 0.15)), [-0.05, 0.9], 1.0, 0, []),
    (((-0.05, 0.85), (0.3, 0.15)), [-0.05, 0.4], 1.0, 0, [1]),
    # a stronger root in a window that the search did not reach
    (((-0.05, 0.55), (-0.8, 0.7), (0.3, -0.25)), [], 1.0, 0, [1]),
    # with a bound of 2 the quasiparticle is taken, and a Z above 1 is no reason for a flag
    (((-0.05, 1.05), (-0.8, 0.35), (0.3, -0.4)), [], PBC_QP_Z_MAX, 0, []),
    (((-0.05, 1.6), (-0.8, 0.35), (0.3, -0.95)), [-0.05, -0.06], PBC_QP_Z_MAX, 0, []),
    # but one up to 1 goes before it, and one far above 1 is no better than a satellite
    (((-0.05, 1.05), (-0.35, 0.55), (0.3, -0.6)), [], PBC_QP_Z_MAX, 1, [0]),
    (((-0.05, 1.9), (-0.35, 0.47), (0.3, -1.37)), [], PBC_QP_Z_MAX, 0, [1]),
    # the search changes over at Z = 1: from close below it the quasiparticle falls behind another, and is refused with a bound of 1
    (((-0.05, 0.98), (-0.35, 0.6), (0.3, -0.58)), [], PBC_QP_Z_MAX, 0, [1]),
    (((-0.05, 0.88), (-0.35, 0.6), (0.3, -0.48)), [], PBC_QP_Z_MAX, 0, []),
    (((-0.05, 0.98), (-0.35, 0.35), (0.3, -0.33)), [], PBC_QP_Z_MAX, 0, []),
    (((-0.05, 0.98), (-0.35, 0.35), (0.3, -0.33)), [], 1.0, 0, [1]),
    (((-0.05, 0.88), (-0.35, 0.35), (0.3, -0.23)), [], 1.0, 0, []),
    # at Z = 0.5, above which a root goes before one above 1
    (((-0.05, 1.3), (-0.35, 0.48), (0.3, -0.78)), [], PBC_QP_Z_MAX, 0, [1]),
    (((-0.05, 1.3), (-0.35, 0.38), (0.3, -0.68)), [], PBC_QP_Z_MAX, 0, []),
    (((-0.05, 1.3), (-0.35, 0.55), (0.3, -0.85)), [], PBC_QP_Z_MAX, 1, [0]),
    (((-0.05, 1.3), (-0.35, 0.65), (0.3, -0.95)), [], PBC_QP_Z_MAX, 1, []),
    # and at a bound of 2
    (((-0.05, 1.95), (-0.35, 0.35), (0.3, -1.3)), [], PBC_QP_Z_MAX, 0, [1]),
    (((-0.05, 1.85), (-0.35, 0.35), (0.3, -1.2)), [], PBC_QP_Z_MAX, 0, []),
    (((-0.05, 2.05), (-0.35, 0.35), (0.3, -1.4)), [], PBC_QP_Z_MAX, 1, [0]),
])
def test_a_second_solution_is_found_where_it_nearly_was_the_first(roots, halves, z_max, taken, others):
    e = -0.4
    source = SampledEquation(lambda x: x - e - with_roots(x, e, *roots), vectorized=True, z_max=z_max)
    got = find_qp_root(source, e)
    seconds = gw.second_roots(source, e, got, [e + x for x in halves])
    print(got.w - e, got.z, seconds)
    assert abs(got.w - e - roots[taken][0]) < 1e-6 and abs(got.z - roots[taken][1]) < 1e-3
    assert np.allclose(seconds, [(e + roots[i][0], roots[i][1]) for i in others], rtol=0, atol=1e-3) and len(seconds) == len(others)


def test_a_solution_as_close_as_the_continuation_leaves_open_is_not_named():
    e = -0.4
    source = SampledEquation(lambda x: x - e - with_roots(x, e, (-0.05, 0.47), (-0.35, 0.42), (0.3, 0.11)), vectorized=True)
    got = find_qp_root(source, e)
    for away, others in ((0.5, [-0.35]), (1.5, [-0.05, -0.35])):
        seconds = gw.second_roots(source, e, got._replace(w=got.w + away * PBC_QP_CONTINUATION_SPREAD), [])
        assert np.allclose([x - e for x, _ in seconds], others, rtol=0, atol=1e-6) and len(seconds) == len(others)


def test_many_second_solutions_are_counted_in_one_message():
    """Eight of ten levels: those nearest to the Fermi level are named, all are returned."""
    levels, distance = [(0, n) for n in range(10)], np.array([-0.9, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.05])
    seconds = [[(1.0, 0.4)]] * 8 + [[], []]
    flags = []
    with collecting(flags), pytest.warns(gw.SecondRoot):
        got = gw.warn_of_second_roots(levels, distance, np.full(10, 0.45), seconds, distance)
    assert set(got) == set(levels[:8]) and len(flags) == 1
    text = flags[0]['message']
    places = [text.index(f'level {n} at') for n in range(1, 7)]
    assert places == sorted(places) and 'level 0 at' not in text and 'level 7 at' not in text
    assert '8 of 10 levels' in text and 'and 2 more' in text
    assert 'level 1 at k-point 0: 2.72 eV (Z 0.45) is taken, beside 27.21 eV (Z 0.40)' in text
    with collecting(flags):
        assert gw.warn_of_second_roots(levels, distance, np.full(10, 0.45), [[]] * 10, distance) == {} and len(flags) == 1


# --- aluminium --------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def aluminium():
    """fcc Al on 5x1x1, PBE, 0.02 Ha: a pair of levels at the Fermi level is partly filled."""
    cell = gto.Cell()
    cell.atom, cell.a = 'Al 0 0 0', 2.025 * (np.ones((3, 3)) - np.eye(3))
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pbe', 0
    cell.build()
    mf = addons.smearing_(dft.KRKS(cell, cell.make_kpts([5, 1, 1]), xc='pbe').density_fit(), sigma=0.02, method='fermi')
    mf.kernel()
    assert mf.converged
    return mf


@functools.lru_cache(maxsize=None)
def exchange():
    return get_exchange_minus_vxc(aluminium())


@functools.lru_cache(maxsize=None)
def closed_shell():
    """fcc Al on 3x1x1, smeared by 0.001 Ha: a metal without a level near its Fermi level."""
    cell = aluminium().cell
    mf = addons.smearing_(dft.KRKS(cell, cell.make_kpts([3, 1, 1]), xc='pbe').density_fit(), sigma=0.001, method='fermi')
    mf.kernel()
    assert mf.converged
    return mf


def test_a_metal_without_a_level_at_its_fermi_surface_has_a_shift():
    mf = closed_shell()
    f, e = np.asarray(mf.mo_occ), np.asarray(mf.mo_energy)
    mu = chemical_potential_from_mf(mf)
    assert len(set((f > 1.0).sum(axis=1))) > 1 and np.abs(e - mu).min() > 0.012
    got = quasiparticle_levels(mf, {0: [0, 1]}, alpha=8)
    said = {entry['flag']: entry['message'] for entry in got.numerical_flags}
    assert 'pbc_qp_mu_in_gap' not in said and 'no level at the Fermi surface' in said['pbc_qp_mu_uncertain']
    print(f'shift {got.shift * HARTREE_TO_EV:.3f} eV, spread {got.spread * HARTREE_TO_EV:.3f} eV')
    assert abs(got.shift) > 0.01 and np.isfinite(got.energies).all() and got.surface == []


def wanted():
    """Every level within 0.3 Ha of the Fermi level, {k: [n, ...]}."""
    mf = aluminium()
    near = np.abs(np.asarray(mf.mo_energy) - chemical_potential_from_mf(mf)) < 0.3
    return {k: [int(n) for n in np.flatnonzero(row)] for k, row in enumerate(near) if row.any()}


@functools.lru_cache(maxsize=None)
def solved(route='thc'):
    points = dict(alpha=ALPHA) if route == 'thc' else {}
    return quasiparticle_levels(aluminium(), wanted(), route=route, exchange_minus_vxc=exchange(), **points)


def test_a_constant_drops_out_of_the_levels():
    """It moves mu by itself and E - mu not at all. Subtracted after the root it would leave (1 - Z) of it."""
    first, constant = solved(), 0.1
    moved = quasiparticle_levels(aluminium(), wanted(), exchange_minus_vxc=exchange() + constant, alpha=ALPHA)
    assert np.isfinite(first.energies).all() and first.levels == moved.levels
    assert abs(moved.mu - first.mu - constant) < 1e-7 and abs(moved.shift - first.shift - constant) < 1e-7
    assert np.abs(moved.energies - first.energies).max() < 1e-7
    assert np.abs(moved.weights - first.weights).max() < 1e-5


def test_the_quasiparticles_hold_the_electrons_of_the_mean_field():
    mf, first = aluminium(), solved()
    f = np.asarray(mf.mo_occ)
    assert abs(first.mu - first.mu_mean_field - first.shift) < 1e-12 and first.temperature == pytest.approx(0.02)
    every = quasiparticle_levels(mf, {k: list(range(f.shape[1])) for k in range(len(f))}, exchange_minus_vxc=exchange(), alpha=ALPHA)
    assert abs(every.shift - first.shift) < 1e-8 and set(every.surface) <= set(every.levels)
    held = sum(fermi(E / 0.02) for level, E in zip(every.levels, every.energies) if level in every.surface)
    assert abs(held - sum(f[level] for level in every.surface)) < 1e-4
    print(f'shift {first.shift * HARTREE_TO_EV:.3f} eV, spread {first.spread * HARTREE_TO_EV:.3f} eV over {first.stars:.1f} energies')


def test_the_present_driver_takes_the_shift():
    """With the poles moved by it, `qp_energy_thc` gives the same levels on its absolute scale; without, others."""
    mf, first = aluminium(), solved()
    k = first.levels[0][0]
    states = [n for q, n in first.levels if q == k]
    mine = np.array([E for (q, _), E in zip(first.levels, first.energies) if q == k])
    x = exchange()[k, states]
    kw = dict(alpha=ALPHA, states=states, kn=k, beta=50.0)
    today = gw.qp_energy_thc(mf.cell, mf, exchange_minus_vxc=x, **kw)
    aligned = gw.qp_energy_thc(mf.cell, mf, exchange_minus_vxc=x.aligned(first.shift), **kw)
    assert np.abs(aligned - first.mu - mine).max() < 1e-6
    print(f'E - mu_mean_field without the shift is off by {(today - first.mu_mean_field - mine) * HARTREE_TO_EV} eV')
    assert np.abs(today - aligned).max() > 1e-3


def test_the_levels_that_hang_on_the_continuation_are_named():
    """Those some eV above the Fermi level, by both functions, with one spread for each level asked for."""
    mf, first = aluminium(), solved()
    e, mu = np.asarray(mf.mo_energy), first.mu_mean_field
    print([(level, round((e[level] - mu) * HARTREE_TO_EV, 2), round(s * HARTREE_TO_EV, 3))
           for level, s in zip(first.levels, first.continuation)])
    said = [entry['message'] for entry in first.numerical_flags if entry['flag'] == 'pbc_qp_continuation']
    assert len(said) == 1 and len(first.continuation) == len(first.levels)
    for (k, n), spread in zip(first.levels, first.continuation):
        assert (f'level {n} at k-point {k}:' in said[0]) == (spread > PBC_QP_CONTINUATION_SPREAD)
        if (e[k, n] - mu) * HARTREE_TO_EV > 1.5:
            assert spread > PBC_QP_CONTINUATION_SPREAD
    k, n = next(level for level in first.levels if (e[level] - mu) * HARTREE_TO_EV > 1.5)
    with pytest.warns(gw.ContinuationUncertain, match=f'level {n} at k-point {k}:'):
        _, diag = gw.qp_energy_thc(mf.cell, mf, exchange_minus_vxc=exchange()[k, [n]].aligned(first.shift), alpha=ALPHA, states=[n],
                                   kn=k, beta=50.0, return_diagnostics=True)
    assert diag['numerical_flags']['pbc_qp_continuation'] == {(k, n): diag['continuation_spread'][0]}
    assert diag['continuation_spread'][0] > PBC_QP_CONTINUATION_SPREAD


def test_both_routes_find_the_same_fermi_level(monkeypatch):
    """What the two factorizations determine. Sigma_c on the imaginary axis differs by their fit errors, a few meV. From the
    same frequencies the level at the Fermi surface has the same self-energy, to such an error. The levels 2 to 4 eV above
    differ by up to 0.3 eV, since the continuation magnifies the error, and have no bar. Their thermal tails are counted: what
    these lose or gain, the level at the Fermi surface makes up for, and mu follows it."""
    mf, seen = aluminium(), {}
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    rpa = solve_rpa_all_q(d)

    def thc(*args, **kwargs):
        seen['thc'] = ROUTES['thc'](*args, **kwargs)
        return seen['thc']

    def gdf(mf, levels, beta, mu, *rest, **kwargs):
        w = seen['thc'][1]
        seen['gdf'] = np.array([sigma_c_diag(d, rpa, k, n, mu + 1j * w, eta=0.0) for k, n in levels]), w
        return seen['gdf']

    monkeypatch.setitem(ROUTES, 'thc, kept', thc)
    monkeypatch.setitem(ROUTES, 'gdf, there', gdf)
    a = quasiparticle_levels(mf, wanted(), route='thc, kept', exchange_minus_vxc=exchange(), alpha=ALPHA)
    b = quasiparticle_levels(mf, wanted(), route='gdf, there', exchange_minus_vxc=exchange())
    off = np.abs(seen['thc'][0] - seen['gdf'][0]).max() * HARTREE_TO_EV

    f = np.array([np.asarray(mf.mo_occ)[level] for level in a.levels])
    surface = np.abs(f - 1.0) < 0.9
    assert surface.sum() == 2 and set(a.surface) == set(b.surface)
    held = [fermi(E / a.temperature) for E in (a.energies, b.energies)]
    slope = (held[0] * (2.0 - held[0]))[surface].sum() / (2.0 * a.temperature)
    tails = np.abs((held[0] - held[1])[~surface].sum()) / slope * HARTREE_TO_EV
    moved = np.abs(a.energies - b.energies)[surface].max() * HARTREE_TO_EV
    at_mu = np.abs(a.mu - b.mu + (a.energies - b.energies)[surface] / a.weights[surface]).max() * HARTREE_TO_EV
    print(f'THC - GDF in meV: Sigma_c at imaginary frequencies {off * 1e3:.2f}, at the Fermi surface {at_mu * 1e3:.2f}; mu '
          f'{(a.mu - b.mu) * HARTREE_TO_EV * 1e3:.2f}, E - mu there {moved * 1e3:.2f}, of which the tails {tails * 1e3:.2f}; other levels '
          f'{np.abs(a.energies - b.energies).max() * HARTREE_TO_EV * 1e3:.0f}')
    assert off < 5e-3 and at_mu < 5e-3
    assert abs(moved - tails) < 1e-3


def test_the_fitted_route_on_its_own_frequencies():
    """Its self-energies are those of the pole sum, and its mu that of the other route to what the code calls determined."""
    mf = aluminium()
    d, levels = PBCDFIntegrals.from_scf(mf.cell, mf), [(1, 1), (2, 2)]
    rpa, mu = solve_rpa_all_q(d), chemical_potential_from_mf(mf)
    sigma, w = ROUTES['gdf'](mf, levels, 50.0, mu, None, {})
    for got, (k, n) in zip(sigma, levels):
        assert np.abs(got - sigma_c_diag(d, rpa, k, n, mu + 1j * w, eta=0.0)).max() < 1e-10
    thc, gdf = solved(), solved('gdf')
    print(f'THC - GDF, each on its own frequencies: mu {(thc.mu - gdf.mu) * HARTREE_TO_EV * 1e3:.2f} meV')
    assert abs(thc.mu - gdf.mu) < PBC_QP_MU_SPREAD


def test_self_energies_at_many_levels_are_those_of_one():
    mf = aluminium()
    kpts, e, f = np.asarray(mf.kpts), np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    X, V, _ = build_isdf_kpts(mf.cell, list(mf.mo_coeff), kpts, alpha=8)
    mu, kplus = chemical_potential_from_mf(mf), get_momentum_transfer_map(mf.cell, kpts)
    Pi = gw.matsubara_polarizability(X, e, f, kplus, 50.0, 6.0)
    args, levels = (X, V, Pi, e, f, [5, 1, 1], 50.0, 6.0), [(3, 1), (0, 2), (3, 0), (1, 1)]
    many, w = gw.sigma_c_matsubara_levels(*args, levels, mu=mu)
    direct, _ = gw.sigma_c_matsubara_levels(*args, levels, mu=mu, use_fft=False, kplus=kplus)
    assert np.abs(direct - many).max() < 1e-10 * np.abs(many).max()
    for i, (k, n) in enumerate(levels):
        one, w_one = gw.sigma_c_matsubara_thc(*args, k, [n], mu=mu)
        assert np.array_equal(w, w_one) and np.abs(one[0] - many[i]).max() < 1e-12 * np.abs(many).max()


def test_the_pole_sum_at_complex_frequencies():
    mf = aluminium()
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    rpa, z = solve_rpa_all_q(d), chemical_potential_from_mf(mf) + 1j * np.array([-1.3, -0.0628, 0.0628, 0.7])
    for k, n in ((0, 0), (1, 1), (3, 1)):
        want = _sigma_from_poles(d, rpa, k, n, z, 50.0) + _sigma_of_equal_pairs(d, k, n, z, 50.0)
        got = sigma_c_diag(d, rpa, k, n, z, eta=0.0)
        assert np.iscomplexobj(got) and np.abs(got - want).max() < 1e-8
        assert sigma_c_diag(d, rpa, k, n, z.real[:1]).dtype == float


# --- a gap, and what is refused ---------------------------------------------

def test_a_level_of_aluminium_with_two_solutions_is_named():
    """4.3 and 7.1 eV from the Fermi level with Z = 0.39 and 0.37, over density-fitted integrals. The lowest level, whose quasiparticle at -23 eV
    is taken on either side of Z = 1, has one, and so has a level at the Fermi level."""
    got = quasiparticle_levels(aluminium(), {0: [0, 1], 1: [1]}, route='gdf', exchange_minus_vxc=exchange())
    assert list(got.second_roots) == [(0, 1)] and abs(got.energies[0] * HARTREE_TO_EV + 23.1) < 1.0
    (second, weight), = got.second_roots[0, 1]
    own = np.sort([got.energies[1], second]) * HARTREE_TO_EV
    print('from the Fermi level (eV):', own, 'Z', got.weights[1], weight)
    assert np.allclose(own, [4.3, 7.1], rtol=0, atol=0.3)
    said = [entry['message'] for entry in got.numerical_flags if entry['flag'] == 'pbc_qp_second_root']
    assert len(said) == 1 and '1 of 3 levels' in said[0] and 'level 1 at k-point 0:' in said[0]
    assert all(f'{energy:.2f} eV' in said[0] for energy in own)


def test_the_lowest_level_of_aluminium_is_kept_with_a_weight_above_one(monkeypatch):
    """With the Fermi function in the static screening its Z comes out at 1.05. A bound of 1 took the satellite at -45.6 eV."""
    monkeypatch.setattr(pbc_occupations, 'PBC_STATIC_FILLING_CUT', 1e-30)
    got = quasiparticle_levels(aluminium(), {0: [0]}, route='gdf', exchange_minus_vxc=exchange())
    print(f'{got.energies[0] * HARTREE_TO_EV:.3f} eV, Z {got.weights[0]:.3f}')
    assert abs(got.energies[0] * HARTREE_TO_EV + 23.3) < 1.0 and 0.5 < got.weights[0] < PBC_QP_Z_MAX


def above_one(z, e, outer):
    """A quasiparticle of Z = 1.3 at e + outer, and a satellite of 0.35 at e - 0.8 Ha."""
    return with_roots(z, e, (outer, 1.3), (-0.8, 0.35), (0.6, -0.65))


def test_a_metal_takes_a_quasiparticle_of_weight_above_one_before_a_satellite(monkeypatch):
    mf, x = aluminium(), exchange()
    e = np.asarray(mf.mo_energy)[0, 0]
    monkeypatch.setitem(ROUTES, 'thc', swapped(ROUTES['thc'], 3, 0, 0, OUTER, static=x.value[0, 0] - x.shift[0, 0], made=above_one))
    got = quasiparticle_levels(mf, {0: [0]}, exchange_minus_vxc=x, alpha=ALPHA)
    root = got.energies[0] + got.mu - got.shift - x.shift[0, 0]
    print(f'root {root - e:.4f} Ha from the level, Z {got.weights[0]:.3f}, shift {got.shift:.4f} Ha')
    # the shift of the Fermi surface moves both solutions a little
    assert abs(root - e - OUTER) < 0.05 and 1.0 < got.weights[0] < PBC_QP_Z_MAX
    assert 'pbc_qp_second_root' not in [entry['flag'] for entry in got.numerical_flags]
    assert any('level 0 at k-point 0 ' in entry['message'] for entry in got.numerical_flags if entry['flag'] == 'z_outside')
    # `qp_energy_thc` takes the same one of the same equation
    whole = gw.sigma_c_matsubara_thc

    def route(*args, mu, **kw):
        sigma, w, *rest = whole(*args, mu=mu, **kw)
        return above_one(mu + 1j * w, e, OUTER)[None] - (x.value[0, 0] - x.shift[0, 0]), w, *rest

    monkeypatch.setattr(gw, 'sigma_c_matsubara_thc', route)
    today = gw.qp_energy_thc(mf.cell, mf, exchange_minus_vxc=x[0, [0]].aligned(got.shift), alpha=ALPHA, states=[0], kn=0, beta=50.0)
    print(f'the two functions differ by {today[0] - got.mu - got.energies[0]:.1e} Ha')
    assert abs(today[0] - got.mu - got.energies[0]) < 1e-6


def diamond(**smearing):
    cell = gto.M(atom='C 0 0 0; C 0.8917 0.8917 0.8917', a=1.7834 * (np.ones((3, 3)) - np.eye(3)), basis='gth-szv',
                 pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 1]), exxdiv=None).density_fit()
    mf = addons.smearing_(mf, **smearing) if smearing else mf
    mf.kernel()
    assert mf.converged
    return mf


def test_a_gap_has_its_middle_and_the_levels_of_today():
    mf = diamond(sigma=0.003, method='fermi')
    with pytest.warns(FermiLevelInGap):
        got = quasiparticle_levels(mf, {k: [3, 4] for k in range(4)}, alpha=12)
    assert 'pbc_qp_mu_in_gap' in [entry['flag'] for entry in got.numerical_flags]
    assert got.shift == 0.0 and np.isnan(got.spread)
    assert abs(got.energies[::2].max() + got.energies[1::2].min()) < 1e-12 and got.energies[1::2].min() > 0.0
    assert 'pbc_qp_continuation' not in [entry['flag'] for entry in got.numerical_flags]
    print('spreads (meV)', got.continuation * HARTREE_TO_EV * 1e3)
    assert got.continuation.shape == (8,) and got.continuation.max() < PBC_QP_CONTINUATION_SPREAD
    for k in (0, 1):
        today, diag = gw.qp_energy_thc(mf.cell, mf, alpha=12, states=[3, 4], kn=k, beta=1.0 / 0.003, return_diagnostics=True)
        assert 'pbc_qp_continuation' not in diag.get('numerical_flags', {})
        assert diag['continuation_spread'].shape == (2,) and diag['continuation_spread'].max() < PBC_QP_CONTINUATION_SPREAD
        assert np.abs(got.energies[2 * k:2 * k + 2] + got.mu - today).max() < 1e-6


OUTER = -0.05                                # Ha


def without_a_quasiparticle(z, e, outer):
    """Sigma_c (e the level without it, no static part) with three roots of weight 0.45, 0.30 and 0.25, none a quasiparticle: at
    e + outer, e - outer/2 and e - 1.2 outer. The first is the one that a search by weight keeps."""
    green = 0.45 / (z - e - outer) + 0.30 / (z - e + 0.5 * outer) + 0.25 / (z - e + 1.2 * outer)
    return z - e - 1.0 / green


def swapped(whole, place, k, n, outer, static=0.0, made=without_a_quasiparticle):
    """The route `whole`, which has mu as argument `place`, with Sigma_c of level n at k replaced by `made`.
    static: what else the level's equation holds."""
    def route(mf, *args, **kwargs):
        sigma, w, *rest = whole(mf, *args, **kwargs)
        e, sigma = np.asarray(mf.mo_energy), np.array(sigma)
        sigma[k * e.shape[1] + n] = made(args[place - 1] + 1j * w, e[k, n], outer) - static
        return sigma, w, *rest

    return route


def two_as_strong(z, e, outer):
    """Two solutions of nearly the same weight, 0.47 at e + outer and 0.42 at e + outer - 0.3."""
    return with_roots(z, e, (outer, 0.47), (outer - 0.3, 0.42), (outer - 0.6, 0.11))


def test_a_second_solution_in_a_crystal_changes_no_number(monkeypatch):
    mf = diamond(sigma=0.003, method='fermi')
    e, asked = np.asarray(mf.mo_energy), {0: [0, 3], 1: [3, 4]}
    build = swapped(ROUTES['thc'], 3, 0, 0, OUTER, made=two_as_strong)
    made = []

    def route(*args, **kw):                              # one build for both
        made.extend([] if made else [build(*args, **kw)])
        return made[0]

    monkeypatch.setitem(ROUTES, 'thc', route)
    got = quasiparticle_levels(mf, asked, alpha=12)
    assert abs(got.energies[0] + got.mu - e[0, 0] - OUTER) < 1e-6 and abs(got.weights[0] - 0.47) < 1e-3
    assert list(got.second_roots) == [(0, 0)]
    assert np.allclose(got.second_roots[0, 0], [(e[0, 0] + OUTER - 0.3 - got.mu, 0.42)], rtol=0, atol=1e-3)
    assert [entry['flag'] for entry in got.numerical_flags].count('pbc_qp_second_root') == 1
    monkeypatch.setattr(quasiparticle_mu, 'second_roots', lambda *args: [])
    without = quasiparticle_levels(mf, asked, alpha=12)
    assert without.second_roots == {} and 'pbc_qp_second_root' not in [entry['flag'] for entry in without.numerical_flags]
    for name in ('energies', 'weights', 'continuation', 'mu', 'shift'):
        assert np.array_equal(getattr(got, name), getattr(without, name)), name


def test_with_a_gap_a_weight_above_one_is_refused_as_before(monkeypatch):
    """The satellite is returned, as by `qp_energy_thc`, and the flag names the quasiparticle."""
    mf = diamond(sigma=0.003, method='fermi')
    e = np.asarray(mf.mo_energy)
    monkeypatch.setitem(ROUTES, 'thc', swapped(ROUTES['thc'], 3, 0, 0, OUTER, made=above_one))
    got = quasiparticle_levels(mf, {0: [0]}, alpha=12)
    assert abs(got.energies[0] + got.mu - e[0, 0] + 0.8) < 1e-6 and abs(got.weights[0] - 0.35) < 1e-3
    assert np.allclose(got.second_roots[0, 0], [(e[0, 0] + OUTER - got.mu, 1.3)], rtol=0, atol=1e-3)


def test_a_satellite_does_not_move_the_middle_of_a_gap(monkeypatch):
    """The deepest level with its heaviest root above the lowest empty level."""
    mf = diamond(sigma=0.003, method='fermi')
    e, asked = np.asarray(mf.mo_energy), {k: [3, 4] for k in range(4)}
    want = quasiparticle_levels(mf, asked, alpha=12)
    monkeypatch.setitem(ROUTES, 'thc', swapped(ROUTES['thc'], 3, 0, 0, e[:, 4].min() + 0.1 - e[0, 0]))
    got = quasiparticle_levels(mf, asked, alpha=12)
    assert abs(got.mu - want.mu) < 1e-9 and np.abs(got.energies - want.energies).max() < 1e-9
    assert 'pbc_qp_mu_uncertain' not in [entry['flag'] for entry in got.numerical_flags]


def test_an_edge_of_the_gap_without_a_quasiparticle_is_said(monkeypatch):
    """One of the highest filled levels: a mask would take its neighbour for the edge and say nothing."""
    mf = diamond(sigma=0.003, method='fermi')
    e = np.asarray(mf.mo_energy)
    k, n = np.unravel_index(np.argmax(np.where(np.asarray(mf.mo_occ) > 1.0, e, -np.inf)), e.shape)
    want = quasiparticle_levels(mf, {q: [4] for q in range(4)}, alpha=12)
    monkeypatch.setitem(ROUTES, 'thc', swapped(ROUTES['thc'], 3, k, n, OUTER))
    with pytest.warns(FermiLevelUncertain, match=f'highest filled level, level {n} at k-point {k}, has no quasiparticle'):
        got = quasiparticle_levels(mf, {0: [3, 4]}, alpha=12)
    edge = e[k, n] + without_a_quasiparticle(e[k, n], e[k, n], OUTER)
    print(f'mu {got.mu:.5f} Ha, {want.mu:.5f} with the quasiparticle')
    assert abs(got.mu - 0.5 * (edge + want.mu + want.energies.min())) < 1e-6 and got.mu - want.mu > 0.02


@pytest.mark.parametrize('k, n', [(0, -1), (-1, 0), (0, 10 ** 6), (10 ** 6, 0)])
def test_a_level_that_is_not_there_is_refused_at_the_start(monkeypatch, k, n):
    """Counted from the end as well, and before any self-energy."""
    def made(*args, **kwargs):
        raise AssertionError('the self-energy was made')

    monkeypatch.setitem(ROUTES, 'thc', made)
    with pytest.raises(ValueError, match=f'no level {n} at k-point {k}'):
        quasiparticle_levels(aluminium(), {0: [0], k: [n]}, exchange_minus_vxc=exchange(), alpha=8)


def test_a_fermi_level_needs_a_temperature():
    with pytest.raises(ValueError, match='Fermi smearing'):
        quasiparticle_levels(diamond(), {0: [3]}, alpha=12)
    with pytest.raises(ValueError, match='Fermi smearing'):                     # nor has one that was never run
        quasiparticle_levels(dft.KRKS(diamond().cell, diamond().kpts), {0: [3]}, alpha=12)
    with pytest.raises(ValueError, match='temperature'):
        quasiparticle_levels(diamond(sigma=0.01, method='gaussian'), {0: [3]}, alpha=12)
    with pytest.raises(ValueError, match='route'):
        quasiparticle_levels(aluminium(), route='isdf')
    mf = copy.copy(aluminium())                         # filled by hand at k and not at -k: the filling is checked before its temperature
    f = 2.0 * (np.asarray(mf.mo_occ) > 1.0)
    f[1, int(f[1].sum() / 2.0)] = 2.0
    mf.mo_occ = f
    with pytest.raises(ValueError, match='counts as equal'):
        quasiparticle_levels(mf, {0: [0]}, exchange_minus_vxc=exchange(), alpha=8)
    with pytest.raises(ValueError, match='interpolation points'):
        quasiparticle_levels(aluminium(), route='gdf', exchange_minus_vxc=exchange(), alpha=8)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
