"""Mean fields in which pyscf dropped combinations of a nearly dependent basis.

pyscf from 2.13 on keeps the shape of its arrays then: the free places hold levels of 1e30 Ha with zero orbitals. Every
one-shot route has to give what it gives for the kept orbitals alone. Where a k-point keeps fewer than another, as is usual in
a metal, the places that are left have the level NaN, are in no pair and are refused when asked for.

  * placeholders put in by hand, over an insulator (H2 beside a chain of He), a metal (Al) and a slab: every route;
  * another number at another k-point, against the same orbitals with a zero orbital in the place, at the highest level or
    above it. That has equal numbers and a number for every level, so the reader of the mean field hands it on as it is, and
    the integrals count the zero orbital as one: their BSE has excitations into it, taken out here. The functions over
    interpolation points read a zero orbital as none, so there both sides go the same way from that point on;
  * placeholders of pyscf itself, for which its threshold is raised. Skipped before 2.13, which makes none.

The plane-wave routes and those over interpolation points get a small mesh. pyscf's own for the He functions (exponent 13) has
about 160 x 160 x 80 = 2 million waves: the Fourier transforms of the orbital products on it take hours, and the interpolation
10 GB. Both sides of a comparison have the same mesh, so how well it represents the products does not matter here.
"""
import copy
import functools
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pyscf
import pytest
from pyscf.pbc import dft, gto, scf
from pyscf.pbc.dft.gen_grid import BeckeGrids
from pyscf.scf import hf as molecular_hf
from scipy.special import expit

from src.Base.numerical_flags import collecting
from src.Base.pyscf.kpoint_mean_field import PlaceholderLevelsDropped, without_placeholders
from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.fragments.checkpoint import PartitionCheckpoint
from src.fragments.kpoint_localization import KPointFragmentOrbitals, population_matrix
from src.fragments.kpoint_pairs import KPointCanonical, KPointPairs
from src.SingleReference.Periodic import pbc_quasiparticle_mu
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_casida import build_chi0_aux, build_static_W_all_Q, pair_energies
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic.pbc_head import DielectricHead, add_static_head
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, zero_transfer
from src.SingleReference.Periodic.pbc_isdf_gw import (fermi_surface_polarizability_q, matsubara_polarizability, qp_energy_thc,
                                                      self_energy_fit_ranges_k, self_energy_range_k, sigma_c_diag_thc,
                                                      sigma_c_matsubara_levels)
from src.SingleReference.Periodic.pbc_isdf_rpa import (chemical_potential, chemical_potential_from_mf,
                                                       polarizability_all_q_imaginary_time, polarizability_matsubara,
                                                       polarizability_q_frequency, rpa_ecorr_thc, rpa_ecorr_thc_streaming)
from src.SingleReference.Periodic.pbc_occupations import (check_occupation_monotonic, fermi_level, fermi_level_from_mf,
                                                          fermi_surface_pairs, fermi_width, has_fermi_surface,
                                                          split_transition_window,
                                                          transition_layout, transition_pairs, transition_window)
from src.SingleReference.Periodic.pbc_quasiparticle_mu import is_metal, quasiparticle_levels
from src.SingleReference.Periodic.pbc_rpa import (build_Pi_all, check_reference_filling, ri_rpa_ecorr,
                                                    ri_rpa_ecorr_from_dfints)
from src.SingleReference.Periodic.pbc_self_energy import (get_exchange_minus_vxc, qp_energy_g0w0, sigma_c_diag,
                                                          sigma_vertex_diag, solve_bse_all_q, solve_rpa_all_q,
                                                          spectral_sigma)
from src.SingleReference.Periodic.pbc_solvent_screening import (SlabDielectricEnvironment, build_dfintegrals_screened,
                                                                solvent_cohsex_kpts)

from tests.test_pbc_quasiparticle_mu import aluminium, closed_shell

pytestmark = [pytest.mark.filterwarnings('ignore::RuntimeWarning'),
              pytest.mark.filterwarnings('ignore::src.Base.pyscf.kpoint_mean_field.PlaceholderLevelsDropped')]
FRAGMENTS = [[0, 1], [2, 3]]
NOCC = 3
MESH, POINTS = [21, 21, 11], [45, 45, 23]


def without(mf, left_out):
    """(short, padded): `mf` without the orbital left_out[k] at every k-point, None for none; its arrays one shorter, and as
    long as before with a placeholder at the end. `short` holds lists where the numbers of orbitals differ."""
    short, padded = copy.copy(mf), copy.copy(mf)
    keep = [[n for n in range(len(e)) if n != out] for e, out in zip(mf.mo_energy, left_out)]
    arrays = [[np.asarray(x)[..., at] for x, at in zip(values, keep)] for values in (mf.mo_energy, mf.mo_coeff, mf.mo_occ)]
    pack = np.array if len({len(at) for at in keep}) == 1 else list
    short.mo_energy, short.mo_coeff, short.mo_occ = (pack(values) for values in arrays)
    size = len(mf.mo_energy[0])

    def filled_up(values, level):
        return np.array([np.concatenate([x, np.full(x.shape[:-1] + (size - x.shape[-1],), level)], axis=-1) for x in values])

    padded.mo_energy, padded.mo_coeff, padded.mo_occ = (
        filled_up(values, level) for values, level in zip(arrays, (1e30, 0.0, 0.0)))
    return short, padded


def with_a_level(padded, above=0.0):
    """`padded` with a level where it has a placeholder, `above` (Ha) the highest of its orbitals: equal numbers, and a zero
    orbital. It is empty. In a metal it has to lie so high that the Fermi function is zero there as well."""
    out, e = copy.copy(padded), np.asarray(padded.mo_energy)
    out.mo_energy = np.where(e < 1e20, e, e[e < 1e20].max() + above)
    return out


@functools.lru_cache(maxsize=None)
def insulator():
    """(the mean field, at each k-point the empty orbital that is least on the H2). The H2 is tilted, so that no two points of
    the grid are equivalent and the choice of interpolation points does not hang on rounding."""
    cell = gto.M(a=np.diag([6.0, 6.0, 3.0]), atom='H 0 0 0.2; H 0.2 0 0.9; He 3.0 0.1 0; He 3.1 0 1.5',
                 basis='gth-dzv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 2]), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    on_h2 = [np.diag(population_matrix(s, c, np.arange(4), 'symmetric')).real for s, c in zip(mf.get_ovlp(), mf.mo_coeff)]
    return mf, [NOCC + int(np.argmin(p[NOCC:])) for p in on_h2]


def thc(mf, **kw):
    return rpa_ecorr_thc(mf.cell, mf, alpha=8, mesh=POINTS, **kw)[0]


def fitted_levels(mf):
    d, x = PBCDFIntegrals.from_scf(mf.cell, mf), get_exchange_minus_vxc(mf)
    assert np.shape(x.value) == d.mo_energy.shape
    poles = solve_rpa_all_q(d)
    return [qp_energy_g0w0(d, poles, 1, n, exchange_minus_vxc=x[1, n])['qp'] for n in (NOCC - 1, NOCC)]


def exchange_of_a_hybrid(mf):
    """(value, shift) for PBE0 and the orbitals of `mf`: for Hartree-Fock itself both are zero."""
    ks = dft.KRKS(mf.cell, mf.kpts, xc='pbe0', exxdiv=None)
    ks.with_df, ks.grids = mf.with_df, BeckeGrids(mf.cell)
    ks.grids.level = 0
    ks.mo_energy, ks.mo_coeff, ks.mo_occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    x = get_exchange_minus_vxc(ks, exxdiv='ewald')
    assert min(np.nanmax(np.abs(part)) for part in (x.value, x.shift)) > 1e-2
    return np.array([x.value, x.shift])


def excitations(mf):
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    return np.concatenate([np.sort(energies.real) for energies, _, _ in solve_bse_all_q(d, build_static_W_all_Q(d), tda=True)])


def vertex_self_energy(mf):
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    W = build_static_W_all_Q(d)
    states = solve_bse_all_q(d, W, tda=True)
    return [sigma_vertex_diag(d, states, W, 1, n, d.mo_energy[1, n]) for n in (NOCC - 1, NOCC)]


def fragment_excitations(mf):
    pairs = KPointPairs.from_mf(mf, FRAGMENTS, floor=0.5)
    return np.linalg.eigvalsh(KPointBSE.from_integrals(PBCDFIntegrals.from_scf(mf.cell, mf), pairs).dense)


ROUTES = {
    'rpa_fitted': lambda mf: ri_rpa_ecorr_from_dfints(PBCDFIntegrals.from_scf(mf.cell, mf), nw=8),
    'rpa_own_kernel': lambda mf: ri_rpa_ecorr_from_dfints(build_dfintegrals_coulG(mf, mesh=MESH), nw=8),
    'rpa_plane_waves': lambda mf: ri_rpa_ecorr(mf, nw=8, mesh=MESH),
    'rpa_points_frequency': lambda mf: thc(mf, nw=8),
    'rpa_points_time': lambda mf: thc(mf, route='time'),
    'rpa_points_streaming': lambda mf: rpa_ecorr_thc_streaming(mf.cell, mf, alpha=8, nw=8, mesh=POINTS),
    'levels_points': lambda mf: qp_energy_thc(mf.cell, mf, alpha=8, mesh=POINTS, states=[NOCC - 1, NOCC], kn=1),
    'levels_fitted': fitted_levels,
    'exchange': exchange_of_a_hybrid,
    'chemical_potential': chemical_potential_from_mf,
    'vertex': vertex_self_energy,
    'bse': excitations,
    'bse_of_fragments': fragment_excitations,
}


@pytest.mark.parametrize('route', ROUTES)
def test_placeholders_are_no_orbitals(route):
    mf, out = insulator()
    short, padded = without(mf, out)
    results, said = [], []
    for one in (short, padded):
        flags = []
        with collecting(flags):
            results.append(np.asarray(ROUTES[route](one)))
        said.append('pbc_placeholder_levels' in {entry['flag'] for entry in flags})
    want, got = results
    assert said == [False, True]                    # some routes get the right number with the placeholders in, by zero orbitals
    print(f'{route}: largest difference {np.abs(got - want).max():.1e}')
    assert want.shape == got.shape and np.isfinite(want).all() and np.abs(want).max() < 100.0
    assert np.abs(got - want).max() < 1e-7
    assert np.shape(padded.mo_energy) == np.shape(mf.mo_energy) and np.max(padded.mo_energy) == 1e30      # left as it was


def fewer_at_the_first(kind='padded'):
    """The insulator with 7 orbitals at the first k-point and 8 at the second."""
    mf, out = insulator()
    return dict(zip(('short', 'padded'), without(mf, [out[0], None])))[kind]


@pytest.mark.parametrize('kind', ['short', 'padded'])
@pytest.mark.parametrize('route', [name for name in ROUTES if name != 'bse_of_fragments'])
def test_another_number_at_another_k_point(route, kind):
    one, level = fewer_at_the_first(kind), with_a_level(fewer_at_the_first())
    flags = []
    with collecting(flags):
        got = np.asarray(ROUTES[route](one))
    want = np.asarray(ROUTES[route](level))
    assert 'pbc_placeholder_levels' in {entry['flag'] for entry in flags}
    if route == 'exchange':                         # one entry for each level: the place says that it holds none
        assert np.argwhere(np.isnan(got)).tolist() == [[0, 0, 7], [1, 0, 7]]
        got, want = got[~np.isnan(got)], want[~np.isnan(got)]
    if route == 'bse':                              # the zero orbital couples to nothing: its excitations are level differences
        filled = level.mo_energy[:, :NOCC].ravel()
        assert len(want) == len(got) + len(filled)
        got, want = np.sort(np.concatenate([got, level.mo_energy.max() - filled])), np.sort(want)
    assert got.shape == want.shape and np.isfinite(got).all()
    print(f'{route}: largest difference {np.abs(got - want).max():.1e}')
    assert np.abs(got - want).max() < 1e-7


def test_a_place_without_an_orbital_is_refused_as_a_level():
    mf = fewer_at_the_first()
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    assert d.norb.tolist() == [7, 8] and np.argwhere(np.isnan(d.mo_energy)).tolist() == [[0, 7]]
    poles = solve_rpa_all_q(d)
    for ask in (lambda: qp_energy_g0w0(d, poles, 0, 7), lambda: sigma_c_diag(d, poles, 0, 7, 0.0),
                lambda: sigma_vertex_diag(d, poles, None, 0, 7, 0.0),
                lambda: get_exchange_minus_vxc(mf, kn=0, states=[7]),
                lambda: qp_energy_thc(mf.cell, mf, alpha=8, states=[2, 7], kn=0)):
        with pytest.raises(ValueError, match='no level 7 at k-point 0: the mean field keeps 7 orbitals'):
            ask()


@functools.lru_cache(maxsize=None)
def on_integrals():
    """(integrals with a place without an orbital, its static W, RPA states, excitons)."""
    mf = fewer_at_the_first()
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    W = build_static_W_all_Q(d)
    return d, W, solve_rpa_all_q(d), solve_bse_all_q(d, W, tda=True)


def with_flags(function, *args):
    flags = []
    with collecting(flags):
        out = np.asarray(function(*args))
    return out, [(entry['flag'], entry['message']) for entry in flags]


def energies_of(states):
    return np.concatenate([np.sort(energies.real) for energies, _, _ in states])


def of_fragment_pairs(e, f):
    d = on_integrals()[0]
    bse = KPointBSE.from_integrals(d, KPointPairs.from_mf(d.mf, FRAGMENTS, floor=0.5), energies=e)
    return np.concatenate([bse.eps.ravel(), bse.dense.ravel()])


def spectral_sum(e, f):
    d, _, poles, _ = on_integrals()
    return spectral_sigma(d, poles, 1, AT, lambda q, X, Y: (np.ones((X.shape[1], d.nmo)),) * 2, mo_energy=e, mo_occ=f)


AT = np.array([-0.3, 0.05, 0.4])
#: functions of integrals, with the levels and occupations of the caller
HANDED = {
    'rpa_energy': lambda e, f: ri_rpa_ecorr_from_dfints(on_integrals()[0], nw=8, mo_energy=e, mo_occ=f),
    'rpa_states': lambda e, f: energies_of(solve_rpa_all_q(on_integrals()[0], mo_energy=e, mo_occ=f)),
    'excitons': lambda e, f: energies_of(solve_bse_all_q(*on_integrals()[:2], mo_energy=e, mo_occ=f, tda=True)),
    'sigma_c': lambda e, f: sigma_c_diag(on_integrals()[0], on_integrals()[2], 1, NOCC, AT, mo_energy=e, mo_occ=f),
    'vertex': lambda e, f: sigma_vertex_diag(on_integrals()[0], on_integrals()[3], on_integrals()[1], 1, NOCC, AT, mo_energy=e,
                                             mo_occ=f),
    'quasiparticle': lambda e, f: qp_energy_g0w0(on_integrals()[0], on_integrals()[2], 1, NOCC, mo_energy=e, mo_occ=f)['qp'],
    'fragments': of_fragment_pairs,
}


@pytest.mark.parametrize('name', HANDED)
def test_levels_of_the_caller_say_nothing_about_a_place_without_an_orbital(name):
    """1e30 Ha, as pyscf has there, a number like any other, and the Fermi function of a level that is none."""
    d = on_integrals()[0]
    none = np.isnan(d.mo_energy)
    want, said = with_flags(HANDED[name], d.mo_energy, d.mo_occ)
    if name == 'fragments':
        assert np.isnan(want[:none.size]).tolist() == none.ravel().tolist() and np.isfinite(want[none.size:]).all()
    else:
        assert np.isfinite(want).all()
    for level, filling in ((1e30, 0.0), (0.0, np.nan)):
        got, flags = with_flags(HANDED[name], np.where(none, level, d.mo_energy), np.where(none, filling, d.mo_occ))
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-10)
        assert flags == said


@pytest.mark.parametrize('name', [*HANDED, 'spectral_sum'])
def test_a_level_of_the_caller_without_a_number_is_refused(name):
    d = on_integrals()[0]
    function = HANDED.get(name, spectral_sum)
    for k, n in ((1, 7), (0, 1)):                           # the last level, empty, and a filled one
        broken = d.mo_energy.copy()
        broken[k, n] = np.nan
        with pytest.raises(ValueError, match='a level that has an orbital is no number'):
            function(broken, d.mo_occ)
    if name != 'fragments':
        broken = d.mo_occ.copy()
        broken[1, 7] = np.nan
        with pytest.raises(ValueError, match='the occupation of a level that has an orbital is no number'):
            function(d.mo_energy, broken)
    with pytest.raises(ValueError, match='one number for each orbital of each k-point'):
        function(d.mo_energy[1], d.mo_occ)                  # the levels of one k-point


def test_integrals_refuse_a_level_without_a_number():
    d = on_integrals()[0]
    for k, n in ((1, 7), (0, 1)):
        broken = d.mo_energy.copy()
        broken[k, n] = np.nan
        with pytest.raises(ValueError, match='is no number'):
            PBCDFIntegrals(d.L, d.kconserv_pair, broken, d.mo_occ, d.kpts, cell=d.cell, mf=d.mf)


BETA, MU, KPLUS = 100.0, -0.005, np.array([[0, 1], [1, 0]])


def points_of_two_k_points(gap):
    """(X, V, levels, occupations): made-up orbitals at four points, the last place of the first k-point without one."""
    rng = np.random.default_rng(5)
    X = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(2)]
    X[0][:, 3] = 0.0
    V = [0.1 * a @ a.T for a in rng.normal(size=(2, 4, 4))]
    e = np.array([[-0.50, -0.30 if gap else -0.01, 0.40, np.nan], [-0.45, -0.32 if gap else 0.00, 0.50, 0.90]])
    f = np.array([[2.0, 2.0, 0.0, 0.0]] * 2) if gap else 2.0 * expit(-BETA * (np.where(np.isnan(e), 9.0, e) - MU))
    return X, V, e, f


def sigma_of_a_gap(X, V, e, f):
    _, _, levels, filled = points_of_two_k_points(True)
    ranges = self_energy_fit_ranges_k(levels, filled)
    w = gauss_legendre_grid(8, w0=0.5 * ranges[0][0])[0]
    Pi = [polarizability_q_frequency(X, levels, filled, KPLUS, q, w) for q in range(2)]
    tau = 0.5 * minimax_time_grid(6, *ranges[1])[0]
    return sigma_c_diag_thc(X, V, Pi, e, f, [2, 1, 1], 1, [1, 2], w, np.array([0.2, 1.0]), tau)


def sigma_of_a_metal(X, V, e, f):
    Pi = matsubara_polarizability(X, *points_of_two_k_points(False)[2:], KPLUS, BETA, 3.0)
    return sigma_c_matsubara_levels(X, V, Pi, e, f, [2, 1, 1], BETA, 3.0, [(0, 1), (1, 2)], mu=MU)[0]


#: functions of arrays over points, which have no integrals to say where an orbital is
POINT_ROUTES = {
    'frequency': lambda X, V, e, f: polarizability_q_frequency(X, e, f, KPLUS, 1, [0.1, 1.0]),
    'surface': lambda X, V, e, f: fermi_surface_polarizability_q(X, e, f, KPLUS, 0, BETA),
    'time': lambda X, V, e, f: polarizability_all_q_imaginary_time(X, e, f, TimeFrequencyGrid.ir(BETA, 2.5, statistics='boson'),
                                                                   [2, 1, 1], mu=MU),
    'matsubara': lambda X, V, e, f: polarizability_matsubara(X, V, e, f, BETA, MU, [2, 1, 1])[1],
    'sigma_of_a_gap': sigma_of_a_gap,
    'sigma_of_a_metal': sigma_of_a_metal,
}


@pytest.mark.parametrize('name', POINT_ROUTES)
def test_a_column_of_zeros_is_no_orbital_and_any_other_needs_a_level(name):
    X, V, e, f = points_of_two_k_points(name == 'sigma_of_a_gap')
    function, none = POINT_ROUTES[name], np.isnan(e)
    want = function(X, V, e, f)
    assert np.isfinite(want).all() and np.abs(want).max() > 0.0
    for there in (0.0, 5.0):                                # inside the range of the levels and beyond it
        got = function(X, V, np.where(none, there, e), np.where(none, np.nan, f))
        assert got.shape == want.shape and np.abs(got - want).max() < 1e-11 * np.abs(want).max()
    broken = e.copy()
    broken[1, 3] = np.nan
    with pytest.raises(ValueError, match='a level that has an orbital is no number'):
        function(X, V, broken, f)
    with pytest.raises(ValueError, match='one number for each orbital of each k-point'):
        function(X, V, e[1], f)


def test_the_plane_wave_polarizability_refuses_a_level_without_a_number():
    C, _, e, f = points_of_two_k_points(True)
    e[1, 3] = np.nan
    with pytest.raises(ValueError, match='a level that has an orbital is no number'):       # before it reads cell or fit
        build_Pi_all(None, None, np.array(C), e, f, np.zeros((2, 3)), None, [1.0])


def test_a_checkpoint_of_fragments_compares_the_levels_beside_a_place_without_one(tmp_path):
    levels = np.array([[-0.5, 0.2, np.nan], [-0.4, 0.3, 0.9]])
    checkpoint = PartitionCheckpoint(tmp_path)
    checkpoint.key, checkpoint.fingerprint = {}, dict(eps_qp=levels)
    checkpoint.save('sites', found=np.arange(3.0))
    np.testing.assert_array_equal(checkpoint.load('sites')['found'], np.arange(3.0))
    for k, n, value in ((1, 1, 0.8), (0, 2, 0.9), (1, 2, np.nan)):
        other = levels.copy()
        other[k, n] = value
        checkpoint.fingerprint = dict(eps_qp=other)
        assert checkpoint.load('sites') is None


def test_ranges_and_counts_read_no_place_without_an_orbital():
    """Partly filled levels of three k-points with 5, 4 and 3 orbitals."""
    mu, width, kept = 0.1, 0.05, [5, 4, 3]
    e = np.sort(np.random.default_rng(3).uniform(-0.6, 0.7, (3, 5)), axis=1)
    e[0, 4] = 1.4                                   # the highest level is empty
    f = 2.0 / (1.0 + np.exp((e - mu) / width))
    for k, n in enumerate(kept):
        e[k, n:], f[k, n:] = np.nan, 0.0
    flat, level = e[~np.isnan(e)], np.where(np.isnan(e), 1.4, e)
    electrons = f.sum() / 3
    assert abs(fermi_level(e, width, electrons) - mu) < 1e-9
    assert abs(fermi_width(e, f) - width) < 1e-6
    assert check_occupation_monotonic(e, np.where(np.isnan(e), 2.0, f)) == []
    for read in (transition_window, lambda x, y: split_transition_window(x, y > 1.0), chemical_potential,
                 self_energy_fit_ranges_k, lambda x, y: self_energy_range_k(x, y, 2.0)):
        np.testing.assert_allclose(np.ravel(read(e, f)), np.ravel(read(level, f)), rtol=1e-13)
    assert transition_window(e, f)[1] == pytest.approx(1.4 - flat.min(), abs=1e-13)
    one_count = np.array([[2.0, 0.0], [2.0, 0.0]])
    assert is_metal(np.array([[-1.0, 0.11], [-1.0, np.nan]]), one_count, mu, width)
    assert not is_metal(np.array([[-9.0, 9.0], [-9.0, np.nan]]), one_count, mu, width)
    for k1 in range(3):
        for k2 in range(3):
            listed = [transition_pairs(e, f, k1, k2),
                      fermi_surface_pairs(e, f, k1, k2, width, lambda *k: transition_pairs(e, f, *k))]
            assert len(listed[0][0]) == np.count_nonzero(f[k1, :kept[k1], None] - f[k2, None, :kept[k2]] > 1e-4)
            for m, n, *numbers in listed:
                assert m.max(initial=0) < kept[k1] and n.max(initial=0) < kept[k2] and np.isfinite(numbers).all()
    with pytest.raises(ValueError, match='counts as equal'):
        check_reference_filling(np.array([[0.0, 0.0], [0.0, np.nan]]), one_count)
    d, broken = SimpleNamespace(mo_energy=e, mo_occ=f, nkpts=3), e.copy()
    broken[0, 0] = np.nan
    assert transition_layout(d, [0, 1, 2], level)[2] == transition_layout(d, [0, 1, 2])[2]
    with pytest.raises(ValueError, match='is no number'):
        transition_layout(d, [0, 1, 2], broken)
    there = ~np.isnan(e)
    for left in (np.nan, 1e30):
        whole = SimpleNamespace(mo_energy=np.where(there, e, left), mo_coeff=np.ones((3, 5, 5)) * there[:, None, :],
                                mo_occ=f)
        assert np.isnan(without_placeholders(whole).mo_energy).tolist() == (~there).tolist()
    mf = SimpleNamespace(mo_energy=broken, mo_coeff=whole.mo_coeff, mo_occ=f)
    with pytest.raises(ValueError, match='is no number'):
        without_placeholders(mf)


def test_the_plane_wave_elements_of_the_head_follow_the_pairs():
    mf = fewer_at_the_first()
    level, elements = with_a_level(mf), []
    for one in (mf, level):
        head = DielectricHead.__new__(DielectricHead)       # its fit needs a larger mesh of k-points
        d = head.dfints = PBCDFIntegrals.from_scf(one.cell, one)
        head.coulomb = {1: 1.0}
        elements.append(head._plane_wave_ov(1, d.kpts[1] - d.kpts[0], d.mf.mo_coeff))
        assert len(elements[-1]) == len(pair_energies(d, d.kconserv_pair[1], d.mo_energy))
    got, want = elements                                    # want has the pairs from k-point 1 into the zero orbital as well
    into = np.zeros((2, NOCC, 5), dtype=bool)
    into[1, :, 4] = True
    assert np.abs(want[into.ravel()]).max() == 0.0
    assert np.abs(got - want[~into.ravel()]).max() < 1e-12


def test_the_static_head_acts_on_orbitals_alone():
    mf = fewer_at_the_first()
    d = PBCDFIntegrals.from_scf(mf.cell, mf)
    zero = zero_transfer(d)
    grown, _ = add_static_head(d, [np.eye(L.shape[1]) for L in d.L], -0.1, 0.3)
    row = grown.L[zero][:, -1]
    want = np.array([np.diag(~np.isnan(e)) for e in d.mo_energy]) * np.sqrt(2 * 0.3)
    assert grown.norb.tolist() == [7, 8] and np.abs(row - want).max() < 1e-14


def test_the_fragments_take_every_k_point_on_its_own():
    """The bands of the fragments, and the BSE of their pairs: no orbital may be a placeholder, which has no norm."""
    short, padded = fewer_at_the_first('short'), fewer_at_the_first()
    want, got = (KPointFragmentOrbitals.from_mf(m, FRAGMENTS, 'all', floor=0.5) for m in (short, padded))
    np.testing.assert_array_equal(got.counts(), want.counts())
    assert got.counts().sum(axis=(1, 2)).tolist() == [7, 8]
    for k, s in enumerate(padded.get_ovlp()):
        c = got.orbitals(k, 0, 1)
        assert np.abs(c.conj().T @ s @ c - np.eye(c.shape[1])).max() < 1e-7
    d = PBCDFIntegrals.from_scf(padded.cell, padded)
    for source in (padded, d.mf):                           # d.mf has been filled up already
        pairs = KPointPairs.from_mf(source, FRAGMENTS, floor=0.5)
        assert pairs.shapes == [(3, 4), (3, 5)]
        bse = KPointBSE.from_integrals(d, pairs)
        energies = solve_bse_all_q(d, build_static_W_all_Q(d), tda=True)[0][0].real     # the same pairs, not localized
        assert len(energies) == 27 and np.abs(np.linalg.eigvalsh(bse.dense) - np.sort(energies)).max() < 1e-7
        assert np.isfinite(KPointCanonical(pairs, bse.eps).diagonal()).all()


@pytest.mark.parametrize('route', ['thc', 'gdf'])
def test_the_levels_of_a_metal(route):
    mf = closed_shell()
    top = [len(e) - 1 for e in mf.mo_energy]
    assert max(np.asarray(mf.mo_occ)[:, -1]) < 1e-10
    short, padded = without(mf, top)
    assert abs(fermi_level_from_mf(padded) - fermi_level_from_mf(short)) < 1e-12
    points = dict(alpha=8) if route == 'thc' else {}
    want, got = (quasiparticle_levels(m, {0: [0, 1]}, route=route, **points) for m in (short, padded))
    print(f'{route}: mu {got.mu:.8f}, {want.mu:.8f}')
    assert abs(got.mu - want.mu) < 1e-6
    np.testing.assert_allclose(got.energies, want.energies, rtol=0.0, atol=1e-6)
    assert 'pbc_placeholder_levels' in {entry['flag'] for entry in got.numerical_flags}
    assert 'pbc_placeholder_levels' not in {entry['flag'] for entry in want.numerical_flags}
    with pytest.raises(ValueError, match='one number for each level'):      # one for each place of pyscf's arrays
        quasiparticle_levels(padded, {0: [0]}, route=route, exchange_minus_vxc=np.zeros(np.shape(padded.mo_energy)), **points)


@pytest.mark.parametrize('route', ['thc', 'gdf'])
def test_the_levels_of_a_metal_with_another_number_at_another_k_point(monkeypatch, route):
    """The zero orbital in the reference has no self-energy, and an orbital without one no continued fraction: it gets a tiny
    smooth one.

    What the two sides must share is the self-energy on the imaginary axis, and it has the tight bar. The fitted route solves
    a larger pair problem in the reference, with pairs that couple to nothing, so its last digits differ, and with them
    perhaps a frequency of the sampling. The continuation magnifies that for a level far from the Fermi level, so the levels
    of this route have a wide bar."""
    mf = closed_shell()
    padded = without(mf, [None] + [len(e) - 1 for e in mf.mo_energy[1:]])[1]
    level = with_a_level(padded)
    assert abs(fermi_level_from_mf(padded) - fermi_level_from_mf(level)) < 1e-12
    points = dict(alpha=8) if route == 'thc' else {}
    own, seen = pbc_quasiparticle_mu.ROUTES[route], []

    def sigma_of_the_orbitals(one, levels, beta, mu, *rest):
        there = np.array([np.any(one.mo_coeff[k][:, n]) for k, n in levels])
        found, w = own(one, [level for level, orbital in zip(levels, there) if orbital], beta, mu, *rest)
        seen.append(([levels[i] for i in np.flatnonzero(~there)], found, w))
        sigma = np.tile(1e-9 * np.log(10.0 - mu - 1j * w), (len(levels), 1))
        sigma[there] = found
        return sigma, w

    monkeypatch.setitem(pbc_quasiparticle_mu.ROUTES, route, sigma_of_the_orbitals)
    got, want = (quasiparticle_levels(m, {0: [0, 1], 1: [0]}, route=route, **points) for m in (padded, level))
    (left_out, a, w), (zero, b, v) = seen
    assert left_out == [] and zero == [(1, 3), (2, 3)]
    same, i, j = np.intersect1d(w, v, return_indices=True)
    off = np.abs(a[:, i] - b[:, j]).max()
    print(f'{route}: mu {got.mu:.8f}, {want.mu:.8f}; self-energy at {len(same)} common frequencies of {len(w)} and {len(v)}: '
          f'largest difference {off:.1e}; levels: {np.abs(got.energies - want.energies)}, they hang on the continuation by '
          f'{got.continuation}')
    assert len(same) > 0.8 * max(len(w), len(v)) and off < 1e-9
    assert abs(got.mu - want.mu) < 1e-6
    np.testing.assert_allclose(got.energies, want.energies, rtol=0.0, atol=1e-6 if route == 'thc' else 1e-4)
    assert 'pbc_placeholder_levels' in {entry['flag'] for entry in got.numerical_flags}
    with pytest.raises(ValueError, match='no level 3 at k-point 1: the mean field keeps 3 orbitals'):
        quasiparticle_levels(padded, {1: [3]}, route=route, **points)


def test_the_static_screening_of_a_metal_with_another_number_at_another_k_point():
    """Levels at the Fermi level are partly filled here, and their pairs of equal filling respond, if the occupations are a
    Fermi function. An empty level at the highest one would break that: the smearing reaches there."""
    mf = aluminium()
    padded = without(mf, [None] + [len(e) - 1 for e in mf.mo_energy[1:]])[1]
    got, want = (PBCDFIntegrals.from_scf(m.cell, m) for m in (padded, with_a_level(padded, above=1.0)))
    assert got.norb.tolist() == [4, 3, 3, 3, 3] and has_fermi_surface(got.mo_occ)
    highest = np.nanmax(got.mo_energy) - fermi_level_from_mf(padded)
    print(f'highest level {highest:.4f} Ha above the Fermi level, filled with {2.0 * expit(-highest / mf.sigma):.1e}')
    screened, unmoved = [], got.kconserv_pair[zero_transfer(got)]
    for d in (got, want):
        flags = []
        with collecting(flags):
            screened.append(build_static_W_all_Q(d))
        assert 'pbc_fermi_surface_term_missing' not in {entry['flag'] for entry in flags}
        # beside zero frequency the pairs of equal filling do not respond
        at_zero, beside = (build_chi0_aux(d, unmoved, w) for w in (0.0, 1e-8))
        term = np.linalg.norm(beside - at_zero, 2)
        print(f'Fermi-surface term of the polarizability: {term:.4f}')
        assert term > 0.02
    for a, b in zip(*screened):
        assert np.isfinite(a).all() and np.abs(a - b).max() < 1e-9
    none = np.isnan(got.mo_energy)                          # an empty level at the bottom of the band is no Fermi function
    level = np.where(none, np.nanmin(got.mo_energy), got.mo_energy)
    for filling in (0.0, np.nan):
        handed = dict(mo_energy=level, mo_occ=np.where(none, filling, got.mo_occ))
        a, b = (build_chi0_aux(got, unmoved, 0.0, **kw) for kw in (handed, {}))
        assert np.abs(a - b).max() < 1e-11
        for a, b in zip(build_static_W_all_Q(got, **handed), screened[0]):
            assert np.abs(a - b).max() < 1e-11


def test_occupations_of_the_caller_say_nothing_about_a_place_without_an_orbital():
    """A metal whose occupations are rounded, so no Fermi function: the flag of what is missing then reads the largest of
    them, and the self-energy all."""
    mf = aluminium()
    padded = without(mf, [None] + [len(e) - 1 for e in mf.mo_energy[1:]])[1]
    d = PBCDFIntegrals.from_scf(padded.cell, padded)
    f, none = np.round(d.mo_occ, 3), np.isnan(d.mo_energy)
    assert has_fermi_surface(f)
    states = solve_rpa_all_q(d, mo_occ=f)
    want, said = with_flags(lambda: sigma_c_diag(d, states, 1, 1, AT, mo_occ=f))
    got, flags = with_flags(lambda: sigma_c_diag(d, states, 1, 1, AT, mo_occ=np.where(none, np.nan, f)))
    assert 'pbc_thermal_bosons_missing' in [name for name, _ in said] and flags == said
    assert np.isfinite(want).all() and np.abs(got - want).max() < 1e-11


def test_the_rpa_of_a_metal_with_another_number_at_another_k_point():
    mf = closed_shell()
    padded = without(mf, [None] + [len(e) - 1 for e in mf.mo_energy[1:]])[1]
    for route in ('rpa_fitted', 'rpa_points_frequency', 'rpa_points_time'):
        want, got = (ROUTES[route](m) for m in (with_a_level(padded), padded))
        assert -2.0 < got < 0.0 and abs(got - want) < 1e-7


def test_the_integrals_of_a_slab_in_an_environment():
    """Orthonormal orbitals without a mean field: the builder reads no more of one."""
    cell = gto.M(atom='H 0 0 -0.37; H 0 0 0.37', a=np.diag([4.0, 4.0, 24.0]), basis='gth-szv', pseudo='gth-pade',
                 dimension=2, mesh=[13, 13, 72], verbose=0)
    kpts = cell.make_kpts([2, 2, 1])
    orbitals = []
    for s in cell.pbc_intor('int1e_ovlp', kpts=kpts):
        e, u = np.linalg.eigh(s)
        orbitals.append((u * e ** -0.5)[:, ::-1])               # the bonding one first
    mf = SimpleNamespace(cell=cell, kpts=kpts, mo_coeff=np.array(orbitals), mo_energy=np.tile([-0.5, 0.4], (4, 1)),
                         mo_occ=np.tile([2.0, 0.0], (4, 1)))
    env = SlabDielectricEnvironment(cell, solvent='water', z_center=0.0, z_half_width=4.0)
    short, padded = without(mf, [1] * 4)
    want, got = (build_dfintegrals_screened(m, env) for m in (short, padded))
    assert got.nmo == 1 and np.max(got.mo_energy) < 0.0
    assert max(np.abs(a - b).max() for a, b in zip(got.L, want.L)) < 1e-10

    whole, some = (build_dfintegrals_screened(m, env) for m in (mf, without(mf, [1, None, 1, 1])[1]))
    there = ~np.isnan(some.mo_energy)
    assert there.tolist() == [[True, False], [True, True], [True, False], [True, False]]
    for q, (a, b) in enumerate(zip(some.L, whole.L)):
        for k in range(4):
            both = there[k][:, None] & there[some.kconserv_pair[q, k]]
            assert np.abs(a[k] - np.where(both, b[k], 0.0)).max() < 1e-10
    shifts = np.array([np.diag(x) for x in solvent_cohsex_kpts(some, some)])
    np.testing.assert_array_equal(np.isnan(shifts), ~there)


def test_a_mean_field_without_placeholders_is_handed_on_as_it_is():
    mf, out = insulator()
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('error', PlaceholderLevelsDropped)
        assert without_placeholders(mf) is mf and without_placeholders(mf, unequal='lists') is mf
        short = without(mf, out)[0]
        assert without_placeholders(short) is short
    assert flags == []


def test_it_is_said_once_and_kept_in_every_record():
    mf, out = insulator()
    padded, records = without(mf, out)[1], ([], [])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        for record in records:
            with collecting(record):
                reduced = without_placeholders(padded)
    assert [w.category for w in seen] == [PlaceholderLevelsDropped]
    assert records[0] == records[1] and [entry['flag'] for entry in records[0]] == ['pbc_placeholder_levels']
    assert '2 levels' in records[0][0]['message'] and '1 at k-point 0, 1 at k-point 1' in records[0][0]['message']
    assert without_placeholders(reduced) is reduced and reduced.with_df is padded.with_df
    fewer, record = fewer_at_the_first(), []
    filled_up = without_placeholders(fewer)
    with collecting(record):
        assert without_placeholders(filled_up) is filled_up         # what was filled up says nothing again
    assert record == [] and [len(e) for e in without_placeholders(filled_up, unequal='lists').mo_energy] == [7, 8]
    padded.mo_energy = padded.mo_energy.copy()                  # levels of another run
    with pytest.warns(PlaceholderLevelsDropped):
        without_placeholders(padded)


@pytest.mark.skipif(tuple(int(n) for n in pyscf.__version__.split('.')[:2]) < (2, 13),
                    reason='pyscf before 2.13 makes no placeholder levels')
@pytest.mark.parametrize('same_number', [True, False])
def test_the_placeholders_of_pyscf(monkeypatch, same_number):
    """Silicon on 3x1x1 with pyscf's threshold raised above the lowest overlap eigenvalue, of every k-point or of some."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575', basis='gth-szv',
                 pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None).density_fit()
    values = np.array([np.linalg.eigvalsh(s)[:2] for s in mf.get_ovlp()])
    lowest, second = values.T
    assert lowest.max() < second.min() and lowest.max() - lowest.min() > 1e-3
    threshold = 0.5 * (lowest.max() + (second if same_number else lowest).min())
    monkeypatch.setattr(molecular_hf, 'overlap_zero_eigenvalue_threshold', threshold)
    mf.kernel()
    assert mf.converged and np.max(mf.mo_energy) == 1e30
    if not same_number:
        assert len({int(np.sum(e < 1e20)) for e in mf.mo_energy}) > 1
        for route in ('rpa_fitted', 'rpa_plane_waves'):
            want, got = (ROUTES[route](m) for m in (with_a_level(mf), mf))
            assert -2.0 < got < -1e-3 and abs(got - want) < 1e-7
        return
    short = copy.copy(mf)
    short.mo_energy, short.mo_coeff, short.mo_occ = (
        np.ascontiguousarray(np.asarray(x)[..., :7]) for x in (mf.mo_energy, mf.mo_coeff, mf.mo_occ))
    for route in ('rpa_fitted', 'rpa_plane_waves', 'bse'):
        want, got = np.asarray(ROUTES[route](short)), np.asarray(ROUTES[route](mf))
        assert np.isfinite(want).all() and np.abs(got - want).max() < 1e-7
    assert -1.0 < ROUTES['rpa_fitted'](mf) < -1e-3


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v', '-s']))
