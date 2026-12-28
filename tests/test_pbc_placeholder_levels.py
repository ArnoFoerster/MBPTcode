"""Mean fields in which pyscf dropped combinations of a nearly dependent basis.

pyscf from 2.13 on keeps the shape of its arrays then: the free places hold levels of 1e30 Ha with zero orbitals. Every
one-shot route has to give what it gives for the kept orbitals alone. Where a k-point keeps fewer than another, as is usual in
a metal, the places that are left have the level NaN, are in no pair and are refused when asked for.

  * placeholders put in by hand, over an insulator (H2 beside a chain of He), a metal (Al) and a slab: every route;
  * another number at another k-point, against the same orbitals with a zero orbital in the place, at the highest level or
    above it. That has equal numbers and a number for every level, so the reader of the mean field hands it on as it is, and
    the integrals count the zero orbital as one: their BSE has excitations into it, taken out here. The functions over
    interpolation points read a zero orbital as none, so there both sides go the same way from that point on;
  * the quasiparticle Hamiltonian and the matrices behind it, whose rows and columns are NaN in such a place;
  * the BSE that acts on vectors, over points and from integrals, and with the states of a quasiparticle Hamiltonian;
  * the diabats of a molecule from all bands;
  * the velocities at the Fermi surface, and the average of W around q = 0 of a metal slab from points and from integrals;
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
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.scf import hf as molecular_hf
from scipy.special import expit

from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.kpoint_mean_field import PlaceholderLevelsDropped, without_placeholders
from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.fragments.checkpoint import PartitionCheckpoint
from src.fragments.kpoint_localization import KPointFragmentOrbitals, population_matrix
from src.fragments.kpoint_pairs import KPointCanonical, KPointPairs
from src.fragments.metal_diabats import MolecularOrbitals, metal_diabats, molecular_pairs
from src.SingleReference.Periodic import pbc_qp_hamiltonian, pbc_quasiparticle_mu, pbc_slab_metal
from src.SingleReference.Periodic.pbc_bse_action import quasiparticle_states, refuse_broken_time_reversal, static_interaction
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_casida import build_chi0_aux, build_static_W_all_Q, pair_energies
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic.pbc_fermi_velocity import fermi_surface_motion, motion_of_mean_field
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
from src.SingleReference.Periodic.pbc_qp_hamiltonian import quasiparticle_hamiltonian
from src.SingleReference.Periodic.pbc_quasiparticle_mu import is_metal, levels_there, quasiparticle_levels
from src.SingleReference.Periodic.pbc_rpa import (build_Pi_all, check_reference_filling, ri_rpa_ecorr,
                                                    ri_rpa_ecorr_from_dfints)
from src.SingleReference.Periodic.pbc_self_energy import (exchange_minus_vxc_matrix, get_exchange_minus_vxc, qp_energy_g0w0,
                                                          sigma_c_diag, sigma_c_matrix, sigma_vertex_diag, solve_bse_all_q,
                                                          solve_rpa_all_q, spectral_sigma)
from src.SingleReference.Periodic.pbc_slab_limit import make_coulG_slab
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


def hybrid(mf):
    """PBE0 with the orbitals of `mf`: for Hartree-Fock itself Sigma_x - v_xc is zero."""
    ks = dft.KRKS(mf.cell, mf.kpts, xc='pbe0', exxdiv=None)
    ks.with_df, ks.grids = mf.with_df, BeckeGrids(mf.cell)
    ks.grids.level = 0
    ks.mo_energy, ks.mo_coeff, ks.mo_occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    return ks


def exchange_of_a_hybrid(mf):
    """(value, shift)"""
    x = get_exchange_minus_vxc(hybrid(mf), exxdiv='ewald')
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


def test_an_element_between_bands_without_an_orbital_is_refused():
    X, V, e, f = points_of_two_k_points(False)
    Pi = matsubara_polarizability(X, e, f, KPLUS, BETA, 3.0)
    for pair in ((0, 1, 3), (0, 3, 1)):
        with pytest.raises(ValueError, match='no level 3 at k-point 0'):
            sigma_c_matsubara_levels(X, V, Pi, e, f, [2, 1, 1], BETA, 3.0, [(1, 0)], mu=MU, pairs=[(1, 0, 1), pair])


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

    def sigma_of_the_orbitals(one, levels, beta, mu, *rest, **kw):
        there = np.array([np.any(one.mo_coeff[k][:, n]) for k, n in levels])
        found, w = own(one, [level for level, orbital in zip(levels, there) if orbital], beta, mu, *rest, **kw)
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


def in_the_places(matrix, there):
    """`matrix` (nmo, nmo) of one k-point between its orbitals; the rows and columns of the other places have to be NaN."""
    assert np.isnan(matrix[~there]).all() and np.isnan(matrix[:, ~there]).all()
    return matrix[np.ix_(there, there)]


def test_the_matrices_between_bands_with_another_number_at_another_k_point():
    mf, there = fewer_at_the_first(), np.arange(8) < 7
    level, freq = with_a_level(mf), 1j * AT
    (d, poles), (whole, more) = ((x, solve_rpa_all_q(x)) for x in (PBCDFIntegrals.from_scf(m.cell, m) for m in (mf, level)))
    for k in range(2):
        got, want = sigma_c_matrix(d, poles, k, freq, eta=0.0), sigma_c_matrix(whole, more, k, freq, eta=0.0)
        for a, b in zip(got, want):
            at = there if k == 0 else np.ones(8, dtype=bool)
            assert np.abs(in_the_places(a, at) - b[np.ix_(at, at)]).max() < 1e-9 and np.abs(b).max() > 1e-3
    with pytest.raises(ValueError, match='no level 7 at k-point 0'):
        sigma_c_matrix(d, poles, 0, freq, bands=[2, 7], eta=0.0)

    got, want = (exchange_minus_vxc_matrix(hybrid(m), exxdiv='ewald') for m in (mf, level))
    of_levels = exchange_of_a_hybrid(mf)
    for a, b, diagonal in zip((got.value, got.shift), (want.value, want.shift), of_levels):
        np.testing.assert_allclose(np.einsum('knn->kn', a).real, diagonal, rtol=0.0, atol=1e-9)     # NaN in the same places
        assert np.abs(in_the_places(a[0], there) - b[0][:7, :7]).max() < 1e-7 and np.abs(a[1] - b[1]).max() < 1e-7


@pytest.mark.parametrize('kind, route', [('gap', 'thc'), ('gap', 'gdf'), ('metal', 'thc')])
def test_the_hamiltonian_with_another_number_at_another_k_point(monkeypatch, kind, route):
    """Against a zero orbital in the place, 1 Ha above every level: equal levels are turned among each other, and it is to be in no such
    set. The reference takes the self-energies of the mean field with fewer orbitals, since the
    continuation magnifies rounding, and a tiny smooth one for the zero orbital. What is left is how the Hamiltonian is put
    together. Its own self-energies are compared on the imaginary axis from the poles; the points read a zero orbital as none."""
    if kind == 'gap':
        padded, routes = fewer_at_the_first(), pbc_qp_hamiltonian.GAP_ROUTES
        points = dict(alpha=8, mesh=POINTS) if route == 'thc' else {}
    else:
        mf = closed_shell()
        padded = without(mf, [None] + [len(e) - 1 for e in mf.mo_energy[1:]])[1]
        routes, points = pbc_quasiparticle_mu.ROUTES, dict(alpha=8)
    own, seen = routes[route], []

    def of_the_first(one, *args, **kw):
        if not seen:
            seen.append(own(one, *args, **kw))
            return seen[0]
        first, w, matrix = seen[0]
        there = np.array([np.any(one.mo_coeff[k][:, n]) for k, n in levels_there(one.mo_energy)])
        at_mu = np.nan_to_num(matrix.at_mu)
        assert there.sum() == len(first) < len(there)
        if route == 'gdf':
            sigma, v, between = own(one, *args, **kw)
            off = max(np.abs(sigma[there] - first).max(), np.abs(between.at_mu - at_mu).max(), np.abs(sigma[~there]).max())
            print(f'self-energies on the imaginary axis differ by {off:.1e}')
            assert np.array_equal(w, v) and off < 1e-9
        sigma = np.tile(1e-9 * np.log(10.0 - 1j * w), (len(there), 1))
        sigma[there] = first
        return sigma, w, matrix._replace(at_mu=at_mu)

    monkeypatch.setitem(routes, route, of_the_first)
    level, there = with_a_level(padded, above=1.0), np.asarray(padded.mo_energy) < 1e20
    got, want = (quasiparticle_hamiltonian(m, route=route, **points) for m in (padded, level))
    print(f'mu {got.mu:.8f}, {want.mu:.8f}')
    assert abs(got.mu - want.mu) < 1e-6
    for name in ('energies', 'spread'):
        assert np.array_equal(np.isnan(getattr(got, name)), ~there) and np.isfinite(getattr(want, name)).all()
    assert np.isnan(got.weights[~there]).all() and np.isnan(got.continuation[~there]).all()
    assert np.abs(got.energies - want.energies)[there].max() < 1e-6
    for k, at in enumerate(there):
        for name in ('matrix', 'at_own_energy'):
            a, b = in_the_places(getattr(got, name)[k], at), getattr(want, name)[k][np.ix_(at, at)]
            assert np.abs(a - b).max() < 1e-6
        assert at.all() or np.abs(want.matrix[k][~at][:, at]).max() < 1e-12
    in_ao = got.in_ao()
    assert np.isfinite(in_ao).all() and np.abs(in_ao - want.in_ao()).max() < 1e-5
    assert 'pbc_placeholder_levels' in {entry['flag'] for entry in got.numerical_flags}


def paired_metal():
    """Aluminium with the complex conjugates of the orbitals at k as those at -k, so that leaving out one of two equal levels
    leaves out the same state at both."""
    mf = copy.copy(aluminium())
    e, c, f = (np.array(x) for x in (mf.mo_energy, mf.mo_coeff, mf.mo_occ))
    for k, m in enumerate(conj_mapping(mf.cell, mf.kpts)):
        if m > k:
            e[m], c[m], f[m] = e[k], c[k].conj(), f[k]
    mf.mo_energy, mf.mo_coeff, mf.mo_occ = e, c, f
    return mf


def metal_with_fewer():
    """Aluminium on 5x1x1 with 4 orbitals at the first k-point and 3 at the others, and the same with an empty zero orbital."""
    mf = paired_metal()
    padded = without(mf, [None] + [len(e) - 1 for e in mf.mo_energy[1:]])[1]
    return padded, with_a_level(padded, above=1.0)


def pairs_of(mf):
    """[(k, i, a)] in the order of the vectors of the BSE."""
    nk = len(mf.mo_energy)
    layout = transition_layout(SimpleNamespace(nkpts=nk, mo_energy=mf.mo_energy, mo_occ=mf.mo_occ), np.arange(nk))[0]
    return [(k, int(i), int(a)) for k, (holes, electrons, *_) in enumerate(layout) for i, a in zip(holes, electrons)]


@pytest.mark.parametrize('kind, source', [('gap', 'points'), ('gap', 'integrals'), ('metal', 'points')])
def test_the_bse_on_vectors_with_another_number_at_another_k_point(kind, source):
    """The pairs into the zero orbital of the reference couple to nothing and are left out of its vectors."""
    if kind == 'gap':
        both, where = (fewer_at_the_first(), with_a_level(fewer_at_the_first())), dict(alpha=8, mesh=POINTS)
    else:
        both, where = metal_with_fewer(), dict(alpha=8)
    actions = []
    for mf in both:
        if source == 'points':
            actions.append(KPointBSE.from_points(static_interaction(mf, **where)).action)
        else:
            settings = Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': 20})
            d = PBCDFIntegrals.from_scf(mf.cell, mf)
            actions.append(KPointBSE.from_integrals(d, matrix_free=True, numerics=settings).action)
    fewer, more = actions
    listed = pairs_of(both[1])
    place = [listed.index(pair) for pair in pairs_of(without_placeholders(both[0]))]
    assert fewer.npair == len(place) < more.npair == len(listed)
    rng = np.random.default_rng(1)
    x, y = (rng.normal(size=(fewer.npair, 2)) + 1j * rng.normal(size=(fewer.npair, 2)) for _ in range(2))
    padded = np.zeros((2, more.npair, 2), complex)
    padded[:, place] = x, y
    for a, b in zip(fewer.full(x, y), more.full(*padded)):
        print(f'{kind}, {source}: largest difference {np.abs(a - b[place]).max():.1e} of {np.abs(b).max():.1e}')
        assert np.abs(a - b[place]).max() < 1e-7
        assert np.abs(np.delete(b, place, axis=0)).max() < 1e-7


def test_localized_pairs_on_vectors_with_another_number_at_another_k_point():
    """Localizing the orbitals leaves the excitations of all pairs as they are."""
    mf = fewer_at_the_first()
    interaction, d = static_interaction(mf, alpha=8, mesh=POINTS), PBCDFIntegrals.from_scf(mf.cell, mf)
    pairs = KPointPairs.from_mf(mf, FRAGMENTS, floor=0.5)
    settings = Numerics(pbc_dlin={'per_orbital': 8, 'points_per_orbital': 20})
    for build in (lambda own, **kw: KPointBSE.from_points(interaction, own, **kw),
                  lambda own, **kw: KPointBSE.from_integrals(d, own, matrix_free=True, numerics=settings, **kw)):
        energies = []
        for own in (None, pairs):
            bse = build(own)
            assert bse.dim == 27
            energies.append(np.linalg.eigvalsh(bse.apply(np.eye(27))))
        assert np.abs(energies[0] - energies[1]).max() < 1e-7
        assert build(pairs, tda=False).apply(np.eye(54)).shape == (54, 54)              # the full problem is not refused

    broken = interaction.mf.mo_energy.copy()
    broken[1, 7] = np.nan
    for own in (None, pairs):
        with pytest.raises(ValueError, match='a level that has an orbital is no number'):
            KPointBSE.from_points(interaction, own, energies=broken)


def test_the_states_of_a_hamiltonian_with_another_number_at_another_k_point():
    mf = fewer_at_the_first()
    own, rng = without_placeholders(mf), np.random.default_rng(4)
    v = rng.normal(size=(8, 8))                             # both k-points are their own inverse: real between the functions
    change = np.array([c.conj().T @ (0.005 * (v + v.T)) @ c for c in own.mo_coeff])
    matrix = np.array([np.diag(e) + x for e, x in zip(own.mo_energy, change)])
    none = np.isnan(own.mo_energy)
    matrix[none[:, :, None] | none[:, None, :]] = np.nan
    h = SimpleNamespace(matrix=matrix, mu=0.1, mo_coeff=own.mo_coeff, continuation=np.where(none, np.nan, 0.0))
    states = quasiparticle_states(mf, h)
    assert np.array_equal(np.isnan(states.mo_energy), none) and np.array_equal(states.mo_occ, own.mo_occ)
    for k, s in enumerate(mf.get_ovlp()):
        at = ~none[k]
        c, before = states.mo_coeff[k], own.mo_coeff[k][:, at]
        assert np.abs(c.conj().T @ s @ c - np.diag(at)).max() < 1e-10
        rebuilt = (c[:, at] * (states.mo_energy[k, at] - 0.1)) @ c[:, at].conj().T
        assert np.abs(rebuilt - before @ matrix[k][np.ix_(at, at)] @ before.conj().T).max() < 1e-6
    interaction = static_interaction(mf, alpha=8, mesh=POINTS)
    energies = []
    for pairs in (None, KPointPairs.from_mf(states, FRAGMENTS, floor=0.5)):
        energies.append(np.linalg.eigvalsh(KPointBSE.from_points(interaction, pairs, states).apply(np.eye(27))))
    assert np.abs(energies[0] - energies[1]).max() < 1e-7

    mf = metal_with_fewer()[0]
    own = without_placeholders(mf)
    none = np.isnan(own.mo_energy)
    h = SimpleNamespace(matrix=np.array([np.diag(e) for e in own.mo_energy]), mu=0.0, mo_coeff=own.mo_coeff,
                        continuation=np.zeros(none.shape))
    states = quasiparticle_states(mf, h)
    np.testing.assert_allclose(states.mo_energy, own.mo_energy, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(states.mo_occ, own.mo_occ, rtol=0.0, atol=1e-4)
    refuse_broken_time_reversal(mf, np.where(none, 1e30, own.mo_energy))
    one = without(paired_metal(), [None, 3, None, None, None])[1]                   # and none missing at -k
    with pytest.raises(ValueError, match='complex conjugates of those at k'):
        refuse_broken_time_reversal(one, without_placeholders(one).mo_energy)
    e = without_placeholders(one).mo_energy                 # also where the continuation is said to explain any difference
    h = SimpleNamespace(matrix=np.array([np.diag(x) for x in e]), mu=0.0, mo_coeff=without_placeholders(one).mo_coeff,
                        continuation=np.full(e.shape, np.inf))
    with pytest.raises(ValueError, match='another number of orbitals at k than at -k'):
        quasiparticle_states(one, h)


def test_all_pairs_need_no_partner_at_minus_k():
    """The Tamm-Dancoff problem of all pairs has no time reversal in it: a k-point that keeps fewer orbitals than -k is taken."""
    mf = without(paired_metal(), [None, 3, None, None, None])[1]
    bse = KPointBSE.from_points(static_interaction(mf, alpha=8))
    assert bse.time_reversal is False and bse.dim == len(pairs_of(without_placeholders(mf)))
    assert np.isfinite(bse.apply(np.eye(bse.dim)[:, :2])).all()


def test_the_diabats_of_a_molecule_with_another_number_at_another_k_point():
    """The orbitals of the molecule against the same built in the atomic orbitals, from the bands that are there. For filled and
    empty bands the square of the norm of a pair is the mean of n_h (1 - n_e), if its bands are those of the operator. A mean field with
    one array for each k-point, of its own length, gives the same."""
    short, padded = fewer_at_the_first('short'), fewer_at_the_first()
    orbitals = MolecularOrbitals.from_mf(padded, FRAGMENTS, floor=0.5)
    w = orbitals.coefficients
    assert w.shape == (2, 8, 4) and np.abs(w[0, 7]).max() == 0.0
    of_lists = MolecularOrbitals.from_mf(short, FRAGMENTS, floor=0.5)
    assert of_lists.coefficients.shape == w.shape and np.abs(of_lists.coefficients[0, 7]).max() == 0.0
    for name in ('levels', 'filling'):
        assert np.abs(getattr(of_lists, name) - getattr(orbitals, name)).max() < 1e-9
    h, filling = [], []
    for k, s in enumerate(short.get_ovlp()):
        c = short.mo_coeff[k]
        own = c @ w[k, :c.shape[1]]
        assert np.abs(own.conj().T @ s @ own - np.eye(4)).max() < 1e-7
        h.append(own.conj().T @ (s @ (c * short.mo_energy[k]) @ c.conj().T @ s) @ own)
        filling.append(np.diag(own.conj().T @ (s @ (c * short.mo_occ[k] / 2.0) @ c.conj().T @ s) @ own).real)
    assert np.abs(np.mean(h, axis=0) - np.diag(orbitals.levels)).max() < 1e-7
    assert np.abs(np.array(filling) - orbitals.filling).max() < 1e-7

    bse = KPointBSE.from_points(static_interaction(padded, alpha=8, mesh=POINTS))
    pairs = molecular_pairs(orbitals, bse.pairs.transitions, progress=None)
    assert np.abs(pairs.norms ** 2 - pairs.blocking).max() < 1e-7 and pairs.norms.max() > 0.5
    found = metal_diabats(bse, orbitals, pairs, 2)
    assert np.abs(np.diag(found.p.conj().T @ bse.apply(found.p)).real - found.energies).max() < 1e-7
    assert np.linalg.eigvalsh(bse.apply(np.eye(bse.dim)))[0] <= found.energies[0] + 1e-9

    own = without_placeholders(padded)
    localized = KPointFragmentOrbitals.from_mf(padded, FRAGMENTS, 'all', floor=0.5)
    for k, n, refused in ((0, 7, False), (0, 6, True)):
        levels = own.mo_energy.copy()
        levels[k, n] = np.nan
        build = functools.partial(MolecularOrbitals.from_localized, localized, padded.get_ovlp(), np.arange(4), levels,
                                  np.where(np.isnan(own.mo_energy), np.nan, own.mo_occ))
        if refused:
            with pytest.raises(ValueError, match='a level that has an orbital is no number'):
                build()
        else:
            again = build()
            assert np.abs(again.levels - orbitals.levels).max() < 1e-7 and np.abs(again.filling - orbitals.filling).max() < 1e-7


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


def test_the_velocities_of_free_electrons_without_a_level_far_up():
    """Plane waves and a flat level 5 Ha up that nothing couples to, in a basis that mixes them all. Left out at some k-points it changes no
    other level, and neither the Drude weight. The levels of the whole basis would hold it."""
    b, T = 2.0 * np.pi / 5.4, 0.01
    G = b * np.array([(i, j, 0) for i in range(-1, 2) for j in range(-1, 2)], dtype=float)
    mix = np.eye(10) + 0.1 * np.random.default_rng(2).normal(size=(10, 10))
    kpts = b / 4.0 * np.array([(i, j, 0) for i in range(4) for j in range(4)], dtype=float)

    def bare(k):
        return np.append(0.5 * ((k + G) ** 2).sum(axis=1), 5.0)

    def matrices(ks):
        return np.array([mix.T @ (bare(k)[:, None] * mix) for k in ks]), np.array([mix.T @ mix] * len(ks))

    def waves(ks, q):
        return np.array([mix.T @ mix] * len(ks))

    order = [np.argsort(bare(k)) for k in kpts]
    e = np.array([bare(k)[at] for k, at in zip(kpts, order)])
    C = np.array([np.linalg.inv(mix)[:, at] for at in order])
    assert np.all(e[:, -1] == 5.0)
    whole = fermi_surface_motion(matrices, waves, kpts, e, C, 0.25, T)
    some, less = e.copy(), C.copy()
    some[::3, -1], less[::3, :, -1] = np.nan, 0.0
    got = fermi_surface_motion(matrices, waves, kpts, some, less, 0.25, T)
    print(f'Drude weight {got.drude:.6f} and {whole.drude:.6f}, of the levels alone {got.drude_levels:.6f}')
    assert np.abs(got.speed2 - whole.speed2).max() < 1e-8 and whole.speed2.max() > 1.0
    assert np.abs(got.response - whole.response).max() < 1e-9 and np.abs(got.static - whole.static).max() < 1e-9
    assert got.drude == pytest.approx(whole.drude, rel=1e-5) and got.drude_levels == pytest.approx(whole.drude_levels, rel=1e-8)
    short = fermi_surface_motion(matrices, waves, kpts, e[:, :-1], C[:, :, :-1], 0.25, T)       # left out at every k-point, and no place for it
    assert np.abs(short.speed2 - whole.speed2[:, :-1]).max() < 1e-8 and short.drude == pytest.approx(whole.drude, rel=1e-5)
    densities = [np.einsum('mn,ml,ln->n', x.conj(), mix.T @ mix, x) for x in got.mo_coeff]
    assert np.abs(np.array(densities) - ~np.isnan(some)).max() < 1e-10


@functools.lru_cache(maxsize=None)
def slab_with_fewer():
    """(short, padded, level): a layer of lithium with 9 orbitals at the first of 3x3 k-points and 8 at the others, in arrays of their own
    length and with placeholders, and the same with an empty zero orbital. The highest level lies more than an Hartree up, where the
    Fermi function is zero."""
    cell = gto.M(atom='Li 0 0 0', a=np.diag([6.2, 6.2, 24.0]), unit='B', basis='gth-dzv', pseudo='gth-pade', dimension=2, spin=None,
                 verbose=0, precision=1e-8)
    mf = scf.addons.smearing_(dft.KRKS(cell, cell.make_kpts([3, 3, 1]), xc='lda,vwn').density_fit(), sigma=0.01, method='fermi')
    mf.conv_tol = 1e-9
    mf.kernel()
    assert mf.converged and mf.mo_energy[0].shape == (9,) and max(f[-1] for f in mf.mo_occ) < 1e-12
    short, padded = without(mf, [None] + [8] * 8)
    return short, padded, with_a_level(padded)


SLAB_POINTS = dict(alpha=8, mesh=[21, 21, 81])


def test_the_average_of_a_metal_slab_with_another_number_at_another_k_point(monkeypatch):
    """The velocities of the two agree, not the Drude weight: its part from the curvature of the bands has the coupling to the level that one of
    them leaves out. So both take one here, and what is made of it agrees. For the velocities the zero orbital lies apart from every level, so
    that it is in no multiplet. Arrays of another length at another k-point give what placeholders give."""
    short, padded, level = slab_with_fewer()
    kernel = make_coulG_slab(padded.cell, [3, 3, 1])
    slab, other = pbc_slab_metal.metal_slab(padded, kernel), motion_of_mean_field(with_a_level(padded, above=0.01))
    motion, of_lists = slab.motion, pbc_slab_metal.metal_slab(short, kernel).motion
    for name in ('speed2', 'response', 'static'):
        assert np.abs(getattr(of_lists, name) - getattr(motion, name)).max() < 1e-7
    print(f'Drude weight {motion.drude:.4f}, with the level left out {other.drude:.4f}; of the levels {motion.drude_levels:.4f}')
    assert all(np.isfinite(x).all() for x in (*motion.mo_coeff, motion.speed2, motion.response, motion.static, motion.drude))
    assert not motion.speed2[1:, 8].any() and not np.any([c[:, 8] for c in motion.mo_coeff[1:]])
    assert np.abs(motion.speed2[:, :8] - other.speed2[:, :8]).max() < 1e-7
    assert motion.drude_levels == pytest.approx(other.drude_levels, rel=1e-7)

    monkeypatch.setattr(pbc_slab_metal, 'motion_of_mean_field', lambda mf: motion)
    points = [static_interaction(m, coulG_fn=kernel, head=True, **SLAB_POINTS) for m in (padded, level)]
    integrals = [build_dfintegrals_coulG(m, kernel, mesh=SLAB_POINTS['mesh']) for m in (padded, level)]
    fitted = [pbc_slab_metal.metal_slab(d.mf, kernel).static_on_integrals(d) for d in integrals]
    for a, b in ([x.w[0] for x in points], fitted):
        assert np.isfinite(a).all() and np.abs(a - b).max() < 1e-7 * np.abs(b).max()
    bse = KPointBSE.from_integrals(integrals[0], spin='triplet', head=True)
    assert np.isfinite(bse.dense).all()


@pytest.mark.parametrize('route', ['thc', 'gdf'])
def test_the_self_energy_of_a_metal_slab_with_another_number_at_another_k_point(monkeypatch, route):
    """Between all bands, with the average at zero transfer, on the imaginary axis."""
    padded, level = (copy.copy(m) for m in slab_with_fewer()[1:])
    kernel, motion = make_coulG_slab(padded.cell, [3, 3, 1]), motion_of_mean_field(padded)
    monkeypatch.setattr(pbc_slab_metal, 'motion_of_mean_field', lambda mf: motion)
    if route == 'gdf':                                  # this route makes its integrals on the mesh of the cell
        padded.cell = level.cell = build_dfintegrals_coulG(padded, kernel, mesh=SLAB_POINTS['mesh']).cell
    points = SLAB_POINTS if route == 'thc' else {}
    padded = without_placeholders(padded)
    asked, found = levels_there(padded.mo_energy), []
    for m in (padded, level):
        beta, mu, slab = pbc_quasiparticle_mu.start_from_metal(m, route, kernel, True, 'slab')
        found.append(pbc_quasiparticle_mu.ROUTES[route](m, asked, beta, mu, kernel, points, pairs=[], slab=slab))
    (a, w, one), (b, v, two) = found
    same, i, j = np.intersect1d(w, v, return_indices=True)
    there = ~np.isnan(padded.mo_energy)
    both = there[:, :, None] & there[:, None, :]
    off, between = np.abs(a[:, i] - b[:, j]).max(), np.abs((one.at_mu - two.at_mu)[:, both]).max()
    print(f'{route}: self-energy off by {off:.1e} Ha at {len(same)} common frequencies of {len(w)}, between the bands by {between:.1e}')
    assert len(asked) == 73 and np.isfinite(a).all() and len(same) > 0.8 * max(len(w), len(v))
    assert off < 1e-8 and between < 1e-8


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
