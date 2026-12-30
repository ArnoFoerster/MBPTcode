"""The q -> 0 head of the screened interaction in one-shot G0W0 and in the BSE with k-points.

  * the spectral self-energy with its head is that of the first step of k-point scGW, which has it from the imaginary axis
    in Bloch atomic orbitals, for a cubic, a tetragonal and a hexagonal crystal;
  * both routes over interpolation points, on the minimax grid and on the Matsubara points, give the head and the levels of
    the spectral route;
  * the head closes the gap that the Madelung constant of the exchange opened, by part of that constant;
  * a quasiparticle whose weight poles of negative residue lift above 1 is not given up for a satellite;
  * in the BSE the head is one constant on the diagonal of A; with it, and with the Madelung constant in the levels, a crystal
    of atoms far apart has the matrix without both, but for the little that its atoms screen;
  * a mesh too coarse for the fit, whose eps^-1(q -> 0) leaves (0, 1), is refused by every route;
  * without the Madelung constant in the exchange, or on a metal, the head is refused.
"""
import dataclasses
import functools
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf

from src.Base.numerical_flags import collecting

from src.Base.numerics.constants import HARTREE_TO_EV, IR_EPS, PBC_SCGW_HEAD_SHELLS
from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.SingleReference.Periodic import pbc_isdf_gw as gw
from src.SingleReference.Periodic import pbc_isdf_rpa as rpa_points
from src.SingleReference.Periodic import pbc_head, pbc_scgw_sigma
from src.SingleReference.Periodic import pbc_self_energy as pse
from src.SingleReference.Periodic.pbc_head import PolarizabilityHead, one_shot_head, with_static_head
from src.SingleReference.Periodic.pbc_casida import build_bse_matrices, build_static_W_all_Q
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_dlin import KPointDlinGWGammaInf
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, zero_transfer
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_occupations import stacked_Lw
from src.SingleReference.Periodic.pbc_scgw import ir_pair, scgw_k
from src.SingleReference.Periodic.pbc_scgw_sigma import (KPointDFScreening, gw_self_energy_k,
                                                         reference_greens_function_k)

FCC = np.ones((3, 3)) - np.eye(3)
HELIUM = dict(atom='He 0 0 0', basis='gth-dzvp', pseudo='gth-pade')
CRYSTALS = {
    'silicon': (dict(a=2.715 * FCC, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575', basis='gth-szv', pseudo='gth-pade'), (2, 2, 1)),
    'diamond': (dict(a=1.7834 * FCC, atom='C 0 0 0; C 0.8917 0.8917 0.8917', basis='gth-szv', pseudo='gth-pade'), (2, 2, 1)),
    'three in a row': (dict(a=1.7834 * FCC, atom='C 0 0 0; C 0.8917 0.8917 0.8917', basis='gth-szv', pseudo='gth-pade'),
                       (3, 1, 1)),
    'atoms far apart': (dict(a=8.0 * np.eye(3), **HELIUM), (2, 2, 2)),
    'tetragonal': (dict(a=np.diag([3.5, 3.5, 3.2]), atom='H 0 0 0; Li 0 0 1.6', basis='gth-szv', pseudo='gth-pade'), (2, 1, 2)),
    'hexagonal': (dict(a=[[3.189, 0.0, 0.0], [-1.5945, 1.5945 * np.sqrt(3.0), 0.0], [0.0, 0.0, 5.185]], **HELIUM), (2, 2, 2))}


@functools.lru_cache(maxsize=None)
def solved(name, exxdiv='ewald'):
    """(mean field, integrals, RPA excitations of every transfer) of a crystal, density-fitted Hartree-Fock."""
    atoms, mesh = CRYSTALS[name]
    cell = gto.M(verbose=0, **atoms)
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=exxdiv).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    d = PBCDFIntegrals.from_scf(cell, mf)
    return mf, d, pse.solve_rpa_all_q(d)


def middle_of_the_gap(d):
    n = d.nocc[0]
    return 0.5 * (d.mo_energy[:, n - 1].max() + d.mo_energy[:, n].min())


def body(d, rpa, k, n, z):
    """Sigma_c of level n at k without the head, at the complex frequencies z, summed over its poles."""
    out = np.zeros(len(z), dtype=complex)
    for q, (Omega, X, Y) in enumerate(rpa):
        km = d.kpoint_minus_q(q, k)
        rho = stacked_Lw(d, d.kconserv_pair[q])[0] @ (X + Y)
        a = np.abs(rho.T @ d.Lblock(k, km)[:, n, :]) ** 2 / d.nkpts ** 2
        pole = d.mo_energy[km] - np.where(d.mo_occ[km] > 1.0, 1.0, -1.0) * Omega[:, None]
        out += np.sum(a / (z[:, None, None] - pole), axis=(1, 2))
    return out


@pytest.mark.parametrize('name', ['silicon', 'three in a row', 'tetragonal', 'hexagonal'])
def test_the_self_energy_is_that_of_the_first_step_of_scgw(name):
    mf, d, rpa = solved(name)
    mu, e, C = middle_of_the_gap(d), d.mo_energy, np.asarray(mf.mo_coeff)
    grid = ir_pair(300.0, 3.0 * np.abs(e - mu).max(), IR_EPS)
    sigma = gw_self_energy_k(grid, KPointDFScreening(mf, head=True), reference_greens_function_k(grid, e, C, mu), head=True)
    head, z = one_shot_head(d, 'ewald'), 1j * grid.iw['fermion'] + mu
    poles = head.poles(rpa)
    for k in range(d.nkpts):
        want = np.einsum('mp,wmn,np->wp', C[k].conj(), grid.to_matsubara(sigma[k], 'fermion'), C[k], optimize=True)
        for n in range(d.nmo):
            at_zero = head.level_self_energy(poles, e[k, n], d.mo_occ[k, n], z, 0.0)
            off = np.abs(body(d, rpa, k, n, z) + at_zero - want[:, n]).max()
            size = np.abs(at_zero).max()
            print(f'{name}, k {k} level {n}: head {size:.3e}, difference {off:.1e} Ha')
            assert off < min(1e-6, 1e-3 * size)                          # the head itself to a thousandth, however small it is


def test_the_head_closes_part_of_the_gap():
    """In first order by Z times the Madelung constant of the bare minus that of the screened interaction, half of it at
    either edge; the levels solve the equation with the head."""
    _, d, rpa = solved('silicon')
    head, n = one_shot_head(d, 'ewald'), d.nocc[0]
    most = 0.5 * (head.madelung - head.static_limit()[1])
    for level, up in ((n - 1, 1.0), (n, -1.0)):
        bare, got = (pse.qp_energy_g0w0(d, rpa, 0, level, head=on) for on in (False, True))
        moved = up * (got['qp'] - bare['qp'])
        print(f'level {level}: moved by {moved:.5f} Ha of {most:.5f}, Z {bare["Z"]:.3f} -> {got["Z"]:.3f}')
        assert 0.3 * most < moved < most and got['quasiparticle']
        x = got['qp']
        assert bare['eps_inverse'] is None and abs(got['eps_inverse'] - head.static_limit()[0]) < 1e-9
        assert abs(x - d.mo_energy[0, level] - pse.sigma_c_diag(d, rpa, 0, level, x, head=head)) < 1e-8


def test_a_quasiparticle_of_weight_above_one_is_no_satellite(monkeypatch):
    """A pole of negative residue below the level lifts its weight to about 1.1; a weak pole above it makes a satellite of a
    weight that is valid and small. The excitations themselves are switched off."""
    _, d, rpa = solved('diamond')
    level, residue, at = d.mo_energy[0, 0], np.array([-0.009, 0.002]), d.mo_energy[0, 0] + np.array([-0.3, 0.205])

    def model(poles, e, occupation, freq, eta):
        x = np.asarray(freq)[:, None] - at
        return (x / (x ** 2 + eta ** 2)) @ residue

    monkeypatch.setattr(pse, 'one_shot_head', lambda *a: SimpleNamespace(
        poles=lambda excitons: None, inverse_at_zero=lambda excitons: 0.5, level_self_energy=model))
    silent = [(Omega, 0.0 * X, 0.0 * Y) for Omega, X, Y in rpa]
    with pytest.warns(RuntimeWarning, match=r'outside \(0, 1\]'):
        got = pse.qp_energy_g0w0(d, silent, 0, 0, head=True)
    print(f'root {got["qp"] - level:.5f} Ha from the level, Z {got["Z"]:.4f}, all {got["all_roots"]}')
    assert any(0.01 < z < 0.1 for _, z in got['all_roots'])
    assert 1.05 < got['Z'] < 1.2 and abs(got['qp'] - level + 0.0435) < 1e-3 and got['quasiparticle']


@pytest.fixture
def too_coarse(monkeypatch):
    """Call it with a module: the fit it takes there overshoots, as on a mesh too coarse for it, to an eps^-1 below zero."""
    def spoil(module):
        fit = module.head_limit

        def overshooting(*args):
            limit = fit(*args)
            return dataclasses.replace(limit, average=10.0 * limit.average)

        monkeypatch.setattr(module, 'head_limit', overshooting)
    return spoil


def test_the_spectral_route_refuses_a_mesh_too_coarse_for_the_fit(too_coarse):
    _, d, rpa = solved('silicon')
    too_coarse(pbc_head)
    with pytest.raises(RuntimeError, match='too coarse'):
        pse.qp_energy_g0w0(d, rpa, 0, 0, head=True)
    with pytest.raises(RuntimeError, match='too coarse'):
        pse.sigma_c_diag(d, rpa, 0, 0, 0.0, head=one_shot_head(d, 'ewald'))


def test_the_head_is_refused_where_it_does_not_belong():
    mf, d, rpa = solved('silicon')
    x = pse.get_exchange_minus_vxc(mf)
    with pytest.raises(ValueError, match='screens the exchange head'):
        pse.qp_energy_g0w0(d, rpa, 0, 0, exchange_minus_vxc=x[0, 0], head=True)
    _, none, states = solved('silicon', None)
    for exchange in (None, pse.get_exchange_minus_vxc(none.mf, exxdiv='ewald')[0, 0]):
        with pytest.raises(ValueError, match="'ewald'"):
            pse.qp_energy_g0w0(none, states, 0, 0, exchange_minus_vxc=exchange, head=True)
    kernel = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=d.cell, mf=mf)
    kernel.coulG_fn = lambda cell, q, Gv: np.ones(len(Gv))
    with pytest.raises(ValueError, match='kernel of your own'):
        pse.qp_energy_g0w0(kernel, rpa, 0, 0, head=True)
    for settings, text in ((dict(), 'screens the exchange head'), (dict(exchange_minus_vxc=x[0, [0]]), 'screens the exchange'),
                           (dict(coulG_fn=kernel.coulG_fn), 'kernel of your own')):
        with pytest.raises(ValueError, match=text):
            gw.qp_energy_thc(d.cell, mf, alpha=8, states=[0], head=True, **settings)


# --- over interpolation points ----------------------------------------------

@functools.lru_cache(maxsize=None)
def interpolated(name):
    """What the two routes over interpolation points take, and the head they use."""
    mf, d, _ = solved(name)
    X, V, _ = build_isdf_kpts(d.cell, [np.asarray(c) for c in mf.mo_coeff], d.kpts, 12 * d.nmo)
    head = PolarizabilityHead(d.cell, d.kpts, mf.mo_coeff, d.mo_occ, d.kconserv_pair, PBC_SCGW_HEAD_SHELLS)

    def Pi(freqs, on):
        return lambda q: rpa_points.polarizability_q_frequency(X, d.mo_energy, d.mo_occ, d.kconserv_pair, q, freqs,
                                                               plane_wave=head.plane_wave(q) if on else None)

    return X, V, head, Pi


def test_the_plane_wave_is_made_from_the_orbitals():
    _, d, _ = solved('three in a row')
    X, _, head, _ = interpolated('three in a row')
    q, k = head.used[0], 1
    p = head.plane_wave(q)
    B, _ = rpa_points.pair_factor_q(X, d.mo_energy, d.mo_occ, d.kconserv_pair, q, k, plane_wave=p)
    n = d.nocc[k]
    assert np.array_equal(B[:-1], rpa_points.pair_factor_q(X, d.mo_energy, d.mo_occ, d.kconserv_pair, q, k)[0])
    assert np.abs(B[-1] - np.sqrt(2.0) * p[k][:n, n:].ravel()).max() < 1e-14
    spectral = one_shot_head(d, 'ewald')
    ov = np.concatenate([p[k][:n, n:].ravel() for k in range(d.nkpts)]) * np.sqrt(head.coulomb[q])
    assert np.abs(ov - spectral.amplitude[q]).max() < 1e-12


@pytest.mark.parametrize('name', ['diamond', 'three in a row', 'tetragonal', 'hexagonal'])
def test_the_head_over_interpolation_points_is_the_spectral_one(name):
    _, d, rpa = solved(name)
    _, V, head, Pi = interpolated(name)
    freqs = np.array([0.0, 0.3, 1.0, 4.0])
    Omega, a = one_shot_head(d, 'ewald').poles(rpa)
    want = -2.0 * np.sum(a * Omega / (freqs[:, None] ** 2 + Omega ** 2), axis=1)
    got = sum(gw._screened_and_head(V[q], Pi(freqs, True)(q), q, head)[1] for q in head.used)
    print(f'{name}: head {want} Ha, difference {np.abs(got - want).max():.1e}')
    assert np.abs(got - want).max() < 5e-5


@pytest.mark.parametrize('name', ['diamond', 'three in a row'])
def test_both_grids_give_the_head_of_the_self_energy(name):
    """What the self-energy of either route gains by the head, against its poles."""
    _, d, rpa = solved(name)
    X, V, head, Pi = interpolated(name)
    e, f, mu, kmesh, k = d.mo_energy, d.mo_occ, middle_of_the_gap(d), CRYSTALS[name][1], 1
    states, spectral = [d.nocc[k] - 1, d.nocc[k]], one_shot_head(d, 'ewald')
    poles = spectral.poles(rpa)
    rW, rS = gw.self_energy_fit_ranges_k(e, f, mu)
    inner, tau = gauss_legendre_grid(64, w0=0.5 * rW[0])[0], 0.5 * minimax_time_grid(18, *rS)[0]
    outer = np.array([-2.0, -0.4, 0.4, 2.0])
    beta = 300.0
    top = gw.self_energy_range_k(e, f, rW[1], mu)
    bosonic = gw.bosonic_sampling(beta, top)
    found = {}
    for on in (False, True):
        term = head if on else None
        found['minimax', on] = gw.sigma_c_diag_thc(X, V, Pi(inner, on), e, f, kmesh, k, states, inner, outer, tau, mu=mu,
                                                   ranges=(rW, rS), head=term)
        found['matsubara', on], fermionic = gw.sigma_c_matsubara_thc(X, V, Pi(bosonic, on), e, f, kmesh, beta, top, k, states,
                                                                     mu=mu, head=term)
    for grid, w in (('minimax', outer), ('matsubara', fermionic)):
        for i, n in enumerate(states):
            want = spectral.level_self_energy(poles, e[k, n], f[k, n], mu + 1j * w, 0.0)
            off = np.abs(found[grid, True][i] - found[grid, False][i] - want).max()
            print(f'{name}, {grid}, level {n}: head {np.abs(want).max():.3e}, difference {off:.1e} Ha')
            assert off < 5e-5


@pytest.mark.parametrize('name', ['diamond', 'three in a row'])
def test_the_levels_of_the_two_routes_agree(name):
    mf, d, rpa = solved(name)
    k = 1
    states = [d.nocc[k] - 1, d.nocc[k]]
    want = [pse.qp_energy_g0w0(d, rpa, k, n, head=True)['qp'] for n in states]
    got, diag = gw.qp_energy_thc(d.cell, mf, 12 * d.nmo, states=states, kn=k, ntau=18, exxdiv='ewald', head=True,
                                 return_diagnostics=True)
    assert abs(diag['eps_inverse'] - one_shot_head(d, 'ewald').static_limit()[0]) < 1e-3
    print(f'{name}: interpolated minus spectral {(got - want) * HARTREE_TO_EV} eV')
    assert np.abs(got - want).max() * HARTREE_TO_EV < 3e-3


def test_the_driver_on_the_matsubara_points_has_the_head():
    """Levels of an insulator from the finite-temperature route. The continuation from few Matsubara points is the loosest
    part of it, so the bar is that of the two grids without the head; the head itself is more than five times as large."""
    mf, d, rpa = solved('diamond')
    k = 1
    states = [d.nocc[k] - 1, d.nocc[k]]
    want, bare = (np.array([pse.qp_energy_g0w0(d, rpa, k, n, head=on)['qp'] for n in states]) for on in (True, False))
    got, diag = gw.qp_energy_thc(d.cell, mf, 12 * d.nmo, states=states, kn=k, beta=300.0, exxdiv='ewald', head=True,
                                 return_diagnostics=True)
    print(f'Matsubara minus spectral {(got - want) * HARTREE_TO_EV} eV, head {(want - bare) * HARTREE_TO_EV} eV, '
          f'eps^-1 {diag["eps_inverse"]:.4f}')
    assert diag['route'] == 'matsubara' and np.abs(want - bare).min() * HARTREE_TO_EV > 0.5
    assert np.abs(got - want).max() * HARTREE_TO_EV < 0.1


def test_a_metal_has_no_head_over_interpolation_points():
    """One level more filled at one k-point, occupations of 2 and 0 alone; then two levels partly filled."""
    mf, d, _ = solved('diamond')
    n = d.nocc[0]
    for filling, text in (([2.0, 2.0], 'depending on the k-point'), ([1.9, 0.1], 'partly filled')):
        occ = d.mo_occ.copy()
        occ[0, n - 1:n + 1] = filling
        with pytest.raises(ValueError, match=text):
            PolarizabilityHead(d.cell, d.kpts, mf.mo_coeff, occ, d.kconserv_pair, PBC_SCGW_HEAD_SHELLS)


@pytest.mark.parametrize('beta', [None, 300.0])
def test_both_grids_refuse_a_mesh_too_coarse_for_the_fit(too_coarse, beta):
    mf, d, _ = solved('diamond')
    too_coarse(pbc_head)
    with pytest.raises(RuntimeError, match='too coarse'):
        gw.qp_energy_thc(d.cell, mf, 12 * d.nmo, states=[0], beta=beta, exxdiv='ewald', head=True)


def test_a_weight_above_one_after_the_continuation():
    """The model of the test above on the imaginary axis, four points for a rational function of four parameters."""
    level, residue = -0.5, np.array([-0.009, 0.002])
    z = 0.05 + level + 1j * np.array([0.1, 0.4, 1.0, 3.0])
    sigma = np.sum(residue / (z[:, None] - level - np.array([-0.3, 0.205])), axis=1)
    with pytest.warns(RuntimeWarning, match=r'outside \(0, 1\]'):
        root = gw._level_with_signed_weights(np.array([level]), 0, 0.0, z, sigma)
    assert abs(root - level + 0.0430937) < 1e-6


# --- the BSE ----------------------------------------------------------------

@pytest.mark.parametrize('name', ['silicon', 'tetragonal'])
def test_the_head_is_a_constant_on_the_diagonal_of_the_bse(name):
    _, d, _ = solved(name)
    head, W = one_shot_head(d, 'ewald'), build_static_W_all_Q(d)
    grown, screening, eps_inverse = with_static_head(d, W, head)
    static = head.static_limit()[1]
    print(f'{name}: eps^-1 {eps_inverse:.4f}, head {static:.5f} Ha of {head.madelung:.5f}')
    for q in (zero_transfer(d), 1):
        (A, B), (A_head, B_head) = (build_bse_matrices(*x) for x in ((d, q, W), (grown, q, screening)))
        assert np.abs(A_head - (A - static * np.eye(len(A)))).max() < 1e-12
        assert np.abs(B_head - B).max() < 1e-12


def pairs_of_bands(mf, d):
    """The pairs of the operator as they are, complex: what the operator asks of `KPointPairs`."""
    return SimpleNamespace(shapes=[(int(n), d.nmo - int(n)) for n in d.nocc], mo_coeff=mf.mo_coeff, nocc=int(d.nocc.sum()),
                           nvir=int((d.nmo - d.nocc).sum()), n_ov=int((d.nocc * (d.nmo - d.nocc)).sum()), real_matrix=lambda a: a,
                           against_time_reversal=np.zeros_like)


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_operator_takes_the_head_and_the_levels_that_belong_to_it(spin):
    mf, d, _ = solved('silicon')
    head, pairs, zero = one_shot_head(d, 'ewald'), pairs_of_bands(mf, d), zero_transfer(d)
    flags = []
    with collecting(flags):
        got = KPointBSE.from_integrals(d, pairs, spin=spin, head=True)
    assert not flags and np.array_equal(got.eps, d.mo_energy)
    bare = KPointBSE.from_integrals(d, pairs, spin=spin, energies=d.mo_energy, screening=build_static_W_all_Q(d)).dense
    assert np.abs(got.dense - (bare - head.static_limit()[1] * np.eye(len(bare)))).max() < 1e-12
    assert zero == 0
    with pytest.raises(ValueError, match='leave `screening` out'):
        KPointBSE.from_integrals(d, pairs, head=True, screening=build_static_W_all_Q(d))
    without, none, _ = solved('silicon', None)
    with pytest.raises(ValueError, match="needs one made with exxdiv='ewald'"):
        KPointBSE.from_integrals(none, pairs_of_bands(without, none), head=True)


def test_the_bse_and_the_vertex_refuse_a_mesh_too_coarse_for_the_fit(too_coarse):
    mf, d, _ = solved('silicon')
    too_coarse(pbc_head)
    for call in (lambda: KPointBSE.from_integrals(d, pairs_of_bands(mf, d), head=True),
                 lambda: KPointDlinGWGammaInf(mf, head=True)):
        with pytest.raises(RuntimeError, match='too coarse'):
            call()


def test_atoms_far_apart_need_neither_constant():
    """Levels with the Madelung constant and W with its head, against levels without the constant and W without a head."""
    mf, d, _ = solved('atoms far apart')
    head, pairs = one_shot_head(d, 'ewald'), pairs_of_bands(mf, d)
    got, bare = (KPointBSE.from_integrals(d, pairs, head=on).dense for on in (True, False))
    eps_inverse, static = head.static_limit()
    print(f'eps^-1 {eps_inverse:.5f}, constant {head.madelung:.5f} Ha, left {head.madelung - static:.2e} Ha')
    assert 0.98 < eps_inverse < 1.0
    assert np.abs(got - bare - (head.madelung - static) * np.eye(len(bare))).max() < 1e-9


def test_integrals_that_hold_the_head_are_not_warned_about():
    _, d, _ = solved('silicon')
    W, found = build_static_W_all_Q(d), []
    for integrals, screening in ((d, W), with_static_head(d, W, one_shot_head(d, 'ewald'))[:2]):
        flags = []
        with collecting(flags):
            pse.solve_bse_all_q(integrals, screening, tda=True)
        found.append([entry['flag'] for entry in flags])
    assert found == [['pbc_bse_no_head'], []]


def test_scgw_tells_of_a_mesh_too_coarse_for_the_fit(too_coarse):
    """A flag and no refusal, and none on the same mesh with the fit as it is."""
    mf, _, _ = solved('silicon')
    numerics, found = Numerics(pbc_scgw=dict(beta=300.0, max_cycle=1)), []
    for spoiled in (False, True):
        if spoiled:
            too_coarse(pbc_scgw_sigma)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            res = scgw_k(mf, head=True, numerics=numerics)
        found.append('pbc_scgw_head_out_of_range' in [entry['flag'] for entry in res.numerical_flags])
        assert (0.0 < res.history[-1]['head_static'] < 1.0) is not spoiled
    assert found == [False, True]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
