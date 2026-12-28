"""The periodic BSE and the vertex self-energy with partly filled levels.

The excitations are held to a dense reference that knows no pairs, weights or square roots: the linear map
D -> [H(D), D] around a filled density, H(D) = diag(e) + v(D) - v(D0) with v = J - K/2 from pyscf's own
Hartree-Fock potential. D0 = diag(f) is stationary for any orbitals, levels e and occupations f, so no Hartree-Fock
solution of a metal is needed. Its eigenvalues are +-Omega of the BSE with the bare interaction in the place of W, and
e_n - e_m for every pair of equally filled levels, which nothing drives.

Occupations are rounded to three decimals: two levels are then filled alike exactly, or differ by more than the
threshold below which the pair space drops a pair.

The self-energy is held to the Sigma_c of the random-phase approximation where W = 0 takes the vertex out, its vertex
amplitude to a sum over the pairs one by one, and the whole to the supercell.
"""
import functools
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
import scipy.linalg
from pyscf.pbc import df, dft, gto, scf
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.pbc.scf import addons
from scipy.optimize import linear_sum_assignment
from scipy.special import erfc

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import PBC_OCCUPATION_THRESHOLD
from src.SingleReference.LinearResponse.casida import CasidaInstability
from src.SingleReference.Periodic.pbc_amplitudes import get_chi_b_vertex
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE, zero_transfer
from src.SingleReference.Periodic.pbc_casida import (FermiSurfaceTermMissing, build_bse_matrices,
                                                     build_chi0_aux, build_rpa_matrices,
                                                     build_static_W_all_Q)
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_occupations import (fermi_level_from_mf, fermi_surface_pairs,
                                                          fermi_width, screening_occupation, smearing_width,
                                                          static_level_response, static_screening_pairs, transition_layout, transition_pairs)
from src.SingleReference.Periodic.pbc_self_energy import (ThermalBosonsMissing, sigma_c_diag, sigma_vertex_diag,
                                                          solve_bse_all_q, solve_rpa_all_q)

from tests.test_pbc_isdf_gw import _sigma_from_poles, _sigma_of_equal_pairs, static_filling, static_response


def fermi(e, mu, sigma):
    return 2.0 / (1.0 + np.exp((np.asarray(e) - mu) / sigma))


def on_paired_orbitals(mf, occupations):
    """Integrals over eigenvectors of the Fock matrix with C(-k) = C(k)^*, which an eigensolver does not promise inside
    a degenerate level and the antiresonant block needs; filled with occupations(e)."""
    kpts, F, S = mf.kpts, np.asarray(mf.get_fock()), np.asarray(mf.get_ovlp())
    minus = conj_mapping(mf.cell, kpts)
    C, e = np.zeros(F.shape, dtype=complex), np.zeros(F.shape[:2])
    for k, m in enumerate(minus):
        if m < k:
            C[k], e[k] = C[m].conj(), e[m]
        else:
            e[k], C[k] = scipy.linalg.eigh(*((F[k].real, S[k].real) if m == k else (F[k], S[k])))
    return PBCDFIntegrals.from_scf(mf.cell, SimpleNamespace(
        with_df=mf.with_df, kpts=kpts, mo_coeff=C, mo_energy=e, mo_occ=occupations(e)))


def refilled(d, mo_occ, mo_energy=None):
    return PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy if mo_energy is None else mo_energy, mo_occ, d.kpts,
                          cell=d.cell, mf=d.mf)


def solved(cell, mesh):
    mf = scf.KRHF(cell, cell.make_kpts(mesh)).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mf


def midgap(e, nocc):
    return 0.5 * (e[:, nocc - 1].max() + e[:, nocc].min())


@functools.lru_cache(maxsize=None)
def molecule(nk=1):
    """(mean field, integrals with 2 and 0) of H2 and He in one cell."""
    cell = gto.M(atom='H 0 0 0; H 0 0 1.2; He 1.5 0 0.6', a=np.diag([4.0, 4.0, 3.6]), basis='gth-dzvp',
                 pseudo='gth-pade', verbose=0)
    mf = solved(cell, [1, 1, nk])
    return mf, on_paired_orbitals(mf, lambda e: np.where(np.arange(e.shape[1]) < 2, 2.0, 0.0) * np.ones_like(e))


@functools.lru_cache(maxsize=None)
def warm_molecule():
    """The same at one k-point, filled at 0.2 Ha."""
    mf, d = molecule()
    f = np.round(fermi(d.mo_energy, midgap(d.mo_energy, 2), 0.2), 3)
    return mf, refilled(d, f)


@functools.lru_cache(maxsize=None)
def aluminium():
    """fcc Al on 5x1x1, PBE, smeared by 0.02 Ha: another number of filled levels at each k-point."""
    cell = gto.Cell()
    cell.atom, cell.a = 'Al 0 0 0', 2.025 * (np.ones((3, 3)) - np.eye(3))
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pbe', 0
    cell.build()
    mf = addons.smearing_(dft.KRKS(cell, cell.make_kpts([5, 1, 1]), xc='pbe').density_fit(), sigma=0.02,
                          method='fermi')
    mf.kernel()
    assert mf.converged
    mf.with_df = df.GDF(cell, mf.kpts)            # a KRKS builds the k = k' pairs only
    mf.with_df.build(j_only=False)
    mu = fermi_level_from_mf(mf)
    return mf, on_paired_orbitals(mf, lambda e: np.round(fermi(e, mu, 0.02), 3))


@functools.lru_cache(maxsize=None)
def chains():
    """(mean field, integrals) of an H2 chain on 1x1x3 and of its threefold cell, both filled at 0.2 Ha."""
    def cell(n):
        return gto.M(atom=[('H', (0, 0, 1.2 * i)) for i in range(2 * n)], a=np.diag([3.0, 3.0, 2.4 * n]),
                     basis='gth-szv', pseudo='gth-pade', verbose=0)
    mesh, folded = solved(cell(1), [1, 1, 3]), solved(cell(3), [1, 1, 1])
    mu = midgap(np.asarray(mesh.mo_energy), 1)
    return tuple((mf, on_paired_orbitals(mf, lambda e: np.round(fermi(e, mu, 0.2), 3))) for mf in (mesh, folded))


def bare(d):
    return [np.eye(L.shape[1], dtype=complex) for L in d.L]


def partly_filled(d):
    return int(((d.mo_occ > 0.01) & (d.mo_occ < 1.99)).sum())


def no_small_weight(d):
    """No pair lies under the threshold without being equally filled."""
    w = np.abs(np.subtract.outer(d.mo_occ.ravel(), d.mo_occ.ravel()))
    return not np.any((w > 0) & (w <= 2 * PBC_OCCUPATION_THRESHOLD))


# --- the reference ----------------------------------------------------------

def dense_response(mf, d):
    """Eigenvalues of D -> [diag(e) + v(D) - v(D0), D] at D0 = diag(f), over the density changes of zero momentum.
    The map is quadratic, so a central difference gives its linear part without a step error."""
    nk, nmo = d.mo_energy.shape
    C = np.asarray(d.mf.mo_coeff)
    hf = scf.KRHF(mf.cell, mf.kpts, exxdiv=None)
    hf.with_df = mf.with_df
    levels, filled = (np.array([np.diag(x) for x in y]).astype(complex) for y in (d.mo_energy, d.mo_occ))

    def flow(change):
        dm = np.array([c @ x @ c.conj().T for c, x in zip(C, change)])
        v = np.asarray(hf.get_veff(mf.cell, dm))
        H = levels + np.array([c.conj().T @ x @ c for c, x in zip(C, v)])
        D = filled + change
        return H @ D - D @ H

    def linear(change):
        if not change.any():                                       # pyscf's exchange fails for a density of zero
            return np.zeros_like(change)
        return 0.5 * (flow(change) - flow(-change))

    out = np.zeros((nk * nmo ** 2,) * 2, dtype=complex)
    for k in range(nk):
        for a in range(nmo):
            for b in range(a, nmo):
                even, odd = np.zeros((2, nk, nmo, nmo), dtype=complex)
                even[k, a, b] += 0.5
                even[k, b, a] += 0.5
                odd[k, a, b] -= 0.5j
                odd[k, b, a] += 0.5j
                even, odd = linear(even).ravel(), linear(odd).ravel()      # E_ab = even + i odd
                out[:, k * nmo ** 2 + a * nmo + b] = even + 1j * odd
                out[:, k * nmo ** 2 + b * nmo + a] = even - 1j * odd
    return np.linalg.eigvals(out)


def pair_response(d, W_all, transfers):
    """Eigenvalues of [[A, B], [-B, -A]] by a general solver: the state need not be stable."""
    out = []
    for q in transfers:
        A, B = build_bse_matrices(d, q, W_all)
        out.append(np.linalg.eigvals(np.block([[A, B], [-B, -A]])))
    return np.concatenate(out)


def equally_filled(d):
    """e_n - e_m of the pairs of zero transfer that nothing drives."""
    return np.concatenate([np.subtract.outer(e, e)[np.subtract.outer(f, f) == 0]
                           for e, f in zip(d.mo_energy, d.mo_occ)])


def largest_difference(a, b):
    """Between two sets of complex numbers, matched one to one."""
    assert len(a) == len(b), (len(a), len(b))
    off = np.abs(np.subtract.outer(a, b))
    return off[linear_sum_assignment(off)].max()


@pytest.mark.parametrize('system', [warm_molecule, aluminium, lambda: chains()[1]],
                         ids=['one k-point', 'metal', 'supercell'])
def test_the_excitations_are_those_of_the_density_matrix(system):
    mf, d = system()
    assert partly_filled(d) >= 2 and no_small_weight(d)
    got = np.concatenate([pair_response(d, bare(d), [zero_transfer(d)]), equally_filled(d)])
    off = largest_difference(got, dense_response(mf, d))
    print(f'{len(got)} eigenvalues, largest difference {off:.1e} Ha')
    assert off < 1e-7


def test_the_transfers_together_are_the_supercell():
    """At a finite transfer the partner of a pair in B sits at other k-points."""
    (_, mesh), (_, folded) = chains()
    assert partly_filled(mesh) >= 2 and no_small_weight(mesh)
    assert np.abs(np.sort(mesh.mo_energy.ravel()) - folded.mo_energy[0]).max() < 1e-7
    off = largest_difference(pair_response(mesh, bare(mesh), range(3)), pair_response(folded, bare(folded), [0]))
    print(f'largest difference {off:.1e} Ha')
    assert off < 1e-7


# --- a gap ------------------------------------------------------------------

def rectangle_matrices(d, q, W_all):
    """A and B of a gap from the integrals over all levels, the pairs in the order k, occupied, virtual."""
    nk, kc, minus = d.nkpts, d.kconserv_pair[q], conj_mapping(d.cell, d.kpts)

    def screened(k1, k2, k3, k4):
        left = np.einsum('Ppq,PR->Rpq', d.Lblock(k1, k2), W_all[d.pair_to_q(k1, k2)].conj(), optimize=True)
        return np.tensordot(left, d.Lblock(k3, k4), axes=(0, 0))

    A, B = [[None] * nk for _ in range(nk)], [[None] * nk for _ in range(nk)]
    for i in range(nk):
        for j in range(nk):
            a, b, o, p = kc[i], kc[j], d.nocc[i], d.nocc[j]
            exchange = np.tensordot(d.Lblock(i, a)[:, :o, d.nocc[a]:].conj(), d.Lblock(j, b)[:, :p, d.nocc[b]:],
                                    axes=(0, 0))
            direct = screened(a, b, j, i)[d.nocc[a]:, d.nocc[b]:, :p, :o].transpose(3, 0, 2, 1)
            partner = screened(a, minus[j], minus[b], i)[d.nocc[a]:, :p, d.nocc[b]:, :o].transpose(3, 0, 1, 2)
            n = o * (d.nmo - d.nocc[a])
            A[i][j] = ((2.0 * exchange - direct) / nk).reshape(n, -1)
            B[i][j] = ((2.0 * exchange - partner) / nk).reshape(n, -1)
            if i == j:
                e = d.mo_energy
                A[i][j] = A[i][j] + np.diag(np.subtract.outer(e[a, d.nocc[a]:], e[i, :o]).T.ravel())
    return np.block(A), np.block(B)


@pytest.mark.parametrize('q', [0, 1])
def test_a_gap_keeps_its_matrices(q):
    _, d = molecule(3)
    W_all = build_static_W_all_Q(d)
    for got, want in zip(build_bse_matrices(d, q, W_all), rectangle_matrices(d, q, W_all)):
        assert np.abs(got - want).max() < 1e-13 * np.abs(want).max()


def test_a_smearing_tail_counts_with_its_size():
    """s_K s_J lies between 1 - tail and 1, so no element moves by more than the tail times the interaction part."""
    _, d = molecule()
    e, W_all = d.mo_energy, build_static_W_all_Q(d)
    A, B = build_bse_matrices(d, 0, W_all)
    kernel = max(np.abs(A - np.diag(np.diag(A))).max(), np.abs(B).max(),
                 np.abs(np.diag(A) - np.concatenate([g for *_, g in transition_layout(d, d.kconserv_pair[0])[0]])).max())
    mu, half = midgap(e, 2), 0.5 * (e[0, 2] - e[0, 1])
    for tail in (3e-5, 1e-6, 3e-8):
        f = fermi(e, mu, half / np.log(2.0 / tail))
        assert 0.5 * tail < f[0, 2] < 2 * tail
        for got, want in zip(build_bse_matrices(d, 0, W_all, mo_occ=f), (A, B)):
            assert got.shape == want.shape
            change = np.abs(got - want).max()
            print(f'tail {f[0, 2]:.1e}: change {change:.1e} Ha')
            assert change < 1.01 * f[0, 2] * kernel + 1e-13


# --- a metal ----------------------------------------------------------------

def test_pairs_of_a_metal():
    """Counted by hand from the occupations. Levels k and -k are filled alike and give no pair at the transfer that
    joins them."""
    mf, d = aluminium()
    own = refilled(d, fermi(d.mo_energy, fermi_level_from_mf(mf), 0.02))
    assert [transition_layout(own, kc)[2] for kc in own.kconserv_pair] == [21, 33, 33, 33, 33]
    assert [len(build_bse_matrices(own, q, bare(own))[0]) for q in (0, 1)] == [21, 33]


@pytest.mark.parametrize('q', [0, 1])
def test_without_the_direct_term_it_is_the_rpa(q):
    _, d = aluminium()
    nothing = [0.0 * W for W in bare(d)]
    for got, want in zip(build_bse_matrices(d, q, nothing), build_rpa_matrices(d, d.kconserv_pair[q])):
        assert np.abs(got - want).max() < 1e-13 * np.abs(want).max()


@pytest.mark.parametrize('q', [0, 1])
def test_a_constant_of_the_interaction_cancels(q):
    """A constant c in the interaction of every level with itself lowers a level by c f / 2 and takes the same amount
    from the attraction of a pair."""
    _, d = aluminium()
    c, zero = 0.1, zero_transfer(d)
    L = list(d.L)
    row = np.broadcast_to(np.sqrt(d.nkpts * c) * np.eye(d.nmo), (d.nkpts, 1, d.nmo, d.nmo))
    L[zero] = np.concatenate([L[zero], row], axis=1)
    shifted = PBCDFIntegrals(L, d.kconserv_pair, d.mo_energy - 0.5 * c * d.mo_occ, d.mo_occ, d.kpts, cell=d.cell)
    for got, want in zip(build_bse_matrices(shifted, q, bare(shifted)), build_bse_matrices(d, q, bare(d))):
        assert np.abs(got - want).max() < 1e-12


# --- the self-energy --------------------------------------------------------

def vertex_pair_by_pair(d, q, W_all, X, Y, kp):
    """(hole, particle) of `get_chi_b_vertex`, one pair (m @ k -> n @ k+q) after the other: as it is, and as the
    de-excitation from m @ -k to n @ -(k+q)."""
    nk, nmo, f = d.nkpts, d.nmo, d.mo_occ
    kc, minus, kr = d.kconserv_pair[q], conj_mapping(d.cell, d.kpts), d.kpoint_minus_q(q, kp)

    def closed(k1, k2):
        """(x p|W|r y)^* with x @ k1 and y @ k2, [x, p, r, y]."""
        return np.einsum('Pxp,PR,Rry->xpry', d.Lblock(k1, kp), W_all[d.pair_to_q(k1, kp)].conj(), d.Lblock(kr, k2),
                         optimize=True).conj()

    hole, particle = np.zeros((2, X.shape[1], nmo, nmo), dtype=complex)
    t = 0
    for k in range(nk):
        ahead, back = closed(kc[k], k), closed(minus[k], minus[kc[k]])
        for m in range(nmo):
            for n in range(nmo):
                weight = f[k, m] - f[kc[k], n]
                if weight <= PBC_OCCUPATION_THRESHOLD:
                    continue
                s = np.sqrt(0.5 * weight)
                for out, first, second in ((particle, X[t], Y[t]), (hole, Y[t], X[t])):
                    out += s * (np.multiply.outer(first, ahead[n, :, :, m].T)
                                + np.multiply.outer(second, back[m, :, :, n].T))
                t += 1
    assert t == len(X)
    return hole, particle


@pytest.mark.parametrize('q, kp', [(0, 0), (1, 0), (1, 3), (2, 1)])
def test_the_vertex_amplitude_pair_by_pair(q, kp):
    """Each branch with the weight of its pole: that of an empty branch is zero by either route."""
    _, d = aluminium()
    W_all = build_static_W_all_Q(d)
    n = transition_layout(d, d.kconserv_pair[q])[2]
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(2, n, 3)) + 1j * rng.normal(size=(2, n, 3))
    filled = 0.5 * d.mo_occ[d.kpoint_minus_q(q, kp)]
    for got, want, weight in zip(get_chi_b_vertex(d, q, W_all, X, Y, kp), vertex_pair_by_pair(d, q, W_all, X, Y, kp),
                                 (filled, 1.0 - filled)):
        assert np.abs(weight[:, None] * (got - want)).max() < 1e-12 * np.abs(want).max()


@pytest.mark.filterwarnings('ignore::src.SingleReference.Periodic.pbc_self_energy.ThermalBosonsMissing')
@pytest.mark.parametrize('mode', ['GWGammaInf', 'PSD1'])
def test_without_the_vertex_it_is_the_sigma_of_gw(mode):
    _, d = aluminium()
    rpa, nothing, x = solve_rpa_all_q(d), [0.0 * W for W in bare(d)], np.array([-0.4, 0.2, 0.7, 1.1])
    for k in range(3):
        for n in range(d.nmo):
            got = sigma_vertex_diag(d, rpa, nothing, k, n, x, vertex_mode=mode, eta=0.05)
            assert np.abs(got - sigma_c_diag(d, rpa, k, n, x, eta=0.05)).max() < 1e-12


@pytest.mark.filterwarnings('ignore::src.SingleReference.Periodic.pbc_self_energy.ThermalBosonsMissing')
def test_the_vertex_self_energy_folds():
    """Summed over the levels of one energy, whose mixing in the supercell is arbitrary."""
    def by_level(d):
        W_all, x = build_static_W_all_Q(d), np.array([-0.6, 0.1, 0.8])
        excitons = solve_bse_all_q(d, W_all)
        e = d.mo_energy.ravel()
        sigma = np.array([sigma_vertex_diag(d, excitons, W_all, k, n, x, eta=0.05)
                          for k in range(d.nkpts) for n in range(d.nmo)])
        order = np.argsort(e)
        return [part.sum(axis=0) for part in np.split(sigma[order], np.flatnonzero(np.diff(e[order]) > 1e-5) + 1)]

    mesh, folded = (by_level(d) for _, d in chains())
    assert len(mesh) == len(folded) < 6
    off = np.abs(np.subtract(mesh, folded)).max()
    print(f'largest {np.abs(mesh).max():.3e}, largest difference {off:.1e} Ha')
    assert off < 1e-6


def test_the_width_is_read_from_the_occupations():
    mf, d = aluminium()
    f = fermi(d.mo_energy, fermi_level_from_mf(mf), 0.02)
    assert abs(smearing_width(d.mo_energy, f) - 0.02) < 1e-8
    assert np.isnan(smearing_width([[0.0, 0.1, 0.2]], [[2.0, 1.0, 0.0]]))
    assert np.isnan(smearing_width([[0.0, 0.2]], [[2.0, 0.0]]))


def test_a_metal_without_a_temperature_warns_of_the_thermal_bosons():
    """The rounded occupations are no Fermi function."""
    _, metal = aluminium()
    flags = []
    with collecting(flags), pytest.warns(ThermalBosonsMissing, match='zero energy'):
        sigma_vertex_diag(metal, solve_rpa_all_q(metal), bare(metal), 0, 0, 0.0)
    assert [entry['flag'] for entry in flags] == ['pbc_thermal_bosons_missing', 'pbc_vertex_fermi_surface_term_missing']

    # a gap, and a gap with a tail of 1e-6 electrons: the gap is 29 widths
    _, gapped = molecule()
    e = gapped.mo_energy
    tail = refilled(gapped, fermi(e, midgap(e, 2), 0.5 * (e[0, 2] - e[0, 1]) / np.log(2e6)))
    with warnings.catch_warnings():
        warnings.simplefilter('error', ThermalBosonsMissing)
        for d in (gapped, tail):
            sigma_vertex_diag(d, solve_rpa_all_q(d), bare(d), 0, 0, 0.0)


def test_a_low_excitation_of_a_smeared_gap_warns_without_a_temperature():
    """A tail of 1e-6 electrons, and an excitation at five widths, as an attraction can bring it below the gap. Two filled
    levels that lack the same number of electrons, and the occupations are no Fermi function."""
    _, gapped = molecule()
    e = gapped.mo_energy
    f = fermi(e, midgap(e, 2), 0.5 * (e[0, 2] - e[0, 1]) / np.log(2e6))
    odd = f.copy()
    odd[0, :2] = 2.0 - 8e-5
    (Omega, X, Y), = solve_rpa_all_q(refilled(gapped, f))
    low = Omega * 5 * smearing_width(e, odd) / Omega.min()
    with pytest.warns(ThermalBosonsMissing, match='smearing widths'):
        sigma_vertex_diag(refilled(gapped, odd), [(low, X, Y)], bare(gapped), 0, 0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ThermalBosonsMissing)
        sigma_vertex_diag(refilled(gapped, f), [(low, X, Y)], bare(gapped), 0, 0, 0.0)


def test_the_temperature_of_the_occupations():
    mf, d = aluminium()
    e, mu = d.mo_energy, fermi_level_from_mf(mf)
    assert abs(fermi_width(e, fermi(e, mu, 0.02)) - 0.02) < 1e-8
    assert fermi_width(e, np.where(e < mu, 2.0, 0.0)) == 0.0
    ladder = np.linspace(-0.04, 0.04, 9)[None]
    assert np.isnan(fermi_width(ladder, erfc(ladder / 0.02)))
    # one energy alone has no slope: the smearing of the mean field says it, unless it is a Gaussian
    one = [[0.0, 0.1, 0.1, 5.0]], [[2.0, 1.0, 1.0, 0.0]]
    assert np.isnan(fermi_width(*one))
    assert fermi_width(*one, SimpleNamespace(sigma=0.005, smearing_method='fermi')) == 0.005
    assert np.isnan(fermi_width(*one, SimpleNamespace(sigma=0.005, smearing_method='gauss')))
    # a Fermi function goes through any two fillings: a mean field that says Gaussian is believed, and so is its width
    levels = np.array([[-1.0, 0.09, 0.12, 5.0]])
    two = levels, erfc((levels - 0.1) / 0.02)
    assert ((two[1] > 0.1) & (two[1] < 1.9)).sum() == 2 and fermi_width(*two) > 0.0
    assert np.isnan(fermi_width(*two, SimpleNamespace(sigma=0.02, smearing_method='gauss')))
    assert np.isnan(fermi_width(*two, SimpleNamespace(sigma=0.02, smearing_method='fermi')))
    assert fermi_width(*two, SimpleNamespace(exxdiv=None)) == fermi_width(*two)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_the_excitations_have_their_thermal_population():
    """Both self-energies against the pole sum with the Bose function, which the Matsubara route agrees with
    (test_pbc_isdf_gw.py); the vertex one with W = 0. That of G0W0 has the static term of equally filled pairs besides."""
    mf, rounded = aluminium()
    d = refilled(rounded, fermi(rounded.mo_energy, fermi_level_from_mf(mf), 0.02))
    rpa, x = solve_rpa_all_q(d), np.array([-0.413, 0.217, 0.691])
    nothing = [0.0 * W for W in bare(d)]
    for k in (0, 1):
        for n in range(d.nmo):
            want = _sigma_from_poles(d, rpa, k, n, x + 0j, 50.0).real
            assert np.abs(sigma_vertex_diag(d, rpa, nothing, k, n, x, eta=1e-9) - want).max() < 1e-7
            want = want + _sigma_of_equal_pairs(d, k, n, x + 0j, 50.0).real
            assert np.abs(sigma_c_diag(d, rpa, k, n, x, eta=1e-9) - want).max() < 1e-7


@pytest.mark.parametrize('q, kp', [(0, 0), (1, 3)])
def test_at_a_temperature_every_level_has_both_vertex_branches(q, kp):
    """The whole of either amplitude, also of the branch that a full or an empty level has through the Bose function."""
    _, d = aluminium()
    W_all = build_static_W_all_Q(d)
    rng, n = np.random.default_rng(3), transition_layout(d, d.kconserv_pair[q])[2]
    X, Y = rng.normal(size=(2, n, 3)) + 1j * rng.normal(size=(2, n, 3))
    for got, want in zip(get_chi_b_vertex(d, q, W_all, X, Y, kp, thermal=True),
                         vertex_pair_by_pair(d, q, W_all, X, Y, kp)):
        assert np.abs(got - want).max() < 1e-12 * np.abs(want).max()


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
@pytest.mark.parametrize('mode', ['GWGammaInf', 'PSD1'])
def test_a_full_level_is_the_limit_of_an_almost_full_one(mode):
    """The vertex self-energy with the screened W: fillings within 1e-7 of 2 and 0 set to 2 and 0."""
    mf, rounded = aluminium()
    e = rounded.mo_energy.copy()
    e[:, -1] += 0.3                                                # 3 to 8 widths above mu it is not empty
    f = fermi(e, fermi_level_from_mf(mf), 0.02)
    exact = np.where(f > 2.0 - 1e-7, 2.0, np.where(f < 1e-7, 0.0, f))
    assert (exact == 2.0).any() and (exact == 0.0).any() and not np.array_equal(exact, f)
    d, at_limit = refilled(rounded, f, e), refilled(rounded, exact, e)
    rpa, W_all, x = solve_rpa_all_q(d), build_static_W_all_Q(d), np.array([-0.413, 0.217, 0.691])
    for k in (0, 1):
        for n in range(d.nmo):
            a, b = (sigma_vertex_diag(y, rpa, W_all, k, n, x, vertex_mode=mode, eta=0.01) for y in (d, at_limit))
            assert np.abs(a - b).max() < 1e-5


def smeared_aluminium():
    """The metal with occupations that are the Fermi function of its levels to the last digit."""
    mf, rounded = aluminium()
    return refilled(rounded, fermi(rounded.mo_energy, fermi_level_from_mf(mf), 0.02))


@pytest.mark.parametrize('threshold', [1e-2, 1e-4, 1e-8])
def test_every_pair_is_a_transition_or_static(threshold):
    """Each ordered pair once: a transition, the reverse of one, or a pair of the static term, unless both levels are
    full or both empty."""
    d = smeared_aluminium()
    e, f, statics = d.mo_energy, d.mo_occ, 0
    for kc in d.kconserv_pair:
        for k, kq in enumerate(kc):
            count = np.zeros((d.nmo, d.nmo), dtype=int)
            m, n = transition_pairs(e, f, k, kq, threshold=threshold)[:2]
            count[m, n] += 1
            n, m = transition_pairs(e, f, kq, k, threshold=threshold)[:2]
            count[m, n] += 1
            m, n, g = fermi_surface_pairs(e, f, k, kq, 0.02, functools.partial(transition_pairs, e, f, threshold=threshold))
            count[m, n] += 1
            statics += len(m)
            assert count.max() <= 1 and np.all(g > 0) and g.max(initial=0.0) <= 25.0 + 1e-9
            for m, n in np.argwhere(count == 0):
                assert min(f[k, m] * (2 - f[kq, n]), f[kq, n] * (2 - f[k, m])) < 1e-14
    assert statics > 0


def test_the_static_response_does_not_depend_on_the_threshold():
    """Two levels at the chemical potential whose fillings differ by 1.5e-4: a transition for the threshold 1e-4, a pair
    of the static term for 2e-4. As a transition it has an energy of 6e-6 Ha and gets its weight from the Bose function."""
    _, gapped = molecule()
    e = np.r_[-0.3, 0.0, 6e-6, 0.3 + 0.1 * np.arange(gapped.nmo - 3)][None]
    d = refilled(gapped, fermi(e, 0.0, 0.02), e)
    assert 1.4e-4 < d.mo_occ[0, 1] - d.mo_occ[0, 2] < 1.6e-4
    kc, x = d.kconserv_pair[0], np.array([-0.21, 0.13, 0.55])       # on no level: the transition splits its pole
    few, more = (transition_layout(d, kc, threshold=t)[2] for t in (2e-4, 1e-4))
    assert more == few + 1
    chi = [build_chi0_aux(d, kc, 0.0, threshold=t) for t in (1e-4, 2e-4)]
    assert np.abs(chi[0] - chi[1]).max() < 1e-9 * np.abs(chi[0]).max()
    sigma = [np.array([sigma_c_diag(d, solve_rpa_all_q(d, threshold=t), 0, n, x, eta=1e-9, threshold=t) for n in range(4)])
             for t in (1e-4, 2e-4)]
    print(f'Sigma_c: largest {np.abs(sigma[0]).max():.2e}, difference {np.abs(sigma[0] - sigma[1]).max():.1e} Ha')
    assert np.abs(sigma[0] - sigma[1]).max() < 1e-6


def test_the_static_screening_of_a_metal():
    """W = (1 - Pi)^-1 with the response of every pair of levels, summed one by one. The code counts a transition twice where
    the sum has its reverse, which at a finite transfer is the transition at -k: equal by time reversal, which the fitted
    integrals have to the precision of their lattice sums."""
    d = smeared_aluminium()
    e, f = d.mo_energy, d.mo_occ
    with warnings.catch_warnings():
        warnings.simplefilter('error', FermiSurfaceTermMissing)
        W_all = build_static_W_all_Q(d)
    for q in (0, 1):
        Pi, one_way, slack = np.zeros_like(W_all[q]), np.zeros_like(W_all[q]), 0.0
        for k, kq in enumerate(d.kconserv_pair[q]):
            D = e[kq][None, :] - e[k][:, None]
            g = static_response(e[k][:, None], f[k][:, None], e[kq], f[kq], 50.0)
            L = d.Lblock(k, kq)
            Pi -= np.einsum('Pmn,mn,Qmn->PQ', L, g, L.conj(), optimize=True) / d.nkpts
            w = f[k][:, None] - f[kq][None, :]
            twice = np.where(np.abs(w) > PBC_OCCUPATION_THRESHOLD, w / np.where(D == 0.0, 1.0, D), 0.0) * np.sign(w)
            one_way -= np.einsum('Pmn,mn,Qmn->PQ', L, g + twice, L.conj(), optimize=True) / d.nkpts
            slack += 2.0 * d.cell.precision * np.sqrt(len(L)) * (g * np.linalg.norm(L, axis=0)).sum() / d.nkpts
        want = np.linalg.inv(np.eye(len(Pi)) - Pi)
        without = np.linalg.inv(np.eye(len(Pi)) - build_chi0_aux(d, d.kconserv_pair[q], 1e-7))
        print(f'transfer {q}: the static term changes W by up to {np.abs(want - without).max():.2e}')
        off, reverse = np.abs(W_all[q] - np.linalg.inv(np.eye(len(Pi)) - one_way)).max(), np.abs(W_all[q] - want).max()
        print(f'    off by {off:.1e}; with both directions summed {reverse:.1e}, the integrals allow {slack:.1e}')
        assert off < 1e-9 and reverse < slack < 1e-3
        assert np.abs(want - without).max() > 1e-3


def test_a_level_far_above_the_fermi_level_does_not_screen_itself():
    """A flat level 6.4 widths above the Fermi level of a metal, as of a molecule beside it: 0.003 electrons, whose slope -df/de is a third of
    an electron per Ha at 0.01 Ha. The static W has none of it, that of the Fermi level 2 % more than its own, and the Green's function
    and the grand potential keep the Fermi function."""
    _, gapped = molecule()
    e = np.r_[-0.3, 0.0, 0.064, 0.4 + 0.1 * np.arange(gapped.nmo - 3)][None]
    d = refilled(gapped, fermi(e, 0.0, 0.01), e)
    transitions = functools.partial(transition_pairs, e, d.mo_occ)
    m, n, change = static_screening_pairs(e, d.mo_occ, 0, 0, 0.01, transitions)
    own = {int(i): x for i, j, x in zip(m, n, change) if i == j}
    f = d.mo_occ[0]
    assert set(own) == {1} and own[1] == pytest.approx(50.0 / 0.98, rel=1e-12)
    m, n, g = fermi_surface_pairs(e, d.mo_occ, 0, 0, 0.01, transitions)
    assert dict(zip(m, g))[2] == pytest.approx(f[2] * (2.0 - f[2]) / 0.02) and f[2] * (2.0 - f[2]) / 0.02 > 0.3
    # empty altogether it screens the same
    empty = refilled(gapped, np.where(np.arange(gapped.nmo) == 2, 0.0, f)[None], e)
    want = np.linalg.inv(np.eye(len(d.L[0][0])) + np.einsum('Pmn,mn,Qmn->PQ', d.Lblock(0, 0), static_response(
        e[0][:, None], empty.mo_occ[0][:, None], e[0], empty.mo_occ[0], 100.0), d.Lblock(0, 0).conj(), optimize=True))
    assert np.abs(build_static_W_all_Q(d)[0] - want).max() < 1e-9


def test_the_filling_of_the_static_screening():
    h = np.linspace(0.0, 1.0, 20001)
    F, (want, slope) = screening_occupation(h), static_filling(h)
    assert np.allclose(F, want, atol=1e-14) and np.allclose(F + screening_occupation(1.0 - h), 1.0, atol=1e-14)
    # the response of a level holds the slope of the same filling
    assert np.allclose(static_level_response(h, 0.02), 2.0 * slope * h * (1.0 - h) / 0.02, atol=1e-12)
    assert np.all(F[h <= 0.005] == 0.0) and np.all(F[h >= 0.995] == 1.0) and np.all(np.diff(F) >= 0.0)
    assert np.abs(np.diff(F, 2)).max() < 2.0 * (h[1] / 0.01) * h[1]           # no step in the slope
    # nor in the slope of the slope, so that the response of a level has no corner: a parabola would give 100 h[1]^2 here
    assert np.abs(np.diff(F, 3)).max() < 7.0 * (h[1] / 0.01) ** 2 * h[1]
    # electrons that a density of levels 1 + e + e^2 adds for a shift of the Fermi level: as the Fermi function, up to the square of the width
    off = []
    for width in (0.02, 0.01):
        x = np.linspace(-40.0, 40.0, 400001)
        h = 1.0 / (1.0 + np.exp(x))
        levels = 1.0 + width * x + (width * x) ** 2
        off.append(((static_filling(h)[1] - 1.0) * h * (1.0 - h) * levels).sum() * (x[1] - x[0]))
    assert abs(off[1]) < 1e-4 and off[0] / off[1] == pytest.approx(4.0, rel=1e-3)


@pytest.mark.parametrize('threshold', [1e-2, 1e-4, 1e-8])
def test_the_static_pairs_complete_any_list_of_transitions(threshold):
    """With what the list counts, each ordered pair has the response of its fillings, whatever was listed; and electrons and holes alike."""
    d = smeared_aluminium()
    e, f = d.mo_energy, d.mo_occ
    for kc in d.kconserv_pair:
        for k, kq in enumerate(kc):
            transitions = functools.partial(transition_pairs, e, f, threshold=threshold)
            got = np.zeros((d.nmo, d.nmo))
            m, n, w, gap = transitions(k, kq)
            got[m, n] += w / gap
            n, m, w, gap = transitions(kq, k)
            got[m, n] += w / gap
            m, n, change = static_screening_pairs(e, f, k, kq, 0.02, transitions)
            got[m, n] += change
            want = static_response(e[k][:, None], f[k][:, None], e[kq], f[kq], 50.0)
            assert np.abs(got - want).max() < 1e-7 * 50.0
            n, m, holes = static_screening_pairs(-e, 2.0 - f, kq, k, 0.02, functools.partial(transition_pairs, -e, 2.0 - f, threshold=threshold))
            other = np.zeros((d.nmo, d.nmo))
            other[m, n] = holes
            n, m, w, gap = transition_pairs(-e, 2.0 - f, kq, k, threshold=threshold)
            other[m, n] += w / gap
            m, n, w, gap = transition_pairs(-e, 2.0 - f, k, kq, threshold=threshold)
            other[m, n] += w / gap
            assert np.abs(other - want).max() < 1e-7 * 50.0


def test_a_gap_keeps_its_static_screening_bit_for_bit():
    _, d = molecule()
    for kc, W in zip(d.kconserv_pair, build_static_W_all_Q(d)):
        want = np.linalg.inv(np.eye(len(W)) - build_chi0_aux(d, kc, 0.0))
        assert np.array_equal(W, 0.5 * (want + want.conj().T))


def test_a_transition_of_almost_no_energy_screens_in_full():
    """Two levels 5e-7 Ha apart at 0.001 Ha, filled differently enough to be a transition, and coupled as weakly as a pair on
    a dense mesh is: below the energy that the solver of the pair problem resolves."""
    _, gapped = molecule()
    e = np.r_[-0.3, 0.0, 5e-7, 0.3 + 0.1 * np.arange(gapped.nmo - 3)][None]
    weak = PBCDFIntegrals([0.01 * L for L in gapped.L], gapped.kconserv_pair, e, fermi(e, 0.0, 0.001), gapped.kpts,
                          cell=gapped.cell, mf=gapped.mf)
    f, L = weak.mo_occ[0], weak.Lblock(0, 0)
    assert f[1] - f[2] > 2 * PBC_OCCUPATION_THRESHOLD
    g = static_response(e[0][:, None], f[:, None], e[0], f, 1000.0)
    want = np.linalg.inv(np.eye(len(L)) + np.einsum('Pmn,mn,Qmn->PQ', L, g, L.conj(), optimize=True))
    assert np.abs(want - np.eye(len(L))).max() > 1e-4
    assert np.abs(build_static_W_all_Q(weak)[0] - want).max() < 1e-9


def test_equally_filled_levels_lack_their_static_term():
    """Two degenerate levels at the chemical potential."""
    _, gapped = molecule()
    e = np.r_[-0.3, 0.0, 0.0, 0.3 + 0.1 * np.arange(gapped.nmo - 3)][None]
    d = refilled(gapped, fermi(e, 0.0, 0.02), e)
    flags = []
    with collecting(flags), pytest.warns(FermiSurfaceTermMissing, match='vertex self-energy'):
        sigma_vertex_diag(d, solve_rpa_all_q(d), bare(d), 0, 0, 0.0)
    assert [entry['flag'] for entry in flags] == ['pbc_vertex_fermi_surface_term_missing']


def test_the_static_screening_without_a_temperature_names_its_missing_term():
    """The rounded occupations are no Fermi function."""
    _, metal = aluminium()
    flags = []
    with collecting(flags), pytest.warns(FermiSurfaceTermMissing, match='static Fermi-surface term'):
        build_static_W_all_Q(metal)
    assert [entry['flag'] for entry in flags] == ['pbc_fermi_surface_term_missing']

    # the occupations handed in count; a gap and a tail of 1e-6 electrons miss nothing
    _, gapped = molecule()
    e = gapped.mo_energy
    with pytest.warns(FermiSurfaceTermMissing):
        build_static_W_all_Q(gapped, mo_occ=warm_molecule()[1].mo_occ)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FermiSurfaceTermMissing)
        build_static_W_all_Q(gapped)
        build_static_W_all_Q(gapped, mo_occ=fermi(e, midgap(e, 2), 0.5 * (e[0, 2] - e[0, 1]) / np.log(2e6)))


# --- what is refused --------------------------------------------------------

def test_occupations_that_rise_with_the_energy_are_refused():
    _, d = aluminium()
    with pytest.raises(ValueError, match='not a monotone function'):
        build_bse_matrices(d, 0, bare(d), mo_energy=-d.mo_energy)


def test_fragment_pairs_need_a_gap():
    with pytest.raises(ValueError, match='partly filled'):
        KPointBSE.from_integrals(aluminium()[1], SimpleNamespace(shapes=[], mo_coeff=()))


def one_level(filling):
    """The lowest level of the chain at each of its three k-points, filled as told."""
    (_, d), _ = chains()
    return PBCDFIntegrals([np.asarray(L)[:, :, :1, :1] for L in d.L], d.kconserv_pair, d.mo_energy[:, :1],
                          np.array(filling)[:, None], d.kpts, cell=d.cell)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_a_transfer_without_pairs_adds_nothing():
    """One level at each k-point: a level makes no transition with itself, and one at each other transfer. There
    Omega^2 = D (D + 2 V) and (X + Y)^2 = D / Omega, by hand. Two energies: the occupations are a Fermi function."""
    d, x, eta = one_level([1.6, 0.7, 0.7]), np.array([-0.4, 0.3]), 0.05
    e, f, zero, nothing = d.mo_energy[:, 0], d.mo_occ[:, 0], zero_transfer(d), [0.0 * W for W in bare(d)]
    rpa, bse = solve_rpa_all_q(d), solve_bse_all_q(d, nothing)
    for states in (rpa, bse, solve_bse_all_q(d, nothing, tda=True)):
        assert [len(Omega) for Omega, _, _ in states] == [int(q != zero) for q in range(3)]
    width = (e[1] - e[0]) / (np.log(2.0 / f[1] - 1.0) - np.log(2.0 / f[0] - 1.0))
    # at transfer 0 only the static term of a level with itself screens
    S = np.array([np.sqrt(static_response(e[k], f[k], e[k], f[k], 1.0 / width) / 3) * d.Lblock(k, k)[:, 0, 0] for k in range(3)]).T
    want = np.linalg.inv(np.eye(len(S)) + S @ S.conj().T)
    assert np.abs(build_static_W_all_Q(d)[zero] - want).max() < 1e-10
    for k in range(3):
        want = 0.0
        for q in range(3):
            kc, km = d.kconserv_pair[q], d.kpoint_minus_q(q, k)
            for m in np.flatnonzero(f > f[kc]):
                L, w, D = d.Lblock(m, kc[m])[:, 0, 0], f[m] - f[kc[m]], e[kc[m]] - e[m]
                Omega = np.sqrt(D * (D + 2.0 * w * np.vdot(L, L).real / 3))
                size = w * np.abs(L @ d.Lblock(k, km)[:, 0, 0]) ** 2 * D / Omega / 9
                bosons = 1.0 / np.expm1(Omega / width)
                for part, y in ((0.5 * f[km], x - e[km] + Omega), (1.0 - 0.5 * f[km], x - e[km] - Omega)):
                    want = want + size * (part + bosons) * y / (y ** 2 + eta ** 2)
        static = _sigma_of_equal_pairs(d, k, 0, x + 1j * eta, 1.0 / width).real
        assert np.abs(sigma_vertex_diag(d, bse, nothing, k, 0, x, eta=eta) - want).max() < 1e-10
        assert np.abs(sigma_c_diag(d, rpa, k, 0, x, eta=eta) - want - static).max() < 1e-9


def test_a_band_without_any_pair_has_no_correlation():
    d = one_level([2.0, 2.0, 2.0])
    states = solve_rpa_all_q(d)
    assert [len(Omega) for Omega, _, _ in states] == [0, 0, 0]
    assert sigma_c_diag(d, states, 0, 0, 0.1) == 0.0
    assert sigma_vertex_diag(d, states, bare(d), 0, 0, 0.1) == 0.0


def test_an_unstable_state_names_its_transfer():
    """An attraction far above the gap; the Tamm-Dancoff problem still has its levels."""
    _, d = molecule()
    strong = [50.0 * W for W in bare(d)]
    with pytest.raises(CasidaInstability, match='BSE at transfer 0'):
        solve_bse_all_q(d, strong)
    (Omega, _, Y), = solve_bse_all_q(d, strong, tda=True)
    assert Omega.min() < 0 and np.abs(Y).max() == 0


@pytest.mark.parametrize('mode', ['GWGammaInf', 'PSD1'])
def test_a_negative_excitation_gives_no_self_energy(mode):
    _, d = molecule()
    strong = [50.0 * W for W in bare(d)]
    with pytest.raises(CasidaInstability, match='at transfer 0'):
        sigma_vertex_diag(d, solve_bse_all_q(d, strong, tda=True), strong, 0, 0, 0.0, vertex_mode=mode)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
